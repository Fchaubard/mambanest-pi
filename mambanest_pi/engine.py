"""The model on the Mac: the seed and the routed experts as k stacked Mamba-2 bodies in MLX, one output pass, probabilities mixed.

    tokens -> one embedding row (from the quantized output table) -> k bodies side by side (11 Mamba-2 blocks each, their
    weights stacked on a leading axis, one batched product per projection) -> k final hidden states -> ONE pass over the
    output layer with k rows -> k next-token distributions -> their weighted mean -> the sampler.

Two ways through the same weights:

  * ``advance``: one token, the recurrent state carried (decode);
  * ``prefill``: many tokens at once with the Metal scan kernels of ``prefill.py`` (a prompt, a tool result, a catch-up).

Every body shares one embedding and output layer (tied weights). The seed is always body 0. The router (``router.py``)
chooses the other bodies; a newly chosen expert reads the conversation so far before it joins.

The window: a release may ask for a sliding window (the state is rebuilt from the last ``stride`` tokens every ``stride``
tokens). The pi release asks for none: the state is carried for the whole session.
"""
from __future__ import annotations

import math
import os
import time
from collections import OrderedDict
from typing import Callable, Iterator, Optional, Sequence

import mlx.core as mx
import numpy as np

from . import prefill as fp

F32 = mx.float32
DTYPES = {"float16": mx.float16, "bfloat16": mx.bfloat16, "float32": mx.float32}
EPS = 1e-5
GROUP = 64


# ── weights ────────────────────────────────────────────────────────────────────────────────────────
def _lin(raw: dict, name: str, dt):
    """A projection of a body file as ``(bits, arrays...)``: quantized ``(wq, scales, biases)`` or dense ``(w,)``."""
    if f"{name}.wq" in raw:
        wq = raw[f"{name}.wq"]
        bits = 32 * wq.shape[-1] // (raw[f"{name}.scales"].shape[-1] * GROUP)
        return bits, (wq, raw[f"{name}.scales"].astype(dt), raw[f"{name}.biases"].astype(dt))
    return 0, (raw[f"{name}.w"].astype(dt),)


def load_body(path, dt=mx.float16) -> dict:
    """One body (the seed's or an expert's), every tensor with a leading layer axis."""
    raw = mx.load(str(path))
    bits, inp = _lin(raw, "in_proj", dt)
    _, outp = _lin(raw, "out_proj", dt)
    b = {"bits": bits, "in_proj": inp, "out_proj": outp, "conv_w": raw["conv_w"].astype(dt), "conv_b": raw["conv_b"].astype(dt),
         "dt_bias": raw["dt_bias"].astype(F32), "A": -mx.exp(raw["A_log"].astype(F32)), "D": raw["D"].astype(F32),
         "gnorm": raw["gnorm"].astype(dt), "norm": raw["norm"].astype(dt), "norm_f": raw["norm_f"].astype(dt)}
    mx.eval([v for v in b.values() if isinstance(v, mx.array)] + list(inp) + list(outp))
    return b


def load_head(path, dt=mx.float16) -> dict:
    """The tied embedding and output layer: ``{"bits", "arrays"}``."""
    raw = mx.load(str(path))
    bits, arr = _lin(raw, "head", dt)
    mx.eval(*arr)
    return {"bits": bits, "arrays": arr}


BODY_KEYS = ("conv_w", "conv_b", "dt_bias", "A", "D", "gnorm", "norm")


def stack_bodies(bodies: Sequence[dict]) -> dict:
    """k bodies as one stack: a flat list of arrays (what the compiled step takes) and its description."""
    L = bodies[0]["conv_w"].shape[0]
    bits = bodies[0]["bits"]
    assert all(b["bits"] == bits for b in bodies), "the bodies of one stack must have the same precision"
    n_lin = len(bodies[0]["in_proj"])
    flat = []
    for l in range(L):
        for name in ("in_proj", "out_proj"):
            flat += [mx.stack([b[name][j][l] for b in bodies]) for j in range(n_lin)]
        flat += [mx.stack([b[key][l] for b in bodies]) for key in BODY_KEYS]
    flat.append(mx.stack([b["norm_f"] for b in bodies]))
    mx.eval(*flat)
    return {"k": len(bodies), "L": L, "bits": bits, "n_lin": n_lin, "flat": flat, "per_layer": 2 * n_lin + len(BODY_KEYS)}


def layers_of(flat: Sequence[mx.array], L: int, bits: int, n_lin: int) -> tuple[list, mx.array]:
    """The flat weight list as the layer dictionaries ``prefill.py`` reads, and the final norm ``(k, d)``."""
    per = 2 * n_lin + len(BODY_KEYS)
    out = []
    for l in range(L):
        a = flat[l * per:(l + 1) * per]
        lin = lambda xs: ("q", xs[0], xs[1], xs[2], bits) if bits else ("d", xs[0])   # noqa: E731
        lay = {"kind": "mamba2", "in_proj": lin(a[:n_lin]), "out_proj": lin(a[n_lin:2 * n_lin])}
        lay.update(dict(zip(BODY_KEYS, a[2 * n_lin:])))
        out.append(lay)
    return out, flat[L * per]


# ── arithmetic ─────────────────────────────────────────────────────────────────────────────────────
def _rms(x, w):
    xf = x.astype(F32)
    return (xf * mx.rsqrt((xf * xf).mean(-1, keepdims=True) + EPS)).astype(x.dtype) * w


def _apply(lin, x):
    """x (k, T, in) -> (k, T, out) through a stacked projection (k, out, in)."""
    if lin[0] == "q":
        return mx.quantized_matmul(x, lin[1], lin[2], lin[3], transpose=True, group_size=GROUP, bits=lin[4])
    return x @ mx.swapaxes(lin[1], -1, -2)


# The state update of one decode step as ONE pass over the state. Written with MLX ops (``state = ssm * dA + dt x B``, then
# ``y = sum(state * C)``) the 11.7 MB of state per body are read, written and read again: 2.2 ms per token for four bodies on
# the base M5. This kernel does the update and the read-out together, one thread per row of 128 state values: 1.26 ms.
_SSM_STEP_SRC = """
    uint e = thread_position_in_grid.x;
    int H = S_shape[1];
    int HD = S_shape[2];
    int DSn = S_shape[3];
    uint kh = e / HD;
    uint b = kh / H;
    float a = dA[kh];
    float d = dtx[e];
    float4 acc = float4(0.0f);
    size_t base = (size_t)e * DSn;
    size_t bc = (size_t)b * DSn;
    for (int n = 0; n < DSn; n += 4) {
        float4 sv = float4(S[base + n], S[base + n + 1], S[base + n + 2], S[base + n + 3]);
        float4 bv = float4(Bm[bc + n], Bm[bc + n + 1], Bm[bc + n + 2], Bm[bc + n + 3]);
        float4 cv = float4(Cm[bc + n], Cm[bc + n + 1], Cm[bc + n + 2], Cm[bc + n + 3]);
        float4 s = a * sv + d * bv;
        Sout[base + n] = s.x; Sout[base + n + 1] = s.y; Sout[base + n + 2] = s.z; Sout[base + n + 3] = s.w;
        acc += s * cv;
    }
    Y[e] = acc.x + acc.y + acc.z + acc.w;
"""
FUSED_SSM = os.environ.get("MAMBANEST_FUSED_SSM", "1") != "0"
_ssm_kernel = None


def ssm_step(ssm, dA, dtx, Bm, Cm):
    """ssm (k, h, hd, ds), dA (k, h), dtx (k, h, hd) = dt * x, Bm / Cm (k, ds), all float32 ->
    (new state = ssm * dA + dtx B, y (k, h, hd) = sum over the state axis of new state * C)."""
    global _ssm_kernel
    k, h, hd, ds = ssm.shape
    if not FUSED_SSM or ds % 4:
        state = ssm * dA[:, :, None, None] + dtx[:, :, :, None] * Bm[:, None, None, :]
        return state, (state * Cm[:, None, None, :]).sum(-1)
    if _ssm_kernel is None:
        _ssm_kernel = mx.fast.metal_kernel(name="mambanest_ssm_step", input_names=["S", "dA", "dtx", "Bm", "Cm"], output_names=["Sout", "Y"], source=_SSM_STEP_SRC)
    n = k * h * hd
    out = _ssm_kernel(inputs=[ssm, dA, dtx, Bm, Cm], grid=(n, 1, 1), threadgroup=(32 if n % 32 == 0 else 1, 1, 1),
                      output_shapes=[(k, h, hd, ds), (k, h, hd)], output_dtypes=[F32, F32])
    return out[0], out[1]


def body_step(layers, norm_f, x, states):
    """One token through k bodies. x (k, d); states: per layer (conv (k, C, d_conv - 1), ssm (k, h, hd, ds) float32).
    Returns the final-normed hidden states (k, d) and the new states."""
    h, new = x, []
    k = x.shape[0]
    for lay, (conv, ssm) in zip(layers, states):
        din = lay["gnorm"].shape[-1]
        nh = lay["A"].shape[-1]
        hd = din // nh
        cdim = lay["conv_w"].shape[1]
        ds = (cdim - din) // 2
        zxbcdt = _apply(lay["in_proj"], _rms(h, lay["norm"])[:, None])[:, 0]
        z, xBC, dtr = mx.split(zxbcdt, [din, din + cdim], axis=-1)
        xt = mx.concatenate([conv, xBC[:, :, None]], axis=2)                      # (k, C, d_conv)
        new_conv = xt[:, :, 1:]
        xBC = (xt * lay["conv_w"]).sum(-1) + lay["conv_b"]
        xBC = xBC * mx.sigmoid(xBC)
        xs, Bm, Cm = mx.split(xBC, [din, din + ds], axis=-1)
        dtv = mx.logaddexp(dtr.astype(F32) + lay["dt_bias"], 0.0)                 # (k, h)
        dA = mx.exp(dtv * lay["A"])
        xs = xs.reshape(k, nh, hd).astype(F32)
        state, y = ssm_step(ssm, dA, dtv[:, :, None] * xs, Bm.astype(F32), Cm.astype(F32))
        y = y + xs * lay["D"][:, :, None]
        y = y.reshape(k, din).astype(x.dtype) * (z * mx.sigmoid(z))
        y = _rms(y, lay["gnorm"])
        h = h + _apply(lay["out_proj"], y[:, None])[:, 0]
        new.append((new_conv, state))
    return _rms(h, norm_f), new


def body_forward(layers, norm_f, x, pstates, chunk: int = 512, last_only: bool = False):
    """Many tokens through k bodies with the scan kernels. x (k, T, d); ``pstates``: per layer [conv (k, d_conv - 1, C),
    ssm (k, h, hd, ds)] in the prefill layout, updated in place. Returns the final-normed hidden states of every position
    (k, T, d), or of the last one (k, d) with ``last_only``."""
    h = x
    for lay, st in zip(layers, pstates):
        h = h + fp.mamba2_prefill(fp.rms_norm(h, lay["norm"], EPS), lay, st, chunk, EPS)
    if last_only:
        return fp.rms_norm(h[:, -1:], norm_f, EPS)[:, 0]
    return fp.rms_norm(h, norm_f, EPS)


class Sampler:
    """How the next token is drawn from the mixture. ``temperature`` 0 = the most likely token."""

    def __init__(self, temperature: float = 0.7, min_p: float = 0.05, top_k: int = 0, repetition_penalty: float = 1.15, seed: int = 0) -> None:
        self.temperature, self.min_p, self.top_k, self.repetition_penalty, self.seed = float(temperature), float(min_p), int(top_k), float(repetition_penalty), int(seed)

    def describe(self) -> str:
        if self.temperature <= 0:
            return f"greedy, repetition penalty {self.repetition_penalty:g}"
        return (f"temperature {self.temperature:g}, min-p {self.min_p:g}" + (f", top-k {self.top_k}" if self.top_k else "")
                + f", repetition penalty {self.repetition_penalty:g}")


RECENT = 64            # the tokens the repetition penalty looks back on


class Engine:
    """The decode state of one conversation and everything that moves it. Token ids in, token ids out."""

    def __init__(self, head: dict, get_body: Callable[[str], dict], vocab: int, d_model: int, router=None, k: int = 4, cadence=2048,
                 weights: str = "router", window: int = 4096, stride: int = 2048, dtype: str = "float16", sampler: Optional[Sampler] = None,
                 ban: Sequence[int] = (), route_window: int = 256, seed_slot: str = "free", cache_mb: int = 256,
                 on_event: Optional[Callable[[dict], None]] = None, prefill_tokens: int = 1024, ensure: Optional[Callable[[str], bool]] = None, route_first: str = "window") -> None:
        self.head, self.get_body, self.V, self.d = head, get_body, int(vocab), int(d_model)
        self.router, self.k, self.cadence, self.weights = router, int(k), cadence, weights
        if weights == "auto":
            self.weights = "router"
        self.window, self.stride, self.route_window, self.seed_slot = int(window), int(stride), int(route_window), seed_slot
        self.dt = DTYPES[dtype]
        self.sampler = sampler or Sampler()
        self.on_event = on_event or (lambda e: None)
        self.prefill_tokens = int(prefill_tokens)
        self.ensure = ensure or (lambda name: True)                # is this body on the disk (fetching it if it can be)?
        assert route_first in ("window", "prompt")
        self.route_first = route_first                             # the first choice: once the router's window (256 tokens) exists, or on the prompt
        banv = np.zeros(self.V, dtype=np.float32)
        banv[list(ban)] = -np.inf
        self.ban = mx.array(banv)
        self.pad_id = int(ban[0]) if len(ban) else 0                # fills the repetition window: a token that is never drawn
        mx.set_cache_limit(int(cache_mb) << 20)
        self._fns: dict = {}
        self.stats = {"decode_tokens": 0, "decode_seconds": 0.0, "prefill_tokens": 0, "prefill_seconds": 0.0, "routes": 0, "restarts": 0, "catchup_seconds": 0.0}
        self.reset()

    # ── state ──────────────────────────────────────────────────────────────────────────────────────
    def reset(self) -> None:
        self.tokens: list[int] = []
        self.members: list[str] = ["seed"]
        self.logw = mx.zeros((1,), dtype=F32)
        self.stack = stack_bodies([self.get_body("seed")])
        self.states = self._zero_states(1)
        self.h = None                                              # (k, d): the hidden states after the last token read
        self.win_start = 0
        self.routed_at, self.routed_on = -1, 0                     # where the last routing happened, and how many tokens it read
        self.key = mx.random.key(self.sampler.seed)
        self.recent = mx.full((RECENT,), self.pad_id, dtype=mx.int32)
        self.route_log: list[dict] = []

    @property
    def pos(self) -> int:
        return len(self.tokens)

    def _dims(self):
        lay, _ = layers_of(self.stack["flat"], self.stack["L"], self.stack["bits"], self.stack["n_lin"])
        din, nh, cdim, dconv = lay[0]["gnorm"].shape[-1], lay[0]["A"].shape[-1], lay[0]["conv_w"].shape[1], lay[0]["conv_w"].shape[2]
        return din, nh, cdim, dconv, (cdim - din) // 2

    def _zero_states(self, k: int) -> list:
        din, nh, cdim, dconv, ds = self._dims()
        st = [(mx.zeros((k, cdim, dconv - 1), dtype=self.dt), mx.zeros((k, nh, din // nh, ds), dtype=F32)) for _ in range(self.stack["L"])]
        mx.eval(st)
        return st

    # ── pieces ─────────────────────────────────────────────────────────────────────────────────────
    def embed(self, ids: mx.array) -> mx.array:
        """Token ids (...,) -> embedding rows (..., d) in the activation dtype: rows of the output table (tied weights)."""
        arr, bits = self.head["arrays"], self.head["bits"]
        if bits:
            flat = ids.reshape(-1)
            rows = mx.dequantize(arr[0][flat], arr[1][flat], arr[2][flat], group_size=GROUP, bits=bits).astype(self.dt)
            return rows.reshape(*ids.shape, self.d)
        return arr[0][ids].astype(self.dt)

    def logits(self, h: mx.array) -> mx.array:
        """(n, d) final hidden states -> (n, V) float32 logits: one pass over the output layer."""
        arr, bits = self.head["arrays"], self.head["bits"]
        if bits:
            return mx.quantized_matmul(h, arr[0], arr[1], arr[2], transpose=True, group_size=GROUP, bits=bits).astype(F32)
        return (h @ arr[0].T).astype(F32)

    def _mix(self, h, logw):
        """k hidden states -> the mixture's log-probabilities (V,) and each body's (k, V)."""
        lg = self.logits(h)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        lw = logw - mx.logsumexp(logw)
        return mx.logsumexp(lp + lw[:, None], axis=0), lp

    def _pick(self, lm, key, recent):
        """The sampler, inside the graph: (mixture log-probabilities, random key, recent tokens) -> (token, key, recent)."""
        s = self.sampler
        lm = lm + self.ban
        if s.repetition_penalty != 1.0:
            lm[recent] = lm[recent] * s.repetition_penalty        # log-probabilities are negative: times 1.15 = less likely
        if s.temperature <= 0:
            tok = mx.argmax(lm)
        else:
            keep = lm >= (lm.max() + math.log(s.min_p)) if s.min_p > 0 else None
            if s.top_k:
                thr = mx.topk(lm, s.top_k).min()
                keep = (lm >= thr) if keep is None else (keep & (lm >= thr))
            lq = lm / s.temperature
            if keep is not None:
                lq = mx.where(keep, lq, -mx.inf)
            ks = mx.random.split(key)
            key, sub = ks[0], ks[1]
            u = mx.random.uniform(low=1e-9, high=1.0, shape=lm.shape, key=sub)
            tok = mx.argmax(lq - mx.log(-mx.log(u)))
        tok = tok.astype(mx.int32)
        return tok, key, mx.concatenate([recent[1:], tok[None]])

    def _fn(self, name: str):
        """The compiled functions of the current shape (k bodies, their precision, the sampler's settings)."""
        s, st = self.sampler, self.stack
        sig = (name, st["k"], st["L"], st["bits"], st["n_lin"], s.temperature, s.min_p, s.top_k, s.repetition_penalty)
        if sig in self._fns:
            return self._fns[sig]
        L, bits, n_lin, k = st["L"], st["bits"], st["n_lin"], st["k"]
        nw = len(st["flat"])

        def advance(tok, *a):
            layers, norm_f = layers_of(a[:nw], L, bits, n_lin)
            flat = a[nw:]
            x = mx.broadcast_to(self.embed(tok)[None], (k, self.d))
            h, new = body_step(layers, norm_f, x, [(flat[2 * i], flat[2 * i + 1]) for i in range(L)])
            return (h, *[t for pair in new for t in pair])

        def first(h, logw, key, recent):
            lm, _ = self._mix(h, logw)
            return self._pick(lm, key, recent)

        def step(tok, logw, key, recent, *a):
            out = advance(tok, *a)
            tok2, key2, recent2 = first(out[0], logw, key, recent)
            return (tok2, key2, recent2, *out)

        fn = mx.compile({"advance": advance, "first": first, "step": step}[name])
        self._fns[sig] = fn
        return fn

    def _flat_states(self) -> list:
        return [t for pair in self.states for t in pair]

    def _set_flat(self, flat) -> None:
        self.states = [(flat[2 * i], flat[2 * i + 1]) for i in range(self.stack["L"])]

    def _prefill(self, stack: dict, ids: Sequence[int], states: Optional[list] = None):
        """``ids`` through the k bodies of ``stack`` from ``states`` (None = empty). Returns (last hidden (k, d), states)."""
        k = stack["k"]
        layers, norm_f = layers_of(stack["flat"], stack["L"], stack["bits"], stack["n_lin"])
        if states is None:
            din, nh, cdim, dconv, ds = self._dims()
            pst = [[mx.zeros((k, dconv - 1, cdim), dtype=self.dt), mx.zeros((k, nh, din // nh, ds), dtype=F32)] for _ in range(stack["L"])]
        else:
            pst = [[mx.swapaxes(c, 1, 2), s] for c, s in states]
        t0 = time.perf_counter()
        h = None
        for i in range(0, len(ids), self.prefill_tokens):
            part = mx.array(np.asarray(ids[i:i + self.prefill_tokens], dtype=np.int32))
            x = mx.broadcast_to(self.embed(part)[None], (k, part.shape[0], self.d))
            h = body_forward(layers, norm_f, x, pst, last_only=True)
            mx.eval(h, pst)
        self.stats["prefill_tokens"] += len(ids) * k
        self.stats["prefill_seconds"] += time.perf_counter() - t0
        return h, [(mx.swapaxes(c, 1, 2), s) for c, s in pst]

    # ── the window and the routing ─────────────────────────────────────────────────────────────────
    def window_start(self, pos: int) -> int:
        """Where the state of position ``pos`` started from empty: 0 inside the first window, then the last restart minus one stride."""
        if pos < self.window:
            return 0
        return ((pos - self.window) // self.stride) * self.stride + self.window - self.stride

    def route_due(self, pos: int, turn_start: bool = False) -> bool:
        if self.k <= 1 or self.router is None or pos == 0:
            return False
        if self.routed_at < 0:                                     # the first choice. "window" is the measured convention (the seed
            return (turn_start and self.route_first == "prompt") or pos >= self.route_window   # alone until 256 tokens exist)
        if self.routed_on < self.route_window and pos >= self.route_window and self.cadence != "once":
            return True                                            # the first choice read less than the router's window: choose again
        if self.cadence == "once":
            return False
        if self.cadence == "turn":
            return turn_start and pos > self.routed_at
        return pos // int(self.cadence) > self.routed_at // int(self.cadence)

    def _boundary(self, pos: int) -> bool:
        """Does something other than a plain decode step have to happen before the token at index ``pos`` is drawn?"""
        if pos >= self.window and (pos - self.window) % self.stride == 0:
            return True
        return pos % 256 == 0 and self.route_due(pos)

    def choose(self, pos: int) -> tuple[list[str], np.ndarray, dict]:
        """The router's members for the text before ``pos`` and their log-weights."""
        if getattr(self.router, "reads_window", False):            # the Mamba router reads the window from its start, as it read a segment
            read = self.tokens[self.win_start:pos]
        else:
            read = self.tokens[max(0, pos - self.route_window):pos]
        names, scores = self.router.scores(read)
        order = np.argsort(-scores, kind="stable")
        if self.seed_slot == "forced":
            order = [0] + [int(i) for i in order if i != 0]
        pick, passed = [], []
        for i in order:                                            # the k best that can be had: a body that cannot be fetched is passed over
            if len(pick) >= self.k or not np.isfinite(scores[int(i)]):
                break
            if names[int(i)] == "seed" or names[int(i)] in self.members or self.ensure(names[int(i)]):
                pick.append(int(i))
            else:
                passed.append(names[int(i)])
        members = [names[i] for i in pick]
        z = scores[pick].astype(np.float64)
        logw = z - z.max() if self.weights == "router" else np.zeros(len(pick))
        w = np.exp(logw - np.log(np.exp(logw).sum()))
        return members, logw.astype(np.float32), {"pos": pos, "read": len(read), "members": members, "weights": [round(float(x), 3) for x in w], "passed_over": passed}

    def set_members(self, members: Sequence[str], logw, info: Optional[dict] = None, rebuild_all: bool = False) -> None:
        """Change the bodies in the mixture. A body that stays keeps its state; a new one reads the current window from
        the window's start (``rebuild_all``: every body does, as at a window restart)."""
        t0 = time.perf_counter()
        old = {m: i for i, m in enumerate(self.members)}
        new_stack = stack_bodies([self.get_body(m) for m in members])
        ctx = self.tokens[self.win_start:]
        fresh = [m for m in members if m not in old or rebuild_all]
        rows_h, rows_st = {}, {}
        if fresh and ctx:
            sub = stack_bodies([self.get_body(m) for m in fresh]) if len(fresh) < len(members) else new_stack
            h, st = self._prefill(sub, ctx)
            for j, m in enumerate(fresh):
                rows_h[m], rows_st[m] = h[j], [(c[j], s[j]) for c, s in st]
        zero = None
        hs, sts = [], []
        for m in members:
            if m in rows_h:
                hs.append(rows_h[m]); sts.append(rows_st[m])
            elif m in old and not rebuild_all:
                i = old[m]
                hs.append(self.h[i] if self.h is not None else None); sts.append([(c[i], s[i]) for c, s in self.states])
            else:                                                  # no text yet: an empty state
                if zero is None:
                    zero = self._zero_states(1)
                hs.append(None); sts.append([(c[0], s[0]) for c, s in zero])
        self.stack, self.members = new_stack, list(members)
        self.states = [(mx.stack([st[l][0] for st in sts]), mx.stack([st[l][1] for st in sts])) for l in range(new_stack["L"])]
        self.h = mx.stack(hs) if all(x is not None for x in hs) else None
        self.logw = mx.array(np.asarray(logw, dtype=np.float32))
        mx.eval(self.states, self.logw, *([self.h] if self.h is not None else []))
        dt = time.perf_counter() - t0
        self.stats["catchup_seconds"] += dt
        if info is not None:
            info = dict(info, new=[m for m in fresh if m not in old], seconds=round(dt, 3), caught_up_tokens=len(ctx) if fresh else 0)
            self.route_log.append(info)
            self.on_event(dict(info, event="route"))

    def reroute(self, turn_start: bool = False, force: bool = False) -> bool:
        """Ask the router when it is due. Returns True when it was asked."""
        if not (force or self.route_due(self.pos, turn_start)) or self.router is None or self.k <= 1:
            return False
        members, logw, info = self.choose(self.pos)
        self.routed_at, self.routed_on = self.pos, info["read"]
        self.stats["routes"] += 1
        if members == self.members:
            self.logw = mx.array(logw)
            info = dict(info, new=[], seconds=0.0, caught_up_tokens=0)
            self.route_log.append(info)
            self.on_event(dict(info, event="route"))
        else:
            self.set_members(members, logw, info)
        return True

    def _restart(self) -> None:
        """The periodic catch-up: every body's state rebuilt from empty over the last stride of tokens."""
        t0 = time.perf_counter()
        self.win_start = self.window_start(self.pos)
        self.h, self.states = self._prefill(self.stack, self.tokens[self.win_start:])
        self.stats["restarts"] += 1
        dt = time.perf_counter() - t0
        self.stats["catchup_seconds"] += dt
        self.on_event({"event": "restart", "pos": self.pos, "window_start": self.win_start, "seconds": round(dt, 3)})

    def _at_boundary(self, turn_start: bool = False) -> None:
        """What is due at the current position, in order: the window restart, then the router."""
        if self.window_start(self.pos) != self.win_start:
            if self.route_due(self.pos, turn_start):               # both at once: choose first, then every body reads the new window
                members, logw, info = self.choose(self.pos)
                self.routed_at, self.routed_on = self.pos, info["read"]
                self.stats["routes"] += 1
                self.win_start = self.window_start(self.pos)
                self.set_members(members, logw, info, rebuild_all=True)
                self.stats["restarts"] += 1
                self.on_event({"event": "restart", "pos": self.pos, "window_start": self.win_start, "seconds": self.route_log[-1]["seconds"]})
            else:
                self._restart()
        else:
            self.reroute(turn_start)

    # ── reading and writing ────────────────────────────────────────────────────────────────────────
    def feed(self, ids: Sequence[int]) -> None:
        """Read tokens (a prompt, a turn). The state after them is the same as if they had been decoded one by one."""
        ids = [int(i) for i in ids]
        if not ids:
            return
        self.tokens.extend(ids)
        if self.window_start(self.pos) != self.win_start:          # the span crossed a restart: only the last one matters
            self._at_boundary()
        else:
            self.h, self.states = self._prefill(self.stack, ids, self.states)

    def generate(self, max_new: int = 512, stop: Sequence[int] = (), turn_start: bool = True) -> Iterator[int]:
        """Draw tokens one by one. A stop token is yielded and not read: the caller feeds it with what follows.
        Step t + 1 is queued before token t is read (the mlx-lm pattern), except across a window restart or a re-route."""
        assert self.h is not None, "feed a prompt first"
        stop = set(int(s) for s in stop)
        if self.route_due(self.pos, turn_start):
            self.reroute(turn_start)
        tok = self._draw_first()
        n = 0
        t_last = time.perf_counter()
        while n < max_new:
            if self._boundary(self.pos + 1):                        # the token must be known before the state can be rebuilt
                t = int(tok.item())
                n += 1
                self._count(t_last); t_last = time.perf_counter()
                yield t
                if t in stop or n >= max_new:
                    if t not in stop:
                        self._consume(t)
                    return
                self._consume(t)
                t_last = time.perf_counter()                        # the catch-up is timed apart (stats["catchup_seconds"])
                tok = self._draw_first()
                continue
            nxt = self._fn("step")(tok, self.logw, self.key, self.recent, *self.stack["flat"], *self._flat_states())
            mx.async_eval(*nxt)
            t = int(tok.item())
            n += 1
            self._count(t_last); t_last = time.perf_counter()
            if t in stop:
                yield t
                return
            self.tokens.append(t)                                    # read before it is shown: a caller that stops listening
            tok, self.key, self.recent, self.h = nxt[0], nxt[1], nxt[2], nxt[3]     # leaves the state after the last shown token
            self._set_flat(nxt[4:])
            yield t
        # the budget ran out: ``tok`` was drawn and not shown; the state stands after the last shown token

    def _draw_first(self):
        """A token drawn from the hidden states of the last token read (after a prompt, a restart or a re-route)."""
        tok, self.key, self.recent = self._fn("first")(self.h, self.logw, self.key, self.recent)
        mx.async_eval(tok, self.key, self.recent)
        return tok

    def _count(self, t_last: float) -> None:
        self.stats["decode_tokens"] += 1
        self.stats["decode_seconds"] += time.perf_counter() - t_last

    def _consume(self, t: int) -> None:
        """Read one token outside the pipelined loop and do what is due after it."""
        self.tokens.append(t)
        if self.window_start(self.pos) != self.win_start:
            self._at_boundary()
        else:
            out = self._fn("advance")(mx.array(t, dtype=mx.int32), *self.stack["flat"], *self._flat_states())
            self.h = out[0]
            self._set_flat(out[1:])
            mx.eval(self.h, self.states)
            self.reroute()

    def tokens_per_second(self) -> float:
        s = self.stats
        return s["decode_tokens"] / s["decode_seconds"] if s["decode_seconds"] > 0 else 0.0


class BodyCache:
    """Loaded bodies, the most recently used kept in memory (about 60 MB each)."""

    def __init__(self, path_of: Callable[[str], str], dtype: str = "float16", keep: int = 12) -> None:
        self.path_of, self.dt, self.keep = path_of, DTYPES[dtype], int(keep)
        self.bodies: OrderedDict[str, dict] = OrderedDict()
        self.loads: list[tuple[str, float]] = []

    def __call__(self, name: str) -> dict:
        if name in self.bodies:
            self.bodies.move_to_end(name)
            return self.bodies[name]
        t0 = time.perf_counter()
        b = load_body(self.path_of(name), self.dt)
        self.loads.append((name, time.perf_counter() - t0))
        self.bodies[name] = b
        while len(self.bodies) > self.keep:
            self.bodies.popitem(last=False)
        return b
