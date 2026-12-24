"""The four-body pi engine on PyTorch, for measuring on rented nodes (PIMIX.md, part B step 6): the pi seed and the three experts a
router chooses, mixed in probability space with the router's weights or with the trained per-token combiner.

    eng = MixEngine.load("<bundle dir>", "<seed step dir>", ban=..., temperature=0.3)

A BUNDLE (``pi_harness/mix/export.py``) is ``spec.json`` + the router's file + the combiner's file. The engine is the interface of
``PiSession`` (``torch_engine.TorchEngine``): ``feed``, ``generate``, ``tokens``, ``pos``, ``reset``.

  ROUTE     at the start of the first assistant turn (``cadence`` "once"), or of every assistant turn ("turn"). The router reads the
            session from its first user turn (never the system prompt; the tf-idf router with read "read256" reads the first 256 tokens).
            A body that comes in reads the whole session first (state carried, as the bodies were post-trained).
  WEIGHTS   "router": fixed for the session, the router's. "combiner": ``soma_bptt/chat/combiner.py`` (the numpy form of
            ``grow.combiner2``) run token by token; only the assistant's tokens move it (those the engine drew, and those of earlier
            assistant turns when a session is read again, ``feed(ids, scored=...)``).
The experts are loaded READ ONLY from the research's snapshots, on demand, and share the seed's embedding/output layer."""
from __future__ import annotations

import fcntl
import json
import math
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np
import torch

from .torch_engine import TorchEngine
from .routing import routing_due, bundle_unreachable_bodies


def first_user(tokens: Sequence[int], im_start: int, user: Sequence[int]) -> int:
    """The position of the first ``<|im_start|>user`` (0 when there is none)."""
    n, u = len(tokens), list(user)
    for i in range(n - len(u)):
        if tokens[i] == im_start and list(tokens[i + 1:i + 1 + len(u)]) == u:
            return i
    return 0


class TfidfRouter:
    def __init__(self, ck: dict, tok, device) -> None:
        self.read, self.dev = ck["read"], device
        self.idf = ck["idf"].float().to(device)
        sd = ck["state"]
        self.w1, self.b1, self.w2, self.b2 = (sd[k].float().to(device) for k in ("0.weight", "0.bias", "2.weight", "2.bias"))
        self.im_start, self.user = tok.im_start, tok.encode("user\n")
        self.n_experts = self.w2.shape[0] - 1
        self.seed_class = True

    def scores(self, tokens: Sequence[int]):
        from soma_bptt.data.cluster import CONTENT_VOCAB, hash_bucket, tfidf_transform
        if self.read == "read256":
            ids = tokens[:256]
        elif self.read == "read_user":
            a = first_user(tokens, self.im_start, self.user)
            ids = tokens[a:a + 1024]
        else:                                                       # read_turn: the last 512 tokens, the system prompt left out
            a = first_user(tokens, self.im_start, self.user)
            ids = tokens[max(a, len(tokens) - 512):]
        t = torch.tensor(list(ids), device=self.dev, dtype=torch.long)
        counts = torch.zeros(self.idf.numel(), device=self.dev)
        counts.scatter_add_(0, hash_bucket(t, self.idf.numel()), (t < CONTENT_VOCAB).float())
        x = tfidf_transform(counts[None], self.idf)[0]
        z = torch.nn.functional.gelu(self.w1 @ x + self.b1) @ self.w2.t() + self.b2
        return float(z[0]), z[1:].cpu().numpy()


class MambaRouter:
    def __init__(self, ck: dict, seed_model, tok, device, head: str) -> None:
        from soma_bptt.model.soma import SomaLM
        self.dev = device
        self.model = SomaLM(seed_model.cfg).to(device)
        self.model.load_state_dict(seed_model.state_dict(), strict=True)
        missing, unexpected = self.model.load_state_dict({k: v.float().to(device) for k, v in ck["body"].items()}, strict=False)
        assert not unexpected, unexpected
        self.model.embed = seed_model.embed                         # one embedding/output layer in memory
        self.model.eval()
        self.gain_slots = sum(str(h).startswith("replacement_gain_") for h, _ in ck["heads"]) if head == "replacement_gain" else 0
        o = 0
        for h, c in ck["heads"]:
            if h == head or (self.gain_slots and h == "replacement_gain_0"):
                break
            o += c
        else:
            raise ValueError(head)
        if self.gain_slots:
            c *= self.gain_slots
        self.W, self.b = ck["head"]["weight"][o:o + c].float().to(device), ck["head"]["bias"][o:o + c].float().to(device)
        self.seed_class = head == "nll_seed"
        self.n_experts = c // self.gain_slots if self.gain_slots else c - int(self.seed_class)
        self.tok = tok
        self.im_start, self.user = tok.im_start, tok.encode("user\n")
        self.read = "session"                                       # spec router.read "last_user": from the last user turn (ROUNDS.md rlast)

    @torch.no_grad()
    def scores(self, tokens: Sequence[int]):
        from .mac import router_context_ids
        ctx = router_context_ids(tokens, self.tok, read=self.read)
        ids = np.asarray(ctx, dtype=np.int64)[None]
        x = torch.from_numpy(ids).to(self.dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.dev).startswith("cuda")):
            h = self.model(x, tokens_cpu=ids).hidden[0, -1].float()
        z = (self.W @ h + self.b).cpu().numpy()
        if self.gain_slots:
            from pi_harness.mix.gain import slot_scores
            z = slot_scores(z.reshape(self.gain_slots, self.n_experts))
        return (float(z[0]), z[1:]) if self.seed_class else (None, z)


class ProbeRouter:
    """The probe of ``mix/rzoo.py`` (PIMIX.md section 13): a two-layer network on the SEED's own final hidden states at the end of
    the read: the mean of the trailing 64 states since the first user turn, and the last one. No body pass of its own: the engine
    keeps the seed's last 64 hidden states (``MixEngine.hbuf``)."""

    def __init__(self, ck: dict, tok) -> None:
        self.w = {k: v.float().numpy() for k, v in ck["state"].items()}
        self.im_start, self.user = tok.im_start, tok.encode("user\n")
        self.seed_class = False
        self.n_experts = self.w["f.2.weight"].shape[0] - 1
        self.engine = None

    def scores(self, tokens: Sequence[int]):
        a = first_user(tokens, self.im_start, self.user)
        buf = [h for p, h in self.engine.hbuf if p >= a]
        last = self.engine.hbuf[-1][1]
        mean = np.mean(buf, axis=0) if buf else np.zeros_like(last)
        x = np.concatenate([mean, last]).astype(np.float32)
        mu, var = x.mean(), x.var()
        x = (x - mu) / np.sqrt(var + 1e-5) * self.w["ln.weight"] + self.w["ln.bias"]
        y = x @ self.w["f.0.weight"].T + self.w["f.0.bias"]
        y = 0.5 * y * (1.0 + np.vectorize(math.erf)(y / math.sqrt(2.0)))                       # GELU
        z = y @ self.w["f.2.weight"].T + self.w["f.2.bias"]
        return None, z[1:]                                               # (the first output is the seed's, never trained with the hard label)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _silu(x):
    return x * _sigmoid(x)


def comb_scores(c, st: dict, ent: np.ndarray, lmax: np.ndarray, ctx: Optional[np.ndarray]):
    """One token of ``chat.combiner.Combiner.sequence``: (scores (M,), the recurrent state after it)."""
    means = st["y"].astype(np.float64) * c.norm(st["cnt"])[None, None, :]
    X = c.raw_features(means, st["last"].astype(np.float64), st["cnt"], st["lw"].astype(np.float64), ent, lmax)
    x = c.inputs(X.astype(np.float32), ctx)
    w = c.w
    e = _silu(x @ w["a.0.weight"].T + w["a.0.bias"])
    if c.kind == "mlp":
        z, h = e, st["gh"]
    else:
        H = c.H
        gi = e @ w["gru.weight_ih_l0"].T + w["gru.bias_ih_l0"]
        gh = st["gh"] @ w["gru.weight_hh_l0"].T + w["gru.bias_hh_l0"]
        r = _sigmoid(gi[:, :H] + gh[:, :H])
        u = _sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
        n = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        h = ((1.0 - u) * n + u * st["gh"]).astype(np.float32)
        z = np.concatenate([e, h], axis=-1)
    zz = np.concatenate([z, np.broadcast_to(z.mean(axis=0, keepdims=True), z.shape)], axis=-1)
    s = (_silu(zz @ w["b.0.weight"].T + w["b.0.bias"]) @ w["b.2.weight"].T + w["b.2.bias"])[:, 0]
    return s.astype(np.float64), h


def comb_observe(c, st: dict, h: np.ndarray, lp_tok: np.ndarray, lmax: np.ndarray) -> None:
    sig = c.signals(lp_tok[None], lmax[None])[0]
    st["y"] = (st["y"].astype(np.float64) * c.rates[None, None, :] + sig[..., None]).astype(np.float32)
    st["last"] = sig.astype(np.float32)
    st["cnt"] = float(st["cnt"]) + 1.0
    st["gh"] = h


class MixEngine(TorchEngine):
    takes_scored = True

    def __init__(self, seed_model, spec: dict, router, combiner, snaps: Path, parent_dir: str, fetch=None, cache: int = 6, reroute_every=None, **kw) -> None:
        self.seed_model, self.spec, self.router, self.comb = seed_model, spec, router, combiner
        self.reroute_every = int(spec.get("reroute_every", 2048) if reroute_every is None else reroute_every)
        if self.reroute_every < 0:
            raise ValueError("reroute_every must be nonnegative")
        self.hidden_mix = spec.get("mix_space") == "hidden"
        self.sparse_cache = None                                    # optional callable(tokens) -> (ids, delta, gamma) added in logit space before softmax
        self.hidden_align = None                                    # optional (a, c) per-expert affine alignment into the seed's frame
        self.corr = None                                            # the logit correction (runtime/corr.py), when the bundle has one
        self.E = seed_model.head_weight().detach()                  # the frozen output embedding every body shares
        self.k, self.cadence, self.weights = int(spec.get("k", 3)), spec.get("cadence", "once"), spec.get("weights", "router")
        from .state_contract import StateContract
        self.contract = StateContract(
            window=int(spec.get("window", 0)) if self.hidden_mix else 0,
            stride=int(spec.get("stride", 2048)),
            cadence=self.cadence,
            reroute_every=self.reroute_every,
        )
        self.names, self.keys = list(spec["experts"]), dict(zip(spec["experts"], spec["expert_keys"]))
        self.seed_weight = float(spec.get("router_seed_weight") or 0.95)
        self.snaps, self.parent_dir, self.fetch, self.cache = Path(snaps), parent_dir, fetch, int(cache)
        self.pool: OrderedDict = OrderedDict()
        self._h = None
        seed_model.norm_f.register_forward_hook(lambda m, i, o: setattr(self, "_h", o))
        super().__init__([seed_model], None, **kw)
        self.stats.update({"routes": 0, "catchup_seconds": 0.0, "catchup_tokens": 0, "loads": 0})

    @classmethod
    def load(cls, bundle: str, seed_dir: str, device: str = "cuda", snaps: str = "", fetch=None, **kw) -> "MixEngine":
        from safetensors.numpy import load_file  # noqa: F401  (the combiner's reader needs it)
        from soma_bptt.chat.combiner import Combiner
        from soma_bptt.data.tokenizer import get_tokenizer
        from soma_bptt.grow.evalcache import load_model
        snaps = snaps or os.environ.get("MAMBANEST_PI_SNAPS", "/workspace/pi_experts")
        b = Path(bundle)
        spec = json.loads((b / "spec.json").read_text())
        missing = bundle_unreachable_bodies(b)
        if missing:
            raise ValueError("Router cannot select bundle bodies: " + ", ".join(missing) + "; mark intentional exceptions forced_only")
        seed = load_model(seed_dir, device=device)[0]
        st = json.loads((Path(seed_dir) / "state.json").read_text())
        parent = st.get("body_only") or seed_dir
        if fetch is None and os.environ.get("MAMBANEST_BODY_LINKS"):
            from .server import fetch_from_links, read_links
            _links = read_links(os.environ["MAMBANEST_BODY_LINKS"])

            def fetch(key, d):
                rel = key[3:] if key.startswith("pi:") else key
                if not fetch_from_links(_links, rel, d):
                    raise FileNotFoundError(f"body {key}: not in {snaps} and not in MAMBANEST_BODY_LINKS")
                if (Path(d) / "state.json").exists():
                    bs = json.loads((Path(d) / "state.json").read_text())
                    if key.startswith("pi:") or not bs.get("body_only"):
                        bs["body_only"] = parent
                        (Path(d) / "state.json").write_text(json.dumps(bs, indent=1))
        tok = get_tokenizer()
        ck = torch.load(b / spec["router"]["file"], map_location="cpu", weights_only=False)
        kind = spec["router"]["kind"]
        router = TfidfRouter(ck, tok, device) if kind == "tfidf" else ProbeRouter(ck, tok) if kind == "probe" else MambaRouter(ck, seed, tok, device, spec["router"]["head"])
        if kind == "mamba":
            router.read = spec["router"].get("read", "session")
        if spec.get("combiner", {}).get("kind") == "hidden":
            from .aligned_gru import load_hidden_combiner
            comb_ck = torch.load(b / spec["combiner"]["file"], map_location="cpu", weights_only=False)
            comb = load_hidden_combiner(comb_ck, expected_body_keys=spec.get("expert_keys")).to(device).eval()
        else:
            comb = Combiner(b / spec["combiner"]["file"], spec["combiner"]["info"]) if spec.get("combiner") else None
        if spec.get("mix_space") == "hidden" and (spec.get("gate") or spec.get("correction") or (comb is not None and not isinstance(comb, torch.nn.Module))):
            raise ValueError('hidden mixtures require hidden-only combiners and cannot use legacy probability gates/corrections')
        eng = cls(seed, spec, router, comb, Path(snaps), parent, fetch, device=device, **kw)
        if spec.get("correction"):
            from .corr import Correction
            eng.corr = Correction.load(b / spec["correction"]["file"], spec["correction"])
            assert comb is not None and eng.corr.n_in == comb.n_in, "the correction reads the combiner's inputs"
        if kind == "probe":
            router.engine = eng
        if spec.get("repl"):                                        # keep-or-replace: a second Mamba router over all classes picks the last slot
            ck2 = torch.load(b / spec["repl"]["file"], map_location="cpu", weights_only=False)
            eng.router2 = MambaRouter(ck2, seed, tok, device, spec["repl"]["head"])
        if spec.get("gate"):                                        # the router's turn-kind head (PIMIX.md section 18)
            eng.gate = {k: (torch.as_tensor(v, dtype=torch.float32, device=device) if hasattr(v, "shape") else v) for k, v in torch.load(b / spec["gate"]["file"], map_location="cpu", weights_only=False).items()}
            keys = spec["expert_keys"]
            eng.ggroup = np.asarray(["tx" if k.startswith(("pi:pi-tx3", "pi:pi-tx4")) else ("self" if k.startswith("pi:pi-self-1") else ("research" if not k.startswith("pi:") else "research_pi")) for k in keys])
            eng.galways = [spec["experts"].index(n) for n in eng.gate.get("words_always", []) if n in spec["experts"]]
            eng.tc = tok.tool_call
        return eng

    # ── bodies ─────────────────────────────────────────────────────────────────────────────────────
    def _expert(self, name: str):
        if name in self.pool:
            self.pool.move_to_end(name)
            return self.pool[name]
        from soma_bptt.grow.evalcache import load_model
        d = self.snaps / self.keys[name]
        self.snaps.mkdir(parents=True, exist_ok=True)
        with open(self.snaps / ".lock", "w") as lock:              # several servers of a node share the folder
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (d / "state.json").exists() and self.fetch is not None:
                self.fetch(self.keys[name], d)
        m = load_model(str(d), self.parent_dir, self.device)[0]
        m.embed = self.seed_model.embed
        m.cfg.route_every = 0
        m.eval()
        self.pool[name] = m
        self.stats["loads"] += 1
        while len(self.pool) > self.cache:
            old = next(n for n in self.pool if n not in self.members)
            del self.pool[old]
            torch.cuda.empty_cache()
        return m

    def reset(self) -> None:
        self.tokens: list = []
        self.scored: list = []
        self.models = [self.seed_model]
        self.members = ["seed"]
        self.dec = [self.seed_model.init_decode(1, self.device, forced_set=0)]
        self.lps = None                                             # (M, V) every member's log-probabilities of the next token
        self.lp = None
        self.ent = self.lmax = self.hseed = None
        self.hist: dict = {"seed": {}}                              # name -> {position: (lp of the true token, entropy, top lp)} at scored positions
        self.ctx: dict = {}
        self.cstate = None
        self._h_gh = None
        self._aligned_prediction = None
        self._comb_members = None
        self.pending = None
        self.logw = torch.zeros(1, device=self.device)
        self.routed_at = -1
        self.hbuf: list = []                                        # (position, the seed's final hidden state after it), the last 64
        self.comb_w: list = []
        self.comb_sum, self.comb_n = None, 0               # the combiner's weights summed per member since the last read of comb_mean()
        self.corr_log = {"tokens": 0, "union": 0, "abs_delta": 0.0, "changed_top": 0}
        self.reseed()

    def _comb_on(self) -> bool:
        return not self.hidden_mix and self.comb is not None and self.weights == "combiner" and len(self.models) > 1

    def _stats_of(self, lps):
        return (-(lps.exp() * lps).sum(-1)).cpu().numpy().astype(np.float64), lps.max(-1).values.cpu().numpy().astype(np.float64)

    def _scores(self, c):
        """What the weights of this token are made of: (scores (M,), the recurrent state after it[, z]) from the combiner, or from the
        correction's own network when the bundle has one."""
        if self.corr is None:
            return comb_scores(self.comb, self.cstate, self.ent, self.lmax, c)
        st, cb = self.cstate, self.comb
        means = st["y"].astype(np.float64) * cb.norm(st["cnt"])[None, None, :]
        X = cb.raw_features(means, st["last"].astype(np.float64), st["cnt"], st["lw"].astype(np.float64), self.ent, self.lmax)
        logw, z, h2 = self.corr.advance(cb.inputs(X.astype(np.float32), c), st["gh"])
        return logw, h2, z

    def _ctx_now(self):
        if self.comb is None or not self.comb.ctx_dims or self.hseed is None:
            return None
        return self.comb.context(self.hseed)

    @torch.no_grad()
    def _step(self, t: int, scored: bool = False) -> None:
        p = len(self.tokens)
        if self.hidden_mix:
            x = torch.tensor([t], device=self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
                self.lps = torch.stack([m.step(x, d, return_hidden=True)[0].float() for m, d in zip(self.models, self.dec)])
            self.hseed = self.lps[0].cpu().numpy()
            self.hbuf.append((p, self.hseed)); del self.hbuf[:-64]
            self.tokens.append(int(t)); self.scored.append(bool(scored))
            return
        if scored and self.lps is not None:                         # what every member said about this token, before it is read
            lp_tok = self.lps[:, t].cpu().numpy().astype(np.float64)
            for i, name in enumerate(self.members):
                self.hist[name][p] = (float(lp_tok[i]), float(self.ent[i]), float(self.lmax[i]))
            c = self._ctx_now()
            if c is not None:
                self.ctx[p] = c
            if self._comb_on() and self.cstate is not None:
                if self.pending is None:
                    self.pending = self._scores(c)
                comb_observe(self.comb, self.cstate, self.pending[1], lp_tok, self.lmax)
        self.pending = None
        x = torch.tensor([t], device=self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            rows = [torch.log_softmax(m.step(x, d).float()[0], -1) for m, d in zip(self.models, self.dec)]
        self.hseed = self._h[0].float().cpu().numpy() if self._h is not None else None
        if self.hseed is not None:
            self.hbuf.append((p, self.hseed.reshape(-1, self.hseed.shape[-1])[-1]))
            del self.hbuf[:-64]
        self.lps = torch.stack(rows)
        self.ent, self.lmax = self._stats_of(self.lps)
        self.tokens.append(int(t))
        self.scored.append(bool(scored))

    def feed(self, ids: Sequence[int], scored: Optional[Sequence] = None) -> None:
        for i, t in enumerate(ids):
            self._step(int(t), bool(scored[i]) if scored is not None else False)
        self.stats["prefill_tokens"] += len(ids)

    # ── routing ────────────────────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def _catch_up(self, name: str):
        """A body that comes in reads the current state window (per StateContract); its view of scored tokens is kept for legacy combiners."""
        m = self._expert(name)
        d = m.init_decode(1, self.device, forced_set=0)
        hist, row = {}, None
        n = len(self.tokens)
        start, prefix = self.contract.catchup_slice(self.tokens, n)
        for off_p, t in enumerate(prefix):
            p = start + off_p
            x = torch.tensor([t], device=self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
                lg = m.step(x, d, return_hidden=True) if self.hidden_mix else m.step(x, d)
            if self.hidden_mix:
                row = lg.float()[0]
                continue
            nxt = p + 1
            if nxt == n or self.scored[nxt]:
                row = torch.log_softmax(lg.float()[0], -1)
                if nxt < n:
                    hist[nxt] = (float(row[self.tokens[nxt]]), float(-(row.exp() * row).sum()), float(row.max()))
        self.stats["catchup_tokens"] += len(prefix)
        return m, d, row, hist

    def _route(self) -> None:
        t0 = time.perf_counter()
        z_seed, z = self.router.scores(self.tokens)
        if len(z) < len(self.names):                                # experts added to the pool after the router was fitted (a words expert):
            z = np.concatenate([z, np.full(len(self.names) - len(z), -np.inf)])     # the router never chooses them by itself
        self.gate_act = None
        if getattr(self, "gate", None) is not None and self.hseed is not None:
            G = self.gate
            h = torch.as_tensor(self.hseed.reshape(-1)[-G["mu"].numel():], dtype=torch.float32, device=self.device)
            g = float(torch.sigmoid(((h - G["mu"]) / G["sd"]) @ G["w"] + G["b"]))
            if g < 0.5 - G["margin_words"]:
                self.gate_act = ("words", g)
                if G.get("condition", 1):                           # words: the untouched library experts (not the pi-trained copies), and the
                    keep = self.ggroup == "research"                # words experts always among the three
                    if G.get("words_group", "research") == "research+pi":
                        keep = keep | (self.ggroup == "research_pi")
                    z = np.where(keep, z, -np.inf)
                    if self.galways:
                        z = z.copy(); z[self.galways] = float(np.max(z[np.isfinite(z)])) + 1.0
            elif g > 0.5 + G["margin_call"]:
                self.gate_act = ("call", g)
                z = np.where(self.ggroup == "tx", z, -np.inf) if G.get("condition", 1) else z
            self.gate_first = self.gate_act is not None
        selectable = np.flatnonzero(np.isfinite(z))
        if selectable.size < self.k:
            raise ValueError(f'router can select only {selectable.size} bodies for k={self.k}; forced-only bodies cannot fill automatic slots')
        top = selectable[np.argsort(-z[selectable], kind="stable")[:self.k]]
        zt = z[top].astype(np.float64)                              # the base router's values (a replaced slot keeps its value, as mix/comb.py mamba:repl)
        self.replaced = None
        if getattr(self, "router2", None) is not None:              # keep-or-replace (PIMIX 18.16): the second router's top class takes the last slot
            _, z2 = self.router2.scores(self.tokens)
            c = int(np.argmax(z2))
            if c not in top:
                top = top.copy()
                self.replaced = (self.names[int(top[-1])], self.names[c])
                top[-1] = c
        names = [self.names[int(i)] for i in top]
        if z_seed is not None:
            lw = np.concatenate([[z_seed], zt])
            lw = lw - lw.max() - math.log(np.exp(lw - lw.max()).sum())
        else:
            le = zt - zt.max() - math.log(np.exp(zt - zt.max()).sum())
            if isinstance(self.router, ProbeRouter):                # as its combiner was trained (mix/rzoo.py --hard): the experts share the rest equally
                le = np.full(len(zt), -math.log(len(zt)))
            lw = np.concatenate([[math.log(self.seed_weight)], le + math.log(1.0 - self.seed_weight)])
        old = dict(zip(self.members, zip(self.models, self.dec, range(len(self.members)))))
        models, decs, rows, new = [self.seed_model], [self.dec[0]], [self.lps[0]], []
        self.members = ["seed"] + names                             # (the pool keeps these while it trims)
        for name in names:
            if name in old:
                m, d, i = old[name]
                models.append(m); decs.append(d); rows.append(self.lps[i])
            else:
                m, d, row, hist = self._catch_up(name)
                self.hist[name] = hist
                models.append(m); decs.append(d); rows.append(row)
                new.append(name)
        for name in list(self.hist):
            if name not in self.members:
                del self.hist[name]
        self.models, self.dec, self.lps = models, decs, torch.stack(rows)
        if not self.hidden_mix:
            self.ent, self.lmax = self._stats_of(self.lps)
        self.logw = torch.tensor(lw, device=self.device, dtype=torch.float32)
        self.pending = None
        if self.hidden_mix:
            from .aligned_gru import AlignedGRUCombiner
            if isinstance(self.comb, AlignedGRUCombiner):
                if self.contract.should_reset_combiner(self._comb_members, self.members):
                    self._h_gh = None
                self._comb_members = tuple(self.members)
        if not self.hidden_mix and self.comb is not None and self.weights == "combiner":   # the combiner's state over the scored tokens so far, with these members
            pos = [p for p in sorted(self.hist["seed"]) if all(p in self.hist[n] for n in self.members)]
            arr = np.asarray([[self.hist[n][p] for n in self.members] for p in pos], dtype=np.float64).reshape(len(pos), len(self.members), 3)
            ctx = np.stack([self.ctx[p] for p in pos]) if (pos and self.comb.ctx_dims) else np.zeros((len(pos), self.comb.ctx_dims), np.float32)
            _, self.cstate = self.comb.sequence(arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], lw.astype(np.float32), ctx)
            if self.corr is not None:                               # the correction's network keeps its own recurrent state
                self.cstate["gh"] = self.corr.state(self.comb, arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], lw.astype(np.float32), ctx)
        dt = time.perf_counter() - t0
        self.routed_at = self.pos
        self.stats["routes"] += 1
        self.stats["catchup_seconds"] += dt
        w = np.exp(lw)
        self.route_log.append({"pos": self.pos, "members": list(self.members), "weights": [round(float(x), 3) for x in w], "new": new, "seconds": round(dt, 3),
                               "gate": [self.gate_act[0], round(self.gate_act[1], 3)] if getattr(self, "gate_act", None) else None,
                               "replaced": getattr(self, "replaced", None)})

    def comb_mean(self) -> dict:
        """The combiner's mean weight per member over the tokens written since the last call (logged per answer); {} without a combiner."""
        if self.comb_sum is None or not self.comb_n:
            return {}
        out = {n: round(float(x / self.comb_n), 3) for n, x in zip(self.members, self.comb_sum)}
        self.comb_sum, self.comb_n = None, 0
        return out

    def _gate_w(self, logw):
        """The first token of a turn the head is confident about: each member's weight times q**beta, q = its probability of agreeing
        with the head (g * P(call) + (1 - g) * (1 - P(call)))."""
        if not getattr(self, "gate_first", False):
            return logw
        g, beta = self.gate_act[1], float(self.gate["beta"])
        p = torch.exp(self.lps[:, self.tc].float())
        q = (g * p + (1 - g) * (1 - p)).clamp(min=1e-6)
        lw = logw + beta * torch.log(q)
        return lw - torch.logsumexp(lw, 0)

    @torch.no_grad()
    def _mix(self):
        if self.hidden_mix:
            from .aligned_gru import AlignedGRUCombiner, resolve_member_ids
            hs = self.lps
            gt_cache = None
            c_ids_gru = c_probs_gru = None
            if isinstance(self.comb, AlignedGRUCombiner) and self.weights == "combiner":
                prediction_key = (len(self.tokens), tuple(self.members))
                cached = getattr(self, "_aligned_prediction", None)
                if cached is not None and cached[0] == prediction_key:
                    return cached[1]
                if self.contract.window:
                    raise ValueError("aligned GRU runtime window restarts are not implemented")
                body_ids = resolve_member_ids(self.members, self.names, self.comb.n_bodies)
                if self.contract.should_reset_combiner(self._comb_members, self.members):
                    self._h_gh = None
                self._comb_members = tuple(self.members)
                c_ctx = None
                cache_prov = getattr(self, "cache_provider", None)
                if self.comb.has_cache and cache_prov is None:
                    raise ValueError("cache checkpoint requires cache_provider")
                if self.comb.has_cache and cache_prov is not None:
                    c_ids_gru, c_probs_gru, c_ctx = cache_prov(self.tokens)
                h, _, self._h_gh, gt_cache = self.comb.step(hs, body_ids, gh=self._h_gh, cache_ctx=c_ctx)
            else:
                if self.hidden_align is not None and len(self.members) > 1:
                    a_tab, c_tab = self.hidden_align
                    hs = hs.clone()
                    for s_i, name in enumerate(self.members[1:], start=1):
                        if name not in self.names:
                            raise ValueError(f"unknown expert id {name!r} not in bundle experts")
                        b_i = self.names.index(name)
                        hs[s_i] = hs[s_i] * torch.exp(a_tab[b_i]) + c_tab[b_i]
                if self.comb is not None and self.weights == 'combiner':
                    if getattr(self.comb, "arch", "") == "set_mlp":
                        b_ids = resolve_member_ids(self.members, self.names, self.comb.n_bodies) if getattr(self.comb, "has_align", False) else None
                        h = self.comb(hs, logw=self.logw, body_ids=b_ids)
                    else:
                        h = self.comb(hs)
                else:
                    h = (self.logw.exp()[:, None] * hs).sum(0)
            logits = h @ self.E.float().T
            if gt_cache is not None and c_ids_gru is not None and c_probs_gru is not None:
                ids_t = torch.as_tensor(c_ids_gru, dtype=torch.long, device=logits.device).reshape(-1)
                cp_t = torch.as_tensor(c_probs_gru, dtype=torch.float32, device=logits.device).reshape(-1)
                valid = (ids_t >= 0) & (ids_t < logits.shape[-1])
                if valid.any():
                    delta_t = self.comb.cache_logit_delta(cp_t[valid], gt_cache)
                    logits = logits.clone()
                    logits.index_add_(0, ids_t[valid], delta_t)
            if self.sparse_cache is not None:
                c_ids, c_delta, c_gamma = self.sparse_cache(self.tokens)
                if c_ids is not None and c_delta is not None and float(c_gamma) != 0.0:
                    ids_t = torch.as_tensor(c_ids, dtype=torch.long, device=logits.device).reshape(-1)
                    d_t = torch.as_tensor(c_delta, dtype=logits.dtype, device=logits.device).reshape(-1) * float(c_gamma)
                    valid = (ids_t >= 0) & (ids_t < logits.shape[-1])
                    if valid.any():
                        logits = logits.clone()
                        logits.index_add_(0, ids_t[valid], d_t[valid])
            result = torch.log_softmax(logits, -1)
            if isinstance(self.comb, AlignedGRUCombiner) and self.weights == "combiner":
                self._aligned_prediction = (prediction_key, result)
            return result
        if len(self.models) == 1:
            return self.lps[0]
        if self._comb_on() and self.cstate is not None:
            c = self._ctx_now()
            self.pending = self._scores(c)
            s = self.pending[0]
            lw = s - s.max() - math.log(np.exp(s - s.max()).sum())
            self.comb_w.append(float(np.exp(lw[0])))
            ew = np.exp(lw)
            if self.comb_sum is None or len(self.comb_sum) != len(ew):
                self.comb_sum, self.comb_n = np.zeros(len(ew)), 0
            self.comb_sum += ew; self.comb_n += 1
            logw = self._gate_w(torch.tensor(lw, device=self.device, dtype=torch.float32))
            if self.corr is not None:                               # the union of the bodies' most likely tokens, corrected; the rest rescaled
                mix = torch.logsumexp(self.lps + logw[:, None], 0)
                uid = torch.unique(self.lps.topk(self.corr.union, dim=-1).indices.reshape(-1))
                d = self.corr.delta(self.pending[2], c if c is not None else np.zeros(0, np.float32), lw, self.lps[:, uid].float().cpu().numpy(), self.E[uid].float().cpu().numpy())
                dt = torch.tensor(d, device=self.device, dtype=torch.float32)
                mu = mix[uid]
                grow = (mu.exp() * torch.expm1(dt)).sum().clamp(min=-0.999999)
                out = mix.clone()
                out[uid] = mu + dt
                out = out - torch.log1p(grow)
                cl = self.corr_log
                cl["tokens"] += 1; cl["union"] += int(uid.numel()); cl["abs_delta"] += float(np.abs(d).mean()); cl["changed_top"] += int(int(out.argmax()) != int(mix.argmax()))
                return out
        else:
            logw = self._gate_w(self.logw)
        return torch.logsumexp(self.lps + logw[:, None], 0)

    def generate(self, max_new: int = 512, stop: Sequence[int] = (), turn_start: bool = True) -> Iterator[int]:
        assert self.lps is not None, "feed a prompt first"
        if self.k > 0 and self.contract.route_due(self.pos, self.routed_at, turn_start):
            self._route()
        stop = set(int(s) for s in stop)
        for _ in range(max_new):
            if self.k > 0 and self.contract.route_due(self.pos, self.routed_at):
                self._route()
            t0 = time.perf_counter()
            self.lp = self._mix()
            self.gate_first = False                                  # the head acts on the turn's first token only
            t = self._pick()
            if t in stop:
                self.stats["decode_tokens"] += 1
                self.stats["decode_seconds"] += time.perf_counter() - t0
                yield t
                return
            self._step(t, scored=True)
            self.stats["decode_tokens"] += 1
            self.stats["decode_seconds"] += time.perf_counter() - t0
            yield t
