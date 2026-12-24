"""MLX decoder for the spec v1.0 mixture of models: a library of N assembly exports on disk, routing per segment by the
tf-idf labeller (top-k), the k bodies run as one batched op with carried states, sum-of-logits mixture through the seed's
shared head (spec v1.0 sections 5 and 8).

    python -m soma_bptt.mlx.assembly_decode --library library --k 2 --eval_nll 4 --data_dir data/shards --seq_len 1024 \\
        [--oracle_routing] [--quant 4] [--head_bits 8] [--window 256] [--mix_temp 0.05] [--json out.json]
    python -m soma_bptt.mlx.assembly_decode --library library --k 2 --max_new 64

Routing: a segment starts at <|segment|>, at position 0 and every ``route_every`` tokens; its label set is decided from its
first ``window`` tokens (lazy switch: the previous assemblies generate the stale tokens, counted) or, with
``--oracle_routing``, at the boundary from the teacher-forced tokens ahead (= ``train/members_eval.py`` with the same window
and mix_temp, for the parity check). The state of every resident assembly restarts at a boundary when the model was trained
with ``reset_state_at_boundaries`` (it mirrors ``SomaLM.step``). The window-attention ring is the torch one: oldest first,
visibility channel on the keys. Cold assemblies start from zero states; an LRU of ``max_resident`` keeps weights and states.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

os.environ.setdefault("MLX_METAL_GPU_ARCH", "applegpu_g16g")
import mlx.core as mx  # noqa: E402

from . import prefill as fast_prefill  # noqa: E402

HASH_MULT, MASK32 = 0x9E3779B1, (1 << 32) - 1


# ── routing labeller (numpy port of data/cluster.py) ─────────────────────────────────────────────
class Labeller:
    def __init__(self, npz_path: str):
        z = np.load(npz_path)
        self.idf, self.centroids = z["idf"].astype(np.float32), z["centroids"].astype(np.float32)
        self.n_buckets, self.content_vocab = int(z["n_buckets"]), int(z["content_vocab"])
        self.shift = 32 - (self.n_buckets.bit_length() - 1)
        self.K = self.centroids.shape[0]

    def similarity(self, ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64)
        if self.content_vocab >= 0:
            ids = ids[ids < self.content_vocab]
        b = ((ids * HASH_MULT) & MASK32) >> self.shift
        counts = np.bincount(b, minlength=self.n_buckets).astype(np.float32)
        tot = counts.sum()
        if tot <= 0:
            return np.zeros(self.K, dtype=np.float32)
        x = (counts / tot) * self.idf
        x = x / max(float(np.linalg.norm(x)), 1e-12)
        return self.centroids @ x

    def topk(self, ids: np.ndarray, k: int, temp: float):
        sim = self.similarity(ids)
        top = np.argsort(-sim)[:k]
        s = sim[top] / max(temp, 1e-6)
        w = np.exp(s - s.max()); w /= w.sum()
        return [int(i) for i in top], w.astype(np.float32)


# ── weights ──────────────────────────────────────────────────────────────────────────────────────
def qlin(w: mx.array, bits: int):
    """w (out, in) -> ("q", wq, scales, biases, bits) or ("d", w)."""
    if bits:
        wq, sc, bi = mx.quantize(w, group_size=64, bits=bits)
        return ("q", wq, sc, bi, bits)
    return ("d", w)


def apply(lin, x):
    """Batched over a leading axis when the weight has one: x (..., in) -> (..., out)."""
    if lin[0] == "q":
        return mx.quantized_matmul(x, lin[1], lin[2], lin[3], transpose=True, group_size=64, bits=lin[4])
    return x @ mx.swapaxes(lin[1], -1, -2)


def stack_lin(lins):
    if lins[0][0] == "q":
        return ("q", mx.stack([l[1] for l in lins]), mx.stack([l[2] for l in lins]), mx.stack([l[3] for l in lins]), lins[0][4])
    return ("d", mx.stack([l[1] for l in lins]))


def rms(x, w, eps):
    xf = x.astype(mx.float32)
    return (xf * mx.rsqrt((xf * xf).mean(-1, keepdims=True) + eps)).astype(x.dtype) * w


class AssemblyDecoder:
    def __init__(self, library: str, k: int = 4, quant: int = 4, head_bits: int = 8, window: int = 256, mix_temp: float = 0.05,
                 max_resident: int = 64, dtype=mx.float32):
        self.lib = Path(library)
        self.meta = json.loads((self.lib / "config.json").read_text())
        self.cfg = cfg = self.meta["model"]
        self.k, self.quant, self.window, self.mix_temp, self.max_resident, self.dtype = k, quant, window, mix_temp, max_resident, dtype
        self.lab = Labeller(str(self.lib / self.meta["cluster"]))
        self.N = int(self.meta["n_assemblies"])
        assert self.lab.K == self.N
        seed = mx.load(str(self.lib / self.meta["seed"] / "trunk.safetensors"))
        self.embed = seed["embed.weight"].astype(dtype)
        self.head = qlin(self.embed, head_bits)
        self.head_bytes = sum(t.nbytes for t in self.head[1:] if isinstance(t, mx.array))
        self.d, self.L, self.eps = cfg["d_model"], cfg["n_blocks"], cfg["norm_eps"]
        self.kinds = self._kinds(cfg)
        self.din, self.hd, self.ds, self.dconv = cfg["d_model"] * cfg["expand"], cfg["headdim"], cfg["d_state"], cfg["d_conv"]
        self.nh = self.din // self.hd
        self.conv_dim = self.din + 2 * self.ds
        self.W, self.nkv, self.ahd = cfg.get("swa_window", 4096), cfg.get("swa_kv_heads", 2), cfg.get("swa_head_dim", 64)
        self.nq = self.d // self.ahd
        self.ghd = cfg.get("gdn_head_dim", 64); self.gH = self.d // self.ghd                 # Gated DeltaNet heads
        self.reset_at_boundaries = bool(cfg.get("reset_state_at_boundaries", False))
        self.resident: OrderedDict[int, dict] = OrderedDict()       # asm id -> {"w": per-layer weights, "state": per-layer states}
        self.load_times: list[float] = []
        self.reset()

    @staticmethod
    def _kinds(cfg):
        lt = cfg.get("layer_types", "")
        if not lt:
            return [cfg["mixer"]] * cfg["n_blocks"]
        out = []
        for part in lt.split(","):
            part = part.strip()
            if "*" in part:
                kind, n = part.split("*"); out += [kind.strip()] * int(n)
            elif part:
                out.append(part)
        return out

    # ── assembly weights (one export dir per assembly) ──
    def _load_assembly(self, a: int) -> dict:
        t0 = time.perf_counter()
        w = mx.load(str(self.lib / self.meta["assemblies"][a] / "trunk.safetensors"))
        layers = []
        for i, kind in enumerate(self.kinds):
            p = f"blocks.{i}."
            lay = {"kind": kind, "norm1": w[p + "norm1.weight"].astype(self.dtype)}
            if kind == "mamba2":
                lay.update({"in_proj": qlin(w[p + "mixer.in_proj.weight"].astype(self.dtype), self.quant),
                            "out_proj": qlin(w[p + "mixer.out_proj.weight"].astype(self.dtype), self.quant),
                            "conv_w": w[p + "mixer.conv1d.weight"].squeeze(1).astype(self.dtype), "conv_b": w[p + "mixer.conv1d.bias"].astype(self.dtype),
                            "dt_bias": w[p + "mixer.dt_bias"].astype(mx.float32), "A": -mx.exp(w[p + "mixer.A_log"].astype(mx.float32)),
                            "D": w[p + "mixer.D"].astype(mx.float32), "gnorm": w[p + "mixer.norm.weight"].astype(self.dtype)})
            elif kind == "swa":
                lay.update({"q": qlin(w[p + "mixer.q.weight"].astype(self.dtype), self.quant), "k": qlin(w[p + "mixer.k.weight"].astype(self.dtype), self.quant),
                            "v": qlin(w[p + "mixer.v.weight"].astype(self.dtype), self.quant), "o": qlin(w[p + "mixer.o.weight"].astype(self.dtype), self.quant),
                            "sink_k": w[p + "mixer.sink_k"].astype(self.dtype)})
            elif kind == "gdn":
                lay.update({"qkv": qlin(w[p + "mixer.qkv.weight"].astype(self.dtype), self.quant),
                            "ab": qlin(mx.concatenate([w[p + "mixer.a_proj.weight"], w[p + "mixer.b_proj.weight"]], axis=0).astype(self.dtype), self.quant),
                            "g": qlin(w[p + "mixer.g_proj.weight"].astype(self.dtype), self.quant), "o": qlin(w[p + "mixer.o_proj.weight"].astype(self.dtype), self.quant),
                            "conv_w": w[p + "mixer.conv_w"].astype(self.dtype), "conv_b": w[p + "mixer.conv_b"].astype(self.dtype),
                            "A_log": w[p + "mixer.A_log"].astype(mx.float32), "dt_bias": w[p + "mixer.dt_bias"].astype(mx.float32),
                            "gnorm": w[p + "mixer.o_norm"].astype(self.dtype)})
            elif kind == "lstm":
                lay.update({"w_ih": qlin(w[p + "mixer.w_ih"].astype(self.dtype), self.quant), "w_hh": qlin(w[p + "mixer.w_hh"].astype(self.dtype), self.quant),
                            "o": qlin(w[p + "mixer.out_proj.weight"].astype(self.dtype), self.quant)})
            else:
                raise ValueError(kind)
            layers.append(lay)
        out = {"layers": layers, "norm_f": w["norm_f.weight"].astype(self.dtype)}
        mx.eval([v for lay in layers for v in lay.values() if isinstance(v, mx.array)] +
                [t for lay in layers for v in lay.values() if isinstance(v, tuple) for t in v[1:] if isinstance(t, mx.array)] + [out["norm_f"]])
        self.load_times.append(time.perf_counter() - t0)
        return out

    def _zero_state(self):
        st = []
        for kind in self.kinds:
            if kind == "mamba2":
                st.append([mx.zeros((self.conv_dim, self.dconv - 1), dtype=self.dtype), mx.zeros((self.nh, self.hd, self.ds), dtype=self.dtype)])
            elif kind == "gdn":
                st.append([mx.zeros((3 * self.d, self.dconv - 1), dtype=self.dtype), mx.zeros((self.gH, self.ghd, self.ghd), dtype=mx.float32)])
            elif kind == "lstm":
                st.append([mx.zeros((self.d,), dtype=mx.float32), mx.zeros((self.d,), dtype=mx.float32)])
            else:
                kr = mx.zeros((self.W, self.nkv, self.ahd + 1), dtype=self.dtype)
                kr[..., self.ahd] = -1e4                                              # invisible until written (model/swa.py)
                st.append([kr, mx.zeros((self.W, self.nkv, self.ahd), dtype=self.dtype)])
        return st

    def _get(self, a: int) -> dict:
        if a in self.resident:
            self.resident.move_to_end(a)
            return self.resident[a]
        entry = {"w": self._load_assembly(a), "state": self._zero_state()}
        self.resident[a] = entry
        while len(self.resident) > self.max_resident:
            self.resident.popitem(last=False)
        return entry

    # ── the active set: stacked weights and states ──
    def _activate(self, ids: list, weights: np.ndarray):
        self._writeback()
        entries = [self._get(a) for a in ids]
        self.active, self.mixw = list(ids), mx.array(weights, dtype=self.dtype).reshape(-1, 1)
        layers = []
        for i, kind in enumerate(self.kinds):
            ls = [e["w"]["layers"][i] for e in entries]
            lay = {"kind": kind, "norm1": mx.stack([l["norm1"] for l in ls])}
            if kind == "mamba2":
                for key in ("in_proj", "out_proj"):
                    lay[key] = stack_lin([l[key] for l in ls])
                for key in ("conv_w", "conv_b", "dt_bias", "A", "D", "gnorm"):
                    lay[key] = mx.stack([l[key] for l in ls])
            elif kind == "gdn":
                for key in ("qkv", "ab", "g", "o"):
                    lay[key] = stack_lin([l[key] for l in ls])
                for key in ("conv_w", "conv_b", "A_log", "dt_bias", "gnorm"):
                    lay[key] = mx.stack([l[key] for l in ls])
            elif kind == "lstm":
                for key in ("w_ih", "w_hh", "o"):
                    lay[key] = stack_lin([l[key] for l in ls])
            else:
                for key in ("q", "k", "v", "o"):
                    lay[key] = stack_lin([l[key] for l in ls])
                lay["sink_k"] = mx.stack([l["sink_k"] for l in ls])
            layers.append(lay)
        self.Wst = {"layers": layers, "norm_f": mx.stack([e["w"]["norm_f"] for e in entries])}
        self.states = [[mx.stack([e["state"][i][0] for e in entries]), mx.stack([e["state"][i][1] for e in entries])] for i in range(self.L)]
        mx.eval(self.states)

    def _writeback(self):
        if not getattr(self, "active", None):
            return
        for j, a in enumerate(self.active):
            if a in self.resident:
                self.resident[a]["state"] = [[self.states[i][0][j], self.states[i][1][j]] for i in range(self.L)]

    def reset(self):
        self._writeback()
        for e in self.resident.values():
            e["state"] = self._zero_state()
        self.active, self.states, self.Wst, self.mixw = [], None, None, None
        self.pos, self.seg_start, self.seg_tokens = 0, 0, []
        self.switches, self.stale_tokens, self.page_ins = 0, 0, 0
        self.decided = False

    def _reset_states(self):
        if self.states is not None:
            self.states = [[mx.zeros_like(a), mx.zeros_like(b)] for a, b in self.states]
            for i, kind in enumerate(self.kinds):
                if kind == "swa":
                    kr = self.states[i][0]
                    kr[..., self.ahd] = -1e4
            mx.eval(self.states)
        for e in self.resident.values():
            if e is not None and getattr(self, "active", None) is not None:
                pass

    # ── one token for the active set: x (d,) -> mixed final hidden (d,) ──
    def _mamba_step(self, lay, x, st):
        k, din, ds, nh, hd = len(self.active), self.din, self.ds, self.nh, self.hd
        zxbcdt = apply(lay["in_proj"], x[:, None])[:, 0]
        z, xBC, dtr = mx.split(zxbcdt, [din, din + self.conv_dim], axis=-1)
        xt = mx.concatenate([st[0], xBC[:, :, None]], axis=2)                          # (k, conv_dim, dconv)
        st[0] = xt[:, :, 1:]
        xBC = (xt * lay["conv_w"]).sum(-1) + lay["conv_b"]
        xBC = xBC * mx.sigmoid(xBC)
        xs, Bm, Cm = mx.split(xBC, [din, din + ds], axis=-1)
        dtv = mx.logaddexp(dtr.astype(mx.float32) + lay["dt_bias"], 0.0)
        dA = mx.exp(dtv * lay["A"])
        xs = xs.reshape(k, nh, hd).astype(mx.float32)
        state = st[1].astype(mx.float32) * dA[:, :, None, None] + dtv[:, :, None, None] * xs[:, :, :, None] * Bm.astype(mx.float32)[:, None, None, :]
        st[1] = state.astype(self.dtype)
        y = (state * Cm.astype(mx.float32)[:, None, None, :]).sum(-1) + xs * lay["D"][:, :, None]
        y = y.reshape(k, din).astype(self.dtype) * (z * mx.sigmoid(z))
        y = rms(y, lay["gnorm"], self.eps)
        return apply(lay["out_proj"], y[:, None])[:, 0]

    def _swa_step(self, lay, x, st):
        k, nq, nkv, hd = len(self.active), self.nq, self.nkv, self.ahd
        q = apply(lay["q"], x[:, None])[:, 0].reshape(k, nq, 1, hd)
        q = mx.concatenate([q, mx.ones((k, nq, 1, 1), dtype=q.dtype)], axis=-1)
        k1 = apply(lay["k"], x[:, None])[:, 0].reshape(k, 1, nkv, hd)
        k1 = mx.concatenate([k1, mx.zeros((k, 1, nkv, 1), dtype=k1.dtype)], axis=-1)
        v1 = apply(lay["v"], x[:, None])[:, 0].reshape(k, 1, nkv, hd)
        st[0] = mx.concatenate([st[0][:, 1:], k1], axis=1)                               # oldest first, newest appended (torch step)
        st[1] = mx.concatenate([st[1][:, 1:], v1], axis=1)
        sink = mx.concatenate([lay["sink_k"], mx.zeros((k, nkv, 1), dtype=self.dtype)], axis=-1).reshape(k, 1, nkv, hd + 1)
        K = mx.swapaxes(mx.concatenate([sink, st[0]], axis=1), 1, 2)                      # (k, nkv, 1+W, hd+1)
        V = mx.swapaxes(mx.concatenate([mx.zeros((k, 1, nkv, hd), dtype=self.dtype), st[1]], axis=1), 1, 2)
        out = mx.fast.scaled_dot_product_attention(q, K, V, scale=1.0 / math.sqrt(hd))   # (k, nq, 1, hd)
        return apply(lay["o"], out[:, :, 0].reshape(k, nq * hd)[:, None])[:, 0]

    def _gdn_step(self, lay, x, st):
        """Gated DeltaNet decode step (model/gdn.py recurrence): conv -> silu -> l2norm(q,k) -> delta rule -> gated RMSNorm."""
        k, d, H, hd = len(self.active), self.d, self.gH, self.ghd
        qkv = apply(lay["qkv"], x[:, None])[:, 0]                                        # (k, 3d)
        xt = mx.concatenate([st[0], qkv[:, :, None]], axis=2)
        st[0] = xt[:, :, 1:]
        qkv = (xt * lay["conv_w"]).sum(-1) + lay["conv_b"]
        qkv = qkv * mx.sigmoid(qkv)
        q, kk, v = mx.split(qkv, [d, 2 * d], axis=-1)
        q = q.reshape(k, H, hd).astype(mx.float32); kk = kk.reshape(k, H, hd).astype(mx.float32); v = v.reshape(k, H, hd).astype(mx.float32)
        q = q * mx.rsqrt((q * q).sum(-1, keepdims=True) + 1e-6)
        kk = kk * mx.rsqrt((kk * kk).sum(-1, keepdims=True) + 1e-6)
        ab = apply(lay["ab"], x[:, None])[:, 0].astype(mx.float32)
        a_raw, b_raw = mx.split(ab, [H], axis=-1)
        alpha = mx.exp(-mx.exp(lay["A_log"]) * mx.logaddexp(a_raw + lay["dt_bias"], 0.0))
        beta = mx.sigmoid(b_raw)
        S = st[1]
        Sk = (S * kk[:, :, :, None]).sum(2)                                              # S^T k (k, H, hd)
        S = alpha[:, :, None, None] * (S - beta[:, :, None, None] * kk[:, :, :, None] * Sk[:, :, None, :]) \
            + beta[:, :, None, None] * kk[:, :, :, None] * v[:, :, None, :]
        st[1] = S
        o = (S * q[:, :, :, None]).sum(2).reshape(k, d)
        o = o * mx.rsqrt((o * o).mean(-1, keepdims=True) + 1e-5) * lay["gnorm"].astype(mx.float32)
        g = apply(lay["g"], x[:, None])[:, 0]
        o = o.astype(self.dtype) * (g * mx.sigmoid(g))
        return apply(lay["o"], o[:, None])[:, 0]

    def _lstm_step(self, lay, x, st):
        gates = apply(lay["w_ih"], x[:, None])[:, 0].astype(mx.float32) + apply(lay["w_hh"], st[0].astype(self.dtype)[:, None])[:, 0].astype(mx.float32)
        i, f, g, o = mx.split(gates, 4, axis=-1)
        c = mx.sigmoid(f) * st[1] + mx.sigmoid(i) * mx.tanh(g)
        h = mx.sigmoid(o) * mx.tanh(c)
        st[0], st[1] = h, c
        return apply(lay["o"], h.astype(self.dtype)[:, None])[:, 0]

    def _bodies(self, x):
        k = len(self.active)
        h = mx.broadcast_to(x[None], (k, self.d))
        for lay, st in zip(self.Wst["layers"], self.states):
            hn = rms(h, lay["norm1"], self.eps)
            h = h + self._STEPS[lay["kind"]](self, lay, hn, st)
        return rms(h, self.Wst["norm_f"], self.eps)                                       # (k, d)

    _STEPS = {"mamba2": _mamba_step, "swa": _swa_step, "gdn": _gdn_step, "lstm": _lstm_step}

    # ── a chunk of T tokens for the active set (soma_bptt/mlx/prefill.py): x (T, d) -> last hidden (k, d), states advanced ──
    PREFILL_KINDS = ("mamba2", "swa", "gdn")

    def _bodies_prefill(self, x):
        k = len(self.active)
        layers, states = [], []
        for lay, st in zip(self.Wst["layers"], self.states):
            if lay["kind"] == "mamba2":
                layers.append({"kind": "mamba2", "norm": lay["norm1"], "in_proj": lay["in_proj"], "out_proj": lay["out_proj"],
                               "conv_w": lay["conv_w"], "conv_b": lay["conv_b"], "A": lay["A"], "dt_bias": lay["dt_bias"], "D": lay["D"],
                               "gnorm": lay["gnorm"]})
                states.append([mx.swapaxes(st[0], 1, 2), st[1].astype(mx.float32)])         # conv state time-major, SSM state fp32
            elif lay["kind"] == "swa":
                layers.append({"kind": "swa", "norm": lay["norm1"], "q": lay["q"], "k": lay["k"], "v": lay["v"], "o": lay["o"],
                               "sink_k": lay["sink_k"], "nkv": self.nkv, "hd": self.ahd})
                states.append([st[0], st[1]])                                                # ring with the visibility channel
            elif lay["kind"] == "gdn":
                layers.append({"kind": "gdn", "norm": lay["norm1"], "qkv": lay["qkv"], "ab": lay["ab"], "g": lay["g"], "o": lay["o"],
                               "conv_w": lay["conv_w"], "conv_b": lay["conv_b"], "A_log": lay["A_log"], "dt_bias": lay["dt_bias"],
                               "gnorm": lay["gnorm"]})
                states.append([mx.swapaxes(st[0], 1, 2), st[1]])                             # conv state time-major, S (k, H, dk, dv) f32
            else:
                raise ValueError(f"no bulk prefill for {lay['kind']} layers")
        h = fast_prefill.body_prefill(layers, states, mx.broadcast_to(x[None], (k,) + x.shape), -1, self.Wst["norm_f"], self.eps)
        for i, lay in enumerate(self.Wst["layers"]):
            if lay["kind"] == "mamba2":
                self.states[i] = [mx.swapaxes(states[i][0], 1, 2), states[i][1].astype(self.dtype)]
            elif lay["kind"] == "gdn":
                self.states[i] = [mx.swapaxes(states[i][0], 1, 2), states[i][1]]
            else:
                self.states[i] = states[i]
        return h

    def prefill(self, ids, oracle_routing: bool = False, chunk: int = 4096) -> mx.array:
        """Ingest a prompt: the same routing decisions as ``step`` token by token (boundaries, state resets, lazy switches after
        ``window`` tokens of a segment, or at the boundary with ``oracle_routing``), with the body work between two routing events
        run as one batched prefill per ``chunk`` tokens. Returns the logits (V,) of the last prompt token."""
        ids = [int(t) for t in ids]
        if not ids:
            raise ValueError("empty prompt")
        if any(kd not in self.PREFILL_KINDS for kd in self.kinds):                         # GDN / LSTM bodies: token by token
            for t in ids:
                logits = self.step(t)
            return logits
        cfg, segtok, every = self.cfg, self.cfg["segment_token"], self.cfg["route_every"]
        pending = []
        h_last = None

        def flush():
            nonlocal h_last
            while pending:
                piece = pending[:chunk]
                del pending[:chunk]
                h_last = self._bodies_prefill(self.embed[mx.array(piece)])
                mx.eval(h_last, self.states)

        for i, token in enumerate(ids):
            pos = self.pos
            boundary = token == segtok or pos == 0 or (every > 0 and pos % every == 0)
            if boundary:
                self.seg_start, self.seg_tokens, self.decided = pos, [], False
                if self.reset_at_boundaries and self.states is not None:
                    flush()
                    self._reset_states()
                if oracle_routing:
                    end = i + 1
                    while end < len(ids) and not (ids[end] == segtok or (every > 0 and (pos + end - i) % every == 0)):
                        end += 1
                    flush()
                    self._decide(np.asarray(ids[i:end])[: self.window])
            self.seg_tokens.append(token)
            if not self.decided and len(self.seg_tokens) >= self.window:
                flush()
                self._decide(np.asarray(self.seg_tokens))
            if not self.active:
                flush()
                self._decide(np.asarray(self.seg_tokens))
            elif not self.decided:
                self.stale_tokens += 1
            pending.append(token)
            self.pos = pos + 1
        flush()
        hmix = (self.mixw * h_last).sum(0)
        return apply(self.head, hmix[None])[0]

    # ── routing ──
    def _decide(self, ids_for_label: np.ndarray):
        ids, w = self.lab.topk(ids_for_label, self.k, self.mix_temp)
        if ids != getattr(self, "active", []):
            self.switches += 1
            missing = [a for a in ids if a not in self.resident]
            self.page_ins += len(missing)
            self._activate(ids, w)
        else:
            self.mixw = mx.array(w, dtype=self.dtype).reshape(-1, 1)
        self.decided = True

    def step(self, token: int, lookahead: np.ndarray | None = None) -> mx.array:
        """token -> logits (V,). ``lookahead``: the segment's upcoming tokens (oracle routing at the boundary, teacher forcing)."""
        cfg, pos = self.cfg, self.pos
        marker = token == cfg["segment_token"]
        boundary = marker or pos == 0 or (cfg["route_every"] > 0 and pos % cfg["route_every"] == 0)
        if boundary:
            self.seg_start, self.seg_tokens, self.decided = pos, [], False
            if self.reset_at_boundaries and self.states is not None:
                self._reset_states()
            if lookahead is not None:
                self._decide(np.asarray(lookahead)[: self.window])
        self.seg_tokens.append(token)
        if not self.decided and (len(self.seg_tokens) >= self.window):
            self._decide(np.asarray(self.seg_tokens))
        if not self.active:                                                                # before the first decision: route on what we have
            self._decide(np.asarray(self.seg_tokens))
        elif not self.decided:
            self.stale_tokens += 1
        x = self.embed[token]
        hk = self._bodies(x)                                                              # (k, d)
        hmix = (self.mixw * hk).sum(0)
        self.pos = pos + 1
        return apply(self.head, hmix[None])[0]

    def generate(self, prompt: list, max_new: int = 64, bulk_prefill: bool = True) -> dict:
        self.reset()
        t0 = time.perf_counter()
        if bulk_prefill:
            logits = self.prefill(prompt)
        else:
            for t in prompt:
                logits = self.step(int(t))
        mx.eval(logits)
        t_pre = time.perf_counter() - t0
        out, lat = [], []
        nxt = int(mx.argmax(logits).item())
        t1 = time.perf_counter()
        for _ in range(max_new):
            out.append(nxt)
            ts = time.perf_counter()
            logits = self.step(nxt)
            nxt = int(mx.argmax(logits).item())
            lat.append(time.perf_counter() - ts)
        return {"ids": out, "prefill_tok_s": len(prompt) / t_pre, "decode_tok_s": max_new / (time.perf_counter() - t1),
                "p50_ms": 1e3 * float(np.percentile(lat, 50)), "p99_ms": 1e3 * float(np.percentile(lat, 99)),
                "switches": self.switches, "page_ins": self.page_ins, "stale_tokens": self.stale_tokens,
                "load_ms": [round(1e3 * t, 1) for t in self.load_times]}

    def eval_nll(self, loader, n_seqs: int, oracle_routing: bool = False, sync: int = 16) -> dict:
        tot, n_tok, t_loop = 0.0, 0, 0.0
        by_src, seqs = {}, []
        segtok = self.cfg["segment_token"]; every = self.cfg["route_every"]
        for _ in range(n_seqs):
            w, names = loader.next_batch()
            w, name = w[0], names[0]
            self.reset(); self.load_times = []
            x = w[:-1]
            t0 = time.perf_counter(); nll = []
            for t in range(len(x)):
                la = None
                if oracle_routing:
                    is_b = (x[t] == segtok) or t == 0 or (every > 0 and t % every == 0)
                    if is_b:
                        end = t + 1
                        while end < len(x) and not ((x[end] == segtok) or (every > 0 and end % every == 0)):
                            end += 1
                        la = x[t:end]
                lg = self.step(int(x[t]), la).astype(mx.float32)
                nll.append(mx.logsumexp(lg) - lg[int(w[t + 1])])
                if len(nll) % sync == 0:
                    mx.eval(nll[-sync:])
            nll = np.array(mx.stack(nll), dtype=np.float64)
            t_loop += time.perf_counter() - t0
            tot, n_tok = tot + float(nll.sum()), n_tok + nll.size
            by_src.setdefault(name, [0.0, 0]); by_src[name][0] += float(nll.sum()); by_src[name][1] += nll.size
            seqs.append([name, round(float(nll.mean()), 4), self.switches, self.page_ins, self.stale_tokens])
        return {"eval_nll": tot / n_tok, "eval_nll_by_source": {k: v[0] / v[1] for k, v in by_src.items()}, "eval_tokens": n_tok,
                "eval_tok_s": n_tok / t_loop, "eval_seqs": n_seqs, "eval_per_seq": seqs, "oracle_routing": oracle_routing}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--quant", type=int, default=4, help="assembly body bits (0 = float)")
    ap.add_argument("--head_bits", type=int, default=8, choices=[0, 4, 8])
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--mix_temp", type=float, default=0.05)
    ap.add_argument("--max_resident", type=int, default=64)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--prompt", default="The quick brown fox jumps over the lazy dog. In Python, a list comprehension")
    ap.add_argument("--max_new", type=int, default=0)
    ap.add_argument("--eval_nll", type=int, default=0, help="score N held-out windows of --seq_len tokens")
    ap.add_argument("--oracle_routing", action="store_true")
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--data_dir", default="")
    ap.add_argument("--mix", default="fineweb_edu:0.7,fineweb2:0.2,code:0.1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    dt = {"float32": mx.float32, "bfloat16": mx.bfloat16, "float16": mx.float16}[args.dtype]
    dec = AssemblyDecoder(args.library, args.k, args.quant, args.head_bits, args.window, args.mix_temp, args.max_resident, dt)
    res = {"library": args.library, "n_assemblies": dec.N, "k": args.k, "quant": args.quant, "head_bits": args.head_bits,
           "window": args.window, "mix_temp": args.mix_temp, "kinds": dec.kinds, "head_bytes": dec.head_bytes}
    if args.max_new:
        from ..data.tokenizer import get_tokenizer
        tok = get_tokenizer()
        ids = tok.encode(args.prompt)
        g = dec.generate(ids, args.max_new)
        res.update(g); res["text"] = tok.decode(g["ids"])
        print(json.dumps({k: v for k, v in g.items() if k != "ids"}, indent=1)); print("decoded:", repr(res["text"][:200]))
    if args.eval_nll:
        from ..data.packing import MixedLoader
        from ..train.train import parse_mix
        loader = MixedLoader(parse_mix(args.mix, args.data_dir), args.seq_len, 1, "holdout", args.seed, 0.01)
        ev = dec.eval_nll(loader, args.eval_nll, args.oracle_routing)
        res.update(ev)
        print(f"held-out NLL over {ev['eval_tokens']} tokens: {ev['eval_nll']:.4f} nats/token; by source {ev['eval_nll_by_source']}; "
              f"{ev['eval_tok_s']:.1f} tok/s; per window (source, nll, switches, page-ins, stale): {ev['eval_per_seq']}")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
