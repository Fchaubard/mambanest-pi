"""Mac MLX hidden-state mixture runtime (ONE head pass, ONE softmax, NO softmax-derived combiner inputs).

Supports:
  - Stateless hidden-only MLP combiner (``pi_harness/mix/raw_comb.py: HiddenCombiner``)
  - Stateful hidden-only GRU combiner (``pi_harness/plans/s18/aa/p1align2.py: Net`` with ``input_set="hidden"``)
  - Optional per-expert affine alignment into the seed's hidden frame:
        z_a[s] = z[s] * exp(a[b_s]) + c[b_s] (+ low-rank / full delta when present)
    Slot 0 (the seed) always keeps the identity map.
  - Optional sparse copy-cache additive logit term applied in logit space BEFORE the single softmax:
        logits[cache_ids] += gamma * cache_delta
  - Router-weight hidden mixing fallback when no combiner is attached:
        h_mix = sum_s softmax(logw)_s * z_a[s],  log p = log_softmax(h_mix @ E.T)

Provides both a pure-NumPy reference path (always runnable without MLX) and a compiled MLX path
(``hidden_engine(base)`` wrapping ``soma_bptt.chat.engine.Engine``).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid_np(x)


def _softplus_np(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def _log_softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    return (x - m) - np.log(np.exp(x - m).sum(axis=axis, keepdims=True))


def resolve_align_body_ids(
    members: Sequence[str],
    body_id_map: dict[str, int],
    n_bodies: int,
) -> list[int]:
    """Resolve active member names to alignment table indices; reject unknown or out-of-range expert IDs."""
    seed_id = int(n_bodies) - 1
    ids: list[int] = []
    for m in members:
        if m == "seed":
            ids.append(seed_id)
            continue
        if m not in body_id_map:
            raise ValueError(f"unknown expert id {m!r}: not found in body_id_map (refusing silent seed fallback)")
        b = int(body_id_map[m])
        if b < 0 or b >= seed_id:
            raise ValueError(f"expert id {m!r} maps to out-of-range body_id {b} (expected 0..{seed_id - 1})")
        ids.append(b)
    return ids


def apply_sparse_cache_np(logits: np.ndarray, cache_ids: Optional[np.ndarray],
                          cache_delta: Optional[np.ndarray], gamma: float = 1.0) -> np.ndarray:
    """Add ``gamma * cache_delta`` at sparse token indices ``cache_ids`` before the single softmax."""
    if cache_ids is None or cache_delta is None or float(gamma) == 0.0:
        return logits
    ids = np.asarray(cache_ids, dtype=np.int64).reshape(-1)
    delta = np.asarray(cache_delta, dtype=np.float32).reshape(-1)
    if ids.size == 0:
        return logits
    out = logits.astype(np.float32, copy=True)
    valid = (ids >= 0) & (ids < out.shape[-1])
    if valid.any():
        np.add.at(out, ids[valid], np.float32(gamma) * delta[valid])
    return out


def apply_sparse_cache_mx(logits, cache_ids, cache_delta, gamma: float = 1.0):
    """MLX equivalent of ``apply_sparse_cache_np``: sparse logit addition before the single softmax."""
    if cache_ids is None or cache_delta is None or float(gamma) == 0.0:
        return logits
    import mlx.core as mx
    ids = mx.array(np.asarray(cache_ids, dtype=np.int32).reshape(-1))
    if ids.size == 0:
        return logits
    delta = mx.array(np.asarray(cache_delta, dtype=np.float32).reshape(-1)) * mx.array(float(gamma), dtype=mx.float32)
    valid = (ids >= 0) & (ids < logits.shape[-1])
    safe_ids = mx.where(valid, ids, mx.zeros_like(ids))
    safe_delta = mx.where(valid, delta, mx.zeros_like(delta))
    return logits.at[safe_ids].add(safe_delta)


def export_hidden_combiner_safetensors(ck: dict, out_path: str | Path) -> dict:
    """Convert a PyTorch hidden-only combiner checkpoint (``HiddenCombiner`` or ``p1align2.Net``) to safetensors + info dict."""
    if ck.get("input_set") != "hidden":
        raise ValueError(f"hidden MLX export requires input_set='hidden', got {ck.get('input_set')!r}")
    state = ck.get("state") or ck.get("net")
    if not isinstance(state, dict) or not state:
        raise ValueError("hidden combiner checkpoint has no state dict")
    arrays = {}
    for k, v in state.items():
        if k == "input_code":
            continue
        arr = v.detach().cpu().float().numpy() if hasattr(v, "detach") else np.asarray(v, dtype=np.float32)
        arrays[k] = np.ascontiguousarray(arr, dtype=np.float32)

    if "in_proj.weight" in arrays and "q_proj.weight" in arrays and "h_proj.weight" in arrays:
        arch = "set_mlp"
        dim = int(ck.get("dim", arrays["in_proj.weight"].shape[1]))
        width = int(ck.get("width", arrays["in_proj.weight"].shape[0]))
        info = {
            "kind": "hidden",
            "input_set": "hidden",
            "arch": arch,
            "dim": dim,
            "width": width,
            "akind": str(ck.get("akind", "diag" if "align.a" in arrays else "none")),
            "use_geom": bool(ck.get("use_geom", "geom_proj.weight" in arrays)),
            "weights": int(sum(a.size for a in arrays.values())),
        }
    elif "net.0.weight" in arrays:
        arch = "mlp"
        dim = int(ck.get("dim", arrays["net.0.weight"].shape[1]))
        width = int(ck.get("width", arrays["net.0.weight"].shape[0]))
        info = {
            "kind": "hidden",
            "input_set": "hidden",
            "arch": arch,
            "dim": dim,
            "width": width,
            "akind": str(ck.get("akind", "diag" if "align.a" in arrays else "none")),
            "use_geom": bool(ck.get("use_geom", "geom_proj.weight" in arrays)),
            "weights": int(sum(a.size for a in arrays.values())),
        }
    elif "p.weight" in arrays and "gru.weight_ih_l0" in arrays:
        arch = "gru"
        dim = int(arrays["p.weight"].shape[1])
        width = int(arrays["gru.weight_hh_l0"].shape[1])
        akind = str(ck.get("ak") or ck.get("akind") or ("none" if "align.a" not in arrays else ("scalar" if arrays["align.a"].shape[-1] == 1 else "diag")))
        info = {
            "kind": "hidden",
            "input_set": "hidden",
            "arch": arch,
            "dim": dim,
            "width": width,
            "wkind": str(ck.get("wk") or ck.get("wkind") or "simplex"),
            "akind": akind,
            "k": int(arrays["o.bias"].shape[0]),
            "weights": int(sum(a.size for a in arrays.values())),
        }
    else:
        raise ValueError(f"unrecognized hidden combiner state keys: {sorted(arrays)[:8]}")

    if "body_keys" in ck:
        info["body_keys"] = list(ck["body_keys"])

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from safetensors.numpy import save_file
        save_file(arrays, str(out_path))
    except ImportError:
        import mlx.core as mx
        mx.save_safetensors(str(out_path), {k: mx.array(v) for k, v in arrays.items()})
    return info


class HiddenCombinerMLX:
    """Hidden-state combiner + optional per-expert affine alignment in NumPy and MLX (NO softmax inputs)."""

    input_set = "hidden"

    def __init__(self, arrays: dict[str, np.ndarray], info: dict) -> None:
        if info.get("input_set") != "hidden":
            raise ValueError(f"combiner input_set mismatch: expected 'hidden', got {info.get('input_set')!r}")
        self.w = {k: np.ascontiguousarray(np.asarray(v, dtype=np.float32)) for k, v in arrays.items() if k != "input_code"}
        self.info = dict(info)
        self.arch = str(
            info.get("arch")
            or ("set_mlp" if "in_proj.weight" in self.w else ("mlp" if "net.0.weight" in self.w else "gru"))
        )
        if self.arch not in ("mlp", "set_mlp", "gru"):
            raise ValueError(f"unsupported hidden combiner arch: {self.arch!r}")
        self.wkind = str(info.get("wkind", "simplex"))
        self.akind = str(info.get("akind", "none"))
        if self.arch == "set_mlp":
            default_dim = self.w["in_proj.weight"].shape[1]
            default_width = self.w["in_proj.weight"].shape[0]
        elif self.arch == "mlp":
            default_dim = self.w["net.0.weight"].shape[1]
            default_width = self.w["net.0.weight"].shape[0]
        else:
            default_dim = self.w["p.weight"].shape[1]
            default_width = self.w["gru.weight_hh_l0"].shape[1]
        self.dim = int(info.get("dim", default_dim))
        self.width = int(info.get("width", default_width))
        self.n_bodies = int(self.w["align.c"].shape[0]) if "align.c" in self.w else 0
        self.has_align = self.akind != "none" and "align.c" in self.w and "align.a" in self.w
        self.stateful = self.arch == "gru"
        self._mxw: Optional[dict] = None

    @classmethod
    def load(cls, path: str | Path, info: dict) -> "HiddenCombinerMLX":
        p = Path(path)
        if p.suffix == ".pt":
            import torch
            ck = torch.load(p, map_location="cpu", weights_only=False)
            state = ck.get("state") or ck.get("net")
            arrays = {k: v.detach().cpu().float().numpy() for k, v in state.items() if k != "input_code"}
            merged = dict(info)
            merged.setdefault("input_set", ck.get("input_set"))
            if "wk" in ck:
                merged.setdefault("wkind", ck["wk"])
            if "ak" in ck:
                merged.setdefault("akind", ck["ak"])
            return cls(arrays, merged)
        try:
            from safetensors.numpy import load_file
            raw = load_file(str(p))
        except ImportError:
            import mlx.core as mx
            raw = {k: np.array(v, dtype=np.float32) for k, v in mx.load(str(p)).items()}
        return cls(raw, info)

    @classmethod
    def from_checkpoint(cls, ck: dict) -> "HiddenCombinerMLX":
        if ck.get("input_set") != "hidden":
            raise ValueError(f"combiner input_set mismatch: expected 'hidden', got {ck.get('input_set')!r}")
        state = ck.get("state") or ck.get("net")
        arrays = {
            k: (v.detach().cpu().float().numpy() if hasattr(v, "detach") else np.asarray(v, dtype=np.float32))
            for k, v in state.items()
            if k != "input_code"
        }
        arch = "set_mlp" if "in_proj.weight" in arrays else ("mlp" if "net.0.weight" in arrays else "gru")
        akind = str(ck.get("ak") or ck.get("akind") or ("none" if "align.a" not in arrays else ("scalar" if arrays["align.a"].shape[-1] == 1 else "diag")))
        if arch == "set_mlp":
            d_dim, d_width = arrays["in_proj.weight"].shape[1], arrays["in_proj.weight"].shape[0]
        elif arch == "mlp":
            d_dim, d_width = arrays["net.0.weight"].shape[1], arrays["net.0.weight"].shape[0]
        else:
            d_dim, d_width = arrays["p.weight"].shape[1], arrays["gru.weight_hh_l0"].shape[1]
        info = {
            "kind": "hidden",
            "input_set": "hidden",
            "arch": arch,
            "wkind": str(ck.get("wk") or ck.get("wkind") or "simplex"),
            "akind": akind,
            "use_geom": bool(ck.get("use_geom", "geom_proj.weight" in arrays)),
            "dim": int(ck.get("dim", d_dim)),
            "width": int(ck.get("width", d_width)),
        }
        return cls(arrays, info)

    def mx_weights(self) -> dict:
        if self._mxw is None:
            import mlx.core as mx
            self._mxw = {k: mx.array(v) for k, v in self.w.items()}
        return self._mxw

    def init_state_np(self) -> np.ndarray:
        return np.zeros((self.width,), dtype=np.float32)

    def init_state_mx(self):
        import mlx.core as mx
        return mx.zeros((self.width,), dtype=mx.float32)

    # ── NumPy reference path ───────────────────────────────────────────────────────────────────────
    def align_np(self, h: np.ndarray, body_ids: Optional[Sequence[int]] = None) -> np.ndarray:
        """Align hidden states ``h`` (k, d) into the seed's frame. Slot 0 / seed stays identity."""
        h = np.asarray(h, dtype=np.float32)
        if not self.has_align or body_ids is None:
            return h
        out = h.copy()
        seed_id = self.n_bodies - 1
        for s in range(1, h.shape[0]):
            b = int(body_ids[s])
            if b == seed_id:
                continue
            if b < 0 or b > seed_id:
                raise ValueError(f"unknown expert body_id {b} in slot {s} (valid 0..{seed_id})")
            x = h[s]
            y = x * np.exp(self.w["align.a"][b]) + self.w["align.c"][b]
            if self.akind.startswith("lr") and "align.U" in self.w and "align.V" in self.w:
                y = y + (x @ self.w["align.U"][b]) @ self.w["align.V"][b]
            if self.akind == "full" and "align.W" in self.w:
                y = y + x @ self.w["align.W"][b]
            out[s] = y
        return out

    def fuse_np(self, h: np.ndarray, body_ids: Optional[Sequence[int]] = None,
                gh: Optional[np.ndarray] = None, logw: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Fuse ``h`` (k, d) -> ``(h_mix (d,), weights (k,), new_gh)`` without touching any logits."""
        za = self.align_np(h, body_ids)
        w = self.w
        if self.arch == "set_mlp":
            p = _silu_np((za / 32.0) @ w["in_proj.weight"].T + w["in_proj.bias"])
            ctx = p.mean(axis=0, keepdims=True)
            q = ctx @ w["q_proj.weight"].T + w["q_proj.bias"]
            k = p @ w["k_proj.weight"].T + w["k_proj.bias"]
            qk = (q * k).sum(axis=-1) / math.sqrt(float(self.width))
            cat = np.concatenate([p, p - np.broadcast_to(ctx, p.shape)], axis=-1)
            h_pre = cat @ w["h_proj.weight"].T + w["h_proj.bias"]
            lw = _log_softmax_np(np.asarray(logw, dtype=np.float32), axis=0) if logw is not None else np.zeros((za.shape[0],), dtype=np.float32)
            if "geom_proj.weight" in w:
                sq = za * za
                rms = np.sqrt(sq.mean(axis=-1) + 1e-6) * (1.0 / 8.0)
                u = za / np.sqrt(sq.sum(axis=-1, keepdims=True) + 1e-6)
                cos_seed = (u * u[0:1, :]).sum(axis=-1)
                cos_panel = (u * u.mean(axis=0, keepdims=True)).sum(axis=-1)
                is_seed = np.zeros((za.shape[0],), dtype=np.float32)
                is_seed[0] = 1.0
                g = np.stack([rms, cos_seed, cos_panel, is_seed, lw], axis=-1).astype(np.float32)
                h_pre = h_pre + (g @ w["geom_proj.weight"].T + w["geom_proj.bias"])
            hs = _silu_np(h_pre)
            delta = (hs @ w["out_proj.weight"].T + w["out_proj.bias"])[:, 0] + qk
            if logw is not None:
                scores = delta + float(np.asarray(w["prior_eta"]).reshape(-1)[0]) * lw
            else:
                scores = delta
            b = _softmax_np(scores, axis=0).astype(np.float32)
            return (b[:, None] * za).sum(axis=0).astype(np.float32), b, gh
        if self.arch == "mlp":
            u = _silu_np((za / 32.0) @ w["net.0.weight"].T + w["net.0.bias"])
            scores = (u @ w["net.2.weight"].T + w["net.2.bias"])[:, 0]
            b = _softmax_np(scores, axis=0).astype(np.float32)
            return (b[:, None] * za).sum(axis=0).astype(np.float32), b, gh
        # GRU hidden-only combiner (p1align2.Net with input_set="hidden")
        p = (za / 32.0) @ w["p.weight"].T + w["p.bias"]                # (k, 64)
        e = _silu_np(p.reshape(-1) @ w["a.0.weight"].T + w["a.0.bias"]) # (H,)
        gh0 = self.init_state_np() if gh is None else np.asarray(gh, dtype=np.float32)
        H = self.width
        gi = e @ w["gru.weight_ih_l0"].T + w["gru.bias_ih_l0"]
        gg = gh0 @ w["gru.weight_hh_l0"].T + w["gru.bias_hh_l0"]
        r = _sigmoid_np(gi[:H] + gg[:H])
        u = _sigmoid_np(gi[H:2 * H] + gg[H:2 * H])
        n = np.tanh(gi[2 * H:] + r * gg[2 * H:])
        gh2 = ((1.0 - u) * n + u * gh0).astype(np.float32)
        o = np.concatenate([e, gh2], axis=0) @ w["o.weight"].T + w["o.bias"]
        if self.wkind == "simplex":
            b = (_softmax_np(o, axis=0) * np.exp(w["scale"][0])).astype(np.float32)
        elif self.wkind == "pos":
            b = (_softplus_np(o + 0.5413) / 4.0).astype(np.float32)
        else:
            b = (o + 0.25).astype(np.float32)
        return (b[:, None] * za).sum(axis=0).astype(np.float32), b, gh2

    def mix_logits_np(self, h: np.ndarray, head_w: np.ndarray, body_ids: Optional[Sequence[int]] = None,
                      gh: Optional[np.ndarray] = None, cache_ids: Optional[np.ndarray] = None,
                      cache_delta: Optional[np.ndarray] = None, cache_gamma: float = 1.0,
                      logw: Optional[np.ndarray] = None):
        """Fuse hidden states, run ONE head matmul, apply optional sparse cache term, run ONE log_softmax."""
        h_mix, b, gh2 = self.fuse_np(h, body_ids=body_ids, gh=gh, logw=logw)
        logits = h_mix @ np.asarray(head_w, dtype=np.float32).T
        logits = apply_sparse_cache_np(logits, cache_ids, cache_delta, cache_gamma)
        return _log_softmax_np(logits, axis=-1), b, gh2

    # ── MLX path ───────────────────────────────────────────────────────────────────────────────────
    def align_params_mx(self, body_ids: Sequence[int]):
        """Pre-gather per-slot alignment arrays for the currently active ``k`` bodies (slot 0 is forced identity)."""
        import mlx.core as mx
        k = len(body_ids)
        if not self.has_align:
            return None
        w = self.w
        seed_id = self.n_bodies - 1
        a_dim = int(w["align.a"].shape[-1])
        a_slot = np.zeros((k, a_dim), dtype=np.float32)
        c_slot = np.zeros((k, self.dim), dtype=np.float32)
        U_slot = np.zeros((k, self.dim, w["align.U"].shape[-1]), dtype=np.float32) if (self.akind.startswith("lr") and "align.U" in w) else None
        V_slot = np.zeros((k, w["align.V"].shape[1], self.dim), dtype=np.float32) if (self.akind.startswith("lr") and "align.V" in w) else None
        W_slot = np.zeros((k, self.dim, self.dim), dtype=np.float32) if (self.akind == "full" and "align.W" in w) else None
        for s in range(1, k):
            b = int(body_ids[s])
            if b == seed_id:
                continue
            if b < 0 or b > seed_id:
                raise ValueError(f"unknown expert body_id {b} in slot {s} (valid 0..{seed_id})")
            a_slot[s] = w["align.a"][b]
            c_slot[s] = w["align.c"][b]
            if U_slot is not None and V_slot is not None:
                U_slot[s] = w["align.U"][b]
                V_slot[s] = w["align.V"][b]
            if W_slot is not None:
                W_slot[s] = w["align.W"][b]
        out = {"scale": mx.array(np.exp(a_slot)), "bias": mx.array(c_slot)}
        if U_slot is not None and V_slot is not None:
            out["U"] = mx.array(U_slot)
            out["V"] = mx.array(V_slot)
        if W_slot is not None:
            out["W"] = mx.array(W_slot)
        return out

    def align_mx(self, h, align_slots: Optional[dict]):
        """Align ``h`` (k, d) float32 in MLX using pre-gathered per-slot alignment parameters."""
        import mlx.core as mx
        hf = h.astype(mx.float32)
        if align_slots is None:
            return hf
        y = hf * align_slots["scale"] + align_slots["bias"]
        if "U" in align_slots and "V" in align_slots:
            y = y + mx.matmul(mx.matmul(hf[:, None, :], align_slots["U"]), align_slots["V"])[:, 0, :]
        if "W" in align_slots:
            y = y + mx.matmul(hf[:, None, :], align_slots["W"])[:, 0, :]
        return y

    def fuse_mx(self, h, align_slots: Optional[dict] = None, gh=None, logw=None):
        """Fuse ``h`` (k, d) in MLX -> ``(h_mix (d,) float32, weights (k,) float32, new_gh)``."""
        import mlx.core as mx
        za = self.align_mx(h, align_slots)
        w = self.mx_weights()
        if self.arch == "set_mlp":
            p0 = (za * mx.array(1.0 / 32.0, dtype=mx.float32)) @ w["in_proj.weight"].T + w["in_proj.bias"]
            p = p0 * mx.sigmoid(p0)
            ctx = mx.mean(p, axis=0, keepdims=True)
            q = ctx @ w["q_proj.weight"].T + w["q_proj.bias"]
            k = p @ w["k_proj.weight"].T + w["k_proj.bias"]
            qk = mx.sum(q * k, axis=-1) * mx.array(1.0 / math.sqrt(float(self.width)), dtype=mx.float32)
            cat = mx.concatenate([p, p - mx.broadcast_to(ctx, p.shape)], axis=-1)
            hs0 = cat @ w["h_proj.weight"].T + w["h_proj.bias"]
            if logw is not None:
                lwf = logw.astype(mx.float32)
                lw = lwf - mx.logsumexp(lwf, axis=0)
            else:
                lw = mx.zeros((za.shape[0],), dtype=mx.float32)
            if "geom_proj.weight" in w:
                sq = za * za
                rms = mx.sqrt(mx.mean(sq, axis=-1) + mx.array(1e-6, dtype=mx.float32)) * mx.array(1.0 / 8.0, dtype=mx.float32)
                u = za * mx.rsqrt(mx.sum(sq, axis=-1, keepdims=True) + mx.array(1e-6, dtype=mx.float32))
                cos_seed = mx.sum(u * u[0:1, :], axis=-1)
                cos_panel = mx.sum(u * mx.mean(u, axis=0, keepdims=True), axis=-1)
                is_seed = mx.array([1.0] + [0.0] * (int(za.shape[0]) - 1), dtype=mx.float32)
                g = mx.stack([rms, cos_seed, cos_panel, is_seed, lw], axis=-1)
                hs0 = hs0 + (g @ w["geom_proj.weight"].T + w["geom_proj.bias"])
            hs = hs0 * mx.sigmoid(hs0)
            delta = (hs @ w["out_proj.weight"].T + w["out_proj.bias"])[:, 0] + qk
            if logw is not None:
                scores = delta + w["prior_eta"].reshape(()) * lw
            else:
                scores = delta
            b = mx.softmax(scores, axis=0)
            return (b[:, None] * za).sum(axis=0), b, gh
        if self.arch == "mlp":
            z0 = (za * mx.array(1.0 / 32.0, dtype=mx.float32)) @ w["net.0.weight"].T + w["net.0.bias"]
            u = z0 * mx.sigmoid(z0)
            scores = (u @ w["net.2.weight"].T + w["net.2.bias"])[:, 0]
            b = mx.softmax(scores, axis=0)
            return (b[:, None] * za).sum(axis=0), b, gh
        p = (za * mx.array(1.0 / 32.0, dtype=mx.float32)) @ w["p.weight"].T + w["p.bias"]
        e0 = p.reshape(-1) @ w["a.0.weight"].T + w["a.0.bias"]
        e = e0 * mx.sigmoid(e0)
        gh0 = self.init_state_mx() if gh is None else gh
        H = self.width
        gi = e @ w["gru.weight_ih_l0"].T + w["gru.bias_ih_l0"]
        gg = gh0 @ w["gru.weight_hh_l0"].T + w["gru.bias_hh_l0"]
        r = mx.sigmoid(gi[:H] + gg[:H])
        u = mx.sigmoid(gi[H:2 * H] + gg[H:2 * H])
        n = mx.tanh(gi[2 * H:] + r * gg[2 * H:])
        gh2 = (1.0 - u) * n + u * gh0
        o = mx.concatenate([e, gh2], axis=0) @ w["o.weight"].T + w["o.bias"]
        if self.wkind == "simplex":
            b = mx.softmax(o, axis=0) * mx.exp(w["scale"][0])
        elif self.wkind == "pos":
            x = o + mx.array(0.5413, dtype=mx.float32)
            b = (mx.log1p(mx.exp(-mx.abs(x))) + mx.maximum(x, 0.0)) * mx.array(0.25, dtype=mx.float32)
        else:
            b = o + mx.array(0.25, dtype=mx.float32)
        return (b[:, None] * za).sum(axis=0), b, gh2


def hidden_engine(base):
    """Wrap ``soma_bptt.chat.engine.Engine`` for hidden-state mixing (ONE head pass, ONE softmax)."""
    import mlx.core as mx
    from soma_bptt.chat import engine as E
    from .state_contract import StateContract

    class HiddenEngine(base):
        def __init__(self, *args, body_id_map: Optional[dict[str, int]] = None,
                     sparse_cache: Optional[Callable] = None, reroute_every: int = 0, **kw) -> None:
            self.hidden_mix = True
            self.body_id_map = dict(body_id_map or {})
            self.sparse_cache = sparse_cache
            self.reroute_every = int(reroute_every)
            if self.reroute_every < 0:
                raise ValueError("reroute_every must be nonnegative")
            self._h_gh = None
            self._align_slots = None
            self._comb_members: Optional[tuple[str, ...]] = None
            self._comb_win_start: Optional[int] = None
            super().__init__(*args, reroute_every=self.reroute_every, **kw)

        @property
        def contract(self) -> StateContract:
            if isinstance(self.cadence, int) or (isinstance(self.cadence, str) and self.cadence.isdigit()):
                cad = "once"
                r_every = int(self.cadence)
            else:
                cad = str(self.cadence)
                r_every = int(self.reroute_every) if cad == "turn" else 0
            return StateContract(
                window=0 if int(self.window) >= (1 << 39) else int(self.window),
                stride=int(self.stride),
                cadence=cad,
                reroute_every=r_every,
            )

        def window_start(self, pos: int) -> int:
            return self.contract.window_start(pos)

        def reset(self) -> None:
            super().reset()
            self._h_gh = self.combiner.init_state_mx() if (isinstance(self.combiner, HiddenCombinerMLX) and self.combiner.stateful) else None
            self._align_slots = self._compute_align_slots()
            self._comb_members = tuple(self.members)
            self._comb_win_start = int(getattr(self, "win_start", 0))

        def _compute_align_slots(self):
            if not isinstance(self.combiner, HiddenCombinerMLX) or not self.combiner.has_align:
                return None
            ids = resolve_align_body_ids(self.members, self.body_id_map, self.combiner.n_bodies)
            return self.combiner.align_params_mx(ids)

        def _comb_on(self) -> bool:
            # Hidden-state mixing handles combiner inside _mix/_fn("first"/"step"), never legacy probability cfirst/cstep
            return False

        def _comb_rebuild(self) -> None:
            self.cstate = None
            self._align_slots = self._compute_align_slots()
            win_s = int(getattr(self, "win_start", 0))
            if isinstance(self.combiner, HiddenCombinerMLX) and self.combiner.stateful:
                need_reset = self.contract.should_reset_combiner(
                    self._comb_members,
                    self.members,
                    window_restart=(self._comb_win_start is not None and win_s != self._comb_win_start),
                )
                if need_reset or self._h_gh is None:
                    self._h_gh = self.combiner.init_state_mx()
            self._comb_members = tuple(self.members)
            self._comb_win_start = win_s

        def route_due(self, pos: int, turn_start: bool = False) -> bool:
            if self.k <= 1 or self.router is None or pos == 0:
                return False
            return self.contract.route_due(pos, self.routed_at, turn_start)

        def _boundary(self, pos: int) -> bool:
            if pos >= self.window and (pos - self.window) % self.stride == 0:
                return True
            c = self.contract
            if c.reroute_every > 0 and self.route_due(pos):
                return True
            return pos % 256 == 0 and self.route_due(pos)

        def _fuse_hidden(self, h, logw, gh=None):
            if isinstance(self.combiner, HiddenCombinerMLX) and self.weights == "combiner" and h.shape[0] > 1:
                h_mix, _, gh2 = self.combiner.fuse_mx(h, self._align_slots, gh, logw=logw)
                return h_mix, gh2
            za = self.combiner.align_mx(h, self._align_slots) if isinstance(self.combiner, HiddenCombinerMLX) else h.astype(mx.float32)
            w = mx.softmax(logw.astype(mx.float32), axis=0)
            return (w[:, None] * za).sum(axis=0), gh

        def _mix(self, h, logw):
            """Mix k hidden states into ONE hidden vector -> ONE head projection -> optional sparse cache -> ONE log_softmax."""
            h_mix, gh2 = self._fuse_hidden(h, logw, self._h_gh)
            if gh2 is not None:
                self._h_gh = gh2
            lg = self.logits(h_mix[None].astype(self.dt))[0]
            if self.sparse_cache is not None:
                c_ids, c_delta, c_gamma = self.sparse_cache(self.tokens)
                lg = apply_sparse_cache_mx(lg, c_ids, c_delta, c_gamma)
            lm = lg - mx.logsumexp(lg, axis=-1)
            return lm, None

        def _fn(self, name: str):
            if name not in ("first", "step"):
                return super()._fn(name)
            # Stateful GRU combiner or dynamic sparse cache runs eagerly per token (still ONE head call, ONE softmax)
            use_stateful = isinstance(self.combiner, HiddenCombinerMLX) and self.combiner.stateful and self.weights == "combiner"
            if use_stateful or self.sparse_cache is not None:
                L, bits, n_lin, k = self.stack["L"], self.stack["bits"], self.stack["n_lin"], self.stack["k"]
                nw = len(self.stack["flat"])
                adv = super()._fn("advance")

                def first_eager(h, logw, key, recent):
                    lm, _ = self._mix(h, logw)
                    return self._pick(lm, key, recent)

                def step_eager(tok, logw, key, recent, *a):
                    out = adv(tok, *a)
                    tok2, key2, recent2 = first_eager(out[0], logw, key, recent)
                    return (tok2, key2, recent2, *out)

                return first_eager if name == "first" else step_eager

            s, st = self.sampler, self.stack
            sig = ("hidden", name, st["k"], st["L"], st["bits"], st["n_lin"], s.temperature, s.min_p, s.top_k,
                   s.repetition_penalty, getattr(s, "frequency_penalty", 0.0), getattr(s, "presence_penalty", 0.0),
                   id(self.combiner), id(self._align_slots), getattr(self, "fused", False), self.weights, getattr(s, "call_greedy", False), id(self.ban))
            if sig in self._fns:
                return self._fns[sig]
            L, bits, n_lin, k = st["L"], st["bits"], st["n_lin"], st["k"]
            nw = len(st["flat"])
            align_slots = self._align_slots

            def advance(tok, *a):
                layers, norm_f = E.layers_of(a[:nw], L, bits, n_lin)
                flat = a[nw:]
                x = mx.broadcast_to(self.embed(tok)[None], (k, self.d))
                fn_step = E.body_step_fused if getattr(self, "fused", False) else E.body_step
                h, new = fn_step(layers, norm_f, x, [(flat[2 * i], flat[2 * i + 1]) for i in range(L)])
                return (h, *[t for pair in new for t in pair])

            def first(h, logw, key, recent):
                if isinstance(self.combiner, HiddenCombinerMLX) and self.weights == "combiner" and k > 1:
                    h_mix, _, _ = self.combiner.fuse_mx(h, align_slots, None, logw=logw)
                else:
                    za = self.combiner.align_mx(h, align_slots) if isinstance(self.combiner, HiddenCombinerMLX) else h.astype(mx.float32)
                    w = mx.softmax(logw.astype(mx.float32), axis=0)
                    h_mix = (w[:, None] * za).sum(axis=0)
                lg = self.logits(h_mix[None].astype(self.dt))[0]
                lm = lg - mx.logsumexp(lg, axis=-1)
                return self._pick(lm, key, recent)

            def step(tok, logw, key, recent, *a):
                out = advance(tok, *a)
                tok2, key2, recent2 = first(out[0], logw, key, recent)
                return (tok2, key2, recent2, *out)

            fn = mx.compile({"first": first, "step": step}[name])
            self._fns[sig] = fn
            return fn

    return HiddenEngine
