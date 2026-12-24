"""Permutation-equivariant 1-Head Single-Softmax Hidden-Space Panel Combiner (``SetHiddenCombiner`` / ``Aligned-Set-MLP-64``).

Combines ``k`` active Mamba-2 bodies' final hidden states ``h`` ``(k, d)`` + turn-level ``last_user`` router
log-weights ``logw`` ``(k,)`` into a SINGLE mixed hidden vector ``h_mix`` ``(d,)`` before ONE shared output-head
projection ``h_mix @ E.T`` and ONE softmax:

  0. Optional per-body diagonal affine alignment into the seed's coordinate frame (``akind="diag"``):
       ``za_0 = h_0`` (slot 0 seed = identity)
       ``za_s = h_s * exp(align.a[b_s]) + align.c[b_s]``  for ``s >= 1``
  1. Per-slot projection: ``p = SiLU((za / 32.0) @ W_p.T + b_p)`` ``(k, width)``
  2. Slot cross-context, query-key attention, and optional geometric norm/agreement features (``use_geom=True``):
       ``ctx = mean_j(p_j)`` ``(1, width)``
       ``qk  = sum_d(q_proj(ctx) * k_proj(p)) / sqrt(width)`` ``(k,)``
       ``g   = [rms(za)/8, cos(za, za_0), cos(za, mean(u)), is_seed, log_softmax(logw)]`` ``(k, 5)``
       ``delta = (SiLU([p, p - ctx] @ W_h.T + b_h (+ g @ W_g.T + b_g)) @ W_o.T + b_o)[..., 0] + qk`` ``(k,)``
  3. Router-prior residual skip (zero-init ``q_proj, out_proj, align`` + ``prior_eta = 1.0`` -> epoch 0 equals exact router prior):
       ``scores = delta + prior_eta * log_softmax(logw)``
       ``b = softmax(scores)`` ``(k,)``
       ``h_mix = sum_s b_s * za_s`` ``(d,)``

100% stateless across tokens (temporal memory lives natively in each body's 11-layer Mamba-2 SSM + conv1d),
so ``HiddenCombinerMLX`` compiles ``advance + Aligned-Set-MLP-64 + 1x quantized_matmul + 1x logsumexp`` into ONE
fused Metal graph via ``mx.compile`` (``~490-525 tok/s`` on M4 Max Mac Studio).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
from torch import nn


class SetHiddenCombiner(nn.Module):
    input_set = "hidden"
    arch = "set_mlp"

    def __init__(
        self,
        dim: int = 1024,
        width: int = 64,
        n_bodies: int = 0,
        akind: str = "none",
        use_geom: bool = False,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.width = int(width)
        self.n_bodies = int(n_bodies)
        self.akind = str(akind)
        self.use_geom = bool(use_geom)
        self.has_align = self.akind != "none" and self.n_bodies > 0

        self.in_proj = nn.Linear(self.dim, self.width)
        self.q_proj = nn.Linear(self.width, self.width)
        self.k_proj = nn.Linear(self.width, self.width)
        self.h_proj = nn.Linear(2 * self.width, self.width)
        self.geom_proj = nn.Linear(5, self.width) if self.use_geom else None
        self.out_proj = nn.Linear(self.width, 1)
        self.prior_eta = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        if self.has_align:
            self.align = nn.Module()
            a_dim = 1 if self.akind == "scalar" else self.dim
            self.align.a = nn.Parameter(torch.zeros(self.n_bodies, a_dim, dtype=torch.float32))
            self.align.c = nn.Parameter(torch.zeros(self.n_bodies, self.dim, dtype=torch.float32))
        else:
            self.align = None

        # Zero-initialize residual heads so epoch 0 equals exact router-weighted hidden mixing
        nn.init.zeros_(self.q_proj.weight)
        nn.init.zeros_(self.q_proj.bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        if self.geom_proj is not None:
            nn.init.zeros_(self.geom_proj.weight)
            nn.init.zeros_(self.geom_proj.bias)

    def align_hidden(
        self,
        hidden: torch.Tensor,
        body_ids: Optional[torch.Tensor | Sequence[int]] = None,
    ) -> torch.Tensor:
        """Align ``hidden`` ``(..., k, d)`` into the seed's coordinate frame; slot 0 / seed stays identity."""
        hf = hidden.float()
        if not self.has_align or self.align is None or body_ids is None:
            return hf
        seed_id = self.n_bodies - 1
        bid = torch.as_tensor(body_ids, dtype=torch.long, device=hf.device)
        if bid.ndim == 1:
            bid = bid.expand(*hf.shape[:-1])
        safe_bid = bid.clamp(0, seed_id)
        scale = torch.exp(self.align.a[safe_bid])
        bias = self.align.c[safe_bid]
        mask = (bid >= 0) & (bid < seed_id)
        # Force slot 0 to always remain identity
        slot_idx = torch.arange(hf.shape[-2], device=hf.device)
        mask = mask & (slot_idx != 0)
        m = mask.unsqueeze(-1)
        return torch.where(m, hf * scale + bias, hf)

    def _geom_features(self, za: torch.Tensor, lw: torch.Tensor) -> torch.Tensor:
        sq = za * za
        rms = torch.sqrt(sq.mean(dim=-1) + 1e-6) * (1.0 / 8.0)
        u = za * torch.rsqrt(sq.sum(dim=-1, keepdim=True) + 1e-6)
        cos_seed = (u * u[..., 0:1, :]).sum(dim=-1)
        u_mean = u.mean(dim=-2, keepdim=True)
        cos_panel = (u * u_mean).sum(dim=-1)
        k = za.shape[-2]
        is_seed = torch.zeros((*za.shape[:-2], k), dtype=za.dtype, device=za.device)
        is_seed[..., 0] = 1.0
        return torch.stack([rms, cos_seed, cos_panel, is_seed, lw], dim=-1)

    def compute_weights_and_aligned(
        self,
        hidden: torch.Tensor,
        logw: Optional[torch.Tensor] = None,
        body_ids: Optional[torch.Tensor | Sequence[int]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(weights (..., k), aligned_hidden (..., k, d))``."""
        za = self.align_hidden(hidden, body_ids=body_ids)
        p = torch.nn.functional.silu((za / 32.0) @ self.in_proj.weight.T + self.in_proj.bias)
        ctx = p.mean(dim=-2, keepdim=True)
        qk = (self.q_proj(ctx) * self.k_proj(p)).sum(dim=-1) / math.sqrt(float(self.width))
        cat = torch.cat([p, p - ctx.expand_as(p)], dim=-1)
        h_pre = cat @ self.h_proj.weight.T + self.h_proj.bias
        if logw is not None:
            lw = logw.float()
            lw = lw - torch.logsumexp(lw, dim=-1, keepdim=True)
        else:
            lw = torch.zeros(za.shape[:-1], dtype=za.dtype, device=za.device)
        if self.geom_proj is not None:
            g = self._geom_features(za, lw)
            h_pre = h_pre + (g @ self.geom_proj.weight.T + self.geom_proj.bias)
        h_s = torch.nn.functional.silu(h_pre)
        delta = (h_s @ self.out_proj.weight.T + self.out_proj.bias).squeeze(-1) + qk
        scores = delta + self.prior_eta * lw if logw is not None else delta
        return torch.softmax(scores, dim=-1), za

    def compute_weights(
        self,
        hidden: torch.Tensor,
        logw: Optional[torch.Tensor] = None,
        body_ids: Optional[torch.Tensor | Sequence[int]] = None,
    ) -> torch.Tensor:
        """``hidden`` ``(..., k, d)``, optional ``logw`` ``(..., k)`` -> mixture weights ``(..., k)``."""
        b, _ = self.compute_weights_and_aligned(hidden, logw=logw, body_ids=body_ids)
        return b

    def forward(
        self,
        hidden: torch.Tensor,
        logw: Optional[torch.Tensor] = None,
        body_ids: Optional[torch.Tensor | Sequence[int]] = None,
    ) -> torch.Tensor:
        """Fuse ``hidden`` ``(..., k, d)`` -> ``h_mix`` ``(..., d)``."""
        b, za = self.compute_weights_and_aligned(hidden, logw=logw, body_ids=body_ids)
        return (b.unsqueeze(-1) * za).sum(dim=-2)

    def checkpoint(self) -> dict:
        return {
            "input_set": self.input_set,
            "arch": self.arch,
            "dim": self.dim,
            "width": self.width,
            "n_bodies": self.n_bodies,
            "akind": self.akind,
            "use_geom": self.use_geom,
            "state": {k: v.detach().cpu().float() for k, v in self.state_dict().items()},
        }

    @classmethod
    def load(cls, ck: dict) -> "SetHiddenCombiner":
        if ck.get("input_set") != "hidden":
            raise ValueError(f"SetHiddenCombiner expected input_set='hidden', got {ck.get('input_set')!r}")
        state = ck.get("state") or ck.get("net") or {}
        dim = int(ck.get("dim", state["in_proj.weight"].shape[1]))
        width = int(ck.get("width", state["in_proj.weight"].shape[0]))
        has_align_state = "align.c" in state and "align.a" in state
        n_bodies = int(ck.get("n_bodies", state["align.c"].shape[0] if has_align_state else 0))
        akind = str(
            ck.get("akind")
            or ("none" if not has_align_state else ("scalar" if state["align.a"].shape[-1] == 1 else "diag"))
        )
        use_geom = bool(ck.get("use_geom", "geom_proj.weight" in state))
        net = cls(dim=dim, width=width, n_bodies=n_bodies, akind=akind, use_geom=use_geom)
        net.load_state_dict(state)
        return net
