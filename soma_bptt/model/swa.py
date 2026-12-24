"""Sliding-window attention mixer with an attention sink (spec v1.0 section 3.2): exact recall of the last ``window``
tokens at a fixed cost, no positional encoding (NoPE inside the window), GQA (``kv_heads`` key/value heads shared by
``d_model / head_dim`` query heads).

State = the ring of the last ``window`` keys and values, (B, W, kv_heads, head_dim) each, carried across ticks exactly like
the Mamba-2 state (so BPTT reaches the keys written in earlier ticks). Keys carry one extra channel, a visibility bias:
0 for a written slot, -1e4 for a slot never written (the query has a constant 1 in that channel), so unwritten slots are
invisible with no position bookkeeping, identically in training and decode. The sink is a learned key with a zero value
(one extra column, always visible).

Boundary resets (``seq_idx`` / ``reset0`` from the forward plan): a query attends only to keys of its own segment; the
carried ring is visible only to the tick's first segment, and only when the tick does not start at a boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import os

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SWAState:
    k: torch.Tensor      # (B, W, nkv, hd+1) the last W keys in position order (oldest first); channel hd = visibility bias
    v: torch.Tensor      # (B, W, nkv, hd)
    pos: int = 0         # tokens seen (decode only; the training path carries position through the tick plan)

    def detach(self) -> "SWAState":
        return SWAState(self.k.detach(), self.v.detach(), self.pos)


class SWAMixer(nn.Module):
    def __init__(self, d_model: int, window: int = 4096, kv_heads: int = 2, head_dim: int = 64, init_std: float = 0.02,
                 out_scale: float = 1.0) -> None:
        super().__init__()
        assert d_model % head_dim == 0
        self.d_model, self.window, self.nkv, self.hd = d_model, int(window), int(kv_heads), int(head_dim)
        self.nq = d_model // head_dim
        assert self.nq % self.nkv == 0
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, self.nkv * self.hd, bias=False)
        self.v = nn.Linear(d_model, self.nkv * self.hd, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)
        self.sink_k = nn.Parameter(torch.zeros(self.nkv, self.hd))          # learned sink key, zero value
        self.invisible = -1e4                                                 # visibility bias of an unwritten slot (fp16-safe)
        # extra key/query channels: the visibility channel plus zero padding so the head dim stays a multiple of 8 on CUDA
        # (SOMA_SWA_PAD=8 -> head dim hd+8; the default 1 keeps the original hd+1). SOMA_SWA_SDPA=math|efficient|flash pins the backend.
        self.pad = int(os.environ.get("SOMA_SWA_PAD", "8"))        # 8: a compiled CUDA tick with head dim 65 gave NaN gradients from step 1; 72 is finite (swa_diag_{a,b,c}, 2026-11-04)
        self.sdpa_backend = os.environ.get("SOMA_SWA_SDPA", "")
        for lin in (self.q, self.k, self.v):
            nn.init.normal_(lin.weight, std=init_std)
        nn.init.normal_(self.o.weight, std=init_std * out_scale)

    # ── state plumbing shared with the other mixers ──
    def init_state(self, batch: int, device, dtype=torch.float32) -> SWAState:
        k = torch.zeros(batch, self.window, self.nkv, self.hd + self.pad, device=device, dtype=dtype)
        k[..., self.hd] = self.invisible
        v = torch.zeros(batch, self.window, self.nkv, self.hd, device=device, dtype=dtype)
        return SWAState(k, v, 0)

    @staticmethod
    def flatten(state: SWAState):
        return state.k, state.v

    @staticmethod
    def unflatten(a, b) -> SWAState:
        return SWAState(a, b, 0)

    def _with_bias(self, k: torch.Tensor) -> torch.Tensor:
        """Append the visibility channel (0 = visible) and the zero padding to new keys (..., hd) -> (..., hd+pad)."""
        return torch.cat([k, torch.zeros_like(k[..., :1]).expand(*k.shape[:-1], self.pad)], dim=-1)

    def _q_ext(self, q: torch.Tensor) -> torch.Tensor:
        one = torch.ones_like(q[..., :1])
        return torch.cat([q, one, torch.zeros_like(q[..., :1]).expand(*q.shape[:-1], self.pad - 1)], dim=-1) if self.pad > 1 else torch.cat([q, one], dim=-1)

    def _sdpa(self, q, k, v, mask=None):
        """SDPA with an optional pinned backend (CUDA only; the diagnostic knob SOMA_SWA_SDPA)."""
        kw = dict(enable_gqa=True, scale=1.0 / self.hd ** 0.5)
        if mask is not None:
            kw["attn_mask"] = mask
        if self.sdpa_backend and q.is_cuda:
            from torch.nn.attention import sdpa_kernel, SDPBackend
            be = {"math": SDPBackend.MATH, "efficient": SDPBackend.EFFICIENT_ATTENTION, "flash": SDPBackend.FLASH_ATTENTION}[self.sdpa_backend]
            with sdpa_kernel([be]):
                return F.scaled_dot_product_attention(q, k, v, **kw)
        return F.scaled_dot_product_attention(q, k, v, **kw)

    # ── training: a tick of L tokens with the carried ring ──
    def forward(self, u: torch.Tensor, state: Optional[SWAState] = None, seq_idx: Optional[torch.Tensor] = None,
                reset0: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, SWAState]:
        B, L, d = u.shape
        W, nq, nkv, hd = self.window, self.nq, self.nkv, self.hd
        if state is None:
            state = self.init_state(B, u.device, u.dtype)
        q = self._q_ext(self.q(u).view(B, L, nq, hd))
        k_new = self._with_bias(self.k(u).view(B, L, nkv, hd))
        v_new = self.v(u).view(B, L, nkv, hd)
        Kc, Vc = state.k.to(k_new.dtype), state.v.to(v_new.dtype)
        sink = self._with_bias(self.sink_k.to(k_new.dtype).view(1, 1, nkv, hd)).expand(B, 1, nkv, hd + self.pad)
        K = torch.cat([sink, Kc, k_new], dim=1)                                        # (B, 1+W+L, nkv, hd+1)
        V = torch.cat([torch.zeros_like(sink[..., :hd]), Vc, v_new], dim=1)
        dev = u.device
        i = torch.arange(L, device=dev)
        # visibility: sink always; ring slot j' (0..W-1, oldest first) iff j' > i (inside the window); tick key j iff j <= i and i - j < W
        jr = torch.arange(W, device=dev)
        ring_ok = jr.view(1, W) > i.view(L, 1)                                         # (L, W)
        if reset0 is not None:                                                         # a tick that starts at a boundary drops the ring
            ring_ok = ring_ok.view(1, L, W) & (~reset0).view(B, 1, 1)
        jt = torch.arange(L, device=dev)
        tick_ok = (jt.view(1, L) <= i.view(L, 1)) & (i.view(L, 1) - jt.view(1, L) < W)   # (L, L)
        if seq_idx is not None:                                                        # no attention across segment boundaries
            rel = seq_idx - seq_idx[:, :1]                                             # (B, L); the first segment of the tick is 0
            ring_ok = ring_ok.reshape(-1, L, W) & (rel == 0).view(B, L, 1)
            tick_ok = tick_ok.view(1, L, L) & (seq_idx.view(B, L, 1) == seq_idx.view(B, 1, L))
        else:
            ring_ok = ring_ok.reshape(-1, L, W).expand(B, L, W)
            tick_ok = tick_ok.view(1, L, L).expand(B, L, L)
        mask = torch.cat([torch.ones(B, L, 1, dtype=torch.bool, device=dev), ring_ok, tick_ok], dim=2)   # (B, L, 1+W+L)
        qh = q.transpose(1, 2)                                                          # (B, nq, L, hd)
        Kh = K.transpose(1, 2)                                                          # (B, nkv, 1+W+L, hd)
        Vh = V.transpose(1, 2)
        out = self._sdpa(qh, Kh, Vh, mask.unsqueeze(1))                                   # (B, nq, L, hd)
        y = self.o(out.transpose(1, 2).reshape(B, L, d))
        ring_k = torch.cat([Kc, k_new], dim=1)[:, -W:]                                  # the last W positions, oldest first
        ring_v = torch.cat([Vc, v_new], dim=1)[:, -W:]
        return y, SWAState(ring_k, ring_v, state.pos + L)

    # ── decode: one token, the ring written in place at the oldest slot ──
    @torch.no_grad()
    def step(self, u: torch.Tensor, state: SWAState) -> tuple[torch.Tensor, SWAState]:
        B, d = u.shape
        W, nq, nkv, hd = self.window, self.nq, self.nkv, self.hd
        q = self._q_ext(self.q(u).view(B, nq, 1, hd))
        k1 = self._with_bias(self.k(u).view(B, 1, nkv, hd))
        v1 = self.v(u).view(B, 1, nkv, hd)
        ring_k = torch.cat([state.k[:, 1:], k1], dim=1)                                 # drop the oldest, append the newest (oldest first)
        ring_v = torch.cat([state.v[:, 1:], v1], dim=1)
        sink = self._with_bias(self.sink_k.to(ring_k.dtype).view(1, 1, nkv, hd)).expand(B, 1, nkv, hd + self.pad)
        K = torch.cat([sink, ring_k], dim=1).transpose(1, 2)                            # (B, nkv, 1+W, hd+1)
        V = torch.cat([torch.zeros_like(sink[..., :hd]), ring_v], dim=1).transpose(1, 2)
        out = self._sdpa(q, K, V)                                                         # (B, nq, 1, hd)
        y = self.o(out.transpose(1, 2).reshape(B, d))
        return y, SWAState(ring_k, ring_v, state.pos + 1)
