"""Gated DeltaNet mixer (Yang, Kautz & Hatamizadeh 2024; the recurrence of Qwen3-Next / Kimi Linear's base), spec v1.0 body option.

Per head h with keys/values of width dk = dv = head_dim: state S_t (dk x dv),
    S_t = alpha_t (S_{t-1} - beta_t k_t (k_t^T S_{t-1})) + beta_t k_t v_t^T,   o_t = S_t^T q_t
with q, k L2-normalised per head after a short causal conv + SiLU on q, k, v; alpha_t = exp(-exp(A_log) * softplus(a(x) + dt_bias))
in (0, 1) and beta_t = sigmoid(b(x)) per head; output = o_proj(RMSNorm(o) * SiLU(g(x))). On CUDA with flash-linear-attention
installed the chunked kernel ``chunk_gated_delta_rule`` runs the tick (initial / final state, l2norm and the gate fused in the
kernel); elsewhere a pure-torch recurrence (the reference, also the decode step). State = (conv state (B, 3d, d_conv-1),
S (B, H, dk, dv)); boundary resets (``seq_idx`` / ``reset0``) are applied by splitting the tick at boundaries (``Block.core``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # type: ignore
    HAVE_FLA, FLA_IMPORT_ERROR = True, ""
except Exception as _ex:  # pragma: no cover
    chunk_gated_delta_rule = None
    HAVE_FLA, FLA_IMPORT_ERROR = False, f"{type(_ex).__name__}: {_ex}"
    if torch.cuda.is_available():
        print(f"[gdn] flash-linear-attention unavailable ({FLA_IMPORT_ERROR}); the per-token torch recurrence is ~100x slower", flush=True)


@dataclass
class GDNState:
    conv: torch.Tensor    # (B, 3d, d_conv-1)
    S: torch.Tensor       # (B, H, dk, dv) fp32

    def detach(self) -> "GDNState":
        return GDNState(self.conv.detach(), self.S.detach())


class GDNMixer(nn.Module):
    supports_seq_idx = True        # boundary resets inside one call (packed varlen fla kernel / the reference loop)

    def __init__(self, d_model: int, head_dim: int = 64, d_conv: int = 4, init_std: float = 0.02, out_scale: float = 1.0) -> None:
        super().__init__()
        assert d_model % head_dim == 0
        self.d, self.hd, self.H, self.d_conv = d_model, head_dim, d_model // head_dim, d_conv
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.conv_w = nn.Parameter(torch.randn(3 * d_model, d_conv) * (1.0 / math.sqrt(d_conv)))
        self.conv_b = nn.Parameter(torch.zeros(3 * d_model))
        self.a_proj = nn.Linear(d_model, self.H, bias=False)
        self.b_proj = nn.Linear(d_model, self.H, bias=False)
        self.A_log = nn.Parameter(torch.zeros(self.H))                     # alpha = exp(-exp(A_log) softplus(a + dt_bias))
        self.dt_bias = nn.Parameter(torch.zeros(self.H))
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_norm = nn.Parameter(torch.ones(d_model))
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        for lin in (self.qkv, self.a_proj, self.b_proj, self.g_proj):
            nn.init.normal_(lin.weight, std=init_std)
        nn.init.normal_(self.o_proj.weight, std=init_std * out_scale)

    def init_state(self, batch: int, device, dtype=torch.float32) -> GDNState:
        return GDNState(torch.zeros(batch, 3 * self.d, self.d_conv - 1, device=device, dtype=dtype),
                        torch.zeros(batch, self.H, self.hd, self.hd, device=device, dtype=torch.float32))

    @staticmethod
    def flatten(state: GDNState):
        return state.conv, state.S

    @staticmethod
    def unflatten(a, b) -> GDNState:
        return GDNState(a, b)

    # ── shared pieces ──
    def _conv(self, qkv: torch.Tensor, conv_state: torch.Tensor):
        """qkv (B, L, 3d), conv_state (B, 3d, K-1) -> (silu(conv(qkv)) (B, L, 3d), new conv state)."""
        xt = torch.cat([conv_state.to(qkv.dtype), qkv.transpose(1, 2)], dim=2)         # (B, 3d, K-1+L)
        new_conv = xt[:, :, -(self.d_conv - 1):]
        y = F.conv1d(xt, self.conv_w.to(qkv.dtype).unsqueeze(1), self.conv_b.to(qkv.dtype), groups=3 * self.d)
        return F.silu(y).transpose(1, 2), new_conv

    def _gates(self, u: torch.Tensor):
        a = self.a_proj(u).float()                                                     # (B, L, H)
        log_alpha = -torch.exp(self.A_log.float()) * F.softplus(a + self.dt_bias.float())
        beta = torch.sigmoid(self.b_proj(u).float())
        return log_alpha, beta

    def _out(self, o: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """o (B, L, d) pre-norm -> gated RMSNorm (fp32) * silu(g) -> o_proj."""
        of = o.float()
        of = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + 1e-5) * self.o_norm.float()
        g = self.g_proj(u)
        return self.o_proj((of.to(u.dtype)) * F.silu(g))

    @staticmethod
    def _l2(x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)

    # ── training: a tick (or the whole window) ──
    def forward(self, u: torch.Tensor, state: Optional[GDNState] = None, reset0: Optional[torch.Tensor] = None,
                seq_idx: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, GDNState]:
        """u (B, L, d) -> (y, new state). ``seq_idx`` (B, L) int: segment id per token; the conv and the recurrence restart
        at every change, in ONE kernel call (the fla kernel's packed variable-length mode on CUDA; the per-token reference
        elsewhere). ``reset0`` (B,) bool: drop the carried state for these rows. Both None = one continuous sequence."""
        B, L, d = u.shape
        H, hd = self.H, self.hd
        if state is None:
            state = self.init_state(B, u.device, u.dtype)
        conv_in, S0 = state.conv, state.S
        if reset0 is not None:
            keep = (~reset0).view(B, 1, 1)
            conv_in = conv_in * keep.to(conv_in.dtype)
            S0 = S0 * keep.view(B, 1, 1, 1).to(S0.dtype)
        if seq_idx is None:
            qkv, new_conv = self._conv(self.qkv(u), conv_in)
        else:
            qkv, new_conv = self._conv_segments(self.qkv(u), state.conv, seq_idx, reset0)
        q, k, v = qkv.split(d, dim=-1)
        q = q.view(B, L, H, hd); k = k.view(B, L, H, hd); v = v.view(B, L, H, hd)
        log_alpha, beta = self._gates(u)
        if HAVE_FLA and u.is_cuda:
            if seq_idx is None:
                o, S = chunk_gated_delta_rule(q=q, k=k, v=v, g=log_alpha, beta=beta, scale=1.0, initial_state=S0,
                                              output_final_state=True, use_qk_l2norm_in_kernel=True)
                o = o.reshape(B, L, d)
            else:
                o, S = self._fla_segments(q, k, v, log_alpha, beta, S0, seq_idx)
        else:
            qf, kf, vf = self._l2(q.float()), self._l2(k.float()), v.float()
            S = S0.float()
            outs = []
            change = None if seq_idx is None else (seq_idx[:, 1:] != seq_idx[:, :-1])       # (B, L-1): a new segment starts at t
            for t in range(L):
                if change is not None and t > 0:
                    S = S * (~change[:, t - 1]).view(B, 1, 1, 1).to(S.dtype)             # restart the recurrence at a boundary
                kt, vt = kf[:, t], vf[:, t]                                              # (B, H, hd)
                al, be = torch.exp(log_alpha[:, t]).view(B, H, 1, 1), beta[:, t].view(B, H, 1, 1)
                Sk = torch.einsum("bhkv,bhk->bhv", S, kt)                                  # S^T k
                S = al * (S - be * kt.unsqueeze(-1) * Sk.unsqueeze(-2)) + be * kt.unsqueeze(-1) * vt.unsqueeze(-2)
                outs.append(torch.einsum("bhkv,bhk->bhv", S, qf[:, t]))
            o = torch.stack(outs, dim=1).reshape(B, L, d).to(u.dtype)
        return self._out(o, u), GDNState(new_conv, S.to(torch.float32))

    # ── segment-aware pieces of the whole-window path ──
    def _conv_segments(self, qkv: torch.Tensor, conv_state: torch.Tensor, seq_idx: torch.Tensor, reset0: Optional[torch.Tensor]):
        """The causal conv whose taps only see tokens of the same segment (the carried state belongs to the first segment,
        or to no segment when the row starts at a boundary); same arithmetic as ``_conv`` inside a segment."""
        from .mamba2 import masked_causal_conv
        B, L, _ = qkv.shape
        xt = torch.cat([conv_state.to(qkv.dtype), qkv.transpose(1, 2)], dim=2)         # (B, 3d, K-1+L)
        new_conv = xt[:, :, -(self.d_conv - 1):]
        first = seq_idx[:, :1]
        lead = first if reset0 is None else torch.where(reset0.view(B, 1), torch.full_like(first, -1), first)
        sid = torch.cat([lead.expand(B, self.d_conv - 1), seq_idx], dim=1)
        y = masked_causal_conv(xt, self.conv_w.to(qkv.dtype).unsqueeze(1), self.conv_b.to(qkv.dtype), sid, L)
        return F.silu(y).transpose(1, 2), new_conv

    @staticmethod
    def segment_pieces(seq_idx: torch.Tensor):
        """Host-side piece table of a (B, L) segment-id tensor: ``cu`` = packed offsets (N+1,) over the row-major flattening,
        ``first`` = packed index of each row's first piece, ``last`` = of its last piece. One device->host copy."""
        B, L = seq_idx.shape
        s = seq_idx.detach().cpu()
        change = torch.ones(B, L, dtype=torch.bool)
        change[:, 1:] = s[:, 1:] != s[:, :-1]
        starts = change.flatten().nonzero().flatten()                                    # row starts and every boundary
        cu = torch.cat([starts, torch.tensor([B * L])])
        first = torch.searchsorted(starts, torch.arange(B) * L)
        last = torch.cat([first[1:], torch.tensor([len(starts)])]) - 1
        return cu, first, last

    def _fla_segments(self, q, k, v, log_alpha, beta, S0, seq_idx):
        """All (row, segment) pieces of the window as one packed variable-length call: zero initial state for every piece
        except each row's first, which carries ``S0``; the row's final state is its last piece's final state."""
        B, L, H, hd = q.shape
        cu, first, last = self.segment_pieces(seq_idx)
        n_pieces = len(cu) - 1
        init = q.new_zeros(n_pieces, H, hd, hd, dtype=torch.float32)
        init[first.to(q.device)] = S0.float()
        cu_dev = cu.to(q.device)
        o, S = chunk_gated_delta_rule(q=q.reshape(1, B * L, H, hd), k=k.reshape(1, B * L, H, hd), v=v.reshape(1, B * L, H, hd),
                                      g=log_alpha.reshape(1, B * L, H), beta=beta.reshape(1, B * L, H), scale=1.0,
                                      initial_state=init, output_final_state=True, use_qk_l2norm_in_kernel=True,
                                      cu_seqlens=cu_dev)
        return o.reshape(B, L, H * hd), S[last.to(q.device)]

    # ── decode: one token ──
    @torch.no_grad()
    def step(self, u: torch.Tensor, state: GDNState) -> tuple[torch.Tensor, GDNState]:
        y, st = self.forward(u.unsqueeze(1), state)
        return y[:, 0], st
