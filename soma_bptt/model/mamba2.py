"""Mamba-2 mixer: ``mamba_ssm`` kernels on CUDA, pure-PyTorch SSD fallback elsewhere.

The fallback implements the chunked structured-state-space-duality algorithm (Dao & Gu 2024,
``ssd_minimal``) with initial states and final-state return, so the trunk can be run window by
window (the memory bank needs that) with an exactly continuous recurrent state. ``step`` is the
single-token decode recurrence used by ``generate`` and mirrored in ``soma_bptt/mlx``.

No positional encoding anywhere (spec: Mamba needs none).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import os

from .fp8 import fp8_linear

try:  # CUDA fast path (SOMA_SSD_IMPL=torch forces the pure-PyTorch SSD even when mamba_ssm is installed)
    if os.environ.get("SOMA_SSD_IMPL", "auto") == "torch":
        raise ImportError("SOMA_SSD_IMPL=torch")
    import importlib
    import sys
    import types
    try:                                   # Mamba-1's CUDA extension is imported unconditionally by mamba_ssm/__init__;
        importlib.import_module("selective_scan_cuda")   # the Mamba-2 SSD kernels are pure Triton and do not need it
    except ImportError:
        sys.modules["selective_scan_cuda"] = types.ModuleType("selective_scan_cuda")
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined  # type: ignore
    HAVE_MAMBA_SSM = True
    MAMBA_IMPORT_ERROR = ""
except Exception as _ex:  # pragma: no cover - CPU/MPS machines, or a Triton/torch mismatch on CUDA (reported by the trainer)
    mamba_chunk_scan_combined = None
    HAVE_MAMBA_SSM = False
    MAMBA_IMPORT_ERROR = f"{type(_ex).__name__}: {_ex}"
USE_SSD_OP = os.environ.get("SOMA_SSD_OP", "1") != "0"      # the custom-op wrapper (ssd_op.py); 0 = call the library Function directly


@dataclass
class Mamba2State:
    conv: torch.Tensor   # (B, conv_dim, d_conv - 1): last inputs of the causal conv
    ssm: torch.Tensor    # (B, n_heads, headdim, d_state)

    def detach(self) -> "Mamba2State":
        return Mamba2State(self.conv.detach(), self.ssm.detach())


def segsum(x: torch.Tensor) -> torch.Tensor:
    """x (..., T) -> (..., T, T) with out[i, j] = sum_{k=j+1..i} x_k for i >= j, -inf above the diagonal."""
    T = x.size(-1)
    x = x[..., None].expand(*x.shape, T)                       # (..., T(i), T(j)) along the last axis j
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    out = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0)
    return out.masked_fill(~mask, float("-inf"))


def ssd_chunked(X: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor,
                chunk: int, initial_states: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch SSD. X (b,L,h,p), dt (b,L,h) >= 0, A (h,) < 0, B/C (b,L,h,n).
    Returns y (b,L,h,p) and the final state (b,h,p,n). Pads L to a multiple of ``chunk`` with dt=0
    (no state change) and drops the padded outputs."""
    b, L, h, p = X.shape
    n = B.shape[-1]
    pad = (-L) % chunk
    if pad:
        X = F.pad(X, (0, 0, 0, 0, 0, pad))
        dt = F.pad(dt, (0, 0, 0, pad))
        B = F.pad(B, (0, 0, 0, 0, 0, pad))
        C = F.pad(C, (0, 0, 0, 0, 0, pad))
    Lp = L + pad
    c = Lp // chunk
    Xd = X * dt[..., None]                                                   # discretized input
    A_dt = A.view(1, 1, h) * dt                                              # (b, Lp, h)
    Xd = Xd.view(b, c, chunk, h, p)
    B = B.view(b, c, chunk, h, n)
    C = C.view(b, c, chunk, h, n)
    A_dt = A_dt.view(b, c, chunk, h).permute(0, 3, 1, 2)                     # (b, h, c, l)
    A_cumsum = torch.cumsum(A_dt, dim=-1)
    # 1. intra-chunk (diagonal blocks)
    Lmat = torch.exp(segsum(A_dt))                                           # (b, h, c, l, s)
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, Lmat, Xd)
    # 2. per-chunk states
    decay_states = torch.exp(A_cumsum[..., -1:] - A_cumsum)                  # (b, h, c, l)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, Xd)
    # 3. inter-chunk recurrence
    if initial_states is None:
        initial_states = torch.zeros_like(states[:, :1])
    else:
        initial_states = initial_states.unsqueeze(1).to(states.dtype)
    states = torch.cat([initial_states, states], dim=1)                      # (b, c+1, h, p, n)
    decay_chunk = torch.exp(segsum(F.pad(A_cumsum[..., -1], (1, 0))))       # (b, h, c+1, c+1)
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states, final_state = new_states[:, :-1], new_states[:, -1]
    # 4. state -> output
    state_decay_out = torch.exp(A_cumsum)
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, states, state_decay_out)
    Y = (Y_diag + Y_off).reshape(b, Lp, h, p)[:, :L]
    return Y, final_state


def ssd_reference(X, dt, A, B, C, initial_state=None):
    """Sequential recurrence (test oracle). Same signature/shapes as ssd_chunked."""
    b, L, h, p = X.shape
    n = B.shape[-1]
    state = torch.zeros(b, h, p, n, dtype=X.dtype, device=X.device) if initial_state is None else initial_state.clone()
    ys = []
    for t in range(L):
        dA = torch.exp(dt[:, t] * A.view(1, h))                                      # (b, h)
        state = state * dA[:, :, None, None] + (dt[:, t, :, None, None] * X[:, t, :, :, None] * B[:, t, :, None, :])
        ys.append(torch.einsum("bhpn,bhn->bhp", state, C[:, t]))
    return torch.stack(ys, 1), state


class RMSNormGated(nn.Module):
    """y = rmsnorm(y * silu(z)) * w  (mamba_ssm RMSNormGated, norm_before_gate=False)."""

    def __init__(self, d: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        y = y * F.silu(z)
        yf = y if y.dtype == torch.float64 else y.float()
        var = yf.pow(2).mean(-1, keepdim=True)
        return (yf * torch.rsqrt(var + self.eps)).to(y.dtype) * self.weight


CONV_LAST = os.environ.get("SOMA_CONV_LAST", "0") == "1"     # 1 = the conv with the channels last. Measured 2026-11-23 on an RTX 5090: no gain (123.3k against 123.7k tokens/s), so it is off


def masked_causal_conv(xt: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], sid: torch.Tensor, L: int) -> torch.Tensor:
    """Depthwise causal conv (same arithmetic as ``F.conv1d(xt, weight, bias, groups=C)``) whose taps only see tokens of the
    same segment: ``xt`` (B, C, K-1+L) is the carried conv state followed by the tick, ``sid`` (B, K-1+L) the segment id of
    every column (-1 = no segment: a reset carried state). K shifted multiply-adds, no kernel dependency."""
    K = weight.shape[-1]
    cur = sid[:, K - 1:K - 1 + L].unsqueeze(1)
    y = torch.zeros(xt.shape[0], xt.shape[1], L, dtype=xt.dtype, device=xt.device)
    for j in range(K):
        m = (sid[:, j:j + L].unsqueeze(1) == cur).to(xt.dtype)
        y = y + weight[:, 0, j].view(1, -1, 1) * xt[:, :, j:j + L] * m
    if bias is not None:
        y = y + bias.view(1, -1, 1)
    return y


def masked_causal_conv_last(xt: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], sid: torch.Tensor, L: int) -> torch.Tensor:
    """``masked_causal_conv`` with the channels LAST: ``xt`` (B, K-1+L, C) -> (B, L, C), the same multiply-adds in the same
    order (bit for bit the same numbers). The activations of a block are (B, L, C): with the channels second, the conv's input
    and output were each copied once more through a transpose (strided copies of 100 MB and more per block; 2026-11-23:
    about 30 ms of an update)."""
    K = weight.shape[-1]
    cur = sid[:, K - 1:K - 1 + L].unsqueeze(2)
    y = torch.zeros(xt.shape[0], L, xt.shape[2], dtype=xt.dtype, device=xt.device)
    for j in range(K):
        m = (sid[:, j:j + L].unsqueeze(2) == cur).to(xt.dtype)
        y = y + weight[:, 0, j].view(1, 1, -1) * xt[:, j:j + L] * m
    if bias is not None:
        y = y + bias.view(1, 1, -1)
    return y


class Mamba2Mixer(nn.Module):
    def __init__(self, d_model: int, d_state: int = 128, headdim: int = 64, expand: int = 2, d_conv: int = 4,
                 chunk_size: int = 256, norm_eps: float = 1e-5, init_std: float = 0.02, out_scale: float = 1.0,
                 dt_min: float = 0.001, dt_max: float = 0.1, A_init_range=(1, 16)) -> None:
        super().__init__()
        self.d_model, self.d_state, self.headdim, self.d_conv, self.chunk_size = d_model, d_state, headdim, d_conv, chunk_size
        self.d_inner = expand * d_model
        self.n_heads = self.d_inner // headdim
        self.conv_dim = self.d_inner + 2 * d_state
        d_in_proj = 2 * self.d_inner + 2 * d_state + self.n_heads
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=False)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, d_conv, groups=self.conv_dim, bias=True)
        dt = torch.exp(torch.rand(self.n_heads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))      # inverse softplus
        self.A_log = nn.Parameter(torch.log(torch.empty(self.n_heads).uniform_(*A_init_range)))
        self.D = nn.Parameter(torch.ones(self.n_heads))
        self.norm = RMSNormGated(self.d_inner, eps=norm_eps)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        nn.init.normal_(self.in_proj.weight, std=init_std)
        nn.init.normal_(self.out_proj.weight, std=init_std * out_scale)
        self._no_wd = ("A_log", "D", "dt_bias")
        self.fp8 = False                       # --fp8 1 (SomaLM.set_fp8): both projections on FP8 operands (model/fp8.py)

    @staticmethod
    def flatten(state: Mamba2State):
        return state.conv, state.ssm

    @staticmethod
    def unflatten(a, b) -> Mamba2State:
        return Mamba2State(a, b)

    def init_state(self, batch: int, device, dtype=torch.float32) -> Mamba2State:
        return Mamba2State(torch.zeros(batch, self.conv_dim, self.d_conv - 1, device=device, dtype=dtype),
                           torch.zeros(batch, self.n_heads, self.headdim, self.d_state, device=device, dtype=dtype))

    def _split(self, zxbcdt: torch.Tensor):
        z, xBC, dt = torch.split(zxbcdt, [self.d_inner, self.conv_dim, self.n_heads], dim=-1)
        return z, xBC, dt

    def forward(self, u: torch.Tensor, state: Optional[Mamba2State] = None, seq_idx: Optional[torch.Tensor] = None,
                reset0: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, Mamba2State]:
        """u (B, L, d_model) -> (y (B, L, d_model), new state). ``state`` carries conv + SSM state.
        ``seq_idx`` (B, L) int: segment id per token; the conv and the scan restart at every change (no information
        crosses a segment boundary). ``reset0`` (B,) bool: the carried state is dropped for these rows (the tick starts
        at a boundary). Both None = one continuous sequence (the default)."""
        Bsz, L, _ = u.shape
        if state is None:
            state = self.init_state(Bsz, u.device, u.dtype)
        if self.fp8:
            z, xBC, dt = self._split(fp8_linear(u, self.in_proj.weight))
        else:
            z, xBC, dt = self._split(self.in_proj(u))
        keep = None if reset0 is None else (~reset0).view(Bsz, 1, 1)
        if seq_idx is None:
            # causal depthwise conv with carried state
            conv_in = state.conv.to(xBC.dtype) if keep is None else state.conv.to(xBC.dtype) * keep.to(xBC.dtype)
            xt = torch.cat([conv_in, xBC.transpose(1, 2)], dim=2)                       # (B, conv_dim, d_conv-1+L)
            new_conv = xt[:, :, -(self.d_conv - 1):]
            xBC = F.silu(F.conv1d(xt, self.conv1d.weight, self.conv1d.bias, groups=self.conv_dim)).transpose(1, 2)
        else:
            first = seq_idx[:, :1]
            lead = first if reset0 is None else torch.where(reset0.view(Bsz, 1), torch.full_like(first, -1), first)
            sid = torch.cat([lead.expand(Bsz, self.d_conv - 1), seq_idx], dim=1)
            if CONV_LAST:                      # channels last: no transposed copy of the conv's input and output
                xt = torch.cat([state.conv.to(xBC.dtype).transpose(1, 2), xBC], dim=1)      # (B, d_conv-1+L, conv_dim)
                new_conv = xt[:, -(self.d_conv - 1):].transpose(1, 2).contiguous()        # the state keeps its (B, conv_dim, d_conv-1)
                xBC = F.silu(masked_causal_conv_last(xt, self.conv1d.weight, self.conv1d.bias, sid, L))
            else:
                xt = torch.cat([state.conv.to(xBC.dtype), xBC.transpose(1, 2)], dim=2)
                new_conv = xt[:, :, -(self.d_conv - 1):]
                xBC = F.silu(masked_causal_conv(xt, self.conv1d.weight, self.conv1d.bias, sid, L)).transpose(1, 2)
        x, Bm, Cm = torch.split(xBC, [self.d_inner, self.d_state, self.d_state], dim=-1)
        wd = torch.float64 if u.dtype == torch.float64 else torch.float32          # working precision of the scan
        A = -torch.exp(self.A_log.to(wd))
        x = x.view(Bsz, L, self.n_heads, self.headdim)
        if HAVE_MAMBA_SSM and u.is_cuda:
            # SOMA_SSD_CHUNK: another chunk length for the scan's kernels. The chunking is how the scan is computed, not what it
            # computes: the result is the same up to rounding, only the speed changes (a bench knob; the config's value otherwise)
            chunk = min(int(os.environ.get("SOMA_SSD_CHUNK", "0") or 0) or self.chunk_size, max(16, L))
            init = state.ssm.to(x.dtype)
            if keep is not None:
                init = init * keep.view(Bsz, 1, 1, 1).to(init.dtype)
            # mamba_ssm's varlen convention: the piece with id 0 is the one the initial state belongs to (chunk 0 compares
            # against a previous id of 0; the backward scales dinitial_states where the id is 0), so ids are tick-relative
            sidx = None if seq_idx is None else (seq_idx - seq_idx[:, :1]).to(torch.int32).contiguous()
            if USE_SSD_OP:                     # opaque custom op: torch.compile keeps the tick stack in one graph
                from .ssd_op import ssd_scan
                y, final = ssd_scan(x, dt, A, Bm.unsqueeze(2).contiguous(), Cm.unsqueeze(2).contiguous(), self.D, self.dt_bias, init, chunk, sidx)
            else:
                y, final = mamba_chunk_scan_combined(
                    x, dt, A, Bm.unsqueeze(2), Cm.unsqueeze(2), chunk_size=chunk, D=self.D, z=None,
                    dt_bias=self.dt_bias, initial_states=init, seq_idx=sidx, return_final_states=True, dt_softplus=True)
            # the kernel consumes the carried state in the activation dtype (bf16 under autocast), so carrying it in that
            # dtype is numerically identical and halves the state memory saved at every tick boundary
            final = final.to(x.dtype)
        else:
            dt_sp = F.softplus(dt.to(wd) + self.dt_bias.to(wd))
            Bh = Bm.unsqueeze(2).expand(Bsz, L, self.n_heads, self.d_state)
            Ch = Cm.unsqueeze(2).expand(Bsz, L, self.n_heads, self.d_state)
            init_all = state.ssm.to(wd)
            if keep is not None:
                init_all = init_all * keep.view(Bsz, 1, 1, 1).to(wd)
            if seq_idx is None:
                y, final = ssd_chunked(x.to(wd), dt_sp, A, Bh.to(wd), Ch.to(wd), min(self.chunk_size, L), initial_states=init_all)
            else:                              # reference path: every segment piece is its own scan from a zero state
                y = torch.zeros(Bsz, L, self.n_heads, self.headdim, dtype=wd, device=u.device)
                final = torch.zeros_like(init_all)
                sid = seq_idx.tolist()
                for b in range(Bsz):
                    starts = [0] + [t for t in range(1, L) if sid[b][t] != sid[b][t - 1]] + [L]
                    st = init_all[b:b + 1]
                    for a0, a1 in zip(starts[:-1], starts[1:]):
                        if a0 > 0:
                            st = torch.zeros_like(st)
                        yy, st = ssd_chunked(x[b:b + 1, a0:a1].to(wd), dt_sp[b:b + 1, a0:a1], A, Bh[b:b + 1, a0:a1].to(wd),
                                             Ch[b:b + 1, a0:a1].to(wd), min(self.chunk_size, a1 - a0), initial_states=st)
                        y[b:b + 1, a0:a1] = yy
                    final[b:b + 1] = st
            y = y + x.to(wd) * self.D.to(wd).view(1, 1, -1, 1)
            y = y.to(u.dtype)
        y = y.reshape(Bsz, L, self.d_inner)
        y = self.norm(y, z)
        if self.fp8:
            y = fp8_linear(y, self.out_proj.weight)
        else:
            y = self.out_proj(y)
        return y, Mamba2State(new_conv, final if (HAVE_MAMBA_SSM and u.is_cuda) else final.to(state.ssm.dtype))

    @torch.no_grad()
    def step(self, u: torch.Tensor, state: Mamba2State) -> tuple[torch.Tensor, Mamba2State]:
        """Single-token decode: u (B, d_model). Exactly the recurrence the MLX decoder implements."""
        z, xBC, dt = self._split(self.in_proj(u))
        xt = torch.cat([state.conv, xBC.unsqueeze(-1)], dim=-1)                              # (B, conv_dim, d_conv)
        new_conv = xt[:, :, 1:]
        xBC = F.silu((xt * self.conv1d.weight.squeeze(1)).sum(-1) + self.conv1d.bias)
        x, Bm, Cm = torch.split(xBC, [self.d_inner, self.d_state, self.d_state], dim=-1)
        wd = torch.float64 if u.dtype == torch.float64 else torch.float32
        A = -torch.exp(self.A_log.to(wd))
        dt = F.softplus(dt.to(wd) + self.dt_bias.to(wd))                                     # (B, h)
        dA = torch.exp(dt * A)                                                               # (B, h)
        x = x.view(-1, self.n_heads, self.headdim).to(wd)
        dBx = dt[:, :, None, None] * x[:, :, :, None] * Bm.to(wd)[:, None, None, :]
        ssm = state.ssm.to(wd) * dA[:, :, None, None] + dBx
        y = (torch.einsum("bhpn,bn->bhp", ssm, Cm.to(wd)) + x * self.D.to(wd).view(1, -1, 1)).to(u.dtype)
        y = self.norm(y.reshape(-1, self.d_inner), z)
        return self.out_proj(y), Mamba2State(new_conv, ssm)
