"""The Mamba-2 chunked scan (``mamba_ssm``'s Triton kernels) as opaque, differentiable custom ops.

``mamba_chunk_scan_combined`` is an ``autograd.Function`` whose forward launches Triton kernels through
``@triton.autotune`` wrappers; ``torch.compile`` cannot trace through it and breaks the graph at every
mixer call (one per block and tick), and AOTAutograd would trace *into* a plain Python backward and hit
the kernels with fake tensors. The documented pattern (PyTorch custom-op recipe; the same shape as the
community ``Hazan-Lab/Mamba_500M/ssm_compilable.py``) is to register the forward AND the backward as
``torch.library.custom_op`` with fake kernels and bridge them with ``register_autograd``: Dynamo keeps the
whole tick stack in one graph (one CUDA graph under ``mode="reduce-overhead"``) and the kernels run as
black boxes. Numerics are identical: the ops call the library's ``_mamba_chunk_scan_combined_fwd`` /
``_bwd`` exactly as the library's own Function does (with initial and final states, ``dt_softplus``).
"""
from __future__ import annotations

from typing import Optional

import torch

try:
    from .mamba2 import HAVE_MAMBA_SSM
    if not HAVE_MAMBA_SSM:
        raise ImportError("mamba_ssm unavailable")
    from mamba_ssm.ops.triton.ssd_combined import _mamba_chunk_scan_combined_bwd, _mamba_chunk_scan_combined_fwd  # type: ignore
    HAVE_SSD_OP = True
except Exception:  # pragma: no cover - CPU/MPS machines
    HAVE_SSD_OP = False

if HAVE_SSD_OP:
    @torch.library.custom_op("soma::ssd_fwd", mutates_args=(), device_types="cuda")
    def ssd_fwd(x: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor, D: torch.Tensor,
                dt_bias: torch.Tensor, init: torch.Tensor, seq_idx: Optional[torch.Tensor], chunk: int) -> tuple[torch.Tensor, torch.Tensor]:
        """x (b,L,h,p) dt (b,L,h) A (h,) B/C (b,L,1,n) D (h,) dt_bias (h,) init (b,h,p,n) seq_idx (b,L) int32 or None (the
        scan restarts where it changes) -> (y (b,L,h,p), final (b,h,p,n) fp32)."""
        out, out_x, dt_out, dA_cumsum, states, final_states, *rest = _mamba_chunk_scan_combined_fwd(
            x, dt, A, B, C, chunk, D=D, z=None, dt_bias=dt_bias, initial_states=init, seq_idx=seq_idx, dt_softplus=True)
        return out.contiguous(), final_states.contiguous()          # the fake kernels promise contiguous outputs

    @ssd_fwd.register_fake
    def _ssd_fwd_fake(x, dt, A, B, C, D, dt_bias, init, seq_idx, chunk):
        b, L, h, p = x.shape
        n = B.shape[-1]
        return (torch.empty(b, L, h, p, dtype=x.dtype, device=x.device),
                torch.empty(b, h, p, n, dtype=torch.float32, device=x.device))

    @torch.library.custom_op("soma::ssd_bwd", mutates_args=(), device_types="cuda")
    def ssd_bwd(dout: torch.Tensor, dfinal: torch.Tensor, x: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, B: torch.Tensor,
                C: torch.Tensor, D: torch.Tensor, dt_bias: torch.Tensor, init: torch.Tensor, out: torch.Tensor,
                seq_idx: Optional[torch.Tensor], chunk: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dx, ddt, dA, dB, dC, dD, dz, ddt_bias, dinit = _mamba_chunk_scan_combined_bwd(
            dout, x, dt, A, B, C, out, chunk, D=D, z=None, dt_bias=dt_bias, initial_states=init,
            dfinal_states=dfinal, seq_idx=seq_idx, dt_softplus=True)
        return (dx.contiguous(), ddt.contiguous(), dA.contiguous(), dB.contiguous(), dC.contiguous(),
                dD.contiguous(), ddt_bias.contiguous(), dinit.contiguous())

    def _empty(t):
        return torch.empty(t.shape, dtype=t.dtype, device=t.device)

    @ssd_bwd.register_fake
    def _ssd_bwd_fake(dout, dfinal, x, dt, A, B, C, D, dt_bias, init, out, seq_idx, chunk):
        return (_empty(x), _empty(dt), _empty(A), _empty(B), _empty(C), _empty(D), _empty(dt_bias), _empty(init))

    def _ssd_setup(ctx, inputs, output):
        x, dt, A, B, C, D, dt_bias, init, seq_idx, chunk = inputs
        out, final = output
        ctx.save_for_backward(x, dt, A, B, C, D, dt_bias, init, out)
        ctx.seq_idx = seq_idx
        ctx.chunk = chunk

    def _ssd_bridge(ctx, dout, dfinal):
        x, dt, A, B, C, D, dt_bias, init, out = ctx.saved_tensors
        if dfinal is None:
            dfinal = torch.zeros(init.shape, dtype=torch.float32, device=init.device)
        elif dfinal.dtype != torch.float32:
            dfinal = dfinal.float()
        dx, ddt, dA, dB, dC, dD, ddt_bias, dinit = ssd_bwd(dout.contiguous(), dfinal.contiguous(), x, dt, A, B, C, D, dt_bias, init, out, ctx.seq_idx, ctx.chunk)
        return dx, ddt, dA, dB, dC, dD, ddt_bias, dinit, None, None

    torch.library.register_autograd("soma::ssd_fwd", _ssd_bridge, setup_context=_ssd_setup)

    def ssd_scan(x, dt, A, B, C, D, dt_bias, init, chunk: int, seq_idx=None):
        return torch.ops.soma.ssd_fwd(x.contiguous(), dt.contiguous(), A.contiguous(), B.contiguous(), C.contiguous(),
                                      D.contiguous(), dt_bias.contiguous(), init.contiguous(),
                                      None if seq_idx is None else seq_idx.contiguous(), chunk)
else:
    ssd_scan = None
