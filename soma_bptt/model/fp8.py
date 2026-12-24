"""FP8 matmuls (``--fp8 1``): every matmul of the trainer that has a weight in it runs on 8-bit float operands.

What runs in FP8 (``torch.float8_e4m3fn``: 1 sign, 4 exponent, 3 mantissa bits, largest value 448):
  * the two projections of every Mamba-2 block (``in_proj``, ``out_proj``): the forward ``x @ W.t()`` and both
    matmuls of the backward (``g @ W`` and ``g.t() @ x``);
  * the output head: the logits ``hidden @ W.t()`` and the backward ``gradient @ W`` (``model/ce.py``).
What does not: the scan (no matmul with a weight), the depthwise conv, norms, the softmax, the optimizer. The weights
and their AdamW state stay float32; the result of every FP8 matmul is bf16 (float32 outside autocast).

An operand is scaled by a power of two so that its largest magnitude lands in (224, 448], then rounded to FP8. A power
of two makes the scaling itself exact in every binary float type, so the only error is the one rounding to 3 mantissa
bits. One scale per tensor; ``rowwise`` gives every row its own (the head's gradient, whose rows differ by orders of
magnitude). ``x ~= q * s`` with ``q`` FP8 and ``s`` float32.

Two ways to multiply, the same operands either way:
  "kernel"   ``torch._scaled_mm`` (cuBLASLt FP8 GEMM, CUDA with FP8 tensor cores). Every dimension must be a multiple of
             16; a call that is not (a last partial batch) is emulated.
  "emulate"  the FP8 operands are widened (exactly) to bf16 / float32 and multiplied there. Same rounding of the inputs,
             so the same model quality question; no speed gain. Everywhere without the kernel (CPU, the Mac).
``backend(device)`` decides once per device type and checks the kernel against the emulation on a small product, so a
change of ``_scaled_mm``'s private signature or scale convention stops the run instead of training on wrong numbers.
``SOMA_FP8_IMPL`` = auto | kernel | emulate. ``SOMA_FP8_GRADS=0`` keeps the backward matmuls of the projections in bf16.
"""
from __future__ import annotations

import os

import torch
from torch import Tensor

E4M3 = torch.float8_e4m3fn
E4M3_MAX = 448.0
IMPL = os.environ.get("SOMA_FP8_IMPL", "auto")
FP8_GRADS = os.environ.get("SOMA_FP8_GRADS", "1") != "0"
# SOMA_FP8_KERNELS=0: the plain torch steps around the GEMM (one more pass for the scale, a generic transposed copy, the
# head's gradient rounded row by row after liger's kernel) in place of the Triton kernels of fp8_kernels.py. The same
# operands for the projections (bit for bit); the head's gradient is rounded from float32 there and from bf16 here.
_K = os.environ.get("SOMA_FP8_KERNELS", "1")                    # 1 = both kernels, 0 = neither, lin / ce = that one only
KERNELS = "auto" if _K in ("1", "lin") else "torch"             # the projections: quantize2 and the transposed copies
KERNELS_CE = "auto" if _K in ("1", "ce") else "torch"           # the head: the loss kernel that writes its gradient in FP8
_BACKEND: dict[str, tuple[str, str]] = {}      # device type -> ("kernel" | "emulate", reason)
# --pearl 1 (soma_bptt/pearl/kernels.py): a callable (aq, bq_t, out_dtype) -> the unscaled product; every FP8 matmul below then
# goes through it instead of torch._scaled_mm or the emulation, so that the kernel sees the forward and the backward of the run.
_HOOK = None


def set_matmul_hook(fn) -> None:
    global _HOOK
    _HOOK = fn


# The official Pearl pipeline (soma_bptt/pearl/official.py) is a LINEAR-level kernel: it takes the activations as they are (BF16)
# and a weight, rounds and commits them its own way, and returns the product. A callable (x (M, K), w (N, K)) -> (M, N) or None
# (not mineable at this shape: the caller multiplies as usual). Used by the forward of the projections and by the head's logits.
_LIN_HOOK = None


def set_linear_hook(fn) -> None:
    global _LIN_HOOK
    _LIN_HOOK = fn


def hooked_linear(x: Tensor, w: Tensor):
    """The mined product ``x @ w.t()`` when a linear-level kernel is installed and takes this shape, else None."""
    if _LIN_HOOK is None or not x.is_cuda:
        return None
    return _LIN_HOOK(x, w)

__all__ = ["E4M3", "backend", "fp8_linear", "head_weight", "mm", "quantize", "set_linear_hook", "set_matmul_hook"]


def quantize(x: Tensor, rowwise: bool = False) -> tuple[Tensor, Tensor]:
    """``x`` (M, K) -> (q FP8 (M, K) contiguous, s float32: 0-dim, or (M, 1) when ``rowwise``) with ``x ~= q * s``."""
    x = x.detach()
    if rowwise:
        amax = torch.maximum(x.amax(dim=1, keepdim=True), -x.amin(dim=1, keepdim=True)).float()
    else:
        amax = torch.maximum(x.amax(), -x.amin()).float()
    e = torch.ceil(torch.log2(amax.clamp_min(1e-30) / E4M3_MAX))           # the largest magnitude lands in (224, 448]
    q = (x * torch.exp2(-e).to(x.dtype)).to(E4M3)
    return q.contiguous(), torch.exp2(e)


def _emulated(aq: Tensor, bq_t: Tensor, dt: torch.dtype) -> Tensor:
    return aq.to(dt) @ bq_t.to(dt).t()


def _kernel(aq: Tensor, bq_t: Tensor, sa: Tensor, sb: Tensor, dt: torch.dtype) -> Tensor:
    out = torch._scaled_mm(aq, bq_t.t(), scale_a=sa, scale_b=sb, out_dtype=dt)
    return out[0] if isinstance(out, tuple) else out                       # torch 2.4 returned (product, amax)


def backend(device: torch.device | str) -> tuple[str, str]:
    """("kernel" | "emulate", why) for ``device``; decided once, the kernel checked against the emulation."""
    dev = torch.device(device)
    if dev.type in _BACKEND:
        return _BACKEND[dev.type]
    if IMPL == "emulate":
        res = ("emulate", "SOMA_FP8_IMPL=emulate")
    elif dev.type != "cuda":
        res = ("emulate", f"no FP8 GEMM on {dev.type}")
    elif not hasattr(torch, "_scaled_mm"):
        res = ("emulate", f"torch {torch.__version__} has no _scaled_mm")
    else:
        try:
            g = torch.Generator(device="cpu").manual_seed(0)
            a = torch.randn(64, 48, generator=g).to(dev)
            b = (torch.randn(32, 48, generator=g) * 0.02).to(dev)
            aq, sa = quantize(a)
            bq, sb = quantize(b)
            got = _kernel(aq, bq, sa, sb, torch.bfloat16).float()
            want = (aq.float() @ bq.float().t()) * (sa * sb)
            err = float((got - want).abs().max() / want.abs().max())
            if not err < 0.02:                                             # bf16 output rounding is 0.4%
                raise RuntimeError(f"_scaled_mm disagrees with the emulation (relative error {err:.3g})")
            res = ("kernel", f"torch._scaled_mm, checked against the emulation (relative error {err:.1e})")
        except Exception as ex:  # noqa: BLE001
            res = ("emulate", f"torch._scaled_mm unusable ({type(ex).__name__}: {str(ex)[:200]})")
    if IMPL == "kernel" and res[0] != "kernel":
        raise SystemExit(f"SOMA_FP8_IMPL=kernel but {res[1]}")
    _BACKEND[dev.type] = res
    return res


def mm(aq: Tensor, sa: Tensor, bq_t: Tensor, sb: Tensor, out_dtype: torch.dtype) -> Tensor:
    """``(aq * sa) @ (bq_t * sb).t()``: ``aq`` (M, K) and ``bq_t`` (N, K) FP8 and contiguous (the second operand is given
    transposed, which is the column-major layout the kernel wants). ``sa`` is 0-dim or (M, 1), ``sb`` 0-dim. Result
    (M, N) in ``out_dtype`` (float32 when a per-row scale is applied)."""
    rowwise = sa.dim() > 0
    if _HOOK is not None:                                                  # the Pearl kernel adapter: the same operands, its product
        dt = out_dtype if (aq.is_cuda or out_dtype == torch.float64) else torch.float32
        out = _HOOK(aq, bq_t, dt)
        return out * (sa * sb) if rowwise else (out * (sa * sb).to(out.dtype)).to(out_dtype)
    use_kernel = (aq.is_cuda and backend(aq.device)[0] == "kernel" and aq.shape[0] % 16 == 0 and aq.shape[1] % 16 == 0
                  and bq_t.shape[0] % 16 == 0 and out_dtype in (torch.bfloat16, torch.float32))
    if use_kernel:
        one = torch.ones((), dtype=torch.float32, device=aq.device)
        out = _kernel(aq, bq_t, one if rowwise else sa.reshape(()), sb.reshape(()), out_dtype)
        return out * sa if rowwise else out
    dt = out_dtype if (aq.is_cuda or out_dtype == torch.float64) else torch.float32
    out = _emulated(aq, bq_t, dt)
    return out * (sa * sb) if rowwise else (out * (sa * sb).to(out.dtype)).to(out_dtype)


def _out_dtype(x: Tensor) -> torch.dtype:
    """The dtype a plain matmul on ``x`` would return here: the autocast dtype under autocast, else ``x.dtype``."""
    try:
        if torch.is_autocast_enabled(x.device.type):
            return torch.get_autocast_dtype(x.device.type)
    except (RuntimeError, TypeError):
        pass
    return x.dtype


# The linear and its backward are opaque custom ops (the pattern of ``ssd_op.py``): ``torch.compile`` keeps the tick stack in
# one graph and runs these as black boxes. Traced into the graph as plain tensor code instead, the compiled backward
# returned non-finite weight gradients on an RTX 5090 (torch 2.11, 2026-11-20: the same code is right uncompiled).
@torch.library.custom_op("soma::fp8_linear_fwd", mutates_args=())
def _linear_fwd(x: Tensor, w: Tensor, bf16: bool) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """x (M, K), w (N, K) -> (x @ w.t() on FP8 operands; and what the backward needs, already in the layout its two
    matmuls take: x transposed (K, M), sx, w transposed (K, N), sw). The transposed copy of x is written in the same pass
    that rounds it (fp8_kernels.quantize2)."""
    from . import fp8_kernels as fk
    xq, xq_t, sx = fk.quantize2(x, dual=True, impl=KERNELS)
    wq, sw = quantize(w)
    y = hooked_linear(x, w)                                                    # --pearl with the official kernels: the mined forward
    if y is None:
        y = mm(xq, sx, wq, sw, torch.bfloat16 if bf16 else x.dtype)
    elif not bf16:
        y = y.to(x.dtype)
    return y, xq_t, sx, fk.transpose(wq, impl=KERNELS), sw


@_linear_fwd.register_fake
def _linear_fwd_fake(x, w, bf16):
    return (x.new_empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16 if bf16 else x.dtype), x.new_empty((x.shape[1], x.shape[0]), dtype=E4M3),
            x.new_empty((), dtype=torch.float32), w.new_empty((w.shape[1], w.shape[0]), dtype=E4M3), w.new_empty((), dtype=torch.float32))


@torch.library.custom_op("soma::fp8_linear_bwd", mutates_args=())
def _linear_bwd(g: Tensor, xq_t: Tensor, sx: Tensor, wq_t: Tensor, sw: Tensor, bf16: bool) -> tuple[Tensor, Tensor]:
    """g (M, N) -> (g @ w (M, K), g.t() @ x (N, K)), on FP8 operands unless SOMA_FP8_GRADS=0. ``xq_t`` (K, M) and ``wq_t``
    (K, N) are the forward's operands transposed. g is rounded once into both layouts the two matmuls take."""
    dt = torch.bfloat16 if bf16 else g.dtype
    if FP8_GRADS:
        from . import fp8_kernels as fk
        gq, gq_t, sg = fk.quantize2(g, dual=True, impl=KERNELS)
        gx = mm(gq, sg, wq_t, sw, dt)                                              # (M, N) @ (N, K)
        gw = mm(gq_t, sg, xq_t, sx, dt)                                            # (N, M) @ (M, K)
    else:
        gd = g.to(dt)
        gx = gd @ (wq_t.t().to(dt) * sw.to(dt))
        gw = gd.t() @ (xq_t.t().to(dt) * sx.to(dt))
    return gx, gw


@_linear_bwd.register_fake
def _linear_bwd_fake(g, xq_t, sx, wq_t, sw, bf16):
    dt = torch.bfloat16 if bf16 else g.dtype
    return g.new_empty((xq_t.shape[1], xq_t.shape[0]), dtype=dt), g.new_empty((wq_t.shape[1], wq_t.shape[0]), dtype=dt)


def _linear_setup(ctx, inputs, output):
    x, w, bf16 = inputs
    y, xq_t, sx, wq_t, sw = output
    ctx.save_for_backward(xq_t, sx, wq_t, sw)                # the activations are kept in FP8: one byte per element
    ctx.meta = (x.dtype, w.dtype, bf16)


def _linear_bridge(ctx, gy, gxq, gsx, gwq, gsw):
    xq_t, sx, wq_t, sw = ctx.saved_tensors
    x_dt, w_dt, bf16 = ctx.meta
    gx, gw = torch.ops.soma.fp8_linear_bwd(gy.contiguous(), xq_t, sx, wq_t, sw, bf16)
    return gx.to(x_dt), gw.to(w_dt), None


torch.library.register_autograd("soma::fp8_linear_fwd", _linear_bridge, setup_context=_linear_setup)


def fp8_linear(x: Tensor, w: Tensor) -> Tensor:
    """``F.linear(x, w)`` (no bias) with FP8 matmuls, forward and backward: ``x`` (..., K), ``w`` (N, K) -> (..., N)."""
    y = torch.ops.soma.fp8_linear_fwd(x.reshape(-1, x.shape[-1]).contiguous(), w, _out_dtype(x) == torch.bfloat16)[0]
    return y.view(*x.shape[:-1], w.shape[0])


# ── the output head: its (V, d) weight is quantized once per version, not once per chunk ──────────────────────────────
_head: dict = {}


def head_weight(weight: Tensor, transposed: bool = False) -> tuple[Tensor, Tensor]:
    """(FP8 copy of ``weight`` (V, d), or of its transpose (d, V) when ``transposed``; its scale). Cached until the
    weight changes (a frozen head: quantized once per run)."""
    key = (weight.data_ptr(), weight._version, tuple(weight.shape), weight.dtype, str(weight.device))
    if _head.get("key") != key:
        _head.clear()
        wq, sw = quantize(weight)
        _head.update(key=key, wq=wq, sw=sw)
    if transposed:
        if "wq_t" not in _head:
            _head["wq_t"] = _head["wq"].t().contiguous()
        return _head["wq_t"], _head["sw"]
    return _head["wq"], _head["sw"]
