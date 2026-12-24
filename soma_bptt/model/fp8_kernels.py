"""Triton kernels for the work AROUND the FP8 matmuls (``model/fp8.py``), which cost as much as the matmuls themselves.

Measured on an RTX 5090 (``train/fp8_probe.py``, 2026-11-22): the FP8 GEMM runs at 411 TFLOP/s against 201 for bf16, but one
update's matmuls took 659 ms in FP8 against 633 ms in bf16, because of 305 ms spent feeding the kernel: passes over the
data for the scale, a multiply and a cast, and transposed copies made by a generic strided copy (about 100 GB/s). Two kernels:

``quantize2``   x (M, N) -> the FP8 tensor in BOTH layouts the two backward matmuls need, row-major (M, N) and transposed
                (N, M): one pass over ``x`` for its extremes, one that scales and rounds, and a tiled transposed copy of the
                bytes; the scale is ``fp8.quantize``'s (a power of two, the largest magnitude in (224, 448]). In place of
                ``quantize`` + ``.t().contiguous()``.
``ce_fp8``      the cross-entropy over one chunk of logits with the gradient written DIRECTLY in FP8, one scale per row.
                The row's largest magnitude of (softmax - onehot) is known from the first pass of the online softmax
                (the largest probability off the target, and 1 - the target's), so the gradient is never stored in bf16
                and never read again for its scale. In place of liger's kernel + ``quantize(rowwise=True)``.

Both have a plain torch form (``impl="torch"``, and everywhere without Triton or CUDA) that gives the same operands up to the
rounding of one float32 operation, used by the tests and as the reference of ``train/fp8_kernel_check.py``."""
from __future__ import annotations

import torch
from torch import Tensor

from .fp8 import E4M3, E4M3_MAX

try:  # pragma: no cover - needs a GPU
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False

if HAVE_TRITON:  # pragma: no cover - needs a GPU
    LOG2_E = tl.constexpr(1.4426950408889634)                     # a kernel reads a global only as a constexpr

    @triton.jit
    def _quant_kernel(X_ptr, Q_ptr, INV_ptr, M, N, x_stride, BM: tl.constexpr, BN: tl.constexpr):
        rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
        cols = tl.program_id(1).to(tl.int64) * BN + tl.arange(0, BN).to(tl.int64)
        mask = (rows[:, None] < M) & (cols[None, :] < N)
        inv = tl.load(INV_ptr)
        x = tl.load(X_ptr + rows[:, None] * x_stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        q = (x * inv).to(tl.float8e4nv)
        tl.store(Q_ptr + rows[:, None] * N + cols[None, :], q, mask=mask)
        # NOT also stored transposed from here: with a float32 input, a second store of ``q`` at the transposed addresses
        # wrote wrong bytes (triton 3.6.0, RTX 5090, 2026-11-22; right for bf16). The transposed copy is _transpose_kernel's.

    @triton.jit
    def _transpose_kernel(Q_ptr, QT_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
        rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
        cols = tl.program_id(1).to(tl.int64) * BN + tl.arange(0, BN).to(tl.int64)
        mask = (rows[:, None] < M) & (cols[None, :] < N)
        q = tl.load(Q_ptr + rows[:, None] * N + cols[None, :], mask=mask)
        tl.store(QT_ptr + cols[None, :] * M + rows[:, None], q, mask=mask)

    @triton.jit
    def _ce_fp8_kernel(X_ptr, x_stride, Y_ptr, G_ptr, g_stride, S_ptr, loss_ptr, ACC_ptr, n_cols, n_valid, ignore_index, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        y = tl.load(Y_ptr + pid)
        X_ptr += pid * x_stride
        G_ptr += pid * g_stride
        if y == ignore_index:
            tl.store(ACC_ptr + pid, 0.0)
            for i in range(0, n_cols, BLOCK):
                offs = i + tl.arange(0, BLOCK)
                tl.store(G_ptr + offs, tl.zeros([BLOCK], tl.float32).to(tl.float8e4nv), mask=offs < n_cols)
            tl.store(S_ptr + pid, 1.0)
            return
        x_y = tl.load(X_ptr + y).to(tl.float32)
        m = float("-inf")                 # the largest logit
        mo = float("-inf")                # the largest logit off the target
        d = 0.0                           # sum of exp(x - m)
        for i in range(0, n_cols, BLOCK):
            offs = i + tl.arange(0, BLOCK)
            xb = tl.load(X_ptr + offs, mask=offs < n_cols, other=float("-inf")).to(tl.float32)
            mo = tl.maximum(mo, tl.max(tl.where(offs == y, float("-inf"), xb)))
            m_new = tl.maximum(m, tl.max(xb))
            d = d * tl.exp2((m - m_new) * LOG2_E) + tl.sum(tl.exp2((xb - m_new) * LOG2_E))
            m = m_new
        p_y = tl.exp2((x_y - m) * LOG2_E) / d
        p_o = tl.exp2((mo - m) * LOG2_E) / d
        amax = tl.maximum(tl.maximum(p_o, 1.0 - p_y) / n_valid, 1e-30)      # the row's largest |(softmax - onehot) / N|
        e = tl.ceil(tl.log2(amax / 448.0))
        up = tl.exp2(-e)                                                   # the row times this lands in (224, 448]
        c = up / (d * n_valid)
        for i in range(0, n_cols, BLOCK):
            offs = i + tl.arange(0, BLOCK)
            xb = tl.load(X_ptr + offs, mask=offs < n_cols, other=float("-inf")).to(tl.float32)
            tl.store(G_ptr + offs, (tl.exp2((xb - m) * LOG2_E) * c).to(tl.float8e4nv), mask=offs < n_cols)
        tl.debug_barrier()                                                 # the loop's store to G[y] must not land after this one
        tl.store(G_ptr + y, ((p_y - 1.0) / n_valid * up).to(tl.float8e4nv))
        tl.store(S_ptr + pid, tl.exp2(e))
        tl.store(loss_ptr + pid, (m + tl.log(d) - x_y) / n_valid)
        tl.store(ACC_ptr + pid, tl.where(x_y >= m, 1.0, 0.0))             # the target is the largest logit: for train/acc

    @triton.jit
    def _nll_kernel(X_ptr, x_stride, Y_ptr, loss_ptr, ACC_ptr, n_cols, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        y = tl.load(Y_ptr + pid)
        X_ptr += pid * x_stride
        if y < 0:
            tl.store(loss_ptr + pid, 0.0)
            tl.store(ACC_ptr + pid, 0.0)
            return
        x_y = tl.load(X_ptr + y).to(tl.float32)
        m = float("-inf")
        d = 0.0
        for i in range(0, n_cols, BLOCK):
            offs = i + tl.arange(0, BLOCK)
            xb = tl.load(X_ptr + offs, mask=offs < n_cols, other=float("-inf")).to(tl.float32)
            m_new = tl.maximum(m, tl.max(xb))
            d = d * tl.exp2((m - m_new) * LOG2_E) + tl.sum(tl.exp2((xb - m_new) * LOG2_E))
            m = m_new
        tl.store(loss_ptr + pid, m + tl.log(d) - x_y)
        tl.store(ACC_ptr + pid, tl.where(x_y >= m, 1.0, 0.0))


# Accuracy counters for the logs (the share of tokens whose target is the model's first choice). ``train_*``: the last call of
# ce_fp8's caller (model/ce.py); ``eval_*``: summed over the calls of nll since the evaluation reset them (train/routed_eval.py).
STATS: dict = {"train_correct": None, "train_n": 0, "eval_correct": 0.0, "eval_n": 0}


def note_eval(logits: Tensor, targets: Tensor) -> None:
    """Count an evaluation chunk scored without the kernel (CPU, float64)."""
    ok = targets >= 0
    STATS["eval_correct"] = STATS["eval_correct"] + ((logits.argmax(dim=-1) == targets) & ok).sum()
    STATS["eval_n"] = STATS["eval_n"] + ok.sum()


def _scale(x: Tensor) -> tuple[Tensor, Tensor]:
    """(2^-e, 2^e) float32 0-dim, e as in ``fp8.quantize``: one pass over ``x`` for its extremes."""
    lo, hi = torch.aminmax(x)
    e = torch.ceil(torch.log2(torch.maximum(hi, -lo).float().clamp_min(1e-30) / E4M3_MAX))
    return torch.exp2(-e), torch.exp2(e)


def use_triton(x: Tensor, impl: str = "auto") -> bool:
    return impl != "torch" and HAVE_TRITON and x.is_cuda


def quantize2(x: Tensor, dual: bool = True, impl: str = "auto") -> tuple[Tensor, Tensor | None, Tensor]:
    """``x`` (M, N) -> (q (M, N) FP8, q transposed (N, M) FP8 contiguous or None, s float32 0-dim) with ``x ~= q * s``."""
    x = x.detach()
    M, N = x.shape
    inv, s = _scale(x)
    if not use_triton(x, impl):
        q = (x * inv.to(x.dtype)).to(E4M3).contiguous()
        return q, (q.t().contiguous() if dual else None), s
    if x.dtype != torch.bfloat16:
        # a float32 input (an evaluation without autocast) is rounded by torch: on an RTX 4090 the kernel's float32 -> FP8
        # conversion rounds twice (through 8 bits of mantissa, then a tie to even), so 0.4% of the values land one code away
        # from the nearest (1.06334 -> 1.0, not 1.125; measured 2026-11-23, right on an RTX 5090). bf16 inputs are exact.
        q = (x * inv.to(x.dtype)).to(E4M3).contiguous()
        return q, (transpose(q, impl) if dual else None), s
    x = x.contiguous()
    q = torch.empty((M, N), dtype=E4M3, device=x.device)
    BM, BN = 64, 128
    _quant_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](x, q, inv.reshape(1), M, N, x.stride(0), BM=BM, BN=BN)
    return q, (transpose(q, impl) if dual else None), s


def transpose(q: Tensor, impl: str = "auto") -> Tensor:
    """An FP8 (M, N) tensor transposed to a contiguous (N, M) one."""
    if not use_triton(q, impl):
        return q.t().contiguous()
    M, N = q.shape
    qt = torch.empty((N, M), dtype=E4M3, device=q.device)
    BM, BN = 64, 128
    _transpose_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](q.contiguous(), qt, M, N, BM=BM, BN=BN)
    return qt


def ce_fp8(logits: Tensor, targets: Tensor, n_valid: int, loss_out: Tensor, block: int = 32768, impl: str = "auto",
           out: Tensor | None = None, acc_out: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Cross-entropy of ``logits`` (n, V) against ``targets`` (n,) (-100 = ignored), the mean over ``n_valid`` targets.

    Writes each row's loss / n_valid into ``loss_out`` (n,) float32 and returns ``(g FP8 (n, V), s float32 (n, 1))`` with
    ``(softmax - onehot) / n_valid ~= g * s``. ``logits`` is only read. ``out``: an FP8 (>= n, V) buffer to write into."""
    n, V = logits.shape
    if not use_triton(logits, impl):
        lf = logits.float()
        valid = targets != -100
        lse = torch.logsumexp(lf, dim=-1)
        g = torch.softmax(lf, dim=-1)
        idx = targets.clamp_min(0).unsqueeze(1)
        loss_out.copy_(torch.where(valid, (lse - lf.gather(1, idx).squeeze(1)) / n_valid, torch.zeros_like(lse)))
        g.scatter_add_(1, idx, -torch.ones_like(idx, dtype=g.dtype))
        g = torch.where(valid.unsqueeze(1), g / n_valid, torch.zeros_like(g))
        amax = g.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
        e = torch.ceil(torch.log2(amax / E4M3_MAX))
        s = torch.where(valid.unsqueeze(1), torch.exp2(e), torch.ones_like(e))
        if acc_out is not None:
            acc_out.copy_(((lf.argmax(dim=-1) == targets) & valid).float())
        return (g * torch.exp2(-e)).to(E4M3).contiguous(), s
    g = out[:n] if out is not None else torch.empty((n, V), dtype=E4M3, device=logits.device)
    s = torch.empty((n,), dtype=torch.float32, device=logits.device)
    y = targets.contiguous()
    acc = acc_out if acc_out is not None else torch.empty((n,), dtype=torch.float32, device=logits.device)
    _ce_fp8_kernel[(n,)](logits, logits.stride(0), y, g, g.stride(0), s, loss_out, acc, V, float(n_valid), -100, BLOCK=min(int(block), 1 << (V - 1).bit_length()),
                         num_warps=32)
    return g, s.unsqueeze(1)


def nll(logits: Tensor, targets: Tensor, block: int = 32768, impl: str = "auto") -> Tensor:
    """The loss of every row of ``logits`` (n, V) against ``targets`` (n,), float32 (n,); 0 where the target is negative.

    For an evaluation: ONE pass over the logits as they are (bf16), where ``F.cross_entropy(logits.float(), ...)`` writes them
    again in float32, then their log-softmax, and reads all of it back (measured 2026-11-23: an evaluation ran at 140k
    tokens/s, under half the speed of the training forward)."""
    n, V = logits.shape
    if not use_triton(logits, impl):
        lf = logits.float()
        y = targets.clamp_min(0)
        out = torch.logsumexp(lf, dim=-1) - lf.gather(1, y.unsqueeze(1)).squeeze(1)
        note_eval(lf, targets)
        return torch.where(targets >= 0, out, torch.zeros_like(out))
    logits = logits.contiguous()
    out = torch.empty((n,), dtype=torch.float32, device=logits.device)
    acc = torch.empty((n,), dtype=torch.float32, device=logits.device)
    _nll_kernel[(n,)](logits, logits.stride(0), targets.contiguous(), out, acc, V, BLOCK=min(int(block), 1 << (V - 1).bit_length()), num_warps=32)
    STATS["eval_correct"] = STATS["eval_correct"] + acc.sum()
    STATS["eval_n"] = STATS["eval_n"] + (targets >= 0).sum()
    return out
