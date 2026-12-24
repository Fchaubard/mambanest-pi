"""Linear + cross-entropy for the tied 200k-vocabulary head: ``mean_n CE(hidden_n @ weight.t(), targets_n)``.

At L1 (d=512, 524k tokens per step) this head is ~70% of the FLOPs and most of the memory traffic, so the
(N, V) logits must never be materialized in full and should be touched as few times as possible. The
interchangeable implementations sit behind ``linear_cross_entropy``:

  "torch"   the reference: the chunked, activation-checkpointed loop ``SomaLM.loss`` originally used. Per
            chunk the logits are computed in the forward, discarded, and recomputed in the backward
            (4 matmul-equivalents per chunk; the fp32 logits are materialized twice).
  "manual"  one ``autograd.Function`` whose forward computes each chunk's logits ONCE (matmul in the dtype the
            reference would use: the autocast dtype under autocast, else ``hidden.dtype``), the float32
            log-softmax / NLL, and right away the gradient of the mean loss w.r.t. ``hidden`` and ``weight``
            (3 matmuls per chunk; fp32 logits materialized once; nothing (N, V)-sized survives the loop).
            ``grad_weight`` is accumulated in float32. The backward only scales the saved gradient buffers.
  "liger"   ``LigerFusedLinearCrossEntropyLoss`` (Triton; never materializes fp32 logits) when liger-kernel is
            importable and the tensors live on CUDA; otherwise "manual", with a one-time printed notice.
  "fused"   a FROZEN head (``weight.requires_grad`` False: expert training, ``--freeze_head 1``): liger's Triton
            cross-entropy kernel driven by this module. Same arithmetic as "liger" (the same kernel on the same
            bf16 logits, the same two matmuls per chunk), but the weight is cast to the autocast dtype ONCE per call.
            Under bf16 autocast liger's loop leaves both of its matmuls to autocast, which casts the float32 (V, d)
            weight again for each of them in every chunk: with V = 200k, d = 1024 and 98k tokens that is 384 casts of
            an 820 MB tensor per update, 21% of the update's GPU time on an RTX 5090 (torch.profiler, 2026-11-16).
            The chunk is ``chunk`` tokens. The loss is liger's to the last bit for any chunk. d loss / d hidden is
            liger's to the last bit at liger's own chunk (``liger_chunk``: 512 tokens for 98k tokens, d 1024, V 200k)
            and differs from it by the rounding of the bf16 gradient matmul at other chunks: cuBLAS rounds a
            (chunk, V) x (V, d) product differently for different chunks (relative error of a row against float64
            arithmetic on the same operands: 2.3e-3 at 256 and from 2,048 tokens on, 4.5e-3 to 5.2e-3 at 512, with
            a part that does not average out over rows; the best a bf16 result can do is 1.7e-3).
            With a trainable weight, or without liger / CUDA: "liger" rules.
  "auto"    a frozen weight: "fused" at liger's chunk when usable (liger's results bit for bit, without the casts);
            else "liger" when usable, else "manual".

``fp8=True`` (``--fp8 1``, ``model/fp8.py``): the matmuls of "fused" and "manual" run on FP8 operands (the logits
``hidden @ weight.t()`` and the backward's ``gradient @ weight`` and ``gradient.t() @ hidden``); the softmax and the loss
are unchanged. The weight is rounded to FP8 once per version, the hidden states once per chunk, the gradient once per
chunk: with one scale per token in "fused" (a row of softmax - onehot is tiny where the model is sure), with one per
chunk in "manual". "liger" and "torch" have no FP8 form: with ``fp8`` they run as "manual".
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

try:  # Triton kernels, CUDA only; not installable on the Mac, so the import is only probed.
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss as _LigerFLCE
    _LIGER_IMPORTABLE = True
except Exception:  # noqa: BLE001  (ImportError, or triton failing to initialise)
    _LigerFLCE = None
    _LIGER_IMPORTABLE = False

# "fused" calls liger's cross-entropy kernel itself. Its parameters are checked by name, so a liger release that changes
# them turns "fused" off (and "auto" back to "liger") instead of launching the kernel with the wrong arguments.
_FUSED_KERNEL_ARGS = ("X_ptr", "X_stride", "Y_ptr", "Y_stride", "weight_ptr", "loss_ptr", "z_loss_ptr", "loss_stride", "token_accuracy_ptr",
                      "token_accuracy_stride", "predicted_tokens_ptr", "predicted_tokens_stride", "n_cols", "n_non_ignore",
                      "sum_non_ignore_weight", "weight_sum", "ignore_index", "lse_square_scale", "label_smoothing", "reduction", "softcap",
                      "RETURN_Z_LOSS", "RETURN_TOKEN_ACCURACY", "RETURN_PREDICTED_TOKENS", "BLOCK_SIZE", "HAS_WEIGHT", "HAS_SOFTCAPPING",
                      "HAS_GRADIENTS")
_FUSED_REASON = "liger-kernel is not importable"
_liger_ce_kernel = None
_LIGER_BLOCK = 32768
if _LIGER_IMPORTABLE:
    try:
        import inspect as _inspect

        from liger_kernel.ops.cross_entropy import liger_cross_entropy_kernel as _liger_ce_kernel
        from liger_kernel.ops.fused_linear_cross_entropy import MAX_FUSED_SIZE as _LIGER_BLOCK
        _names = tuple(_inspect.signature(getattr(_liger_ce_kernel, "fn", _liger_ce_kernel)).parameters)
        if _names != _FUSED_KERNEL_ARGS:
            _liger_ce_kernel = None
            _FUSED_REASON = f"liger's cross-entropy kernel has other parameters than the ones this module was written for ({_names})"
    except Exception as _ex:  # noqa: BLE001
        _liger_ce_kernel = None
        _FUSED_REASON = f"liger's cross-entropy kernel is not importable ({type(_ex).__name__}: {_ex})"
_FUSED_IMPORTABLE = _liger_ce_kernel is not None

IMPLS = ("auto", "torch", "manual", "liger", "fused")
IMPL_AVAILABLE = {"torch": True, "manual": True, "liger": _LIGER_IMPORTABLE, "fused": _FUSED_IMPORTABLE}

__all__ = ["IMPLS", "IMPL_AVAILABLE", "liger_chunk", "linear_cross_entropy", "resolve_impl"]


# ── public API ─────────────────────────────────────────────────────────────────────────────
def linear_cross_entropy(hidden: Tensor, weight: Tensor, targets: Tensor, chunk: int = 4096,
                         impl: str = "auto", fp8: bool = False) -> Tensor:
    """Mean next-token cross-entropy of ``hidden @ weight.t()`` against ``targets``.

    ``hidden`` (N, d), ``weight`` (V, d), ``targets`` (N,) long. Returns a float32 scalar (float64 when the
    inputs are float64, like the reference), differentiable w.r.t. ``hidden`` and ``weight``; at most ``chunk``
    tokens of logits exist at a time. ``impl`` is one of ``IMPLS`` (see the module docstring)."""
    if hidden.dim() != 2 or weight.dim() != 2 or targets.dim() != 1:
        raise ValueError(f"expected hidden (N, d), weight (V, d), targets (N,); got {tuple(hidden.shape)}, "
                         f"{tuple(weight.shape)}, {tuple(targets.shape)}")
    N, d = hidden.shape
    if weight.shape[1] != d or targets.shape[0] != N:
        raise ValueError(f"shape mismatch: hidden {tuple(hidden.shape)}, weight {tuple(weight.shape)}, "
                         f"targets {tuple(targets.shape)}")
    if targets.dtype != torch.long:
        raise TypeError(f"targets must be int64, got {targets.dtype}")
    if N == 0:
        raise ValueError("linear_cross_entropy over zero tokens")
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    asked = impl
    impl = resolve_impl(impl, hidden.device, frozen_weight=not weight.requires_grad)
    if impl == "fused":
        # "auto" keeps liger's own chunk, so that what it returns is what liger returned; "fused" by name takes ``chunk``
        return _fused(hidden, weight, targets, chunk if asked == "fused" else liger_chunk(N, d, weight.shape[0]), fp8)
    if fp8:                                                      # "liger" and "torch" have no FP8 form
        return _manual(hidden, weight, targets, chunk, True)
    if impl == "liger":
        return _liger(hidden, weight, targets)
    if impl == "torch":
        return _torch_impl(hidden, weight, targets, chunk)
    return _manual(hidden, weight, targets, chunk)


def liger_chunk(n_tokens: int, d: int, vocab: int) -> int:
    """The tokens per chunk liger's fused linear cross-entropy uses for (n_tokens, d) hidden states and a (vocab, d) weight
    (liger-kernel 0.8.5, ``chunk_mem_const`` 1: the transient logits take about the memory of the hidden states). With
    this chunk "fused" returns liger's gradient bit for bit; it is the chunk "auto" uses."""
    inc = -(-int(vocab) // int(d))
    c = -(-int(n_tokens) // inc)
    return min(1 << max(0, (c - 1).bit_length()), int(n_tokens))


def resolve_impl(impl: str, device: torch.device | str, frozen_weight: bool = False) -> str:
    """The implementation that actually runs for ``impl`` on ``device``: "torch", "manual", "liger" or "fused".
    ``frozen_weight``: the head weight does not require a gradient (what "fused" needs)."""
    if impl not in IMPLS:
        raise ValueError(f"impl must be one of {IMPLS}, got {impl!r}")
    if impl in ("torch", "manual"):
        return impl
    usable, reason = _liger_usable(device)
    if impl in ("auto", "fused") and usable:
        if _FUSED_IMPORTABLE and frozen_weight:
            return "fused"
        if impl == "fused":
            _notice_once(f"[ce] impl='fused' requested but {'the weight is trainable' if _FUSED_IMPORTABLE else _FUSED_REASON}; "
                         "using impl='liger'")
        elif frozen_weight:
            _notice_once(f"[ce] the head is frozen but {_FUSED_REASON}; using impl='liger' (slower: the weight is cast in every chunk)")
    if usable:
        return "liger"
    if impl in ("liger", "fused"):
        _notice_once(f"[ce] impl='{impl}' requested but {reason}; falling back to impl='manual'")
    return "manual"


# ── "torch": the reference (SomaLM.loss's original checkpointed loop) ───────────────────────
def _ce_sum(h: Tensor, W: Tensor, y: Tensor) -> Tensor:
    logits = h @ W.t()
    return F.cross_entropy(logits if logits.dtype == torch.float64 else logits.float(), y, reduction="sum")


def _torch_impl(hidden: Tensor, weight: Tensor, targets: Tensor, chunk: int) -> Tensor:
    N = hidden.shape[0]
    total = hidden.new_zeros((), dtype=torch.float32)
    for i in range(0, N, chunk):
        total = total + checkpoint(_ce_sum, hidden[i:i + chunk], weight, targets[i:i + chunk], use_reentrant=False)
    return total / N


# ── "manual": logits once per chunk, gradients produced in the forward ──────────────────────
def _compute_dtype(t: Tensor) -> torch.dtype:
    """The dtype the reference matmul runs in. Under autocast that is the autocast dtype whatever ``t`` is
    (the residual stream stays float32 under bf16 autocast; autocast casts both matmul operands), else
    ``t.dtype``."""
    dev = t.device.type
    try:
        if torch.is_autocast_enabled(dev):
            return torch.get_autocast_dtype(dev)
    except (RuntimeError, TypeError):  # a device type without autocast support
        pass
    return t.dtype


def _fused_chunks(hidden: Tensor, weight: Tensor, targets: Tensor, chunk: int, need_h: bool, need_w: bool, fp8: bool = False):
    """One pass over the chunks. Returns (mean loss, d(mean loss)/d(hidden) or None, d(mean loss)/d(weight)
    or None). Runs without autograd; every dtype is explicit so autocast cannot re-cast anything."""
    N = hidden.shape[0]
    dev = hidden.device
    cdt = _compute_dtype(hidden)                                 # matmul dtype (bf16 under autocast)
    acc = torch.float64 if cdt == torch.float64 else torch.float32   # softmax / loss / grad_weight dtype
    with torch.autocast(device_type=dev.type, enabled=False):
        if fp8:
            from . import fp8 as f8
            wq, sw = f8.head_weight(weight)                      # (V, d) FP8, rounded once per weight version
            Wc = None
        else:
            Wc = weight if weight.dtype == cdt else weight.to(cdt)   # one (V, d) cast, dropped on return
        loss_sum = torch.zeros((), dtype=acc, device=dev)
        grad_h = torch.empty_like(hidden) if need_h else None
        grad_w = torch.zeros(weight.shape, dtype=acc, device=dev) if need_w else None
        inv_n = 1.0 / N
        for i in range(0, N, chunk):
            h = hidden[i:i + chunk]
            h = h if h.dtype == cdt else h.to(cdt)
            y = targets[i:i + chunk]
            n = h.shape[0]
            if fp8:
                hq, sh = f8.quantize(h)
                logits = f8.mm(hq, sh, wq, sw, cdt)
            else:
                logits = h @ Wc.t()                              # (n, V) in cdt: the only logits matmul
            lf = logits if logits.dtype == acc else logits.to(acc)
            del logits                                           # keep a single (n, V) buffer alive
            m = lf.amax(dim=1, keepdim=True)
            lf.sub_(m)                                           # x - max        (in place)
            picked = lf.gather(1, y.unsqueeze(1)).squeeze(1)     # x_y - max
            lf.exp_()                                            # exp(x - max)   (in place)
            s = lf.sum(dim=1)                                    # sum_v exp(x_v - max)
            loss_sum += (s.log() - picked).sum()                 # sum_n (logsumexp_n - x_{n, y_n})
            if need_h or need_w:
                lf.div_(s.unsqueeze(1))                          # softmax
                lf[torch.arange(n, device=dev), y] -= 1.0        # softmax - onehot
                lf.mul_(inv_n)                                   # d(mean loss)/d(logits)
                g = lf if lf.dtype == cdt else lf.to(cdt)
                del lf
                if fp8:
                    gq, sg = f8.quantize(g)
                    del g
                    if need_h:
                        grad_h[i:i + chunk] = f8.mm(gq, sg, f8.head_weight(weight, transposed=True)[0], sw, cdt)
                    if need_w:
                        grad_w.add_(f8.mm(gq.t().contiguous(), sg, hq.t().contiguous(), sh, cdt))
                    continue
                if need_h:
                    grad_h[i:i + chunk] = g @ Wc                 # (n, d), stored in hidden's dtype
                if need_w:
                    grad_w.add_(g.t() @ h)                       # (V, d), accumulated in float32
    return loss_sum / N, grad_h, grad_w


class _ManualLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: Tensor, weight: Tensor, targets: Tensor, chunk: int, fp8: bool = False) -> Tensor:
        need_h, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        loss, grad_h, grad_w = _fused_chunks(hidden, weight, targets, chunk, need_h, need_w, fp8)
        ctx.save_for_backward(grad_h, grad_w)
        ctx.dtypes = (hidden.dtype, weight.dtype)
        return loss

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output: Tensor):
        grad_h, grad_w = ctx.saved_tensors
        h_dtype, w_dtype = ctx.dtypes
        # loss.backward() arrives with grad_output == 1: hand the buffers back untouched (no (N, d) / (V, d)
        # temporaries at the step's memory peak). The check is one host sync, as in liger's backward.
        unit = float(grad_output) == 1.0
        gh = gw = None
        if grad_h is not None:
            gh = grad_h if unit else grad_h * grad_output
            gh = gh if gh.dtype == h_dtype else gh.to(h_dtype)
        if grad_w is not None:
            gw = grad_w if unit else grad_w * grad_output
            gw = gw if gw.dtype == w_dtype else gw.to(w_dtype)
        return gh, gw, None, None, None


def _manual(hidden: Tensor, weight: Tensor, targets: Tensor, chunk: int, fp8: bool = False) -> Tensor:
    if torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad):
        return _ManualLinearCE.apply(hidden, weight, targets, chunk, fp8)
    with torch.no_grad():                                        # eval: loss only, one matmul per chunk
        return _fused_chunks(hidden, weight, targets, chunk, need_h=False, need_w=False, fp8=fp8)[0]


# ── "liger": fused Triton kernel (CUDA only) ────────────────────────────────────────────────
_liger_module = None
_notices: set[str] = set()


def _liger_usable(device: torch.device | str) -> tuple[bool, str]:
    if not _LIGER_IMPORTABLE:
        return False, "liger-kernel is not importable"
    dev = torch.device(device)
    if dev.type != "cuda":
        return False, f"tensors are on {dev.type} and liger needs CUDA"
    return True, ""


def _liger(hidden: Tensor, weight: Tensor, targets: Tensor) -> Tensor:
    global _liger_module
    if _liger_module is None:
        _liger_module = _LigerFLCE(ignore_index=-100, reduction="mean")
    # LigerFusedLinearCrossEntropyLoss.forward(lin_weight, _input, target, bias=None): weight first.
    return _liger_module(weight, hidden.contiguous(), targets)


# ── "fused": liger's kernel, the frozen weight cast once ────────────────────────────────────
HEAD_FRAC = float(os.environ.get("SOMA_HEAD_FRAC", "1") or 1)      # < 1: the training loss on that share of the positions (an experiment)


def _frozen_head_chunks(hidden: Tensor, weight: Tensor, targets: Tensor, chunk: int, need_h: bool, fp8: bool = False, _all: bool = False):
    """(mean loss, d(mean loss)/d(hidden) or None). Per chunk, as in liger's loop: logits = hidden @ weight.t() in the
    compute dtype; liger's kernel (float32 online softmax per row, the loss / N to ``loss_1d``, (softmax - onehot) / N
    written over the logits in their dtype, N = the targets that are not -100, liger's ignore_index); then
    gradient @ weight. Runs without autograd and without autocast: the operands are cast here, once."""
    N, d = hidden.shape
    V = weight.shape[0]
    dev = hidden.device
    if need_h and HEAD_FRAC < 1.0 and not _all:
        # AN EXPERIMENT (SOMA_HEAD_FRAC, 2026-11-23): the loss on a random share of the positions only. The head is a third of an
        # update; the gradient to the blocks stays an unbiased estimate of the mean over all positions, with more noise.
        k = max(1, int(round(HEAD_FRAC * N)))
        idx = torch.randperm(N, device=dev)[:k].sort().values
        loss, g = _frozen_head_chunks(hidden[idx], weight, targets[idx], chunk, True, fp8, _all=True)
        grad = torch.zeros_like(hidden)
        grad[idx] = g
        return loss, grad
    cdt = _compute_dtype(hidden)                                 # bf16 under bf16 autocast
    with torch.autocast(device_type=dev.type, enabled=False):
        if fp8:
            from . import fp8 as f8
            from . import fp8_kernels as fk
            wq, sw = f8.head_weight(weight)                      # (V, d) FP8: rounded once per run (the head is frozen)
            wq_t = f8.head_weight(weight, transposed=True)[0] if need_h else None
            direct = need_h and f8.KERNELS_CE != "torch"            # the kernel that writes the gradient in FP8 (fp8_kernels.ce_fp8)
            gbuf = torch.empty((min(chunk, N), V), dtype=f8.E4M3, device=dev) if direct and fk.use_triton(hidden) else None
        else:
            Wc = weight if weight.dtype == cdt else weight.to(cdt)   # the one (V, d) cast of the call
            Wt = Wc.t()
            logits = torch.empty((min(chunk, N), V), dtype=cdt, device=dev)   # one buffer for every chunk
        loss_1d = torch.zeros(N, dtype=torch.float32, device=dev)
        acc_1d = torch.zeros(N, dtype=torch.float32, device=dev) if fp8 else None      # 1 where the target is the first choice (the logs' train/acc)
        grad_h = torch.empty_like(hidden) if need_h else None
        block = min(int(_LIGER_BLOCK), 1 << (V - 1).bit_length())
        n_valid = int((targets != -100).sum())                   # liger's ignore_index and its one host sync
        for i in range(0, N, chunk):
            h = hidden[i:i + chunk]
            n = h.shape[0]
            if fp8:
                lg = f8.hooked_linear(h, weight)                 # --pearl with the official kernels: the head's logits are a mined launch
                if lg is None:
                    hq, sh = f8.quantize(h)
                    lg = f8.mm(hq, sh, wq, sw, cdt)              # (n, V) logits in the compute dtype from FP8 operands
                    del hq
                elif lg.dtype != cdt:
                    lg = lg.to(cdt)
            else:
                lg = logits[:n]
                torch.mm(h if h.dtype == cdt else h.to(cdt), Wt, out=lg)
            y = targets[i:i + n].contiguous()
            ls = loss_1d[i:i + n]
            if fp8 and direct:                                   # loss and FP8 gradient in one kernel: no bf16 gradient, no pass for its scale
                gq, sg = fk.ce_fp8(lg, y, n_valid, ls, block=block, out=gbuf, acc_out=acc_1d[i:i + n])
                del lg
                grad_h[i:i + n] = f8.mm(gq, sg, wq_t, sw, cdt)
                continue
            _liger_ce_kernel[(n,)](
                X_ptr=lg, X_stride=lg.stride(-2), Y_ptr=y, Y_stride=y.stride(-1), weight_ptr=None, loss_ptr=ls, z_loss_ptr=None,
                loss_stride=ls.stride(-1), token_accuracy_ptr=None, token_accuracy_stride=0, predicted_tokens_ptr=None,
                predicted_tokens_stride=0, n_cols=V, n_non_ignore=n_valid, sum_non_ignore_weight=n_valid, weight_sum=0.0, ignore_index=-100,
                lse_square_scale=0.0, label_smoothing=0.0, reduction="mean", softcap=None, RETURN_Z_LOSS=False,
                RETURN_TOKEN_ACCURACY=False, RETURN_PREDICTED_TOKENS=False, HAS_WEIGHT=False, HAS_SOFTCAPPING=False,
                HAS_GRADIENTS=need_h, BLOCK_SIZE=block, num_warps=32)
            if need_h and fp8:
                gq, sg = f8.quantize(lg, rowwise=True)           # one scale per token
                del lg
                grad_h[i:i + n] = f8.mm(gq, sg, wq_t, sw, cdt)
                del gq
            elif need_h:
                if grad_h.dtype == cdt:
                    torch.mm(lg, Wc, out=grad_h[i:i + n])
                else:
                    grad_h[i:i + n] = torch.mm(lg, Wc)           # (n, d) in the compute dtype, stored in hidden's dtype
        if fp8 and direct:
            fk.STATS["train_correct"], fk.STATS["train_n"] = acc_1d.sum(), n_valid
        return loss_1d.sum(), grad_h


class _FusedLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: Tensor, weight: Tensor, targets: Tensor, chunk: int, fp8: bool = False) -> Tensor:
        loss, grad_h = _frozen_head_chunks(hidden, weight, targets, chunk, need_h=True, fp8=fp8)
        ctx.save_for_backward(grad_h)
        return loss

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output: Tensor):
        (grad_h,) = ctx.saved_tensors
        # loss.backward() arrives with grad_output == 1: the buffer goes back untouched (one host sync, as in liger's backward)
        return (grad_h if float(grad_output) == 1.0 else grad_h * grad_output.to(grad_h.dtype)), None, None, None, None


def _fused(hidden: Tensor, weight: Tensor, targets: Tensor, chunk: int, fp8: bool = False) -> Tensor:
    if torch.is_grad_enabled() and hidden.requires_grad:
        return _FusedLinearCE.apply(hidden, weight.detach(), targets, chunk, fp8)
    with torch.no_grad():
        return _frozen_head_chunks(hidden, weight, targets, chunk, need_h=False, fp8=fp8)[0]


def _notice_once(msg: str) -> None:
    if msg not in _notices:
        _notices.add(msg)
        print(msg, flush=True)
