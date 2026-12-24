"""LSTM trunk mixer for the ``--mixer lstm`` ablation (+ the scan used by the segment router).

Same cell as the repo's batched LSTM bodies (``pretrain/train_batched_independent_lstm_ensemble.py``
+ ``pretrain/lstm_scan_triton.py``): bias-free, gate order i,f,g,o, zero initial state, pre-LN
gain on the input (applied by the block norm). ``lstm_scan`` runs the recurrence as ONE fused op
(``torch._VF.lstm``: cuDNN on CUDA, the native kernels on CPU/MPS; forward and backward, carried
state in and out) and falls back to the explicit per-token loop ``lstm_scan_torch`` (the reference,
kept for tests) for a call the fused op rejects. The forward-only Triton kernel (SPSA never needed a
backward) still serves no-grad CUDA forwards from a fresh state (eval/decode).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class LSTMState:
    h: torch.Tensor   # (B, d)
    c: torch.Tensor   # (B, d)

    def detach(self) -> "LSTMState":
        return LSTMState(self.h.detach(), self.c.detach())


def _triton_scan():
    try:
        import triton  # noqa: F401
        from pretrain.lstm_scan_triton import lstm_scan_xdirect  # repo kernel
        return lstm_scan_xdirect
    except Exception:
        return None


def lstm_scan_torch(x: torch.Tensor, w_ih: torch.Tensor, w_hh: torch.Tensor, state: Optional[LSTMState]):
    """x (B, T, d) -> h_out (B, T, d), final state. Matches lstm_scan_triton._reference_scan. Reference loop."""
    B, T, d = x.shape
    h = x.new_zeros(B, d) if state is None else state.h
    c = x.new_zeros(B, d) if state is None else state.c
    xp = x @ w_ih.t()                                           # (B, T, 4d) hoisted input projection
    w_hh_t = w_hh.t()
    outs = []
    for t in range(T):
        gates = xp[:, t] + h @ w_hh_t
        i_g, f_g, g_g, o_g = gates.chunk(4, dim=-1)
        c = torch.sigmoid(f_g) * c + torch.sigmoid(i_g) * torch.tanh(g_g)
        h = torch.sigmoid(o_g) * torch.tanh(c)
        outs.append(h)
    return torch.stack(outs, 1), LSTMState(h, c)


def lstm_scan_fused(x: torch.Tensor, w_ih: torch.Tensor, w_hh: torch.Tensor, state: Optional[LSTMState]):
    """Same math as ``lstm_scan_torch`` as one fused op (gate order i,f,g,o = PyTorch's LSTM layout).
    Raises where the backend rejects the call (device/dtype); ``lstm_scan`` catches that."""
    B, T, d = x.shape
    h0 = x.new_zeros(1, B, d) if state is None else state.h.unsqueeze(0).to(x.dtype).contiguous()
    c0 = x.new_zeros(1, B, d) if state is None else state.c.unsqueeze(0).to(x.dtype).contiguous()
    w_ih, w_hh = w_ih.to(x.dtype), w_hh.to(x.dtype)
    # cuDNN keeps what its backward needs only when train=True (CPU/MPS ignore the flag: dropout is 0).
    train = torch.is_grad_enabled() and any(t.requires_grad for t in (x, w_ih, w_hh, h0, c0))
    out, h_n, c_n = torch._VF.lstm(x.contiguous(), (h0, c0), [w_ih, w_hh],
                                   False,          # has_biases: the cell is bias-free
                                   1,              # num_layers
                                   0.0,            # dropout
                                   train,
                                   False,          # bidirectional
                                   True)           # batch_first: x is (B, T, d)
    return out.to(x.dtype), LSTMState(h_n[0].to(x.dtype), c_n[0].to(x.dtype))


def lstm_scan(x: torch.Tensor, w_ih: torch.Tensor, w_hh: torch.Tensor, state: Optional[LSTMState]):
    """Same contract as ``lstm_scan_torch`` (x (B, T, d) -> h_out (B, T, d), final LSTMState), as one op.
    Falls back to the loop for a call the fused op rejects, with a warning: the loop is ~10 kernel
    launches per token, so a silent fallback would be the throughput bug coming back unnoticed."""
    try:
        return lstm_scan_fused(x, w_ih, w_hh, state)
    except torch.OutOfMemoryError:
        raise
    except Exception as e:                                      # unsupported device/dtype: use the reference
        warnings.warn(f"torch._VF.lstm failed on {x.device.type}/{x.dtype} ({type(e).__name__}: {e}); "
                      "falling back to the Python LSTM loop for this call", RuntimeWarning)
        return lstm_scan_torch(x, w_ih, w_hh, state)


class LSTMMixer(nn.Module):
    def __init__(self, d_model: int, init_std: float = 0.02, out_scale: float = 1.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.w_ih = nn.Parameter(torch.empty(4 * d_model, d_model))
        self.w_hh = nn.Parameter(torch.empty(4 * d_model, d_model))
        nn.init.xavier_uniform_(self.w_ih)
        nn.init.xavier_uniform_(self.w_hh)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)   # residual projection (scaled init)
        nn.init.normal_(self.out_proj.weight, std=init_std * out_scale)
        self._no_wd = ()

    @staticmethod
    def flatten(state: LSTMState):
        return state.h, state.c

    @staticmethod
    def unflatten(a, b) -> LSTMState:
        return LSTMState(a, b)

    def init_state(self, batch: int, device, dtype=torch.float32) -> LSTMState:
        return LSTMState(torch.zeros(batch, self.d_model, device=device, dtype=dtype),
                         torch.zeros(batch, self.d_model, device=device, dtype=dtype))

    supports_seq_idx = True        # boundary resets inside one call: the pieces run as one packed cuDNN/native batch

    def forward(self, u: torch.Tensor, state: Optional[LSTMState] = None, reset0: Optional[torch.Tensor] = None,
                seq_idx: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, LSTMState]:
        if state is not None and reset0 is not None:
            keep = (~reset0).view(-1, 1).to(state.h.dtype)
            state = LSTMState(state.h * keep, state.c * keep)
        if seq_idx is not None:
            return self._forward_segments(u, state, seq_idx)
        fresh = state is None or (not state.h.any() and not state.c.any())
        scan = _triton_scan() if (u.is_cuda and not torch.is_grad_enabled() and fresh and self.d_model <= 64) else None
        if scan is not None:
            h = scan(u.float().unsqueeze(0).contiguous(), self.w_ih.float().unsqueeze(0).contiguous(),
                     self.w_hh.float().unsqueeze(0).contiguous()).view(u.shape).to(u.dtype)
            st = LSTMState(h[:, -1], torch.zeros_like(h[:, -1]))     # kernel does not return c
        else:
            # fused op (cuDNN / native), autograd-able; always fp32/fp64 (cuDNN's bf16 RNN path is not reliable under
            # autocast and the mixer is a small share of the FLOPs), cast back to the stream dtype
            wd = torch.float64 if u.dtype == torch.float64 else torch.float32
            with torch.autocast(device_type=u.device.type, enabled=False):
                st_in = None if state is None else LSTMState(state.h.to(wd), state.c.to(wd))
                h, st = lstm_scan(u.to(wd), self.w_ih.to(wd), self.w_hh.to(wd), st_in)
            h = h.to(u.dtype)
        return self.out_proj(h), st

    def _forward_segments(self, u: torch.Tensor, state: Optional[LSTMState], seq_idx: torch.Tensor) -> tuple[torch.Tensor, LSTMState]:
        """Whole window with boundary resets as ONE fused call: every (row, segment) piece is a sequence of a packed
        variable-length batch (cuDNN on CUDA, the native kernel elsewhere), so the sequential depth is the longest piece
        (at most ``route_every`` tokens) instead of the window, and the batch is the number of pieces. Each row's first
        piece carries the (reset-masked) state; the row's final state is its last piece's. Exact: same per-token math."""
        from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, PackedSequence
        from .gdn import GDNMixer
        B, L, d = u.shape
        cu, first, last = GDNMixer.segment_pieces(seq_idx)                            # host piece table (one sync)
        lengths = cu[1:] - cu[:-1]
        n, Lmax = len(lengths), int(lengths.max())
        wd = torch.float64 if u.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=u.device.type, enabled=False):
            x = u.to(wd).reshape(B * L, d)
            ar = torch.arange(Lmax)
            mask = ar.unsqueeze(0) < lengths.unsqueeze(1)                              # (n, Lmax) host
            pos = (cu[:-1].unsqueeze(1) + ar.unsqueeze(0)).clamp(max=B * L - 1)        # packed position of every slot
            pos_dev, mask_dev = pos.to(u.device), mask.to(u.device)
            padded = x[pos_dev] * mask_dev.unsqueeze(-1).to(wd)                         # (n, Lmax, d), zeros past each piece
            h0 = x.new_zeros(n, d); c0 = x.new_zeros(n, d)
            if state is not None:
                h0 = h0.index_put((first.to(u.device),), state.h.to(wd))
                c0 = c0.index_put((first.to(u.device),), state.c.to(wd))
            packed = pack_padded_sequence(padded, lengths, batch_first=True, enforce_sorted=False)
            si = packed.sorted_indices
            hx = (h0[si].unsqueeze(0).contiguous(), c0[si].unsqueeze(0).contiguous())
            w_ih, w_hh = self.w_ih.to(wd), self.w_hh.to(wd)
            train = torch.is_grad_enabled() and any(t.requires_grad for t in (x, w_ih, w_hh))
            out_data, h_n, c_n = torch._VF.lstm(packed.data, packed.batch_sizes, hx, [w_ih, w_hh],
                                                False, 1, 0.0, train, False)            # has_biases, layers, dropout, train, bidir
            out = PackedSequence(out_data, packed.batch_sizes, packed.sorted_indices, packed.unsorted_indices)
            out_pad, _ = pad_packed_sequence(out, batch_first=True, total_length=Lmax)   # (n, Lmax, d), piece order
            y = x.new_zeros(B * L, d).index_put((pos_dev[mask_dev],), out_pad[mask_dev])
            ui = packed.unsorted_indices
            h_last, c_last = h_n[0][ui][last.to(u.device)], c_n[0][ui][last.to(u.device)]
        return self.out_proj(y.view(B, L, d).to(u.dtype)), LSTMState(h_last.to(u.dtype), c_last.to(u.dtype))

    @torch.no_grad()
    def step(self, u: torch.Tensor, state: LSTMState) -> tuple[torch.Tensor, LSTMState]:
        gates = u @ self.w_ih.t() + state.h @ self.w_hh.t()
        i_g, f_g, g_g, o_g = gates.chunk(4, dim=-1)
        c = torch.sigmoid(f_g) * state.c + torch.sigmoid(i_g) * torch.tanh(g_g)
        h = torch.sigmoid(o_g) * torch.tanh(c)
        return self.out_proj(h), LSTMState(h, c)
