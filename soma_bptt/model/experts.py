"""Expert sets: E stacked SwiGLU FFNs per block, dispatched per segment (top-1).

The batched-members idea from ``train_batched_independent_lstm_ensemble.py``: all E sets of a block
live in one (E, ...) tensor; tokens are gathered by assignment, run as E contiguous chunks and
scattered back (deterministic: unique indices, no atomics). At inference exactly one set is
resident per segment; the per-set safetensors files come from ``export.py``.

The gather order and the per-set counts are normally supplied by the forward plan
(``plan.py``: one batched argsort and one host sync per forward instead of one per block and tick);
without a plan they are computed here (legacy path, one sync per call).
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

GROUPED_MM = hasattr(torch, "_grouped_mm") and os.environ.get("SOMA_GROUPED_MM", "1") != "0"


class ExpertFFN(nn.Module):
    def __init__(self, n_sets: int, d_model: int, hidden: int, init_std: float = 0.02, out_scale: float = 1.0) -> None:
        super().__init__()
        self.n_sets, self.d_model, self.hidden = n_sets, d_model, hidden
        self.w_gate = nn.Parameter(torch.empty(n_sets, d_model, hidden))
        self.w_up = nn.Parameter(torch.empty(n_sets, d_model, hidden))
        self.w_down = nn.Parameter(torch.empty(n_sets, hidden, d_model))
        nn.init.normal_(self.w_gate, std=init_std)
        nn.init.normal_(self.w_up, std=init_std)
        nn.init.normal_(self.w_down, std=init_std * out_scale)

    def ffn_dense(self, x: torch.Tensor, e: int) -> torch.Tensor:
        return (F.silu(x @ self.w_gate[e]) * (x @ self.w_up[e])) @ self.w_down[e]

    def forward(self, x: torch.Tensor, assign: torch.Tensor, scale: torch.Tensor | None = None,
                order: torch.Tensor | None = None, counts: list | None = None, offs: torch.Tensor | None = None) -> torch.Tensor:
        """x (B, L, d), assign (B, L) long in [0, E), scale (B, L) multiplies each token's output
        (the gate probability of its segment's set, which is what gives the router its gradient).
        ``order`` (B*L,) long sorts the tokens by set; ``counts`` (host ints) or ``offs`` ((E,) int32 cumulative
        counts on the device, used with ``torch._grouped_mm``: one grouped GEMM per matrix, no host sync, static
        shapes) give the tokens per set (both come from the forward plan)."""
        B, L, d = x.shape
        xf = x.reshape(B * L, d)
        if self.n_sets == 1:
            out = self.ffn_dense(xf, 0)
        elif order is not None and offs is not None and GROUPED_MM and xf.is_cuda:
            xs = xf.index_select(0, order)
            wd = self.w_gate.dtype if not torch.is_autocast_enabled("cuda") else torch.get_autocast_dtype("cuda")
            xs = xs.to(wd)
            g = torch._grouped_mm(xs, self.w_gate.to(wd), offs=offs)
            u = torch._grouped_mm(xs, self.w_up.to(wd), offs=offs)
            cat_out = torch._grouped_mm(F.silu(g) * u, self.w_down.to(wd), offs=offs)
            out = cat_out.new_empty(xf.shape).index_copy(0, order, cat_out)
        else:
            if order is None or counts is None:
                af = assign.reshape(B * L)
                order = torch.argsort(af, stable=True)
                counts = torch.bincount(af, minlength=self.n_sets).tolist()
            used = [e for e, n in enumerate(counts) if n]
            if len(used) == 1:                                   # the whole tick goes to one set: no gather/scatter
                out = self.ffn_dense(xf, used[0])
            else:
                xs = xf.index_select(0, order)
                outs, start = [], 0
                for e, n in enumerate(counts):
                    if n:
                        outs.append(self.ffn_dense(xs[start:start + n], e))
                    start += n
                cat_out = torch.cat(outs, 0)
                out = cat_out.new_empty(xf.shape).index_copy(0, order, cat_out)      # same dtype as the FFN output (bf16 under autocast)
        if scale is not None:
            out = out * scale.reshape(B * L, 1).to(out.dtype)
        return out.view(B, L, d)

    @torch.no_grad()
    def step(self, x: torch.Tensor, set_idx: int) -> torch.Tensor:
        return self.ffn_dense(x, set_idx)


def load_balance_loss(assign: torch.Tensor, probs: torch.Tensor, seg_id: torch.Tensor, seg_valid: torch.Tensor,
                      n_sets: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Switch-style auxiliary loss ``E * sum_e f_e P_e`` (the repo's ``lb``), computed over TOKENS.
    assign (B, T) hard set per token; probs (B, S, E) gate probabilities per segment; seg_id (B, T).
    Returns (lb, f (E,), P (E,))."""
    f = torch.bincount(assign.reshape(-1), minlength=n_sets).float() / assign.numel()
    tok_probs = torch.gather(probs, 1, seg_id.unsqueeze(-1).expand(-1, -1, n_sets))   # (B, T, E)
    P = tok_probs.reshape(-1, n_sets).mean(0)
    lb = n_sets * (f.detach() * P).sum()
    return lb, f, P
