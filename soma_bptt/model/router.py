"""Segment router: the repo's input-conditioned gate (``route_context`` + ``route_W``) ported to
backprop, WITHOUT ``route_wpe`` (no positional table anywhere).

Context c_t = h_t + LSTM(LN(h_t)) with h = W_in * embedding(token) (bias-free LSTM, zero init, exactly
``route_context``; the per-vocab ``route_wte`` is replaced by a projection of the shared, detached
embedding so a 200k-row second table is not needed). Gate logits for segment s are read at the
position ``start_s + min(route_window, len_s) - 1``: the decision is taken after at most
``route_window`` tokens of the segment (spec 4.4, "first 256 tokens"; the lazy-switch stale
tokens are scored at inference, see ``SomaLM.generate``).

The router always computes in fp32 (it is tiny) and the LSTM runs as one fused op (``lstm_scan``).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lstm_mixer import lstm_scan
from .segments import SegmentTable


class SegmentRouter(nn.Module):
    def __init__(self, d_model: int, n_sets: int, route_dim: int = 64, route_window: int = 256,
                 init_std: float = 0.02) -> None:
        super().__init__()
        self.n_sets, self.route_dim, self.route_window = n_sets, route_dim, route_window
        self.inp = nn.Linear(d_model, route_dim, bias=False)
        self.ln_g = nn.Parameter(torch.ones(route_dim))                    # route_ln_g (gain-only LN)
        self.w_ih = nn.Parameter(torch.empty(4 * route_dim, route_dim))    # route_lstm_wih
        self.w_hh = nn.Parameter(torch.empty(4 * route_dim, route_dim))    # route_lstm_whh
        nn.init.xavier_uniform_(self.w_ih)
        nn.init.xavier_uniform_(self.w_hh)
        self.route_W = nn.Parameter(torch.randn(n_sets, route_dim) * init_std)   # (E, dr) per-set weights
        nn.init.normal_(self.inp.weight, std=init_std)

    def context(self, emb: torch.Tensor) -> torch.Tensor:
        """emb (B, T, d) [detached] -> c (B, T, dr). fp32 (or fp64) regardless of autocast."""
        wd = torch.float64 if emb.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=emb.device.type, enabled=False):
            h = F.linear(emb.to(wd), self.inp.weight.to(wd))
            z = F.layer_norm(h, (self.route_dim,)) * self.ln_g.to(wd)
            flat, _ = lstm_scan(z, self.w_ih.to(wd), self.w_hh.to(wd), None)
            return h + flat

    def decision_positions(self, seg: SegmentTable) -> torch.Tensor:
        T = seg.seg_id.shape[1]
        return (seg.start + torch.clamp(seg.length, max=self.route_window) - 1).clamp(0, T - 1)

    def forward(self, emb: torch.Tensor, seg: SegmentTable) -> torch.Tensor:
        """Gate logits (B, S, E) per segment (rows of invalid segments are meaningless)."""
        c = self.context(emb)                                                  # (B, T, dr)
        pos = self.decision_positions(seg)                                     # (B, S)
        c_sel = torch.gather(c, 1, pos.unsqueeze(-1).expand(-1, -1, self.route_dim))
        return c_sel @ self.route_W.to(c.dtype).t()

    def logits_from_context(self, c_t: torch.Tensor) -> torch.Tensor:
        return c_t @ self.route_W.to(c_t.dtype).t()


def route_segments(logits: torch.Tensor, seg: SegmentTable, temp: float = 1.0, sample: bool = False,
                   forced_set: int | None = None):
    """Top-1 dispatch per segment with the repo's temperature-scaled policy.
    Returns assign (B, T) long, scale (B, T) float (gate prob of the chosen set per token; what gives
    the router its backprop signal), probs (B, S, E), sel (B, S)."""
    B, S, E = logits.shape
    probs = torch.softmax((logits if logits.dtype == torch.float64 else logits.float()) / max(temp, 1e-6), dim=-1)
    if forced_set is not None:
        sel = torch.full((B, S), int(forced_set), dtype=torch.long, device=logits.device)
    elif sample:
        sel = torch.multinomial(probs.reshape(B * S, E), 1).view(B, S)
    else:
        sel = probs.argmax(-1)
    p_sel = torch.gather(probs, 2, sel.unsqueeze(-1)).squeeze(-1)             # (B, S)
    assign = torch.gather(sel, 1, seg.seg_id)                                   # (B, T)
    scale = torch.gather(p_sel, 1, seg.seg_id)                                  # (B, T)
    if forced_set is not None:
        scale = torch.ones_like(scale)
    return assign, scale, probs, sel
