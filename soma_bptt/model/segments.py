"""Segment bookkeeping: where the router decides and where the memory may write.

A segment starts at position 0, at every ``<|segment|>`` token (document / file / turn / tool-result
boundary in the data) and, inside long segments, every ``route_every`` = W tokens (spec 4.4).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SegmentTable:
    seg_id: torch.Tensor     # (B, T) long, 0-based segment index of each token
    start: torch.Tensor      # (B, S) long, first position of each segment (T for padding)
    length: torch.Tensor     # (B, S) long
    valid: torch.Tensor      # (B, S) bool
    n_seg: torch.Tensor      # (B,) long
    boundary: torch.Tensor   # (B, T) bool: token starts a segment
    marker: torch.Tensor     # (B, T) bool: token is a data boundary (<|segment|>) -> memory write trigger

    @property
    def max_segments(self) -> int:
        return int(self.start.shape[1])


def build_segments(tokens: torch.Tensor, segment_token: int, route_every: int = 0,
                   extra_marker_tokens: tuple[int, ...] = ()) -> SegmentTable:
    B, T = tokens.shape
    marker = tokens == segment_token
    for t in extra_marker_tokens:
        marker = marker | (tokens == t)
    boundary = tokens == segment_token
    boundary = boundary.clone()
    boundary[:, 0] = True
    if route_every and route_every > 0:
        boundary[:, ::route_every] = True
    seg_id = torch.cumsum(boundary.long(), dim=1) - 1
    n_seg = seg_id[:, -1] + 1
    S = int(n_seg.max().item())
    pos = torch.arange(T, device=tokens.device).unsqueeze(0).expand(B, T)
    start = torch.full((B, S), T, dtype=torch.long, device=tokens.device).scatter_reduce(1, seg_id, pos, reduce="amin")
    length = torch.zeros(B, S, dtype=torch.long, device=tokens.device).scatter_add(1, seg_id, torch.ones_like(seg_id))
    valid = torch.arange(S, device=tokens.device).unsqueeze(0) < n_seg.unsqueeze(1)
    return SegmentTable(seg_id, start, length, valid, n_seg, boundary, marker)
