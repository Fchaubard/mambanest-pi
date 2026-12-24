"""Single shared state and routing contract for cache building, scoring, PyTorch runtime, and Mac MLX runtime.

See ``pi_harness/docs/STATE_CONTRACT.md`` for the full specification.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .routing import routing_due


@dataclass(frozen=True)
class StateContract:
    """Canonical state-carry and routing-cadence contract shared across offline and online paths.

    - ``window``: 0 means carried across the whole session (state resets only at session start /
      ``<|segment|>``). A positive ``window`` enables bounded sliding restarts with stride ``stride``.
    - ``stride``: restart stride when ``window > 0`` (ignored when ``window == 0``).
    - ``cadence``: ``"once"`` or ``"turn"`` (whether new assistant turn starts trigger re-routing).
    - ``reroute_every``: 0 disables periodic intra-turn re-routing; positive N triggers a re-route
      when ``pos - last_routed >= N`` (measured in ALL session tokens).
    - ``reset_at_segment``: recurrent state resets at ``<|segment|>`` boundaries only, never at
      fixed ``route_every`` multiples inside a session.
    - ``carry_on_switch``: when the active body set changes at position ``pos``, bodies that stay
      keep their live recurrent state and newly entering bodies replay ``tokens[window_start(pos):pos]``
      so their state at ``pos`` equals a body that ran continuously from ``window_start(pos)``.
    - ``combiner_reset_on_panel_change``: a stateful hidden-state combiner (e.g. ``p1align2.Net`` GRU)
      resets its recurrence to zero on segment starts, window restarts, and whenever the active routed
      panel (ordered tuple of member names/IDs) changes at a re-route. When a re-route keeps the exact
      same panel without a window restart, the combiner carries its recurrence. Both fit-time sequence
      construction (``combiner_runs``) and runtime (``should_reset_combiner``) follow this rule.
    """

    window: int = 0
    stride: int = 2048
    cadence: str = "turn"
    reroute_every: int = 0
    reset_at_segment: bool = True
    carry_on_switch: bool = True
    combiner_reset_on_panel_change: bool = True

    def __post_init__(self) -> None:
        if self.window < 0:
            raise ValueError("window must be nonnegative (0 = carried whole session)")
        if self.window > 0 and self.stride <= 0:
            raise ValueError("stride must be positive when window > 0")
        if self.reroute_every < 0:
            raise ValueError("reroute_every must be nonnegative")

    def window_start(self, pos: int) -> int:
        """Token index where the live recurrent state at ``pos`` started from empty."""
        if self.window <= 0 or pos < self.window:
            return 0
        return ((pos - self.window) // self.stride) * self.stride + self.window - self.stride

    def route_due(self, pos: int, last_routed: int, turn_start: bool = False) -> bool:
        """Whether routing must run before predicting token ``pos``."""
        return routing_due(pos, last_routed, self.cadence, self.reroute_every, turn_start)

    def catchup_slice(self, tokens: Sequence[int], pos: int) -> tuple[int, Sequence[int]]:
        """Return ``(start_idx, tokens[start_idx:pos])`` that a newly entering body must replay."""
        start = self.window_start(pos)
        return start, tokens[start:pos]

    def body_switch_plan(self, old_members: Sequence[str], new_members: Sequence[str], pos: int) -> dict:
        """Plan which bodies keep carried state vs catch up on a routing change at ``pos``."""
        old_set = set(old_members)
        start = self.window_start(pos)
        kept = [m for m in new_members if self.carry_on_switch and m in old_set]
        entered = [m for m in new_members if m not in set(kept)]
        return {"kept": kept, "entered": entered, "catchup_start": start}

    def should_reset_combiner(
        self,
        old_members: Sequence[str] | None,
        new_members: Sequence[str],
        *,
        segment_start: bool = False,
        window_restart: bool = False,
    ) -> bool:
        """Whether a stateful hidden-state combiner must reset its recurrence at this step/rebuild."""
        if segment_start or window_restart or old_members is None:
            return True
        if self.combiner_reset_on_panel_change and tuple(old_members) != tuple(new_members):
            return True
        return False

    def combiner_runs(self, seg_ids, panel_ids=None) -> list[tuple[int, int]]:
        """Split a compact scored-token sequence into contiguous combiner recurrence runs ``[(start, end), ...]``.

        Always breaks on segment changes (``seg_ids[t] != seg_ids[t - 1]``). When
        ``combiner_reset_on_panel_change`` is True and ``panel_ids`` is given (shape ``(N, K)``
        or ``(N,)``), also breaks whenever the active routed panel changes so fit-time GRU
        recurrence matches runtime ``should_reset_combiner`` across every re-route.
        """
        import numpy as np

        sg = np.asarray(seg_ids)
        n = int(sg.shape[0])
        if n == 0:
            return []
        brk = np.zeros(max(0, n - 1), dtype=bool)
        if n > 1:
            brk |= sg[1:] != sg[:-1]
            if self.combiner_reset_on_panel_change and panel_ids is not None:
                p = np.asarray(panel_ids)
                if p.shape[0] != n:
                    raise ValueError(f"panel_ids length {p.shape[0]} != seg_ids length {n}")
                if p.ndim == 1:
                    brk |= p[1:] != p[:-1]
                else:
                    brk |= np.any(p[1:] != p[:-1], axis=tuple(range(1, p.ndim)))
        cut = np.flatnonzero(np.r_[True, brk, True])
        return [(int(cut[i]), int(cut[i + 1])) for i in range(cut.size - 1)]
