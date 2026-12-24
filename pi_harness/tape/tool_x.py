"""Decoder-side upgrades for the self-grep tool (``soma_bptt/tape/tool.py`` is unchanged).

  min_after   returns at least ``min_after`` tokens after each hit whatever the call requested.
  backoff     left-token backoff when exact multi-token key misses.
  fuzzy       MemGPT-style upgraded responder (``pi_harness/tape/fuzzy_tape.py``): exact fast path +
              BPE whitespace/case/punctuation invariance + incremental cached Substring & BM25 rare-token
              line fallback + complete line-boundary & identifier/file-path snapping (up to 48 tokens/hit).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from soma_bptt.tape import tool as T

from .fuzzy_tape import DEFAULT_MAX_HIT_TOKENS, run_fuzzy


def run_x(
    tape: np.ndarray,
    body: Sequence[int],
    min_after: int = 0,
    backoff: bool = False,
    fuzzy: bool = False,
    line_snap: bool = False,
    max_hit_tokens: int = DEFAULT_MAX_HIT_TOKENS,
) -> np.ndarray:
    if fuzzy or line_snap:
        eff_min_after = int(min_after) if int(min_after) > 0 else 36
        return run_fuzzy(
            tape,
            body,
            min_after=eff_min_after,
            backoff=bool(backoff or fuzzy),
            fuzzy=bool(fuzzy),
            line_snap=True,
            max_hit_tokens=int(max_hit_tokens),
        )
    c = T.parse_call(body)
    if c is None:
        return T.render(tape, [])
    before, after, key = c
    after = max(after, min(int(min_after), T.CAP))
    while True:
        spans = T.hit_spans(tape, key, before, after)
        if spans or not backoff or len(key) <= 2:
            return T.render(tape, spans)
        key = key[1:]


class patched:
    """``with patched(min_after=40, backoff=True, fuzzy=True): ...``: ``tool.run`` is wrapped inside the block."""

    def __init__(
        self,
        min_after: int = 0,
        backoff: bool = False,
        fuzzy: bool = False,
        line_snap: bool = False,
        max_hit_tokens: int = DEFAULT_MAX_HIT_TOKENS,
    ) -> None:
        self.kw = {
            "min_after": min_after,
            "backoff": backoff,
            "fuzzy": fuzzy,
            "line_snap": line_snap,
            "max_hit_tokens": max_hit_tokens,
        }

    def __enter__(self):
        self.old = T.run
        if any(bool(v) for k, v in self.kw.items() if k != "max_hit_tokens"):
            T.run = lambda tape, body: run_x(tape, body, **self.kw)
        return self

    def __exit__(self, *a):
        T.run = self.old
        return False
