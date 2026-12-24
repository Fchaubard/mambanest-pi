"""The Mamba router of ``grow.mamba_router`` on the Mac (François's spec: the exact architecture of an expert, a classification
head over the library at the end of what it has read, top k).

An expert-shaped body (11 Mamba-2 blocks over the shared embedding, its own final norm) reads the text from the window's start;
a linear head on its final hidden state gives one score per model: the seed first, then the experts in position order. It was
trained with heads at reads 256, 1,024 and 4,096 tokens; the grid's choice is the read at 256 tokens of a segment.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


class MambaRouter:
    reads_window = True            # the engine passes the text from the window's start (a recurrent read), not the last 256 tokens

    def __init__(self, path, info: dict, dtype=None, allowed=None) -> None:
        import mlx.core as mx
        from . import engine as E
        self.info = info
        self.classes = list(info["classes"])
        assert self.classes[0] == "seed"
        self.window = int(info.get("read", 256))
        raw = mx.load(str(path))
        self.W, self.b = raw["head.w"].astype(mx.float32), raw["head.b"].astype(mx.float32)
        assert self.W.shape[0] == len(self.classes), (self.W.shape, len(self.classes))
        self.body = E.load_body(path, dtype or mx.float16)
        self.stack = E.stack_bodies([self.body])
        self.mask = np.array([0.0 if (allowed is None or c == "seed" or c in allowed) else -np.inf for c in self.classes], dtype=np.float32)
        self.engine = None
        self.seconds = 0.0

    def attach(self, engine) -> "MambaRouter":
        """The engine whose embedding and prefill the router uses (the same tied table and scan kernels as the bodies)."""
        self.engine = engine
        return self

    def hidden(self, ids: Sequence[int]):
        """The router body's final hidden state (d,) after reading ``ids`` from an empty state."""
        import time
        t0 = time.perf_counter()
        h, _ = self.engine._prefill(self.stack, list(ids))
        self.seconds += time.perf_counter() - t0
        return h[0]

    def head(self, h) -> np.ndarray:
        import mlx.core as mx
        return np.array(h.astype(mx.float32) @ self.W.T + self.b)

    def scores(self, ids: Sequence[int]) -> tuple[list[str], np.ndarray]:
        """(the models' names, their scores) after reading ``ids`` (the engine passes the window up to now)."""
        if not len(ids):
            return self.classes, np.zeros(len(self.classes), dtype=np.float32) + self.mask
        return self.classes, self.head(self.hidden(ids)).astype(np.float32) + self.mask
