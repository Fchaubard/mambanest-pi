"""The small tf-idf router of the scaling law, on the Mac, without PyTorch.

It is the router of ``soma_bptt/grow/rung1_law.py`` trained with the SOMA member rule (the seed is one candidate among the
experts; ``docs/ROUTER.md`` 6.18, arm S0): the last 256 tokens are hashed into 16,384 buckets, turned into an L2-normalised
tf-idf row, and a one-hidden-layer network gives one score per model, the seed first. The chat mixes the k highest.

Features, exactly as ``soma_bptt.data.cluster`` builds them: bucket = ((id * 0x9E3779B1) mod 2^32) >> (32 - 14); control
tokens (id >= 199,999) are not counted; tf = count / total; x = tf * idf / |tf * idf|.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

HASH_MULT = 0x9E3779B1
CONTENT_VOCAB = 199_999
_erf = np.frompyfunc(math.erf, 1, 1)


def hash_bucket(ids: np.ndarray, n_buckets: int) -> np.ndarray:
    shift = 32 - (int(n_buckets).bit_length() - 1)
    return ((ids.astype(np.int64) * HASH_MULT) & 0xFFFFFFFF) >> shift


def features(ids: Sequence[int], idf: np.ndarray) -> np.ndarray:
    """The L2-normalised tf-idf row (n_buckets,) of a run of tokens; all zeros when it holds no content token."""
    ids = np.asarray(list(ids), dtype=np.int64)
    ids = ids[ids < CONTENT_VOCAB]
    counts = np.bincount(hash_bucket(ids, idf.size), minlength=idf.size).astype(np.float32)
    x = counts / max(float(counts.sum()), 1.0) * idf
    return x / max(float(np.linalg.norm(x)), 1e-12)


class TfidfRouter:
    def __init__(self, npz_path, classes: Sequence[str], window: int = 256, allowed=None) -> None:
        z = np.load(str(npz_path))
        self.idf = z["idf"].astype(np.float32)
        self.w1, self.b1 = z["w1"].astype(np.float32), z["b1"].astype(np.float32)
        self.w2, self.b2 = z["w2"].astype(np.float32), z["b2"].astype(np.float32)
        self.classes, self.window = list(classes), int(window)
        assert self.w2.shape[0] == len(self.classes) and self.classes[0] == "seed"
        # a release that holds only some of the experts: the others are never chosen
        self.mask = np.array([0.0 if (allowed is None or c == "seed" or c in allowed) else -np.inf for c in self.classes], dtype=np.float32)

    def scores(self, ids: Sequence[int]) -> tuple[list[str], np.ndarray]:
        """(the models' names, their scores) for the text ``ids`` (the caller passes the last ``window`` tokens)."""
        x = features(ids, self.idf)
        nz = np.flatnonzero(x)
        hid = self.w1[:, nz] @ x[nz] + self.b1
        hid = 0.5 * hid * (1.0 + _erf(hid / math.sqrt(2.0)).astype(np.float32))          # GELU, the exact form
        return self.classes, (self.w2 @ hid + self.b2).astype(np.float32) + self.mask
