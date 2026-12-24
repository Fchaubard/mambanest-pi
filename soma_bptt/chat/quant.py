"""Affine weight quantization in the layout MLX reads (``mx.quantized_matmul`` / ``mx.dequantize``), in plain numpy.

One code path serves three users: the converter on a rented node (no MLX there), the PyTorch reference (the dequantized
weights are what a quantized body computes with), and the tests on the Mac (the packed arrays must dequantize in MLX to the
same numbers).

A weight ``w (..., out, in)`` is cut along its last axis in groups of ``group`` (64) values. Each group keeps a scale and a
bias; every value becomes an integer code of ``bits`` bits: ``w ~ code * scale + bias``. The rule for the scale and the bias
is MLX's own (``mx.quantize``): the group's larger-magnitude end is the bias, and the scale is nudged so that zero is exactly
a code. Codes are packed as a little-end-first bit stream in uint32 words (any width from 2 to 8 bits; MLX runs 3, 4, 5, 6, 8).

``clip`` (optional): the group's range is shrunk by each factor in turn and the one with the smallest squared error is kept
(codes outside the range saturate). ``clip=()`` is exactly MLX's rule.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

GROUP = 64
STORE = np.float16            # scales and biases on disk (MLX wants them in the activation dtype; they are cast at load)


def _scale_bias(wmin: np.ndarray, wmax: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    mask = np.abs(wmin) > np.abs(wmax)
    scales = np.maximum((wmax - wmin) / n_bins, 1e-7)
    scales = np.where(mask, scales, -scales)
    edge = np.where(mask, wmin, wmax)
    q0 = np.round(edge / scales)
    scales = np.where(q0 != 0, edge / np.where(q0 != 0, q0, 1.0), scales)
    biases = np.where(q0 == 0, 0.0, edge)
    return scales.astype(np.float32), biases.astype(np.float32)


def codes(w: np.ndarray, bits: int = 4, group: int = GROUP, clip: Sequence[float] = (), store=STORE):
    """The integer codes ``(..., out, in / group, group)`` float32, and the scale and bias of every group (``..., 1``).
    The scales and biases are rounded to ``store`` BEFORE the codes are chosen, so the codes are the best ones for the
    numbers the runtime will really multiply with. Any ``bits`` from 2 to 8."""
    w = np.asarray(w, dtype=np.float32)
    assert w.shape[-1] % group == 0, (w.shape, group)
    n_bins = (1 << bits) - 1
    g = w.reshape(*w.shape[:-1], w.shape[-1] // group, group)
    wmin, wmax = g.min(-1, keepdims=True), g.max(-1, keepdims=True)

    def codes_for(lo, hi):
        s, b = _scale_bias(lo, hi, n_bins)
        s, b = s.astype(store).astype(np.float32), b.astype(store).astype(np.float32)
        s = np.where(s == 0, np.float32(1e-7), s)
        q = np.clip(np.round((g - b) / s), 0, n_bins)
        return q, s, b

    q, s, b = codes_for(wmin, wmax)
    if len(clip):
        err = ((q * s + b - g) ** 2).sum(-1, keepdims=True)
        for f in clip:
            q2, s2, b2 = codes_for(wmin * f, wmax * f)
            e2 = ((q2 * s2 + b2 - g) ** 2).sum(-1, keepdims=True)
            better = e2 < err
            q, s, b, err = np.where(better, q2, q), np.where(better, s2, s), np.where(better, b2, b), np.where(better, e2, err)
    return q, s, b


def pack(q: np.ndarray, bits: int) -> np.ndarray:
    """Integer codes ``(..., n)`` -> uint32 words ``(..., n * bits / 32)``: a little-end-first bit stream (code i sits in the
    bits ``[i * bits, (i + 1) * bits)`` of the row), which is MLX's layout for every width."""
    q = np.asarray(q).astype(np.uint8)
    n = q.shape[-1]
    assert (n * bits) % 32 == 0, (n, bits)
    b = np.unpackbits(q[..., None], axis=-1, bitorder="little")[..., :bits]          # (..., n, bits)
    by = np.packbits(b.reshape(*q.shape[:-1], n * bits), axis=-1, bitorder="little")    # (..., n * bits / 8) bytes
    return np.ascontiguousarray(by).view("<u4")


def quantize(w: np.ndarray, bits: int = 4, group: int = GROUP, clip: Sequence[float] = (), store=STORE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``w (..., out, in)`` float -> ``(packed uint32 (..., out, in * bits / 32), scales (..., out, in / group), biases)``."""
    assert 2 <= bits <= 8
    w = np.asarray(w, dtype=np.float32)
    q, s, b = codes(w, bits, group, clip, store)
    return pack(q.reshape(w.shape), bits), s[..., 0].astype(store), b[..., 0].astype(store)


def unpack(packed: np.ndarray, bits: int) -> np.ndarray:
    """The integer codes ``(..., out, in)`` (uint8) of a packed weight."""
    by = np.ascontiguousarray(packed.astype("<u4")).view(np.uint8)                   # (..., words * 4)
    b = np.unpackbits(by, axis=-1, bitorder="little")
    n = b.shape[-1] // bits
    b = b.reshape(*packed.shape[:-1], n, bits)
    return np.packbits(b, axis=-1, bitorder="little")[..., 0]


def dequantize(packed: np.ndarray, scales: np.ndarray, biases: np.ndarray, bits: int, group: int = GROUP) -> np.ndarray:
    """The float32 weight a quantized layer computes with: ``code * scale + bias``."""
    codes = unpack(packed, bits).astype(np.float32)
    g = codes.reshape(*codes.shape[:-1], codes.shape[-1] // group, group)
    w = g * scales.astype(np.float32)[..., None] + biases.astype(np.float32)[..., None]
    return w.reshape(codes.shape)


def roundtrip(w: np.ndarray, bits: int, group: int = GROUP, clip: Sequence[float] = ()) -> np.ndarray:
    """The weight as a quantized runtime sees it (``code * scale + bias``). ``bits = 0`` returns ``w`` unchanged."""
    w = np.asarray(w, dtype=np.float32)
    if not bits:
        return w
    q, s, b = codes(w, bits, group, clip)
    return (q * s + b).reshape(w.shape).astype(np.float32)
