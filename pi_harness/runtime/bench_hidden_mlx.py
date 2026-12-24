#!/usr/bin/env python3
"""Lightweight micro-benchmark: 1-head hidden mixture vs 4-head probability mixture (synthetic tiny random weights only).

NEVER loads real model weights. Runs on Apple Silicon MLX when installed, else PyTorch CPU.

Usage:
    python pi_harness/runtime/bench_hidden_mlx.py [--k 4] [--dim 256] [--vocab 32768] [--steps 50]
"""
from __future__ import annotations

import argparse
import time


def bench_mlx(k: int, dim: int, vocab: int, steps: int, width: int = 64) -> dict:
    import mlx.core as mx
    mx.random.seed(0)
    E = mx.random.normal((vocab, dim)).astype(mx.float16) * mx.array(0.02, dtype=mx.float16)
    h = mx.random.normal((k, dim)).astype(mx.float16)
    w0 = mx.random.normal((width, dim)).astype(mx.float32) * 0.02
    b0 = mx.zeros((width,), dtype=mx.float32)
    w2 = mx.random.normal((1, width)).astype(mx.float32) * 0.02
    b2 = mx.zeros((1,), dtype=mx.float32)
    lw = mx.zeros((k,), dtype=mx.float32)
    mx.eval(E, h, w0, b0, w2, b2, lw)

    def hidden_step(hs):
        hf = hs.astype(mx.float32)
        z = (hf * mx.array(1.0 / 32.0, dtype=mx.float32)) @ w0.T + b0
        sc = ((z * mx.sigmoid(z)) @ w2.T + b2)[:, 0]
        w = mx.softmax(sc, axis=0)
        hmix = (w[:, None] * hf).sum(axis=0).astype(mx.float16)
        lg = (hmix[None] @ E.T).astype(mx.float32)[0]
        return lg - mx.logsumexp(lg, axis=-1)

    def prob_step(hs):
        lg = (hs @ E.T).astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        return mx.logsumexp(lp + (lw - mx.logsumexp(lw))[:, None], axis=0)

    c_hidden = mx.compile(hidden_step)
    c_prob = mx.compile(prob_step)
    for _ in range(5):
        mx.eval(c_hidden(h), c_prob(h))

    t0 = time.perf_counter()
    for _ in range(steps):
        mx.eval(c_hidden(h))
    t_hid = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(steps):
        mx.eval(c_prob(h))
    t_prob = time.perf_counter() - t0
    return {
        "backend": f"mlx ({mx.default_device()})",
        "k": k, "dim": dim, "vocab": vocab, "steps": steps,
        "hidden_ms_per_tok": round(1e3 * t_hid / steps, 3),
        "prob_ms_per_tok": round(1e3 * t_prob / steps, 3),
        "speedup": round(t_prob / max(t_hid, 1e-9), 2),
    }


def bench_torch(k: int, dim: int, vocab: int, steps: int, width: int = 64) -> dict:
    import torch
    torch.manual_seed(0)
    E = torch.randn(vocab, dim) * 0.02
    h = torch.randn(k, dim)
    w0 = torch.randn(width, dim) * 0.02
    b0 = torch.zeros(width)
    w2 = torch.randn(1, width) * 0.02
    b2 = torch.zeros(1)
    lw = torch.zeros(k)

    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(steps):
            z = torch.nn.functional.silu((h / 32.0) @ w0.T + b0)
            w = torch.softmax((z @ w2.T + b2)[:, 0], dim=0)
            hmix = (w[:, None] * h).sum(0)
            _ = torch.log_softmax(hmix @ E.T, dim=-1)
        t_hid = time.perf_counter() - t0

        t0 = time.perf_counter()
        for _ in range(steps):
            lp = torch.log_softmax(h @ E.T, dim=-1)
            _ = torch.logsumexp(lp + torch.log_softmax(lw, dim=0)[:, None], dim=0)
        t_prob = time.perf_counter() - t0

    return {
        "backend": "torch (cpu)",
        "k": k, "dim": dim, "vocab": vocab, "steps": steps,
        "hidden_ms_per_tok": round(1e3 * t_hid / steps, 3),
        "prob_ms_per_tok": round(1e3 * t_prob / steps, 3),
        "speedup": round(t_prob / max(t_hid, 1e-9), 2),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--backend", default="auto", choices=["auto", "mlx", "torch"])
    a = ap.parse_args(argv)
    if a.backend == "mlx":
        res = bench_mlx(a.k, a.dim, a.vocab, a.steps)
    elif a.backend == "torch":
        res = bench_torch(a.k, a.dim, a.vocab, a.steps)
    else:
        try:
            res = bench_mlx(a.k, a.dim, a.vocab, a.steps)
        except ImportError:
            res = bench_torch(a.k, a.dim, a.vocab, a.steps)
    print(res, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
