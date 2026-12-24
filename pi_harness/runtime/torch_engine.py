"""The engine interface of ``PiSession`` on PyTorch, for measuring on rented nodes (the Mac runs ``soma_bptt/chat/engine.py``).

    eng = TorchEngine.load("<seed step dir>", experts=["<expert step dir>", ...], weights=[...], temperature=0.3)
    eng.feed(ids); for t in eng.generate(256, stop): ...

A mixture of bodies behind the one output layer, mixed in probability space with fixed weights (the Mac's rule). The state is
CARRIED: it restarts at ``<|segment|>`` only (``route_every`` = 0), which is what the post-trained copies are for; ``window`` > 0
gives the sliding window of the Mac's default instead (not used in the measurements here). The sampler is the Mac's: temperature,
min-p, a repetition penalty over the last 64 tokens, banned tokens.
"""
from __future__ import annotations

import math
import os
import time
from typing import Iterator, Optional, Sequence

import numpy as np
import torch

RECENT = 64


class TorchEngine:
    def __init__(self, models: list, weights: Optional[Sequence[float]] = None, ban: Sequence[int] = (), temperature: float = 0.7, min_p: float = 0.05,
                 repetition_penalty: float = 1.15, seed: int = 0, device: str = "cuda", names: Optional[list] = None,
                 call_temperature: Optional[float] = None, call_tokens: Sequence[int] = ()) -> None:
        # ``call_temperature`` (None = off): the temperature while the assistant is inside a tool call, between the two ``call_tokens``
        # (<|tool_call|>, <|end_tool_call|>); 0 = the most likely token there (docs/agents/macparity.md)
        self.call_temperature, self.call_tokens = call_temperature, tuple(int(t) for t in call_tokens)
        self.models = [m.eval() for m in models]
        for m in self.models:
            m.cfg.route_every = 0                           # carried: the state restarts at <|segment|> only
        self.device = device
        w = np.asarray(weights if weights is not None else [1.0] * len(models), dtype=np.float64)
        self.logw = torch.log(torch.tensor(w / w.sum(), device=device, dtype=torch.float32))
        self.members = names or ["seed"] + [f"expert{i}" for i in range(1, len(models))]
        V = int(self.models[0].cfg.vocab_size)
        self.ban = torch.zeros(V, device=device)
        if len(ban):
            self.ban[torch.tensor(list(ban), device=device)] = float("-inf")
        self.temperature, self.min_p, self.rep = float(temperature), float(min_p), float(repetition_penalty)
        self.gen = torch.Generator(device=device)
        self.seed = int(seed)
        self.stats = {"decode_tokens": 0, "decode_seconds": 0.0, "prefill_tokens": 0}
        self.route_log: list = []
        self.reset()

    @classmethod
    def load(cls, seed_dir: str, experts: Sequence[str] = (), weights=None, device: str = "cuda", **kw) -> "TorchEngine":
        from soma_bptt.grow.evalcache import load_model
        models = [load_model(seed_dir, device=device)[0]] + [load_model(e, seed_dir, device)[0] for e in experts]
        return cls(models, weights, device=device, **kw)

    def reseed(self) -> None:
        """A new session's sampler seed: ``seed`` >= 0 is used as it is (a test that must repeat); a negative ``seed`` (the server's
        default since 2026-11-30) draws a fresh one from the system, so a request that failed is a new draw when it is asked again.
        ``seed_used`` goes to the answer's record."""
        self.seed_used = self.seed if self.seed >= 0 else int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF
        self.gen.manual_seed(self.seed_used)

    def reset(self) -> None:
        self.tokens: list = []
        self.dec = [m.init_decode(1, self.device, forced_set=0) for m in self.models]
        self.lp = None                                      # mixture log-probabilities for the next token
        self.reseed()

    @property
    def pos(self) -> int:
        return len(self.tokens)

    @torch.no_grad()
    def _step(self, t: int) -> None:
        x = torch.tensor([t], device=self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            lps = [torch.log_softmax(m.step(x, d).float()[0], -1) for m, d in zip(self.models, self.dec)]
        self.lp = lps[0] if len(lps) == 1 else torch.logsumexp(torch.stack(lps) + self.logw[:, None], 0)
        self.tokens.append(int(t))

    def feed(self, ids: Sequence[int]) -> None:
        for t in ids:
            self._step(int(t))
        self.stats["prefill_tokens"] += len(ids)

    def _pick(self) -> int:
        lm = self.lp + self.ban
        if self.rep != 1.0 and self.tokens:
            rec = torch.tensor(self.tokens[-RECENT:], device=self.device)
            lm = lm.clone()
            lm[rec] = lm[rec] * self.rep
        temp = self.temperature
        if self.call_temperature is not None and len(self.call_tokens) == 2:
            for t in reversed(self.tokens[-2048:]):
                if t == self.call_tokens[1]:
                    break
                if t == self.call_tokens[0]:
                    temp = self.call_temperature
                    break
        if temp <= 0:
            return int(lm.argmax())
        lq = lm / temp
        if self.min_p > 0:
            lq = torch.where(lm >= lm.max() + math.log(self.min_p), lq, torch.full_like(lq, float("-inf")))
        u = torch.rand(lq.shape, generator=self.gen, device=self.device).clamp_min(1e-9)
        return int((lq - torch.log(-torch.log(u))).argmax())

    def generate(self, max_new: int = 512, stop: Sequence[int] = (), turn_start: bool = True) -> Iterator[int]:
        assert self.lp is not None, "feed a prompt first"
        stop = set(int(s) for s in stop)
        for _ in range(max_new):
            t0 = time.perf_counter()
            t = self._pick()
            if t in stop:
                self.stats["decode_tokens"] += 1
                self.stats["decode_seconds"] += time.perf_counter() - t0
                yield t
                return
            self._step(t)
            self.stats["decode_tokens"] += 1
            self.stats["decode_seconds"] += time.perf_counter() - t0
            yield t
