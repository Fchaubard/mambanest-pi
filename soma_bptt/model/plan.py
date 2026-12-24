"""Host-side forward plan: everything the trunk loop needs to know *before* it runs, so the loop
issues GPU kernels without a single device->host synchronisation.

The M0 trunk decided per tick, on the device, whether any row writes to the memory bank
(``bool(do_write.any())``), which rows are at the ring capacity, and how tokens are dispatched to
the expert sets (``bincount(...).tolist()``), i.e. 8 blocks x T/tick ticks x (1-3) syncs per
micro-batch. Every one of those quantities is a deterministic function of the token ids (segment
markers), the per-token set assignment (fixed before the trunk runs) and the config, so this
module computes them once per forward:

* the write schedule (which rows write at which tick end, the recent-window validity mask, ring-cap
  invalidations, entries dead for every row) in numpy from the CPU copy of the tokens,
* the expert dispatch order per tick (tokens sorted by set, counts per set) with one batched
  ``argsort`` on the device and ONE ``.cpu()`` for all counts.

``build_plan`` mirrors the M0 control flow exactly (same tick-quantised writes, same cap rule), so
the forward is unchanged numerically; ``SomaLM.trunk`` consumes it. The decode path
(``RingMemory``) does not use plans.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch


@dataclass
class WriteStep:
    pos: int                                  # token position of the write (= first token NOT summarised)
    Lr: int                                   # length of the recent window fed to the pooling queries
    do_write: torch.Tensor                    # (B,) bool, device
    valid_recent: torch.Tensor                # (B, Lr) bool, device: recent positions >= last write of the row
    kill: Optional[torch.Tensor] = None       # (B, N_before) bool, device: ring-cap invalidation of the oldest live write
    kill_abs: Optional[torch.Tensor] = None   # same, indexed by absolute write step (static layout: nothing is ever dropped)
    drop_front: int = 0                       # leading entries dead for every row after this write (dropped)
    n_entries_after: int = 0                  # entries held by the state after the write (host bookkeeping)


@dataclass
class TickPlan:
    j: int                                    # first token of the tick
    L: int                                    # tokens in the tick
    order: Optional[torch.Tensor] = None      # (B*L,) long, device: tokens sorted by expert set (None: dense E=1)
    counts: Optional[list] = None             # tokens per set in that order (host ints)
    offs: Optional[torch.Tensor] = None       # (E,) int32, device: cumulative counts (grouped-GEMM dispatch, no host ints)
    write: Optional[WriteStep] = None         # the write resolved at the end of this tick, if any
    seq_idx: Optional[torch.Tensor] = None    # (B, L) int32, device: segment id per token (reset_state_at_boundaries), else None
    reset0: Optional[torch.Tensor] = None     # (B,) bool, device: the tick starts at a segment boundary (drop the carried state)


@dataclass
class ForwardPlan:
    ticks: list = field(default_factory=list)
    n_writes: Optional[torch.Tensor] = None   # (B,) long, device: writes performed per row
    max_entries: int = 0                      # upper bound on live entries (for preallocation if ever needed)


def write_schedule(tokens_cpu: np.ndarray, *, mem_tick: int, mem_write_every: int, mem_write_queries: int,
                   mem_slots: int, segment_token: int, memory_write_token: int) -> list:
    """Numpy replica of the M0 write rule. Returns per tick a dict (or None) with host arrays."""
    tokens_cpu = np.asarray(tokens_cpu)
    B, T = tokens_cpu.shape
    tick, we = int(mem_tick), int(mem_write_every)
    keep = max(1, we // tick)
    cap = int(mem_slots) // int(mem_write_queries)
    marker = (tokens_cpu == segment_token) | (tokens_cpu == memory_write_token)
    last_write = np.zeros(B, dtype=np.int64)
    n_valid = np.zeros(B, dtype=np.int64)
    abs_valid: list[np.ndarray] = []                   # every write step ever made, (B,) bool each (static layout indexing)
    dropped = 0                                        # leading entries dead for every row, dropped by the growing layout
    tick_lengths: list[int] = []
    out = []
    n_writes = np.zeros(B, dtype=np.int64)
    max_entries = 0
    for j in range(0, T, tick):
        L = min(tick, T - j)
        p = j + L
        tick_lengths.append(L)
        step = None
        if p < T:                                       # a write at the very end is never read
            m = marker[:, j:j + L]
            if j == 0:
                m = m[:, 1:]
            since = p - last_write
            do = (since >= we) | m.any(axis=1)
            if do.any():
                Lr = int(sum(tick_lengths[-keep:]))
                positions = (p - Lr) + np.arange(Lr, dtype=np.int64)
                valid_recent = positions[None, :] >= last_write[:, None]
                kill = kill_abs = None
                full = do & (n_valid >= cap)
                if full.any() and abs_valid:
                    vm = np.stack(abs_valid, 0)                           # (N_abs, B); dead entries are False
                    oldest = vm.argmax(0)                                 # first live entry per row
                    kill_abs = np.zeros((B, len(abs_valid)), dtype=bool)
                    rows = np.nonzero(full)[0]
                    kill_abs[rows, oldest[rows]] = True
                    for i in range(len(abs_valid)):
                        abs_valid[i] = abs_valid[i] & ~kill_abs[:, i]
                    kill = kill_abs[:, dropped:]                          # growing layout: indices after the drops
                    n_valid = np.where(full, n_valid - 1, n_valid)
                abs_valid.append(do.copy())
                n_valid = n_valid + do.astype(np.int64)
                drop = 0
                while dropped < len(abs_valid) and not abs_valid[dropped].any():
                    dropped += 1
                    drop += 1
                last_write = np.where(do, p, last_write)
                n_writes += do.astype(np.int64)
                max_entries = max(max_entries, len(abs_valid) - dropped)
                step = {"pos": p, "Lr": Lr, "do_write": do, "valid_recent": valid_recent, "kill": kill, "kill_abs": kill_abs,
                        "drop_front": drop, "n_entries_after": len(abs_valid) - dropped}
        out.append(step)
    return out, n_writes, max_entries


def build_plan(tokens_cpu, assign: Optional[torch.Tensor], cfg, device, n_sets: int, carry=None, reset_every: Optional[int] = None) -> ForwardPlan:
    """tokens_cpu: (B, T) int array on the host; assign: (B, T) long on ``device`` or None (dense).
    Long-context training (``docs/LONG_FIX.md``; both only act with ``reset_state_at_boundaries``): ``carry`` (B,) bool: the rows
    whose recurrent state comes in from the caller (the row goes on where its last window ended), so column 0 is a boundary for
    them only when its token is ``<|segment|>``; ``reset_every``: the forced boundary every that many columns instead of
    ``cfg.route_every`` (0 = none: the state restarts at ``<|segment|>`` only)."""
    tokens_cpu = np.asarray(tokens_cpu)
    B, T = tokens_cpu.shape
    tick = int(cfg.mem_tick)
    sched, n_writes, max_entries = write_schedule(
        tokens_cpu, mem_tick=cfg.mem_tick, mem_write_every=cfg.mem_write_every, mem_write_queries=cfg.mem_write_queries,
        mem_slots=cfg.mem_slots, segment_token=cfg.segment_token, memory_write_token=cfg.memory_write_token)
    # ── batch the small host arrays into few uploads ──────────────────────────────────
    writes = [s for s in sched if s is not None]
    if writes:
        Lr_max = max(s["Lr"] for s in writes)
        do_all = np.stack([s["do_write"] for s in writes], 0)                                   # (W, B)
        vr_all = np.zeros((len(writes), B, Lr_max), dtype=bool)
        for i, s in enumerate(writes):
            vr_all[i, :, :s["Lr"]] = s["valid_recent"]
        do_dev = torch.from_numpy(do_all).to(device, non_blocking=True)
        vr_dev = torch.from_numpy(vr_all).to(device, non_blocking=True)
    # ── expert dispatch orders (device, one sync for all counts) ──────────────────────
    orders: list = [None] * len(sched)
    counts: list = [None] * len(sched)
    offs: list = [None] * len(sched)
    if assign is not None and n_sets > 1:
        n_full = T // tick
        if n_full:
            at = assign[:, :n_full * tick].reshape(B, n_full, tick).transpose(0, 1).reshape(n_full, B * tick)
            order_full = at.argsort(dim=1, stable=True)
            cnt = torch.zeros(n_full, n_sets, dtype=torch.long, device=assign.device)
            cnt.scatter_add_(1, at, torch.ones_like(at))
            offs_full = cnt.cumsum(1).to(torch.int32)
            cnt_host = cnt.cpu().tolist()
            for k in range(n_full):
                orders[k] = order_full[k]
                counts[k] = cnt_host[k]
                offs[k] = offs_full[k]
        if T % tick:
            a = assign[:, n_full * tick:].reshape(-1)
            orders[n_full] = a.argsort(stable=True)
            c = torch.bincount(a, minlength=n_sets)
            counts[n_full] = c.cpu().tolist()
            offs[n_full] = c.cumsum(0).to(torch.int32)
    # ── segment ids per token (the recurrent state restarts at every boundary) ─────────
    seq_dev = bnd_dev = None
    if getattr(cfg, "reset_state_at_boundaries", False):
        boundary = tokens_cpu == int(cfg.segment_token)
        col0 = boundary[:, 0].copy()
        every = int(cfg.route_every or 0) if reset_every is None else int(reset_every)
        if every > 0:
            boundary[:, ::every] = True
        boundary[:, 0] = True if carry is None else (col0 | ~np.asarray(carry, dtype=bool))
        seq_dev = torch.from_numpy(np.cumsum(boundary, axis=1).astype(np.int32) - 1).to(device, non_blocking=True)
        bnd_dev = torch.from_numpy(boundary).to(device, non_blocking=True)
    # ── assemble ───────────────────────────────────────────────────────────────────────
    ticks = []
    wi = 0
    for k, j in enumerate(range(0, T, tick)):
        L = min(tick, T - j)
        step = None
        s = sched[k]
        if s is not None:
            kill = None if s["kill"] is None else torch.from_numpy(s["kill"]).to(device, non_blocking=True)
            kill_abs = None if s["kill_abs"] is None else torch.from_numpy(s["kill_abs"]).to(device, non_blocking=True)
            step = WriteStep(pos=s["pos"], Lr=s["Lr"], do_write=do_dev[wi], valid_recent=vr_dev[wi, :, :s["Lr"]],
                             kill=kill, kill_abs=kill_abs, drop_front=s["drop_front"], n_entries_after=s["n_entries_after"])
            wi += 1
        ticks.append(TickPlan(j=j, L=L, order=orders[k], counts=counts[k], offs=offs[k], write=step,
                              seq_idx=None if seq_dev is None else seq_dev[:, j:j + L].contiguous(),
                              reset0=None if bnd_dev is None else bnd_dev[:, j].contiguous()))
    return ForwardPlan(ticks=ticks, n_writes=torch.from_numpy(n_writes).to(device, non_blocking=True), max_entries=max_entries)
