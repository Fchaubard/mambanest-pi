"""Shared memory bank (spec 4.3): ``mem_slots`` x ``mem_dim`` ring buffer of within-session working memory.

Write: every ``mem_write_every`` tokens and at every segment boundary, ``mem_write_queries`` (8)
learned queries attend over the last <= 512 final-block trunk states and produce 8 slot vectors,
written into the ring (oldest overwritten). Read: cross-attention from the residual stream to the
bank in the read blocks; each read block has its own K/V projections of the slots, computed ONCE
per write (content-only, so they never change afterwards). Slot age enters as ONE scalar feature on
the key (``a_h(x) * log1p(age)``), not as a position embedding. Everything is differentiable, so the
loss of a later segment backpropagates into writes made in earlier segments (BPTT through handoff).

Two state containers share the same math:
* ``MemoryState``  training: *tensorised* K/V per read block (B, N*Q, DM), a validity mask
  (B, N*Q) and the write positions (N*Q,) shared by all rows, updated functionally (``torch.cat``)
  at every write, so a read is one attention call with no per-entry Python work. The ring cap
  (``mem_slots / 8`` live writes per row) invalidates the row's oldest live write; the trunk passes
  that decision in from the host-side plan (``plan.py``), the legacy path computes it on the device.
* ``RingMemory``   decode: fixed (B, S, DM) buffers with a write pointer (no autograd, in place).
Writes are resolved at the end of each ``mem_tick`` window (a segment boundary inside a tick triggers
the write at that tick's end), reads inside a tick see the bank as of the tick start -> causal.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MemoryState:
    K: dict = field(default_factory=dict)         # read block -> (B, N*Q, DM) (growing) or (B, CAP, DM) (static layout)
    V: dict = field(default_factory=dict)
    valid: Optional[torch.Tensor] = None          # (B, N*Q | CAP) bool
    wpos: Optional[torch.Tensor] = None           # (N*Q | CAP,) long: write position of every slot (same for all rows)
    n_entries: int = 0                            # entries written (static layout: slots [n*Q:(n+1)*Q] hold entry n)
    last_write: Optional[torch.Tensor] = None     # (B,) long
    n_valid: Optional[torch.Tensor] = None        # (B,) long live writes per row
    capacity: int = 0                             # static layout: slots preallocated (0 = growing layout)

    @property
    def n_slots(self) -> int:
        return 0 if self.valid is None else int(self.valid.shape[1])

    @property
    def is_empty(self) -> bool:
        return self.n_entries == 0

    def detach(self) -> "MemoryState":
        return MemoryState({b: k.detach() for b, k in self.K.items()}, {b: v.detach() for b, v in self.V.items()},
                           self.valid, self.wpos, self.n_entries, self.last_write, self.n_valid, self.capacity)


def _age_feature(age_in_writes: torch.Tensor) -> torch.Tensor:
    return torch.log1p(age_in_writes.clamp(min=0).float())


def age_features(write_pos: torch.Tensor, L: int, pos0: int, write_every: int) -> torch.Tensor:
    """write_pos (Bw, N) long (Bw = B or 1) -> (Bw, 1, L, 1+N) float: 0 for the null slot, log1p(age) otherwise."""
    Bw, N = write_pos.shape
    t = pos0 + torch.arange(L, device=write_pos.device).view(1, L, 1)                      # (1, L, 1)
    age = (t - write_pos.view(Bw, 1, N)).float() / float(write_every)                      # (Bw, L, N)
    return torch.cat([torch.zeros(Bw, L, 1, device=write_pos.device), _age_feature(age)], dim=2).unsqueeze(1)


class MemoryRead(nn.Module):
    """Cross-attention from the residual stream (d_model) to the slots (mem_dim)."""

    def __init__(self, d_model: int, mem_dim: int, n_heads: int, init_std: float = 0.02, out_scale: float = 1.0) -> None:
        super().__init__()
        self.mem_dim, self.n_heads, self.head_dim = mem_dim, n_heads, mem_dim // n_heads
        self.q = nn.Linear(d_model, mem_dim, bias=False)
        self.k = nn.Linear(mem_dim, mem_dim, bias=False)
        self.v = nn.Linear(mem_dim, mem_dim, bias=False)
        self.o = nn.Linear(mem_dim, d_model, bias=False)
        self.age = nn.Linear(d_model, n_heads, bias=True)         # per-head scalar weight on the age feature
        self.null_k = nn.Parameter(torch.zeros(mem_dim))          # always-present sink slot (empty bank -> defined output)
        self.null_v = nn.Parameter(torch.zeros(mem_dim))
        for lin in (self.q, self.k, self.v):
            nn.init.normal_(lin.weight, std=init_std)
        nn.init.normal_(self.o.weight, std=init_std * out_scale)
        nn.init.zeros_(self.age.weight)
        nn.init.zeros_(self.age.bias)

    def project_kv(self, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k(slots), self.v(slots)

    def attend(self, x: torch.Tensor, K: Optional[torch.Tensor], V: Optional[torch.Tensor],
               valid: Optional[torch.Tensor], feat: Optional[torch.Tensor]) -> torch.Tensor:
        """x (B, L, d); K/V (B, N, DM) or None; valid (B, N) bool; feat (B or 1, 1, L, 1+N) age features."""
        B, L, _ = x.shape
        H, hd = self.n_heads, self.head_dim
        q = self.q(x).view(B, L, H, hd).transpose(1, 2)                                   # (B, H, L, hd)
        a = self.age(x).transpose(1, 2).unsqueeze(-1)                                     # (B, H, L, 1)
        kd = q.dtype if K is None else K.dtype
        nk = self.null_k.to(kd).view(1, 1, H, hd).transpose(1, 2).expand(B, H, 1, hd)
        nv = self.null_v.to(kd).view(1, 1, H, hd).transpose(1, 2).expand(B, H, 1, hd)
        if K is None or K.shape[1] == 0:
            Kh, Vh = nk, nv
            mask = torch.ones(B, 1, dtype=torch.bool, device=x.device)
            feat = torch.zeros(1, 1, L, 1, device=x.device, dtype=q.dtype)
        else:
            N = K.shape[1]
            Kh = torch.cat([nk, K.view(B, N, H, hd).transpose(1, 2)], dim=2)             # (B, H, 1+N, hd)
            Vh = torch.cat([nv, V.view(B, N, H, hd).transpose(1, 2)], dim=2)
            mask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=x.device), valid], dim=1)   # (B, 1+N)
        q = q.to(Kh.dtype)
        scores = torch.matmul(q, Kh.transpose(-1, -2)) / math.sqrt(hd) + a.to(Kh.dtype) * feat.to(Kh.dtype)   # (B, H, L, 1+N)
        scores = scores.masked_fill(~mask.view(B, 1, 1, -1), float("-inf"))
        attn = torch.softmax(scores if scores.dtype == torch.float64 else scores.float(), dim=-1).to(q.dtype)
        out = torch.matmul(attn, Vh).transpose(1, 2).reshape(B, L, self.mem_dim)
        return self.o(out)


class MemoryBank(nn.Module):
    def __init__(self, d_model: int, mem_slots: int, mem_dim: int, mem_heads: int, n_queries: int,
                 write_every: int, read_blocks: list[int], init_std: float = 0.02, out_scale: float = 1.0) -> None:
        super().__init__()
        self.d_model, self.mem_slots, self.mem_dim = d_model, mem_slots, mem_dim
        self.n_queries, self.write_every = n_queries, write_every
        self.cap_writes = mem_slots // n_queries
        self.read_blocks = list(read_blocks)
        self.write_q = nn.Parameter(torch.randn(n_queries, mem_dim) * init_std)
        self.write_norm = nn.Parameter(torch.ones(d_model))      # RMSNorm gain on the write input (the raw residual
        self.write_norm_eps = 1e-5                                # stream is unbounded; un-normalized writes fed back
        self.write_k = nn.Linear(d_model, mem_dim, bias=False)   # through the reads and grew the stream geometrically)
        self.write_v = nn.Linear(d_model, mem_dim, bias=False)
        nn.init.normal_(self.write_k.weight, std=init_std)
        nn.init.normal_(self.write_v.weight, std=init_std)
        self.readers = nn.ModuleDict({str(b): MemoryRead(d_model, mem_dim, mem_heads, init_std, out_scale) for b in read_blocks})

    # ── write ──────────────────────────────────────────────────────────────────────────
    def pool(self, h_recent: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """8 learned queries attend over the recent final-block states. h_recent (B, Lr, d), valid (B, Lr)."""
        hf = h_recent if h_recent.dtype == torch.float64 else h_recent.float()
        h_recent = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + self.write_norm_eps)).to(h_recent.dtype) * self.write_norm
        K = self.write_k(h_recent)                                                      # (B, Lr, DM)
        V = self.write_v(h_recent)
        scores = torch.einsum("qm,blm->bql", self.write_q.to(K.dtype), K) / math.sqrt(self.mem_dim)
        scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
        attn = torch.softmax(scores if scores.dtype == torch.float64 else scores.float(), dim=-1).to(K.dtype)
        return torch.einsum("bql,blm->bqm", attn, V)                                     # (B, Q, DM)

    def empty_state(self, batch: int, device, capacity: int = 0, dtype=torch.float32) -> MemoryState:
        """``capacity`` > 0: the static layout, K/V preallocated as (B, capacity*Q, DM) zeros in ``dtype`` (the dtype
        ``project_kv`` produces, bf16 under autocast) so every tick's read has the same shapes (CUDA graphs)."""
        lw = torch.zeros(batch, dtype=torch.long, device=device)
        nv = torch.zeros(batch, dtype=torch.long, device=device)
        if capacity <= 0:
            return MemoryState({}, {}, None, None, 0, lw, nv)
        S = capacity * self.n_queries
        K = {b: torch.zeros(batch, S, self.mem_dim, device=device, dtype=dtype) for b in self.read_blocks}
        V = {b: torch.zeros(batch, S, self.mem_dim, device=device, dtype=dtype) for b in self.read_blocks}
        valid = torch.zeros(batch, S, dtype=torch.bool, device=device)
        wpos = torch.zeros(S, dtype=torch.long, device=device)
        return MemoryState(K, V, valid, wpos, 0, lw, nv, capacity)

    def write(self, state: MemoryState, h_recent: torch.Tensor, valid: torch.Tensor, pos: int,
              do_write: torch.Tensor, kill: Optional[torch.Tensor] = None, drop_front: int = 0,
              auto_cap: bool = True) -> MemoryState:
        """Append one write entry (Q slots) at token position ``pos`` for the rows with ``do_write``;
        the other rows get invalid slots (one shared slot axis for the batch).
        ``kill`` (B, N_entries) bool: entries to invalidate first (ring cap; from the plan).
        ``drop_front``: entries dead for every row to drop after the write (from the plan).
        ``auto_cap``: legacy device-side cap handling (syncs; used when no plan is given)."""
        if auto_cap and kill is None and not bool(do_write.any()):
            return state
        slots = self.pool(h_recent, valid)                                            # (B, Q, DM)
        B, Q, _ = slots.shape
        n_valid = state.n_valid
        valid_all = state.valid
        if state.capacity:
            assert not auto_cap, "the static layout takes its cap decisions from the plan"
            n = state.n_entries
            assert n < state.capacity, f"memory capacity {state.capacity} writes exceeded"
            if kill is not None:                                                      # (B, n) entries to invalidate
                km = torch.zeros_like(valid_all)
                km[:, :n * Q] = kill.unsqueeze(-1).expand(B, n, Q).reshape(B, n * Q)
                valid_all = valid_all & ~km
                n_valid = n_valid - kill.any(1).long()
            idx = torch.arange(n * Q, (n + 1) * Q, device=slots.device)
            K, V = {}, {}
            for b in self.read_blocks:
                k_new, v_new = self.readers[str(b)].project_kv(slots)
                K[b] = state.K[b].index_copy(1, idx, k_new.to(state.K[b].dtype))
                V[b] = state.V[b].index_copy(1, idx, v_new.to(state.V[b].dtype))
            valid_all = valid_all.index_copy(1, idx, do_write.unsqueeze(1).expand(B, Q))
            wpos = state.wpos.index_copy(0, idx, torch.full((Q,), int(pos), dtype=torch.long, device=slots.device))
            last_write = torch.where(do_write, torch.full_like(state.last_write, int(pos)), state.last_write)
            return MemoryState(K, V, valid_all, wpos, n + 1, last_write, n_valid + do_write.long(), state.capacity)
        if auto_cap and state.n_entries:
            full = do_write & (n_valid >= self.cap_writes)
            if bool(full.any()):
                vm = valid_all.view(B, state.n_entries, Q)[:, :, 0]                   # (B, N)
                oldest = vm.float().argmax(1)                                          # first live entry per row
                kill = torch.zeros(B, state.n_entries, dtype=torch.bool, device=slots.device)
                rows = torch.nonzero(full, as_tuple=True)[0]
                kill[rows, oldest[rows]] = True
        if kill is not None and state.n_entries:
            km = kill.unsqueeze(-1).expand(B, state.n_entries, Q).reshape(B, state.n_entries * Q)
            valid_all = valid_all & ~km
            n_valid = n_valid - kill.any(1).long()
        new_valid = do_write.unsqueeze(1).expand(B, Q)
        new_wpos = torch.full((Q,), int(pos), dtype=torch.long, device=slots.device)
        K, V = {}, {}
        for b in self.read_blocks:
            k_new, v_new = self.readers[str(b)].project_kv(slots)
            if state.n_entries:
                K[b] = torch.cat([state.K[b], k_new], dim=1)
                V[b] = torch.cat([state.V[b], v_new], dim=1)
            else:
                K[b], V[b] = k_new, v_new
        if state.n_entries:
            valid_all = torch.cat([valid_all, new_valid], dim=1)
            wpos = torch.cat([state.wpos, new_wpos])
        else:
            valid_all, wpos = new_valid, new_wpos
        n_entries = state.n_entries + 1
        n_valid = n_valid + do_write.long()
        if auto_cap:                                                                  # legacy: find dead-front entries on the device
            drop_front = 0
            vm = valid_all.view(B, n_entries, Q)[:, :, 0].any(0).tolist()
            while drop_front < n_entries and not vm[drop_front]:
                drop_front += 1
        if drop_front:
            s = drop_front * Q
            K = {b: k[:, s:] for b, k in K.items()}
            V = {b: v[:, s:] for b, v in V.items()}
            valid_all, wpos, n_entries = valid_all[:, s:], wpos[s:], n_entries - drop_front
        last_write = torch.where(do_write, torch.full_like(state.last_write, int(pos)), state.last_write)
        return MemoryState(K, V, valid_all, wpos, n_entries, last_write, n_valid)

    # ── read ───────────────────────────────────────────────────────────────────────────
    def feat_for(self, state: MemoryState, L: int, pos0: int) -> Optional[torch.Tensor]:
        """Age features of the current slots for a tick of ``L`` tokens starting at ``pos0`` (shared by all read blocks)."""
        if not state.n_entries and not state.capacity:
            return None
        return age_features(state.wpos.unsqueeze(0), L, pos0, self.write_every)        # (1, 1, L, 1+N*Q | 1+CAP)

    def read(self, block: int, state: MemoryState, x: torch.Tensor, pos0: int, feat: Optional[torch.Tensor] = None) -> torch.Tensor:
        reader = self.readers[str(block)]
        if not state.n_entries and not state.capacity:
            return reader.attend(x, None, None, None, None)
        if feat is None:
            feat = self.feat_for(state, x.shape[1], pos0)
        if feat is None:                                                               # static layout with no write yet: null slot only
            return reader.attend(x, None, None, None, None)
        return reader.attend(x, state.K[block], state.V[block], state.valid, feat)

    # ── fixed ring (decode) ────────────────────────────────────────────────────────────
    def ring_state(self, batch: int, device, dtype=torch.float32) -> "RingMemory":
        return RingMemory(self, batch, device, dtype)


class RingMemory:
    """Fixed-size ring with a write pointer; same read/write math as MemoryState (no autograd)."""

    def __init__(self, bank: MemoryBank, batch: int, device, dtype=torch.float32) -> None:
        self.bank = bank
        S, DM, Q = bank.mem_slots, bank.mem_dim, bank.n_queries
        self.slots = torch.zeros(batch, S, DM, device=device, dtype=dtype)
        self.written_at = torch.full((batch, S), -1, dtype=torch.long, device=device)
        self.kv = {b: (torch.zeros(batch, S, DM, device=device, dtype=dtype), torch.zeros(batch, S, DM, device=device, dtype=dtype))
                   for b in bank.read_blocks}
        self.ptr = torch.zeros(batch, dtype=torch.long, device=device)
        self.last_write = torch.zeros(batch, dtype=torch.long, device=device)
        self.n_writes = torch.zeros(batch, dtype=torch.long, device=device)

    @torch.no_grad()
    def write(self, h_recent: torch.Tensor, valid: torch.Tensor, pos: int, do_write: torch.Tensor) -> None:
        if not bool(do_write.any()):
            return
        slots = self.bank.pool(h_recent, valid)                                    # (B, Q, DM)
        B, Q, _ = slots.shape
        S = self.bank.mem_slots
        idx = (self.ptr.unsqueeze(1) + torch.arange(Q, device=slots.device).unsqueeze(0)) % S   # (B, Q)
        rows = torch.nonzero(do_write, as_tuple=True)[0]
        for b in rows.tolist():
            self.slots[b, idx[b]] = slots[b].to(dtype=self.slots.dtype)   # storage dtype (BF16 autocast source, FP32 ring)
            self.written_at[b, idx[b]] = pos
            for blk in self.bank.read_blocks:
                K, V = self.bank.readers[str(blk)].project_kv(slots[b:b + 1])
                self.kv[blk][0][b, idx[b]] = K[0].to(dtype=self.kv[blk][0].dtype)
                self.kv[blk][1][b, idx[b]] = V[0].to(dtype=self.kv[blk][1].dtype)
        self.ptr = torch.where(do_write, (self.ptr + Q) % S, self.ptr)
        self.last_write = torch.where(do_write, torch.full_like(self.last_write, int(pos)), self.last_write)
        self.n_writes = self.n_writes + do_write.long()

    @torch.no_grad()
    def read(self, block: int, x: torch.Tensor, pos0: int) -> torch.Tensor:
        valid = self.written_at >= 0
        if not bool(valid.any()):
            return self.bank.readers[str(block)].attend(x, None, None, None, None)
        K, V = self.kv[block]
        feat = age_features(self.written_at.clamp(min=0), x.shape[1], pos0, self.bank.write_every)   # (B, 1, L, 1+S)
        return self.bank.readers[str(block)].attend(x, K, V, valid, feat)
