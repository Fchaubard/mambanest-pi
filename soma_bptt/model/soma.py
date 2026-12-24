"""SomaLM (spec section 4):

    tokens -> tied embedding (o200k x d, no positional encoding)
      -> n_blocks x Block:  x += Mixer(norm(x))                   Mamba-2 | LSTM        (resident)
                            x += FFN_e(norm(x))                   expert set e per segment, top-1 (paged)
                            (read blocks) x += MemRead(norm(x), M) cross-attention over the memory bank
      -> final norm -> tied head

The trunk runs the sequence in windows of ``mem_tick`` tokens so memory writes (every 512 tokens and
at segment boundaries) are visible to the reads of later windows; recurrent state is carried across
windows exactly, so the forward is one autograd graph (BPTT through every handoff).

Throughput structure (M1): the write schedule, the ring-cap bookkeeping and the expert dispatch
order are computed once per forward on the host (``plan.py``), the memory state is tensorised
(``memory.py``), the age features are computed once per tick, and every block call can be
activation-checkpointed (``act_ckpt``) so a 524k-token batch fits one GPU as a single micro-batch.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import SomaConfig
from .experts import ExpertFFN
from .lstm_mixer import LSTMMixer
from .mamba2 import Mamba2Mixer
from .memory import MemoryBank, MemoryState, RingMemory
from .plan import ForwardPlan, build_plan
from .router import SegmentRouter, route_segments
from .segments import SegmentTable, build_segments


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x if x.dtype == torch.float64 else x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


@dataclass
class SomaOutput:
    hidden: torch.Tensor          # (B, T, d) after the final norm
    route_logits: torch.Tensor    # (B, S, E)
    probs: torch.Tensor           # (B, S, E)
    sel: torch.Tensor             # (B, S) chosen set per segment
    assign: torch.Tensor          # (B, T)
    scale: torch.Tensor           # (B, T)
    seg: SegmentTable
    n_writes: torch.Tensor        # (B,) memory writes performed
    states: Optional[list] = None  # with ``want_states``: per block the recurrent state after the last token, as flat tensors (attached)


class Block(nn.Module):
    def __init__(self, cfg: SomaConfig, idx: int, out_scale: float) -> None:
        super().__init__()
        self.idx = idx                      # 1-based
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.kind = cfg.layer_kinds()[idx - 1]
        if self.kind == "mamba2":
            self.mixer = Mamba2Mixer(cfg.d_model, cfg.d_state, cfg.headdim, cfg.expand, cfg.d_conv, cfg.chunk_size,
                                     cfg.norm_eps, cfg.init_std, out_scale)
        elif self.kind == "swa":
            from .swa import SWAMixer
            self.mixer = SWAMixer(cfg.d_model, cfg.swa_window, cfg.swa_kv_heads, cfg.swa_head_dim, cfg.init_std, out_scale)
        elif self.kind == "gdn":
            from .gdn import GDNMixer
            self.mixer = GDNMixer(cfg.d_model, cfg.gdn_head_dim, cfg.d_conv, cfg.init_std, out_scale)
        else:
            self.mixer = LSTMMixer(cfg.d_model, cfg.init_std, out_scale)
        self.has_ffn = bool(cfg.block_ffn)
        if self.has_ffn:
            self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
            self.ffn = ExpertFFN(cfg.n_sets, cfg.d_model, cfg.ffn_hidden, cfg.init_std, out_scale)
        self.read_block = idx in cfg.mem_read_blocks
        if self.read_block:
            self.norm3 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.act_ckpt_core = False          # checkpoint inside core_flat (set with the per-block graphs)
        self._core_fn = None                # compiled core_flat (SomaLM.compile_cores)

    def forward(self, h, state, assign, scale, mem: MemoryState, bank: MemoryBank, pos0: int,
                order: Optional[torch.Tensor] = None, counts: Optional[list] = None, feat: Optional[torch.Tensor] = None,
                offs: Optional[torch.Tensor] = None, seq_idx: Optional[torch.Tensor] = None, reset0: Optional[torch.Tensor] = None):
        h, state = self.core(h, state, assign, scale, order, counts, offs, seq_idx, reset0)
        if self.read_block:
            h = h + bank.read(self.idx, mem, self.norm3(h), pos0, feat)
        return h, state

    def core(self, h, state, assign, scale, order=None, counts=None, offs=None, seq_idx=None, reset0=None):
        """Mixer + expert FFN with residuals: everything in the block except the memory read. Its inputs are small
        per-tick tensors (h, the recurrent state), so this is what gets a CUDA graph (``SomaLM.compile_cores``).
        ``seq_idx`` / ``reset0`` (reset_state_at_boundaries): the mixer restarts its state at segment boundaries."""
        if seq_idx is None and reset0 is None:
            m, state = self.mixer(self.norm1(h), state)
        elif getattr(self.mixer, "supports_seq_idx", True):
            m, state = self.mixer(self.norm1(h), state, seq_idx=seq_idx, reset0=reset0)
        else:
            m, state = self._run_with_resets(self.norm1(h), state, seq_idx, reset0)
        h = h + m
        if self.has_ffn:
            h = h + self.ffn(self.norm2(h), assign, scale, order, counts, offs)
        return h, state

    def _run_with_resets(self, x, state, seq_idx, reset0):
        """Boundary resets for mixers without native ``seq_idx`` support (LSTM, Gated DeltaNet): split the tick at the union of
        the rows' boundary positions and drop the carried state for the rows that start a segment at each piece's start.
        Exact, and cheap because ticks rarely hold more than one boundary."""
        B, L, _ = x.shape
        if seq_idx is None:
            return self.mixer(x, state, reset0=reset0)
        change = torch.zeros(L, dtype=torch.bool, device=x.device)
        change[1:] = (seq_idx[:, 1:] != seq_idx[:, :-1]).any(0)
        cuts = [0] + torch.nonzero(change).flatten().tolist() + [L]
        outs = []
        for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
            if i == 0:
                r0 = reset0
            else:
                r0 = seq_idx[:, a] != seq_idx[:, a - 1]
            y, state = self.mixer(x[:, a:b], state, reset0=r0)
            outs.append(y)
        return torch.cat(outs, dim=1), state

    def core_flat(self, h, conv, ssm, assign, scale, order=None, offs=None, seq_idx=None, reset0=None):
        """``core`` with the recurrent state as flat tensors (the compiled/graphed entry point)."""
        st = self.mixer.unflatten(conv, ssm)
        if self.act_ckpt_core and torch.is_grad_enabled():
            h, st = checkpoint(self.core, h, st, assign, scale, order, None, offs, seq_idx, reset0, use_reentrant=False, preserve_rng_state=False)
        else:
            h, st = self.core(h, st, assign, scale, order, None, offs, seq_idx, reset0)
        a, b = self.mixer.flatten(st)
        return h, a, b

    def read_residual(self, h, bank: MemoryBank, K, V, valid, feat):
        """The memory read as a function of flat tensors (checkpointed eagerly: the attention probabilities are not saved)."""
        mem = MemoryState({self.idx: K}, {self.idx: V}, valid, None, 1, None, None, 1)
        return bank.read(self.idx, mem, self.norm3(h), 0, feat)

    @torch.no_grad()
    def step(self, h, state, set_idx: torch.Tensor, ring: RingMemory, pos: int, scale: Optional[torch.Tensor] = None):
        m, state = self.mixer.step(self.norm1(h), state)
        h = h + m
        if not self.has_ffn:
            if self.read_block:
                h = h + ring.read(self.idx, self.norm3(h).unsqueeze(1), pos).squeeze(1)
            return h, state
        x2 = self.norm2(h)
        if int(set_idx.min()) == int(set_idx.max()):
            out = self.ffn.step(x2, int(set_idx[0]))
        else:
            out = torch.zeros_like(x2)
            for e in set_idx.unique().tolist():
                rows = set_idx == e
                out[rows] = self.ffn.step(x2[rows], e)
        if scale is not None:
            out = out * scale.unsqueeze(1).to(out.dtype)
        h = h + out
        if self.read_block:
            h = h + ring.read(self.idx, self.norm3(h).unsqueeze(1), pos).squeeze(1)
        return h, state


class SomaLM(nn.Module):
    def __init__(self, cfg: SomaConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.embed.weight, std=cfg.init_std)
        out_scale = 1.0 / (2.0 * cfg.n_blocks) ** 0.5
        self.blocks = nn.ModuleList([Block(cfg, i + 1, out_scale) for i in range(cfg.n_blocks)])
        self.bank = MemoryBank(cfg.d_model, cfg.mem_slots, cfg.mem_dim, cfg.mem_heads, cfg.mem_write_queries,
                               cfg.mem_write_every, cfg.mem_read_blocks, cfg.init_std, out_scale)
        self.router = SegmentRouter(cfg.d_model, cfg.n_sets, cfg.route_dim, cfg.route_window, cfg.init_std)
        self.norm_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        if not cfg.tie_head:
            self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            nn.init.normal_(self.head.weight, std=cfg.init_std)
        self.act_ckpt = False            # activation checkpointing per (tick, block) call (trainer flag)
        self.ce_impl = "auto"            # head cross-entropy implementation (model/ce.py)
        self.fp8 = False                 # --fp8 1: the weight matmuls on FP8 operands (model/fp8.py); set with set_fp8
        self.static_mem = False          # preallocated memory slots (one shape for every tick: CUDA graphs)
        self._tick_fn = None             # torch.compile'd tick stack (set by compile_ticks)
        self.graph_cores = False         # per-block graphed cores + eager checkpointed reads (set by compile_cores)
        self.timer = None                # train/phase_timer.PhaseTimer: wall-clock per phase of the forward (--time_phases)

    # ── the tick stack as one function (what torch.compile captures) ───────────────────
    def _tick_stack(self, h, convs: list, ssms: list, assign, scale, Ks: list, Vs: list, valid, feat, pos0: int,
                    order=None, counts=None, offs=None, seq_idx=None, reset0=None):
        """All blocks over one tick. Recurrent states and memory K/V come in as flat tensor lists (static shapes)."""
        from .mamba2 import Mamba2State
        from .lstm_mixer import LSTMState
        cfg = self.cfg
        mem = MemoryState({b: K for b, K in zip(self.bank.read_blocks, Ks)}, {b: V for b, V in zip(self.bank.read_blocks, Vs)},
                          valid, None, 1 if valid is not None else 0, None, None, 1 if valid is not None else 0)
        new_convs, new_ssms = [], []
        ckpt = self.act_ckpt and torch.is_grad_enabled()
        for i, blk in enumerate(self.blocks):
            st = None if convs[i] is None else blk.mixer.unflatten(convs[i], ssms[i])
            if ckpt:
                h, st = checkpoint(blk, h, st, assign, scale, mem, self.bank, pos0, order, counts, feat, offs, seq_idx, reset0,
                                   use_reentrant=False, preserve_rng_state=False)
            else:
                h, st = blk(h, st, assign, scale, mem, self.bank, pos0, order, counts, feat, offs, seq_idx, reset0)
            a, b = blk.mixer.flatten(st)
            new_convs.append(a)
            new_ssms.append(b)
        return h, new_convs, new_ssms

    def compile_ticks(self, mode: str = "default", dynamic: bool = False) -> None:
        """torch.compile the tick stack (requires static_mem for one shape per tick; reduce-overhead = CUDA graphs)."""
        self.static_mem = True
        self._tick_fn = torch.compile(self._tick_stack, mode=mode, dynamic=dynamic)

    def compile_cores(self, mode: str = "reduce-overhead", dynamic: bool = False) -> None:
        """Per-block CUDA graphs of the mixer + FFN core (small static inputs: h and the recurrent state); the memory
        reads stay eager (their K/V inputs are large and change at every write, which whole-tick graphs would copy
        into graph pools 64 times per forward). The read is checkpointed so its attention probabilities are not saved."""
        self.static_mem = True
        self.graph_cores = True
        for blk in self.blocks:
            blk.act_ckpt_core = self.act_ckpt
            blk._core_fn = torch.compile(blk.core_flat, mode=mode, dynamic=dynamic)

    # ── parameter groups ───────────────────────────────────────────────────────────────
    def head_weight(self) -> torch.Tensor:
        return self.embed.weight if self.cfg.tie_head else self.head.weight

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden @ self.head_weight().t()

    def num_params(self, include_sets: bool = True) -> int:
        n = 0
        for name, p in self.named_parameters():
            if not include_sets and ".ffn." in name:
                continue
            n += p.numel()
        return n

    # ── forward ────────────────────────────────────────────────────────────────────────
    def segments(self, tokens: torch.Tensor) -> SegmentTable:
        return build_segments(tokens, self.cfg.segment_token, self.cfg.route_every,
                              extra_marker_tokens=(self.cfg.memory_write_token,))

    def forward(self, tokens: torch.Tensor, gate_temp: float = 1.0, sample: bool = False,
                forced_set: Optional[int] = None, tokens_cpu=None, sel_override: Optional[torch.Tensor] = None,
                init_states: Optional[list] = None, carry=None, reset_every: Optional[int] = None, want_states: bool = False) -> SomaOutput:
        """``tokens_cpu``: the same ids on the host (numpy), saves a device sync; ``sel_override`` (B, S) long:
        external per-segment set choice (cluster labels), scale 1; the router still produces its logits.
        Long-context training: ``init_states`` = the ``states`` of the row's previous window (detached by the caller: the
        gradient is cut there), ``carry`` (B,) bool numpy = the rows that keep it (the others start cold), ``reset_every`` =
        the forced restart (see ``plan.build_plan``), ``want_states`` = return the final states."""
        cfg = self.cfg
        E = cfg.n_sets
        B, T = tokens.shape
        emb = self.embed(tokens)
        seg = self.segments(tokens)
        S = seg.max_segments
        dev = tokens.device
        if E == 1 or (forced_set is not None and sel_override is None):
            e = 0 if E == 1 else int(forced_set)
            route_logits = torch.zeros(B, S, E, device=dev)
            probs = torch.zeros(B, S, E, device=dev)
            probs[..., e] = 1.0
            sel = torch.full((B, S), e, dtype=torch.long, device=dev)
            assign = torch.full((B, T), e, dtype=torch.long, device=dev)
            scale = torch.ones(B, T, device=dev)
        else:
            route_logits = self.router(emb.detach(), seg)
            if sel_override is not None:
                probs = torch.softmax(route_logits.float(), dim=-1)
                sel = sel_override
                assign = torch.gather(sel, 1, seg.seg_id)
                scale = torch.ones(B, T, device=dev)
            else:
                assign, scale, probs, sel = route_segments(route_logits, seg, gate_temp, sample, forced_set)
        plan = build_plan(tokens_cpu if tokens_cpu is not None else tokens.detach().cpu().numpy(),
                          assign if E > 1 else None, cfg, dev, E, carry=carry if init_states is not None else None, reset_every=reset_every)
        timer = self.timer
        if timer is not None:
            timer.mark("embed_plan")
        states = None
        if init_states is not None or want_states:
            h, n_writes, states = self.trunk(emb, assign, scale, seg, plan, init_states=init_states, want_states=True)
        else:
            h, n_writes = self.trunk(emb, assign, scale, seg, plan)
        hidden = self.norm_f(h)
        if timer is not None:
            timer.mark("norm_f")
        return SomaOutput(hidden, route_logits, probs, sel, assign, scale, seg, n_writes, states if want_states else None)

    def trunk(self, emb: torch.Tensor, assign: torch.Tensor, scale: torch.Tensor, seg: SegmentTable,
              plan: Optional[ForwardPlan] = None, tokens: Optional[torch.Tensor] = None, init_states: Optional[list] = None,
              want_states: bool = False):
        """``init_states``: per block ``(conv, ssm)`` flat tensors the rows start from (rows whose tick-0 ``reset0`` is set drop
        them in the mixer). ``want_states``: a third return value, the states after the last token in the same form."""
        cfg = self.cfg
        B, T, _ = emb.shape
        if plan is None:
            plan = build_plan(tokens.detach().cpu().numpy(), assign, cfg, emb.device, cfg.n_sets)
        tick = cfg.mem_tick
        keep = max(1, cfg.mem_write_every // tick)
        states: list = [None] * cfg.n_blocks
        n_write_steps = sum(1 for tp in plan.ticks if tp.write is not None)
        if self.static_mem and cfg.mem_read_blocks:
            # one slot block per possible write step of this context length: every tick sees the same shapes
            cap = len(plan.ticks)                     # every tick may write once; entries are never dropped in this layout
            kv_dtype = torch.get_autocast_dtype(emb.device.type) if torch.is_autocast_enabled(emb.device.type) else emb.dtype
            mem = self.bank.empty_state(B, emb.device, capacity=cap, dtype=kv_dtype)
        else:
            mem = self.bank.empty_state(B, emb.device)
        recent: list[torch.Tensor] = []
        outs = []
        ckpt = self.act_ckpt and torch.is_grad_enabled()
        has_reads = bool(cfg.mem_read_blocks)
        use_tick_fn = self._tick_fn is not None
        if use_tick_fn or self.graph_cores:
            convs: list = [None] * cfg.n_blocks
            ssms: list = [None] * cfg.n_blocks
            if init_states is not None:
                convs, ssms = [s[0] for s in init_states], [s[1] for s in init_states]
        elif init_states is not None:
            states = [blk.mixer.unflatten(s[0], s[1]) for blk, s in zip(self.blocks, init_states)]
        timer = self.timer
        for tp in plan.ticks:
            j, L = tp.j, tp.L
            h = emb[:, j:j + L]
            a, s = assign[:, j:j + L], scale[:, j:j + L]
            feat = self.bank.feat_for(mem, L, j) if has_reads else None
            if (use_tick_fn or self.graph_cores) and convs[0] is None:   # zero initial states as tensors (graph inputs must be tensors)
                for i, blk in enumerate(self.blocks):
                    convs[i], ssms[i] = blk.mixer.flatten(blk.mixer.init_state(B, emb.device, emb.dtype))
            if self.graph_cores:
                for i, blk in enumerate(self.blocks):
                    fn = blk._core_fn if blk._core_fn is not None else blk.core_flat
                    h, convs[i], ssms[i] = fn(h, convs[i], ssms[i], a, s, tp.order, tp.offs, tp.seq_idx, tp.reset0)
                    if blk.read_block:
                        if mem.capacity or mem.n_entries:
                            r = checkpoint(blk.read_residual, h, self.bank, mem.K[blk.idx], mem.V[blk.idx], mem.valid, feat,
                                           use_reentrant=False, preserve_rng_state=False) if ckpt else \
                                blk.read_residual(h, self.bank, mem.K[blk.idx], mem.V[blk.idx], mem.valid, feat)
                        else:
                            r = self.bank.read(blk.idx, mem, blk.norm3(h), j, feat)
                        h = h + r
            elif use_tick_fn:
                Ks = [mem.K[b] for b in self.bank.read_blocks] if mem.capacity or mem.n_entries else []
                Vs = [mem.V[b] for b in self.bank.read_blocks] if mem.capacity or mem.n_entries else []
                # counts (host ints) stay out of the compiled function (the grouped GEMM takes the device offsets) and so does
                # the tick position (a changing Python int would recompile the graph every tick; the reads take their age
                # features precomputed in ``feat``)
                h, convs, ssms = self._tick_fn(h, convs, ssms, a, s, Ks, Vs, mem.valid, feat, 0, tp.order, None, tp.offs, tp.seq_idx, tp.reset0)
            else:
                for i, blk in enumerate(self.blocks):
                    if ckpt:
                        h, states[i] = checkpoint(blk, h, states[i], a, s, mem, self.bank, j, tp.order, tp.counts, feat, tp.offs,
                                                  tp.seq_idx, tp.reset0, use_reentrant=False, preserve_rng_state=False)
                    else:
                        h, states[i] = blk(h, states[i], a, s, mem, self.bank, j, tp.order, tp.counts, feat, tp.offs, tp.seq_idx, tp.reset0)
            outs.append(h)
            recent.append(h)
            recent = recent[-keep:]
            if timer is not None:
                timer.mark("blocks_fwd")
            w = tp.write
            if w is not None:
                h_recent = torch.cat(recent, dim=1) if len(recent) > 1 else recent[0]
                assert h_recent.shape[1] == w.Lr, (h_recent.shape, w.Lr)
                mem = self.bank.write(mem, h_recent, w.valid_recent, w.pos, w.do_write, kill=w.kill_abs if mem.capacity else w.kill,
                                      drop_front=w.drop_front, auto_cap=False)
                if timer is not None:
                    timer.mark("mem_write")
        if want_states:
            final = list(zip(convs, ssms)) if (use_tick_fn or self.graph_cores) else [blk.mixer.flatten(st) for blk, st in zip(self.blocks, states)]
            return torch.cat(outs, dim=1), plan.n_writes, final
        return torch.cat(outs, dim=1), plan.n_writes

    def set_fp8(self, on: bool) -> None:
        """Run the block projections and the head's matmuls on FP8 operands (``model/fp8.py``), or back in the usual dtype.
        Only the Mamba-2 mixer has an FP8 form."""
        self.fp8 = bool(on)
        n = 0
        for m in self.modules():
            if hasattr(m, "fp8") and m is not self:
                m.fp8 = bool(on)
                n += 1
        if on and n == 0:
            raise ValueError("--fp8 1 needs Mamba-2 blocks: no mixer of this model has an FP8 form")

    # ── losses ─────────────────────────────────────────────────────────────────────────
    def loss(self, hidden: torch.Tensor, targets: torch.Tensor, chunk: int = 2048, impl: Optional[str] = None) -> torch.Tensor:
        """Mean next-token CE over the 200k vocabulary, chunked so the logits are never materialized
        for more than ``chunk`` tokens at a time (implementations in ``model/ce.py``)."""
        B, T, d = hidden.shape
        hf = hidden.reshape(B * T, d)
        yf = targets.reshape(B * T)
        W = self.head_weight()
        impl = impl or self.ce_impl
        try:
            from .ce import linear_cross_entropy
        except ImportError:                                      # pragma: no cover - module missing
            linear_cross_entropy = None
        if self.fp8 and (linear_cross_entropy is None or impl == "legacy"):
            raise ValueError("--fp8 1 has no form for the legacy head loss: use another --ce_impl")
        if linear_cross_entropy is None or impl == "legacy":
            total = hf.new_zeros((), dtype=torch.float32)
            for i in range(0, B * T, chunk):
                total = total + checkpoint(_ce_sum, hf[i:i + chunk], W, yf[i:i + chunk], use_reentrant=False)
            return total / (B * T)
        return linear_cross_entropy(hf, W, yf, chunk, impl, fp8=self.fp8)

    @torch.no_grad()
    def per_token_nll(self, hidden: torch.Tensor, targets: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
        B, T, d = hidden.shape
        hf, yf = hidden.reshape(B * T, d), targets.reshape(B * T)
        W = self.head_weight()
        dev = hidden.device.type
        try:
            amp = torch.is_autocast_enabled(dev)
        except (RuntimeError, TypeError):                        # a device type without autocast support
            amp = False
        from . import fp8_kernels as fk

        def loss(lg, y):
            # on a GPU with Triton: one pass over the logits as they are (fp8_kernels.nll); else the cast and F.cross_entropy
            if lg.dtype != torch.float64 and fk.use_triton(lg) and not torch.is_grad_enabled():
                return fk.nll(lg, y)
            if not torch.is_grad_enabled():
                fk.note_eval(lg, y)
            return F.cross_entropy(lg if lg.dtype == torch.float64 else lg.float(), y, reduction="none")

        if self.fp8:                                             # the logits from FP8 operands, as in the training loss
            from . import fp8 as f8
            wq, sw = f8.head_weight(W)
            cdt = torch.get_autocast_dtype(dev) if amp else hf.dtype
            out = []
            for i in range(0, B * T, chunk):
                hq, sh = f8.quantize(hf[i:i + chunk])
                out.append(loss(f8.mm(hq, sh, wq, sw, cdt), yf[i:i + chunk]))
            return torch.cat(out).view(B, T)
        if amp:
            # Autocast casts both operands of every matmul: the (V, d) weight would be cast again in each chunk (820 MB
            # read per 2,048 tokens at V = 200k). The same cast, once: the logits are bit-identical.
            W = W.to(torch.get_autocast_dtype(dev))
        out = []
        for i in range(0, B * T, chunk):
            out.append(loss(hf[i:i + chunk] @ W.t(), yf[i:i + chunk]))
        return torch.cat(out).view(B, T)

    # ── decode ─────────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def init_decode(self, batch: int, device, forced_set: Optional[int] = None) -> dict:
        """Decode state. Writes are resolved at ``mem_tick`` boundaries exactly as in training."""
        cfg = self.cfg
        dt = self.embed.weight.dtype                   # decode state follows the model dtype (fp32 / fp64 / bf16)
        return {
            "pos": 0,
            "forced_set": forced_set,
            "marker_pending": torch.zeros(batch, dtype=torch.bool, device=device),
            "cur_scale": torch.ones(batch, device=device, dtype=dt),
            "states": [blk.mixer.init_state(batch, device, dt) for blk in self.blocks],
            "ring": self.bank.ring_state(batch, device, dt),
            "r_h": torch.zeros(batch, cfg.route_dim, device=device, dtype=dt),
            "r_c": torch.zeros(batch, cfg.route_dim, device=device, dtype=dt),
            "cur_set": torch.zeros(batch, dtype=torch.long, device=device),
            "seg_start": torch.zeros(batch, dtype=torch.long, device=device),
            "recent": [],                 # list of (B, d) final-block outputs (last write_every tokens)
            "recent_pos": [],
            "stale_tokens": 0,            # tokens generated with the previous set after a boundary (lazy switch accounting)
            "switches": 0,
        }

    @torch.no_grad()
    def step(self, token: torch.Tensor, dec: dict, return_hidden: bool = False) -> torch.Tensor:
        """One decode step for all B rows: token (B,) -> logits (B, V). Updates ``dec`` in place."""
        cfg = self.cfg
        pos = dec["pos"]
        B = token.shape[0]
        emb = self.embed(token)
        # router context (bias-free LSTM cell, mirrors SegmentRouter.context)
        r = self.router
        hr = r.inp(emb)
        z = F.layer_norm(hr, (cfg.route_dim,)) * r.ln_g
        gates = z @ r.w_ih.t() + dec["r_h"] @ r.w_hh.t()
        i_g, f_g, g_g, o_g = gates.chunk(4, dim=-1)
        c_new = torch.sigmoid(f_g) * dec["r_c"] + torch.sigmoid(i_g) * torch.tanh(g_g)
        h_new = torch.sigmoid(o_g) * torch.tanh(c_new)
        dec["r_h"], dec["r_c"] = h_new, c_new
        ctx = hr + h_new
        marker = token == cfg.segment_token
        forced = bool(cfg.route_every > 0 and pos % cfg.route_every == 0)
        boundary = marker | (pos == 0) | forced
        if bool(boundary.any()):
            dec["seg_start"] = torch.where(boundary, torch.full_like(dec["seg_start"], pos), dec["seg_start"])
            if cfg.reset_state_at_boundaries:            # the recurrent state restarts at the boundary token (the bank carries over)
                keep = (~boundary)
                new_states = []
                for blk, st in zip(self.blocks, dec["states"]):
                    a, b = blk.mixer.flatten(st)
                    a = a * keep.view(B, *([1] * (a.dim() - 1))).to(a.dtype)
                    b = b * keep.view(B, *([1] * (b.dim() - 1))).to(b.dtype)
                    new_states.append(blk.mixer.unflatten(a, b))
                dec["states"] = new_states
        # decision: at the boundary token (immediate) and again after route_window tokens (refinement)
        into = pos - dec["seg_start"]
        decide = boundary | (into == cfg.route_window - 1)
        if bool(decide.any()):
            probs = torch.softmax(r.logits_from_context(ctx).float(), dim=-1)
            if dec["forced_set"] is not None:
                new_set = torch.full_like(dec["cur_set"], int(dec["forced_set"]))
                new_scale = torch.ones_like(dec["cur_scale"])
            else:
                new_set = probs.argmax(-1)
                new_scale = probs.gather(1, new_set.unsqueeze(1)).squeeze(1)
            changed = decide & (new_set != dec["cur_set"])
            dec["switches"] += int(changed.sum())
            dec["cur_set"] = torch.where(decide, new_set, dec["cur_set"])
            dec["cur_scale"] = torch.where(decide, new_scale, dec["cur_scale"])
        # trunk
        h = emb
        for i, blk in enumerate(self.blocks):
            h, dec["states"][i] = blk.step(h, dec["states"][i], dec["cur_set"], dec["ring"], pos, dec["cur_scale"])
        dec["recent"].append(h)
        dec["recent_pos"].append(pos)
        if len(dec["recent"]) > cfg.mem_write_every:
            dec["recent"].pop(0)
            dec["recent_pos"].pop(0)
        dec["marker_pending"] = dec["marker_pending"] | (marker & (pos > 0)) | (token == cfg.memory_write_token)
        p = pos + 1
        ring: RingMemory = dec["ring"]
        if p % cfg.mem_tick == 0:                       # same tick-quantized rule as SomaLM.trunk
            since = p - ring.last_write
            do_write = (since >= cfg.mem_write_every) | dec["marker_pending"]
            if bool(do_write.any()):
                h_recent = torch.stack(dec["recent"], dim=1)                                   # (B, Lr, d)
                positions = torch.tensor(dec["recent_pos"], device=h.device).unsqueeze(0)
                valid = positions >= ring.last_write.unsqueeze(1)
                ring.write(h_recent, valid, p, do_write)
            dec["marker_pending"] = torch.zeros_like(dec["marker_pending"])
        dec["pos"] = p
        final = self.norm_f(h)
        return final if return_hidden else self.logits(final)

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, max_new: int = 64, greedy: bool = True, temperature: float = 1.0,
                 forced_set: Optional[int] = None) -> dict:
        """prompt (B, P) -> {'ids': (B, P+max_new), 'decode_seconds', 'switches'}. Prefill = step() per token."""
        import time
        device = prompt.device
        B, P = prompt.shape
        dec = self.init_decode(B, device, forced_set)
        logits = None
        for t in range(P):
            logits = self.step(prompt[:, t], dec)
        out = [prompt]
        t0 = time.perf_counter()
        for _ in range(max_new):
            if greedy:
                nxt = logits.argmax(-1)
            else:
                nxt = torch.multinomial(torch.softmax(logits.float() / temperature, -1), 1).squeeze(-1)
            out.append(nxt.unsqueeze(1))
            logits = self.step(nxt, dec)
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        return {"ids": torch.cat(out, dim=1), "decode_seconds": time.perf_counter() - t0, "switches": dec["switches"],
                "n_writes": int(dec["ring"].n_writes[0])}


def _ce_sum(h: torch.Tensor, W: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    logits = h @ W.t()
    return F.cross_entropy(logits if logits.dtype == torch.float64 else logits.float(), y, reduction="sum")


def build_model(cfg: SomaConfig) -> SomaLM:
    return SomaLM(cfg)
