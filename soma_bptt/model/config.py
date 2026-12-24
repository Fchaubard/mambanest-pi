"""Model configuration (spec section 4) + YAML loading. Shapes come from ladder.py."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


def ffn_hidden_for(d_model: int, mult: float = 8.0 / 3.0, multiple: int = 64) -> int:
    """SwiGLU hidden width: 8/3*d rounded UP to a multiple of 64 (3 matrices -> ~8*d^2 params)."""
    h = int(mult * d_model)
    return -(-h // multiple) * multiple


@dataclass
class SomaConfig:
    # trunk
    d_model: int = 256
    n_blocks: int = 8
    mixer: str = "mamba2"              # mamba2 | lstm: the default kind of every block
    layer_types: str = ""              # per-block kinds, e.g. "mamba2*5,swa" (spec v1.0 hybrid); "" = mixer for every block
    swa_window: int = 4096             # sliding-window attention: window (tokens), kv heads, head dim
    swa_kv_heads: int = 2
    swa_head_dim: int = 64
    gdn_head_dim: int = 64             # Gated DeltaNet: dk = dv per head; heads = d_model // gdn_head_dim
    block_ffn: bool = True             # False: mixer-only blocks (the measured v1.0 assembly bodies have no FFN)
    d_state: int = 128
    headdim: int = 64
    expand: int = 2
    d_conv: int = 4
    chunk_size: int = 256              # SSD chunk (capped at mem_tick in the forward loop)
    # expert sets
    n_sets: int = 4                    # E
    ffn_hidden: int = 0                # 0 -> ffn_hidden_for(d_model)
    # memory bank
    mem_slots: int = 2048
    mem_dim: int = 1024
    mem_heads: int = 8
    mem_write_queries: int = 8
    mem_write_every: int = 512
    mem_tick: int = 128                # trunk window: writes/reads are resolved at tick boundaries
    mem_read_blocks: list[int] = field(default_factory=list)   # 1-based; [] -> 4 evenly spaced (ladder NMEM=4)
    # router
    route_dim: int = 64
    route_window: int = 256            # decision after min(256, len) tokens of the segment
    route_every: int = 1024            # forced boundary W inside long segments
    reset_state_at_boundaries: bool = False   # the recurrent state (conv + SSM) restarts at every segment boundary: the memory
                                              # bank becomes the only cross-segment path (whole-model members restart it at a switch)
    # vocab / head
    vocab_size: int = 200064           # o200k (200,019) + 8 SOMA specials, padded to a multiple of 64
    segment_token: int = 200025        # <|segment|>
    memory_write_token: int = 200026   # <|memory_write|>
    tie_head: bool = True
    # misc
    norm_eps: float = 1e-5
    init_std: float = 0.02
    seq_len: int = 1024                # training context

    def __post_init__(self) -> None:
        if self.ffn_hidden <= 0:
            self.ffn_hidden = ffn_hidden_for(self.d_model)
        if not self.mem_read_blocks:
            n_reads = min(4, self.n_blocks)
            step = self.n_blocks // n_reads
            self.mem_read_blocks = [step * (i + 1) for i in range(n_reads)]
        assert self.mixer in ("mamba2", "lstm"), self.mixer
        kinds = self.layer_kinds()
        assert len(kinds) == self.n_blocks, (kinds, self.n_blocks)
        assert all(k in ("mamba2", "lstm", "swa", "gdn") for k in kinds), kinds
        assert (self.d_model * self.expand) % self.headdim == 0
        assert self.mem_dim % self.mem_heads == 0
        assert self.mem_write_every % self.mem_tick == 0 or self.mem_tick % self.mem_write_every == 0, \
            "write cadence must be a multiple of the tick (or the tick a multiple of the cadence: whole-window ticks with the bank off)"
        assert self.mem_slots % self.mem_write_queries == 0

    def layer_kinds(self) -> list:
        """One kind per block: ``layer_types`` ("mamba2*5,swa" = 5 Mamba-2 blocks then 1 window block) or ``mixer`` everywhere."""
        if not self.layer_types:
            return [self.mixer] * self.n_blocks
        out = []
        for part in self.layer_types.split(","):
            part = part.strip()
            if "*" in part:
                kind, n = part.split("*")
                out += [kind.strip()] * int(n)
            elif part:
                out.append(part)
        return out

    @property
    def d_inner(self) -> int:
        return self.d_model * self.expand

    @property
    def n_heads(self) -> int:
        return self.d_inner // self.headdim

    # ── param accounting (matches ladder.py's grouping) ────────────────────────────────
    def param_counts(self) -> dict:
        d, h, E, L = self.d_model, self.ffn_hidden, self.n_sets, self.n_blocks
        din, nh, ds = self.d_inner, self.n_heads, self.d_state
        conv_dim = din + 2 * ds
        per_kind = {"mamba2": d * (2 * din + 2 * ds + nh) + conv_dim * self.d_conv + conv_dim + 3 * nh + din + din * d,
                    "lstm": 2 * 4 * d * d + d * d,          # w_ih, w_hh, out_proj
                    "swa": 2 * d * d + 2 * d * self.swa_kv_heads * self.swa_head_dim + self.swa_kv_heads * self.swa_head_dim,
                    "gdn": 5 * d * d + 2 * d * (d // self.gdn_head_dim) + 3 * d * self.d_conv + 3 * d + 2 * (d // self.gdn_head_dim) + d}
        mixer = sum(per_kind[k] for k in self.layer_kinds()) / L     # mean per block (L * mixer below = the exact total)
        ffn_per_set_block = 3 * d * h if self.block_ffn else 0
        mem_read = len(self.mem_read_blocks) * (2 * d * self.mem_dim + 2 * self.mem_dim * self.mem_dim + self.mem_dim + d + self.mem_heads)
        mem_write = 2 * d * self.mem_dim + self.mem_write_queries * self.mem_dim + d
        router = d * self.route_dim + 8 * self.route_dim * self.route_dim + self.route_dim + E * self.route_dim
        norms = L * 2 * d + len(self.mem_read_blocks) * d + d
        trunk_nonemb = int(round(L * mixer)) + mem_read + mem_write + router + norms
        one_set = L * ffn_per_set_block
        head = self.vocab_size * d
        return {"mixers": int(round(L * mixer)), "memory": mem_read + mem_write, "router": router, "norms": norms,
                "one_set": one_set, "all_sets": E * one_set, "head_tied": head,
                "nonemb_active": trunk_nonemb + one_set, "active_total": trunk_nonemb + one_set + head,
                "total_on_disk": trunk_nonemb + E * one_set + head}

    # ── (de)serialization ──────────────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SomaConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SomaConfig":
        import yaml
        with open(path) as f:
            d = yaml.safe_load(f) or {}
        return cls.from_dict(d.get("model", d))

    RUNTIME_FIELDS = ("mem_tick",)         # chunking knobs with exact math: not part of the checkpoint identity (a resume may change them)

    def hash(self) -> str:
        d = {k: v for k, v in self.to_dict().items() if k not in self.RUNTIME_FIELDS}
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]

    def legacy_hashes(self, mem_ticks=(128, 256, 512, 1024, 8192)) -> list[str]:
        """Hashes of this config under the pre-RUNTIME_FIELDS formula (the full dict, mem_tick included), one per plausible
        mem_tick: checkpoints saved before 2026-11-05 carry such a hash, and a resume that changes the tick must still match."""
        out = []
        for t in dict.fromkeys((self.mem_tick,) + tuple(mem_ticks)):
            d = dict(self.to_dict()); d["mem_tick"] = t
            out.append(hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16])
        return out
