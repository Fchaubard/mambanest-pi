"""Document-aware packing with ``<|segment|>`` markers, per-source held-out splits, cursors.

Training sequences are consecutive windows of a per-source token *stream* in which every document
is framed ``<|segment|> ... <|endoftext|>`` and every file inside a repo-level document starts with
``<|segment|>``. Nothing is padded or dropped: a document that does not fit the current window
continues in the next one (the model is recurrent; the marker tells it where a document began).
Windows are ``seq_len + 1`` tokens with a one-token overlap, so ``x = w[:-1], y = w[1:]`` wastes
nothing. A sequence always comes from ONE source (the mixer chooses the source per sequence).

Held-out split: per shard, the documents starting in the last ``holdout_frac`` of the shard are
held out (document-aligned, so no held-out token is ever seen in training).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .shards import ShardReader, iter_source_shards
from .tokenizer import TOKEN_DTYPE


def segment_boundaries(tokens: np.ndarray, segment_id: int, every: int = 0) -> np.ndarray:
    """Boolean mask of segment starts for one sequence: position 0, every ``<|segment|>`` marker,
    and (if ``every`` > 0) every ``every`` tokens (the router's forced window W)."""
    b = tokens == segment_id
    b = b.copy()
    b[0] = True
    if every and every > 0:
        b[::every] = True
    return b


class DocStream:
    """Documents of one source in shard order, for one split, with a resumable cursor.

    ``stride`` / ``offset`` (data parallel): rank ``offset`` of ``stride`` reads the documents ``lo + offset, lo + offset + stride, ...``
    of every shard, so the ranks' streams are disjoint and together cover each shard exactly once per epoch."""

    def __init__(self, dir_: str, split: str = "train", holdout_frac: float = 0.01, stride: int = 1, offset: int = 0) -> None:
        assert split in ("train", "holdout")
        assert stride >= 1 and 0 <= offset < stride, (stride, offset)
        self.dir = str(dir_)
        self.split = split
        self.holdout_frac = holdout_frac
        self.stride, self.offset = int(stride), int(offset)
        self.shard_ids = list(iter_source_shards(dir_))
        if not self.shard_ids:
            raise RuntimeError(f"no complete shards in {dir_}")
        self._readers: dict[int, ShardReader] = {}
        self.shard_pos = 0        # index into shard_ids
        self.doc_pos = 0          # document index within the shard (absolute index)
        self.epoch = 0
        self._seek_valid()

    def _reader(self, shard_pos: int) -> ShardReader:
        sid = self.shard_ids[shard_pos]
        r = self._readers.get(sid)
        if r is None:
            r = ShardReader.open(self.dir, sid)
            self._readers[sid] = r
        return r

    def _doc_range(self, shard_pos: int) -> tuple[int, int]:
        r = self._reader(shard_pos)
        cut = r.split_point(self.holdout_frac)
        return (0, cut) if self.split == "train" else (cut, r.n_docs)

    def _seek_valid(self) -> None:
        """Move the cursor to the next existing document of this rank's residue class (wrapping shards and epochs)."""
        for _ in range(2 * len(self.shard_ids) + 1):
            lo, hi = self._doc_range(self.shard_pos)
            first = lo + self.offset
            if self.doc_pos < first:
                self.doc_pos = first
            elif (self.doc_pos - lo) % self.stride != self.offset:     # a cursor from another stride (a seed checkpoint): align forward
                self.doc_pos += (self.offset - (self.doc_pos - lo)) % self.stride
            if self.doc_pos < hi:
                return
            self.shard_pos += 1
            self.doc_pos = 0
            if self.shard_pos >= len(self.shard_ids):
                self.shard_pos = 0
                self.epoch += 1
        raise RuntimeError(f"split {self.split} of {self.dir} has no documents (stride {self.stride}, offset {self.offset})")

    def next_doc(self) -> np.ndarray:
        r = self._reader(self.shard_pos)
        doc = r.doc(self.doc_pos)
        self.doc_pos += self.stride
        self._seek_valid()
        return doc

    def state_dict(self) -> dict:
        return {"shard_pos": self.shard_pos, "doc_pos": self.doc_pos, "epoch": self.epoch,
                "shard_ids": self.shard_ids, "split": self.split, "stride": self.stride, "offset": self.offset}

    def load_state_dict(self, st: dict) -> None:
        assert st["split"] == self.split
        assert list(st["shard_ids"]) == self.shard_ids, "shard list changed since the checkpoint"
        self.shard_pos, self.doc_pos, self.epoch = int(st["shard_pos"]), int(st["doc_pos"]), int(st["epoch"])
        self._seek_valid()                          # a different stride/offset in ``st`` (branching from a seed) aligns forward here


class SequencePacker:
    """Turns a DocStream into fixed-length windows of ``seq_len + 1`` tokens (one-token overlap)."""

    def __init__(self, docs: DocStream, seq_len: int) -> None:
        self.docs = docs
        self.seq_len = int(seq_len)
        self._carry: Optional[np.ndarray] = None     # unconsumed tail of the current document
        self._carry_doc: Optional[tuple[int, int, int]] = None   # (shard_pos, doc_pos, offset) of the tail
        self._prev_last: Optional[int] = None        # last token of the previous window (overlap)
        self.n_windows = 0

    def next_window(self) -> np.ndarray:
        L = self.seq_len + 1
        out = np.empty(L, dtype=TOKEN_DTYPE)
        n = 0
        if self._prev_last is not None:
            out[0] = self._prev_last
            n = 1
        while n < L:
            if self._carry is None or self._carry.size == 0:
                sp, dp = self.docs.shard_pos, self.docs.doc_pos
                self._carry = self.docs.next_doc()
                self._carry_doc = (sp, dp, 0)
            take = min(L - n, self._carry.size)
            out[n:n + take] = self._carry[:take]
            n += take
            self._carry = self._carry[take:]
            sp, dp, off = self._carry_doc
            self._carry_doc = (sp, dp, off + take)
        self._prev_last = int(out[-1])
        self.n_windows += 1
        return out

    def state_dict(self) -> dict:
        return {"docs": self.docs.state_dict(), "carry_doc": self._carry_doc,
                "carry_len": int(self._carry.size) if self._carry is not None else 0,
                "prev_last": self._prev_last, "n_windows": self.n_windows}

    def load_state_dict(self, st: dict) -> None:
        self.docs.load_state_dict(st["docs"])
        self._prev_last = st["prev_last"]
        self.n_windows = int(st["n_windows"])
        self._carry, self._carry_doc = None, None
        if st["carry_len"]:
            sp, dp, off = st["carry_doc"]
            doc = self.docs._reader(sp).doc(dp)
            self._carry = doc[off:]
            self._carry_doc = (sp, dp, off)
            assert self._carry.size == st["carry_len"], (self._carry.size, st["carry_len"])


@dataclass
class SourceSpec:
    name: str
    dir: str
    weight: float


class MixedLoader:
    """Weighted multi-source sampler: each window comes from one source drawn by weight from a
    seeded ``numpy.random.Generator``. The whole state (RNG + every packer cursor) is serializable,
    so a resumed run replays the identical batch sequence (required for bit-exact resume)."""

    def __init__(self, sources: list[SourceSpec], seq_len: int, batch_size: int, split: str = "train",
                 seed: int = 0, holdout_frac: float = 0.01, stride: int = 1, offset: int = 0) -> None:
        """``stride`` / ``offset``: this data-parallel rank's share of every shard's documents (see ``DocStream``); the
        source-mixing RNG is the same on every rank, so the per-source weights hold per rank."""
        assert sources, "no sources"
        self.sources = sources
        self.seq_len, self.batch_size, self.split = int(seq_len), int(batch_size), split
        self.stride, self.offset = int(stride), int(offset)
        self.packers = {s.name: SequencePacker(DocStream(s.dir, split, holdout_frac, stride, offset), seq_len) for s in sources}
        w = np.asarray([s.weight for s in sources], dtype=np.float64)
        self.probs = w / w.sum()
        self.names = [s.name for s in sources]
        self.rng = np.random.default_rng(seed + (0 if split == "train" else 1_000_003))
        self.n_batches = 0

    def next_batch(self) -> tuple[np.ndarray, list[str]]:
        """Returns (windows (B, seq_len+1) int64, source name per row)."""
        picks = self.rng.choice(len(self.names), size=self.batch_size, p=self.probs)
        out = np.empty((self.batch_size, self.seq_len + 1), dtype=np.int64)
        names = []
        for i, k in enumerate(picks):
            name = self.names[int(k)]
            out[i] = self.packers[name].next_window()
            names.append(name)
        self.n_batches += 1
        return out, names

    def state_dict(self) -> dict:
        return {"rng": self.rng.bit_generator.state, "n_batches": self.n_batches, "split": self.split,
                "packers": {k: p.state_dict() for k, p in self.packers.items()}}

    def load_state_dict(self, st: dict, fresh: tuple = ()) -> None:
        """``fresh``: sources whose cursor is not taken from ``st`` and stays at the first document: a branch that reads
        another copy of a source (``--train_swap``), whose shard list is not the checkpoint's."""
        assert st["split"] == self.split
        self.rng.bit_generator.state = st["rng"]
        self.n_batches = int(st["n_batches"])
        for k, p in self.packers.items():
            if k not in fresh:
                p.load_state_dict(st["packers"][k])


class MixedRowLoader:
    """``MixedLoader`` for long-context training with a carried state (``docs/LONG_FIX.md``): every batch row is its OWN stream of
    whole documents. At each new document a row draws the source by weight from its own seeded generator and reads the next
    document of its own share of that source (``DocStream`` with stride ``B x ranks``: the rows' and the ranks' documents are
    disjoint and together are every document once per epoch). Window t of row b starts where window t - 1 of row b ended (the
    usual one-token overlap), so a recurrent state can go from one batch to the next. The state (per row: generator, cursors,
    the place inside the current document) is serializable: a resumed run replays the same batches.
    ``names`` of a batch: per row, the source of the document the window starts in."""

    def __init__(self, sources: list, seq_len: int, batch_size: int, split: str = "train", seed: int = 0, holdout_frac: float = 0.01,
                 stride: int = 1, offset: int = 0) -> None:
        assert sources, "no sources"
        self.sources, self.seq_len, self.batch_size, self.split = sources, int(seq_len), int(batch_size), split
        self.stride, self.offset = int(stride), int(offset)
        B = self.batch_size
        self.names = [s.name for s in sources]
        w = np.asarray([s.weight for s in sources], dtype=np.float64)
        self.probs = w / w.sum()
        self.streams = [{s.name: DocStream(s.dir, split, holdout_frac, self.stride * B, self.offset * B + b) for s in sources} for b in range(B)]
        self.rngs = [np.random.default_rng([int(seed), 0 if split == "train" else 1, self.offset, b]) for b in range(B)]
        self.cur: list = [None] * B                 # (source, shard_pos, doc_pos, offset) of the unread tail of the row's document
        self.carry: list = [None] * B
        self.prev_last: list = [None] * B
        self.n_batches = 0

    def _window(self, b: int) -> tuple:
        L = self.seq_len + 1
        out = np.empty(L, dtype=np.int64)
        n, name = 0, None
        if self.prev_last[b] is not None:
            out[0] = self.prev_last[b]
            n = 1
        while n < L:
            if self.carry[b] is None or self.carry[b].size == 0:
                src = self.names[int(self.rngs[b].choice(len(self.names), p=self.probs))]
                ds = self.streams[b][src]
                sp, dp = ds.shard_pos, ds.doc_pos
                self.carry[b] = ds.next_doc()
                self.cur[b] = (src, sp, dp, 0)
            name = name or self.cur[b][0]
            take = min(L - n, self.carry[b].size)
            out[n:n + take] = self.carry[b][:take]
            n += take
            self.carry[b] = self.carry[b][take:]
            src, sp, dp, off = self.cur[b]
            self.cur[b] = (src, sp, dp, off + take)
        self.prev_last[b] = int(out[-1])
        return out, name

    def next_batch(self) -> tuple[np.ndarray, list[str]]:
        rows = [self._window(b) for b in range(self.batch_size)]
        self.n_batches += 1
        return np.stack([r[0] for r in rows]), [r[1] for r in rows]

    def state_dict(self) -> dict:
        return {"mixed_rows": [{"rng": self.rngs[b].bit_generator.state, "streams": {k: v.state_dict() for k, v in self.streams[b].items()}, "cur": self.cur[b],
                                "carry_len": int(self.carry[b].size) if self.carry[b] is not None else 0, "prev_last": self.prev_last[b]} for b in range(self.batch_size)],
                "n_batches": self.n_batches, "split": self.split}

    def load_state_dict(self, st: dict, fresh: tuple = ()) -> None:
        if "mixed_rows" not in st:                  # a parent's MixedLoader cursor: every row starts its share of every source from the beginning
            return
        assert len(st["mixed_rows"]) == self.batch_size, ("a cursor of another number of rows", len(st["mixed_rows"]), self.batch_size)
        for b, x in enumerate(st["mixed_rows"]):
            self.rngs[b].bit_generator.state = x["rng"]
            for k, v in self.streams[b].items():
                if k not in fresh and k in x["streams"]:     # a source added to the mix after the checkpoint (more text for the same run) starts at its first document
                    v.load_state_dict(x["streams"][k])
            self.prev_last[b], self.cur[b], self.carry[b] = x["prev_last"], (tuple(x["cur"]) if x["cur"] else None), None
            if x["carry_len"]:
                src, sp, dp, off = self.cur[b]
                self.carry[b] = self.streams[b][src]._reader(sp).doc(dp)[off:]
                assert self.carry[b].size == x["carry_len"], (self.carry[b].size, x["carry_len"])
        self.n_batches = int(st.get("n_batches", 0))


def split_rank_state(st: dict, first: bool, seed: int, rank: int) -> dict:
    """A saved rank's ``MixedLoader`` state for one of the ranks that share it on a node with k times as many ranks
    (``--rank_split``). Every rank keeps the document cursors: ``DocStream`` aligns each one forward to its own residue class
    of the larger stride, and those classes partition exactly the documents the saved rank had not read. Only the ``first``
    rank (the saved rank's own number) keeps the unfinished document it was in the middle of; the others also draw their
    sources from a generator of their own, so that two ranks do not pick the same source at every step."""
    import copy
    out = copy.deepcopy(st)
    if not first:
        for p in out["packers"].values():
            p["carry_len"], p["carry_doc"], p["prev_last"] = 0, None, None
        out["rng"] = np.random.default_rng([int(seed), 7919, int(rank)]).bit_generator.state
    return out


def merge_rank_states(states: list) -> dict:
    """The ``MixedLoader`` state of one rank that takes over several saved ranks (a node with fewer GPUs, ``--rank_split``).
    Per source it starts at the earliest of their cursors, so no unread document is skipped; the documents between that
    cursor and the others' (a few, since the ranks advance together) are read a second time. Unfinished documents are dropped."""
    import copy
    out = copy.deepcopy(states[0])
    for name, p in out["packers"].items():
        docs = min((s["packers"][name]["docs"] for s in states), key=lambda d: (int(d["epoch"]), int(d["shard_pos"]), int(d["doc_pos"])))
        p["docs"] = copy.deepcopy(docs)
        p["carry_len"], p["carry_doc"], p["prev_last"] = 0, None, None
    return out


def labelled_pieces(windows: np.ndarray, clusterer, segment_token: int, route_every: int, device="cpu",
                    only: Optional[int] = None):
    """The re-packing rule shared by ``ClusterFilteredLoader`` and the one-pass partition (``data/partition.py``): yields
    ``(cluster, piece)`` for every valid segment of an inner batch in row-major segment order, where ``piece`` is the
    segment's tokens (the row's last segment also owns the window's target token) with a leading ``<|segment|>`` when it
    has none. ``only``: yield just that cluster's pieces."""
    from ..model.segments import build_segments
    x = torch.from_numpy(np.ascontiguousarray(windows[:, :-1])).to(device)
    seg = build_segments(x, segment_token, route_every)
    lab = clusterer.label(x, seg)
    keep = seg.valid if only is None else ((lab == int(only)) & seg.valid)
    if not bool(keep.any()):
        return
    keep_c, lab_c, start_c, len_c, n_seg = (t.cpu().numpy() for t in (keep, lab, seg.start, seg.length, seg.n_seg))
    for b in range(windows.shape[0]):
        last = int(n_seg[b]) - 1
        for s_ in range(last + 1):
            if not keep_c[b, s_]:
                continue
            st, end = int(start_c[b, s_]), int(start_c[b, s_] + len_c[b, s_])
            if s_ == last and int(windows[b, end]) != segment_token:
                end += 1                                     # the last segment owns the window's target token
            piece = np.asarray(windows[b, st:end], dtype=np.int64)
            if int(piece[0]) != segment_token:
                piece = np.concatenate(([segment_token], piece))
            yield int(lab_c[b, s_]), piece


class PartitionedClusterLoader:
    """``ClusterFilteredLoader`` without the rescans: reads cluster ``cluster``'s re-packed stream from a partition written
    once by ``data/partition.py`` (one uint32 file per cluster, the pieces in the order the inner loader produced them),
    and cuts windows of ``seq_len + 1`` tokens with the packer's one-token overlap. Emits exactly the windows the
    filtered loader would emit from the same inner loader and starting cursor (tested), at the cost of a memmap read.
    State = the stream position; a plain ``MixedLoader`` state (the seed a member branches from) starts at 0."""

    def __init__(self, part_dir: str, cluster: int, seq_len: int, batch_size: int) -> None:
        import json as _json
        self.dir = Path(part_dir)
        self.index = _json.loads((self.dir / "index.json").read_text())
        self.cluster = int(cluster)
        assert 0 <= self.cluster < int(self.index["K"]), (cluster, self.index["K"])
        self.seq_len, self.batch_size = int(seq_len), int(batch_size)
        self.names = [f"cluster{self.cluster}"]
        n = int(self.index["tokens"][self.cluster])
        self._data = np.memmap(self.dir / f"cluster_{self.cluster:05d}.bin", dtype=np.uint32, mode="r", shape=(n,)) if n else np.zeros(0, np.uint32)
        self.pos = 0
        self.epochs = 0
        self._prev_last: Optional[int] = None
        self.n_batches = 0

    @property
    def kept_fraction(self) -> float:
        return float(self.index["tokens"][self.cluster]) / max(1, float(self.index["seen_tokens"]))

    def _next_window(self) -> np.ndarray:
        L = self.seq_len + 1
        out = np.empty(L, dtype=np.int64)
        n = 0
        if self._prev_last is not None:
            out[0] = self._prev_last
            n = 1
        need = L - n
        if self._data.size == 0:
            raise RuntimeError(f"cluster {self.cluster}: empty in partition {self.dir}")
        while need > 0:                                   # a cluster smaller than the run's steps cycles over its stream
            if self.pos >= self._data.size:
                self.pos, self.epochs = 0, self.epochs + 1
            take = min(need, self._data.size - self.pos)
            out[L - need:L - need + take] = self._data[self.pos:self.pos + take]
            self.pos += take
            need -= take
        self._prev_last = int(out[-1])
        return out

    def next_batch(self) -> tuple[np.ndarray, list[str]]:
        out = np.stack([self._next_window() for _ in range(self.batch_size)])
        self.n_batches += 1
        return out, [f"cluster{self.cluster}"] * self.batch_size

    def state_dict(self) -> dict:
        return {"partition": str(self.index.get("id", "")), "cluster": self.cluster, "pos": int(self.pos),
                "prev_last": self._prev_last, "n_batches": self.n_batches, "epochs": self.epochs}

    def load_state_dict(self, st: dict) -> None:
        if "pos" not in st:                         # the seed's MixedLoader state: the partition was written from that cursor
            self.pos, self._prev_last, self.n_batches = 0, None, 0
            return
        assert int(st["cluster"]) == self.cluster, (st["cluster"], self.cluster)
        assert str(st.get("partition", "")) == str(self.index.get("id", "")), ("a different partition", st.get("partition"), self.index.get("id"))
        self.pos, self._prev_last, self.n_batches = int(st["pos"]), st["prev_last"], int(st["n_batches"])
        self.epochs = int(st.get("epochs", 0))


class ShuffledPieceLoader(PartitionedClusterLoader):
    """A cluster file read piece by piece, in a new random order on every pass (several passes over one vertex of the
    cluster tree, ``grow/leaf.py``). ``cluster_{k:05d}.off.npy`` holds the start of every piece in the file and a final
    sentinel; pass ``p`` reads the pieces in the permutation seeded by ``(index["shuffle_seed"], cluster, p)``. Windows are
    cut as in the parent class. State = pass, piece in the pass, offset inside the piece: a resume replays the same batches.

    Data parallel (``stride`` = the number of ranks, ``offset`` = this rank): rank r reads the pieces ``perm[r::stride]`` of
    every pass's permutation, which is the same on every rank. The ranks' shares of a pass are disjoint and together are every
    piece exactly once (tested). A rank goes on to the next pass when its own share is read, so the ranks cross a pass
    boundary a few windows apart (their shares hold slightly different numbers of tokens)."""

    def __init__(self, part_dir: str, cluster: int, seq_len: int, batch_size: int, stride: int = 1, offset: int = 0) -> None:
        super().__init__(part_dir, cluster, seq_len, batch_size)
        self.off = np.load(self.dir / f"cluster_{self.cluster:05d}.off.npy").astype(np.int64)
        assert self.off.size >= 2 and int(self.off[0]) == 0 and int(self.off[-1]) == int(self._data.size), "piece offsets do not match the file"
        self.stride, self.offset = int(stride), int(offset)
        assert self.stride >= 1 and 0 <= self.offset < self.stride, (stride, offset)
        assert self.off.size - 1 >= self.stride, f"{self.off.size - 1} pieces cannot be shared by {self.stride} ranks"
        self.seed = int(self.index.get("shuffle_seed", 0))
        self.piece = 0                                    # position in the pass's order
        self._order: Optional[np.ndarray] = None
        self._order_pass = -1

    def _perm(self) -> np.ndarray:
        if self._order_pass != self.epochs:
            self._order = np.random.default_rng([self.seed, self.cluster, self.epochs]).permutation(self.off.size - 1)[self.offset::self.stride]
            self._order_pass = self.epochs
        return self._order

    def _next_window(self) -> np.ndarray:
        L = self.seq_len + 1
        out = np.empty(L, dtype=np.int64)
        n = 0
        if self._prev_last is not None:
            out[0] = self._prev_last
            n = 1
        while n < L:
            order = self._perm()
            if self.piece >= order.size:
                self.piece, self.pos, self.epochs = 0, 0, self.epochs + 1
                continue
            j = int(order[self.piece])
            a, b = int(self.off[j]) + self.pos, int(self.off[j + 1])
            take = min(L - n, b - a)
            out[n:n + take] = self._data[a:a + take]
            n += take
            self.pos += take
            if a + take >= b:
                self.piece, self.pos = self.piece + 1, 0
        self._prev_last = int(out[-1])
        return out

    def passes(self) -> float:
        """Passes over this rank's share of the file so far (pieces count equally inside a pass)."""
        return self.epochs + min(1.0, self.piece / max(1, len(self._perm())))

    def state_dict(self) -> dict:
        st = {**super().state_dict(), "piece": int(self.piece)}
        if self.stride > 1:
            st["stride"], st["offset"] = self.stride, self.offset
        return st

    def load_state_dict(self, st: dict) -> None:
        if "pos" in st:
            assert (int(st.get("stride", 1)), int(st.get("offset", 0))) == (self.stride, self.offset), \
                ("a cursor of another rank or another number of ranks", st.get("stride", 1), st.get("offset", 0), self.stride, self.offset)
        super().load_state_dict(st)
        self.piece = int(st.get("piece", 0)) if "pos" in st else 0
        if "pos" not in st:
            self.epochs = 0


class RowStreamLoader:
    """Every batch row is its OWN stream of a piece-shuffled cluster file (long-context training, ``docs/LONG_FIX.md``): row b
    reads the pieces ``perm[b::B]`` of every pass (``ShuffledPieceLoader`` with stride B, offset b), so window t of row b starts
    where window t - 1 of row b ended (the usual one-token overlap) and a recurrent state can be carried from one batch to the
    next. The rows' shares of a pass are disjoint and together are every piece once. With the pieces being whole documents, a
    row is documents one after the other, each read from its first token to its last."""

    def __init__(self, part_dir: str, cluster: int, seq_len: int, batch_size: int, stride: int = 1, offset: int = 0) -> None:
        B = int(batch_size)
        self.rows = [ShuffledPieceLoader(part_dir, cluster, seq_len, 1, stride=B * int(stride), offset=int(offset) * B + b) for b in range(B)]
        self.index, self.cluster = self.rows[0].index, int(cluster)
        self.seq_len, self.batch_size = int(seq_len), B
        self.names = self.rows[0].names
        self.n_batches = 0

    def next_batch(self) -> tuple[np.ndarray, list[str]]:
        out = np.stack([r._next_window() for r in self.rows])
        self.n_batches += 1
        return out, [f"cluster{self.cluster}"] * self.batch_size

    def passes(self) -> float:
        return float(np.mean([r.passes() for r in self.rows]))

    def state_dict(self) -> dict:
        return {"partition": str(self.index.get("id", "")), "cluster": self.cluster, "row_streams": [r.state_dict() for r in self.rows], "n_batches": self.n_batches}

    def load_state_dict(self, st: dict) -> None:
        if "row_streams" not in st:                 # a parent's cursor of another loader: every row starts its share from the beginning
            return
        assert len(st["row_streams"]) == len(self.rows), ("a cursor of another number of rows", len(st["row_streams"]), len(self.rows))
        for r, x in zip(self.rows, st["row_streams"]):
            r.load_state_dict(x)
        self.n_batches = int(st.get("n_batches", 0))


def open_cluster_loader(part_dir: str, cluster: int, seq_len: int, batch_size: int, stride: int = 1, offset: int = 0) -> PartitionedClusterLoader:
    """The loader of one cluster file: in file order, or piece-shuffled per pass when the partition's index asks for it.
    ``stride`` / ``offset``: data parallel (rank ``offset`` of ``stride``); only the piece-shuffled loader can be shared."""
    import json as _json
    idx = _json.loads((Path(part_dir) / "index.json").read_text())
    if idx.get("shuffle_pieces"):
        return ShuffledPieceLoader(part_dir, cluster, seq_len, batch_size, stride=stride, offset=offset)
    if int(stride) != 1:
        raise ValueError(f"partition {part_dir} is read in file order (no shuffle_pieces): it cannot be shared by {stride} ranks")
    return PartitionedClusterLoader(part_dir, cluster, seq_len, batch_size)


class ClusterFilteredLoader:
    """Whole-model member data (the SOMA / c-BTM shape): the windows of a ``MixedLoader`` re-packed from
    the segments whose cluster label is ``cluster``.

    Segmentation and labels are the trainer's (``x = window[:, :-1]``, ``build_segments(x, segment_token,
    route_every)``, ``clusterer.label(x, seg)``). A kept segment's tokens are appended to a buffer, with a
    leading ``<|segment|>`` when the piece has none (a continuation from the previous window, or a forced
    ``route_every`` boundary), so the re-packed stream has a boundary wherever the member switches at
    inference. Windows of ``seq_len + 1`` tokens are cut from the buffer with the packer's one-token
    overlap. The state (inner loader + buffer) is serializable: a resumed member run replays the identical
    batches. Labels run on ``device`` (the clusterer is moved there): on a GPU the filter costs a few ms per
    inner batch, which matters when it reads E inner batches per emitted batch."""

    MAX_EMPTY_REFILLS = 2000

    def __init__(self, inner: MixedLoader, clusterer, cluster: int, segment_token: int, route_every: int,
                 device="cpu") -> None:
        self.inner = inner
        self.clusterer = clusterer.to(device)
        self.cluster = int(cluster)
        self.segment_token = int(segment_token)
        self.route_every = int(route_every)
        self.device = torch.device(device)
        self.seq_len, self.batch_size = int(inner.seq_len), int(inner.batch_size)
        self.names = list(inner.names)
        self._buf: list[np.ndarray] = []
        self._buf_len = 0
        self._prev_last: Optional[int] = None
        self.n_batches = self.n_inner = 0
        self.kept_tokens = self.seen_tokens = 0

    # ── filling ────────────────────────────────────────────────────────────────────────────────
    def _refill(self) -> int:
        """Pull one inner batch; append its cluster-``cluster`` segments to the buffer. Returns the tokens kept."""
        windows, _names = self.inner.next_batch()
        self.n_inner += 1
        self.seen_tokens += int(windows.shape[0] * (windows.shape[1] - 1))
        kept = 0
        for c, piece in labelled_pieces(windows, self.clusterer, self.segment_token, self.route_every, self.device, only=self.cluster):
            self._buf.append(piece)
            self._buf_len += int(piece.size)
            kept += int(piece.size)
        self.kept_tokens += kept
        return kept

    def _next_window(self) -> np.ndarray:
        L = self.seq_len + 1
        out = np.empty(L, dtype=np.int64)
        n = 0
        if self._prev_last is not None:
            out[0] = self._prev_last
            n = 1
        empty = 0
        while n < L:
            while not self._buf:
                if self._refill() == 0:
                    empty += 1
                    if empty >= self.MAX_EMPTY_REFILLS:
                        raise RuntimeError(f"cluster {self.cluster}: no segments in {empty} consecutive inner batches")
                else:
                    empty = 0
            piece = self._buf[0]
            take = min(L - n, int(piece.size))
            out[n:n + take] = piece[:take]
            n += take
            self._buf_len -= take
            if take == piece.size:
                self._buf.pop(0)
            else:
                self._buf[0] = piece[take:]
        self._prev_last = int(out[-1])
        return out

    def next_batch(self) -> tuple[np.ndarray, list[str]]:
        """Returns (windows (B, seq_len+1) int64, "cluster<k>" per row)."""
        out = np.stack([self._next_window() for _ in range(self.batch_size)])
        self.n_batches += 1
        return out, [f"cluster{self.cluster}"] * self.batch_size

    @property
    def kept_fraction(self) -> float:
        return self.kept_tokens / max(1, self.seen_tokens)

    # ── state ──────────────────────────────────────────────────────────────────────────────────
    def state_dict(self) -> dict:
        import base64
        flat = np.concatenate(self._buf).astype(np.int32) if self._buf else np.zeros(0, dtype=np.int32)
        return {"inner": self.inner.state_dict(), "cluster": self.cluster, "prev_last": self._prev_last,
                "n_batches": self.n_batches, "n_inner": self.n_inner, "kept_tokens": self.kept_tokens,
                "seen_tokens": self.seen_tokens, "buf_lens": [int(p.size) for p in self._buf],
                "buf_b64": base64.b64encode(flat.tobytes()).decode("ascii")}

    def load_state_dict(self, st: dict) -> None:
        import base64
        if "cluster" not in st:                     # a plain MixedLoader state (the seed checkpoint a member branches from):
            self.inner.load_state_dict(st)          # continue from the seed's data cursor with an empty buffer
            self._buf, self._buf_len, self._prev_last = [], 0, None
            return
        assert int(st["cluster"]) == self.cluster, (st["cluster"], self.cluster)
        self.inner.load_state_dict(st["inner"])
        self._prev_last = st["prev_last"]
        self.n_batches, self.n_inner = int(st["n_batches"]), int(st["n_inner"])
        self.kept_tokens, self.seen_tokens = int(st["kept_tokens"]), int(st["seen_tokens"])
        flat = np.frombuffer(base64.b64decode(st["buf_b64"]), dtype=np.int32).astype(np.int64)
        lens = [int(v) for v in st["buf_lens"]]
        assert sum(lens) == flat.size, (sum(lens), flat.size)
        self._buf = [p.copy() for p in np.split(flat, np.cumsum(lens)[:-1])] if lens else []
        self._buf_len = int(flat.size)
