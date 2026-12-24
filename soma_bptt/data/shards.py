"""uint32 token shards (1B tokens each) with a per-shard document index. Resumable writer.

Layout (one directory per source, spec Appendix B ``s3://soma/data/<mix>/<source>/``)::

    <dir>/shard_0001.bin        uint32 little-endian tokens (<= shard_tokens; docs never straddle shards)
    <dir>/shard_0001.idx.npy    uint64 document start offsets + a final sentinel (= n_tokens)
    <dir>/shard_0001.json       {"n_tokens", "n_docs", "sha256", "tokenizer_hash", "complete": true, ...}
    <dir>/progress.json         writer state (partial shard + source cursor) for resume
    <dir>/index.json            list of complete shards (built on close / by build_index)

Documents arrive already framed by the tokenizer (``<|segment|> ... <|endoftext|>``).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from .tokenizer import TOKEN_DTYPE

SHARD_TOKENS_DEFAULT = 1_000_000_000      # 1B tokens = 4 GB per shard
FLUSH_TOKENS_DEFAULT = 16_000_000         # write + checkpoint progress every 16M tokens


def _sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def shard_paths(dir_: Path, shard_id: int) -> tuple[Path, Path, Path]:
    stem = dir_ / f"shard_{shard_id:04d}"
    return Path(f"{stem}.bin"), Path(f"{stem}.idx.npy"), Path(f"{stem}.json")


class ShardWriter:
    """Append framed documents; closes a shard when the next document would exceed ``shard_tokens``.

    Resume protocol: ``progress.json`` is rewritten at every flush with the current shard id, the
    number of tokens durably written to its ``.bin``, the document offsets so far and an opaque
    ``source_state`` (whatever the caller gives ``set_source_state``; for HF streaming datasets
    this is ``IterableDataset.state_dict()``). On construction a partial shard is truncated to the
    recorded token count and writing continues from there, so at most one flush of work is redone.
    """

    def __init__(self, dir_: str | os.PathLike, source: str, tokenizer_hash: str,
                 shard_tokens: int = SHARD_TOKENS_DEFAULT, flush_tokens: int = FLUSH_TOKENS_DEFAULT, shard_id_base: int = 0) -> None:
        self.dir = Path(dir_)
        self.shard_id_base = int(shard_id_base)      # parallel builders: worker w numbers its shards from w*1000 + 1 (unique names in one remote dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.source = source
        self.tokenizer_hash = tokenizer_hash
        self.shard_tokens = int(shard_tokens)
        self.flush_tokens = int(flush_tokens)
        self.progress_path = self.dir / "progress.json"
        self.buf: list[np.ndarray] = []
        self.buf_tokens = 0
        self.source_state = None
        self.source_state_docs = 0      # docs_consumed at the moment source_state was captured
        self.docs_consumed = 0          # documents added (for skip-based resume)
        self.total_tokens = 0           # tokens in complete shards + current shard
        self._restore()

    # ── resume ─────────────────────────────────────────────────────────────────────────
    def _restore(self) -> None:
        if self.progress_path.exists():
            st = json.loads(self.progress_path.read_text())
            if st.get("tokenizer_hash") not in (None, self.tokenizer_hash):
                raise RuntimeError(f"tokenizer hash mismatch in {self.progress_path}")
            self.shard_id = int(st["shard_id"])
            self.shard_written = int(st["shard_written"])          # tokens durably in the .bin
            self.doc_offsets = [int(x) for x in np.load(self.dir / "progress_offsets.npy")] if (self.dir / "progress_offsets.npy").exists() else [0]
            self.source_state = st.get("source_state")
            self.source_state_docs = int(st.get("source_state_docs", 0))
            self.docs_consumed = int(st.get("docs_consumed", 0))
            self.total_tokens = int(st.get("total_tokens", 0))
            bin_path, _, _ = shard_paths(self.dir, self.shard_id)
            if bin_path.exists():
                want = self.shard_written * np.dtype(TOKEN_DTYPE).itemsize
                if bin_path.stat().st_size != want:
                    with open(bin_path, "r+b") as f:
                        f.truncate(want)
            else:
                assert self.shard_written == 0, f"missing {bin_path} but progress says {self.shard_written} tokens"
        else:
            complete = self.list_complete()
            self.shard_id = (max(complete) + 1) if complete else self.shard_id_base + 1
            self.shard_written = 0
            self.doc_offsets = [0]
            self.total_tokens = sum(self.meta(i)["n_tokens"] for i in complete)
        self.shard_docs = len(self.doc_offsets) - 1

    def list_complete(self) -> list[int]:
        ids = []
        for p in sorted(self.dir.glob("shard_*.json")):
            try:
                if json.loads(p.read_text()).get("complete"):
                    ids.append(int(p.stem.split("_")[1]))
            except Exception:
                continue
        return ids

    def meta(self, shard_id: int) -> dict:
        return json.loads(shard_paths(self.dir, shard_id)[2].read_text())

    def set_source_state(self, state, docs_at_state: int | None = None) -> None:
        """Record the source cursor. ``docs_at_state`` = documents already added to this writer when
        the cursor was captured; on resume the caller skips ``docs_to_skip()`` documents after
        restoring the cursor, which makes mid-batch flushes exact."""
        self.source_state = state
        self.source_state_docs = self.docs_consumed if docs_at_state is None else int(docs_at_state)

    def docs_to_skip(self) -> int:
        return max(0, self.docs_consumed - self.source_state_docs)

    # ── writing ────────────────────────────────────────────────────────────────────────
    def add_document(self, ids: np.ndarray) -> None:
        ids = np.asarray(ids, dtype=TOKEN_DTYPE)
        n = int(ids.size)
        if n == 0:
            self.docs_consumed += 1
            return
        if self.shard_written + self.buf_tokens + n > self.shard_tokens and (self.shard_written + self.buf_tokens) > 0:
            self._close_shard()
        self.buf.append(ids)
        self.buf_tokens += n
        self.doc_offsets.append(self.shard_written + self.buf_tokens)
        self.shard_docs += 1
        self.docs_consumed += 1
        self.total_tokens += n
        if self.buf_tokens >= self.flush_tokens:
            self.flush()

    def flush(self) -> None:
        bin_path, _, _ = shard_paths(self.dir, self.shard_id)
        if self.buf_tokens:
            with open(bin_path, "ab") as f:
                for a in self.buf:
                    f.write(a.tobytes())
                f.flush()
                os.fsync(f.fileno())
            self.shard_written += self.buf_tokens
            self.buf, self.buf_tokens = [], 0
        np.save(self.dir / "progress_offsets.npy", np.asarray(self.doc_offsets, dtype=np.uint64))
        tmp = self.progress_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({
            "source": self.source, "tokenizer_hash": self.tokenizer_hash, "shard_id": self.shard_id,
            "shard_written": self.shard_written, "docs_consumed": self.docs_consumed,
            "source_state_docs": self.source_state_docs,
            "total_tokens": self.total_tokens, "source_state": self.source_state, "ts": time.time()}))
        os.replace(tmp, self.progress_path)

    def _close_shard(self) -> None:
        self.flush()
        bin_path, idx_path, json_path = shard_paths(self.dir, self.shard_id)
        if self.shard_written == 0:
            return
        np.save(idx_path, np.asarray(self.doc_offsets, dtype=np.uint64))
        meta = {"source": self.source, "shard_id": self.shard_id, "n_tokens": self.shard_written,
                "n_docs": self.shard_docs, "sha256": _sha256_file(bin_path), "dtype": "uint32",
                "tokenizer_hash": self.tokenizer_hash, "complete": True, "created": time.time()}
        tmp = json_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, indent=1))
        os.replace(tmp, json_path)
        self.shard_id += 1
        self.shard_written = 0
        self.doc_offsets = [0]
        self.shard_docs = 0
        self.flush()

    def close(self, finalize_partial: bool = True) -> None:
        """Finish: optionally seal the partial shard (a short last shard is fine) and build index.json."""
        if finalize_partial and (self.shard_written + self.buf_tokens) > 0:
            self._close_shard()
        else:
            self.flush()
        build_index(self.dir)
        if finalize_partial:
            for p in (self.progress_path, self.dir / "progress_offsets.npy"):
                if p.exists():
                    p.unlink()


def build_index(dir_: str | os.PathLike) -> dict:
    dir_ = Path(dir_)
    shards = []
    for p in sorted(dir_.glob("shard_*.json")):
        m = json.loads(p.read_text())
        if m.get("complete"):
            shards.append({"shard_id": m["shard_id"], "n_tokens": m["n_tokens"], "n_docs": m["n_docs"],
                           "sha256": m["sha256"], "file": shard_paths(dir_, m["shard_id"])[0].name})
    index = {"source": dir_.name, "shards": shards,
             "n_tokens": sum(s["n_tokens"] for s in shards), "n_docs": sum(s["n_docs"] for s in shards),
             "tokenizer_hash": json.loads((dir_ / f"shard_{shards[0]['shard_id']:04d}.json").read_text())["tokenizer_hash"] if shards else None}
    tmp = dir_ / "index.json.tmp"
    tmp.write_text(json.dumps(index, indent=1))
    os.replace(tmp, dir_ / "index.json")
    return index


@dataclass
class ShardReader:
    """Memory-mapped complete shard with document offsets."""
    bin_path: Path
    tokens: np.ndarray
    offsets: np.ndarray      # uint64, len n_docs + 1
    meta: dict

    @classmethod
    def open(cls, dir_: str | os.PathLike, shard_id: int, verify: bool = False) -> "ShardReader":
        bin_path, idx_path, json_path = shard_paths(Path(dir_), shard_id)
        if os.environ.get("SOMA_WAIT_SHARDS") == "1":
            # a background pull delivers shards in index order while the trainer already runs (grow_modes.sh seed):
            # downloads are renamed into place when complete, so existence means intact
            import time as _time
            waited, limit = 0.0, float(os.environ.get("SOMA_WAIT_SHARDS_SECONDS", "21600"))
            while not (bin_path.exists() and idx_path.exists() and json_path.exists()):
                if waited == 0.0:
                    print(f"[shards] waiting for shard {shard_id} of {dir_} (background pull)", flush=True)
                if waited >= limit:
                    raise RuntimeError(f"shard {shard_id} of {dir_} did not arrive within {limit:.0f} s")
                _time.sleep(10.0)
                waited += 10.0
        meta = json.loads(json_path.read_text())
        if not meta.get("complete"):
            raise RuntimeError(f"shard {shard_id} in {dir_} is not complete")
        if verify and _sha256_file(bin_path) != meta["sha256"]:
            raise RuntimeError(f"sha256 mismatch for {bin_path}")
        tokens = np.memmap(bin_path, dtype=TOKEN_DTYPE, mode="r")
        offsets = np.load(idx_path)
        assert int(offsets[-1]) == tokens.shape[0] == meta["n_tokens"], (offsets[-1], tokens.shape, meta["n_tokens"])
        return cls(bin_path, tokens, offsets, meta)

    @property
    def n_tokens(self) -> int:
        return int(self.tokens.shape[0])

    @property
    def n_docs(self) -> int:
        return int(self.offsets.shape[0] - 1)

    def doc(self, i: int) -> np.ndarray:
        return self.tokens[int(self.offsets[i]):int(self.offsets[i + 1])]

    def doc_len(self, i: int) -> int:
        return int(self.offsets[i + 1] - self.offsets[i])

    def split_point(self, holdout_frac: float) -> int:
        """First document index of the held-out tail (doc-aligned: docs starting at or after
        ``(1 - holdout_frac) * n_tokens`` are held out). Guarantees >= 1 held-out doc when n_docs > 1."""
        cut = int((1.0 - holdout_frac) * self.n_tokens)
        first = int(np.searchsorted(self.offsets[:-1], cut, side="left"))
        return min(max(first, 1), self.n_docs) if self.n_docs > 1 else self.n_docs


def iter_source_shards(dir_: str | os.PathLike) -> Iterator[int]:
    index = json.loads((Path(dir_) / "index.json").read_text())
    for s in index["shards"]:
        yield int(s["shard_id"])
