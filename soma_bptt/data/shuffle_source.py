"""A document-shuffled copy of one source (same documents, new shards), for a trainer that must see the source as a
stationary stream.

    python -m soma_bptt.data.shuffle_source --src /workspace/data/v4/target_pool --out /workspace/data/v4/target_pool_shuf --seed 0

Why: a source built from separate collections arrives collection by collection (the target pool: 20 shards of 0.3B to
1.0B tokens, each one kind of text). A decay branch that reads 10% more tokens then covers one to three collections,
and the model it leaves is tilted to them (docs/PLAN.md, decay probes of 2026-11-11).

The copy keeps the held-out split: a document held out in the source (``ShardReader.split_point``) is held out in the
copy, and a training document stays a training document. Each new shard is ``[training documents][held-out documents]``
with the split point of the reader exactly between the two, which the tool checks on the files it wrote. A document that
cannot be placed without breaking that rule is dropped and counted (a handful at most).
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from pathlib import Path

import numpy as np

from .shards import ShardReader, _sha256_file, build_index, iter_source_shards, shard_paths
from .tokenizer import TOKEN_DTYPE


def _split_of(lengths: np.ndarray, holdout_frac: float) -> int:
    """``ShardReader.split_point`` for a shard whose documents have these lengths, in this order."""
    n_docs, n_tokens = int(lengths.size), int(lengths.sum())
    if n_docs <= 1:
        return n_docs
    starts = np.concatenate([[0], np.cumsum(lengths[:-1])]).astype(np.uint64)
    first = int(np.searchsorted(starts, int((1.0 - holdout_frac) * n_tokens), side="left"))
    return min(max(first, 1), n_docs)


def _checksum(reader: ShardReader, lo: int, hi: int) -> tuple[int, int, int]:
    """(documents, tokens, sum of the documents' CRC32) of documents lo..hi-1: the same for any order of the same documents."""
    crc = 0
    for i in range(lo, hi):
        crc += zlib.crc32(reader.doc(i).tobytes())
    return hi - lo, int(reader.offsets[hi] - reader.offsets[lo]), crc


def shuffle_source(src: str | os.PathLike, out: str | os.PathLike, seed: int = 0, n_shards: int = 0, holdout_frac: float = 0.01,
                   verify: bool = True) -> dict:
    src, out = Path(src), Path(out)
    assert not (out / "index.json").exists(), f"{out} already holds a source"
    out.mkdir(parents=True, exist_ok=True)
    src_index = json.loads((src / "index.json").read_text())
    readers = [ShardReader.open(src, sid) for sid in iter_source_shards(src)]
    S = int(n_shards) or len(readers)
    # the document table: (reader, document, length) of the training and the held-out documents
    tabs = {"train": [], "hold": []}
    for k, r in enumerate(readers):
        cut, lens = r.split_point(holdout_frac), np.diff(r.offsets).astype(np.int64)
        for name, lo, hi in (("train", 0, cut), ("hold", cut, r.n_docs)):
            tabs[name].append(np.stack([np.full(hi - lo, k, dtype=np.int64), np.arange(lo, hi, dtype=np.int64), lens[lo:hi]], axis=1))
    rng = np.random.default_rng(seed)
    train = np.concatenate(tabs["train"]); train = train[rng.permutation(len(train))]
    hold = np.concatenate(tabs["hold"]); hold = hold[rng.permutation(len(hold))]
    T, H = int(train[:, 2].sum()), int(hold[:, 2].sum())
    print(f"{src.name}: {len(train):,} training documents ({T:,} tokens), {len(hold):,} held out ({H:,} tokens), {len(readers)} shards -> {S}", flush=True)

    # plan: held-out documents are dealt round-robin; a shard takes training documents in proportion to its held-out tokens,
    # then documents move until the reader's split point falls exactly between the two groups
    plan, ptr, dropped = [], 0, {"train": 0, "hold": 0}
    for j in range(S):
        h = hold[j::S]
        quota = T * int(h[:, 2].sum()) / max(H, 1) if H else T / S
        end = ptr
        if j == S - 1:
            end = len(train)
        else:
            csum = np.cumsum(train[ptr:, 2])
            end = ptr + min(int(np.searchsorted(csum, quota, side="left")) + 1, len(csum))
        for _ in range(100_000):
            n_t = end - ptr
            split = _split_of(np.concatenate([train[ptr:end, 2], h[:, 2]]), holdout_frac)
            if split == n_t or len(h) == 0:
                break
            if split > n_t:                       # held-out documents would be read as training text: more training text, or fewer held out
                if end < len(train):
                    end += 1
                else:
                    h = h[1:]; dropped["hold"] += 1
            else:                                 # training documents in the held-out tail: back to the next shard (the last one drops them)
                end -= 1
                if j == S - 1:
                    dropped["train"] += 1
        else:
            raise RuntimeError(f"shard {j}: no exact split")
        plan.append((train[ptr:end], h))
        ptr = end

    tok_hash = src_index.get("tokenizer_hash")
    sums = {"train": [0, 0, 0], "hold": [0, 0, 0]}
    t0 = time.time()
    sid = 0
    for t, h in plan:
        if len(t) + len(h) == 0:                 # only on toy sources: more shards than documents
            continue
        sid += 1
        bin_path, idx_path, json_path = shard_paths(out, sid)
        offsets, n = [0], 0
        with open(bin_path, "wb", buffering=1 << 24) as f:
            for name, tab in (("train", t), ("hold", h)):
                for k, d, ln in tab:
                    b = readers[int(k)].doc(int(d)).tobytes()
                    f.write(b)
                    n += int(ln)
                    offsets.append(n)
                    s = sums[name]; s[0] += 1; s[1] += int(ln); s[2] += zlib.crc32(b)
        np.save(idx_path, np.asarray(offsets, dtype=np.uint64))
        meta = {"source": out.name, "shard_id": sid, "n_tokens": n, "n_docs": len(offsets) - 1, "sha256": _sha256_file(bin_path),
                "dtype": np.dtype(TOKEN_DTYPE).name, "tokenizer_hash": tok_hash, "complete": True, "created": time.time(),
                "n_train_docs": int(len(t))}
        json_path.write_text(json.dumps(meta, indent=1))
        print(f"  shard {sid}: {len(t):,} + {len(h):,} documents, {n:,} tokens ({time.time() - t0:.0f} s)", flush=True)
    index = build_index(out)
    index.update({"shuffled_from": src.name, "shuffle_seed": int(seed), "holdout_frac": holdout_frac, "dropped_docs": dropped,
                  "source_n_tokens": int(src_index["n_tokens"]), "source_n_docs": int(src_index["n_docs"])})
    (out / "index.json").write_text(json.dumps(index, indent=1))

    report = {"out": str(out), "shards": sid, "n_tokens": index["n_tokens"], "n_docs": index["n_docs"], "dropped": dropped,
              "train": sums["train"][:2], "hold": sums["hold"][:2]}
    if verify:
        # read the copy back the way the trainer does: each split of the copy holds exactly the documents written for it,
        # and (nothing dropped) exactly the documents of that split in the source
        got = {"train": [0, 0, 0], "hold": [0, 0, 0]}
        for sid in iter_source_shards(out):
            r = ShardReader.open(out, sid, verify=True)
            cut = r.split_point(holdout_frac)
            assert cut == r.meta["n_train_docs"], (sid, cut, r.meta["n_train_docs"])
            for name, lo, hi in (("train", 0, cut), ("hold", cut, r.n_docs)):
                for i, v in enumerate(_checksum(r, lo, hi)):
                    got[name][i] += v
        assert got == sums, (got, sums)
        want = {"train": [0, 0, 0], "hold": [0, 0, 0]}
        for r in readers:
            cut = r.split_point(holdout_frac)
            for name, lo, hi in (("train", 0, cut), ("hold", cut, r.n_docs)):
                for i, v in enumerate(_checksum(r, lo, hi)):
                    want[name][i] += v
        for name in ("train", "hold"):
            if dropped[name] == 0:
                assert got[name] == want[name], (name, got[name], want[name])
            else:
                assert got[name][0] == want[name][0] - dropped[name] and got[name][1] < want[name][1], (name, got[name], want[name])
        report["verified"] = True
    print(json.dumps(report), flush=True)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="directory of the source (index.json and its shards, all present)")
    ap.add_argument("--out", required=True, help="directory of the copy; its name is the new source name")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=0, help="shards of the copy (0 = as many as the source)")
    ap.add_argument("--holdout_frac", type=float, default=0.01, help="the trainer's --holdout_frac")
    ap.add_argument("--verify", type=int, default=1)
    a = ap.parse_args(argv)
    shuffle_source(a.src, a.out, a.seed, a.n_shards, a.holdout_frac, bool(a.verify))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
