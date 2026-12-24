"""Push / pull tokenized shards to Wasabi (spec Appendix B: ``s3://<bucket>/<prefix>/data/<source>/shard_*.bin``).

    python -m soma_bptt.data.sync push --data_dir data/shards --sources fineweb_edu,fineweb2,code
    python -m soma_bptt.data.sync pull --data_dir /workspace/data/shards --sources fineweb_edu,fineweb2,code

Pull verifies sha256 against index.json and skips shards already present and intact (so a job restarted
on a new spot instance only downloads what its local NVMe lacks). Credentials from the environment only.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Optional

from ..infra.s3ckpt import S3Checkpoints, _sha256


def push(s3: S3Checkpoints, data_dir: Path, sources: list[str], remote_dir: str = "data", index_name: str = "index.json") -> None:
    """``index_name``: a parallel builder uploads its index as index_w<k>.json; ``merge`` combines them into index.json."""
    for src in sources:
        d = data_dir / src
        index = json.loads((d / "index.json").read_text())
        for sh in index["shards"]:
            for name in (sh["file"], sh["file"].replace(".bin", ".idx.npy"), sh["file"].replace(".bin", ".json")):
                s3.upload_file(d / name, f"{remote_dir}/{src}/{name}")
                print(f"  pushed {remote_dir}/{src}/{name}", flush=True)
        s3.upload_file(d / "index.json", f"{remote_dir}/{src}/{index_name}")
        print(f"{src}: {index['n_tokens']:,} tokens in {len(index['shards'])} shards pushed")


def merge(s3: S3Checkpoints, sources: list[str], remote_dir: str = "data", shuffle_seed: int = -1) -> None:
    """Combine the per-worker index_w*.json of a parallel build into one index.json (shards sorted by id, totals summed)."""
    for src in sources:
        prefix = f"{remote_dir}/{src}/"
        names = sorted(k.split("/")[-1] for k in s3.list_keys(prefix) if k.split("/")[-1].startswith("index_w") and k.endswith(".json"))
        parts = [s3.read_json(prefix + n) for n in names]
        shards = sorted((sh for p in parts for sh in p["shards"]), key=lambda sh: sh["shard_id"])
        if shuffle_seed >= 0:
            # builders take contiguous file ranges (crawl order): a fixed permutation of the shards makes the stream stationary
            import random as _random
            _random.Random(shuffle_seed).shuffle(shards)
        ids = [sh["shard_id"] for sh in shards]
        assert len(ids) == len(set(ids)), "duplicate shard ids across workers"
        hashes = {p["tokenizer_hash"] for p in parts if p.get("tokenizer_hash")}
        assert len(hashes) <= 1, hashes
        index = {"source": src, "shards": shards, "n_tokens": sum(sh["n_tokens"] for sh in shards), "n_docs": sum(sh["n_docs"] for sh in shards),
                 "tokenizer_hash": next(iter(hashes), None), "workers": names, "shuffle_seed": shuffle_seed}
        s3.write_json(prefix + "index.json", index)
        print(f"{src}: merged {len(names)} worker indexes -> {index['n_tokens']:,} tokens in {len(shards)} shards ({remote_dir}/{src}/index.json)")


def cursor_positions(state: dict) -> dict[str, int]:
    """Per source, the position in the index of the first shard a trainer resumed from this checkpoint state will read
    (the smallest ``shard_pos`` over the ranks' data cursors)."""
    out: dict[str, int] = {}
    for rank in state.get("data_ranks") or [state["data"]]:
        for src, pk in rank["packers"].items():
            pos = int(pk["docs"]["shard_pos"])
            out[src] = min(out.get(src, pos), pos)
    return out


def pull(s3: S3Checkpoints, data_dir: Path, sources: list[str], remote_dir: str = "data", first: int = 0,
         start: Optional[dict[str, int]] = None) -> None:
    """``first`` > 0: only the first ``first`` shards of every source (a trainer can start on them while a second, full
    pull runs in the background; ``SOMA_WAIT_SHARDS=1`` makes the reader wait for a shard that has not arrived). Shards are
    pulled round-robin over the sources in index order, sidecars before the .bin, so the reader never sees a .bin alone.
    ``start`` (source -> index position, see ``cursor_positions``): a full pull begins at that position of each source."""
    plans = []
    for src in sources:
        d = data_dir / src
        d.mkdir(parents=True, exist_ok=True)
        s3.download_file(f"{remote_dir}/{src}/index.json", d / "index.json")
        index = json.loads((d / "index.json").read_text())
        shards = index["shards"][:first] if first and first > 0 else index["shards"]
        if start and not first:
            # a trainer that resumes from a checkpoint reads from its cursor on: those shards first, the ones behind it last
            pos = max(0, min(int(start.get(src, 0)), len(shards)))
            shards = shards[pos:] + shards[:pos]
        plans.append((src, d, index, list(shards)))
    depth = max((len(p[3]) for p in plans), default=0)
    tasks = [(src, d, shards[i]) for i in range(depth) for src, d, index, shards in plans if i < len(shards)]

    def one(task) -> None:
        src, d, sh = task
        bin_path = d / sh["file"]
        for ext in (".idx.npy", ".json"):
            name = sh["file"].replace(".bin", ext)
            if not (d / name).exists():
                s3.download_file(f"{remote_dir}/{src}/{name}", d / name)
        if bin_path.exists() and (first or _sha256(bin_path) == sh["sha256"]):
            print(f"  {src}/{sh['file']} present", flush=True)
        else:
            s3.download_file(f"{remote_dir}/{src}/{sh['file']}", bin_path)
            if os.environ.get("SOMA_PULL_VERIFY", "1") == "1" and _sha256(bin_path) != sh["sha256"]:
                raise RuntimeError(f"sha256 mismatch after download: {bin_path}")
            print(f"  pulled {src}/{sh['file']}", flush=True)

    # SOMA_PULL_JOBS shards at a time (default 1: strictly in order). One stream from Wasabi gives about 90 MB/s whatever the
    # host's line (2026-11-10), so a 1.6 TB corpus needs several; tasks start in index order, so the first shards still land first.
    jobs = max(1, int(os.environ.get("SOMA_PULL_JOBS", "1")))
    if jobs == 1:
        for t in tasks:
            one(t)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            list(ex.map(one, tasks))
    for src, d, index, shards in plans:
        print(f"{src}: {sum(sh['n_tokens'] for sh in shards):,} tokens ready in {d} ({len(shards)} of {len(index['shards'])} shards)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["push", "pull", "merge"])
    ap.add_argument("--index_name", default="index.json", help="push: upload the index under this name (parallel builders: index_w<k>.json)")
    ap.add_argument("--data_dir", default="", help="push/pull: the local shard root (merge does not need it)")
    ap.add_argument("--sources", default="fineweb_edu,fineweb2,code")
    ap.add_argument("--s3_bucket", default=os.environ.get("SOMA_S3_BUCKET", ""))
    ap.add_argument("--s3_prefix", default=os.environ.get("SOMA_S3_PREFIX", "soma-bptt"))
    ap.add_argument("--remote_dir", default="data", help="directory under the prefix (data = the M0 corpus, data_v2 = the M1 corpus)")
    ap.add_argument("--first", type=int, default=0, help="pull: only the first N shards of every source")
    ap.add_argument("--shuffle_seed", type=int, default=-1, help="merge: permute the shard order with this seed (-1 = sorted by id)")
    ap.add_argument("--start_state", default="", help="pull: state.json of the checkpoint the trainer resumes from; its shards come first")
    args = ap.parse_args()
    if not args.s3_bucket:
        raise SystemExit("set SOMA_S3_BUCKET or pass --s3_bucket")
    s3 = S3Checkpoints(args.s3_bucket, args.s3_prefix)
    if args.cmd == "push":
        push(s3, Path(args.data_dir), args.sources.split(","), args.remote_dir, args.index_name)
    elif args.cmd == "pull":
        start = cursor_positions(json.loads(Path(args.start_state).read_text())) if args.start_state else None
        if start:
            print(f"pull order starts at the checkpoint's cursors: {start}", flush=True)
        pull(s3, Path(args.data_dir), args.sources.split(","), args.remote_dir, args.first, start)
    else:
        merge(s3, args.sources.split(","), args.remote_dir, args.shuffle_seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
