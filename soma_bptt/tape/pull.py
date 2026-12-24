"""Pull chosen shards of the corpus for the self-grep pilot, and make small source directories from them.

    python -m soma_bptt.tape.pull --data_dir /workspace/data/v4 --remote_dir data_v4 \\
        --spec "fineweb_edu_full:0,318,319;code_v4:0,61,63" --subset "fineweb_edu_full_new=fineweb_edu_full:318,319"

``--spec``: source:positions; a position is the shard's place in the source's index (0 = the shard whose held-out documents
the seed's trainer evaluates on). The source keeps its full index, so the held-out evaluation reads the same windows as the
seed's. ``--subset``: new=source:positions; a directory ``new`` with links to those shards and an index of only them: a
training source that starts at its first document (``--train_swap``), or the text the tape data is built from.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _parse(spec: str) -> list[tuple[str, list[int]]]:
    out = []
    for part in spec.split(";"):
        if part.strip():
            name, _, pos = part.strip().partition(":")
            out.append((name, [int(x) for x in pos.split(",") if x]))
    return out


def main(argv=None) -> int:
    from ..data.shards import shard_paths
    from ..infra.s3ckpt import S3Checkpoints
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--remote_dir", default="data_v4")
    ap.add_argument("--spec", default="")
    ap.add_argument("--subset", default="")
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args(argv)
    s3 = S3Checkpoints(os.environ["SOMA_S3_BUCKET"], os.environ.get("SOMA_S3_PREFIX", "mambanest"))
    root = Path(a.data_dir)
    tasks = []
    index = {}
    for name, pos in _parse(a.spec):
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "index.json").exists():
            s3.download_file(f"{a.remote_dir}/{name}/index.json", d / "index.json")
        index[name] = json.loads((d / "index.json").read_text())
        for p in pos:
            sid = int(index[name]["shards"][p]["shard_id"])
            for f in shard_paths(d, sid):
                if not f.exists():
                    tasks.append((f"{a.remote_dir}/{name}/{f.name}", f))

    def one(t):
        rel, f = t
        tmp = f.with_name(f.name + ".part")
        s3.download_file(rel, tmp)
        os.replace(tmp, f)
        return f.name, f.stat().st_size

    with ThreadPoolExecutor(max(1, a.jobs)) as ex:
        for name, size in ex.map(one, tasks):
            print(f"[pull] {name} {size / 1e9:.2f} GB", flush=True)
    for part in a.subset.split(";"):
        if not part.strip():
            continue
        new, _, rest = part.strip().partition("=")
        (name, pos), = _parse(rest)
        src, d = root / name, root / new
        d.mkdir(parents=True, exist_ok=True)
        ix = index.get(name) or json.loads((src / "index.json").read_text())
        shards = [ix["shards"][p] for p in pos]
        for s in shards:
            for f in shard_paths(src, int(s["shard_id"])):
                link = d / f.name
                if not link.exists():
                    os.symlink(f, link)
        (d / "index.json").write_text(json.dumps({"source": new, "shards": shards, "n_tokens": sum(s["n_tokens"] for s in shards),
                                                  "n_docs": sum(s["n_docs"] for s in shards), "tokenizer_hash": ix.get("tokenizer_hash"), "of": name}, indent=1))
        print(f"[pull] {new}: {len(shards)} shards of {name}, {sum(s['n_tokens'] for s in shards):,} tokens", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
