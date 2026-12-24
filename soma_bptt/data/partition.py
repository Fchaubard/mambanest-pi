"""One-pass partition of the training stream by cluster (phase B at large N).

``ClusterFilteredLoader`` re-reads the whole inner stream for every member and keeps 1/N of it, so a members job at N
assemblies reads N times the corpus (N = 64 and 256 did not finish at the 4M rung). This script reads the inner stream
ONCE, labels every segment with the fitted ``SegmentClusterer`` and appends each cluster's re-packed pieces (the
``labelled_pieces`` rule shared with the filtered loader) to that cluster's own uint32 file. ``PartitionedClusterLoader``
then reads one file per member and emits exactly the windows the filtered loader would have emitted.

    python -m soma_bptt.data.partition --data_dir DATA --mix fineweb_edu:0.7,fineweb2:0.2,code:0.1 \\
        --cluster_file clusters_k64.pt --seq_len 8192 --batch_size 8 --seed 1 \\
        --from_state SEED_STEP/state.json --tokens_per_cluster 32000000 --out PART_DIR --device cuda

``--from_state``: the seed checkpoint's ``state.json`` (its ``data`` entry is the loader cursor every member branches from);
``--seed`` / ``--batch_size`` / ``--seq_len`` must be the members' own (they define the inner stream). With
``--tokens_per_cluster 0 --max_tokens D_B`` (the ladder's definition: the same phase-B data D_B split over N) the pass
reads D_B tokens once and every cluster keeps its natural share; nearest-centroid labels are far from balanced on the
stream (K = 64 on corpus A: smallest cluster 0.04% of the tokens, median 1.6%), so equal per-cluster targets would need
many passes for the smallest clusters.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .cluster import SEGMENT_TOKEN, SegmentClusterer
from .packing import MixedLoader, SourceSpec, labelled_pieces


def parse_mix(mix: str, data_dir: str) -> list[SourceSpec]:
    out = []
    for part in mix.split(","):
        name, _, w = part.strip().partition(":")
        d = Path(data_dir) / name
        if not (d / "index.json").exists():
            raise FileNotFoundError(f"no index.json for source {name} in {d}")
        out.append(SourceSpec(name, str(d), float(w or 1.0)))
    return out


def partition(loader, clusterer, out_dir: str, tokens_per_cluster: int, segment_token: int, route_every: int,
              device="cpu", max_tokens: int = 0, flush_tokens: int = 1 << 22, meta: dict | None = None, log_every: float = 60.0) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    K = int(clusterer.K)
    files = [open(out / f"cluster_{k:05d}.bin", "wb") for k in range(K)]
    bufs: list[list[np.ndarray]] = [[] for _ in range(K)]
    buf_tok = np.zeros(K, dtype=np.int64)
    tokens = np.zeros(K, dtype=np.int64)
    seen = n_inner = 0
    t0 = t_log = time.time()
    clusterer = clusterer.to(device)

    def flush(k: int) -> None:
        if bufs[k]:
            np.concatenate(bufs[k]).astype(np.uint32).tofile(files[k])
            bufs[k].clear()
            buf_tok[k] = 0

    assert tokens_per_cluster > 0 or max_tokens > 0, "set --tokens_per_cluster or --max_tokens"
    while tokens_per_cluster <= 0 or tokens.min() < tokens_per_cluster:
        if max_tokens and seen >= max_tokens:
            if tokens_per_cluster > 0:
                print(f"[partition] stopped at --max_tokens {max_tokens:,}; smallest cluster has {int(tokens.min()):,} tokens", flush=True)
            break
        windows, _ = loader.next_batch()
        n_inner += 1
        seen += int(windows.shape[0] * (windows.shape[1] - 1))
        for c, piece in labelled_pieces(windows, clusterer, segment_token, route_every, device):
            bufs[c].append(piece)
            buf_tok[c] += piece.size
            tokens[c] += piece.size
            if buf_tok[c] >= flush_tokens:
                flush(c)
        if time.time() - t_log > log_every:
            t_log = time.time()
            print(f"[partition] {seen / 1e9:.2f}B tokens read in {t_log - t0:.0f}s; per cluster min {int(tokens.min()):,} "
                  f"median {int(np.median(tokens)):,} max {int(tokens.max()):,}", flush=True)
    for k in range(K):
        flush(k)
        files[k].close()
    index = {"K": K, "tokens": [int(t) for t in tokens], "seen_tokens": int(seen), "n_inner_batches": int(n_inner),
             "tokens_per_cluster_target": int(tokens_per_cluster), "segment_token": int(segment_token),
             "route_every": int(route_every), "seconds": round(time.time() - t0, 1), **(meta or {})}
    index["id"] = hashlib.sha256(json.dumps({k: v for k, v in index.items() if k != "seconds"}, sort_keys=True).encode()).hexdigest()[:16]
    (out / "index.json").write_text(json.dumps(index, indent=1))
    return index


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--mix", default="fineweb_edu:0.7,fineweb2:0.2,code:0.1")
    ap.add_argument("--cluster_file", required=True)
    ap.add_argument("--seq_len", type=int, default=8192)
    ap.add_argument("--batch_size", type=int, default=8, help="the members' inner batch size (defines the inner stream)")
    ap.add_argument("--seed", type=int, default=1, help="the members' --seed (defines the inner stream)")
    ap.add_argument("--holdout_frac", type=float, default=0.01)
    ap.add_argument("--from_state", default="", help="seed checkpoint state.json: start from its data cursor")
    ap.add_argument("--tokens_per_cluster", type=int, default=0,
                    help="stop when every cluster has this many tokens; 0 = read exactly --max_tokens once (the fixed-D_B ladder: each cluster keeps its natural share)")
    ap.add_argument("--max_tokens", type=int, default=0)
    ap.add_argument("--segment_token", type=int, default=SEGMENT_TOKEN)
    ap.add_argument("--route_every", type=int, default=1024)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    loader = MixedLoader(parse_mix(a.mix, a.data_dir), a.seq_len, a.batch_size, "train", a.seed, a.holdout_frac)
    if a.from_state:
        loader.load_state_dict(json.loads(Path(a.from_state).read_text())["data"])
    clusterer = SegmentClusterer.load(a.cluster_file, a.device)
    cf = hashlib.sha256(Path(a.cluster_file).read_bytes()).hexdigest()[:16]
    meta = {"mix": a.mix, "seq_len": a.seq_len, "batch_size": a.batch_size, "seed": a.seed, "holdout_frac": a.holdout_frac,
            "from_state": a.from_state, "cluster_file_sha": cf}
    idx = partition(loader, clusterer, a.out, a.tokens_per_cluster, a.segment_token, a.route_every, a.device, a.max_tokens, meta=meta)
    print(f"[partition] done: K={idx['K']}, {idx['seen_tokens']:,} tokens read once, per cluster {min(idx['tokens']):,}-{max(idx['tokens']):,}, "
          f"{idx['seconds']}s -> {a.out} (id {idx['id']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
