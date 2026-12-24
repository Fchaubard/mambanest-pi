"""Tokenize streaming sources into uint32 shards (resumable).

    python -m soma_bptt.data.build_shards --out data/shards --source fineweb_edu --tokens 20000000
    python -m soma_bptt.data.build_shards --out data/shards --source fineweb2 --tokens 5000000
    python -m soma_bptt.data.build_shards --out data/shards --source code --tokens 5000000 --code_dataset stack-smol

Re-running the same command after a kill resumes from progress.json. ``--tokens`` is the target
for this source directory (complete shards + partial); ``--shard_tokens`` defaults to 1B.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from .shards import SHARD_TOKENS_DEFAULT, FLUSH_TOKENS_DEFAULT, ShardWriter
from .sources import SOURCES, iter_code_documents
from .tokenizer import get_tokenizer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="root directory; one subdirectory per source")
    ap.add_argument("--source", required=True, choices=sorted(SOURCES))
    ap.add_argument("--tokens", type=int, required=True, help="stop after this many tokens for this source")
    ap.add_argument("--shard_tokens", type=int, default=SHARD_TOKENS_DEFAULT)
    ap.add_argument("--flush_tokens", type=int, default=FLUSH_TOKENS_DEFAULT)
    ap.add_argument("--code_dataset", default="auto", choices=["auto", "github-code-clean", "starcoderdata", "stack-smol", "stack-v2"])
    ap.add_argument("--fineweb_edu_name", default="sample-10BT")
    ap.add_argument("--code_files", type=int, default=8, help="parquet files streamed from github-code-clean")
    ap.add_argument("--batch_docs", type=int, default=64, help="documents tokenized per tiktoken batch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--worker", type=int, default=-1, help="parallel build: this worker's index (fineweb_edu only); shards are numbered from worker*1000+1")
    ap.add_argument("--n_workers", type=int, default=1)
    args = ap.parse_args(argv)

    tok = get_tokenizer()
    writer = ShardWriter(f"{args.out}/{args.source}", args.source, tok.hash(), args.shard_tokens, args.flush_tokens,
                         shard_id_base=1000 * args.worker if args.worker >= 0 else 0)
    if writer.total_tokens >= args.tokens:
        print(f"{args.source}: already have {writer.total_tokens:,} tokens >= {args.tokens:,}; finalizing")
        writer.close()
        return 0
    if args.source == "fineweb_edu":
        src = SOURCES[args.source](name=args.fineweb_edu_name, seed=args.seed, worker=args.worker, n_workers=args.n_workers)
    elif args.source == "code":
        src = SOURCES[args.source](dataset=args.code_dataset, seed=args.seed, max_files=args.code_files)
    else:
        src = SOURCES[args.source](seed=args.seed)
    skip = 0
    if writer.source_state:
        src.load_state_dict(writer.source_state)
        skip = writer.docs_to_skip()
        print(f"resumed {args.source} at {writer.total_tokens:,} tokens, shard {writer.shard_id}, "
              f"{writer.docs_consumed:,} docs written; skipping {skip} docs already written")
    t0 = time.time()
    last_print = writer.total_tokens
    docs_iter = iter_code_documents(src) if args.source == "code" else iter(src)
    batch: list = []

    def flush_batch():
        nonlocal batch
        if not batch:
            return
        # cursor captured AFTER the batch was pulled from the stream but BEFORE its docs are added:
        # a writer flush in the middle of the batch stays exact via docs_to_skip() on resume.
        writer.set_source_state(src.state_dict(), docs_at_state=writer.docs_consumed)
        texts = [d.text for d in batch]
        for d, ids in zip(batch, tok.encode_batch(texts)):
            arr = np.empty(len(ids) + 2, dtype="uint32")
            arr[0] = tok.segment
            arr[1:-1] = ids
            arr[-1] = tok.eot
            writer.add_document(arr)
        batch = []

    for doc in docs_iter:
        if skip > 0:
            skip -= 1
            continue
        if doc.files is not None:
            flush_batch()
            writer.set_source_state(src.state_dict(), docs_at_state=writer.docs_consumed)
            writer.add_document(tok.encode_files(doc.files))
        else:
            batch.append(doc)
            if len(batch) >= args.batch_docs:
                flush_batch()
        if writer.total_tokens - last_print >= 1_000_000:
            last_print = writer.total_tokens
            rate = (writer.total_tokens) / max(1e-9, time.time() - t0)
            print(f"  {args.source}: {writer.total_tokens/1e6:.1f}M tokens ({rate/1e6:.2f}M tok/s)", flush=True)
        if writer.total_tokens >= args.tokens:
            break
    flush_batch()
    writer.close()
    print(f"{args.source}: done, {writer.total_tokens:,} tokens in {writer.dir}", flush=True)
    return 0


if __name__ == "__main__":
    import os
    import sys
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)        # HF streaming leaves prefetch connections that otherwise stall interpreter exit
