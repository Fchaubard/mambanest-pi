"""Tokenize the data_v4 sources into uint32 shards (resumable, one process per worker).

    python -m soma_bptt.data.build_v4 --out data/shards_v4 --source fineweb_edu_full --tokens 9400000000 --worker 3 --n_workers 30
    python -m soma_bptt.data.build_v4 --out data/shards_v4 --source target_pool --tokens 1000000000000 --exclude data/target/exclude.json
    python -m soma_bptt.data.build_v4 --source math_v4 --dry_rows 2000                       # sizing: no shard is written

``--tokens`` is the target of THIS process (a launcher gives each of n workers total / n). Worker ``w`` reads the
parquet files ``order[w::n]`` of the source (disjoint; see sources_v4) and numbers its shards from ``w * 1000 + 1``, so
the shards of every worker can live in one remote directory ``data_v4/<source>/``. Two workers on ONE machine must not
share a local directory (``progress.json`` is per directory): pass ``--worker_subdir``.

Plain text is encoded as ``<|segment|> text <|endoftext|>``, a repo-level code document as one ``<|segment|>`` per
file, and a conversation with ``chatfmt`` (roles, tool calls and tool results as control tokens).

Re-running the same command after a kill resumes from ``progress.json``: the source cursor is captured before each
batch is pulled, so nothing is lost and nothing is written twice.

``--dry_rows N`` reads N rows of one file of every component (from the middle of the file), tokenizes them and prints
tokens per row, rows per second and the estimated total tokens of the component (tokens per row x rows per byte of that
file x the bytes of all its files).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from .chatfmt import ExclusionList, encode_conversations
from .shards import FLUSH_TOKENS_DEFAULT, SHARD_TOKENS_DEFAULT, ShardWriter
from .sources import Document, _hf_token
from .sources_v4 import SOURCES_V4, TARGET_TOKENS, ChatDocument, V4Source, component_files
from .tokenizer import TOKEN_DTYPE, get_tokenizer

BATCH_CHARS = 16_000_000        # a batch is closed at --batch_docs documents or this many characters (whole books are big)


def doc_chars(doc: Document) -> int:
    if isinstance(doc, ChatDocument):
        return sum(len(t.content) + sum(len(c) for c in t.tool_calls) for t in doc.turns)
    if doc.files is not None:
        return sum(len(f) for f in doc.files)
    return len(doc.text)


def encode_documents(docs: Sequence[Document], tok=None) -> list[np.ndarray]:
    """Framed uint32 token arrays, one per document, in order."""
    tok = tok or get_tokenizer()
    out: list[Optional[np.ndarray]] = [None] * len(docs)
    chat_i = [i for i, d in enumerate(docs) if isinstance(d, ChatDocument)]
    text_i = [i for i, d in enumerate(docs) if not isinstance(d, ChatDocument) and d.files is None]
    if chat_i:
        for i, (ids, _mask) in zip(chat_i, encode_conversations([docs[i].turns for i in chat_i], tok)):
            out[i] = ids
    if text_i:
        for i, ids in zip(text_i, tok.encode_batch([docs[i].text for i in text_i])):
            arr = np.empty(len(ids) + 2, dtype=TOKEN_DTYPE)
            arr[0] = tok.segment
            arr[1:-1] = ids
            arr[-1] = tok.eot
            out[i] = arr
    for i, d in enumerate(docs):
        if out[i] is None:
            out[i] = tok.encode_files(d.files)
    return out          # type: ignore[return-value]


def batches(docs: Iterable[Document], batch_docs: int, batch_chars: int = BATCH_CHARS):
    batch, chars = [], 0
    for d in docs:
        batch.append(d)
        chars += doc_chars(d)
        if len(batch) >= batch_docs or chars >= batch_chars:
            yield batch
            batch, chars = [], 0
    if batch:
        yield batch


def make_source(args, exclusion: Optional[ExclusionList]) -> V4Source:
    kw = dict(worker=args.worker, n_workers=args.n_workers, exclusion=exclusion, fetch=args.fetch, seed=args.seed,
              scratch=args.scratch, components=args.components.split(",") if args.components else None)
    if args.source == "target_pool":
        kw["allow_unfiltered"] = args.allow_unfiltered
        if args.pool_languages is not None:
            kw["languages"] = tuple(x for x in args.pool_languages.split(",") if x)
    if args.source == "code_v4" and args.code_langs:
        kw["langs"] = tuple(args.code_langs.split(","))
    return SOURCES_V4[args.source](**kw)


# ── sizing ─────────────────────────────────────────────────────────────────────────────────
def dry_run(src: V4Source, n_rows: int, tok=None, batch_docs: int = 64) -> list[dict]:
    """Read ``n_rows`` rows of one file per component; return one record per component."""
    tok = tok or get_tokenizer()
    out = []
    for ci, c in enumerate(src.components):
        rec = {"source": src.name, "component": c.name, "repo": c.repo, "licence": c.licence, "token_in_env": bool(_hf_token())}
        try:
            files = component_files(c)
            mine = [f for f in src.files if f[0] == ci]
            rec["files"], rec["bytes"] = len(files), sum(s for _, s in files)
            if not mine:
                rec["error"] = "no file of this component in this worker's list"
                out.append(rec)
                continue
            _, path, size = mine[0]
            t0 = time.time()
            meta = src.file_meta(c, path)
            before = dict(src.stats)
            rows_seen = 0

            def counted():
                nonlocal rows_seen
                for row in itertools.islice(src.rows(c, path, start_group=meta["num_row_groups"] // 2), n_rows):
                    rows_seen += 1
                    yield row

            n_docs = n_tok = 0
            kept = (d for d in src.map_rows(c, counted()) if src.keep(d))
            for batch in batches(kept, batch_docs):
                for arr in encode_documents(batch, tok):
                    n_docs += 1
                    n_tok += int(arr.size)
            dt = time.time() - t0
            rows = max(1, rows_seen)
            bytes_per_row = size / max(1, meta["num_rows"])
            rec.update({
                "file": path, "file_rows": meta["num_rows"], "rows_read": rows_seen, "docs": n_docs, "tokens": n_tok,
                "tokens_per_row": n_tok / rows, "tokens_per_doc": n_tok / max(1, n_docs), "rows_per_s": rows / dt,
                "tokens_per_s": n_tok / dt, "seconds": dt, "streamed_without_token": not _hf_token(),
                "est_rows": rec["bytes"] / bytes_per_row, "est_tokens": n_tok / rows * rec["bytes"] / bytes_per_row,
                "dropped": {k: v - before.get(k, 0) for k, v in src.stats.items() if k != "rows" and v - before.get(k, 0)},
            })
        except Exception as e:      # a gated or missing repository must not stop the other components
            rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        out.append(rec)
        if "error" in rec:
            print(f"  {src.name}/{c.name}: ERROR {rec['error']}", flush=True)
        else:
            print(f"  {src.name}/{c.name}: {rec['rows_read']} rows -> {rec['docs']} docs, {rec['tokens_per_row']:.0f} tok/row, "
                  f"{rec['rows_per_s']:.0f} rows/s, {rec['tokens_per_s'] / 1e6:.2f}M tok/s, files {rec['files']} "
                  f"({rec['bytes'] / 1e9:.1f} GB), est {rec['est_tokens'] / 1e9:.2f}B tokens", flush=True)
    return out


# ── the build ──────────────────────────────────────────────────────────────────────────────
def build(args) -> int:
    tok = get_tokenizer()
    exclusion = ExclusionList.load(args.exclude) if args.exclude else None
    src = make_source(args, exclusion)
    if args.dry_rows:
        recs = dry_run(src, args.dry_rows, tok, args.batch_docs)
        total = sum(r.get("est_tokens", 0) for r in recs)
        print(f"{args.source}: estimated {total / 1e9:.2f}B tokens available (target {TARGET_TOKENS[args.source] / 1e9:.0f}B)", flush=True)
        if args.dry_json:
            Path(args.dry_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.dry_json).write_text(json.dumps(recs, indent=1))
        return 0
    if not args.out or args.tokens is None:
        raise SystemExit("--out and --tokens are required for a build")
    out_dir = Path(args.out) / args.source
    if args.worker_subdir and args.worker >= 0:
        out_dir = out_dir / f"w{args.worker:03d}"
    writer = ShardWriter(out_dir, args.source, tok.hash(), args.shard_tokens, args.flush_tokens,
                         shard_id_base=1000 * args.worker if args.worker >= 0 else 0)
    print(f"build_v4 {json.dumps(src.describe())}", flush=True)
    if writer.total_tokens >= args.tokens:
        print(f"{args.source}: already have {writer.total_tokens:,} tokens >= {args.tokens:,}; finalizing")
        writer.close()
        return 0
    cursor_path = out_dir / (f"source_cursor_w{args.worker:03d}.json" if args.worker >= 0 else "source_cursor.json")
    skip = 0
    if writer.source_state:
        src.load_state_dict(writer.source_state)
        skip = writer.docs_to_skip()
        print(f"resumed {args.source} at {writer.total_tokens:,} tokens, shard {writer.shard_id}, file {src.cursor['file_idx']}/"
              f"{len(src.files)}; skipping {skip} documents already written", flush=True)
    elif writer.total_tokens > 0:
        # a finished build asked for more tokens: ShardWriter drops progress.json when it seals, so the cursor of the
        # finished run is kept beside the shards. Without it the source would start again and write every document twice.
        if not cursor_path.exists():
            raise SystemExit(f"{out_dir} holds {writer.total_tokens:,} tokens but no {cursor_path.name}: cannot extend it without duplicates")
        src.load_state_dict(json.loads(cursor_path.read_text())["source_state"])
        print(f"extending {args.source} from {writer.total_tokens:,} tokens, file {src.cursor['file_idx']}/{len(src.files)}", flush=True)
    t0, start_tokens, last_print = time.time(), writer.total_tokens, writer.total_tokens
    it = iter(src)
    done = False
    while not done:
        state_before, docs_before = src.state_dict(), writer.docs_consumed - skip
        batch, chars = [], 0
        for doc in it:
            batch.append(doc)
            chars += doc_chars(doc)
            if len(batch) >= args.batch_docs or chars >= BATCH_CHARS:
                break
        else:
            done = True
        if not batch:
            break
        # the cursor is the one captured BEFORE this batch was pulled; ``docs_at_state`` counts the documents written
        # before it. After a kill the batch is read again and ``docs_to_skip()`` of its documents are passed over.
        writer.set_source_state(state_before, docs_at_state=docs_before)
        todo = batch[skip:] if skip else batch
        skip = max(0, skip - len(batch))
        for arr in encode_documents(todo, tok):
            writer.add_document(arr)
        if writer.total_tokens - last_print >= args.print_every:
            last_print = writer.total_tokens
            rate = (writer.total_tokens - start_tokens) / max(1e-9, time.time() - t0)
            print(f"  {args.source}: {writer.total_tokens / 1e6:.1f}M tokens ({rate / 1e6:.2f}M tok/s), file "
                  f"{src.cursor['file_idx'] + 1}/{len(src.files)}", flush=True)
        if writer.total_tokens >= args.tokens:
            break
    cursor_path.write_text(json.dumps({"source_state": src.state_dict(), "docs_consumed": writer.docs_consumed, "tokens": writer.total_tokens}))
    writer.close()
    stats = {"source": args.source, "worker": args.worker, "n_workers": args.n_workers, "tokens": writer.total_tokens,
             "docs": writer.docs_consumed, "seconds": time.time() - t0, "exhausted": done, "plan": src.describe(),
             "source_stats": dict(src.stats), "exclusion_stats": dict(exclusion.stats) if exclusion is not None else None,
             "exclude_file": args.exclude}
    name = f"build_stats_w{args.worker:03d}.json" if args.worker >= 0 else "build_stats.json"
    (out_dir / name).write_text(json.dumps(stats, indent=1))
    print(f"{args.source}: done, {writer.total_tokens:,} tokens in {writer.dir} (source exhausted: {done}); "
          f"dropped {dict((k, v) for k, v in src.stats.items() if k.startswith(('excluded', 'dropped')))}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, choices=sorted(SOURCES_V4))
    ap.add_argument("--out", help="root directory; one subdirectory per source")
    ap.add_argument("--tokens", type=int, help="stop this process after this many tokens")
    ap.add_argument("--shard_tokens", type=int, default=SHARD_TOKENS_DEFAULT)
    ap.add_argument("--flush_tokens", type=int, default=FLUSH_TOKENS_DEFAULT)
    ap.add_argument("--worker", type=int, default=-1, help="this worker's index; shards are numbered from worker*1000+1")
    ap.add_argument("--n_workers", type=int, default=1)
    ap.add_argument("--worker_subdir", action="store_true", help="write to <out>/<source>/w<worker> (several workers on one machine)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the file order (must be the same for every worker)")
    ap.add_argument("--components", default="", help="comma list: only these components of the source")
    ap.add_argument("--exclude", default="", help="exclude.json of the TARGET sets (required for target_pool)")
    ap.add_argument("--allow_unfiltered", action="store_true", help="target_pool without an exclusion list (sizing only; never for training data)")
    ap.add_argument("--pool_languages", default=None, help="target_pool: WildChat languages to keep (default English; empty = all)")
    ap.add_argument("--code_langs", default="", help="code_v4: comma list of github-code-clean language labels")
    ap.add_argument("--fetch", default="stream", choices=["stream", "download"], help="read parquet over HTTP, or download each file first (and delete it after)")
    ap.add_argument("--scratch", default=None, help="directory for --fetch download")
    ap.add_argument("--batch_docs", type=int, default=64)
    ap.add_argument("--print_every", type=int, default=20_000_000)
    ap.add_argument("--dry_rows", type=int, default=0, help="sizing mode: read this many rows per component, write nothing")
    ap.add_argument("--dry_json", default="", help="write the sizing records here")
    args = ap.parse_args(argv)
    if args.source == "target_pool" and not args.exclude and not args.allow_unfiltered:
        ap.error("target_pool needs --exclude <exclude.json> (or --allow_unfiltered for sizing only)")
    return build(args)


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)        # hub connections left open by the streaming reads otherwise stall the interpreter exit
