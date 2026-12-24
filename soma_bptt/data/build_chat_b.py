"""Build ``data_v4/target_pool_b`` (and ``target_pool_b_noexec``, kept apart) from ``sources_chat_b``, on ONE many-core node.

    python -m soma_bptt.data.build_chat_b plan     --work W                                   # units.json: every file, cut in parts
    python -m soma_bptt.data.build_chat_b fetch    --work W --jobs 12                         # the files, to W/dl
    python -m soma_bptt.data.build_chat_b poolhash --pool_dir DATA/target_pool --out W/pool_hashes.npz --jobs 20
    python -m soma_bptt.data.build_chat_b scan     --work W --exclude exclude.json --worker k --n_workers n      # n processes
    python -m soma_bptt.data.build_chat_b filter   --work W --pool_hashes W/pool_hashes.npz --cap 8 --out OUT --writers 16
    python -m soma_bptt.data.build_chat_b push     --out OUT --remote_dir data_v4            # shards + index_w<k>.json, then sync merge

Why not ``build_v4``: three rules need every document of the build at once, and a streaming build of n workers cannot apply
them. (1) No conversation that the first pool already holds (exact, by ``conversation_hash``). (2) No conversation twice in
the new pool. (3) At most ``cap`` rollouts of one task. So the build is two steps. ``scan`` reads, converts, checks against
the exclusion list of the TARGET sets and tokenizes every unit (a file, or a part of a large file) into ``W/raw``: the
tokens of the kept documents and one record per document (length, hashes, component). ``filter`` then decides over all
records and writes the shards, the documents of every dataset mixed (order: the conversation hash).

The cap on rollouts. A document has two keys: its task id when the dataset gives one, and the hash of its whole first user
turn (the task statement; a turn under 32 normalised characters is no key). A document is kept while fewer than ``cap``
kept documents share its task id AND fewer than ``cap`` documents (those of the first pool included) share its first user
turn. Documents are taken in the order of their conversation hash, which is a fixed pseudo-random order: which rollouts of
a task survive does not depend on the dataset, the file or the worker count. The first pool's own task ids are not in its
shards, so across the two pools a task is recognised by an identical first user turn only (the same task under another
agent harness has another prompt and is not recognised).

A unit is done when its ``.json`` exists (written last, after the tokens and records were renamed into place): a killed
scan restarted with the same arguments redoes only the units that were in flight.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

import numpy as np

from .chatfmt import (FIRST_USER_MIN, ExclusionList, _h64, conversation_hash, decode_conversation, encode_conversations, first_user_text,
                      is_trainable, norm_text)
from .shards import SHARD_TOKENS_DEFAULT, ShardReader, ShardWriter, iter_source_shards
from .sources import _hf_token
from .sources_chat_b import BATCH_1, CAPS, ORDER, SOURCES_B, ComponentB
from .sources_v4 import ChatDocument
from .tokenizer import TOKEN_DTYPE, get_tokenizer

RECORD = np.dtype([("ntok", "<u4"), ("conv", "<u8"), ("fu", "<u8"), ("task", "<u8"), ("acts", "<u8"), ("comp", "<u2")])
PART_BYTES = {"parquet": 96 << 20, "jsonl": 384 << 20}       # a part of a file: compressed parquet, plain JSON lines
BATCH_DOCS, BATCH_CHARS = 32, 6_000_000
CAP_DEFAULT = 8
MAPS_OPEN = 128                 # unit files a shard writer keeps mapped at once
OVERCAP_SUFFIX = "_overcap"     # the source directory of the documents a source's rollout cap removed


# ── keys ───────────────────────────────────────────────────────────────────────────────────
def h64_int(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")


def conv_key(turns) -> int:
    return int(conversation_hash(turns), 16)


def first_user_key(turns) -> int:
    """Hash of the WHOLE first user turn, normalised; 0 when it is too short to identify a task."""
    n = norm_text(first_user_text(turns))
    return int(_h64(n.encode("utf-8")), 16) or 1 if len(n) >= FIRST_USER_MIN else 0


def task_key(meta: dict) -> int:
    t = meta.get("task_id")
    return (h64_int("task:" + str(t)) or 1) if t is not None else 0


def acts_key(turns) -> int:
    """Hash of the assistant's tool calls in order (0 when it made none): two rollouts of one task with the same key ran
    the same commands with the same arguments, whatever they wrote around them."""
    calls = [c for t in turns if t.role == "assistant" for c in t.tool_calls]
    return (h64_int("\x1e".join(calls)) or 1) if calls else 0


# ── the plan: files and parts ──────────────────────────────────────────────────────────────
def all_components(sources: Sequence[str] = ORDER, only: Sequence[str] = ()) -> list[tuple[str, ComponentB]]:
    out = [(s, c) for s in sources for c in SOURCES_B[s]()]
    names = [c.name for _, c in out]
    assert len(names) == len(set(names)), "component names must be unique across the sources"
    if only:
        missing = [n for n in only if n not in names]
        if missing:
            raise ValueError(f"unknown components {missing}; have {names}")
        out = [(s, c) for s, c in out if c.name in only]
    return out


def list_files(repo: str, revision: Optional[str] = None) -> list[tuple[str, int]]:
    from huggingface_hub import HfApi
    api = HfApi(token=_hf_token() or False)
    return sorted((f.path, int(f.size)) for f in api.list_repo_tree(repo, repo_type="dataset", revision=revision, recursive=True)
                  if getattr(f, "size", None) is not None and f.path.endswith((".parquet", ".jsonl")))


def make_plan(comps: Sequence[tuple[str, ComponentB]], listing=list_files, seed: int = 0, max_files: int = 0) -> dict:
    """Every unit of the build: {"id", "source", "component", "repo", "revision", "path", "size", "part", "parts"}. The order
    is a hash of (seed, id): the units of every dataset are spread over the workers."""
    units, cache = [], {}
    for source, c in comps:
        key = (c.repo, c.revision)
        if key not in cache:
            cache[key] = listing(c.repo, c.revision)
        pat = re.compile(c.include)
        files = [(p, s) for p, s in cache[key] if pat.search(p)]
        if not files:
            raise RuntimeError(f"{c.name}: no file of {c.repo} matches {c.include!r}")
        if max_files:
            files = files[:max_files]
        for path, size in files:
            kind = "jsonl" if path.endswith(".jsonl") else "parquet"
            parts = 1 if c.whole_files else max(1, math.ceil(size / PART_BYTES[kind]))
            fid = hashlib.blake2b(f"{c.repo}/{path}".encode(), digest_size=5).hexdigest()
            for k in range(parts):
                units.append({"id": f"{c.name}.{fid}.{k:03d}of{parts:03d}", "source": source, "component": c.name, "repo": c.repo,
                              "revision": c.revision, "path": path, "size": size, "part": k, "parts": parts})
    units.sort(key=lambda u: hashlib.blake2b(f"{seed}:{u['id']}".encode(), digest_size=8).digest())
    return {"seed": seed, "components": [{"name": c.name, "source": s, "repo": c.repo, "kind": c.kind, "licence": c.licence, "written_by": c.written_by,
                                          "note": c.note} for s, c in comps], "units": units}


def local_path(work, u: dict) -> Path:
    return Path(work) / "dl" / u["repo"].replace("/", "__") / u["path"]


def fetch(work, plan: dict, jobs: int = 12, retries: int = 6) -> dict:
    """Every file of the plan to ``work/dl`` (whole files: one request each, resumable, no range reads during the scan)."""
    from huggingface_hub import hf_hub_download
    files = sorted({(u["repo"], u["revision"], u["path"], u["size"]) for u in plan["units"]})

    def one(f):
        repo, rev, path, size = f
        dest = Path(work) / "dl" / repo.replace("/", "__")
        p = dest / path
        if p.exists() and p.stat().st_size == size:
            return 0
        for attempt in range(retries):
            try:
                hf_hub_download(repo, path, repo_type="dataset", revision=rev, local_dir=str(dest), token=_hf_token() or False)
                if p.stat().st_size != size:
                    raise OSError(f"{p} has {p.stat().st_size} bytes, the listing says {size}")
                return size
            except Exception as e:                    # noqa: BLE001  (network errors of several libraries)
                if type(e).__name__ in ("GatedRepoError", "RepositoryNotFoundError", "EntryNotFoundError", "RevisionNotFoundError") or attempt == retries - 1:
                    raise
                print(f"  fetch {repo}/{path}: {type(e).__name__}: {str(e)[:120]} (attempt {attempt + 1}/{retries})", flush=True)
                time.sleep(min(120, 5 * 2 ** attempt))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        got = list(ex.map(one, files))
    out = {"files": len(files), "bytes": sum(f[3] for f in files), "fetched_bytes": sum(got), "seconds": time.time() - t0}
    print(f"fetch: {out['files']} files, {out['bytes'] / 1e9:.1f} GB ({out['fetched_bytes'] / 1e9:.1f} GB new) in {out['seconds']:.0f}s", flush=True)
    return out


# ── reading a unit ─────────────────────────────────────────────────────────────────────────
def read_parquet_part(path, part: int, parts: int, columns: Optional[Sequence[str]] = None, batch_rows: int = 64) -> Iterator[dict]:
    """The rows of the row groups ``[part * G // parts, (part + 1) * G // parts)`` of a parquet file."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    G = pf.num_row_groups
    groups = list(range(part * G // parts, (part + 1) * G // parts))
    if not groups:
        return
    names = set(pf.schema_arrow.names)
    cols = [c for c in columns if c in names] if columns else None
    for batch in pf.iter_batches(batch_size=batch_rows, row_groups=groups, columns=cols):
        yield from batch.to_pylist()


def read_jsonl_part(path, part: int, parts: int) -> Iterator[dict]:
    """The lines of a JSON-lines file that START in the byte range of this part (a line belongs to the part its first byte
    is in: every line is read by exactly one part). A line that is not JSON raises: a cut file must not pass in silence."""
    size = os.path.getsize(path)
    lo, hi = part * size // parts, (part + 1) * size // parts
    with open(path, "rb") as f:
        if lo > 0:
            f.seek(lo - 1)
            f.readline()                                # the line that began before lo belongs to the part before
        while f.tell() < hi:
            line = f.readline()
            if not line:
                break
            if line.strip():
                yield json.loads(line)


def unit_rows(work, u: dict, comp: ComponentB) -> Iterator[dict]:
    p = local_path(work, u)
    if u["path"].endswith(".jsonl"):
        return read_jsonl_part(p, u["part"], u["parts"])
    return read_parquet_part(p, u["part"], u["parts"], comp.columns)


# ── scan ───────────────────────────────────────────────────────────────────────────────────
class _Stats:
    def __init__(self) -> None:
        self.stats: Counter = Counter()


def scan_rows(rows: Iterable[dict], comp: ComponentB, comp_index: int, exclusion: Optional[ExclusionList], tok=None,
              write=None) -> tuple[np.ndarray, Counter]:
    """Convert, check and tokenize the rows of one unit. ``write(arr)`` receives each kept document's tokens in order.
    Returns the records of the kept documents and the counts (rows, documents made, dropped and why, tokens, characters)."""
    tok = tok or get_tokenizer()
    st = _Stats()
    state = {"src": st}
    recs: list[tuple] = []
    batch: list[ChatDocument] = []
    chars = 0

    def flush():
        nonlocal batch, chars
        if not batch:
            return
        for d, (ids, _mask) in zip(batch, encode_conversations([d.turns for d in batch], tok)):
            recs.append((int(ids.size), conv_key(d.turns), first_user_key(d.turns), task_key(d.meta), acts_key(d.turns), comp_index))
            st.stats["tokens"] += int(ids.size)
            if write is not None:
                write(ids)
        batch, chars = [], 0

    def take(d) -> None:
        nonlocal chars
        st.stats["docs"] += 1
        if not is_trainable(d.turns):
            st.stats["dropped_untrainable"] += 1
            return
        if exclusion is not None:
            why = exclusion.check_chat(d.turns, d.meta)
            if why:
                st.stats[f"excluded_{why}"] += 1
                return
        n = sum(len(t.content) + sum(len(c) for c in t.tool_calls) for t in d.turns)
        st.stats["chars"] += n
        st.stats["chars_system"] += sum(len(t.content) for t in d.turns if t.role == "system")
        st.stats["kept"] += 1
        # integrity of tool use: a conversation with calls and not one result means the converter lost the results
        calls, results = sum(len(t.tool_calls) for t in d.turns), sum(1 for t in d.turns if t.role == "tool")
        st.stats["tool_calls"] += calls
        st.stats["tool_results"] += results
        if calls and not results:
            st.stats["docs_with_calls_and_no_result"] += 1
        batch.append(d)
        chars += n
        if len(batch) >= BATCH_DOCS or chars >= BATCH_CHARS:
            flush()

    for row in rows:
        st.stats["rows"] += 1
        made = 0
        for d in comp.mapper(row, state):
            made += 1
            take(d)
        if not made and comp.finish is None:
            st.stats["rows_without_document"] += 1
    if comp.finish is not None:                          # documents the mapper held back until it had seen the whole unit
        for d in comp.finish(state):
            take(d)
    flush()
    return np.asarray(recs, dtype=RECORD) if recs else np.zeros(0, dtype=RECORD), st.stats


def scan_unit(work, u: dict, comp: ComponentB, comp_index: int, exclusion: Optional[ExclusionList], tok=None) -> dict:
    raw = Path(work) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    done = raw / f"{u['id']}.json"
    if done.exists():
        return json.loads(done.read_text())
    t0 = time.time()
    tmp_bin = raw / f"{u['id']}.bin.tmp"
    with open(tmp_bin, "wb") as f:
        recs, stats = scan_rows(unit_rows(work, u, comp), comp, comp_index, exclusion, tok, write=lambda a: f.write(np.asarray(a, dtype=TOKEN_DTYPE).tobytes()))
    np.save(raw / f"{u['id']}.rec.tmp.npy", recs)
    os.replace(tmp_bin, raw / f"{u['id']}.bin")
    os.replace(raw / f"{u['id']}.rec.tmp.npy", raw / f"{u['id']}.rec.npy")
    out = {"id": u["id"], "component": comp.name, "source": u["source"], "stats": dict(stats), "seconds": time.time() - t0}
    tmp = raw / f"{u['id']}.json.tmp"
    tmp.write_text(json.dumps(out))
    os.replace(tmp, done)
    return out


def scan(work, plan: dict, comps: Sequence[tuple[str, ComponentB]], exclusion: Optional[ExclusionList], worker: int = 0, n_workers: int = 1,
         retries: int = 2) -> dict:
    by = {c.name: (i, c) for i, (_, c) in enumerate(comps)}
    mine = plan["units"][worker::max(1, n_workers)]
    tok = get_tokenizer()
    t0, n_tok = time.time(), 0
    for j, u in enumerate(mine):
        i, c = by[u["component"]]
        for attempt in range(retries + 1):
            try:
                r = scan_unit(work, u, c, i, exclusion, tok)
                break
            except (OSError, EOFError) as e:
                if attempt == retries:
                    raise
                print(f"  [scan w{worker}] {u['id']}: {type(e).__name__}: {str(e)[:160]} (attempt {attempt + 1})", flush=True)
                time.sleep(10)
        n_tok += r["stats"].get("tokens", 0)
        print(f"[scan w{worker}] {j + 1}/{len(mine)} {u['id']}: {r['stats'].get('rows', 0):,} rows, {r['stats'].get('kept', 0):,} kept, "
              f"{r['stats'].get('tokens', 0) / 1e6:.1f}M tokens in {r['seconds']:.0f}s; total {n_tok / 1e6:,.0f}M, {time.time() - t0:.0f}s", flush=True)
    return {"worker": worker, "units": len(mine), "tokens": n_tok, "seconds": time.time() - t0}


# ── the first pool's hashes ────────────────────────────────────────────────────────────────
def _hash_shard(args) -> tuple[np.ndarray, np.ndarray]:
    pool_dir, shard_id = args
    r = ShardReader.open(pool_dir, shard_id)
    tok = get_tokenizer()
    conv = np.zeros(r.n_docs, dtype=np.uint64)
    fu = np.zeros(r.n_docs, dtype=np.uint64)
    for i in range(r.n_docs):
        turns = decode_conversation(np.asarray(r.doc(i)), tok)
        conv[i], fu[i] = conv_key(turns), first_user_key(turns)
    return conv, fu


def pool_hashes(pool_dir, out_path, jobs: int = 8) -> dict:
    """``conv``: the sorted conversation keys of every document of a built pool; ``fu`` and ``fu_count``: its first-user keys
    and how many documents carry each."""
    t0 = time.time()
    ids = list(iter_source_shards(pool_dir))
    if jobs > 1 and len(ids) > 1:
        with ProcessPoolExecutor(max_workers=min(jobs, len(ids))) as ex:
            parts = list(ex.map(_hash_shard, [(str(pool_dir), s) for s in ids]))
    else:
        parts = [_hash_shard((str(pool_dir), s)) for s in ids]
    conv = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, np.uint64)
    fu = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0, np.uint64)
    keys, counts = np.unique(fu[fu != 0], return_counts=True)
    out = {"docs": int(conv.size), "distinct_conversations": int(np.unique(conv).size), "first_user_keys": int(keys.size), "seconds": time.time() - t0}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, conv=np.unique(conv), fu=keys, fu_count=counts.astype(np.uint32), docs=np.int64(conv.size))
    print(f"pool hashes: {out['docs']:,} documents, {out['distinct_conversations']:,} distinct, {out['first_user_keys']:,} first-user keys in {out['seconds']:.0f}s", flush=True)
    return out


# ── filter ─────────────────────────────────────────────────────────────────────────────────
def decide(rec: np.ndarray, pool_conv: np.ndarray, pool_fu: np.ndarray, pool_fu_count: np.ndarray, cap: int = CAP_DEFAULT) -> np.ndarray:
    """One code per record: 0 kept, 1 the first pool has this conversation, 2 a duplicate inside the new pool, 3 over the
    cap by task id, 4 over the cap by first user turn (the first pool's documents counted). Order of decision: the
    conversation key, ties by position."""
    n = rec.size
    code = np.zeros(n, dtype=np.uint8)
    if n == 0:
        return code
    conv = rec["conv"]
    if pool_conv.size:
        pos = np.minimum(np.searchsorted(pool_conv, conv), pool_conv.size - 1)
        code[pool_conv[pos] == conv] = 1
    order = np.argsort(conv, kind="stable")
    live = order[code[order] == 0]
    dup = np.zeros(live.size, dtype=bool)
    dup[1:] = conv[live][1:] == conv[live][:-1]
    code[live[dup]] = 2
    live = live[~dup]
    n_task: dict = {}
    n_fu: dict = dict(zip(pool_fu.tolist(), pool_fu_count.tolist())) if cap > 0 and pool_fu.size else {}
    if cap > 0:
        task, fu = rec["task"][live].tolist(), rec["fu"][live].tolist()
        for j, (t, f) in enumerate(zip(task, fu)):
            if t and n_task.get(t, 0) >= cap:
                code[live[j]] = 3
                continue
            if f and n_fu.get(f, 0) >= cap:
                code[live[j]] = 4
                continue
            if t:
                n_task[t] = n_task.get(t, 0) + 1
            if f:
                n_fu[f] = n_fu.get(f, 0) + 1
    return code


def load_records(work, plan: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """(records of every unit, the unit of each record, its token offset inside the unit's file, the units' stats)."""
    raw = Path(work) / "raw"
    recs, unit, off, info = [], [], [], []
    for k, u in enumerate(plan["units"]):
        done = raw / f"{u['id']}.json"
        if not done.exists():
            raise RuntimeError(f"unit {u['id']} was not scanned ({done} is missing)")
        info.append(json.loads(done.read_text()))
        r = np.load(raw / f"{u['id']}.rec.npy")
        recs.append(r)
        unit.append(np.full(r.size, k, dtype=np.int32))
        off.append(np.concatenate([[0], np.cumsum(r["ntok"].astype(np.int64))[:-1]]) if r.size else np.zeros(0, np.int64))
    cat = lambda xs, dt: np.concatenate(xs) if xs else np.zeros(0, dt)
    return cat(recs, RECORD), cat(unit, np.int32), cat(off, np.int64), info


def _write_share(args) -> dict:
    work, plan_units, out_dir, source, w, n_writers, idx, unit, off, ntok, tok_hash, shard_tokens = args
    d = Path(out_dir) / source / f"w{w:03d}"
    writer = ShardWriter(d, source, tok_hash, shard_tokens, shard_id_base=1000 * w)
    # A memory map holds a file descriptor for as long as anything refers to it. The documents are therefore COPIED out of
    # the map (a view kept in the writer's buffer would keep its map, and so its descriptor, alive: with 1,700 unit files
    # a writer ran into "Too many open files" on a host with a limit of 1,024, 2026-11-16), and few maps are kept open.
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = hard if hard != resource.RLIM_INFINITY else 65536
        if soft < want:
            resource.setrlimit(resource.RLIMIT_NOFILE, (min(want, 65536), hard))
    except (ImportError, ValueError, OSError):
        pass
    maps: dict = {}
    for j in idx.tolist():
        k = int(unit[j])
        m = maps.get(k)
        if m is None:
            if len(maps) >= MAPS_OPEN:
                maps.clear()
            m = maps[k] = np.memmap(Path(work) / "raw" / f"{plan_units[k]}.bin", dtype=TOKEN_DTYPE, mode="r")
        a, n = int(off[j]), int(ntok[j])
        writer.add_document(np.array(m[a:a + n], dtype=TOKEN_DTYPE))
    writer.close()
    ix = json.loads((d / "index.json").read_text())
    return {"writer": w, "docs": int(idx.size), "tokens": int(ix["n_tokens"]), "shards": len(ix["shards"])}


def same_commands(rec: np.ndarray) -> np.ndarray:
    """True for a record whose (task id, tool calls) pair was seen earlier in ``rec``: a rollout that ran the same commands as
    another rollout of its task. Records without a task id or without calls are never marked."""
    out = np.zeros(rec.size, dtype=bool)
    m = np.flatnonzero((rec["task"] != 0) & (rec["acts"] != 0))
    if m.size:
        pair = np.stack([rec["task"][m], rec["acts"][m]], axis=1)
        _, first = np.unique(pair, axis=0, return_index=True)
        mark = np.ones(m.size, dtype=bool)
        mark[first] = False
        out[m[mark]] = True
    return out


def filter_and_write(work, plan: dict, pool_hashes_path, out_dir, cap: Optional[int] = None, writers: int = 8, shard_tokens: int = SHARD_TOKENS_DEFAULT,
                     sources: Sequence[str] = ORDER, writer_base: int = 0, overcap: str = "no") -> dict:
    """``cap``: None = the rollout cap of each source (``sources_chat_b.CAPS``), a number = that cap for every source.
    ``overcap``: "also" writes the documents the cap removed (and nothing else: duplicates and excluded documents stay out)
    as a source of their own, ``<source>_overcap``, so that they can be used or left out later (François's rule, 2026-11-17:
    text left out for quality is built apart, not dropped); "only" writes just those (a source that is already built).
    ``writer_base``: the first writer's number. A source too large for one node is built by several jobs, each on some of its
    components and each with its own range of writer numbers (shard ids are 1000 x writer + n; ``push`` merges every
    ``index_w*.json`` of the directory). Duplicates and the cap are then decided per job: only for jobs on different datasets."""
    t0 = time.time()
    sources = [s for s in sources if any(c["source"] == s for c in plan["components"])]
    rec, unit, off, info = load_records(work, plan)
    ph = np.load(pool_hashes_path) if pool_hashes_path else {"conv": np.zeros(0, np.uint64), "fu": np.zeros(0, np.uint64), "fu_count": np.zeros(0, np.uint32)}
    comp_source = np.asarray([sources.index(c["source"]) if c["source"] in sources else -1 for c in plan["components"]])
    caps = {s: (CAPS.get(s, CAP_DEFAULT) if cap is None else int(cap)) for s in sources}
    # every source is decided on its own: a kept-apart source must not take rollout slots from the main pool, nor the reverse
    code = np.zeros(rec.size, dtype=np.uint8)
    what_if = np.zeros(rec.size, dtype=np.uint8)          # for a source built without a cap: the decision under the default cap
    near = np.zeros(rec.size, dtype=bool)
    for s, source in enumerate(sources):
        m = np.flatnonzero(comp_source[rec["comp"]] == s)
        code[m] = decide(rec[m], ph["conv"], ph["fu"], ph["fu_count"], caps[source])
        what_if[m] = code[m] if caps[source] else decide(rec[m], ph["conv"], ph["fu"], ph["fu_count"], CAP_DEFAULT)
        kept = m[code[m] == 0]
        near[kept] = same_commands(rec[kept])
    REASON = ("kept", "dup_first_pool", "dup_new_pool", "over_cap_task", "over_cap_first_user")
    per = {}
    for i, c in enumerate(plan["components"]):
        st = Counter()
        for u, inf in zip(plan["units"], info):
            if u["component"] == c["name"]:
                st.update(inf["stats"])
        m = rec["comp"] == i
        row = {"source": c["source"], "kind": c["kind"], "repo": c["repo"], "licence": c["licence"], "scan": dict(st), "scanned_docs": int(m.sum()),
               "scanned_tokens": int(rec["ntok"][m].sum())}
        cnt = lambda mk: {"docs": int(mk.sum()), "tokens": int(rec["ntok"][mk].astype(np.int64).sum())}
        for k, name in enumerate(REASON):
            row[name] = cnt(m & (code == k))
        row["cap"] = caps.get(c["source"])
        row[f"kept_under_cap_{CAP_DEFAULT}"] = cnt(m & (what_if == 0))
        row["kept_same_commands_as_another_rollout"] = cnt(m & near)
        row["tasks_with_id"] = int(np.unique(rec["task"][m & (code == 0) & (rec["task"] != 0)]).size)
        per[c["name"]] = row
    tok_hash = get_tokenizer().hash()
    unit_ids = [u["id"] for u in plan["units"]]
    written = {}
    targets = []                                          # (directory, the source it comes from, which records)
    for s, source in enumerate(sources):
        mine = comp_source[rec["comp"]] == s
        if overcap != "only":
            targets.append((source, mine & (code == 0)))
        if overcap in ("also", "only"):
            targets.append((source + OVERCAP_SUFFIX, mine & ((code == 3) | (code == 4))))
    for source, sel in targets:
        keep = np.flatnonzero(sel)
        if not keep.size:
            continue
        keep = keep[np.argsort(rec["conv"][keep], kind="stable")]              # a fixed pseudo-random order: the datasets are mixed
        nw = max(1, min(writers, keep.size))
        jobs = [(str(work), unit_ids, str(out_dir), source, writer_base + w, nw, keep[w::nw], unit, off, rec["ntok"], tok_hash, shard_tokens) for w in range(nw)]
        if nw > 1:
            with ProcessPoolExecutor(max_workers=nw) as ex:
                res = list(ex.map(_write_share, jobs))
        else:
            res = [_write_share(jobs[0])]
        written[source] = {"docs": sum(r["docs"] for r in res), "tokens": sum(r["tokens"] for r in res), "shards": sum(r["shards"] for r in res), "writers": nw}
        assert written[source]["tokens"] == int(rec["ntok"][keep].astype(np.int64).sum()), "tokens written differ from the tokens decided"
    out = {"caps": caps, "first_pool": {"docs": int(ph["docs"]) if "docs" in getattr(ph, "files", ph) else None, "distinct_conversations": int(ph["conv"].size)},
           "components": per, "written": written, "by_kind": {}, "seconds": time.time() - t0}
    for source in sources:
        kinds = Counter()
        for name, row in per.items():
            if row["source"] == source:
                kinds[row["kind"]] += row["kept"]["tokens"]
        out["by_kind"][source] = dict(kinds)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "build_stats.json").write_text(json.dumps(out, indent=1))
    for source, wsum in written.items():
        print(f"{source}: {wsum['docs']:,} documents, {wsum['tokens']:,} tokens in {wsum['shards']} shards", flush=True)
    return out


def push(out_dir, remote_dir: str = "data_v4", sources: Sequence[str] = ORDER, jobs: int = 8, stats_name: str = "build_stats.json") -> dict:
    """The shards of every writer directory to ``<remote_dir>/<source>/`` with ``index_w<k>.json``; then one ``index.json``
    (``sync.merge`` over every ``index_w*.json`` there, those of other jobs included) and the build's statistics beside it
    (``stats_name``: jobs that share a source give their own names)."""
    from ..infra.s3ckpt import S3Checkpoints
    from . import sync
    s3 = S3Checkpoints(os.environ["SOMA_S3_BUCKET"], os.environ.get("SOMA_S3_PREFIX", "soma-bptt"))
    done = {}
    for source in sources:
        root = Path(out_dir) / source
        if not root.exists():
            continue
        todo = []
        for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("w")):
            ix = json.loads((d / "index.json").read_text())
            for sh in ix["shards"]:
                for name in (sh["file"], sh["file"].replace(".bin", ".idx.npy"), sh["file"].replace(".bin", ".json")):
                    todo.append((d / name, f"{remote_dir}/{source}/{name}"))
            todo.append((d / "index.json", f"{remote_dir}/{source}/index_{d.name}.json"))
        with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
            list(ex.map(lambda t: s3.upload_file(t[0], t[1]), todo))
        sync.merge(s3, [source], remote_dir)
        s3.upload_file(Path(out_dir) / "build_stats.json", f"{remote_dir}/{source}/{stats_name}")
        done[source] = len(todo)
        print(f"{source}: {len(todo)} files pushed to {remote_dir}/{source}/", flush=True)
    return done


# ── command line ───────────────────────────────────────────────────────────────────────────
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "fetch", "poolhash", "scan", "filter", "push"])
    ap.add_argument("--work", default="", help="working directory: units.json, dl/, raw/")
    ap.add_argument("--out", default="", help="filter / push: where the shards are written; poolhash: the .npz")
    ap.add_argument("--sources", default=",".join(BATCH_1), help=f"comma list of {', '.join(ORDER)}")
    ap.add_argument("--components", default="", help="plan: only these components (comma list)")
    ap.add_argument("--max_files", type=int, default=0, help="plan: only the first N files of every component (a trial)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--exclude", default="", help="scan: exclude.json of the TARGET sets (required)")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n_workers", type=int, default=1)
    ap.add_argument("--pool_dir", default="", help="poolhash: the first pool's shard directory")
    ap.add_argument("--pool_hashes", default="", help="filter: the .npz of poolhash")
    ap.add_argument("--no_first_pool", action="store_true", help="filter without the first pool's hashes (tests and trials only)")
    ap.add_argument("--cap", type=int, default=-1, help="rollouts kept per task for every source (0 = no cap); default: each source's own cap (CAPS)")
    ap.add_argument("--writers", type=int, default=8)
    ap.add_argument("--writer_base", type=int, default=0, help="filter: number of the first writer (a second job on the same source: 100, a third: 200)")
    ap.add_argument("--stats_name", default="build_stats.json", help="push: name of the statistics file beside the shards")
    ap.add_argument("--overcap", default="no", choices=["no", "also", "only"],
                    help="filter: also (or only) write the documents over the rollout cap, as the source <source>_overcap")
    ap.add_argument("--shard_tokens", type=int, default=SHARD_TOKENS_DEFAULT)
    ap.add_argument("--remote_dir", default="data_v4")
    a = ap.parse_args(argv)
    sources = [s for s in a.sources.split(",") if s]
    comps = all_components(sources, [c for c in a.components.split(",") if c])
    plan_path = Path(a.work) / "units.json" if a.work else None
    if a.cmd == "plan":
        plan = make_plan(comps, seed=a.seed, max_files=a.max_files)
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(json.dumps(plan))
        by = Counter()
        size = Counter()
        for u in plan["units"]:
            by[u["component"]] += 1
            size[u["component"]] += u["size"] / u["parts"]
        for name in by:
            print(f"  {name}: {by[name]} units, {size[name] / 1e9:.2f} GB")
        print(f"plan: {len(plan['units'])} units of {len(comps)} components, {sum(size.values()) / 1e9:.1f} GB -> {plan_path}")
        return 0
    if a.cmd == "poolhash":
        pool_hashes(a.pool_dir, a.out, a.jobs)
        return 0
    if a.cmd == "push":
        push(a.out, a.remote_dir, list(sources) + [s + OVERCAP_SUFFIX for s in sources], a.jobs, a.stats_name)      # a directory that was not written is skipped
        return 0
    plan = json.loads(plan_path.read_text())
    comps = all_components(sorted({c["source"] for c in plan["components"]}, key=ORDER.index), [c["name"] for c in plan["components"]])
    assert [c.name for _, c in comps] == [c["name"] for c in plan["components"]], "the plan's components are not the module's"
    if a.cmd == "fetch":
        fetch(a.work, plan, a.jobs)
    elif a.cmd == "scan":
        if not a.exclude:
            ap.error("scan needs --exclude <exclude.json>: without it the test conversations and the benchmark tasks would be built in")
        r = scan(a.work, plan, comps, ExclusionList.load(a.exclude), a.worker, a.n_workers)
        print(f"[scan w{a.worker}] done: {r['units']} units, {r['tokens']:,} tokens in {r['seconds']:.0f}s", flush=True)
    elif a.cmd == "filter":
        if not a.pool_hashes and not a.no_first_pool:
            ap.error("filter needs --pool_hashes (the first pool's conversations), or --no_first_pool for a trial")
        filter_and_write(a.work, plan, a.pool_hashes, a.out, None if a.cap < 0 else a.cap, a.writers, a.shard_tokens, sources=[s for s in ORDER if s in sources],
                         writer_base=a.writer_base, overcap=a.overcap)
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
