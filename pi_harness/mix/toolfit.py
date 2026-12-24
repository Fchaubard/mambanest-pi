"""A sample of the pi-format tool sessions the new experts are trained on, as a set the router and the combiner are FITTED on
(PIMIX.md section 14): ``f6:PI-toolfit``.

    python -m pi_harness.mix.toolfit --build f6 --name PI-toolfit --tokens 24e6

Why: the held-out router text (``v3:PI-router``, ``v6:PI-router``) holds 3% of its tokens in tool sessions, all from our own teacher.
The experts ``pi-tx3-*`` are trained on 32B tokens of tool sessions of 20 sources; the router must have read such sessions to send
them to the right expert.

What is read: TRAINING sessions only, from the folders ``pi_harness/data/<cut>/c<cluster>/`` of the cuts ``--cuts``. Never a
``c<cluster>_dev`` folder (the trainer's dev slice, on which a mark of an expert is chosen), never ``data/t1/<source>_test/`` (the
held-out 1% of the tasks: no folder of a cut holds them), never ``own_<cluster>`` (research text).
THE CAVEAT, measured in section 14: an expert has trained on its cluster's sessions, so its loss on this sample is lower than on
unseen sessions of the same cluster. The held-out sets (PI-router, PI-dev) stay the place where a system is judged.

The draw (fixed seed, the same set on every node): every folder gets tokens in proportion to its training tokens, at least
``--floor``; inside a folder every shard (one source) in proportion to its tokens; inside a shard whole sessions from a random
place on. Only the byte ranges of those sessions are fetched. A document's source is ``pi_t1fit_<cut>.<folder>`` (kind "pi tool
sessions" in ``mix/common.KINDS``). -> ``pi_harness/data/<build>/sets/<name>/`` in the research's set format."""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

NOLOSS = 1 << 30                # bit 30 of a token of a shard = not scored (pi_harness/tree/expert.py as_set, branch piexperts)
CHUNK = 200_000                 # at most this many tokens from one place of a shard: a big quota is several places


def plan_draw(folders: list, total: float, floor: int, rng) -> list:
    """[(cut, folder, shard index entry, tokens wanted)] from [(cut, folder, index.json)]. Pure: tested without the bucket."""
    alltok = sum(int(ix["n_tokens"]) for _c, _f, ix in folders)
    out = []
    for cut, folder, ix in folders:
        T = int(ix["n_tokens"])
        q = min(T, max(floor, total * T / max(1, alltok)))
        for sh in ix["shards"]:
            qs = q * int(sh["n_tokens"]) / max(1, T)
            mean_doc = int(sh["n_tokens"]) / max(1, int(sh["n_docs"]))
            if qs < mean_doc and rng.random() >= qs / mean_doc:      # under one session: one session with that chance
                continue
            out.append((cut, folder, sh, max(1.0, qs)))
    return out


def places(offsets: np.ndarray, want: float, rng) -> list:
    """[(first doc, one past the last)] runs of whole sessions of one shard: about ``want`` tokens, in pieces of at most CHUNK."""
    n_docs = int(offsets.shape[0] - 1)
    out, left = [], float(want)
    used = np.zeros(n_docs, dtype=bool)
    for _ in range(64):
        if left <= 0 or used.all():
            break
        i0 = int(rng.integers(0, n_docs))
        if used[i0]:
            continue
        piece = min(left, CHUNK)
        i1 = i0
        while i1 < n_docs and not used[i1] and int(offsets[i1] - offsets[i0]) < piece:
            i1 += 1
        i1 = max(i1, i0 + 1)
        if used[i0:i1].any():
            continue
        used[i0:i1] = True
        out.append((i0, i1))
        left -= float(offsets[i1] - offsets[i0])
    return sorted(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", default="f6")
    ap.add_argument("--name", default="PI-toolfit")
    ap.add_argument("--cuts", default="t1c,t1c2,t1c3,t1c4,t1cb")
    ap.add_argument("--tokens", type=float, default=24e6)
    ap.add_argument("--floor", type=int, default=20_000)
    ap.add_argument("--max_doc", type=int, default=65_536, help="a longer session is left out (16 segments; a few sessions of 300k tokens would take a small folder's whole share)")
    ap.add_argument("--rs", type=int, default=6)
    a = ap.parse_args(argv)
    from pi_harness import store
    from pi_harness.mix import common as C
    from soma_bptt.data.tokenizer import get_tokenizer
    s3 = store.mine()
    rel = f"data/{a.build}/sets/{a.name}"
    if store.exists(s3, f"{rel}/manifest.json"):
        print(f"[toolfit] {rel} exists", flush=True)
        return 0
    t0 = time.time()
    rng = np.random.default_rng(a.rs)
    folders = []
    for cut in a.cuts.split(","):
        names = sorted({k.split(f"data/{cut}/", 1)[1].split("/")[0] for k in s3.list_keys(f"data/{cut}/") if k.endswith("/index.json")})
        for f in names:
            if not f.startswith("c") or f.endswith("_dev"):         # c<cluster> only: never the dev slice, never own_<cluster>, never parts/
                continue
            ix = s3.read_json(f"data/{cut}/{f}/index.json")
            if ix and ix.get("shards"):
                folders.append((cut, f, ix))
    assert folders and not any(f.endswith(("_dev", "_test")) or "_test" in f for _c, f, _ix in folders)
    draw = plan_draw(folders, a.tokens, a.floor, rng)
    print(f"[toolfit] {len(folders)} training folders of {a.cuts}, {sum(int(ix['n_tokens']) for _c, _f, ix in folders) / 1e9:.2f}B tokens; {len(draw)} shards drawn", flush=True)
    d = C.work() / "sets_built" / a.build / a.name
    d.mkdir(parents=True, exist_ok=True)
    index, pos, per, skipped = [], 0, {}, 0
    with open(d / "docs.bin", "wb") as fd, open(d / "mask.bin", "wb") as fm:
        for cut, folder, sh, want in draw:
            sid = int(sh["shard_id"])
            base = f"data/{cut}/{folder}/shard_{sid:04d}"
            buf = io.BytesIO()
            s3.client.download_fileobj(s3.bucket, s3.key(base + ".idx.npy"), buf)
            buf.seek(0)
            off = np.load(buf).astype(np.int64)
            assert int(off[-1]) == int(sh["n_tokens"]), (base, int(off[-1]), sh["n_tokens"])
            for i0, i1 in places(off, want, rng):
                b0, b1 = 4 * int(off[i0]), 4 * int(off[i1]) - 1
                raw = s3.client.get_object(Bucket=s3.bucket, Key=s3.key(base + ".bin"), Range=f"bytes={b0}-{b1}")["Body"].read()
                toks = np.frombuffer(raw, dtype="<u4")
                assert toks.size == int(off[i1] - off[i0]), (base, toks.size)
                for i in range(i0, i1):
                    doc = toks[int(off[i] - off[i0]):int(off[i + 1] - off[i0])]
                    mask = ((doc & NOLOSS) == 0).astype(np.uint8)
                    if doc.size > a.max_doc or doc.size < 8 or int(mask.sum()) == 0:
                        skipped += 1
                        continue
                    (doc & np.uint32(NOLOSS - 1)).astype("<u4").tofile(fd)
                    mask.tofile(fm)
                    src = f"pi_t1fit_{cut}.{folder}"
                    index.append({"start": pos, "len": int(doc.size), "part": "B", "source": src, "id": f"{cut}/{folder}/{sid}/{i}", "scored": int(mask.sum())})
                    pos += int(doc.size)
                    per[src] = per.get(src, 0) + int(doc.size)
    (d / "doc_index.json").write_text(json.dumps(index))
    man = {"name": a.name, "version": 1, "tokenizer_hash": get_tokenizer().hash(), "format": "docs.bin uint32 LE tokens, documents concatenated; mask.bin uint8, 1 = scored assistant token; doc_index.json [{start, len, part, source, id, scored}]",
           "counts": {"docs": len(index), "tokens": pos, "scored": sum(x["scored"] for x in index), "sessions_left_out": skipped}, "tokens_by_source": per,
           "what": "a sample of TRAINING tool sessions of the cuts " + a.cuts + " (never a _dev or _test folder): fit text of the router and the combiner. The pi-tx3 experts have trained on it",
           "draw": {"tokens": a.tokens, "floor": a.floor, "max_doc": a.max_doc, "rs": a.rs}, "built": time.strftime("%Y-%m-%d")}
    (d / "manifest.json").write_text(json.dumps(man, indent=1))
    for f in ("docs.bin", "mask.bin", "doc_index.json", "manifest.json"):                 # the manifest last: the set is there iff it is
        assert store.put_new(s3, d / f, f"{rel}/{f}"), f"{rel}/{f} exists"
    print(f"[toolfit] {rel}: {len(index):,} sessions, {pos:,} tokens, {man['counts']['scored']:,} scored, {len(per)} folders, {skipped} left out ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
