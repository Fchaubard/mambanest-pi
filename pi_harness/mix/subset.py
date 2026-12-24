"""A scored set cut to some of its sources, WITHOUT scoring again (PIMIX.md section 18: reading (b) drops f15's knowledge kind).

    python -m pi_harness.mix.subset --src f15:PI-short --out f15:PI-short-b --drop pi_chat_short_knowledge

Writes the new set (the kept documents, in order), and for every cache of the source set (mix/conf/<ver>/<name>/*.npz + .json) and
every seed hidden-state file (mix/hid/<seed>/<tag>.npy) the same arrays at the kept documents' scored tokens. Segments never cross a
document, so the kept tokens are whole segments of the source's compact order; the new set's own index is checked against it."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

NOLOSS = 1 << 30


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop", default="", help="comma list of document sources left out")
    ap.add_argument("--keep", default="", help="source=share,...: that share of the source's documents is kept (chosen by a hash of the document's tokens); *=share for every source not named")
    ap.add_argument("--caches_only", type=int, default=0, help="1 = the cut set exists already: only cut the caches (and hid files) of the source that the cut does not have yet "
                                                              "(caches that arrive later, e.g. the fleet's)")
    a = ap.parse_args(argv)
    from pi_harness import store
    from pi_harness.mix import common as C
    from pi_harness.self.cleanfit import write_set
    s3 = store.mine()
    import hashlib
    drop = set(x for x in a.drop.split(",") if x)
    share = {k: float(v) for k, v in (x.split("=") for x in a.keep.split(",") if x)}
    S = C.load_set(s3, a.src)
    toks0 = np.asarray(S["tokens"])

    def kept(i, d):
        src = str(d.get("source", ""))
        if src in drop:
            return False
        if src not in share and "*" not in share:
            return True
        s0, n = int(S["doc_start"][i]), int(S["doc_len"][i])
        if n < 8 or n > 16384:                                     # write_set's own rule: such a document would be left out of the cut set
            return False
        return int(hashlib.sha1(toks0[s0:s0 + n].tobytes()).hexdigest(), 16) % 10000 < share.get(src, share.get("*", 1.0)) * 10000
    keep_doc = np.asarray([kept(i, d) for i, d in enumerate(S["docs"])])
    keep_seg = keep_doc[S["seg_doc"]]
    off = S["off"]
    idx = np.concatenate([np.arange(off[s], off[s + 1]) for s in np.flatnonzero(keep_seg)]) if keep_seg.any() else np.zeros(0, np.int64)
    toks, mask = np.asarray(S["tokens"]), np.asarray(S["mask"])
    docs = []
    for i, d in enumerate(S["docs"]):
        if keep_doc[i]:
            s0, n = int(S["doc_start"][i]), int(S["doc_len"][i])
            x = toks[s0:s0 + n].astype(np.uint32) | np.where(mask[s0:s0 + n] == 0, NOLOSS, 0).astype(np.uint32)
            docs.append((d.get("source", ""), d.get("id", str(i)), x))
    sv, sn = a.src.split(":")
    ov, on = a.out.split(":")
    with tempfile.TemporaryDirectory(dir=str(C.work())) as td:
      if not a.caches_only:
        d = Path(td) / "set"
        man = write_set(d, docs, on, f"{a.src} without the sources {sorted(drop)}, shares kept {share} (mix/subset.py; caches cut, not rescored)")
        for f in ("docs.bin", "mask.bin", "doc_index.json", "manifest.json"):
            assert store.put_new(s3, d / f, f"data/{ov}/sets/{on}/{f}"), f
      man = {"counts": "set exists (--caches_only)"} if a.caches_only else man
    S2 = C.load_set(s3, a.out)
    assert S2["pos"].size == idx.size, (S2["pos"].size, idx.size)
    n_c = 0
    have = {k.rsplit("/", 1)[1] for k in s3.list_keys(f"mix/conf/{ov}/{on}/")} if a.caches_only else set()
    with tempfile.TemporaryDirectory(dir=str(C.work())) as td:
        for k in s3.list_keys(f"mix/conf/{sv}/{sn}/"):
            name = k.rsplit("/", 1)[1]
            if name in have:
                continue
            loc = Path(td) / name
            s3.client.download_file(s3.bucket, k, str(loc))
            if name.endswith(".npz"):
                with np.load(loc) as z:
                    arr = {kk: (z[kk][idx] if z[kk].ndim and z[kk].shape[0] == off[-1] else z[kk]) for kk in z.files}
                np.savez(loc, **arr)
                n_c += 1
            store.put_new(s3, loc, f"mix/conf/{ov}/{on}/{name}")
            loc.unlink()
        n_h = 0
        for k in s3.list_keys("mix/hid/"):
            if k.endswith(f"/{C.tag_of(a.src)}.npy") and not (a.caches_only and store.exists(s3, (k[len(s3.prefix) + 1:] if s3.prefix and k.startswith(s3.prefix + "/") else k).rsplit("/", 1)[0] + f"/{C.tag_of(a.out)}.npy")):
                loc = Path(td) / "h.npy"
                s3.client.download_file(s3.bucket, k, str(loc))
                h = np.load(loc)
                assert h.shape[0] == off[-1]
                np.save(loc, h[idx])
                rel = k[len(s3.prefix) + 1:] if s3.prefix and k.startswith(s3.prefix + "/") else k
                store.put_new(s3, loc, rel.rsplit("/", 1)[0] + f"/{C.tag_of(a.out)}.npy")
                loc.unlink()
                n_h += 1
    print(json.dumps({"docs_kept": int(keep_doc.sum()), "docs": int(keep_doc.size), "scored_tokens": int(idx.size), "of": int(off[-1]), "caches": n_c, "hid": n_h, "counts": man["counts"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
