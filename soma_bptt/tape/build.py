"""Build the tape training data ``tape_v1`` (docs/SELF_GREP.md section 4).

    cands   sites of a real source (tape/mine.py): the training documents of the given shards, in order, up to a token cap
    synth   synthetic recall documents (tape/synth.py) as a source of their own, with their sites
    score   the loss on the 32 tokens after every site, without the call and with the call and its result in place
    stats   the distribution of the gain (loss without the call minus loss with it), by source and by distance
    write   keep the sites whose gain reaches the margin, write the documents with their calls to shards
            (--unscored: no filter; the far sites and a share of the near ones: the reader's training text)

The reader. The seed has never seen a grep result: with one in place its loss on the next tokens goes UP (about 18 nats
over 32 tokens on real text, measured 2026-11-13), so its own loss cannot say whether a call helps. The filter therefore
uses two models: the seed scores the plain document, and a reader (a copy of the seed trained briefly on unfiltered sites,
``--ckpt_aug``) scores the document with the calls. The reader has also read a little more text of these sources, so the
part of its advantage that has nothing to do with the calls is measured on the tokens away from every site and taken out
(``delta``, nats per token, per source).

Scoring layout: a document is cut where the trainer would restart the state, every 4,096 tokens from a random phase (and
the model restarts itself at every ``<|segment|>``); every piece runs from a cold state. The same phase is used for the
plain document and for the one with all candidate calls in place. Calls are scored together: a kept call's result may
help a later site a little, which this pass does not separate.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from . import mine
from . import tool as T

NEXT = 32               # tokens after a site that the filter reads
ROUTE = 4096
SITE_FIELDS = ("shard", "doc", "t", "k", "before", "after", "c", "gap", "cross")


def _tok():
    from ..data.tokenizer import get_tokenizer
    return get_tokenizer()


def _train_docs(src: str, shard_ids: list[int], min_doc: int, max_tokens: int, holdout_frac: float = 0.01, max_doc: int = 100_000) -> list[tuple[int, int]]:
    """(shard id, document index) of the training split, in order, documents of ``min_doc`` to ``max_doc`` tokens, until
    ``max_tokens`` tokens are reached. (A longer document costs the square of its length to mine: every site is an exact
    search of the text before it.)"""
    from ..data.shards import ShardReader
    out, n = [], 0
    for sid in shard_ids:
        r = ShardReader.open(src, sid)
        L = np.diff(r.offsets.astype(np.int64))
        for i in range(r.split_point(holdout_frac)):
            if min_doc <= L[i] <= max_doc:
                out.append((sid, i))
                n += int(L[i])
                if max_tokens and n >= max_tokens:
                    return out
    return out


def _sites_to_arrays(rows: list[tuple]) -> dict:
    a = np.asarray(rows, dtype=np.int64).reshape(-1, len(SITE_FIELDS))
    return {f: a[:, i] for i, f in enumerate(SITE_FIELDS)}


def _cands_chunk(args) -> list[tuple]:
    src, chunk, seed = args
    from ..data.shards import ShardReader
    readers: dict = {}
    rows = []
    for sid, i in chunk:
        r = readers.get(sid) or readers.setdefault(sid, ShardReader.open(src, sid))
        d = np.asarray(r.doc(i), dtype=np.int64)
        rng = np.random.default_rng([seed, sid, i])
        for s in mine.find_sites(d, rng):
            rows.append((sid, i, s.t, s.k, s.before, s.after, s.c, s.gap, int(s.cross)))
    return rows


def cmd_cands(src: str, shard_ids: list[int], out: str, max_tokens: int, min_doc: int, workers: int, seed: int) -> dict:
    import multiprocessing as mp
    docs = _train_docs(src, shard_ids, min_doc, max_tokens)
    chunks = [docs[i:i + 50] for i in range(0, len(docs), 50)]
    t0 = time.time()
    rows: list = []
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            for j, r in enumerate(pool.imap(_cands_chunk, [(src, c, seed) for c in chunks])):
                rows.extend(r)
                if j % 50 == 0:
                    print(f"[cands] {j}/{len(chunks)} chunks, {len(rows):,} sites, {time.time() - t0:.0f}s", flush=True)
    else:
        for c in chunks:
            rows.extend(_cands_chunk((src, c, seed)))
    arr = _sites_to_arrays(rows)
    np.savez(out, **arr, docs=np.asarray(docs, dtype=np.int64).reshape(-1, 2))
    info = {"src": src, "shards": shard_ids, "docs": len(docs), "sites": len(rows), "seconds": round(time.time() - t0, 1)}
    print(f"[cands] {json.dumps(info)}", flush=True)
    return info


def cmd_synth(hay_dirs: list[str], hay_shards: list[list[int]], out_dir: str, sites_out: str, tokens: int, seed: int, hay_tokens: int = 60_000_000) -> dict:
    """Synthetic documents on training text of the given sources (special tokens removed), written as source ``synth``
    under ``out_dir``."""
    from ..data.shards import ShardReader, ShardWriter
    from . import synth
    from .needle import sentence_ends
    tok = _tok()
    rng = np.random.default_rng([seed, 99])
    hays = []
    for src, sids in zip(hay_dirs, hay_shards):
        parts, n = [], 0
        for sid in sids:
            r = ShardReader.open(src, sid)
            cut = r.split_point(0.01)
            for i in rng.permutation(cut)[:200000]:
                d = np.asarray(r.doc(int(i)), dtype=np.int64)
                if d.shape[0] < 200:
                    continue
                parts.append(d[~T.is_special(d)])
                n += parts[-1].shape[0]
                if n >= hay_tokens // len(hay_dirs):
                    break
        h = np.concatenate(parts)
        hays.append((h, sentence_ends(tok, h)))
    w = ShardWriter(Path(out_dir) / "synth", "synth", tok.hash(), shard_tokens=10 ** 12)
    rows, spec, n, nd = [], [], 0, 0
    while n < tokens:
        h, e = hays[int(rng.integers(len(hays)))]
        doc, vpos, first = synth.make_doc(tok, h, e, rng)
        for s in synth.doc_sites(doc, vpos, rng):
            rows.append((0, nd, s.t, s.k, s.before, s.after, s.c, s.gap, int(s.cross)))
        spec.extend((nd, t) for t in first)
        w.add_document(doc)
        n += doc.shape[0]
        nd += 1
    w.close()
    sid = json.loads((Path(out_dir) / "synth" / "index.json").read_text())["shards"][0]["shard_id"]
    arr = _sites_to_arrays(rows)
    arr["shard"][:] = sid
    sp = np.asarray(spec, dtype=np.int64).reshape(-1, 2)
    np.savez(sites_out, **arr, docs=np.stack([np.full(nd, sid), np.arange(nd)], 1), spec_doc=sp[:, 0], spec_t=sp[:, 1])
    info = {"docs": nd, "tokens": n, "sites": len(rows), "first_statements": int(sp.shape[0]), "shard": int(sid)}
    print(f"[synth] {json.dumps(info)}", flush=True)
    return info


def _chunk_starts(n: int, phase: int) -> np.ndarray:
    """Piece starts of a document of ``n`` tokens: 0 and every position p with (p + phase) % 4096 == 0."""
    first = (ROUTE - phase) % ROUTE or ROUTE
    return np.concatenate(([0], np.arange(first, n, ROUTE))).astype(np.int64)


def _layout(lengths: list[int], phases: list[int]):
    """Flat piece table of documents laid end to end: ``(doc offsets, piece starts, piece lengths)``."""
    off = np.concatenate(([0], np.cumsum(lengths))).astype(np.int64)
    starts, lens = [], []
    for o, n, ph in zip(off[:-1], lengths, phases):
        s = _chunk_starts(int(n), int(ph))
        starts.append(o + s)
        lens.append(np.diff(np.concatenate((s, [n]))))
    return off, np.concatenate(starts), np.concatenate(lens)


def score_at(model, tokens: np.ndarray, seg_start: np.ndarray, seg_len: np.ndarray, need: np.ndarray, device="cpu", batch_tokens: int = 1 << 17,
             max_rows: int = 1024) -> np.ndarray:
    """``evalcache.score_segments`` for chosen positions only: ``log p(token t | the tokens before it in its piece)`` where
    ``need[t]``, 0 elsewhere (and at the first token of a piece). The body runs over every piece; the 200k-way head, most
    of the cost, only over the chosen positions."""
    import torch
    import torch.nn.functional as F
    from ..grow.library import ranges_index
    dev = torch.device(device)
    seg_start = np.asarray(seg_start, dtype=np.int64)
    seg_len = np.asarray(seg_len, dtype=np.int64)
    assert seg_len.size == 0 or int(seg_len.max()) <= int(model.cfg.route_every or seg_len.max()), "a piece longer than route_every"
    logp = np.zeros(int(tokens.shape[0]), dtype=np.float32)
    order = np.argsort(-seg_len, kind="stable")
    order = order[seg_len[order] >= 2]
    W = model.head_weight()
    i = 0
    with torch.no_grad():
        while i < order.size:
            Lb = int(seg_len[order[i]])
            idx = order[i:i + max(1, min(max_rows, batch_tokens // Lb))]
            i += idx.size
            lens = seg_len[idx]
            src = ranges_index(seg_start[idx], lens)
            row = np.repeat(np.arange(idx.size), lens)
            col = np.arange(src.size) - np.repeat(np.cumsum(lens) - lens, lens)
            pick = need[src] & (col >= 1)
            if not pick.any():
                continue
            batch = np.zeros((idx.size, Lb), dtype=np.int64)
            batch[row, col] = np.asarray(tokens)[src]
            x_cpu = np.ascontiguousarray(batch[:, :-1])
            x = torch.from_numpy(x_cpu).to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                h = model(x, tokens_cpu=x_cpu).hidden
            r = torch.from_numpy(row[pick]).to(dev)
            c = torch.from_numpy(col[pick] - 1).to(dev)
            hs = h[r, c]
            y = torch.from_numpy(batch[row[pick], col[pick]]).to(dev)
            out = []
            for j in range(0, hs.shape[0], 4096):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    lg = hs[j:j + 4096] @ W.t()
                out.append(F.cross_entropy(lg.float(), y[j:j + 4096], reduction="none"))
            logp[src[pick]] = -torch.cat(out).float().cpu().numpy()
    if not np.isfinite(logp).all():
        raise FloatingPointError("non-finite log-probabilities")
    return logp


def score_docs(model, docs: list[np.ndarray], sites: list[list[mine.Site]], phases: list[int], device: str, batch_tokens: int = 1 << 17,
               model_aug=None, away: int = 64, ctrl_every: int = 8):
    """Loss of the ``NEXT`` tokens after every site, without (``nllp``, by ``model``) and with (``nlla``, by ``model_aug``
    or ``model``) the calls in place, and which of those tokens count (``valid``: inside the document and scored in both
    layouts). One row per site, documents in order, sites by position. ``ctrl`` (documents, 3): the loss sums of the two
    passes over a sample (one in ``ctrl_every``) of the document tokens at least ``away`` tokens after every site, and
    their number."""
    aug = [mine.augment(d, s) for d, s in zip(docs, sites)]
    flat_p = np.concatenate(docs)
    flat_a = np.concatenate([a[0] for a in aug])
    off_p, st_p, ln_p = _layout([d.shape[0] for d in docs], phases)
    off_a, st_a, ln_a = _layout([a[0].shape[0] for a in aug], phases)
    sc_p = np.ones(flat_p.shape[0], dtype=bool)
    sc_p[st_p] = False                                            # the first token of a piece has no prediction
    sc_a = np.ones(flat_a.shape[0], dtype=bool)
    sc_a[st_a] = False
    need_p = np.zeros(flat_p.shape[0], dtype=bool)
    need_a = np.zeros(flat_a.shape[0], dtype=bool)
    plan = []
    for di, (d, ss) in enumerate(zip(docs, sites)):
        _a, pos, ins = aug[di]
        L = d.shape[0]
        op, oa = int(off_p[di]), int(off_a[di])
        ss = sorted(ss, key=lambda s: s.t)
        shift = np.zeros(L, dtype=np.int64)
        near = np.zeros(L, dtype=bool)
        rows = []
        for si, s in enumerate(ss):
            m = min(NEXT, L - s.t)
            ia = oa + int(pos[si])
            need_p[op + s.t:op + s.t + m] = True
            need_a[ia:ia + m] = True
            shift[s.t:] += int(ins[si])
            near[s.t:s.t + away] = True
            rows.append((op + s.t, ia, m))
        pa = oa + np.arange(L) + shift                            # where every plain token sits in the text with the calls
        c = sc_p[op:op + L] & sc_a[pa] & ~near & (np.arange(L) % ctrl_every == 0)
        cp, ca = op + np.flatnonzero(c), pa[c]
        need_p[cp] = True
        need_a[ca] = True
        plan.append((rows, cp, ca))
    lp_p = score_at(model, flat_p, st_p, ln_p, need_p, device, batch_tokens)
    lp_a = score_at(model_aug if model_aug is not None else model, flat_a, st_a, ln_a, need_a, device, batch_tokens)
    n = sum(len(s) for s in sites)
    nllp = np.zeros((n, NEXT), dtype=np.float32)
    nlla = np.zeros((n, NEXT), dtype=np.float32)
    valid = np.zeros((n, NEXT), dtype=bool)
    ctrl = np.zeros((len(docs), 3), dtype=np.float64)
    r = 0
    for di, (rows, cp, ca) in enumerate(plan):
        for ip, ia, m in rows:
            nllp[r, :m] = -lp_p[ip:ip + m]
            nlla[r, :m] = -lp_a[ia:ia + m]
            valid[r, :m] = sc_p[ip:ip + m] & sc_a[ia:ia + m]
            r += 1
        ctrl[di] = (-lp_p[cp].sum(), -lp_a[ca].sum(), cp.shape[0])
    return nllp, nlla, valid, ctrl


def _group_sites(z) -> dict:
    """{(shard, doc): [Site ...] sorted by t}."""
    out: dict = {}
    cols = [np.asarray(z[f]).tolist() for f in SITE_FIELDS]          # an .npz member is read from disk at every access: read each once
    for sid, di, t, k, b, a, c, gap, cross in zip(*cols):
        out.setdefault((sid, di), []).append(mine.Site(t, k, b, a, c, gap, bool(cross)))
    for v in out.values():
        v.sort(key=lambda s: s.t)
    return out


def _phase(seed: int, sid: int, doc: int) -> int:
    return int(np.random.default_rng([seed, 7, sid, doc]).integers(0, ROUTE))


def cmd_score(ckpt: str, src: str, sites_path: str, out: str, part: int, parts: int, device: str, seed: int, group_tokens: int = 4_000_000,
              batch_tokens: int = 1 << 17, ckpt_aug: str = "", max_docs: int = 0, skip_docs: int = 0) -> dict:
    """``ckpt`` scores the plain documents; ``ckpt_aug`` (the reader) the documents with the calls, else ``ckpt`` does both.
    ``max_docs``: only the first documents of this part (a trial pass); ``skip_docs``: not the first ones, or with -1 not
    the ones an earlier pass has scored (a pass that adds to an earlier one: give it another ``out``)."""
    from ..data.shards import ShardReader
    from ..grow.evalcache import load_model
    z = np.load(sites_path)
    groups = _group_sites(z)
    keys = [k for j, k in enumerate(sorted(groups)) if j % parts == part]
    if skip_docs < 0:                               # skip every document an earlier pass of this source has scored
        done = set()
        for q in sorted(Path(sites_path).parent.glob(Path(sites_path).name.replace(".sites.npz", ".score.*.npz"))):
            if q.resolve() != Path(out).resolve():
                zq = np.load(q)
                done.update(zip(zq["cshard"].tolist(), zq["cdoc"].tolist()))
        keys = [k for k in keys if k not in done]
    else:
        keys = keys[skip_docs:]
    if max_docs:
        keys = keys[:max_docs]
    model, _cfg, st = load_model(ckpt, device=device)
    model_aug = load_model(ckpt_aug, device=device)[0] if ckpt_aug else None
    readers: dict = {}
    res = {f: [] for f in ("shard", "doc", "t", "nllp", "nlla", "valid", "cshard", "cdoc", "ctrl")}
    t0 = time.time()
    done_tok = 0
    i = 0
    while i < len(keys):
        docs, sites, phases, ks, n = [], [], [], [], 0
        while i < len(keys) and (n < group_tokens or not docs):
            sid, di = keys[i]
            r = readers.get(sid) or readers.setdefault(sid, ShardReader.open(src, sid))
            d = np.asarray(r.doc(di), dtype=np.int64)
            docs.append(d)
            sites.append(groups[(sid, di)])
            phases.append(_phase(seed, sid, di))
            ks.append((sid, di))
            n += d.shape[0]
            i += 1
        nllp, nlla, valid, ctrl = score_docs(model, docs, sites, phases, device, batch_tokens, model_aug)
        res["ctrl"].append(ctrl)
        for (sid, di), ss in zip(ks, sites):
            res["cshard"].append(sid)
            res["cdoc"].append(di)
            for s in ss:
                res["shard"].append(sid)
                res["doc"].append(di)
                res["t"].append(s.t)
        res["nllp"].append(nllp)
        res["nlla"].append(nlla)
        res["valid"].append(valid)
        done_tok += n
        print(f"[score] part {part}/{parts}: {i}/{len(keys)} documents, {done_tok:,} tokens, {time.time() - t0:.0f}s "
              f"({2.2 * done_tok / max(1e-9, time.time() - t0):,.0f} scored tok/s)", flush=True)
    np.savez(out, shard=np.asarray(res["shard"], dtype=np.int64), doc=np.asarray(res["doc"], dtype=np.int64), t=np.asarray(res["t"], dtype=np.int64),
             nllp=np.concatenate(res["nllp"]).astype(np.float16) if res["nllp"] else np.zeros((0, NEXT), np.float16),
             nlla=np.concatenate(res["nlla"]).astype(np.float16) if res["nlla"] else np.zeros((0, NEXT), np.float16),
             valid=np.concatenate(res["valid"]) if res["valid"] else np.zeros((0, NEXT), bool),
             cshard=np.asarray(res["cshard"], dtype=np.int64), cdoc=np.asarray(res["cdoc"], dtype=np.int64),
             ctrl=np.concatenate(res["ctrl"]) if res["ctrl"] else np.zeros((0, 3)), two_models=np.asarray(bool(ckpt_aug)))
    info = {"ckpt": str(ckpt), "ckpt_aug": str(ckpt_aug), "step": st.get("step"), "documents": len(keys), "tokens": done_tok, "seconds": round(time.time() - t0, 1)}
    Path(str(out) + ".json").write_text(json.dumps(info))
    return info


def load_scores(work: str, name: str, skip_first: int = 0, prior: float = 256.0) -> dict:
    """Sites of a source joined with their scores: every field of the sites file plus ``gain`` (nats over the valid tokens
    of the next 32, the first ``skip_first`` left out), ``n_valid``, ``nllp`` and ``nlla`` sums. With a reader
    (two models), the reader's advantage over the seed away from every site is taken out of the gain, in nats per token:
    ``delta`` for the source, and for each document its own value pulled toward ``delta`` (``prior`` control tokens)."""
    w = Path(work)
    z = dict(np.load(w / f"{name}.sites.npz"))
    key = {k: i for i, k in enumerate(zip(z["shard"].tolist(), z["doc"].tolist(), z["t"].tolist()))}
    n = z["t"].shape[0]
    gain = np.full(n, np.nan, dtype=np.float32)
    nv = np.zeros(n, dtype=np.int32)
    sp = np.zeros(n, dtype=np.float32)
    sa = np.zeros(n, dtype=np.float32)
    first = np.full(n, np.nan, dtype=np.float32)
    ctrl = np.zeros(3, dtype=np.float64)
    two = False
    cdoc: dict = {}                                 # (shard, doc) -> its control sums
    for p in sorted(w.glob(f"{name}.score.*.npz")):
        s = dict(np.load(p))
        ctrl += s["ctrl"].sum(0) if "ctrl" in s and s["ctrl"].size else 0.0
        two = two or ("two_models" in s and bool(s["two_models"]))
        v = s["valid"].copy()
        v[:, :skip_first] = False
        a = s["nllp"].astype(np.float32)
        b = s["nlla"].astype(np.float32)
        idx = np.asarray([key[k] for k in zip(s["shard"].tolist(), s["doc"].tolist(), s["t"].tolist())], dtype=np.int64)
        gain[idx] = ((a - b) * v).sum(1)
        if "ctrl" in s:
            for k, row in zip(zip(s["cshard"].tolist(), s["cdoc"].tolist()), s["ctrl"]):
                cdoc[k] = row
        nv[idx] = v.sum(1)
        sp[idx] = (a * v).sum(1)
        sa[idx] = (b * v).sum(1)
        first[idx] = np.where(s["valid"][:, 0], a[:, 0] - b[:, 0], np.nan)
    delta = float((ctrl[0] - ctrl[1]) / ctrl[2]) if (two and ctrl[2] > 0) else 0.0
    raw = gain.copy()
    if two and cdoc:
        # per document, pulled toward the source's value: (its own control difference + prior * delta) / (its control tokens + prior)
        dd = np.asarray([(cdoc[k][0] - cdoc[k][1] + prior * delta) / (cdoc[k][2] + prior) if k in cdoc else delta
                         for k in zip(z["shard"].tolist(), z["doc"].tolist())], dtype=np.float32)
        gain = gain - dd * nv
    else:
        gain = gain - delta * nv
    out = {f: z[f] for f in SITE_FIELDS}
    out.update(gain=gain, raw_gain=raw, n_valid=nv, nllp=sp, nlla=sa, first=first, docs=z["docs"], delta=delta, control_tokens=int(ctrl[2]),
               control_loss=(float(ctrl[0] / max(1.0, ctrl[2])), float(ctrl[1] / max(1.0, ctrl[2]))))
    return out


def cmd_stats(work: str, names: list[str], out: Optional[str] = None, skip_first: int = 0) -> dict:
    res = {}
    for name in names:
        s = load_scores(work, name, skip_first)
        ok = np.isfinite(s["gain"]) & (s["n_valid"] >= 8)
        g = s["gain"][ok]
        far = (s["cross"][ok] > 0) | (s["gap"][ok] >= ROUTE)
        r = {"sites": int(s["t"].shape[0]), "scored": int(ok.sum()), "delta": s["delta"], "control_loss_plain_aug": s["control_loss"],
             "control_tokens": s["control_tokens"],
             "gain_pct": {str(q): float(np.percentile(g, q)) for q in (5, 10, 25, 50, 75, 90, 95)} if g.size else {},
             "first_token_gain_median": float(np.nanmedian(s["first"][ok])) if g.size else None,
             "share_gain_ge": {str(m): float((g >= m).mean()) for m in (0, 1, 2, 4, 6, 8, 12, 16)} if g.size else {},
             "far": {"share": float(far.mean()) if g.size else None, "median_gain": float(np.median(g[far])) if far.any() else None,
                     "share_ge_4": float((g[far] >= 4).mean()) if far.any() else None},
             "near": {"median_gain": float(np.median(g[~far])) if (~far).any() else None, "share_ge_4": float((g[~far] >= 4).mean()) if (~far).any() else None},
             "by_gap": {}}
        gap = s["gap"][ok]
        for lo, hi in ((0, 256), (256, 512), (512, 1024), (1024, 2048), (2048, 4096), (4096, 10 ** 9)):
            m = (gap >= lo) & (gap < hi) & ~(s["cross"][ok] > 0)
            if m.any():
                r["by_gap"][f"{lo}-{hi}"] = {"n": int(m.sum()), "median_gain": float(np.median(g[m])), "share_ge_4": float((g[m] >= 4).mean()),
                                              "mean_nllp": float(s["nllp"][ok][m].mean()), "mean_nlla": float(s["nlla"][ok][m].mean())}
        res[name] = r
        print(f"[stats] {name}: {json.dumps(r)}", flush=True)
    if out:
        Path(out).write_text(json.dumps(res, indent=1))
    return res


def cmd_write(work: str, names: list[str], srcs: list[str], out_dir: str, margin: float, max_tokens: int, min_density: float, miss_frac: float,
              synth_share: float, seed: int, skip_first: int = 0, shard_tokens: int = 250_000_000, source_name: str = "tape_v1",
              shares: Optional[dict] = None, unscored: bool = False, near_keep: float = 0.3, flags: bool = False, spec_frac: float = 0.0,
              keep_all: tuple = ()) -> dict:
    """Write the kept documents, shuffled across sources. ``min_density``: kept calls per token a real document needs
    (a document with fewer is plain text and stays out). ``miss_frac``: this share of the documents loses a random
    part of its start, so some of its calls find nothing: the model sees misses that are real. ``shares``: the most
    each source may take of ``max_tokens`` (synthetic: ``synth_share``). ``spec_frac`` (synthetic documents): this share
    of the places where an item is stated for the first time gets a call too. It finds nothing; no loss can drop there,
    so these calls bypass the filter: they teach asking first where a value is about to be given."""
    from ..data.shards import ShardReader, ShardWriter
    tok = _tok()
    rng = np.random.default_rng([seed, 5])
    entries = []                                    # (name index, shard, doc, [sites], tokens)
    n_spec = 0
    info = {"margin": None if unscored else margin, "flags": flags, "unscored": unscored, "near_keep": near_keep if unscored else None, "skip_first": skip_first,
            "min_density": min_density, "miss_frac": miss_frac, "sources": {}}
    for ni, name in enumerate(names):
        if unscored or name in keep_all:
            # unscored: the reader's text (every far site, a share of the near ones). keep_all: a source whose sites are
            # all kept without scores (synthetic lookups: asking is the rule there, and the filter kept 92% of them)
            z = dict(np.load(Path(work) / f"{name}.sites.npz"))
            s = {f: z[f] for f in SITE_FIELDS}
            s["docs"] = z["docs"]
            ok = np.ones(s["t"].shape[0], dtype=bool)
            far = (s["cross"] > 0) | (s["gap"] >= ROUTE)
            keep = ok.copy() if name in keep_all else far | (np.random.default_rng([seed, 11, ni]).random(ok.shape[0]) < near_keep)
        else:
            s = load_scores(work, name, skip_first)
            ok = np.isfinite(s["gain"]) & (s["n_valid"] >= 8)
            keep = ok & (s["gain"] >= margin)
            info.setdefault("delta", {})[name] = s["delta"]
        per: dict = {}
        kk = np.flatnonzero(keep)
        for sid, di, t, k, b, a, c, gap, cross in zip(*[np.asarray(s[f])[kk].tolist() for f in SITE_FIELDS]):
            per.setdefault((sid, di), []).append(mine.Site(t, k, b, a, c, gap, bool(cross)))
        if spec_frac > 0 and name.startswith("synth"):
            z = np.load(Path(work) / f"{name}.sites.npz")
            if "spec_t" in z.files:
                sd, stt = z["spec_doc"], z["spec_t"]
                pick = np.random.default_rng([seed, 13, ni]).random(sd.shape[0]) < spec_frac
                sid0 = int(s["docs"][0, 0])
                for di, t in zip(sd[pick].tolist(), stt[pick].tolist()):
                    ss = per.setdefault((sid0, di), [])
                    if all(abs(x.t - t) >= 24 for x in ss):
                        ss.append(mine.Site(t, 3, 0, T.AFTER_MENU[0], 0, 0, False))
                        n_spec += 1
                for v in per.values():
                    v.sort(key=lambda x: x.t)
        readers = {}
        n_docs = 0
        for (sid, di), ss in per.items():
            rd = readers.get(sid) or readers.setdefault(sid, ShardReader.open(srcs[ni], sid))
            L = rd.doc_len(di)
            if not name.startswith("synth") and len(ss) < min_density * L:
                continue
            entries.append((ni, sid, di, ss, L))
            n_docs += 1
        info["sources"][name] = {"sites": int(s["t"].shape[0]), "scored": int(ok.sum()), "kept_sites": int(keep.sum()),
                                 "kept_share": float(keep.sum() / max(1, ok.sum())), "documents_with_kept": len(per), "documents_dense_enough": n_docs}
    order = rng.permutation(len(entries))
    cap = {ni: (shares or {}).get(name, synth_share if name == "synth" else 1.0) * max_tokens for ni, name in enumerate(names)}
    used = {ni: 0 for ni in range(len(names))}
    w = ShardWriter(Path(out_dir) / source_name, source_name, tok.hash(), shard_tokens=shard_tokens)
    readers: dict = {}
    tot = calls = misses = cropped = ndoc = ins_tokens = 0
    for j in order:
        ni, sid, di, ss, L = entries[j]
        if tot >= max_tokens:
            break
        if used[ni] + L > cap[ni]:
            continue
        rd = readers.get((ni, sid)) or readers.setdefault((ni, sid), ShardReader.open(srcs[ni], sid))
        d = np.asarray(rd.doc(di), dtype=np.int64)
        mid = ss[len(ss) // 2]
        if rng.random() < miss_frac and mid.t - mid.k - 8 > 1:
            # drop the start of the document up to a point before its middle site: the calls search a shorter tape
            cut = int(rng.integers(1, mid.t - mid.k - 8))
            ss2 = [mine.Site(s.t - cut + 1, s.k, s.before, s.after, s.c, s.gap, s.cross) for s in ss if s.t - s.k - cut >= 8]
            if ss2:
                d = np.concatenate(([tok.segment], d[cut:]))
                ss = ss2
                cropped += 1
        a, pos, ins = mine.augment(d, ss)
        for p_, n_ in zip(pos, ins):
            res = a[p_ - n_:p_]
            misses += int(res[-2] == T.ids().result)             # an empty result: the two markers side by side
        if flags:
            a = T.add_flags(a)                              # the "tape on" flag, where the decoder feeds it at inference
        w.add_document(a)
        used[ni] += a.shape[0]
        tot += a.shape[0]
        calls += len(ss)
        ins_tokens += int(ins.sum())
        ndoc += 1
    w.close()
    info.update(spec_frac=spec_frac, speculative_sites_offered=n_spec, documents=ndoc, tokens=tot, calls=calls, misses=misses, cropped_documents=cropped, inserted_tokens=ins_tokens,
                tokens_by_source={names[ni]: int(v) for ni, v in used.items()}, tokens_per_call=tot / max(1, calls))
    (Path(out_dir) / source_name / "tape_info.json").write_text(json.dumps(info, indent=1))
    print(f"[write] {json.dumps(info)}", flush=True)
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cands", "synth", "score", "stats", "write"])
    ap.add_argument("--src", default="", help="source directory (cands, score); comma list in the order of --names (write, synth: the text sources)")
    ap.add_argument("--shards", default="", help="shard ids, comma list (synth: one list per source, separated by /)")
    ap.add_argument("--work", default="")
    ap.add_argument("--name", default="")
    ap.add_argument("--names", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--max_tokens", type=float, default=0)
    ap.add_argument("--min_doc", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--margin", type=float, default=4.0)
    ap.add_argument("--skip_first", type=int, default=0)
    ap.add_argument("--min_density", type=float, default=1 / 3000)
    ap.add_argument("--miss_frac", type=float, default=0.05)
    ap.add_argument("--synth_share", type=float, default=0.10)
    ap.add_argument("--shares", default="", help="write: name=share,... the most a source may take of --max_tokens")
    ap.add_argument("--batch_tokens", type=int, default=1 << 17)
    ap.add_argument("--ckpt_aug", default="", help="score: the reader, which scores the documents with the calls in place")
    ap.add_argument("--max_docs", type=int, default=0, help="score: only the first documents of the part")
    ap.add_argument("--skip_docs", type=int, default=0, help="score: skip the first documents of the part; -1 = skip the documents an earlier pass has scored")
    ap.add_argument("--tag", default="", help="score: a suffix of the part's file name, so that a second pass adds to the first")
    ap.add_argument("--hay_tokens", type=float, default=60e6, help="synth: tokens of real text the documents are cut from")
    ap.add_argument("--unscored", type=int, default=0, help="write: no filter (the reader's training text)")
    ap.add_argument("--near_keep", type=float, default=0.3)
    ap.add_argument("--source_name", default="tape_v1")
    ap.add_argument("--flags", type=int, default=0, help="write: put the tape-on flag into the documents (tool.add_flags)")
    ap.add_argument("--keep_all", default="", help="write: comma list of sources whose sites are all kept, without scores")
    ap.add_argument("--spec_frac", type=float, default=0.0, help="write: share of the first statements of synthetic items that get a call (it misses)")
    a = ap.parse_args(argv)
    ints = lambda s: [int(x) for x in s.split(",") if x]
    if a.cmd == "cands":
        cmd_cands(a.src, ints(a.shards), str(Path(a.work) / f"{a.name}.sites.npz"), int(a.max_tokens), a.min_doc, a.workers, a.seed)
    elif a.cmd == "synth":
        cmd_synth(a.src.split(","), [ints(x) for x in a.shards.split("/")], a.out, str(Path(a.work) / f"{a.name or 'synth'}.sites.npz"), int(a.max_tokens),
                  a.seed, int(a.hay_tokens))
    elif a.cmd == "score":
        cmd_score(a.ckpt, a.src, str(Path(a.work) / f"{a.name}.sites.npz"), str(Path(a.work) / f"{a.name}.score.{a.part}{a.tag}.npz"), a.part, a.parts,
                  a.device, a.seed, batch_tokens=a.batch_tokens, ckpt_aug=a.ckpt_aug, max_docs=a.max_docs, skip_docs=a.skip_docs)
    elif a.cmd == "stats":
        cmd_stats(a.work, a.names.split(","), a.out or None, a.skip_first)
    else:
        shares = dict((k, float(v)) for k, v in (x.split("=") for x in a.shares.split(",") if x))
        cmd_write(a.work, a.names.split(","), a.src.split(","), a.out, a.margin, int(a.max_tokens), a.min_density, a.miss_frac, a.synth_share, a.seed,
                  a.skip_first, shares=shares, unscored=bool(a.unscored), near_keep=a.near_keep, source_name=a.source_name, flags=bool(a.flags), spec_frac=a.spec_frac, keep_all=tuple(x for x in a.keep_all.split(",") if x))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
