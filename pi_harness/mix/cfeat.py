"""The combiner study's inputs (PIMIX.md section 12): what the four bodies of a mixture say at every scored token, stored once.

    python -m pi_harness.mix.cfeat --seed parent --label r --role fit --sets research:ROUTER-chat,research:ROUTER-general --shard 0 --shards 8

The four bodies of a segment are the seed and the three experts of a stored choice (``mix/comb.py --choice_out <label>``: the router's
choice, out of fold on the fit sets). Every body reads the segment from a cold state, as everywhere in the study. Per scored token
and body this stores

  lp, ent      the log-probability of the true token and the entropy of the body's prediction
  topv         its 8 largest log-probabilities (``topv[..., 0]`` is the confidence cache's ``lmax``); ``top1`` the most likely token
  uid, ulp     the union of the four bodies' 4 most likely tokens (at most 16, -1 after the last) and EVERY body's log-probability
               of each of them: what a correction of the mixed logits needs; ``yu`` the place of the true token in the union, -1
               when it is not there
  hp           the body's final hidden vector (1,024) as 256 whitened principal components (fitted on shard 0 of the fit sets,
               the four bodies pooled). ``hraw``: the vector itself for every ``--raw_mod``-th segment, to measure what the
               reduction costs.
Nothing here is computed from the token a position predicts, except lp and yu, which a combiner may only use at LATER positions.
-> ``pi_harness/mix/cfeat/<label>/<role>/<shard>of<shards>.npz`` (+ ``_hp.npy``, ``_hraw.npz``), the ``.json`` last. The experts are
read only. One shard holds its hidden vectors in memory (8 KB per token): 4M tokens = 32 GB."""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from . import common as C

TOPK, UNION, PCA, D_IN = 8, 4, 256, 1024
PAD_LP = -30.0


def token_stats(h, Wt, y, chunk: int = 1536) -> dict:
    """``h`` (n, d) float32, ``Wt`` (d, V) float32, ``y`` (n,) the true tokens -> lp, ent, logz (n,), topv (n, TOPK), topi (n, TOPK).
    At most two (chunk, V) arrays at a time: 2.5 GB at 200,064 tokens (4,096 rows and four arrays ran a 32 GB card out of memory beside
    a body's own batch, 2026-11-30)."""
    import torch
    out = {k: [] for k in ("lp", "ent", "logz", "topv", "topi")}
    for a in range(0, h.shape[0], chunk):
        ls = h[a:a + chunk] @ Wt
        lz = torch.logsumexp(ls, dim=-1)
        ls -= lz[:, None]
        tv, ti = ls.topk(TOPK, dim=-1)
        out["lp"].append(ls.gather(1, y[a:a + chunk, None]).squeeze(1))
        out["ent"].append(-(ls.exp().mul_(ls)).sum(dim=-1))
        del ls
        out["logz"].append(lz)
        out["topv"].append(tv)
        out["topi"].append(ti)
    return {k: torch.cat(v) for k, v in out.items()}


def union_ids(topi):
    """``topi`` (n, M, >= UNION) the bodies' most likely tokens -> (n, M * UNION) int64: the distinct tokens of their first UNION,
    ascending, -1 after the last."""
    import torch
    ids = topi[:, :, :UNION].reshape(topi.shape[0], -1).long()
    big = torch.iinfo(torch.int64).max
    s = ids.sort(dim=1).values
    dup = torch.zeros_like(s, dtype=torch.bool)
    dup[:, 1:] = s[:, 1:] == s[:, :-1]
    s = torch.where(dup, torch.full_like(s, big), s).sort(dim=1).values
    return torch.where(s == big, torch.full_like(s, -1), s)


def union_stats(h, logz, topi, W, y) -> dict:
    """``h`` (n, M, d) float32, ``logz`` (n, M), ``topi`` (n, M, TOPK), ``W`` (V, d) the output layer, ``y`` (n,) ->
    uid (n, M * UNION), ulp (n, M, M * UNION) every body's log-probability of every union token (PAD_LP where there is none), yu (n,)."""
    import torch
    uid = union_ids(topi)
    ok = uid >= 0
    E = W[uid.clamp(min=0)]                                           # (n, U, d)
    ulp = torch.einsum("nmd,nud->nmu", h, E) - logz[:, :, None]
    ulp = torch.where(ok[:, None, :], ulp, torch.full_like(ulp, PAD_LP))
    hit = uid == y[:, None]
    yu = torch.where(hit.any(dim=1), hit.float().argmax(dim=1), torch.full_like(y, -1))
    return {"uid": uid, "ulp": ulp, "yu": yu}


def shard_segments(D: dict, every: list, shard: int, shards: int) -> np.ndarray:
    """The segments of one shard: per set every ``every[i]``-th segment, those with scored tokens, then every ``shards``-th of them."""
    n = np.diff(D["off"])
    segs = np.sort(np.concatenate([np.flatnonzero(D["spec"] == i)[::every[i]] for i in range(len(D["specs"]))]))
    return segs[n[segs] > 0][shard::shards]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--role", required=True, choices=("fit", "eval"))
    ap.add_argument("--sets", required=True)
    ap.add_argument("--swap", default="")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--every", default="", help="per set, every n-th segment (comma list along --sets; default 1)")
    ap.add_argument("--raw_mod", type=int, default=12, help="the raw hidden vectors are kept for the segments whose number is a multiple of this")
    ap.add_argument("--limit", type=int, default=0, help="at most this many segments (a smoke run)")
    ap.add_argument("--choice_label", default="", help="the label whose stored choice is used (default: --label)")
    ap.add_argument("--no_hid", type=int, default=0, help="1 = no hidden vectors are stored (no principal components, no raw vectors): all the logit correction needs")
    a = ap.parse_args(argv)
    import torch
    from pi_harness import store
    from pi_harness.mix import ceil as Z
    from pi_harness.mix.attn import mem_note, room
    from pi_harness.mix.score import score_scored
    from pi_harness.train.post import pull_parent
    from soma_bptt.grow import evalcache as ec
    from soma_bptt.grow.hid_cache import fit_pca
    from soma_bptt.grow.library import ranges_index
    s3, rs = store.mine(), store.research()
    W = C.work()
    dev = "cuda"
    log = lambda s: print(s, flush=True)                                          # noqa: E731
    t00 = time.time()
    stem = f"mix/cfeat/{a.label}/{a.role}/{a.shard}of{a.shards}"
    if store.exists(s3, stem + ".json"):
        log(f"[cfeat] {stem} is there already")
        return 0
    specs = a.sets.split(",")
    sets = [C.load_set(s3, sp) for sp in specs]
    D = Z.cat_sets(sets, [C.turns_of(S) for S in sets])
    n = np.diff(D["off"])
    f = W / "cfeat" / a.label / "choice.npz"
    f.parent.mkdir(parents=True, exist_ok=True)
    s3.client.download_file(s3.bucket, s3.key(f"mix/cfeat/{a.choice_label or a.label}/choice.npz"), str(f))
    with np.load(f) as z:
        ch = z[f"ch_{a.role}"]
        meta = json.loads(str(z["meta"]))
    assert ch.shape[0] == n.size, (ch.shape, n.size)
    assert meta[a.role] == a.sets and meta["swap"] == a.swap and meta["seed"] == a.seed, (meta, a.sets)
    every = [int(x) for x in a.every.split(",")] if a.every else [1] * len(specs)
    segs = shard_segments(D, every, a.shard, a.shards)[:a.limit or None]
    tok = ranges_index(D["off"][segs], n[segs])
    T, M = int(tok.size), 1 + ch.shape[1]
    row0 = np.concatenate([[0], np.cumsum(n[segs])])
    need = T * M * D_IN * 2 / 2 ** 30
    log(f"[cfeat] {stem}: {segs.size:,} segments, {T:,} scored tokens x {M} bodies; hidden vectors {need:.1f} GB in memory ({mem_note()})")
    assert need + 12 < room(), f"not enough memory for this shard: {need:.1f} GB needed ({mem_note()}); use more shards"
    hid = np.zeros((T, M, D_IN), dtype=np.float16)
    A = {"lp": np.zeros((T, M), np.float32), "ent": np.zeros((T, M), np.float32), "logz": np.zeros((T, M), np.float32), "topv": np.zeros((T, M, TOPK), np.float32),
         "topi": np.zeros((T, M, TOPK), np.int32)}
    y_all = torch.as_tensor(np.asarray(D["tokens"])[D["pos"][tok]].astype(np.int64), device=dev)
    pull_parent(rs)
    pool = C.pool(rs, a.swap)
    head = {}

    def load_seed():
        if a.seed == "parent":
            return ec.load_model(str(C.PARENT_DIR), device=dev)[0]
        d = W / "runs" / a.seed
        if not (d / "master.pt").exists():
            s3.download_dir(a.seed, d)
        return ec.load_model(str(d), str(C.PARENT_DIR), dev)[0]

    def fetch(i: int):
        key = pool[i][1]
        d = W / "bodies" / key.replace(":", "_")
        if not (d / "state.json").exists():
            (store.mine().download_dir(key[3:], d) if key.startswith("pi:") else store.research().download_dir(key, d))      # (a client per thread)
        C.drop_cache(d)
        return d

    def run(model, which: np.ndarray, slot: int) -> None:
        """``which``: indices into ``segs``."""
        if not which.size:
            return
        sg = segs[which]
        sub = {"tokens": D["tokens"], "mask": D["mask"], "seg_start": D["seg_start"][sg], "seg_len": D["seg_len"][sg], "pos": D["pos"][ranges_index(D["off"][sg], n[sg])]}
        rows = ranges_index(row0[which], n[sg])

        def put(h, j):
            r = rows[j]
            hh = h.half()
            hid[r, slot] = hh.cpu().numpy()
            st = token_stats(hh.float(), head["Wt"], y_all[torch.as_tensor(r, device=dev)])       # from the stored precision: the union pass repeats it exactly
            for k_, v_ in st.items():
                A[k_][r, slot] = v_.cpu().numpy()
        score_scored(model, sub, dev, on_h=put, stats=False)
    m = load_seed()
    head["W"] = m.head_weight().detach().float().contiguous()                     # the frozen output layer every body shares
    head["Wt"] = head["W"].t().contiguous()
    run(m, np.arange(segs.size), 0)
    del m
    torch.cuda.empty_cache()
    log(f"[cfeat] the seed is done: mean loss {-A['lp'][:, 0].astype(np.float64).mean():.4f} ({time.time() - t00:.0f}s; {mem_note()})")
    chn = ch[segs]
    used = np.unique(chn)
    from concurrent.futures import ThreadPoolExecutor
    import shutil
    ex = ThreadPoolExecutor(4)
    futs = {}
    for i, e in enumerate(used):
        for e2 in used[i:i + 8]:                                                  # the next snapshots come in while this expert runs; a snapshot leaves
            if int(e2) not in futs:                                               # the disk once it is loaded (8 jobs of a node x 123 snapshots are 290 GB)
                futs[int(e2)] = ex.submit(fetch, int(e2))
        d = futs.pop(int(e)).result()
        m = ec.load_model(str(d), str(C.PARENT_DIR), dev)[0]
        shutil.rmtree(d, ignore_errors=True)
        for j in range(chn.shape[1]):
            run(m, np.flatnonzero(chn[:, j] == e), 1 + j)
        del m
        torch.cuda.empty_cache()
        if (i + 1) % 16 == 0 or i + 1 == used.size:
            log(f"[cfeat] {i + 1} of {used.size} experts done ({time.time() - t00:.0f}s; {mem_note()})")
            if room() < 4:
                raise MemoryError(f"under 4 GB of memory left ({mem_note()})")
    ex.shutdown()
    assert np.isfinite(A["lp"]).all() and (A["logz"] != 0).all(), "a body has not scored some token"

    # the principal components: fitted once, on shard 0 of the fit sets, over the four bodies' vectors
    pk = f"mix/cfeat/{a.label}/pca{PCA}.npz"
    pf = W / "cfeat" / a.label / f"pca{PCA}.npz"
    if a.no_hid:
        mean_f = P = None
    elif not store.exists(s3, pk):
        assert a.role == "fit" and a.shard == 0, f"{pk} is not there: shard 0 of the fit sets makes it"
        acc_m, acc_o = torch.zeros(D_IN, dtype=torch.float64, device=dev), torch.zeros((D_IN, D_IN), dtype=torch.float64, device=dev)
        for i in range(0, T, 16384):
            hd = torch.from_numpy(hid[i:i + 16384]).to(dev).double().reshape(-1, D_IN)
            acc_m += hd.sum(0)
            acc_o += hd.t() @ hd
        mean, comp, scale = fit_pca(acc_m, acc_o, T * M, PCA)
        tot = float((acc_o / (T * M) - torch.outer(mean, mean)).diagonal().sum())
        np.savez(pf, mean=mean.cpu().numpy(), components=comp.cpu().numpy(), scale=scale.cpu().numpy(), tokens=T * M, share=float((scale ** 2).sum()) / tot)
        store.put_new(s3, pf, pk)
        log(f"[cfeat] {PCA} components hold {100 * float((scale ** 2).sum()) / tot:.1f}% of the variance of the four bodies' vectors ({T * M:,} vectors)")
    if not a.no_hid:
        s3.client.download_file(s3.bucket, s3.key(pk), str(pf))
        with np.load(pf) as z:
            mean_f = torch.as_tensor(z["mean"], device=dev).float()
            P = torch.as_tensor(z["components"] / z["scale"][:, None], device=dev).float().t().contiguous()

    out = {"uid": np.zeros((T, M * UNION), np.int32), "ulp": np.zeros((T, M, M * UNION), np.float16), "yu": np.zeros(T, np.int8)}
    hp = np.zeros((T, M, PCA), dtype=np.float16) if not a.no_hid else None
    worst = 0.0
    for i in range(0, T, 8192):
        h = torch.from_numpy(hid[i:i + 8192]).to(dev).float()
        u = union_stats(h, torch.as_tensor(A["logz"][i:i + 8192], device=dev), torch.as_tensor(A["topi"][i:i + 8192], device=dev), head["W"], y_all[i:i + 8192])
        # check: a body's log-probability of its own most likely token, read back from the union
        t1 = torch.as_tensor(A["topi"][i:i + 8192, :, 0], device=dev).long()
        back = (u["ulp"] * (u["uid"][:, None, :] == t1[:, :, None])).sum(dim=-1)
        worst = max(worst, float((back - torch.as_tensor(A["topv"][i:i + 8192, :, 0], device=dev)).abs().max()))
        out["uid"][i:i + 8192] = u["uid"].cpu().numpy()
        out["ulp"][i:i + 8192] = u["ulp"].clamp(min=PAD_LP).half().cpu().numpy()
        out["yu"][i:i + 8192] = u["yu"].cpu().numpy()
        if hp is not None:
            hp[i:i + 8192] = ((h - mean_f) @ P).clamp(-8, 8).half().cpu().numpy()
    assert worst < 0.02, f"the union pass does not repeat the first pass: {worst}"
    seg_of = np.repeat(segs, n[segs])
    d = W / "cfeat_out"
    d.mkdir(parents=True, exist_ok=True)
    tag = f"{a.label}_{a.role}_{a.shard}of{a.shards}"
    f1 = d / f"{tag}.npz"
    np.savez(f1, segs=segs, tok=tok, lp=A["lp"].astype(np.float16), ent=A["ent"].astype(np.float16), topv=A["topv"].astype(np.float16), top1=A["topi"][:, :, 0], **out)
    store.put_new(s3, f1, stem + ".npz")                               # (a second run of a shard that died while uploading keeps what is there)
    f1.unlink()
    raw = np.flatnonzero(seg_of % a.raw_mod == 0)
    if not a.no_hid:
        f2 = d / f"{tag}_hp.npy"
        np.save(f2, hp)
        store.put_new(s3, f2, stem + "_hp.npy")
        f2.unlink()
        f3 = d / f"{tag}_hraw.npz"
        np.savez(f3, rows=raw, tok=tok[raw], h=hid[raw])
        store.put_new(s3, f3, stem + "_hraw.npz")
        f3.unlink()
    res = {"sets": a.sets, "role": a.role, "shard": a.shard, "shards": a.shards, "every": every, "segments": int(segs.size), "tokens": T, "raw_tokens": int(raw.size) if not a.no_hid else 0, "no_hid": a.no_hid, "experts": int(used.size),
           "loss": {"seed": float(-A["lp"][:, 0].astype(np.float64).mean()), "experts": [float(-A["lp"][:, j].astype(np.float64).mean()) for j in range(1, M)]},
           "true_token_in_union": float((out["yu"] >= 0).mean()), "union_size": float((out["uid"] >= 0).sum(axis=1).mean()), "union_check_max_abs": worst, "seconds": time.time() - t00}
    s3.write_json(stem + ".json", res)
    log(f"[cfeat] {stem} done: {res}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
