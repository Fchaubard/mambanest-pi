"""Score the pi seed and the library's 128 experts on the held-out pi sets, per scored token (PIMIX.md, part A step 1).

    python -m pi_harness.mix.score --sets v3:PI-router,v3:PI-dev,v6:PI-router,v6:PI-dev --seeds pi-seed-x1-g/step_261556 --worker 0 --workers 32

One pass per model and set gives, for every scored token (compact order, ``mix/common.py``): the log-probability of the true token,
the entropy of the model's prediction and the log-probability of its most likely token (the research's confidence cache,
``soma_bptt/grow/conf_cache.py``, computed here only where the loss is, so it is one pass and a fifth of the bytes).
-> ``pi_harness/mix/conf/<build>/<set>/<model>.npz`` (float16) and ``.json`` (mean loss). The experts are READ ONLY: the research's
post-trained copies, never changed. Worker 0 also does the seeds; with ``--hid <seed>`` it stores that seed's final hidden state at
every scored token reduced to 64 whitened principal components fitted on ``--hid_fit`` (``mix/hid/<seed tag>/``): the combiner's context."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from . import common as C


def score_routed(engine, tokens, scored, turn_starts=(), reroute_every=None, contract=None):
    """Teacher-force the runtime using the shared StateContract, including exact routing and catch-up."""
    from pi_harness.runtime.state_contract import StateContract
    if reroute_every is not None:
        engine.reroute_every = int(reroute_every)
    if contract is None:
        contract = StateContract(
            window=int(getattr(engine, "contract", StateContract()).window),
            stride=int(getattr(engine, "contract", StateContract()).stride),
            cadence=getattr(engine, "cadence", "once"),
            reroute_every=int(getattr(engine, "reroute_every", 0)),
        )
    else:
        engine.cadence = contract.cadence
        engine.reroute_every = contract.reroute_every
    engine.contract = contract
    starts = set(turn_starts)
    out = []
    for token, keep in zip(tokens, scored):
        if keep:
            if engine.k > 0 and contract.route_due(engine.pos, engine.routed_at, engine.pos in starts):
                engine._route()
            out.append(float(engine._mix()[int(token)]))
            engine.gate_first = False
        engine._step(int(token), scored=bool(keep))
    return np.asarray(out)


def score_scored(model, S: dict, dev, batch_tokens: int = 1 << 15, max_rows: int = 512, chunk: int = 2048, on_h=None, stats: bool = True,
                 base: dict = None, carry=None) -> dict:
    """{"lp", "ent", "lmax"} (T,) float32 over the scored tokens of the set. ``on_h(h (n, d) float, j (n,) compact places)`` sees the
    final hidden states that predict them. Every segment runs alone from a cold state (the batching of ``conf_cache.score_conf``)."""
    import torch
    from soma_bptt.grow.library import ranges_index
    tokens, mask, st, ln, pos = S["tokens"], np.asarray(S["mask"]), S["seg_start"], S["seg_len"], S["pos"]
    carry = os.environ.get("MIX_CARRY", "") == "1" if carry is None else bool(carry)
    if carry:                    # CARRIED STATE (lever A, main 2026-12-04 20:30 PST; scoring only): one row per document, the model's own
        st, ln = np.asarray(S["doc_start"], np.int64), np.asarray(S["doc_len"], np.int64)      # state reset lifted; the SAME scored
        model.cfg.route_every = 1 << 30                                                        # tokens (pos) as the cold cut's
        if base is not None:     # a document of one piece reads the same carried or cold: keep the cold cache's values, re-read the rest
            multi = np.bincount(np.asarray(S["seg_doc"]), minlength=st.size) > 1
            st, ln = st[multi], ln[multi]
    inv = np.full(int(tokens.shape[0]), -1, dtype=np.int64)
    inv[pos] = np.arange(pos.size)
    out = {k: (np.asarray(base[k], np.float32).copy() if base is not None else np.zeros(pos.size, dtype=np.float32)) for k in ("lp", "ent", "lmax")}
    order = np.argsort(-ln, kind="stable")
    order = order[ln[order] >= 2]
    W = model.head_weight()
    i = 0
    with torch.no_grad():
        while i < order.size:
            Lb = int(ln[order[i]])
            idx = order[i:i + max(1, min(max_rows, batch_tokens // Lb))]
            i += idx.size
            lens = ln[idx]
            src = ranges_index(st[idx], lens)
            row = np.repeat(np.arange(idx.size), lens)
            col = np.arange(src.size) - np.repeat(np.cumsum(lens) - lens, lens)
            batch = np.zeros((idx.size, Lb), dtype=np.int64)
            batch[row, col] = np.asarray(tokens)[src]
            keep = (col >= 1) & (mask[src] == 1)
            if carry:
                keep &= inv[src] >= 0                                   # a cold piece's first token stays unscored, as in the cache
            if not keep.any():
                continue
            x_cpu = np.ascontiguousarray(batch[:, :-1])
            x = torch.from_numpy(x_cpu).to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.device(dev).type == "cuda"):
                h = model(x, tokens_cpu=x_cpu).hidden
            hs = h[torch.as_tensor(row[keep], device=h.device), torch.as_tensor(col[keep] - 1, device=h.device)]
            j = inv[src[keep]]
            assert (j >= 0).all()
            if on_h is not None:
                on_h(hs.float(), j)
            if not stats:
                continue
            y = torch.from_numpy(batch[row[keep], col[keep]]).to(h.device)
            Wt = W.to(hs.dtype).t()
            for a in range(0, hs.shape[0], chunk):
                ls = torch.log_softmax((hs[a:a + chunk] @ Wt).float(), dim=-1)
                jj = j[a:a + chunk]
                out["lp"][jj] = ls.gather(1, y[a:a + chunk, None]).squeeze(1).cpu().numpy()
                out["ent"][jj] = (-(ls.exp() * ls).sum(dim=-1)).cpu().numpy()
                out["lmax"][jj] = ls.max(dim=-1).values.cpu().numpy()
    for k, v in out.items():
        if not np.isfinite(v).all():
            raise FloatingPointError(f"non-finite {k}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw_hidden", default="", help="directory for unprojected hidden caches (one NPZ per body/set)")
    ap.add_argument("--reroute_every", type=int, default=0, help="routing window metadata for raw caches")
    ap.add_argument("--sets", required=True)
    ap.add_argument("--seeds", default="", help="comma list: parent, or <run>/step_<n> of ours (worker 0 scores them)")
    ap.add_argument("--experts", type=int, default=1)
    ap.add_argument("--hid", default="", help="comma list of seeds whose hidden state is stored as context")
    ap.add_argument("--hid_fit", default="v3:PI-router")
    ap.add_argument("--dims", type=int, default=64)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--reverse", type=int, default=0, help="1 = this worker's experts in reverse order (a helper beside a slow worker; with --limit it takes the last ones only)")
    ap.add_argument("--done", default="s1", help="name of this scoring round: the end mark is mix/conf/done/<name>_w<i>of<n>.json")
    ap.add_argument("--limit", type=int, default=0, help="score at most this many experts (a smoke run)")
    ap.add_argument("--ckpt_dirs", default="", help="comma list of LOCAL body folders to score by path (fleet experts; no key needed): <run>/step_<n> folders "
                                                     "are named seed_<run>_<n> (common.seed_tag, so the tables join); name=<path> gives the cache name")
    ap.add_argument("--lp_only", type=int, default=0, help="1 = the cache keeps lp only (2 bytes per scored token; the router's labels; FLEET_SCORING.md)")
    ap.add_argument("--worker_dirs", type=int, default=1, help="with --ckpt_dirs: each worker takes every --workers-th folder (1) or all of them (0)")
    ap.add_argument("--mhid_tok", default="", help="the tokens file of mix.comb --mtok_out: store each member's own reduced hidden state there (no caches)")
    a = ap.parse_args(argv)
    from pi_harness.train.stopping import require_training_text
    if a.hid:
        require_training_text(a.hid_fit)
    import torch
    from pi_harness import store
    from pi_harness.train.post import pull_parent
    from soma_bptt.grow import evalcache as ec
    s3, rs = store.mine(), store.research()
    W = C.work()
    pull_parent(rs)
    dev = "cuda"
    specs = [x for x in a.sets.split(",") if x]
    sets = {}
    for sp in specs:
        sets[sp] = C.load_set(s3, sp)
        store.put_new(s3, sets[sp]["index_file"], f"mix/index/{C.tag_of(sp)}.npz")
        print(f"[mix.score] {sp}: {sets[sp]['seg_start'].size:,} segments, {int(sets[sp]['tokens'].shape[0]):,} tokens, {sets[sp]['pos'].size:,} scored", flush=True)

    def rel(sp: str, cname: str) -> str:
        ver, name = sp.split(":")
        return f"mix/conf/{ver}/{name}/{cname}"

    MT = np.load(a.mhid_tok, allow_pickle=False) if a.mhid_tok else None

    def do_mhid(cname: str, load) -> None:
        """Lever B probe (main 2026-12-04 23:40 PST, item 3): this member's OWN final hidden state at the tokens where the choice of
        mix.comb --mtok_out holds it (fit sets out of fold, eval sets), reduced to MHID_DIMS whitened components fitted on its FIT
        tokens only. -> <PI_WORK>/mhid/<cname>.npz: fit_tok, fit_h, eval_tok, eval_h (compact indices over the concatenated sets)."""
        outf = W / "mhid" / f"{cname}.npz"
        if outf.exists():
            return
        names_ = [str(x) for x in MT["names"]]
        if cname not in names_:
            return
        i = names_.index(cname)
        dims = int(os.environ.get("MHID_DIMS", "16"))
        t0 = time.time()
        model = load()
        parts = {}
        for which in ("fit", "eval"):
            o = MT[f"{which}_off"]
            parts[which] = (np.asarray(MT[f"{which}_tok"][o[i]:o[i + 1]], np.int64), [str(x) for x in MT[f"{which}_specs"]], np.asarray(MT[f"{which}_n"], np.int64))

        def passes(which, on_h_for):
            tok, sps, ns = parts[which]
            base = np.concatenate([[0], np.cumsum(ns)])
            for si, sp in enumerate(sps):
                loc = tok[(tok >= base[si]) & (tok < base[si + 1])] - base[si]
                if loc.size == 0:
                    continue
                S = sets[sp]
                need = np.zeros(S["pos"].size, bool)
                need[loc] = True
                seg = np.unique(np.searchsorted(S["off"], loc, side="right") - 1)
                S2 = dict(S, seg_start=S["seg_start"][seg], seg_len=S["seg_len"][seg])
                score_scored(model, S2, dev, on_h=on_h_for(need, base[si]), stats=False)
        import torch
        from soma_bptt.grow.hid_cache import fit_pca
        d = int(model.cfg.d_model)
        acc = {"m": torch.zeros(d, dtype=torch.float64, device=dev), "o": torch.zeros((d, d), dtype=torch.float64, device=dev), "n": 0}

        def g1(need, b0):
            nt = torch.as_tensor(need, device=dev)

            def f(h, j):
                k = nt[torch.as_tensor(j, device=dev)]
                hd = h[k].double()
                acc["m"] += hd.sum(0); acc["o"] += hd.t() @ hd; acc["n"] += int(hd.shape[0])
            return f
        passes("fit", g1)
        if acc["n"] < 4 * dims:
            print(f"[mix.score] mhid {cname}: only {acc['n']} fit tokens, skipped", flush=True)
            del model
            return
        mean, comp, scale = fit_pca(acc["m"], acc["o"], acc["n"], dims)
        P, mean_f = (comp / scale[:, None]).float().t().contiguous(), mean.float()
        out = {}
        for which in ("fit", "eval"):
            tok = parts[which][0]
            H = np.zeros((tok.size, dims), np.float16)

            def g2(need, b0, tok=tok, H=H):
                nt = torch.as_tensor(need, device=dev)

                def f(h, j):
                    jt = torch.as_tensor(j, device=dev)
                    k = nt[jt]
                    jj = j[k.cpu().numpy()] + b0
                    r = np.searchsorted(tok, jj)
                    H[r] = ((h[k] - mean_f) @ P).clamp(-8, 8).half().cpu().numpy()
                return f
            passes(which, g2)
            out[f"{which}_tok"], out[f"{which}_h"] = tok, H
        outf.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(outf) + ".part.npz", **out)
        os.replace(str(outf) + ".part.npz", outf)
        print(f"[mix.score] mhid {cname}: {parts['fit'][0].size:,} fit and {parts['eval'][0].size:,} eval tokens ({time.time() - t0:.0f}s)", flush=True)
        del model
        torch.cuda.empty_cache()

    def do(cname: str, load, hid: bool = False) -> None:
        if MT is not None:
            return do_mhid(cname, load)
        need = [sp for sp in specs if not store.exists(s3, rel(sp, cname) + ".json")]
        hid_need = hid and not store.exists(s3, f"mix/hid/{cname}/done.json")
        hid_more = [sp for sp in specs if hid and not hid_need and not store.exists(s3, f"mix/hid/{cname}/{C.tag_of(sp)}.npy")]      # a set added later: the stored projection
        if not need and not hid_need and not hid_more and not a.raw_hidden:
            return
        t0 = time.time()
        model = load()
        if a.raw_hidden:
            from .windows import apply_windows
            for sp in specs:
                S = sets[sp]
                raw = np.zeros((len(S['pos']), model.cfg.d_model), np.float16)
                def put_raw(h, j):
                    raw[j] = h.half().cpu().numpy()
                score_scored(model, S, dev, on_h=put_raw, stats=False, carry=True)
                table = apply_windows(dict(C.turns_of(S), seg_doc=S["seg_doc"]), S['pos'], a.reroute_every)
                target = Path(a.raw_hidden) / C.tag_of(sp)
                target.mkdir(parents=True, exist_ok=True)
                np.savez(target / (cname + '.npz'), hidden=raw, head=model.head_weight().detach().float().cpu().numpy(),
                         targets=np.asarray(S['tokens'])[S['pos']], pos=S['pos'], off=S['off'], seg_doc=S['seg_doc'],
                         t_first=table['t_first'], t_off=table['t_off'], reroute_every=a.reroute_every)
        for sp in need:
            base = None
            if os.environ.get("MIX_CARRY", "") == "1" and os.environ.get("MIX_CARRY_BASE"):    # the cold store: <base>/mix/conf/<ver>/<name>/<cname>.npz
                bz = np.load(Path(os.environ["MIX_CARRY_BASE"]) / (rel(sp, cname) + ".npz"))
                assert all(k in bz.files for k in ("lp", "ent", "lmax")) and bz["lp"].size == sets[sp]["pos"].size, f"{cname} {sp}: cold cache not full"
                base = {k: bz[k] for k in ("lp", "ent", "lmax")}
            o = score_scored(model, sets[sp], dev, base=base)
            f = W / "out" / f"{cname}.npz"
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez(f, **{k: v.astype(np.float16) for k, v in o.items() if not a.lp_only or k == "lp"})
            s3.upload_file(f, rel(sp, cname) + ".npz")
            s3.write_json(rel(sp, cname) + ".json", {"model": cname, "set": sp, "n_scored": int(o["lp"].size), "loss_scored": float(-o["lp"].astype(np.float64).mean())})      # the .json last
            f.unlink()
            print(f"[mix.score] {sp} {cname}: {-o['lp'].astype(np.float64).mean():.4f} on {o['lp'].size:,} scored tokens ({time.time() - t0:.0f}s)", flush=True)
        if hid_need:
            d = int(model.cfg.d_model)
            acc = {"m": torch.zeros(d, dtype=torch.float64, device=dev), "o": torch.zeros((d, d), dtype=torch.float64, device=dev), "n": 0}

            def gather(h, j):
                hd = h.double()
                acc["m"] += hd.sum(0)
                acc["o"] += hd.t() @ hd
                acc["n"] += h.shape[0]
            from soma_bptt.grow.hid_cache import fit_pca
            fit = sets.get(a.hid_fit) or C.load_set(s3, a.hid_fit)
            score_scored(model, fit, dev, on_h=gather, stats=False)
            mean, comp, scale = fit_pca(acc["m"], acc["o"], acc["n"], a.dims)
            tot = float((acc["o"] / acc["n"] - torch.outer(mean, mean)).diagonal().sum())
            f = W / "out" / f"pca{a.dims}.npz"
            np.savez(f, mean=mean.cpu().numpy(), components=comp.cpu().numpy(), scale=scale.cpu().numpy(), fit=a.hid_fit, tokens=acc["n"])
            s3.upload_file(f, f"mix/hid/{cname}/pca{a.dims}.npz")
            print(f"[mix.score] {cname}: {a.dims} components hold {100 * float((scale ** 2).sum()) / tot:.1f}% of the variance of the state ({acc['n']:,} scored tokens of {a.hid_fit})", flush=True)
            P, mean_f = (comp / scale[:, None]).float().t().contiguous(), mean.float()
            for sp in specs:
                out = np.zeros((sets[sp]["pos"].size, a.dims), dtype=np.float16)

                def put(h, j, out=out):
                    out[j] = ((h - mean_f) @ P).clamp(-8, 8).half().cpu().numpy()
                score_scored(model, sets[sp], dev, on_h=put, stats=False)
                f = W / "out" / f"hid_{C.tag_of(sp)}.npy"
                np.save(f, out)
                s3.upload_file(f, f"mix/hid/{cname}/{C.tag_of(sp)}.npy")
                f.unlink()
            s3.write_json(f"mix/hid/{cname}/done.json", {"sets": specs, "dims": a.dims, "fit": a.hid_fit})
            print(f"[mix.score] {cname}: context stored for {specs} ({time.time() - t0:.0f}s)", flush=True)
        if hid_more:
            hp = W / "out" / f"pca_{cname}.npz"
            hp.parent.mkdir(parents=True, exist_ok=True)
            s3.client.download_file(s3.bucket, s3.key(f"mix/hid/{cname}/pca{a.dims}.npz"), str(hp))
            with np.load(hp) as z:
                mean_f = torch.as_tensor(z["mean"], device=dev).float()
                P = (torch.as_tensor(z["components"], device=dev).double() / torch.as_tensor(z["scale"], device=dev).double()[:, None]).float().t().contiguous()
            for sp in hid_more:
                out = np.zeros((sets[sp]["pos"].size, a.dims), dtype=np.float16)

                def put2(h, j, out=out):
                    out[j] = ((h - mean_f) @ P).clamp(-8, 8).half().cpu().numpy()
                score_scored(model, sets[sp], dev, on_h=put2, stats=False)
                f = W / "out" / f"hid_{C.tag_of(sp)}.npy"
                np.save(f, out)
                store.put_new(s3, f, f"mix/hid/{cname}/{C.tag_of(sp)}.npy")
                f.unlink()
                print(f"[mix.score] {cname}: context of {sp} stored with the projection fitted before ({time.time() - t0:.0f}s)", flush=True)
        del model
        torch.cuda.empty_cache()

    if a.worker == 0:
        hid = set(x for x in a.hid.split(",") if x)
        for seed in [x for x in a.seeds.split(",") if x]:
            if seed == "parent":
                do(C.seed_tag(seed), lambda: ec.load_model(str(C.PARENT_DIR), device=dev)[0], seed in hid)
                continue
            d = W / "runs" / seed
            if not (d / "master.pt").exists():
                s3.download_dir(seed, d)
            do(C.seed_tag(seed), lambda d=d: ec.load_model(str(d), str(C.PARENT_DIR), dev)[0], seed in hid)
    dirs = [x for x in a.ckpt_dirs.split(",") if x]
    for i, x in enumerate(dirs):                                    # fleet bodies by path, before the library's experts
        if a.worker_dirs and i % a.workers != a.worker:
            continue
        name, _, path = x.rpartition("=")
        p = Path(path).resolve()
        if not name:
            assert p.name.startswith("step_"), f"{p}: not a <run>/step_<n> folder; give name=<path>"
            name = C.seed_tag(f"{p.parent.name}/{p.name}")
        assert (p / "state.json").exists(), f"{p}: no state.json"
        do(name, lambda p=p: ec.load_model(str(p), str(C.PARENT_DIR), dev)[0])
    missing, n = [], 0
    mine = [(c, k) for i, (c, k) in enumerate(C.experts(rs) if a.experts else []) if i % a.workers == a.worker]
    only = set(Path(os.environ["MIX_ONLY_FILE"]).read_text().split()) if os.environ.get("MIX_ONLY_FILE") else None
    for cname, key in (mine[::-1] if a.reverse else mine):
        if a.limit and n >= a.limit:
            break
        if only is not None and cname not in only:                  # a system's own members only (the carried rescoring of lever A)
            continue
        n += 1
        if MT is None and all(store.exists(s3, rel(sp, cname) + ".json") for sp in specs):
            continue
        if MT is not None and ((W / "mhid" / f"{cname}.npz").exists() or cname not in set(str(x) for x in MT["names"])):
            continue
        sd = W / "snaps" / key
        rs.download_dir(key, sd)
        if not ((sd / "state.json").exists() and (sd / "model.safetensors").exists()):
            missing.append(cname)
            continue
        do(cname, lambda sd=sd: ec.load_model(str(sd), str(C.PARENT_DIR), dev)[0])
        shutil.rmtree(sd, ignore_errors=True)
    if not missing:
        store.put_json_new(s3, f"mix/conf/done/{a.done}_w{a.worker}of{a.workers}.json", {"sets": specs, "seeds": a.seeds, "ended": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    print(f"[mix.score] worker {a.worker} of {a.workers}: done" + (f"; missing snapshots: {missing}" if missing else ""), flush=True)
    return 3 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
