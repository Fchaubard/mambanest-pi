"""Part B of PIMIX.md: the research's per-token combiner (``soma_bptt/grow/combiner2.py``) trained on pi text, for one choice of experts.

    python -m pi_harness.mix.comb --seed pi-seed-x1-g/step_261556 --label g --choice mamba:pair --mrouter g

A CHOICE gives every segment three experts beside the pi seed, and the router's log-weights for the four:
  tfidf256, tfidf_user   the tf-idf routers of ``mix/ceil.py`` (first 256 tokens; first user turn)
  mamba:<head>           the Mamba router of ``mix/mrouter.py`` read right before the segment's first assistant turn; head nll_seed | nll | pair
  pair_seg, hind_seg     hindsight choices (the three that add the most to the seed; the three with the lowest loss): what a perfect
                         router would give the combiner. A ceiling, not a system.
  mamba:free4            FREE TOP FOUR (François 2026-12-03: allowed, not ordered): the four best classes of the nll_seed head, the
                         seed one class among them, no fixed slot. Member 0 is the router's first choice (seed0 tells the combiner
                         whether it is the seed); log-weights = the head's softmax over the four. Choice indices are CLASSES: 0 = seed.
  <choice>@turn          the same router asked again before EVERY assistant turn (tfidf_turn for the tf-idf kind). A new member is given
                         the whole segment so far, as the runtime does when it brings an expert in.
OUT OF FOLD. The combiner is trained on PI-router with choices from a router that never saw the segment (two half routers, the research's
rule), nine tenths of the segments; its epoch is taken on the other tenth. PI-dev is scored once, with the router trained on all of
PI-router. Nothing is chosen on PI-dev or on any research set.
Rows per choice: the router's own weights; one fixed seed weight (fit on PI-router); online Bayes; each combiner variant.
-> ``pi_harness/mix/comb/<label>_<choice>.json`` and ``.pt`` (the networks, the feature statistics)."""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from . import ceil as Z
from . import common as C

HELD = 0.1
VARIANTS = "past:mlp:64,rich+conf+hid:mlp:64,rich+conf+hid:gru:192"


def comb_logw(cmb, X, lp, off, H):
    """(T, M) the log-weights a trained ``combiner2.Combiner`` gives the members at every token (``Combiner.tokens`` returns only their mixture)."""
    import torch
    from soma_bptt.grow import combiner2 as c2
    out = torch.zeros((X.shape[0], lp.shape[1]), dtype=torch.float32, device=X.device)
    with torch.no_grad():
        if cmb.kind == "mlp":
            for i in range(0, X.shape[0], 1 << 17):
                j = torch.arange(i, min(i + (1 << 17), X.shape[0]), device=X.device)
                out[j] = torch.log_softmax(cmb.net(cmb._x(X, H, j)).float(), dim=-1)
        else:
            for idx in c2.seq_batches(off, np.arange(off.size - 1), max(4096, getattr(cmb, "budget", 60_000) * 5 // max(5, lp.shape[1])), X.device):
                j = idx.clamp(min=0)
                u = torch.log_softmax(cmb.net(cmb._x(X, H, j)).float(), dim=-1)
                out[j[idx >= 0]] = u[idx >= 0]
    return out


def router_lw(z_seed, z_top):
    """Log-weights (U, 1 + k) from a router that scores the seed too: its softmax over the seed and the chosen."""
    import torch
    return torch.log_softmax(torch.cat([z_seed[:, None], z_top], dim=1), dim=1)


def share_lw(z_top, w: float):
    """Log-weights (U, 1 + k) for a router without a seed score: the seed at ``w``, the chosen share the rest by their scores."""
    import torch
    return torch.cat([torch.full_like(z_top[:, :1], math.log(w)), torch.log_softmax(z_top, dim=1) + math.log(1 - w)], dim=1)


MAX_TURN_TOKENS = 24_000_000     # per-turn units repeat a segment's earlier tokens: the fit units are a random draw of whole segments up to this many unit tokens


def virtual(D: dict, per_turn: bool, cap: int = 0) -> dict:
    """The units the combiner runs over. Per segment: the segments. Per turn: one unit per assistant turn = the scored tokens of its
    segment up to the turn's end, of which only the turn's own tokens count (the members of that turn have read the earlier ones)."""
    if not per_turn:
        T = int(D["off"][-1])
        return {"tok": np.arange(T), "off": D["off"], "count": np.ones(T, dtype=bool), "units": np.arange(D["S"]), "U": D["S"]}        # (--read narrows "count" in main)
    s0 = D["off"][D["t_seg"]]                                    # the segment's first scored token
    t0, t1 = D["t_off"][:-1], D["t_off"][1:]
    ln = t1 - s0
    units = np.arange(D["N"])
    if cap and int(ln.sum()) > cap:                               # whole segments, drawn at random, until the cap
        per_seg = np.bincount(D["t_seg"], weights=ln.astype(np.float64), minlength=D["S"])
        order = np.random.default_rng(5).permutation(D["S"])
        keep = np.zeros(D["S"], dtype=bool)
        keep[order[np.cumsum(per_seg[order]) <= cap]] = True
        units = np.flatnonzero(keep[D["t_seg"]])
    s0, t0, ln = s0[units], t0[units], ln[units]
    off = np.concatenate([[0], np.cumsum(ln)])
    from soma_bptt.grow.library import ranges_index
    tok = ranges_index(s0, ln)
    count = tok >= np.repeat(t0, ln)
    return {"tok": tok, "off": off, "count": count, "units": units, "U": int(units.size)}


def label_through_gru(a, cmb, stats, Fi, Ev, fold, base3, scores, lw_all, names, stag, s3, dev, log, res) -> None:
    """Per turn: the GRU's summed log-probability of the turn's tokens with the base three (seed + base router's top 3) and with slot 3
    replaced by each of the K candidates (this router's top K outside the three). Fit turns of the OTHER fold (this GRU never trained on
    them), and for fold a also every eval turn. -> npz per set: units, cand (U, K), gain (U, K) = candidate - base, base (U,), tn (U,)."""
    import torch
    from soma_bptt.grow import combiner2 as c2
    from soma_bptt.grow.library import ranges_index
    K = a.label_k
    out = {}
    jobs = [("fit", Fi, np.flatnonzero((fold[Fi["t_seg"]] >= 0.5) if a.train_fold == "a" else (fold[Fi["t_seg"]] < 0.5)))]
    if a.train_fold == "a":
        jobs.append(("eval", Ev, np.arange(Ev["N"])))
    for which, D, units in jobs:
        t0 = time.time()
        specs = D["specs"]
        seed = np.concatenate([C.load_conf(s3, sp, stag)["lp"] for sp in specs]).astype(np.float32)
        LP = np.stack([np.concatenate([C.load_conf(s3, sp, n_)["lp"] for sp in specs]) for n_ in names])      # (C, T) float16
        Hh = np.concatenate([C.load_hid(s3, sp, stag) for sp in specs])
        b3 = base3[which].cpu().numpy()
        sc = scores[which].clone()
        sc[torch.arange(sc.shape[0], device=sc.device)[:, None].expand(-1, 3), base3[which]] = -math.inf
        cand = sc.topk(K, dim=1).indices.cpu().numpy()
        lw = lw_all[which].cpu().numpy().astype(np.float32)
        s0a, t0a, t1a = D["off"][D["t_seg"]], D["t_off"][:-1], D["t_off"][1:]
        lna = t1a - s0a
        gain = np.zeros((units.size, K), dtype=np.float32)
        base = np.zeros(units.size, dtype=np.float64)
        cs = np.cumsum(lna[units])
        starts = np.concatenate([[0], np.flatnonzero(np.diff(cs // a.label_chunk)) + 1, [units.size]])
        for ci in range(starts.size - 1):
            sl = slice(starts[ci], starts[ci + 1])
            U = units[sl]
            s0, t0_, ln = s0a[U], t0a[U], lna[U]
            off = np.concatenate([[0], np.cumsum(ln)])
            tok = ranges_index(s0, ln)
            uidx = np.repeat(np.arange(U.size), ln)
            cnt = torch.as_tensor(tok >= np.repeat(t0_, ln), device=dev)
            offt = torch.as_tensor(off, device=dev)
            H = torch.as_tensor(np.ascontiguousarray(Hh[tok]), device=dev)
            G = np.empty((4, tok.size), dtype=np.float32)
            G[0] = seed[tok]
            for j in range(3):
                G[j + 1] = LP[b3[U, j][uidx], tok]
            lwc = lw[U]

            def score(G):
                X = c2.build(G, lwc, off, dev, None, stats)["X"]
                tk = cmb.tokens(X, torch.as_tensor(G.T.copy(), device=dev), off, H=H)
                c_ = torch.cat([torch.zeros(1, dtype=torch.float64, device=dev), torch.cumsum((tk * cnt).double(), 0)])
                del X
                return (c_[offt[1:]] - c_[offt[:-1]]).cpu().numpy()
            b_ = score(G)
            base[sl] = b_
            for r in range(K):
                G[3] = LP[cand[U, r][uidx], tok]
                gain[sl, r] = score(G) - b_
            del H, cnt
            torch.cuda.empty_cache()
            log(f"[label] {which}: chunk {ci + 1}/{starts.size - 1}, {int(off[-1]):,} unit tokens ({time.time() - t0:.0f}s)")
        out[which] = {"units": units, "cand": cand[units].astype(np.int16), "gain": gain, "base": base, "tn": (t1a - t0a)[units]}
        res.setdefault("label", {})[which] = {"turns": int(units.size), "K": K, "seconds": time.time() - t0,
                                              "share_turns_best_gains": float((gain.max(1) > 0).mean()),
                                              "mean_best_gain_per_token": float(np.maximum(gain.max(1), 0).sum() / out[which]["tn"].sum())}
        log(f"[label] {which}: {res['label'][which]}")
        del LP
    np.savez(a.label_out, **{f"{w}_{k}": v for w, d in out.items() for k, v in d.items()}, meta=np.asarray(json.dumps(res.get("label", {}))))
    log(f"[label] written {a.label_out}")


def cache_feats(z):
    """the cache column from a ppm2 npz: lp, and pre-token ent / lmax proxies (no true-token quantity in ent / lmax)"""
    o = z["order"] > 0
    return {"lp": z["lpc"].astype(np.float32), "ent": np.where(o, np.log1p(z["nu"].astype(np.float32)), 5.0).astype(np.float32),
            "lmax": np.where(o, np.log(np.maximum(z["mfr"], 1e-6)), -7.0).astype(np.float32)}


def raw_cache_fit(a, Fi, Ev, names, W, s3):
    """New opt-in hidden-only fit; router cache boundaries must match exactly."""
    import torch
    from .windows import apply_windows
    from .gain import slot_scores
    from .raw_comb import fit_and_score
    from .mrouter import document_draw
    cadence = "turn" if a.choice.endswith("@turn") else "once"
    head = a.choice.split("@")[0].removeprefix("mamba:")
    if not a.choice.startswith("mamba:"):
        raise ValueError('raw-cache fit currently requires a Mamba router')
    tables = [apply_windows(D, D['pos'], a.reroute_every, cadence) for D in (Fi, Ev)]
    def scores(name, which, D):
        f = W / 'mrouter' / name / f'logits_{which}.npz'
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            s3.client.download_file(s3.bucket, s3.key(f'mix/mrouter/{name}/logits_{which}.npz'), str(f))
        with np.load(f) as z:
            if int(z.get('reroute_every', 0)) != a.reroute_every or not np.array_equal(z['t_first'], D['t_first']):
                raise ValueError('router score cache routing cadence/boundaries mismatch; rescore the router')
            if which == 'fit' and not np.array_equal(z.get('fold'), document_draw(D['seg_doc'])):
                raise ValueError('router cache folds do not match document-level split')
            hs, sizes = list(z['heads']), list(z['sizes'])
            offsets = np.r_[0, np.cumsum(sizes)]
            if head == 'replacement_gain':
                cols = [i for i, h in enumerate(hs) if str(h).startswith('replacement_gain_')]
                if len(cols) != a.k:
                    raise ValueError('replacement_gain slots must equal --k')
                return slot_scores(np.stack([z['logits'][:, offsets[i]:offsets[i+1]] for i in cols], 1))
            i = hs.index(head)
            if sizes[i] != len(names):
                raise ValueError('raw-cache router must score every expert and exclude the seed class')
            return z['logits'][:, offsets[i]:offsets[i+1]]
    za, zb = [scores(a.mrouter + '-' + part, 'fit', tables[0]) for part in ('a', 'b')]
    fold = document_draw(Fi['seg_doc'])[tables[0]['t_seg']]
    zf = np.where((fold < .5)[:, None], zb, za)
    ze = scores(a.mrouter + '-full', 'eval', tables[1])
    choices = [np.argsort(-z, axis=-1, kind='stable')[:, :a.k] for z in (zf, ze)]
    caches = [dict(np.load(a.raw_cache.format(which=w))) for w in ('fit', 'eval')]
    ck, result = fit_and_score(*caches, *choices, *tables, patience=a.patience, min_delta=a.min_delta,
                              epochs=a.epochs, allow_caps=a.allow_caps)
    out = W / 'out'; out.mkdir(parents=True, exist_ok=True)
    name = f'{a.label}_{a.choice}'
    record = dict(hidden_combiner=ck, seed=a.seed, experts=names, swap=a.swap, k=a.k,
                  reroute_every=a.reroute_every, cadence=cadence,
                  router=dict(kind='mamba', name=a.mrouter + '-full', head=head), **result)
    f = out / (name + '.pt'); torch.save(record, f)
    s3.upload_file(f, f'mix/comb/{name}.pt')
    print(result, flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--choice", required=True)
    ap.add_argument("--mrouter", default="", help="name stem of the Mamba routers: <stem>-a (fold 0:0.5), <stem>-b (0.5:1), <stem>-full")
    ap.add_argument("--fit", default="v3:PI-router,v6:PI-router")
    ap.add_argument("--eval", default="v3:PI-dev,v6:PI-dev")
    ap.add_argument("--variants", default=VARIANTS)
    ap.add_argument("--reroute_every", type=int, default=0)
    ap.add_argument("--raw_cache", default="", help="hidden cache NPZ path containing {which}, for hidden-only fitting")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--min_delta", type=float, default=1e-4)
    ap.add_argument("--allow_caps", action="store_true")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--passes", type=int, default=12)
    ap.add_argument("--swap", default="", help="<cluster>=<run>/step_<n>,...: retrained copies in place of those clusters' experts (mix/common.py swaps)")
    ap.add_argument("--only_scored", type=int, default=0, help="1 = only the experts that are scored already (a smoke run while the scorers work)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--read", type=int, default=0, help="the research's convention (ROUTER.md, deployable): the router has read this many tokens of a segment; the seed runs "
                                                    "alone before, the mixture after; the combiner trains on the tokens after the read. 0 = the mixture from the first token")
    ap.add_argument("--base_mrouter", default="", help="choice mamba:repl: the stem of the frozen routers whose three are kept or have one slot replaced")
    ap.add_argument("--base_classes", type=int, default=140, help="choice mamba:repl: the base routers' class count (their first classes = ours)")
    ap.add_argument("--div", default="", help="DIAGNOSTIC pick rule on a mamba choice: tree = no two picks share a first-rung parent; corr = greedy picks "
                                              "penalised by the fit-set correlation of per-turn gains with the picks taken (PIMIX 18.17)")
    ap.add_argument("--div_table", default="/workspace/w0/table_e12d_fit.npz", help="--div corr: the fit table whose turn_pair gives the correlations")
    ap.add_argument("--div_lambdas", default="0,0.25,0.5,1,2,4")
    ap.add_argument("--train_fold", default="", help="a or b: train the GRU on that fold's units only (mrouter's fold draw)")
    ap.add_argument("--label_out", default="", help="with --train_fold and choice mamba:repl: write swap labels measured through the GRU for the OTHER fold's fit "
                                                    "turns (and, for fold a, the eval turns) to this npz and stop (PIMIX 18.18)")
    ap.add_argument("--label_k", type=int, default=16, help="--label_out: candidates per turn = this router's top K classes outside the base three")
    ap.add_argument("--label_chunk", type=int, default=2_000_000, help="--label_out: unit tokens per chunk")
    ap.add_argument("--rgrid", default="v3Lk3", help="choice rgrid: the research grid whose Mamba router and fold routers give the choice (router/grid/<this>/m66_n128.json)")
    ap.add_argument("--attn", default="", help="comma list of windows n (64,256): also train the attention combiners of mix/attn.py on a draw of the fit segments")
    ap.add_argument("--attn_frac", type=float, default=0.2)
    ap.add_argument("--attn_epochs", type=int, default=5)
    ap.add_argument("--attn_budget", type=int, default=8192, help="positions per batch of the attention combiners")
    ap.add_argument("--attn_every", default="", help="per eval set, every n-th segment gets hidden vectors (comma list along --eval; default 1)")
    ap.add_argument("--first_k", type=int, default=0, help="weight the first K scored tokens of every assistant turn (the tool-or-answer decision, the tool name) by --first_w in the GRU's loss")
    ap.add_argument("--first_w", type=float, default=1.0)
    ap.add_argument("--kind_shares", default="", help="chat=0.3,long answers=0.3,pi tool sessions=0.3,memory chats=0.1: the training tokens of each kind brought to its share of the same total (units repeated or thinned)")
    ap.add_argument("--tool_share", type=float, default=0.0, help="repeat the tool-session units of the fit fold until their tokens are this share of the training tokens (0 = as they come)")
    ap.add_argument("--tag", default="", help="suffix of the result's name")
    ap.add_argument("--mtok_out", default="", help="lever B probe: write, per member class, the tokens where the choice holds it (fit out of fold, eval) to this .npz and stop")
    ap.add_argument("--cache_ppm", default="", help="P2 (2026-12-06): the session copy cache as one more member column after the k: lp = the PPM cache's "
                    "log-probability of the token (pi_harness/plans/s18/aa/ppm2.py, <dir>/ppm2_<ver>_<name>.npz), ent = log1p(distinct next tokens of the matched "
                    "context), lmax = log(top next-token share), all pre-token; router log-weight --cache_lw")
    ap.add_argument("--cache_lw", type=float, default=-3.0)
    ap.add_argument("--mhid_dir", default="", help="lever B probe: append each member's own reduced hidden state (mix.score --mhid_tok output, <dir>/<name>.npz) to its features (variant +mhid)")
    ap.add_argument("--choice_out", default="", help="store the choice (experts and log-weights per segment, fit sets out of fold and eval sets) under mix/cfeat/<this>/choice.npz "
                                                     "and stop: the input of mix/cfeat.py and mix/cstudy.py")
    a = ap.parse_args(argv)
    from pi_harness.train.stopping import require_training_text
    require_training_text(a.fit)
    if a.reroute_every and not a.raw_cache:
        raise ValueError('periodic combiner fitting requires --raw_cache; probability caches are not combiner inputs')
    import torch
    from pi_harness import store
    from pi_harness.mix.mrouter import fold_draw, heads_for
    from soma_bptt.grow import combiner2 as c2
    s3, rs = store.mine(), store.research()
    W = C.work()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log = lambda s: print(s, flush=True)                                          # noqa: E731
    stag = C.seed_tag(a.seed)
    names = C.scored_experts(s3, rs, (a.fit + "," + a.eval).split(","), bool(a.only_scored), a.swap)[:a.limit or None]
    t00 = time.time()
    base, _, mode = a.choice.partition("@")
    per_turn = mode == "turn"
    Fi, Ev = Z.load_data(s3, a.fit, stag, names, dev, log), Z.load_data(s3, a.eval, stag, names, dev, log)
    from .mrouter import document_draw
    fold = document_draw(Fi["seg_doc"])
    if a.raw_cache:
        return raw_cache_fit(a, Fi, Ev, names, W, s3)

    k = a.k
    res = {"seed": a.seed, "choice": a.choice, "fit": a.fit, "eval": a.eval, "k": k, "specs": Ev["specs"], "kinds": [x for x, _ in C.KINDS], "variants": a.variants.split(","), "held_share": HELD}

    # ── the choice: (U, k) experts and (U, 1 + k) log-weights, on the fit sets (out of fold) and the eval sets ──────────────────────────
    def unit(D):
        return (D["turn_of"], D["N"]) if per_turn else (D["seg_of"], D["S"])

    def seed_w(ch_f, z_f=None) -> float:
        """The fixed seed weight with the lowest loss on the fit sets (the choice there is out of fold)."""
        G = Z.gather(Fi["seed"], Fi["X"], ch_f, unit(Fi)[0])
        if z_f is None:
            fl = {w: float(-Z.mix_fixed(G, w).double().mean()) for w in Z.GRID}
        else:
            fl = {w: float(-torch.logsumexp(G + share_lw(z_f, w)[unit(Fi)[0]].t(), dim=0).double().mean()) for w in Z.GRID}
        res["seed_weight_fit_losses"] = fl
        return min(fl, key=fl.get)
    free = False
    need_conf = any("conf" in v.split(":")[0].split("+") for v in a.variants.split(","))
    if base.startswith("tfidf"):
        ip = W / "idf.pt"
        if not ip.exists():
            rs.download_file("grow/lib0/idf.pt", ip)
        obj = torch.load(ip, map_location="cpu")
        idf = (obj["idf"] if isinstance(obj, dict) else obj).float().to(dev)
        nm = {"tfidf256": "read256", "tfidf_user": "read_user"}[base] if not per_turn else "read_turn"
        assert not (per_turn and base == "tfidf256"), "the per-turn tf-idf router is tfidf_user@turn"
        ff = lambda ids: Z.tfidf_feat(Fi["tokens_t"], idf, Fi[nm][0][ids], Fi[nm][1][ids])       # noqa: E731
        fe = lambda ids: Z.tfidf_feat(Ev["tokens_t"], idf, Ev[nm][0][ids], Ev[nm][1][ids])       # noqa: E731
        off_f = Fi["t_off"] if per_turn else Fi["off"]
        ufold = fold[Fi["t_seg"]] if per_turn else fold
        Uf, Ue = unit(Fi)[1], unit(Ev)[1]
        ch_f = torch.zeros((Uf, k), dtype=torch.long, device=dev)
        lw_f = torch.zeros((Uf, 1 + k), device=dev)
        for lo, hi in ((0.0, 0.5), (0.5, 1.0)):                    # each half router routes the other half
            net = Z.train_tfidf(ff, Fi["seed"], Fi["X"], off_f, k, epochs=(a.passes, a.passes), log=lambda s: None, units=(ufold >= lo) & (ufold < hi))
            c, l = Z.route(net, ff, Uf, k)
            other = torch.as_tensor(~((ufold >= lo) & (ufold < hi)), device=dev)
            ch_f[other], lw_f[other] = c[other], l[other]
            log(f"[comb] tf-idf router of fold {lo:g}:{hi:g} trained ({time.time() - t00:.0f}s)")
        net = Z.train_tfidf(ff, Fi["seed"], Fi["X"], off_f, k, epochs=(a.passes, a.passes), log=lambda s: None)
        ch_e, lw_e = Z.route(net, fe, Ue, k)
        router_ck = {"kind": "tfidf", "state": {kk: v.detach().cpu() for kk, v in net.state_dict().items()}, "idf": idf.cpu(), "read": nm}
    elif base.startswith("mamba:"):
        head = base.split(":")[1]
        free = head == "free4"
        if free:
            head = "nll_seed"
        repl = head == "repl"                                       # keep-or-replace (PIMIX 18.16): the frozen --base_mrouter's three, the
        if repl:                                                    # lowest slot replaced by this router's top pair class when it is not among them
            assert a.base_mrouter and per_turn
            head = "pair"
        o = 0
        for h, c in heads_for(len(names)):
            if h == head:
                break
            o += c
        else:
            raise ValueError(head)

        def logits(name: str, which: str):
            f = W / "mrouter" / name / f"logits_{which}.npz"
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                s3.client.download_file(s3.bucket, s3.key(f"mix/mrouter/{name}/logits_{which}.npz"), str(f))
            with np.load(f) as z:
                if which == 'fit' and not np.array_equal(z.get('fold'), fold):
                    raise ValueError('router cache folds do not match document-level split; refit/rescore the router')
                return torch.as_tensor(z["logits"][:, o:o + c].astype(np.float32))
        za, zb, ze = logits(f"{a.mrouter}-a", "fit"), logits(f"{a.mrouter}-b", "fit"), logits(f"{a.mrouter}-full", "eval")
        in_a = torch.as_tensor(fold[Fi["t_seg"]] < 0.5)
        zf = torch.where(in_a[:, None], zb, za)                    # a turn of fold a gets the scores of the router trained on fold b
        del za, zb
        if not per_turn:                                           # the read before the segment's first assistant turn
            def first(D, z):
                out = torch.zeros((D["S"], z.shape[1]))
                has = D["seg_t0"][1:] > D["seg_t0"][:-1]
                out[torch.as_tensor(np.flatnonzero(has))] = z[torch.as_tensor(D["seg_t0"][:-1][has])]
                return out
            zf, ze = first(Fi, zf), first(Ev, ze)
        zf, ze, o = zf.to(dev), ze.to(dev), 0                      # the head's columns now start at 0
        seed_class = head == "nll_seed"
        router_ck = {"kind": "mamba", "name": f"{a.mrouter}-full", "head": head, "free": free}
        if free:                                                   # the four best CLASSES of the head (0 = the seed), no fixed slot
            tf_, te_ = zf[:, o:o + c].topk(1 + k, dim=1), ze[:, o:o + c].topk(1 + k, dim=1)
            ch_f, ch_e = tf_.indices, te_.indices
            lw_f, lw_e = torch.log_softmax(tf_.values, dim=1), torch.log_softmax(te_.values, dim=1)
        xf, xe = (zf[:, o + 1:o + c], ze[:, o + 1:o + c]) if seed_class else (zf[:, o:o + c], ze[:, o:o + c])
        if not free:
            tf_, te_ = xf.topk(k, dim=1), xe.topk(k, dim=1)
            ch_f, ch_e = tf_.indices, te_.indices
        if repl:
            nb = a.base_classes
            ob = sum(c_ for _, c_ in heads_for(nb)[:2])            # the base router's pair head (after nll_seed and nll)

            def blg(name: str, which: str):
                f = W / "mrouter" / name / f"logits_{which}.npz"
                if not f.exists():
                    f.parent.mkdir(parents=True, exist_ok=True)
                    s3.client.download_file(s3.bucket, s3.key(f"mix/mrouter/{name}/logits_{which}.npz"), str(f))
                return torch.as_tensor(np.load(f)["logits"][:, ob:ob + nb].astype(np.float32))
            bf = torch.where(in_a[:, None], blg(f"{a.base_mrouter}-b", "fit"), blg(f"{a.base_mrouter}-a", "fit")).to(dev)
            be = blg(f"{a.base_mrouter}-full", "eval").to(dev)
            out, base3 = {}, {}
            for nm_, bz, x in (("fit", bf, xf), ("eval", be, xe)):
                tb_ = bz.topk(k, dim=1)
                chb = tb_.indices.clone()
                top = x.argmax(1)
                rep = ~(chb == top[:, None]).any(1)
                chb[rep, k - 1] = top[rep]
                out[nm_] = (chb, tb_.values, float(rep.double().mean()))
                base3[nm_] = tb_.indices.clone()                    # the base router's own three (before the replacement): the labels of mix --label_out
            del bf, be
            (ch_f, vf_, rf), (ch_e, ve_, re_) = out["fit"], out["eval"]
            res["replace_share"] = {"fit": rf, "eval": re_}
            log(f"[comb] keep-or-replace over {a.base_mrouter}: a slot replaced on {rf:.3f} of fit turns, {re_:.3f} of eval turns")
            w = seed_w(ch_f, vf_)
            res["router_seed_weight"] = w
            lw_f, lw_e = share_lw(vf_, w), share_lw(ve_, w)
        elif free:
            pass
        elif seed_class:
            lw_f, lw_e = router_lw(zf[:, o], tf_.values), router_lw(ze[:, o], te_.values)
        else:
            w = seed_w(ch_f, tf_.values)
            res["router_seed_weight"] = w
            lw_f, lw_e = share_lw(tf_.values, w), share_lw(te_.values, w)
        if a.div:                                                  # DIAGNOSTIC pick rules (PIMIX 18.17): diverse picks, not a shippable system
            import re as _re
            assert not free and not seed_class and k == 3

            def par_of(n_: str):                                   # the first-rung ctree7 cluster 0-X of a class, from its name
                if "b-967" in n_:
                    return "0-967"
                m_ = _re.search(r"0-(\d+)", n_)
                return f"0-{m_.group(1)}" if m_ else None
            pl = [par_of(n_) for n_ in names]
            pu = {p: i for i, p in enumerate(sorted({p for p in pl if p}))}
            pid = torch.as_tensor([pu[p] if p else -1 for p in pl], device=dev)

            def collide(ch):
                p = pid[ch]
                c_ = torch.zeros(ch.shape[0], dtype=torch.bool, device=dev)
                for i in range(3):
                    for j in range(i + 1, 3):
                        c_ |= (p[:, i] == p[:, j]) & (p[:, i] >= 0)
                return float(c_.double().mean())
            res["div"] = {"rule": a.div, "collision_before": {"fit": collide(ch_f), "eval": collide(ch_e)}}

            def same_par(c):                                       # (U, C): classes sharing c's parent
                pc = pid[c][:, None]
                return (pid[None, :] == pc) & (pc >= 0)
            if repl:
                assert a.div == "tree"
                for ch, x in ((ch_f, xf), (ch_e, xe)):
                    ar_ = torch.arange(ch.shape[0], device=dev)
                    bad = torch.zeros_like(x, dtype=torch.bool)
                    for j in range(2):
                        bad[ar_, ch[:, j]] = True
                        bad |= same_par(ch[:, j])
                    ch[:, 2] = x.masked_fill(bad, -math.inf).argmax(1)
            else:
                if a.div == "corr":
                    with np.load(a.div_table) as z_:
                        g_ = z_["turn_pair"] / np.maximum(z_["tn"], 1)[:, None]
                    assert g_.shape[1] == xf.shape[1]
                    Cm = torch.as_tensor(np.corrcoef(g_.T).astype(np.float32), device=dev)
                    del g_

                def greedy(x, lam):
                    ar_ = torch.arange(x.shape[0], device=dev)
                    xs = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True)
                    bad = torch.zeros_like(x, dtype=torch.bool)
                    pen = torch.full_like(x, -math.inf)
                    out = []
                    for _s in range(3):
                        sc = xs if not out or a.div == "tree" else xs - lam * pen
                        c = sc.masked_fill(bad, -math.inf).argmax(1)
                        out.append(c)
                        bad[ar_, c] = True
                        if a.div == "tree":
                            bad |= same_par(c)
                        else:
                            pen = torch.maximum(pen, Cm[c])
                    return torch.stack(out, 1)
                if a.div == "tree":
                    ch_f, ch_e = greedy(xf, 0.0), greedy(xe, 0.0)
                else:
                    grid = [float(v) for v in a.div_lambdas.split(",")]
                    fl_, el_ = {}, {}
                    for lam in grid:
                        cf_, ce_ = greedy(xf, lam), greedy(xe, lam)
                        fl_[lam] = float(-Z.mix_fixed(Z.gather(Fi["seed"], Fi["X"], cf_, unit(Fi)[0]), 0.5).double().mean())
                        el_[lam] = float(-Z.mix_fixed(Z.gather(Ev["seed"], Ev["X"], ce_, unit(Ev)[0]), 0.5).double().mean())
                    lam = min(el_, key=el_.get)                    # chosen on the choosing sets (the coordinator's rule); the fit sets' pick beside it
                    res["div"].update({"lambda": lam, "lambda_fit_pick": min(fl_, key=fl_.get), "fixed_loss_by_lambda_choosing": el_, "fixed_loss_by_lambda_fit": fl_})
                    log(f"[comb] corr penalty: choosing-set fixed losses {el_}, fit {fl_}; lambda {lam}")
                    ch_f, ch_e = greedy(xf, lam), greedy(xe, lam)
                vf_, ve_ = xf.gather(1, ch_f), xe.gather(1, ch_e)
                w = seed_w(ch_f, vf_)
                res["router_seed_weight"] = w
                lw_f, lw_e = share_lw(vf_, w), share_lw(ve_, w)
            res["div"]["collision_after"] = {"fit": collide(ch_f), "eval": collide(ch_e)}
            log(f"[comb] diversity rule {a.div}: {res['div']}")
    elif base == "rgrid":                                           # the research's own choice: its Mamba router at the read, the fold routers on the router text
        from soma_bptt.grow.mamba_router import fold_draw as rfold
        g = rs.read_json(f"router/grid/{a.rgrid}/m66_n128.json")
        assert int(g["k"]) == k and int(g["read"]) == a.read, (g["k"], g["read"])
        plan_v = [str(v) for v, _s, _t in rs.read_json("scoreplan/long_r3q_score.json")]

        def lg(rname: str, sp: str, D, i: int):
            f = W / "rlogits" / rname / f"{sp.split(':')[1]}.npz"
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                rs.download_file(f"router/{rname}/logits_{sp.split(':')[1]}.npz", f)
            with np.load(f) as z:
                segs = np.flatnonzero(D["spec"] == i)
                assert np.array_equal(z["seg_start"], D["seg_start"][segs] - (D["seg_start"][segs[0]] - int(z["seg_start"][0]))), f"{rname} scored another cut of {sp}"
                r = [int(x) for x in z["reads"]].index(a.read)
                return z[f"logits_n{len(plan_v)}"][:, r].astype(np.float32)
        meta_r = rs.read_json(f"router/{g['router']}/train.json")
        assert [str(v) for v in meta_r["vertices"]][:len(plan_v)] == plan_v, "the research router's classes are not the library's order"
        zf = np.concatenate([np.where((rfold(int((Fi["spec"] == i).sum())) < 0.5)[:, None], lg(g["fold_b"], sp, Fi, i), lg(g["fold_a"], sp, Fi, i)) for i, sp in enumerate(Fi["specs"])])
        ze = np.concatenate([lg(g["router"], sp, Ev, i) for i, sp in enumerate(Ev["specs"])])
        zf, ze = torch.as_tensor(zf, device=dev)[:, :1 + len(names)], torch.as_tensor(ze, device=dev)[:, :1 + len(names)]
        tf_, te_ = zf[:, 1:].topk(k, dim=1), ze[:, 1:].topk(k, dim=1)
        ch_f, ch_e = tf_.indices, te_.indices
        lw_f, lw_e = router_lw(zf[:, 0], tf_.values), router_lw(ze[:, 0], te_.values)
        router_ck = {"kind": "research-mamba", "name": g["router"]}
    elif base.startswith("file:"):                                  # a router of mix/rzoo.py: its choice and log-weights, stored
        f = W / "rzoo" / (base[5:].replace("/", "_") + ".npz")
        f.parent.mkdir(parents=True, exist_ok=True)
        s3.client.download_file(s3.bucket, s3.key(f"mix/rzoo/{base[5:]}.npz"), str(f))
        with np.load(f) as z:
            ch_f, ch_e = torch.as_tensor(z["choice_fit"], device=dev), torch.as_tensor(z["choice_eval"], device=dev)
            lw_f, lw_e = torch.as_tensor(z["lw_fit"], device=dev), torch.as_tensor(z["lw_eval"], device=dev)
        assert ch_f.shape[0] == Fi["S"] and ch_e.shape[0] == Ev["S"]
        router_ck = {"kind": "rzoo", "name": base[5:]}
    elif base in ("pair_seg", "hind_seg"):
        def hs(D):
            u, U = unit(D)
            sums = Z.pair_sums(D["seed"], D["X"], u, U) if base == "pair_seg" else Z.unit_sums(D["X"], u, U)
            return sums.topk(k, dim=0).indices.t().contiguous()
        ch_f, ch_e = hs(Fi), hs(Ev)
        router_ck = None
        w = seed_w(ch_f)
        res["router_seed_weight"] = w
        lw_f, lw_e = (torch.tensor([math.log(w)] + [math.log((1 - w) / k)] * k, device=dev)[None].expand(c.shape[0], -1).contiguous() for c in (ch_f, ch_e))
    else:
        raise ValueError(a.choice)
    res["diversity"] = Z.diversity(ch_e, (Ev["tn"] if per_turn else Ev["n"]).astype(np.float64))
    if free:                                                       # the seed's weight where it is one of the four; how often it is
        sw_e = torch.where(ch_e == 0, lw_e.exp(), torch.zeros_like(lw_e)).sum(1)
        res["router_mean_seed_weight"] = float(sw_e.mean())
        res["free4"] = {"share_of_units_with_the_seed_in_the_four": float((ch_e == 0).any(1).double().mean()),
                        "share_with_the_seed_first": float((ch_e[:, 0] == 0).double().mean())}
        wfix = None
        log(f"[comb] free top four: {res['free4']}")
    else:
        res["router_mean_seed_weight"] = float(lw_e[:, 0].exp().mean())
        wfix = seed_w(ch_f)
    log(f"[comb] choice {a.choice}: {res['diversity']}; the router gives the seed {res['router_mean_seed_weight']:.3f} on average; best fixed seed weight on the fit sets {wfix} ({time.time() - t00:.0f}s)")
    M = k + 1                                                          # members: the seed + k, or the free four (k + 1 classes, the seed one of them)
    if free:
        k = M

    # where the tool sessions go (2026-11-30: the router must send them to the tool-session experts): per kind of text, the share of the
    # scored tokens whose three hold a copy of 0.290 / 0.1015, and the router's weight on those copies
    tool_cls = np.asarray([i for i, n_ in enumerate(names) if "c0-290-" in n_ or "c0-1015-" in n_ or "pi-tx" in n_], dtype=np.int64)
    che_np = ch_e.cpu().numpy() - (1 if free else 0)                   # expert indices (-1 = the seed, free four)
    is_tool = np.isin(che_np, tool_cls)                                # (U, k)
    kind_u = Ev["kind"][Ev["t_seg"]] if per_turn else Ev["kind"]
    wt_u = (Ev["tn"] if per_turn else Ev["n"]).astype(np.float64)
    we_np = np.exp(lw_e.cpu().numpy().astype(np.float64))
    res["tool_experts"] = {"names": [names[int(i)] for i in tool_cls], "by_kind": {}}
    for ki, (kn, _) in enumerate(C.KINDS):
        m_ = kind_u == ki
        tw = max(1.0, float(wt_u[m_].sum()))
        res["tool_experts"]["by_kind"][kn] = {"tokens": float(wt_u[m_].sum()), "share_with_a_tool_expert_chosen": float((wt_u[m_] * is_tool[m_].any(1)).sum() / tw),
                                              "share_with_both_chosen": float((wt_u[m_] * (is_tool[m_].sum(1) >= 2)).sum() / tw),
                                              "router_weight_on_tool_experts": float((wt_u[m_] * ((we_np[m_] if free else we_np[m_][:, 1:]) * is_tool[m_]).sum(1)).sum() / tw),
                                              "router_weight_on_the_seed": float((wt_u[m_] * (np.where(che_np[m_] == -1, we_np[m_], 0).sum(1) if free else we_np[m_][:, 0])).sum() / tw)}
    log(f"[comb] tool-session experts {res['tool_experts']['names']}: {json.dumps(res['tool_experts']['by_kind'])}")

    if a.choice_out:
        assert not per_turn, "the stored choice is per segment"
        f = W / "choice.npz"
        np.savez(f, ch_fit=ch_f.cpu().numpy(), ch_eval=ch_e.cpu().numpy(), lw_fit=lw_f.cpu().numpy().astype(np.float32), lw_eval=lw_e.cpu().numpy().astype(np.float32),
                 wfix=np.float64(wfix), names=np.asarray(names), meta=np.asarray(json.dumps({"seed": a.seed, "choice": a.choice, "fit": a.fit, "eval": a.eval, "swap": a.swap, "read": a.read, "k": k,
                                                                                            "mrouter": a.mrouter, "rgrid": a.rgrid, "router": router_ck if router_ck is None or router_ck.get("kind") != "tfidf" else {"kind": "tfidf"}})))
        store.put_new(s3, f, f"mix/cfeat/{a.choice_out}/choice.npz")
        log(f"[comb] the choice is stored: mix/cfeat/{a.choice_out}/choice.npz ({time.time() - t00:.0f}s)")
        return 0

    # ── members: log-probability, entropy and top log-probability of the four, per unit token ───────────────────────────────────────────
    KEYS = ("lp", "ent", "lmax") if need_conf else ("lp",)          # lp only: bodies scored lp-only (the fleet's) can be members

    def cname(m: int) -> str:
        return (stag if m == 0 else names[m - 1]) if free else names[m]

    def members(D, ch, V):
        """(M, T) per key: the members' arrays at every unit token. Seed-fixed: row 0 = the seed, rows 1.. = the k chosen. Free: the four
        chosen classes in the router's order."""
        u, _ = unit(D)
        specs = D["specs"]
        T = int(D["off"][-1])
        cache = {}

        def full(m):
            if m not in cache:
                z = [C.load_conf(s3, sp, cname(int(m)), KEYS) for sp in specs]
                cache.clear()
                cache[m] = {key: np.concatenate([x[key] for x in z]) for key in KEYS}
            return cache[m]
        if per_turn:                                                 # a unit = a turn with its segment's earlier tokens: the members are the TURN's, over all of them
            vt = V["tok"]
            cuv = ch.cpu().numpy()[np.repeat(V["units"], np.diff(V["off"]))]
            G = {key: np.zeros((M, vt.size), dtype=np.float32) for key in KEYS}
            if not free:
                sd = {key: np.concatenate([x[key] for x in [C.load_conf(s3, sp, stag, KEYS) for sp in specs]]) for key in KEYS}
                for key in KEYS:
                    G[key][0] = sd[key][vt]
            for m in np.unique(cuv):
                fm = full(m)
                for j in range(cuv.shape[1]):
                    sel = np.flatnonzero(cuv[:, j] == m)
                    for key in KEYS:
                        G[key][j + (0 if free else 1), sel] = fm[key][vt[sel]]
            return G
        cu = ch[u].cpu().numpy()
        G = {key: np.zeros((M, T), dtype=np.float32) for key in KEYS}
        if not free:
            z = [C.load_conf(s3, sp, stag, KEYS) for sp in specs]
            for key in KEYS:
                G[key][0] = np.concatenate([x[key] for x in z]).astype(np.float32)
        for m in np.unique(cu):
            fm = full(m)
            for j in range(cu.shape[1]):
                tok = np.flatnonzero(cu[:, j] == m)
                for key in KEYS:
                    G[key][j + (0 if free else 1), tok] = fm[key][tok]
        return G
    Vf, Ve = virtual(Fi, per_turn, MAX_TURN_TOKENS), virtual(Ev, per_turn)
    if a.read > 0:                                                   # the tokens after the router's read are the ones that count
        assert not per_turn
        for D, V in ((Fi, Vf), (Ev, Ve)):
            V["count"] = (D["pos"] - np.repeat(D["seg_start"], D["n"])) >= a.read
    def cu_of(ch, V, D):                                              # (Tv, k) the member classes at every unit token, (Tv,) the real token
        if per_turn:
            return ch.cpu().numpy()[np.repeat(V["units"], np.diff(V["off"]))], V["tok"]
        u, _ = unit(D)
        return ch[u].cpu().numpy(), np.arange(int(D["off"][-1]))
    if a.mtok_out:
        assert not free
        o = {}
        for which, D, V, ch in (("fit", Fi, Vf, ch_f), ("eval", Ev, Ve, ch_e)):
            cuv, vt = cu_of(ch, V, D)
            toks, offs = [], [0]
            for m in range(1, len(names) + 1):
                tk = np.unique(vt[(cuv == m).any(axis=1)]).astype(np.int64)
                toks.append(tk); offs.append(offs[-1] + tk.size)
            o[f"{which}_tok"], o[f"{which}_off"] = np.concatenate(toks), np.asarray(offs, np.int64)
            o[f"{which}_specs"] = np.asarray([str(x) for x in D["specs"]])
            o[f"{which}_n"] = np.asarray(np.bincount(D["spec"][np.repeat(np.arange(D["S"]), np.diff(D["off"]))], minlength=len(D["specs"])), np.int64)
        np.savez(a.mtok_out, names=np.asarray(names), **o)
        log(f"[comb] member tokens written: {a.mtok_out} (fit {o['fit_tok'].size:,}, eval {o['eval_tok'].size:,} member-token pairs)")
        return 0

    def mhid_of(which, ch, V, D):                                     # (Tv, M, MHID) float16: row 0 (the seed) zeros, the experts' own states
        cuv, vt = cu_of(ch, V, D)
        out = np.zeros((vt.size, M, c2.MHID), np.float16)
        miss = 0
        for m in np.unique(cuv):
            f = Path(a.mhid_dir) / f"{cname(int(m))}.npz"
            if not f.exists():
                miss += 1
                continue
            z = np.load(f)
            tk, hh = z[f"{which}_tok"], z[f"{which}_h"]
            for j in range(cuv.shape[1]):
                sel = np.flatnonzero(cuv[:, j] == m)
                r = np.searchsorted(tk, vt[sel])
                assert (r < tk.size).all() and (tk[r] == vt[sel]).all(), f"{cname(int(m))}: tokens missing"
                out[sel, j + 1] = hh[r]
        log(f"[comb] mhid {which}: {len(np.unique(cuv))} members, {miss} without a file (zeros)")
        return torch.as_tensor(out, device=dev)
    Gf, Ge = members(Fi, ch_f, Vf), members(Ev, ch_e, Ve)
    log(f"[comb] members gathered: {Gf['lp'].shape[1]:,} fit tokens, {Ge['lp'].shape[1]:,} eval tokens ({time.time() - t00:.0f}s)")
    del Fi["X"], Ev["X"]
    torch.cuda.empty_cache()
    lw_all = {"fit": lw_f, "eval": lw_e}                             # every turn's log-weights (mix --label_out)
    lw_f, lw_e = lw_f[torch.as_tensor(Vf["units"], device=dev)], lw_e[torch.as_tensor(Ve["units"], device=dev)]      # the units' own log-weights
    if a.cache_ppm:                                                   # the cache column (member M), a constant router log-weight
        def add_cache(G, D, V):
            z = [np.load(Path(a.cache_ppm) / f"ppm2_{sp.replace(':', '_')}.npz") for sp in D["specs"]]
            c = cache_feats({kk: np.concatenate([x[kk] for x in z]) for kk in ("lpc", "order", "mfr", "nu")})
            vt = V["tok"] if per_turn else np.arange(int(D["off"][-1]))
            assert c["lp"].size == int(D["off"][-1]), (c["lp"].size, int(D["off"][-1]))
            return {key: np.concatenate([G[key], c[key][vt][None].astype(np.float32)], 0) for key in G}
        Gf, Ge = add_cache(Gf, Fi, Vf), add_cache(Ge, Ev, Ve)
        lw_f = torch.cat([lw_f, torch.full((lw_f.shape[0], 1), a.cache_lw, device=dev, dtype=lw_f.dtype)], 1)
        lw_e = torch.cat([lw_e, torch.full((lw_e.shape[0], 1), a.cache_lw, device=dev, dtype=lw_e.dtype)], 1)
        M += 1
        log(f"[comb] cache member added (lw {a.cache_lw}): M = {M}")

    def hid(D, V):
        h = np.concatenate([C.load_hid(s3, sp, stag) for sp in D["specs"]])
        return torch.as_tensor(np.ascontiguousarray(h[V["tok"]] if per_turn else h), device=dev)
    lwf, lwe = lw_f.cpu().numpy().astype(np.float32), lw_e.cpu().numpy().astype(np.float32)
    held = np.random.default_rng(0).random(Fi["S"]) < HELD            # whole SEGMENTS are held out, as in the research
    if per_turn:
        held = held[Fi["t_seg"]][Vf["units"]]
    nf = np.diff(Vf["off"])
    cand = np.flatnonzero(~held & (nf > 0))
    sg = np.sort(np.random.default_rng(1).choice(cand, size=min(cand.size, 2000), replace=False))
    s0f = (ch_f.cpu().numpy()[Vf["units"], 0] == 0) if free else None
    s0e = (ch_e.cpu().numpy()[Ve["units"], 0] == 0) if free else None
    raw = c2.build(Gf["lp"], lwf, Vf["off"], dev, Gf if need_conf else None, segments=sg, seed0=s0f)["X"]
    raw = raw.reshape(-1, raw.shape[-1])
    stats = (raw.mean(dim=0), raw.std(dim=0).clamp(min=1e-3))
    F = raw.shape[1]
    del raw
    bf = c2.build(Gf["lp"], lwf, Vf["off"], dev, Gf if need_conf else None, stats, seed0=s0f)
    Xf, lpf = bf["X"], torch.as_tensor(Gf["lp"].T.copy(), device=dev)
    if a.mhid_dir:
        Xf = torch.cat([Xf, mhid_of("fit", ch_f, Vf, Fi)], dim=2)
        bf["X"] = Xf
        F = Xf.shape[2]
    Hf = hid(Fi, Vf)
    after = torch.as_tensor(Vf["count"], device=dev)
    tr_seg, va_seg = np.flatnonzero(~held), np.flatnonzero(held)
    if a.train_fold:                                                  # the GRU of one fold only (e12g labels: it labels the other fold's turns)
        fu = fold[Fi["t_seg"][Vf["units"]]] if per_turn else fold
        inf_ = (fu < 0.5) if a.train_fold == "a" else (fu >= 0.5)
        tr_seg, va_seg = tr_seg[inf_[tr_seg]], va_seg[inf_[va_seg]]
        res["train_fold"] = {"fold": a.train_fold, "train_units": int(tr_seg.size), "held_units": int(va_seg.size)}
        log(f"[comb] GRU on fold {a.train_fold} only: {res['train_fold']}")
    if a.tool_share > 0:                                              # as mrouter --tool_share: the tool-session units repeated until their tokens are this share
        TOOL = [kk for kk, _ in C.KINDS].index("pi tool sessions")
        kind_f = Fi["kind"][Fi["t_seg"]][Vf["units"]] if per_turn else Fi["kind"]
        tool_u = tr_seg[kind_f[tr_seg] == TOOL]
        n_tool, n_all = int(nf[tool_u].sum()), int(nf[tr_seg].sum())
        rep = max(1, int(round(a.tool_share / (1 - a.tool_share) * (n_all - n_tool) / n_tool))) if 0 < n_tool < n_all else 1
        tr_seg = np.sort(np.concatenate([tr_seg] + [tool_u] * (rep - 1)))
        res["tool_share"] = {"asked": a.tool_share, "tool_tokens": n_tool, "all_tokens": n_all, "repeat": rep}
        log(f"[comb] tool sessions repeated: {res['tool_share']}")
    if a.kind_shares:                                                 # fixed shares of the TRAINING tokens by kind of text: units repeated (or thinned) to them
        want = {kk.strip(): float(v) for kk, v in (x.split("=") for x in a.kind_shares.split(","))}
        names_k = [kk for kk, _ in C.KINDS]
        kind_f = Fi["kind"][Fi["t_seg"]][Vf["units"]] if per_turn else Fi["kind"]
        tok_k = {kn: int(nf[tr_seg[kind_f[tr_seg] == names_k.index(kn)]].sum()) for kn in want}
        rng_k = np.random.default_rng(4)
        parts_k, got_k = [tr_seg[~np.isin(kind_f[tr_seg], [names_k.index(kn) for kn in want])]], {}
        for kn, sh in want.items():
            u_k = tr_seg[kind_f[tr_seg] == names_k.index(kn)]
            if u_k.size == 0 or sh <= 0:
                continue
            target = sh * sum(tok_k.values())                          # the total stays as it was: a kind above its share is thinned, one below is repeated
            reps, rest = divmod(target, max(1, tok_k[kn]))
            sel = np.concatenate([u_k] * int(reps) + [rng_k.permutation(u_k)[:int(round(rest / max(1, tok_k[kn]) * u_k.size))]])
            parts_k.append(sel)
            got_k[kn] = int(nf[sel].sum())
        tr_seg = np.sort(np.concatenate(parts_k))
        res["kind_shares"] = {"asked": want, "tokens_before": tok_k, "tokens_after": got_k}
        log(f"[comb] training tokens by kind: {res['kind_shares']}")
    hk = torch.as_tensor(np.repeat(held, nf), device=dev) & after
    lw_tok = torch.as_tensor(np.repeat(lwf, nf, axis=0), device=dev)
    res["held_out"] = {"tokens": int(hk.sum()), "seed": float(-lpf[hk, 0].double().mean()), "router": float(-torch.logsumexp(lw_tok + lpf, dim=-1)[hk].double().mean()),
                       "bayes": float(-bf["bayes"][hk].double().mean())}
    res["held_out_seed_is_member0"] = bool(free)                    # free four: "seed" above is the router's first member, not the seed
    res["train_tokens"] = int((after & ~torch.as_tensor(np.repeat(held, nf), device=dev)).sum())
    del lw_tok
    log(f"[comb] {res['train_tokens']:,} training tokens, {res['held_out']['tokens']:,} held out of PI-router: {res['held_out']} ({time.time() - t00:.0f}s)")
    models, fitted = {}, {}
    for spec in a.variants.split(","):
        t0 = time.time()
        cmb = c2.Combiner(spec, F, int(Hf.shape[1]))
        if a.first_k > 0 and a.first_w != 1.0:                    # the first K scored tokens of every unit (a turn, per turn) weighted first_w in the loss
            n_u = np.diff(Vf["off"])
            rank = np.arange(int(Vf["off"][-1])) - np.repeat(Vf["off"][:-1], n_u)
            cmb.tok_w = torch.as_tensor(np.where(rank < a.first_k, a.first_w, 1.0).astype(np.float32), device=dev)
            res["first_tokens_weight"] = {"k": a.first_k, "w": a.first_w, "tokens_weighted": int((rank < a.first_k).sum())}
        best = cmb.fit(Xf, lpf, Vf["off"], tr_seg, va_seg, after, a.epochs, log=log, H=Hf)
        res["held_out"][spec] = best
        fitted[spec] = cmb
        # the held-out tenth by fit set (2026-11-30: a fit set may be text the experts trained on, f6:PI-toolfit; a choice is made on the
        # sets no body has seen, so they are told apart) and by kind of text
        tk_f, _ = cmb.tokens(Xf, lpf, Vf["off"], H=Hf, seed_weight=True)
        useg = Fi["t_seg"][Vf["units"]] if per_turn else np.arange(Fi["S"])
        sp_tok = torch.as_tensor(np.repeat(Fi["spec"][useg], nf), device=dev)
        kd_tok = torch.as_tensor(np.repeat(Fi["kind"][useg], nf), device=dev)
        by = {}
        for i, sp_ in enumerate(Fi["specs"]):
            for ki, (kn, _) in enumerate(C.KINDS):
                m_ = hk & (sp_tok == i) & (kd_tok == ki)
                if m_.any():
                    by[f"{sp_} | {kn}"] = {"tokens": int(m_.sum()), "loss": float(-tk_f[m_].double().mean()), "seed": float(-lpf[m_, 0].double().mean())}
            m_ = hk & (sp_tok == i)
            if m_.any():
                by[sp_] = {"tokens": int(m_.sum()), "loss": float(-tk_f[m_].double().mean()), "seed": float(-lpf[m_, 0].double().mean())}
        res.setdefault("held_out_by_set", {})[spec] = by
        log(f"[comb] {spec} held-out by fit set: {json.dumps(by)}")
        del tk_f, sp_tok, kd_tok
        models[spec] = cmb.state()
        log(f"[comb] {spec}: held-out {best:.4f}, {time.time() - t0:.0f}s")
    if a.label_out:                                                   # e12g (PIMIX 18.18): swap labels measured THROUGH this GRU
        assert repl and per_turn and len(fitted) == 1 and a.train_fold
        Xf = lpf = Hf = bf = None
        gc.collect()
        torch.cuda.empty_cache()
        label_through_gru(a, next(iter(fitted.values())), stats, Fi, Ev, fold, base3, {"fit": xf, "eval": xe}, lw_all, names, stag, s3, dev, log, res)
        return 0
    if not a.attn:                                                    # the fit set's tensors are not needed any more: room for the eval set (a 24 GB RTX 4090)
        Xf = lpf = Hf = bf = None
        gc.collect()
        torch.cuda.empty_cache()
    be = c2.build(Ge["lp"], lwe, Ve["off"], dev, Ge if need_conf else None, stats, seed0=s0e)
    Xe, lpe = be["X"], torch.as_tensor(Ge["lp"].T.copy(), device=dev)
    if a.mhid_dir:
        Xe = torch.cat([Xe, mhid_of("eval", ch_e, Ve, Ev)], dim=2)
    He = hid(Ev, Ve)
    cnt_e = torch.as_tensor(Ve["count"], device=dev)

    # groups of the report: set x kind x (first assistant turn of the document, later turns), over the eval tokens that count
    later = (Ev["t_doc_ord"] > 0).astype(np.int64)[Ev["turn"]]
    sel_np = Ve["count"] if per_turn else np.ones(Ve["count"].size, dtype=bool)   # the tokens of the report (with --read: all, the seed alone before the read)
    sel_e = torch.as_tensor(sel_np, device=dev)
    grp_np = (Ev["spec"][Ev["t_seg"]][Ev["turn"]] * 8 + Ev["kind"][Ev["t_seg"]][Ev["turn"]] * 2 + later)[Ve["tok"]][sel_np]
    grp = torch.as_tensor(grp_np, device=dev)
    n_grp = len(Ev["specs"]) * 8
    res["group_tokens"] = np.bincount(grp_np, minlength=n_grp).tolist()
    rows = {}

    def put(name: str, lpmix, extra: dict = None):
        full = torch.where(cnt_e, lpmix, lpe[:, 0]) if a.read > 0 else lpmix
        v = full[sel_e]
        s = torch.zeros(n_grp, dtype=torch.float64, device=dev).index_add_(0, grp, -v.double())
        rows[name] = dict({"loss": float(-v.double().mean()), "group_loss_sums": s.tolist()}, **(extra or {}))
        if a.read > 0:
            rows[name]["after"] = float(-lpmix[cnt_e].double().mean())
            for i, sp in enumerate(Ev["specs"]):                 # the AA proxy: the index-weighted mean over the tests (rung1_law.index_weighted)
                if sp.endswith(":AA-dev"):
                    from soma_bptt.grow import aa_target
                    arr = np.zeros(Ev["spec_len"][i], dtype=np.float32)
                    arr[Ev["spec_pos"][i]] = full[int(Ev["spec_tok"][i]):int(Ev["spec_tok"][i + 1])].float().cpu().numpy()
                    rows[name]["aa_index"] = float(aa_target.index_loss(Ev["dirs"][i], arr)["index_weighted"]["loss_tasks"])
        log(f"[comb] PI-dev {name}: {rows[name]['loss']:.4f}" + (f" ({rows[name]['loss'] - rows['seed']['loss']:+.4f})" if "seed" in rows else ""))
    ne = np.diff(Ve["off"])
    lw_tok = torch.as_tensor(np.repeat(lwe, ne, axis=0), device=dev)
    if free:                                                         # the seed alone: its own cache (member 0 is not the seed here)
        sd_e = np.concatenate([C.load_conf(s3, sp, stag, ("lp",))["lp"] for sp in Ev["specs"]]).astype(np.float32)
        put("seed", torch.as_tensor(sd_e[Ve["tok"]] if per_turn else sd_e, device=dev))
    else:
        put("seed", lpe[:, 0])
    put("router", torch.logsumexp(lw_tok + lpe, dim=-1), {"mean_seed_weight": res["router_mean_seed_weight"]})
    put("equal", torch.logsumexp(lpe, dim=-1) - math.log(M))        # the four (seed + three, or the free four) at equal weight
    if not free:
        lwx = torch.tensor([math.log(wfix)] + [math.log((1 - wfix) / k)] * k + ([a.cache_lw] if a.cache_ppm else []), device=dev)
        put("fixed", torch.logsumexp(lwx[None] + lpe, dim=-1), {"seed_weight": wfix})
    put("bayes", be["bayes"])
    put("token", lpe.max(dim=-1).values)
    del lw_tok
    for spec, cmb in fitted.items():
        tok, w0 = cmb.tokens(Xe, lpe, Ve["off"], H=He, seed_weight=True)
        put(spec, tok, {"mean_seed_weight": float(w0[cnt_e].double().mean()), "held_out": res["held_out"][spec], "history": cmb.history,
                        "share_of_tokens_with_seed_weight_under_0.9": float((w0[cnt_e] < 0.9).double().mean()), "share_under_0.5": float((w0[cnt_e] < 0.5).double().mean())})
        if ":gru:" in spec:                                          # the combiner's own weights by kind of text: the seed, and the tool-session experts
            wc = comb_logw(cmb, Xe, lpe, Ve["off"], He).exp()
            ut = torch.as_tensor(np.repeat(Ve["units"], ne), device=dev)
            tm_ = torch.as_tensor(is_tool, device=dev)[ut]             # (Tv, k)
            kt = torch.as_tensor(kind_u, device=dev)[ut]
            rows[spec]["weights_by_kind"] = {}
            for ki, (kn, _) in enumerate(C.KINDS):
                m_ = (kt == ki) & cnt_e
                if m_.any():
                    if free:                                             # free four: the seed's weight where it is one of the four
                        sd_ = (torch.as_tensor(che_np == -1, device=dev)[ut][m_] * wc[m_]).sum(1)
                        rows[spec]["weights_by_kind"][kn] = {"seed": float(sd_.double().mean()), "tool_experts": float((wc[m_] * tm_[m_]).sum(1).double().mean())}
                    else:
                        rows[spec]["weights_by_kind"][kn] = {"seed": float(wc[m_, 0].double().mean()), "tool_experts": float((wc[m_, 1:] * tm_[m_]).sum(1).double().mean())}
            log(f"[comb] {spec} weights by kind: {json.dumps(rows[spec]['weights_by_kind'])}")
            del wc
    res["rows"] = rows                                               # the rows so far are stored before the attention part (a host went offline during it twice, 2026-11-29)
    nm0 = f"{a.label}_{a.choice.replace(':', '-').replace('@', '-').replace('/', '-')}{a.tag}"
    if a.attn:
        fp = W / f"comb_{nm0}_partial.json"
        fp.write_text(json.dumps(res))
        store.put_new(s3, fp, f"mix/comb/{nm0}_partial.json")
    at = None
    try:                                                             # a failure of the attention part must not lose the rows above (2026-11-29: out of memory after 40 minutes)
        if a.attn:                                                           # the attention combiners (mix/attn.py), on a draw of the fit segments
            from pi_harness.mix import attn as AT
            from pi_harness.train.post import pull_parent
            from soma_bptt.grow import evalcache as ec
            assert not per_turn, "the attention combiners run per segment"
            pull_parent(rs)
            pool = C.pool(rs, a.swap)

            def load_seed():
                if a.seed == "parent":
                    return ec.load_model(str(C.PARENT_DIR), device=dev)[0]
                d = W / "runs" / a.seed
                if not (d / "master.pt").exists():
                    s3.download_dir(a.seed, d)
                return ec.load_model(str(d), str(C.PARENT_DIR), dev)[0]

            def fetch_expert(i: int):
                key = pool[i][1]
                d = W / "bodies" / key.replace(":", "_")
                if not (d / "state.json").exists():
                    (store.mine().download_dir(key[3:], d) if key.startswith("pi:") else store.research().download_dir(key, d))      # (a client per thread)
                return d

            def load_expert(i: int):
                return ec.load_model(str(fetch_expert(i)), str(C.PARENT_DIR), dev)[0]
            load_expert.fetch = fetch_expert
            rng = np.random.default_rng(7)
            live = nf > 0
            tr_s = np.sort(rng.permutation(tr_seg[live[tr_seg]])[:max(1, int(a.attn_frac * tr_seg.size))])
            va_s = np.sort(rng.permutation(va_seg[live[va_seg]])[:max(200, int(a.attn_frac * va_seg.size))])
            sub = np.sort(np.concatenate([tr_s, va_s]))
            # What the attention combiners need of the fit tokens is taken for the draw only, and every fit tensor leaves the GPU before
            # the bodies run (2026-11-29: with the fit tensors there, 28.7 GB of 31.5 were taken and the first body ran out of memory).
            from soma_bptt.grow.library import ranges_index
            gt_f = ranges_index(Fi["off"][sub], nf[sub])
            gi = torch.as_tensor(gt_f, device=dev)
            off_sub = np.concatenate([[0], np.cumsum(nf[sub])])
            gru = next((sp for sp in fitted if ":gru:" in sp), None)
            specs = [f"{kd}:{n_}" for n_ in a.attn.split(",") for kd in (("hid", "hid+ev", "gru+hid+ev") if gru else ("hid", "hid+ev"))]
            base_f = {"router": torch.as_tensor(np.repeat(lwf, nf, axis=0), device=dev)[gi].cpu()}
            if gru:
                base_f["gru"] = comb_logw(fitted[gru], Xf, lpf, Vf["off"], Hf)[gi].cpu()
            lp_s, X_s, after_s = lpf[gi].cpu(), Xf[gi].cpu(), after[gi].cpu()
            del Xf, lpf, Hf, bf, after, gi
            gc.collect()
            torch.cuda.empty_cache()
            log(f"[comb] the fit tensors are off the GPU: {torch.cuda.memory_allocated() / 2 ** 30:.1f} GB in use ({AT.mem_note()})")
            mm_f, gt_chk = AT.extract(Fi, ch_f, sub, load_seed, load_expert, None, W / "attn" / "fit.npy", dev, log)
            assert np.array_equal(gt_chk, gt_f)
            base_f = {k_: v_.to(dev) for k_, v_ in base_f.items()}
            lp_s, X_s, after_s = lp_s.to(dev), X_s.to(dev), after_s.to(dev)
            rows_f = np.arange(gt_f.size)
            at = AT.Trainer(specs, F, dev)
            held_at = at.fit(mm_f, rows_f, off_sub, np.flatnonzero(np.isin(sub, tr_s)), np.flatnonzero(np.isin(sub, va_s)), lp_s, X_s, base_f, after_s, epochs=a.attn_epochs, budget=a.attn_budget, log=log)
            hk_sub = torch.as_tensor(np.repeat(np.isin(sub, va_s), nf[sub]), device=dev) & after_s
            res["attn"] = {"specs": specs, "fit_segments": int(tr_s.size), "held_segments": int(va_s.size), "fit_tokens": int(nf[tr_s].sum()), "held_out": held_at, "history": at.hist,
                           "cost": {sp: AT.cost(at.nets[sp]) for sp in specs},
                           "held_out_baselines_same_tokens": {"seed": float(-lp_s[hk_sub, 0].double().mean()), "router": float(-torch.logsumexp(base_f["router"] + lp_s, dim=-1)[hk_sub].double().mean()),
                                                              **({gru: float(-torch.logsumexp(base_f["gru"] + lp_s, dim=-1)[hk_sub].double().mean())} if gru else {})}}
            log(f"[comb] attention combiners: held-out {held_at}; baselines on the same tokens {res['attn']['held_out_baselines_same_tokens']}; cost {res['attn']['cost']}")
            del mm_f, base_f, lp_s, X_s, after_s
            (W / "attn" / "fit.npy").unlink(missing_ok=True)
    except Exception as ex_:  # noqa: BLE001
        import traceback
        res["attn_error"] = traceback.format_exc()[-3000:]
        log(f"[comb] the attention combiners FAILED on the fit sets: {type(ex_).__name__}: {str(ex_)[:300]}")
        at = None
    Xf = lpf = Hf = bf = after = None                                # (the attention part may have let them go already)
    gc.collect()
    torch.cuda.empty_cache()
    try:
        if at is not None:                                               # the attention combiners and every baseline on the SAME draw of the eval segments
            every = [int(x) for x in a.attn_every.split(",")] if a.attn_every else [1] * len(Ev["specs"])
            sub = np.sort(np.concatenate([np.flatnonzero(Ev["spec"] == i)[::every[i]] for i in range(len(Ev["specs"]))]))
            sub = sub[ne[sub] > 0]
            mm_e, gt_e = AT.extract(Ev, ch_e, sub, load_seed, load_expert, None, W / "attn" / "eval.npy", dev, log)
            off_sub = np.concatenate([[0], np.cumsum(ne[sub])])
            base_e = {"router": torch.as_tensor(np.repeat(lwe, ne, axis=0), device=dev)}
            if gru:
                base_e["gru"] = comb_logw(fitted[gru], Xe, lpe, Ve["off"], He)
            toks = at.tokens(mm_e, gt_e, off_sub, lpe, Xe, base_e, cnt_e, budget=a.attn_budget)
            g = torch.as_tensor(gt_e, device=dev)
            spec_of = torch.as_tensor(Ev["spec"][np.repeat(sub, ne[sub])], device=dev)
            names_b = {"seed": lpe[:, 0], "router": torch.logsumexp(base_e["router"] + lpe, dim=-1), "bayes": be["bayes"]}
            for sp_, cmb in fitted.items():
                names_b[sp_] = cmb.tokens(Xe, lpe, Ve["off"], H=He)
            sub_rows = {}

            def sub_put(name, m_sub, w0=None):
                full = torch.where(cnt_e[g], m_sub, lpe[g, 0]) if a.read > 0 else m_sub
                r = {"loss": float(-full.double().mean()), "by_set": {}}
                for i, sp_ in enumerate(Ev["specs"]):
                    m_ = spec_of == i
                    if m_.any():
                        r["by_set"][sp_] = {"all": float(-full[m_].double().mean()), "after": float(-m_sub[m_ & cnt_e[g]].double().mean()), "tokens": int(m_.sum())}
                        if w0 is not None:
                            r["by_set"][sp_]["seed_weight_after"] = float(w0[m_ & cnt_e[g]].double().mean())
                        if a.read > 0 and sp_.endswith(":AA-dev") and every[i] == 1:
                            from soma_bptt.grow import aa_target
                            arr = np.zeros(Ev["spec_len"][i], dtype=np.float32)
                            arr[Ev["spec_pos"][i][(gt_e[m_.cpu().numpy()] - int(Ev["spec_tok"][i]))]] = full[m_].float().cpu().numpy()
                            r["by_set"][sp_]["aa_index"] = float(aa_target.index_loss(Ev["dirs"][i], arr)["index_weighted"]["loss_tasks"])
                sub_rows[name] = r
                log(f"[comb] same draw of the eval segments, {name}: " + ", ".join(f"{k_} {v_['all']:.4f}" for k_, v_ in r["by_set"].items()))
            for name, m_all in names_b.items():
                sub_put(name, m_all[g])
            for sp_, (m_sub, w0) in toks.items():
                sub_put("attn " + sp_, m_sub, w0)
            res["attn"]["eval_every"] = every
            res["attn"]["rows"] = sub_rows
            torch.save({sp_: {k_: v_.cpu() for k_, v_ in at.nets[sp_].state_dict().items()} for sp_ in at.specs}, W / "attn" / "nets.pt")
            store.put_new(s3, W / "attn" / "nets.pt", f"mix/comb/{a.label}_{a.choice.replace(':', '-').replace('@', '-').replace('/', '-')}{a.tag}_attn.pt")
            del mm_e
            (W / "attn" / "eval.npy").unlink(missing_ok=True)
    except Exception as ex_:  # noqa: BLE001
        import traceback
        res["attn_eval_error"] = traceback.format_exc()[-3000:]
        log(f"[comb] the attention combiners FAILED on the eval sets: {type(ex_).__name__}: {str(ex_)[:300]}")
    res["rows"] = rows
    res["seconds"] = time.time() - t00
    nm = f"{a.label}_{a.choice.replace(':', '-').replace('@', '-').replace('/', '-')}{a.tag}"
    f = W / f"comb_{nm}.pt"
    torch.save({"cache_lw": (a.cache_lw if a.cache_ppm else None), "stats": [t.cpu() for t in stats], "rates": list(c2.combiner.RATES) if hasattr(c2, "combiner") else [0.9, 0.98, 0.995, 1.0], "models": models, "choice": a.choice, "router": router_ck, "experts": names, "swap": a.swap, "seed": a.seed, "fixed_seed_weight": wfix,
                "router_seed_weight": res.get("router_seed_weight"), "k": k}, f)
    store.put_new(s3, f, f"mix/comb/{nm}.pt")
    fj = W / f"comb_{nm}.json"
    fj.write_text(json.dumps(res))
    for suffix in ("", "_r2", "_r3", "_r4"):
        if store.put_new(s3, fj, f"mix/comb/{nm}{suffix}.json"):
            break
    log(f"[comb] {a.choice} done in {time.time() - t00:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
