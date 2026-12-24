"""Part A of PIMIX.md: can the library's experts help on pi text at all? Ceilings and no-training systems, from the caches.

    python -m pi_harness.mix.ceil --seed pi-seed-x1-g/step_261556 --fit v3:PI-router,v6:PI-router --eval v3:PI-dev,v6:PI-dev --label g

Everything is nats per scored (assistant) token. A system is a CHOICE of three experts beside the seed and a WEIGHTING.

CHOICES (each per segment unless said)
  tfidf256    the released kind of router: hashed tf-idf of the segment's first 256 tokens (the system prompt is in them), one hidden layer,
              the research's recipe (``rung1_law.train_router``: 12 passes soft, 12 passes top-k, loss = the mixture's)
  tfidf_user  the same network on the text from the first user turn to the first assistant token (never the system prompt, never the answer)
  tfidf_turn  the same, chosen again at EVERY assistant turn from the last 512 tokens before it (system prompt left out)
  fixed3      the three experts that are best on average on the fit sets: no routing
  hind_seg    the three experts with the lowest loss on the segment, in hindsight: no router can choose better per segment
  hind_turn   the same per assistant turn: no router that re-routes at every turn can choose better
  tree:<label>  the existing cluster tree as the router (two bodies: the seed and the expert of the segment's cluster, when the pool has one):
              label vertex = the tree's rule on the whole segment, vertex_user = the same vote without the system prompt, vertex_req = the
              vote on the request alone (the only one of the three that has not read the answer)
  pair_seg, pair_turn   in hindsight, the three experts that ADD the most to the seed (each tried alone beside the seed at weight 0.1):
              a better ceiling for the choice than the lowest loss, because the members are mixed
WEIGHTINGS
  router      the router's own softmax over the seed and its three (fixed for the segment or the turn)
  fixed       one seed weight for the whole set, the rest shared equally; the weight is the best of a grid ON THE FIT SETS
  em          the best fixed weights of each segment (or turn) in hindsight: the bound for any fixed weighting
  bayes       online Bayes from the earlier tokens of the segment (beta 0.5, forgetting 0.98): no training
  token       the best of the four bodies at every token, in hindsight: the bound for ANY per-token combiner
Results: ``pi_harness/mix/ceil/<label>.json``; every row also by text kind and by place in the session (first assistant turn, later turns)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np

from . import common as C

GRID = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995)


def cat_sets(sets: list, turns: list) -> dict:
    """Several sets as one: tokens, segments, turns and the compact order, positions shifted."""
    tb, cb, sb, nb = 0, 0, 0, 0                                   # bases: tokens of docs.bin, compact tokens, segments, turns
    out = {k: [] for k in ("tokens", "mask", "pos", "seg_start", "seg_len", "off", "kind", "spec", "seg_user", "t_off", "t_seg", "t_ord", "t_doc_ord", "t_first", "turn", "seg_t0")}
    for i, (S, T) in enumerate(zip(sets, turns)):
        ns = S["seg_start"].size
        out["tokens"].append(np.asarray(S["tokens"]))
        out["mask"].append(np.asarray(S["mask"]))
        out["pos"].append(S["pos"] + tb)
        out["seg_start"].append(S["seg_start"] + tb)
        out["seg_len"].append(S["seg_len"])
        out["off"].append(S["off"][:-1] + cb)
        out["kind"].append(C.kinds_of(S))
        out["spec"].append(np.full(ns, i))
        out["seg_user"].append(T["seg_user"] + tb)
        out["t_off"].append(T["t_off"][:-1] + cb)
        out["t_seg"].append(T["t_seg"] + sb)
        out["t_ord"].append(T["t_ord"])
        out["t_doc_ord"].append(T["t_doc_ord"])
        out["t_first"].append(T["t_first"] + tb)
        out["turn"].append(T["turn"] + nb)
        out["seg_t0"].append(T["seg_t0"][:-1] + nb)
        tb += int(S["tokens"].shape[0])
        cb += int(S["pos"].size)
        sb += ns
        nb += int(T["t_seg"].size)
    D = {k: np.concatenate(v) for k, v in out.items()}
    D["off"] = np.append(D["off"], cb)
    D["t_off"] = np.append(D["t_off"], cb)
    D["seg_t0"] = np.append(D["seg_t0"], nb)
    docbase = np.cumsum([0] + [len(S["doc_start"]) for S in sets])
    D["t_is_start"] = np.concatenate([T["t_is_start"] for T in turns])
    D["seg_doc"] = np.concatenate([np.asarray(S["seg_doc"]) + b for S, b in zip(sets, docbase)])
    D["specs"] = [S["spec"] for S in sets]
    D["dirs"] = [S.get("dir", "") for S in sets]
    D["spec_tok"] = np.cumsum([0] + [int(S["pos"].size) for S in sets])           # the compact tokens of every set
    D["spec_len"] = [int(S["tokens"].shape[0]) for S in sets]
    D["spec_pos"] = [S["pos"] for S in sets]
    return D


def unit_sums(X, unit, U: int, rows: int = 16):
    """(N, U) float64 sums of ``X`` (N, T) over the tokens of every unit."""
    import torch
    out = torch.zeros((X.shape[0], U), dtype=torch.float64, device=X.device)
    for a in range(0, X.shape[0], rows):
        out[a:a + rows].index_add_(1, unit, X[a:a + rows].double())
    return out


PAIR_W = 0.9


def pair_sums(seed, X, unit, U: int, w: float = PAIR_W, rows: int = 16):
    """(N, U) float64: for every expert alone beside the seed, the gain of the mixture ``w`` seed + (1 - w) expert over the seed, summed
    over the tokens of every unit. It says how much an expert ADDS to the seed; its own loss does not (an expert can be worse than the
    seed on average and still be right where the seed is wrong)."""
    import torch
    out = torch.zeros((X.shape[0], U), dtype=torch.float64, device=X.device)
    s = seed.float()
    for a in range(0, X.shape[0], rows):
        g = torch.logaddexp(s[None] + math.log(w), X[a:a + rows].float() + math.log(1 - w)) - s[None]
        out[a:a + rows].index_add_(1, unit, g.double())
    return out


class _Weighted:
    """``X`` (N, T) seen with every column multiplied by ``w`` (T,), row block by row block (no (N, T) copy)."""

    def __init__(self, X, w):
        self.X, self.w, self.shape, self.device = X, w, X.shape, X.device

    def __getitem__(self, sl):
        return self.X[sl].float() * self.w[None]


def pair_sums_w(seed, X, unit, U: int, wt, w: float = PAIR_W, rows: int = 16):
    """``pair_sums`` with token weights ``wt`` (T,)."""
    import torch
    out = torch.zeros((X.shape[0], U), dtype=torch.float64, device=X.device)
    s = seed.float()
    for a in range(0, X.shape[0], rows):
        g = torch.logaddexp(s[None] + math.log(w), X[a:a + rows].float() + math.log(1 - w)) - s[None]
        out[a:a + rows].index_add_(1, unit, (g * wt[None]).double())
    return out


def gather(seed, X, choice, unit):
    """(1 + k, T) float32: the seed, then for every token the j-th chosen expert of its unit. ``choice`` (U, k)."""
    import torch
    ar = torch.arange(seed.shape[0], device=seed.device)
    return torch.stack([seed.float()] + [X[choice[unit, j], ar].float() for j in range(choice.shape[1])])


def mix_fixed(G, w: float):
    import torch
    k = G.shape[0] - 1
    lw = torch.tensor([math.log(w)] + [math.log((1 - w) / k)] * k, device=G.device)
    return torch.logsumexp(G + lw[:, None], dim=0)


def mix_em(G, unit, U: int, iters: int = 40):
    """The mixture under the best fixed weights of every unit, found by EM on the unit's own tokens (hindsight)."""
    import torch
    M = G.shape[0]
    lw = torch.full((U, M), -math.log(M), device=G.device)
    Gt = G.t().contiguous()
    for _ in range(iters):
        r = torch.softmax(Gt + lw[unit], dim=1)
        w = torch.zeros((U, M), device=G.device).index_add_(0, unit, r)
        lw = torch.log((w / w.sum(1, keepdim=True).clamp(min=1e-9)).clamp(min=1e-12))
    return torch.logsumexp(Gt + lw[unit], dim=1), lw


def tfidf_feat(tokens_t, idf, st: np.ndarray, ln: np.ndarray):
    """L2-normalised hashed tf-idf rows (b, buckets) of the token runs [st, st + ln) (``cluster.tfidf_transform`` of the bucket counts)."""
    import torch
    from soma_bptt.data.cluster import CONTENT_VOCAB, hash_bucket, tfidf_transform
    dev = tokens_t.device
    b, nb = st.size, int(idf.numel())
    lens = torch.as_tensor(ln, device=dev)
    rep = torch.repeat_interleave(torch.arange(b, device=dev), lens)
    src = torch.as_tensor(st, device=dev)[rep] + (torch.arange(int(ln.sum()), device=dev) - (torch.cumsum(lens, 0) - lens)[rep])
    tok = tokens_t[src]
    counts = torch.zeros(b * nb, device=dev)
    counts.scatter_add_(0, rep * nb + hash_bucket(tok, nb), (tok < CONTENT_VOCAB).float())
    return tfidf_transform(counts.view(b, nb), idf)


def train_tfidf(feat, seed, X, off: np.ndarray, k: int = 3, hidden: int = 512, epochs=(12, 12), lr: float = 1e-3, batch: int = 512, rs: int = 0, log=print, units=None, lo=None):
    """``rung1_law.train_router`` with the features made per batch (``feat(unit ids) -> (b, F)``): one hidden layer, the last layer starts
    at zero, a soft phase over all models and a phase over the seed and its top k, the loss is the mixture's on the units' own tokens."""
    import torch
    from soma_bptt.grow.rung1_law import topk_logw
    torch.manual_seed(rs)
    dev = X.device
    lo = off[:-1] if lo is None else lo                           # ``lo``: the first token of every unit that counts (the tokens after a router's read)
    n_tok = off[1:] - lo
    live = np.flatnonzero((n_tok > 0) & (True if units is None else units))
    F = feat(live[:2]).shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(F, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, 1 + X.shape[0])).to(dev)
    torch.nn.init.zeros_(net[2].weight)
    torch.nn.init.zeros_(net[2].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(rs)
    off_t, n_t = torch.as_tensor(lo, device=dev), torch.as_tensor(n_tok, device=dev)
    for phase, n_ep in enumerate(epochs):
        for ep in range(n_ep):
            tot, cnt = 0.0, 0
            for _ in range(0, live.size, batch):
                ids = np.sort(live[rng.integers(0, live.size, size=min(batch, live.size))])
                it = torch.as_tensor(ids, device=dev)
                lens = n_t[it]
                rep = torch.repeat_interleave(torch.arange(ids.size, device=dev), lens)
                tok = off_t[it][rep] + (torch.arange(int(lens.sum()), device=dev) - (torch.cumsum(lens, 0) - lens)[rep])
                z = net(feat(ids))
                logw = torch.log_softmax(z, dim=1) if phase == 0 else topk_logw(z, k)
                lp = torch.cat([seed[tok][None].float(), X[:, tok].float()])
                loss = -torch.logsumexp(lp.t() + logw[rep], dim=1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += float(loss.detach()) * int(tok.numel())
                cnt += int(tok.numel())
            log(f"    tf-idf router {'soft' if phase == 0 else 'top-%d' % k} pass {ep + 1}: train loss {tot / max(cnt, 1):.4f}")
    return net.eval()


def route(net, feat, U: int, k: int = 3, batch: int = 2048):
    """(choice (U, k) expert indices, log-weights (U, 1 + k) of the seed and the chosen: the router's own softmax over them)."""
    import torch
    ch, lw = [], []
    with torch.no_grad():
        for a in range(0, U, batch):
            z = net(feat(np.arange(a, min(U, a + batch))))
            top = z[:, 1:].topk(k, dim=1)
            ch.append(top.indices)
            lw.append(torch.log_softmax(torch.cat([z[:, :1], top.values], dim=1), dim=1))
    return torch.cat(ch), torch.cat(lw)


def load_data(s3, specs: str, stag: str, names: list, dev, log=print) -> dict:
    """The sets of ``specs`` as one: tokens, segments, turns, the seed's and the experts' log-probabilities (on the device), the reads."""
    import torch
    sets = [C.load_set(s3, sp) for sp in specs.split(",")]
    D = cat_sets(sets, [C.turns_of(S) for S in sets])
    D["seed"] = torch.cat([torch.as_tensor(C.load_conf(s3, S["spec"], stag)["lp"].astype(np.float32)) for S in sets]).to(dev)
    D["X"] = torch.cat([torch.as_tensor(C.load_matrix(s3, S["spec"], names, log=log)) for S in sets], dim=1).to(dev)
    D["tokens_t"] = torch.as_tensor(D["tokens"].astype(np.int64), device=dev)
    n = np.diff(D["off"])
    D["n"], D["S"], D["N"] = n, n.size, D["t_seg"].size
    D["seg_of"] = torch.as_tensor(np.repeat(np.arange(n.size), n), device=dev)
    D["turn_of"] = torch.as_tensor(D["turn"], device=dev)
    D["tn"] = np.diff(D["t_off"])
    # the three reads of the tf-idf routers, as token runs of docs.bin
    st, ln = D["seg_start"], D["seg_len"]
    first = np.full(D["S"], -1, dtype=np.int64)                              # the first scored token of every segment (its first assistant turn)
    has = D["seg_t0"][1:] > D["seg_t0"][:-1]
    first[has] = D["t_first"][D["seg_t0"][:-1][has]]
    end_user = np.where(first >= 0, first, st + ln)
    D["read256"] = (st, np.minimum(ln, 256))
    D["read_user"] = (D["seg_user"], np.clip(end_user - D["seg_user"], 1, 1024))
    tu = D["seg_user"][D["t_seg"]]
    t0 = np.maximum(tu, D["t_first"] - 512)
    D["read_turn"] = (t0, np.maximum(D["t_first"] - t0, 1))
    return D


def diversity(choice, weight: np.ndarray) -> dict:
    """How different the choice is from unit to unit (units weighted by their scored tokens)."""
    c = np.sort(choice.cpu().numpy(), axis=1)
    key = c[:, 0] * 1_000_000 + c[:, 1] * 1_000 + c[:, 2] if c.shape[1] == 3 else c[:, 0]
    _, inv = np.unique(key, return_inverse=True)
    wt = np.bincount(inv, weights=weight) / max(1.0, weight.sum())
    use = np.bincount(c.reshape(-1), weights=np.repeat(weight, c.shape[1]), minlength=int(c.max()) + 1)
    use = use / max(1.0, use.sum())
    nz = use[use > 0]
    return {"distinct_sets_of_three": int(wt.size), "share_of_the_most_common_set": float(wt.max()), "experts_ever_chosen": int((use > 0).sum()),
            "effective_number_of_experts": float(math.exp(-(nz * np.log(nz)).sum()))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--fit", default="v3:PI-router,v6:PI-router")
    ap.add_argument("--eval", default="v3:PI-dev,v6:PI-dev")
    ap.add_argument("--label", required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--passes", type=int, default=12)
    ap.add_argument("--swap", default="", help="<cluster>=<run>/step_<n>,...: retrained copies in place of those clusters' experts (mix/common.py swaps)")
    ap.add_argument("--only_scored", type=int, default=0, help="1 = only the experts that are scored already (a smoke run while the scorers work)")
    ap.add_argument("--limit", type=int, default=0, help="use only the first experts (a smoke run)")
    ap.add_argument("--first_k", type=int, default=0, help="the router's turn tables: the first K scored tokens of every assistant turn weighted --first_w (PIMIX.md section 18)")
    ap.add_argument("--first_w", type=float, default=1.0)
    ap.add_argument("--tree", type=int, default=1, help="1 = also the tree as a router (needs pi_harness/tree/sets/ of tree/assign.py)")
    ap.add_argument("--tables_only", type=int, default=0, help="1 = store the tables and stop (a round of the library-size curve needs nothing else of this file)")
    ap.add_argument("--tables", type=int, default=1, help="1 = also store the per-turn tables the Mamba router is trained on (mix/table/<label>_{fit,eval}.npz)")
    a = ap.parse_args(argv)
    import torch
    from pi_harness import store
    from soma_bptt.grow import combiner2 as c2
    s3, rs = store.mine(), store.research()
    W = C.work()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log = lambda s: print(s, flush=True)                                          # noqa: E731
    stag = C.seed_tag(a.seed)
    names = C.scored_experts(s3, rs, (a.fit + "," + a.eval).split(","), bool(a.only_scored), a.swap)[:a.limit or None]
    ip = W / "idf.pt"
    if not ip.exists():
        rs.download_file("grow/lib0/idf.pt", ip)
    obj = torch.load(ip, map_location="cpu")
    idf = (obj["idf"] if isinstance(obj, dict) else obj).float().to(dev)

    t00 = time.time()
    Fi, Ev = load_data(s3, a.fit, stag, names, dev, log), load_data(s3, a.eval, stag, names, dev, log)
    log(f"[ceil] fit {a.fit}: {Fi['S']:,} segments, {Fi['N']:,} assistant turns, {Fi['seed'].numel():,} scored tokens; eval {a.eval}: {Ev['S']:,}, {Ev['N']:,}, {Ev['seed'].numel():,} ({time.time() - t00:.0f}s)")
    res = {"seed": a.seed, "fit": a.fit, "eval": a.eval, "experts": len(names), "k": a.k, "specs": Ev["specs"], "kinds": [k for k, _ in C.KINDS],
           "counts": {"segments": int(Ev["S"]), "assistant_turns": int(Ev["N"]), "scored_tokens": int(Ev["seed"].numel())}}

    # groups of the report: set x kind x (first assistant turn of the document, later turns)
    later = (Ev["t_doc_ord"] > 0).astype(np.int64)[Ev["turn"]]
    grp_np = (Ev["spec"][Ev["t_seg"]][Ev["turn"]] * 8 + Ev["kind"][Ev["t_seg"]][Ev["turn"]] * 2 + later)
    grp = torch.as_tensor(grp_np, device=dev)
    n_grp = len(Ev["specs"]) * 8
    res["group_tokens"] = np.bincount(grp_np, minlength=n_grp).tolist()
    rows = {}

    def put(name: str, lpmix, extra: dict = None):
        s = torch.zeros(n_grp, dtype=torch.float64, device=dev).index_add_(0, grp, -lpmix.double())
        rows[name] = dict({"loss": float(-lpmix.double().mean()), "group_loss_sums": s.tolist()}, **(extra or {}))
        log(f"[ceil] {name}: {rows[name]['loss']:.4f} ({rows[name]['loss'] - rows['seed']['loss']:+.4f})" if "seed" in rows else f"[ceil] {name}: {rows[name]['loss']:.4f}")
    put("seed", Ev["seed"])
    # what the experts are alone
    sm = unit_sums(Ev["X"], Ev["seg_of"], Ev["S"])
    ss = torch.zeros(Ev["S"], dtype=torch.float64, device=dev).index_add_(0, Ev["seg_of"], Ev["seed"].double())
    nt = torch.as_tensor(Ev["n"], device=dev).double()
    tm = unit_sums(Ev["X"], Ev["turn_of"], Ev["N"])
    ts = torch.zeros(Ev["N"], dtype=torch.float64, device=dev).index_add_(0, Ev["turn_of"], Ev["seed"].double())
    T = float(nt.sum())
    live = nt > 0
    best_tok = Ev["X"].max(dim=0).values.float()
    res["experts_alone"] = {"mean_of_all": float(-sm.sum() / T / sm.shape[0]), "best_single_overall": float(-(sm.sum(1) / T).max()),
                            "best_per_segment_hindsight": float(-sm.max(0).values.sum() / T),
                            "segments_where_an_expert_beats_the_seed": float((sm.max(0).values > ss)[live].double().mean()),
                            "turns_where_an_expert_beats_the_seed": float((tm.max(0).values > ts).double().mean()),
                            "tokens_where_the_best_of_128_beats_the_seed": float((best_tok > Ev["seed"].float()).double().mean()),
                            "tokens_where_the_seed_is_within_0.1_nat_of_certain": float((Ev["seed"].float() > -0.1).double().mean())}
    log(f"[ceil] experts alone: {res['experts_alone']}")
    put("token oracle over the seed and all 128", torch.maximum(best_tok, Ev["seed"].float()))
    del best_tok

    def hind(D, per_turn: bool, pair: bool = False):
        u, U = (D["turn_of"], D["N"]) if per_turn else (D["seg_of"], D["S"])
        sums = pair_sums(D["seed"], D["X"], u, U) if pair else unit_sums(D["X"], u, U)
        return sums.topk(a.k, dim=0).indices.t().contiguous()

    def table(D, name: str):
        """What a router is trained on, without the caches: per assistant turn the summed log-probability of the seed and every expert,
        and every expert's summed gain beside the seed. With --first_k: the first K scored tokens of every turn count --first_w times
        (the tool-or-answer decision; PIMIX.md section 18), the turn's token count too."""
        tn = D["tn"]
        if a.first_k > 0 and a.first_w != 1.0:
            t_off = torch.as_tensor(np.asarray(D["t_off"][:-1]), device=dev)
            rank = torch.arange(D["seed"].shape[0], device=dev) - t_off[D["turn_of"]]
            wt = torch.where(rank < a.first_k, a.first_w, 1.0).float()
            Xw = _Weighted(D["X"], wt)
            lp = unit_sums(Xw, D["turn_of"], D["N"]).t().float().cpu().numpy()
            sd = torch.zeros(D["N"], dtype=torch.float64, device=dev).index_add_(0, D["turn_of"], (D["seed"].double() * wt.double())).float().cpu().numpy()
            pr = pair_sums_w(D["seed"], D["X"], D["turn_of"], D["N"], wt).t().float().cpu().numpy()
            tn = tn + (a.first_w - 1.0) * np.minimum(a.first_k, tn)
        else:
            lp = unit_sums(D["X"], D["turn_of"], D["N"]).t().float().cpu().numpy()
            sd = torch.zeros(D["N"], dtype=torch.float64, device=dev).index_add_(0, D["turn_of"], D["seed"].double()).float().cpu().numpy()
            pr = pair_sums(D["seed"], D["X"], D["turn_of"], D["N"]).t().float().cpu().numpy()
        f = W / f"table_{a.label}_{name}.npz"
        np.savez(f, turn_lp=np.concatenate([sd[:, None], lp], axis=1), turn_pair=pr, tn=tn, pair_w=PAIR_W, specs=np.asarray(D["specs"]), experts=np.asarray(names),
                 **{k: D[k] for k in ("seg_start", "seg_len", "off", "kind", "spec", "seg_user", "t_off", "t_seg", "t_ord", "t_doc_ord", "t_first", "seg_t0")})
        store.put_new(s3, f, f"mix/table/{a.label}_{name}.npz")
        log(f"[ceil] table {name}: {D['N']:,} turns ({f.stat().st_size / 1e6:.0f} MB)")

    def systems(tag: str, ch_e, ch_f, per_turn: bool, lw_e=None, bayes: bool = True):
        """Every weighting of one choice. ``ch_e`` / ``ch_f`` (U, k) on the eval / fit sets."""
        ue, uf = (Ev["turn_of"], Fi["turn_of"]) if per_turn else (Ev["seg_of"], Fi["seg_of"])
        Ue = Ev["N"] if per_turn else Ev["S"]
        G = gather(Ev["seed"], Ev["X"], ch_e, ue)
        Gf = gather(Fi["seed"], Fi["X"], ch_f, uf)
        if lw_e is not None:
            put(f"{tag} | router", torch.logsumexp(G + lw_e[ue].t(), dim=0), {"mean_seed_weight": float(lw_e[:, 0].exp().mean())})
        fl = {w: float(-mix_fixed(Gf, w).double().mean()) for w in GRID}
        wb = min(fl, key=fl.get)
        put(f"{tag} | fixed", mix_fixed(G, wb), {"seed_weight": wb, "fit_losses": fl})
        m, lw = mix_em(G, ue, Ue)
        put(f"{tag} | em", m, {"mean_seed_weight": float(lw[:, 0].exp().mean())})
        if bayes and not per_turn:
            b = c2.build(G.cpu().numpy(), np.zeros((Ev["S"], G.shape[0]), dtype=np.float32), Ev["off"], dev)["bayes"]
            put(f"{tag} | bayes", b)
            del b
        tk = G.max(dim=0).values
        put(f"{tag} | token", tk, {"tokens_where_an_expert_is_the_best": float((G[1:].max(0).values > G[0]).double().mean())})
        del G, Gf

    if a.tables:
        table(Fi, "fit")
        table(Ev, "eval")
    if a.tables_only:
        log(f"[ceil] tables stored in {time.time() - t00:.0f}s")
        return 0
    feats = {}
    for nm in ("read256", "read_user", "read_turn"):
        feats[nm] = (lambda ids, D=Fi, nm=nm: tfidf_feat(D["tokens_t"], idf, D[nm][0][ids], D[nm][1][ids]),
                     lambda ids, D=Ev, nm=nm: tfidf_feat(D["tokens_t"], idf, D[nm][0][ids], D[nm][1][ids]))
    res["read_lengths"] = {nm: {"mean_tokens": float(Ev[nm][1].mean()), "median": float(np.median(Ev[nm][1]))} for nm in feats}
    res["diversity"] = {}
    for tag, nm, per_turn in (("tfidf256", "read256", False), ("tfidf_user", "read_user", False), ("tfidf_turn", "read_turn", True)):
        log(f"[ceil] router {tag} ({time.time() - t00:.0f}s)")
        off_f = Fi["t_off"] if per_turn else Fi["off"]
        net = train_tfidf(feats[nm][0], Fi["seed"], Fi["X"], off_f, a.k, epochs=(a.passes, a.passes), log=log)
        ch_f, _ = route(net, feats[nm][0], Fi["N"] if per_turn else Fi["S"], a.k)
        ch_e, lw_e = route(net, feats[nm][1], Ev["N"] if per_turn else Ev["S"], a.k)
        res["diversity"][tag] = diversity(ch_e, (Ev["tn"] if per_turn else Ev["n"]).astype(np.float64))
        log(f"[ceil] {tag}: {res['diversity'][tag]}")
        systems(tag, ch_e, ch_f, per_turn, lw_e)
        torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "read": nm, "k": a.k}, W / f"tfidf_{tag}.pt")
        s3.upload_file(W / f"tfidf_{tag}.pt", f"mix/ceil/{a.label}_router_{tag}.pt")
        np.savez(W / f"choice_{tag}.npz", choice=ch_e.cpu().numpy(), logw=lw_e.cpu().numpy(), choice_fit=ch_f.cpu().numpy())
        s3.upload_file(W / f"choice_{tag}.npz", f"mix/ceil/{a.label}_choice_{tag}.npz")
        del net
    fm = unit_sums(Fi["X"], Fi["seg_of"], Fi["S"]).sum(1)
    fixed = fm.topk(a.k).indices
    res["fixed3"] = [names[int(i)] for i in fixed]
    systems("fixed3", fixed[None].expand(Ev["S"], -1).contiguous(), fixed[None].expand(Fi["S"], -1).contiguous(), False)
    he, hf = hind(Ev, False), hind(Fi, False)
    res["diversity"]["hind_seg"] = diversity(he, Ev["n"].astype(np.float64))
    systems("hind_seg", he, hf, False)
    he, hf = hind(Ev, True), hind(Fi, True)
    res["diversity"]["hind_turn"] = diversity(he, Ev["tn"].astype(np.float64))
    systems("hind_turn", he, hf, True)
    if a.tree:                                                                   # the tree as a router: the expert of the segment's cluster, beside the seed (two bodies)
        res["tree"] = {}
        ar_e, ar_f = torch.arange(Ev["seed"].numel(), device=dev), torch.arange(Fi["seed"].numel(), device=dev)
        for lab in ("vertex", "vertex_user", "vertex_req"):
            pe = torch.as_tensor(C.tree_pick(s3, rs, a.eval.split(","), names, a.swap, lab), device=dev)[Ev["seg_of"]]
            pf = torch.as_tensor(C.tree_pick(s3, rs, a.fit.split(","), names, a.swap, lab), device=dev)[Fi["seg_of"]]
            G = torch.stack([Ev["seed"].float(), torch.where(pe >= 0, Ev["X"][pe.clamp(min=0), ar_e].float(), Ev["seed"].float())])
            Gf = torch.stack([Fi["seed"].float(), torch.where(pf >= 0, Fi["X"][pf.clamp(min=0), ar_f].float(), Fi["seed"].float())])
            fl = {w: float(-mix_fixed(Gf, w).double().mean()) for w in GRID}
            wb = min(fl, key=fl.get)
            hit = torch.zeros(n_grp, dtype=torch.float64, device=dev).index_add_(0, grp, (pe >= 0).double())
            res["tree"][lab] = {"share_of_tokens_with_a_pick_in_the_pool": float((pe >= 0).double().mean()), "group_tokens_with_a_pick": hit.tolist(),
                                "experts_picked": int(torch.unique(pe[pe >= 0]).numel())}
            put(f"tree:{lab} | fixed", mix_fixed(G, wb), {"seed_weight": wb, "fit_losses": fl})
            put(f"tree:{lab} | em", mix_em(G, Ev["seg_of"], Ev["S"])[0])
            put(f"tree:{lab} | token", G.max(dim=0).values)
            del G, Gf
    for tag, per_turn in (("pair_seg", False), ("pair_turn", True)):
        he, hf = hind(Ev, per_turn, True), hind(Fi, per_turn, True)
        res["diversity"][tag] = diversity(he, (Ev["tn"] if per_turn else Ev["n"]).astype(np.float64))
        systems(tag, he, hf, per_turn)
    res["rows"] = rows
    res["seconds"] = time.time() - t00
    f = W / f"ceil_{a.label}.json"
    f.write_text(json.dumps(res))
    for suffix in ("", "_r2", "_r3", "_r4", "_r5", "_r6"):
        if store.put_new(s3, f, f"mix/ceil/{a.label}{suffix}.json"):
            break
    log(f"[ceil] done in {time.time() - t00:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
