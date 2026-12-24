"""Router designs side by side (PIMIX.md, the design comparison): which three experts to page in beside the seed.

    python -m pi_harness.mix.rzoo --label r --seed parent --read 256 --fit research:ROUTER-chat,research:ROUTER-general \
        --eval research:TARGET-dev,research:GENERAL-dev,research:AA-dev                      # the research library
    python -m pi_harness.mix.rzoo --label g --seed pi-seed-x1-g/step_261556 [--swap ...] [--mrouter g]     # pi text

Every design gives each segment three experts and log-weights for the four bodies; all are trained on the same fit sets (two half
routers, so that every fit segment is routed by a router that never saw it) and compared on the same eval segments.
WHAT A ROUTER MAY READ. Research sets (``--read 256``): the first 256 tokens of the segment (the research's convention; the mixture runs
after them). pi sets (``--read 0``): the text from the first user turn to the first token the assistant writes: the request, never the
system prompt, never the answer.
  tfidf       hashed tf-idf of the read, one hidden layer (the research's small router; the baseline)
  probe       a two-layer network on the SEED's own final hidden state at the end of the read (mean of the last 64 states and the
              last one). The seed runs anyway: no extra body, no attention.                                   (my design, f)
  attn64, attn256   ATTENTION over the seed's final hidden states of the trailing 64 / 256 tokens of the read (4 heads, 4 learned
              queries), then a two-layer network. At the first choice no expert is paged in yet, so only the seed's states exist; the
              paged-in bodies' states would join at a later choice (not built).                              (the design asked for, d)
  knn         no training: the 64 fit segments whose seed state at the end of the read is nearest (cosine); their average of "how much
              each expert adds beside the seed" ranks the experts                                             (e)
  tree        the existing cluster tree's own label of the segment, as its first expert; the other two are tfidf's best. Research
              sets: the tree's rule on the WHOLE segment (it has read the text it routes: hindsight). pi sets: also the vote on the
              request alone.                                                                                  (b)
  mamba       the Mamba router (research: ``rb-m66-nest-all`` and its fold routers, read only; pi: ``mix/mrouter.py``)   (c)
  hindsight   the three experts that add most on the segment: the bound for any choice
tfidf, probe and attn* are trained by ONE recipe (``rung1_law.train_router``'s: a soft pass over all models, then a pass over the seed
and its top three, the loss is the mixture's on the tokens that follow the read), so they differ in what they read only.
Rows per design: its own weights; one fixed seed weight; the best fixed weights per segment (hindsight); the per-token oracle; how
often its three hold the expert that adds most. -> ``mix/rzoo/<label>.json`` and ``mix/rzoo/<label>/<design>.npz`` (for ``mix/comb.py
--choice file:<label>/<design>``: the recurrent combiner on that choice)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np

from . import ceil as Z
from . import common as C


def read_states(model, D: dict, end: np.ndarray, start: np.ndarray, n: int, dev, batch_tokens: int = 1 << 14):
    """The seed's final hidden states of the trailing ``n`` tokens of every segment's read: (S, n, d) float16 on the CPU, right-aligned,
    and (S, n) bool: which are real (inside [start, end) of the segment). The seed reads the segment from its first token, cold."""
    import torch
    S = D["seg_start"].size
    ln = np.maximum(end - D["seg_start"], 1)
    out, ok = None, np.zeros((S, n), dtype=bool)
    order = np.argsort(-ln, kind="stable")
    i = 0
    with torch.no_grad():
        while i < S:
            L = -(-int(ln[order[i]]) // 64) * 64
            idx = order[i:i + max(1, batch_tokens // L)]
            i += idx.size
            batch = np.zeros((idx.size, L), dtype=np.int64)
            for r, s in enumerate(idx):
                batch[r, :ln[s]] = D["tokens"][D["seg_start"][s]:D["seg_start"][s] + ln[s]]
            x = torch.from_numpy(batch).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(dev).startswith("cuda")):
                h = model(x, tokens_cpu=batch).hidden.float()
            if out is None:
                out = torch.zeros((S, n, h.shape[-1]), dtype=torch.float16)
            for r, s in enumerate(idx):
                e = int(ln[s])
                a = max(0, e - n, int(start[s] - D["seg_start"][s]))
                if e > a:
                    out[s, n - (e - a):] = h[r, a:e].half().cpu()
                    ok[s, n - (e - a):] = True
    return out, torch.from_numpy(ok)


def pooled_reads(model, D: dict, dev, cap: int = 2048, batch_tokens: int = 1 << 15):
    """(S, d) the mean of the FROZEN shared embedding over the read's tokens, and (S, d) the mean of the seed's final hidden state over
    them (the seed reads the segment from its first token, cold, at most ``cap`` tokens before the read's end). float32 on the CPU."""
    import torch
    emb = next(m for m in model.modules() if isinstance(m, torch.nn.Embedding))
    S = D["seg_start"].size
    st, a0, e0 = D["seg_start"], D["r_start"], D["r_end"]
    b0 = np.maximum(st, e0 - cap)
    ln = np.maximum(e0 - b0, 1)
    E = H = None
    order = np.argsort(-ln, kind="stable")
    i = 0
    with torch.no_grad():
        while i < S:
            L = -(-int(ln[order[i]]) // 64) * 64
            idx = order[i:i + max(1, batch_tokens // L)]
            i += idx.size
            batch = np.zeros((idx.size, L), dtype=np.int64)
            w = np.zeros((idx.size, L), dtype=np.float32)
            for r, s in enumerate(idx):
                batch[r, :ln[s]] = D["tokens"][b0[s]:b0[s] + ln[s]]
                lo = max(0, int(a0[s] - b0[s]))
                w[r, lo:ln[s]] = 1.0
                if w[r].sum() == 0:
                    w[r, ln[s] - 1] = 1.0
            x = torch.from_numpy(batch).to(dev)
            wt = torch.from_numpy(w).to(dev)
            wt = wt / wt.sum(1, keepdim=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(dev).startswith("cuda")):
                h = model(x, tokens_cpu=batch).hidden.float()
            e = emb(x).float()
            if E is None:
                E, H = torch.zeros((S, e.shape[-1])), torch.zeros((S, h.shape[-1]))
            ii = torch.as_tensor(idx)
            E[ii] = (e * wt[..., None]).sum(1).cpu()
            H[ii] = (h * wt[..., None]).sum(1).cpu()
    return E, H


def train_perexp(F, pos, units, steps: int = 800, hidden: int = 32, per_side: int = 64, lr: float = 2e-3, rs: int = 0):
    """François's per-expert router: ONE small MLP per expert, trained alone (batched here only for speed: no weight is shared), on
    the pooled features ``F`` (S, d) of the fit segments in ``units``; label 1 = a positive segment of that expert (``pos`` (N, S)
    bool), 0 = a segment drawn at random from the rest; each step 50% / 50%. Returns (params, alive (N,) bool: experts with >= 8
    positives in the units; the others never get a score)."""
    import torch
    g = torch.Generator(device=F.device).manual_seed(rs)
    N, d = pos.shape[0], F.shape[1]
    U = torch.as_tensor(units, device=F.device)
    P = pos & U[None]
    alive = P.sum(1) >= 8
    W1 = (torch.randn(N, d, hidden, device=F.device, generator=g) / math.sqrt(d)).requires_grad_()
    b1 = torch.zeros(N, 1, hidden, device=F.device, requires_grad=True)
    W2 = (torch.randn(N, hidden, 1, device=F.device, generator=g) / math.sqrt(hidden)).requires_grad_()
    b2 = torch.zeros(N, 1, 1, device=F.device, requires_grad=True)
    opt = torch.optim.AdamW([W1, b1, W2, b2], lr=lr, weight_decay=1e-4)
    Pf, Nf = P.float() + 1e-12 * (~alive)[:, None], ((~pos) & U[None]).float()
    y = torch.cat([torch.ones(N, per_side, device=F.device), torch.zeros(N, per_side, device=F.device)], 1)
    for _ in range(steps):
        ip = torch.multinomial(Pf, per_side, replacement=True, generator=g)
        ineg = torch.multinomial(Nf, per_side, replacement=True, generator=g)
        x = F[torch.cat([ip, ineg], 1)]                                       # (N, 2B, d)
        z = (torch.nn.functional.gelu(torch.baddbmm(b1, x, W1)) @ W2 + b2).squeeze(-1)
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none").mean(1) * alive.float()).sum() / alive.float().sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return (W1.detach(), b1.detach(), W2.detach(), b2.detach()), alive


def perexp_scores(params, F, batch: int = 4096):
    """(S, N) every expert's MLP score of every segment."""
    import torch
    W1, b1, W2, b2 = params
    out = []
    with torch.no_grad():
        for a in range(0, F.shape[0], batch):
            x = F[a:a + batch][None].expand(W1.shape[0], -1, -1)
            out.append((torch.nn.functional.gelu(torch.baddbmm(b1, x, W1)) @ W2 + b2).squeeze(-1).t())
    return torch.cat(out)


def nets(kind: str, d_in: int, n_out: int, hidden: int = 512):
    import torch
    import torch.nn as nn

    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = nn.LayerNorm(2 * d_in)
            self.f = nn.Sequential(nn.Linear(2 * d_in, hidden), nn.GELU(), nn.Linear(hidden, n_out))
            nn.init.zeros_(self.f[2].weight)
            nn.init.zeros_(self.f[2].bias)

        def forward(self, h, ok):                                 # h (b, n, d), ok (b, n)
            w = ok[:, -64:, None].float()
            mean = (h[:, -64:] * w).sum(1) / w.sum(1).clamp(min=1.0)
            return self.f(self.ln(torch.cat([mean, h[:, -1]], dim=-1)))

    class Attn(nn.Module):
        def __init__(self, d: int = 256, heads: int = 4, queries: int = 4):
            super().__init__()
            self.proj = nn.Linear(d_in, d)
            self.pos = nn.Parameter(torch.zeros(256, d))            # by distance from the end of the read
            self.q = nn.Parameter(torch.randn(queries, d) * 0.02)
            self.att = nn.MultiheadAttention(d, heads, batch_first=True)
            self.ln = nn.LayerNorm(queries * d)
            self.f = nn.Sequential(nn.Linear(queries * d, hidden), nn.GELU(), nn.Linear(hidden, n_out))
            nn.init.zeros_(self.f[2].weight)
            nn.init.zeros_(self.f[2].bias)

        def forward(self, h, ok):
            b, n, _ = h.shape
            e = self.proj(h) + self.pos[-n:]
            dead = ~ok.any(dim=1)
            mask = ~ok
            mask[dead, -1] = False                                  # a read with no real token: look at the (zero) last one
            y, _ = self.att(self.q[None].expand(b, -1, -1), e, e, key_padding_mask=mask, need_weights=False)
            return self.f(self.ln(y.reshape(b, -1)))
    return Probe() if kind == "probe" else Attn()


def train_state_router(net, H, OK, n: int, seed, X, off, lo, k: int, units, epochs=(12, 12), lr: float = 1e-3, batch: int = 512, rs: int = 0):
    """The recipe of ``ceil.train_tfidf`` for a network that reads the seed's states ``H`` (S, n_max, d) of the read (the last ``n``).
    ``lo`` (S,): the first token of every unit that counts (the tokens after the read)."""
    import torch
    from soma_bptt.grow.rung1_law import topk_logw
    torch.manual_seed(rs)
    dev = X.device
    n_tok = off[1:] - lo
    live = np.flatnonzero((n_tok > 0) & units)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(rs)
    lo_t, n_t = torch.as_tensor(lo, device=dev), torch.as_tensor(n_tok, device=dev)
    for phase, n_ep in enumerate(epochs):
        for ep in range(n_ep):
            for _ in range(0, live.size, batch):
                ids = np.sort(live[rng.integers(0, live.size, size=min(batch, live.size))])
                it = torch.as_tensor(ids, device=dev)
                lens = n_t[it]
                rep = torch.repeat_interleave(torch.arange(ids.size, device=dev), lens)
                tok = lo_t[it][rep] + (torch.arange(int(lens.sum()), device=dev) - (torch.cumsum(lens, 0) - lens)[rep])
                z = net(H[ids][:, -n:].to(dev).float(), OK[ids][:, -n:].to(dev))
                logw = torch.log_softmax(z, dim=1) if phase == 0 else topk_logw(z, k)
                lp = torch.cat([seed[tok][None].float(), X[:, tok].float()])
                loss = -torch.logsumexp(lp.t() + logw[rep], dim=1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
    return net.eval()


def train_hard(net, feat, label, units, weight: np.ndarray, epochs: int, batch: int = 512, lr: float = 1e-3, rs: int = 0):
    """A router as a CLASSIFIER (2026-11-30, the Mamba router's conditions): the label of a segment is the expert with the lowest mean
    loss on the tokens that follow the read (the seed is always a member: not a class; the network's first output is not trained);
    segments are drawn with probability ``weight`` (tool sessions repeated). ``feat(ids)`` -> the network's inputs (a tuple)."""
    import torch
    torch.manual_seed(rs)
    live = np.flatnonzero(units & (weight > 0))
    p = weight[live] / weight[live].sum()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(rs)
    for _ in range(epochs * max(1, live.size // batch)):
        ids = np.sort(rng.choice(live, size=min(batch, live.size), p=p))
        z = net(*feat(ids))
        loss = torch.nn.functional.cross_entropy(z[:, 1:].float(), label[torch.as_tensor(ids, device=label.device)])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


def route_states(net, H, OK, n: int, k: int, dev, batch: int = 1024):
    import torch
    ch, lw = [], []
    with torch.no_grad():
        for a in range(0, H.shape[0], batch):
            z = net(H[a:a + batch][:, -n:].to(dev).float(), OK[a:a + batch][:, -n:].to(dev))
            top = z[:, 1:].topk(k, dim=1)
            ch.append(top.indices)
            lw.append(torch.log_softmax(torch.cat([z[:, :1], top.values], dim=1), dim=1))
    return torch.cat(ch), torch.cat(lw)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--fit", default="v3:PI-router,v6:PI-router")
    ap.add_argument("--eval", default="v3:PI-dev,v6:PI-dev")
    ap.add_argument("--read", type=int, default=0)
    ap.add_argument("--swap", default="")
    ap.add_argument("--mrouter", default="", help="pi sets: name stem of the Mamba routers of mix/mrouter.py (head pair)")
    ap.add_argument("--rgrid", default="v3Lk3")
    ap.add_argument("--designs", default="tfidf,probe,attn64,attn256,knn,tree,mamba,hindsight")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--passes", type=int, default=12)
    ap.add_argument("--knn", type=int, default=64)
    ap.add_argument("--hard", type=int, default=0, help="1 = tfidf and probe are trained as classifiers on the hard label (the expert with the lowest mean loss after the read), "
                                                        "as the Mamba router's head amin; their weights are then one fixed seed weight, the experts equal")
    ap.add_argument("--tool_share", type=float, default=0.0, help="with --hard: tool-session segments are drawn until they are this share of the draws")
    a = ap.parse_args(argv)
    import torch
    from pi_harness import store
    from pi_harness.train.post import pull_parent
    from soma_bptt.grow import evalcache as ec
    from soma_bptt.grow.mamba_router import fold_draw as rfold
    s3, rs = store.mine(), store.research()
    W = C.work()
    dev = "cuda"
    log = lambda s: print(s, flush=True)                                          # noqa: E731
    stag = C.seed_tag(a.seed)
    research = a.fit.startswith("research:")
    names = C.scored_experts(s3, rs, (a.fit + "," + a.eval).split(","), False, a.swap)
    k, t00 = a.k, time.time()
    Fi, Ev = Z.load_data(s3, a.fit, stag, names, dev, log), Z.load_data(s3, a.eval, stag, names, dev, log)
    designs = [x for x in a.designs.split(",") if x]
    ip = W / "idf.pt"
    if not ip.exists():
        rs.download_file("grow/lib0/idf.pt", ip)
    obj = torch.load(ip, map_location="cpu")
    idf = (obj["idf"] if isinstance(obj, dict) else obj).float().to(dev)
    for D in (Fi, Ev):                                              # the read of every segment, and the tokens that follow it
        st, ln = D["seg_start"], D["seg_len"]
        if a.read > 0:
            D["r_start"], D["r_end"] = st, st + np.minimum(ln, a.read)
            place = D["pos"] - np.repeat(st, D["n"])
            D["count"] = place >= a.read
        else:
            first = np.where(D["seg_t0"][1:] > D["seg_t0"][:-1], D["t_first"][np.minimum(D["seg_t0"][:-1], D["N"] - 1)], st + ln)
            D["r_start"], D["r_end"] = D["seg_user"], np.maximum(first, D["seg_user"] + 1)
            D["count"] = np.ones(D["pos"].size, dtype=bool)
        c = np.concatenate([[0], np.cumsum(D["count"])])
        D["lo"] = D["off"][1:] - (c[D["off"][1:]] - c[D["off"][:-1]])       # the counted tokens are the END of every segment's tokens
        D["count_t"] = torch.as_tensor(D["count"], device=dev)
        s_ = D["seed"].float()                                      # how much every expert adds beside the seed, on the tokens that count
        out = torch.zeros((D["X"].shape[0], D["S"]), dtype=torch.float64, device=dev)
        for r0 in range(0, D["X"].shape[0], 16):
            g = torch.logaddexp(s_[None] + math.log(Z.PAIR_W), D["X"][r0:r0 + 16].float() + math.log(1 - Z.PAIR_W)) - s_[None]
            out[r0:r0 + 16].index_add_(1, D["seg_of"], (g * D["count_t"][None]).double())
        D["pair"] = out
    fold = rfold(Fi["S"]) if not research else np.concatenate([rfold(int((Fi["spec"] == i).sum())) for i in range(len(Fi["specs"]))])
    folds = ((0.0, 0.5), (0.5, 1.0))
    res = {"label": a.label, "seed": a.seed, "fit": a.fit, "eval": a.eval, "read": a.read, "swap": a.swap, "k": k, "experts": len(names), "designs": {},
           "counts": {"fit_segments": int(Fi["S"]), "eval_segments": int(Ev["S"]), "eval_tokens_after_the_read": int(Ev["count"].sum()), "eval_tokens": int(Ev["count"].size)}}
    ar_e = torch.arange(Ev["seed"].numel(), device=dev)
    seed_e = Ev["seed"].float()
    cnt = Ev["count_t"]
    spec_tok = torch.as_tensor(Ev["spec"][Ev["seg_of"].cpu().numpy()], device=dev)
    best_e = Ev["pair"].argmax(dim=0)

    def losses(m) -> dict:
        full = torch.where(cnt, m, seed_e)
        out = {"all": float(-full.double().mean()), "after": float(-m[cnt].double().mean())}
        for i, sp in enumerate(Ev["specs"]):
            mk = spec_tok == i
            out[sp] = float(-full[mk].double().mean())
            if a.read > 0 and sp.endswith(":AA-dev"):
                from soma_bptt.grow import aa_target
                arr = np.zeros(Ev["spec_len"][i], dtype=np.float32)
                arr[Ev["spec_pos"][i]] = full[mk].float().cpu().numpy()
                out["aa_index"] = float(aa_target.index_loss(Ev["dirs"][i], arr)["index_weighted"]["loss_tasks"])
        return out
    res["seed"] = losses(seed_e)
    log(f"[rzoo] seed alone: {res['seed']} ({time.time() - t00:.0f}s)")

    def seed_w(ch_f, lw_f=None) -> float:
        G = Z.gather(Fi["seed"], Fi["X"], ch_f, Fi["seg_of"])
        fl = {}
        for w in Z.GRID:
            m = Z.mix_fixed(G, w)
            fl[w] = float(-m[Fi["count_t"]].double().mean())
        return min(fl, key=fl.get)

    def finish(name: str, ch_f, lw_f, ch_e, lw_e, extra: dict = None, own: bool = True) -> None:
        G = Z.gather(Ev["seed"], Ev["X"], ch_e, Ev["seg_of"])
        w = seed_w(ch_f)
        row = {"one_fixed_seed_weight": dict(losses(Z.mix_fixed(G, w)), seed_weight=w), "best_fixed_weights_per_segment": losses(Z.mix_em(G, Ev["seg_of"], Ev["S"])[0]),
               "per_token_oracle": losses(G.max(dim=0).values), "diversity": Z.diversity(ch_e, Ev["n"].astype(np.float64)),
               "top3_hold_the_expert_that_adds_most": float(((ch_e == best_e[:, None]).any(dim=1).double() * torch.as_tensor(Ev["n"], device=dev)).sum() / max(1, int(Ev["n"].sum())))}
        if own:
            row["own_weights"] = dict(losses(torch.logsumexp(G + lw_e[Ev["seg_of"]].t(), dim=0)), mean_seed_weight=float(lw_e[:, 0].exp().mean()))
        else:                                                       # a design without scores for the seed: the fixed seed weight, the experts equal
            lw_f, lw_e = (torch.tensor([math.log(w)] + [math.log((1 - w) / k)] * k, device=dev)[None].expand(c.shape[0], -1).contiguous() for c in (ch_f, ch_e))
        res["designs"][name] = dict(row, **(extra or {}))
        f = W / "rzoo" / f"{name}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, choice_fit=ch_f.cpu().numpy(), choice_eval=ch_e.cpu().numpy(), lw_fit=lw_f.float().cpu().numpy(), lw_eval=lw_e.float().cpu().numpy())
        store.put_new(s3, f, f"mix/rzoo/{a.label}/{name}.npz")
        log(f"[rzoo] {name}: " + ", ".join(f"{kk} {vv['all'] - res['seed']['all']:+.4f}" for kk, vv in row.items() if isinstance(vv, dict) and "all" in vv)
            + f"; top 3 hold the best adder {row['top3_hold_the_expert_that_adds_most']:.3f}; {row['diversity']['distinct_sets_of_three']} sets ({time.time() - t00:.0f}s)")

    # tfidf (needed by tree too)
    ff = lambda ids: Z.tfidf_feat(Fi["tokens_t"], idf, Fi["r_start"][ids], np.maximum(Fi["r_end"][ids] - Fi["r_start"][ids], 1).clip(max=1024))     # noqa: E731
    fe = lambda ids: Z.tfidf_feat(Ev["tokens_t"], idf, Ev["r_start"][ids], np.maximum(Ev["r_end"][ids] - Ev["r_start"][ids], 1).clip(max=1024))     # noqa: E731

    hard_lab = hard_w = None
    if a.hard:
        sums = torch.zeros((Fi["X"].shape[0], Fi["S"]), dtype=torch.float64, device=dev)
        for r0 in range(0, Fi["X"].shape[0], 16):
            sums[r0:r0 + 16].index_add_(1, Fi["seg_of"], (Fi["X"][r0:r0 + 16].float() * Fi["count_t"][None]).double())
        hard_lab = sums.argmax(dim=0)
        del sums
        n_cnt = Fi["off"][1:] - Fi["lo"]
        tool = (Fi["kind"] == [x for x, _ in C.KINDS].index("pi tool sessions")) & (n_cnt > 0)
        hard_w = (n_cnt > 0).astype(np.float64)
        if a.tool_share > 0 and tool.any():
            hard_w[tool] = a.tool_share / (1 - a.tool_share) * (hard_w.sum() - tool.sum()) / tool.sum()
        res["hard"] = {"tool_segments": int(tool.sum()), "segments": int((n_cnt > 0).sum()), "tool_draw_weight": float(hard_w[tool].max()) if tool.any() else 0.0, "tool_share": a.tool_share}
        log(f"[rzoo] hard labels: {res['hard']}")

    def tfidf_train(units):
        """``ceil.train_tfidf`` on the tokens that follow the read."""
        if a.hard:
            F_ = ff(np.arange(2)).shape[1]
            net = torch.nn.Sequential(torch.nn.Linear(F_, 512), torch.nn.GELU(), torch.nn.Linear(512, 1 + len(names))).to(dev)
            return train_hard(net, lambda ids: (ff(ids),), hard_lab, units, hard_w, 2 * a.passes)
        return Z.train_tfidf(ff, Fi["seed"], Fi["X"], Fi["off"], k, epochs=(a.passes, a.passes), log=lambda s: None, units=units, lo=Fi["lo"], batch=bsz)
    mean_tok = float(np.maximum(Fi["off"][1:] - Fi["lo"], 0).mean())
    bsz = int(max(32, min(512, 400_000 // max(1.0, mean_tok))))     # units per step: a step holds about 400k tokens x (1 + N) models
    log(f"[rzoo] {mean_tok:.0f} counted tokens per fit segment: {bsz} segments per training step")
    tf_scores = None
    if "tfidf" in designs or "tree" in designs:
        ch_f = torch.zeros((Fi["S"], k), dtype=torch.long, device=dev)
        lw_f = torch.zeros((Fi["S"], 1 + k), device=dev)
        zf_all = torch.zeros((Fi["S"], 1 + len(names)), device=dev)
        for lo_, hi_ in folds:
            inn = (fold >= lo_) & (fold < hi_)
            net = tfidf_train(inn)
            c, l = Z.route(net, ff, Fi["S"], k)
            other = torch.as_tensor(~inn, device=dev)
            ch_f[other], lw_f[other] = c[other], l[other]
            with torch.no_grad():
                zf_all[other] = torch.cat([net(ff(np.arange(i, min(Fi["S"], i + 2048)))) for i in range(0, Fi["S"], 2048)])[other]
        net = tfidf_train(np.ones(Fi["S"], dtype=bool))
        ch_e, lw_e = Z.route(net, fe, Ev["S"], k)
        with torch.no_grad():
            ze_all = torch.cat([net(fe(np.arange(i, min(Ev["S"], i + 2048)))) for i in range(0, Ev["S"], 2048)])
        tf_scores = (zf_all, ze_all)
        if "tfidf" in designs:
            finish("tfidf", ch_f, lw_f, ch_e, lw_e, own=not a.hard, extra={"weights": int(sum(p.numel() for p in net.parameters())), "reads": "hashed tf-idf of the read (16,384 buckets)"})
    # the seed's states of the read
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    log(f"[rzoo] GPU memory in use before the seed's states: {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    if any(d in designs for d in ("probe", "attn64", "attn256", "knn")):
        pull_parent(rs)
        if a.seed == "parent":
            model = ec.load_model(str(C.PARENT_DIR), device=dev)[0]
        else:
            d = W / "runs" / a.seed
            if not (d / "master.pt").exists():
                s3.download_dir(a.seed, d)
            model = ec.load_model(str(d), str(C.PARENT_DIR), dev)[0]
        nmax = 256 if Fi["S"] < 60_000 else 64                     # (S, n, 1,024) values in memory: 256 states per segment only when the segments are few
        Hf, OKf = read_states(model, Fi, Fi["r_end"], Fi["r_start"], nmax, dev)
        He, OKe = read_states(model, Ev, Ev["r_end"], Ev["r_start"], nmax, dev)
        del model
        torch.cuda.empty_cache()
        log(f"[rzoo] the seed's states of the read: fit {tuple(Hf.shape)}, eval {tuple(He.shape)} ({time.time() - t00:.0f}s)")
        def fit_state(name: str, n: int, units):
            net = nets("probe" if name == "probe" else "attn", Hf.shape[-1], 1 + len(names)).to(dev)
            if a.hard:
                return train_hard(net, lambda ids: (Hf[ids][:, -n:].to(dev).float(), OKf[ids][:, -n:].to(dev)), hard_lab, units, hard_w, 2 * a.passes)
            return train_state_router(net, Hf, OKf, n, Fi["seed"], Fi["X"], Fi["off"], Fi["lo"], k, units, (a.passes, a.passes), batch=bsz)

        for name, n in (("probe", 64), ("attn64", 64), ("attn256", 256)):
            if name not in designs or n > nmax:
                continue
            ch_f = torch.zeros((Fi["S"], k), dtype=torch.long, device=dev)
            lw_f = torch.zeros((Fi["S"], 1 + k), device=dev)
            for lo_, hi_ in folds:
                inn = (fold >= lo_) & (fold < hi_)
                net = fit_state(name, n, inn)
                c, l = route_states(net, Hf, OKf, n, k, dev)
                other = torch.as_tensor(~inn, device=dev)
                ch_f[other], lw_f[other] = c[other], l[other]
            net = fit_state(name, n, np.ones(Fi["S"], dtype=bool))
            ch_e, lw_e = route_states(net, He, OKe, n, k, dev)
            finish(name, ch_f, lw_f, ch_e, lw_e, own=not a.hard, extra={"weights": int(sum(p.numel() for p in net.parameters())),
                                                  "reads": f"the seed's final hidden states of the trailing {n} tokens of the read ({n} x {Hf.shape[-1]} values, kept as a rolling window)"})
            torch.save({kk: v.cpu() for kk, v in net.state_dict().items()}, W / "rzoo" / f"{name}.pt")
            store.put_new(s3, W / "rzoo" / f"{name}.pt", f"mix/rzoo/{a.label}/{name}.pt")
        if "knn" in designs:
            def key(H, OK):
                w = OK[:, -64:, None].float()
                v = torch.cat([(H[:, -64:].float() * w).sum(1) / w.sum(1).clamp(min=1.0), H[:, -1].float()], dim=-1).to(dev)
                return torch.nn.functional.normalize(v, dim=-1)
            kf, ke = key(Hf, OKf), key(He, OKe)
            gain = (Fi["pair"] / torch.as_tensor(np.maximum(Fi["off"][1:] - Fi["lo"], 1), device=dev)[None]).t().float()     # (S_fit, N) mean gain per counted token
            has = torch.as_tensor((Fi["off"][1:] - Fi["lo"]) > 0, device=dev)
            fold_t = torch.as_tensor(fold < 0.5, device=dev)

            def knn(q, same_fold=None):
                out = []
                for i in range(0, q.shape[0], 2048):
                    sim = q[i:i + 2048] @ kf.t()
                    sim[:, ~has] = -2.0
                    if same_fold is not None:                       # a fit segment's neighbours come from the other half
                        sim[same_fold[i:i + 2048][:, None] == fold_t[None, :]] = -2.0
                    nb = sim.topk(a.knn, dim=1).indices
                    out.append(gain[nb].mean(dim=1).topk(k, dim=1).indices)
                return torch.cat(out)
            finish("knn", knn(kf, fold_t), None, knn(ke), None, {"weights": 0, "reads": f"the seed's state at the end of the read; {int(has.sum()):,} stored keys of {kf.shape[1]} numbers and their gain vectors"}, own=False)
    if "tree" in designs:
        def pick(D, specs, lab):
            if research:                                            # the research's own labels: the tree's rule on the whole segment
                plan_v = {str(v): i for i, (v, _s, _t) in enumerate(rs.read_json("scoreplan/long_r3q_score.json"))}
                out = []
                for i, sp in enumerate(specs):
                    f = W / "rtree" / f"{sp.split(':')[1]}.npz"
                    if not f.exists():
                        f.parent.mkdir(parents=True, exist_ok=True)
                        rs.download_file(f"grow/ctree7/target_assign_{sp.split(':')[1]}.npz", f)
                    z = np.load(f, allow_pickle=False)
                    order = [str(x) for x in z["order"]]
                    lut = np.asarray([plan_v.get(".".join(v.split(".")[:2]), -1) for v in order], dtype=np.int64)
                    a_st = z["seg_start"].astype(np.int64)
                    segs = np.flatnonzero(D["spec"] == i)
                    st = D["seg_start"][segs] - (D["seg_start"][segs[0]] - int(a_st[0]))
                    j = np.clip(np.searchsorted(a_st, st, side="right") - 1, 0, a_st.size - 1)
                    out.append(np.where(z["ok"][j] if "ok" in z.files else True, lut[z["vertex"][j].astype(np.int64)], -1))
                return np.concatenate(out)
            return C.tree_pick(s3, rs, specs, names, a.swap, lab)
        for lab in (("vertex",) if research else ("vertex", "vertex_user", "vertex_req")):
            def with_tree(D, specs, z_all):
                p = torch.as_tensor(pick(D, specs, lab), device=dev)
                z = z_all[:, 1:].clone()
                z[torch.arange(z.shape[0], device=dev)[p >= 0], p[p >= 0]] = float("inf")       # the tree's expert first, then the tf-idf router's best
                top = z.topk(k, dim=1).indices
                return top, float(((p >= 0).double() * torch.as_tensor(D["n"], device=dev)).sum() / max(1, int(D["n"].sum())))
            (cf, _), (ce, share) = with_tree(Fi, a.fit.split(","), tf_scores[0]), with_tree(Ev, a.eval.split(","), tf_scores[1])
            finish("tree" if lab == "vertex" else f"tree_{lab[7:]}", cf, None, ce, None,
                   {"weights": 0, "share_of_tokens_with_a_tree_pick_in_the_pool": share, "reads": {"vertex": "the WHOLE segment (hindsight: it has read the text it routes)",
                                                                                                  "vertex_user": "the whole segment without its system prompt (hindsight)", "vertex_req": "the request alone"}[lab]}, own=False)
    if "perexp" in designs:                                          # François 2026-12-02: one tiny MLP per expert (PIMIX.md section 18)
        pull_parent(rs)
        d_ = W / "runs" / a.seed
        if not (d_ / "master.pt").exists():
            s3.download_dir(a.seed, d_)
        model = ec.load_model(str(d_), str(C.PARENT_DIR), dev)[0]
        feats = {}
        for D in (Fi, Ev):                                          # the score tables wait on the CPU while the seed reads (VRAM at 600+ classes)
            D["X"] = D["X"].cpu()
        torch.cuda.empty_cache()
        for nm_, D in (("fit", Fi), ("eval", Ev)):
            E_, H_ = pooled_reads(model, D, dev)
            feats[nm_] = {"emb": E_, "hid": H_}
        del model
        torch.cuda.empty_cache()
        for D in (Fi, Ev):
            D["X"] = D["X"].to(dev)
        log(f"[rzoo] pooled reads: emb {tuple(feats['fit']['emb'].shape)}, hid {tuple(feats['fit']['hid'].shape)} ({time.time() - t00:.0f}s)")
        n_cnt = np.maximum(Fi["off"][1:] - Fi["lo"], 0)
        dsum = torch.zeros((Fi["X"].shape[0], Fi["S"]), dtype=torch.float64, device=dev)       # sum over the counted tokens of (expert - seed) log-prob
        for r0 in range(0, Fi["X"].shape[0], 16):
            dsum[r0:r0 + 16].index_add_(1, Fi["seg_of"], ((Fi["X"][r0:r0 + 16].float() - Fi["seed"].float()[None]) * Fi["count_t"][None]).double())
        has_cnt = torch.as_tensor(n_cnt > 0, device=dev)
        labels = {"beats": (dsum > 0) & has_cnt[None]}
        parts, no_tree = [], []
        for i_, sp in enumerate(a.fit.split(",")):                  # a fit set the tree never labelled: no cluster positives there
            try:
                parts.append(C.tree_pick(s3, rs, [sp], names, a.swap, "vertex"))
            except Exception:  # noqa: BLE001
                parts.append(np.full(int((Fi["spec"] == i_).sum()), -1, dtype=np.int64)); no_tree.append(sp)
        tp = torch.as_tensor(np.concatenate(parts), device=dev)
        res.setdefault("perexp", {})["fit_sets_without_tree_labels"] = no_tree
        labels["cluster"] = (tp[None, :] == torch.arange(len(names), device=dev)[:, None]) & has_cnt[None]
        del dsum
        def group(n):                                               # Friday's report reads alive experts and picks by group (PIMIX 18)
            return ("fleet_pi" if "fleet-pi-" in n else "fleet_f3" if "fleet-r1-" in n else "fleet_other" if "fleet-" in n
                    else "pool_pi" if n.startswith("seed_pi-") else "pool_research")
        grp = np.asarray([group(n) for n in names])
        res["perexp"]["positives_per_expert"] = {lb: {"median": float(v.sum(1).float().median()), "experts_with_8_or_more": int((v.sum(1) >= 8).sum()),
                                                      "alive_by_group": {str(g): [int(((v.sum(1) >= 8).cpu().numpy() & (grp == g)).sum()), int((grp == g).sum())] for g in sorted(set(grp))}}
                                                 for lb, v in labels.items()}
        log(f"[rzoo] perexp positives (alive of all, by group): {json.dumps(res['perexp']['positives_per_expert'])}")
        for lb in [lb for lb, v in labels.items() if int((v.sum(1) >= 8).sum()) == 0]:      # no expert has a label (cluster on reading-(b) sets): skip, say so
            res["perexp"].setdefault("skipped_labels", []).append(lb)
            del labels[lb]
        for inp in ("emb", "hid"):
            Ff, Fe = feats["fit"][inp].to(dev), feats["eval"][inp].to(dev)
            mu, sd = Ff.mean(0, keepdim=True), Ff.std(0, keepdim=True).clamp(min=1e-6)
            Ff, Fe = (Ff - mu) / sd, (Fe - mu) / sd
            for lb, pos in labels.items():
                zf_ = torch.full((Fi["S"], len(names)), -1e9, device=dev)
                for lo_, hi_ in folds:
                    inn = (fold >= lo_) & (fold < hi_)
                    prm, alive = train_perexp(Ff, pos, inn)
                    other = torch.as_tensor(~inn, device=dev)
                    zf_[other] = torch.where(alive[None], perexp_scores(prm, Ff[other]), torch.full_like(zf_[other], -1e9))
                prm, alive = train_perexp(Ff, pos, np.ones(Fi["S"], dtype=bool))
                ze_ = torch.where(alive[None], perexp_scores(prm, Fe), torch.full((Ev["S"], len(names)), -1e9, device=dev))
                n_w = int(prm[0].shape[1] * prm[0].shape[2] + prm[0].shape[2] + prm[2].shape[1] + 1)
                del prm
                zf_, ze_, alive = zf_.cpu(), ze_.cpu(), alive.cpu()        # the calibration on the CPU (segments x 600+ experts, VRAM)
                # calibration across independently trained MLPs: raw logits, and each expert's logit standardised by its own mean / sd
                # over the fit segments (computed from the MLP's own fit scores; a new expert brings its own two numbers)
                al = alive[None].expand_as(zf_)
                m_ = torch.where(al, zf_, torch.nan).nanmean(0, keepdim=True).nan_to_num(0.0)
                s_ = ((torch.where(al, zf_, torch.nan) - m_) ** 2).nanmean(0, keepdim=True).nan_to_num(1.0).sqrt().clamp(min=1e-3)
                # rank: each expert's score mapped to its percentile among its own fit scores (a new expert brings its sorted fit scores)
                srt = torch.sort(torch.where(al, zf_, torch.full_like(zf_, float("nan"))).nan_to_num(-1e9), dim=0).values
                nf = int(al[:, 0].numel())

                def pct(z):
                    r = torch.stack([torch.searchsorted(srt[:, j].contiguous(), z[:, j].contiguous()) for j in range(z.shape[1])], 1).float() / nf
                    return torch.where(alive[None].expand_as(z), r, torch.full_like(r, -1.0))
                variants = (("raw", (zf_, ze_)), ("z", ((zf_ - m_) / s_ + (~al) * -1e9, (ze_ - m_) / s_ + (~alive[None]).expand_as(ze_) * -1e9)), ("rank", (pct(zf_), pct(ze_))))
                for norm, (cf_, ce_) in variants:
                    finish(f"perexp_{lb}_{inp}_{norm}", cf_.topk(k, dim=1).indices.to(dev), None, ce_.topk(k, dim=1).indices.to(dev), None,
                           {"weights_per_expert": n_w, "experts_alive": int(alive.sum()), "reads": f"mean of the {'frozen embedding' if inp == 'emb' else 'seed final hidden state'} over the read",
                            "label": {"beats": "segment where the expert's summed log-prob beats the seed's (score tables)", "cluster": "segment the cluster tree gives the expert's cluster (vertex rule)"}[lb],
                            "normalised": {"raw": "raw logits", "z": "per-expert z-score over its fit scores", "rank": "per-expert percentile among its fit scores"}[norm]}, own=False)
        del feats
        torch.cuda.empty_cache()
    if "mamba" in designs:
        if research:
            g = rs.read_json(f"router/grid/{a.rgrid}/m66_n128.json")

            def lg(rname, sp, D, i):
                f = W / "rlogits" / rname / f"{sp.split(':')[1]}.npz"
                if not f.exists():
                    f.parent.mkdir(parents=True, exist_ok=True)
                    rs.download_file(f"router/{rname}/logits_{sp.split(':')[1]}.npz", f)
                with np.load(f) as z:
                    return z[f"logits_n{len(names)}"][:, [int(x) for x in z["reads"]].index(a.read)].astype(np.float32)
            zf = np.concatenate([np.where((rfold(int((Fi["spec"] == i).sum())) < 0.5)[:, None], lg(g["fold_b"], sp, Fi, i), lg(g["fold_a"], sp, Fi, i)) for i, sp in enumerate(Fi["specs"])])
            ze = np.concatenate([lg(g["router"], sp, Ev, i) for i, sp in enumerate(Ev["specs"])])
            zf, ze = torch.as_tensor(zf, device=dev), torch.as_tensor(ze, device=dev)
            tf_, te_ = zf[:, 1:].topk(k, dim=1), ze[:, 1:].topk(k, dim=1)
            finish("mamba", tf_.indices, torch.log_softmax(torch.cat([zf[:, :1], tf_.values], 1), 1), te_.indices, torch.log_softmax(torch.cat([ze[:, :1], te_.values], 1), 1),
                   {"weights": 82_000_000, "reads": "an expert-shaped body reads the first 256 tokens (one extra body pass over the read)", "router": g["router"]})
        elif a.mrouter:
            from pi_harness.mix.mrouter import heads_for

            def logits(nm, which):
                f = W / "mrouter" / nm / f"logits_{which}.npz"
                if not f.exists():
                    f.parent.mkdir(parents=True, exist_ok=True)
                    s3.client.download_file(s3.bucket, s3.key(f"mix/mrouter/{nm}/logits_{which}.npz"), str(f))
                return torch.as_tensor(np.load(f)["logits"].astype(np.float32))              # on the CPU: four heads x 600+ classes per turn (VRAM)
            za, zb, ze = logits(f"{a.mrouter}-a", "fit"), logits(f"{a.mrouter}-b", "fit"), logits(f"{a.mrouter}-full", "eval")
            if za.shape[0] > Fi["N"]:                               # routers fitted on more sets whose first sets are --fit: their turns come first
                log(f"[rzoo] the Mamba routers scored {za.shape[0]:,} fit turns; the first {Fi['N']:,} are --fit's")
                za, zb = za[:Fi["N"]], zb[:Fi["N"]]
            assert za.shape[0] == Fi["N"] and ze.shape[0] == Ev["N"], (za.shape, Fi["N"], ze.shape, Ev["N"])
            zf = torch.where(torch.as_tensor(fold[Fi["t_seg"]] < 0.5)[:, None], zb, za)
            del za, zb

            def first(D, z):
                out = torch.zeros((D["S"], z.shape[1]))
                has_ = D["seg_t0"][1:] > D["seg_t0"][:-1]
                out[torch.as_tensor(np.flatnonzero(has_))] = z[torch.as_tensor(D["seg_t0"][:-1][has_])]
                return out
            zf, ze = first(Fi, zf).to(dev), first(Ev, ze).to(dev)
            o = 0
            for hname, c in heads_for(len(names)):
                xf, xe = (zf[:, o + 1:o + c], ze[:, o + 1:o + c]) if hname == "nll_seed" else (zf[:, o:o + c], ze[:, o:o + c])
                tf_, te_ = xf.topk(k, dim=1), xe.topk(k, dim=1)
                if hname == "nll_seed":
                    finish(f"mamba_{hname}", tf_.indices, torch.log_softmax(torch.cat([zf[:, o:o + 1], tf_.values], 1), 1), te_.indices, torch.log_softmax(torch.cat([ze[:, o:o + 1], te_.values], 1), 1),
                           {"weights": 72_600_000, "reads": "an expert-shaped body reads the request (one extra body pass)"})
                else:
                    finish(f"mamba_{hname}", tf_.indices, None, te_.indices, None, {"weights": 72_600_000, "reads": "an expert-shaped body reads the request (one extra body pass)"}, own=False)
                o += c
    if "hindsight" in designs:
        finish("hindsight", Fi["pair"].topk(k, dim=0).indices.t().contiguous(), None, Ev["pair"].topk(k, dim=0).indices.t().contiguous(), None, {"weights": 0, "reads": "the answer (a bound, not a router)"}, own=False)
    res["seconds"] = time.time() - t00
    f = W / f"rzoo_{a.label}.json"
    f.write_text(json.dumps(res))
    for suffix in ("", "_r2", "_r3", "_r4", "_r5"):
        if store.put_new(s3, f, f"mix/rzoo/{a.label}{suffix}.json"):
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
