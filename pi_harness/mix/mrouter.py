"""A Mamba router on pi text (PIMIX.md, part B step 5): an expert-shaped body with a class head at the end of what it has read.

    python -m pi_harness.mix.mrouter --name g-full --seed pi-seed-x1-g/step_261556 --label g [--keep 0:0.5]

The research's router (``soma_bptt/grow/mamba_router.py``, François's spec) with two changes that pi text forces:
  1. THE READ STARTS AFTER THE SYSTEM PROMPT. The body reads a segment from its first user turn. The head is applied at the last token
     before every assistant turn (the newline of ``<|im_start|>assistant``): the router has read the request, and for a later turn the
     earlier turns and tool results, never the answer it routes.
  2. THREE HEADS ON ONE BODY, because the seed is far ahead of every expert on pi text and a soft label over "seed + 128" is the seed
     alone on 99 segments in 100:
       nll_seed  the research's label: softmax of the mean log-probability of the seed and the 128 experts on the tokens that follow
       nll       the same over the 128 experts only (the seed is always a member here, so it needs no score)
       pair      softmax of how much each expert ADDS to the seed on the tokens that follow (the mixture 0.9 seed + 0.1 expert against
                 the seed alone, ``ceil.pair_sums``): the label for "which three bodies help beside the seed"
     Each head is a deviation that is scored on its own (``mix/comb.py``); nothing is chosen on PI-dev.
The body starts from the pi seed's 11 blocks (72.6M weights train, the shared embedding/output layer is frozen); head 3 x (1,024 x 129).
``--keep lo:hi`` trains on the segments whose fixed draw is in [lo, hi): two half routers give every fit segment scores from a router
that never saw it (the combiner is trained on those). Scores of every assistant turn: ``mix/mrouter/<name>/logits_{fit,eval}.npz``."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

from . import common as C

def heads_for(n: int, label_mode="legacy", slots=3) -> tuple:
    """The heads of a router for ``n`` experts: (name, classes). ``amin`` (2026-11-30, François's router spec): the hard label, the
    expert with the lowest mean loss on the tokens that follow (the seed is always a member, so it is not a class)."""
    if label_mode == "replacement_gain":
        return tuple((f"replacement_gain_{i}", n) for i in range(slots))
    return (("nll_seed", n + 1), ("nll", n), ("pair", n), ("amin", n))


HEADS = heads_for(128)
R_MAX = 8                       # at most this many reads of a segment in training (the first turns)
MAX_MODEL_WEIGHTS = 81_000_000


def router_weight_count(model, heads) -> tuple[int, int, int]:
    """Count router weights under the owner's 81M rule (shared tied embed/LM head excluded).

    Returns (non_head_total, saved_body_plus_heads, n_head).
    """
    seen: set[int] = set()
    non_head_model = 0
    saved_body = 0
    for name, p in model.named_parameters():
        if name.startswith(("embed.", "head.")):
            continue
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        non_head_model += p.numel()
        if not name.startswith(("bank.", "router.")):
            saved_body += p.numel()
    n_head = sum(p.numel() for p in heads.parameters())
    return non_head_model + n_head, saved_body + n_head, n_head


def check_router_weight_budget(model, heads, limit: int = MAX_MODEL_WEIGHTS) -> tuple[int, int, int]:
    """Enforce the strict 81M weight cap (shared tied embed/LM head excluded; no alternate cap)."""
    non_head_total, saved_total, n_head = router_weight_count(model, heads)
    if non_head_total > limit:
        raise ValueError(
            f"router exceeds {limit:,} weight limit (shared tied head excluded): "
            f"non_head_total={non_head_total:,} (saved_body+heads={saved_total:,}, heads={n_head:,})"
        )
    return non_head_total, saved_total, n_head


def _note(W, obj: dict):
    f = W / f"started_{obj['name']}.json"
    f.write_text(json.dumps(obj))
    return f


def fold_draw(n: int) -> np.ndarray:
    return np.random.default_rng(1).random(int(n))


def document_draw(seg_doc):
    docs, inverse = np.unique(seg_doc, return_inverse=True)
    return fold_draw(len(docs))[inverse]


def document_split(seg_doc, eligible, keep=(0., 1.), val_fraction=0.1):
    """Partition document ids first, then select their eligible segments."""
    u = document_draw(seg_doc)
    lo, hi = keep
    if (lo, hi) == (0., 1.):
        hi = 1. - val_fraction
    train = np.flatnonzero(eligible & (u >= lo) & (u < hi))
    val = np.flatnonzero(eligible & ~((u >= lo) & (u < hi)))
    if not len(train) or not len(val):
        raise ValueError('require non-empty disjoint training and validation documents')
    return train, val


def rest_means(tb: dict):
    """Per turn, over the turn and every later turn of its segment: (mean log-probability (N, 129), mean pair gain (N, 128), tokens (N,))."""
    seg, tn = tb["t_seg"], tb["tn"].astype(np.float64)

    def rest(x):
        c = np.cumsum(x[::-1].astype(np.float64), axis=0)[::-1]                 # suffix sums over all turns
        last = tb["seg_t0"][1:][seg]                                             # the first turn of the next segment
        after = np.concatenate([c, np.zeros((1,) + c.shape[1:])])[last]
        return c - after
    n = rest(tn)
    return (rest(tb["turn_lp"]) / n[:, None]).astype(np.float32), (rest(tb["turn_pair"]) / n[:, None]).astype(np.float32), n


def starts(tb: dict, segs: np.ndarray) -> np.ndarray:
    """Where the router starts to read a segment: its first user turn, or the segment's start when the assistant writes before that
    (a later piece of a long document)."""
    if "carry_start" in tb:                                  # MIX_CARRY (lever A): a later piece is read from its document's first read on
        return tb["carry_start"][segs]
    f = tb["t_first"][tb["seg_t0"][segs]]
    return np.where(tb["seg_user"][segs] < f, tb["seg_user"][segs], tb["seg_start"][segs])


def read_batch(model, heads, tokens, tb, segs, dev, r_max: int, bf16: bool = True):
    """Scores (n_reads, C) of the reads of ``segs`` (at most ``r_max`` per segment) and the turns they belong to."""
    import torch
    from soma_bptt.grow.library import ranges_index
    t0, t1 = tb["seg_t0"][segs], np.minimum(tb["seg_t0"][segs + 1], tb["seg_t0"][segs] + r_max)
    st = starts(tb, segs)
    last = tb["t_first"][t1 - 1]                                                # the first token of the last turn read
    ln = last - st                                                              # the run ends right before it
    L = -(-int(ln.max()) // 256) * 256                                           # the padded lengths of batches_of: few tensor shapes (a new shape per batch ran at 2 s a batch)
    batch = np.zeros((segs.size, L), dtype=np.int64)
    row = np.repeat(np.arange(segs.size), ln)
    col = np.arange(int(ln.sum())) - np.repeat(np.cumsum(ln) - ln, ln)
    batch[row, col] = np.asarray(tokens)[ranges_index(st, ln)]
    x = torch.from_numpy(batch).to(dev)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16 and torch.device(dev).type == "cuda"):
        h = model(x, tokens_cpu=batch).hidden
    turns = ranges_index(t0, t1 - t0)
    rrow = np.repeat(np.arange(segs.size), t1 - t0)
    rcol = tb["t_first"][turns] - 1 - st[rrow]
    assert (rcol >= 0).all() and (rcol < ln[rrow]).all()
    g = h[torch.as_tensor(rrow, device=h.device), torch.as_tensor(rcol, device=h.device)].float()
    return heads(g), turns


def batches_of(tb: dict, segs: np.ndarray, batch_tokens: int, r_max: int, rng=None) -> list:
    """Batches of segments of similar read length (the padded length in steps of 256, so few tensor shapes)."""
    t1 = np.minimum(tb["seg_t0"][segs + 1], tb["seg_t0"][segs] + r_max)
    ln = tb["t_first"][t1 - 1] - starts(tb, segs)
    T = -(-ln // 256) * 256
    out = []
    for t in np.unique(T):
        sg = segs[T == t]
        if rng is not None:
            sg = rng.permutation(sg)
        n = max(1, min(256, batch_tokens // int(t)))
        out += [sg[i:i + n] for i in range(0, sg.size, n)]
    if rng is not None:
        out = [out[i] for i in rng.permutation(len(out))]
    return out


def loss_of(z, tm_lp, tm_pair, tau: float, tau_pair: float):
    import torch
    tot, o = 0.0, 0
    hard = torch.nn.functional.one_hot(tm_lp[:, 1:].argmax(-1), tm_pair.shape[1]).float()
    tgts = (torch.softmax(tm_lp / tau, -1), torch.softmax(tm_lp[:, 1:] / tau, -1), torch.softmax(tm_pair / tau_pair, -1), hard)
    for (name, c), tgt in zip(heads_for(tm_pair.shape[1]), tgts):
        tot = tot - (tgt * torch.log_softmax(z[:, o:o + c], dim=-1)).sum(-1).mean()
        o += c
    return tot / len(tgts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", required=True, help="the pi seed the body starts from: <run>/step_<n>")
    ap.add_argument("--label", required=True, help="the tables of mix/ceil.py: mix/table/<label>_{fit,eval}.npz")
    ap.add_argument("--fit", default="v3:PI-router,v6:PI-router")
    ap.add_argument("--eval", default="v3:PI-dev,v6:PI-dev")
    ap.add_argument("--keep", default="0:1")
    ap.add_argument("--label_mode", choices=("legacy", "replacement_gain"), default="legacy")
    ap.add_argument("--label_cache", default="", help="raw cache NPZ for fit, with optional {which} placeholder")
    ap.add_argument("--slots", type=int, default=3)
    ap.add_argument("--reroute_every", type=int, default=0)
    ap.add_argument("--cadence", choices=("once", "turn"), default="turn")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--min_delta", type=float, default=1e-4)
    ap.add_argument("--val_fraction", type=float, default=0.1)
    ap.add_argument("--allow_caps", action="store_true")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--tau_pair", type=float, default=0.01)
    ap.add_argument("--batch_tokens", type=int, default=16384)
    ap.add_argument("--accum", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--min_scored", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="train on at most this many segments (a smoke run)")
    ap.add_argument("--tool_share", type=float, default=0.0, help="repeat the tool-session segments of the fit sets in every pass until their reads are this share of all reads "
                                                                  "(0 = as they come: about 3%% of the tokens). 2026-11-30: the router must learn to send tool sessions to the tool experts")
    ap.add_argument("--from_router", default="", help="no training: load mix/mrouter/<this>/router.pt and only write its scores of every assistant turn of --fit/--eval "
                                                     "(the same router on other tables; PIMIX.md section 16, the clean-fit GRU)")
    a = ap.parse_args(argv)
    from pi_harness.train.stopping import Plateau, require_training_text
    require_training_text(a.fit)
    if a.limit and not a.allow_caps:
        raise ValueError("--limit requires --allow_caps")
    import torch
    from pi_harness import store
    from pi_harness.train.post import pull_parent
    from soma_bptt.grow import evalcache as ec
    from soma_bptt.grow import mamba_router as mr
    s3, rs = store.mine(), store.research()
    W = C.work()
    dev = "cuda"
    log = lambda s: print(s, flush=True)                                          # noqa: E731
    pull_parent(rs)

    def load(which: str, specs: str):
        f = W / f"table_{a.label}_{which}.npz"
        if not f.exists():
            s3.client.download_file(s3.bucket, s3.key(f"mix/table/{a.label}_{which}.npz"), str(f))
        with np.load(f) as z:
            tb = {k: z[k] for k in z.files}
        sets = [C.load_set(s3, sp) for sp in specs.split(",")]
        assert [str(x) for x in tb["specs"]] == [S["spec"] for S in sets]
        tokens = np.concatenate([np.asarray(S["tokens"]) for S in sets])
        ndoc = np.cumsum([0] + [len(S["doc_start"]) for S in sets])
        tb["seg_doc"] = np.concatenate([np.asarray(S["seg_doc"]) + b for S, b in zip(sets, ndoc)])
        assert np.array_equal(tb["seg_start"], np.concatenate([S["seg_start"] + b for S, b in zip(sets, np.cumsum([0] + [int(S["tokens"].shape[0]) for S in sets])[:-1])]))
        if os.environ.get("MIX_CARRY", "") == "1" or a.reroute_every or a.label_mode == "replacement_gain":           # carried state (scoring only): every piece's read starts where its document's first piece's read starts
            nd = np.cumsum([0] + [int(S["doc_start"].size) for S in sets])[:-1]
            sdoc = np.concatenate([np.asarray(S["seg_doc"]) + b for S, b in zip(sets, nd)])
            first = np.full(int(sdoc.max()) + 1, -1, np.int64)
            for i in range(sdoc.size - 1, -1, -1):
                first[sdoc[i]] = i
            assert sdoc.size == tb["seg_start"].size
            allg = np.arange(sdoc.size)
            f_ = tb["t_first"][np.minimum(tb["seg_t0"][allg], tb["t_first"].size - 1)]
            s0 = np.where(tb["seg_user"][allg] < f_, tb["seg_user"][allg], tb["seg_start"][allg])
            tb["carry_start"] = s0[first[sdoc]]
        tb["t_is_start"] = np.concatenate([C.turns_of(S)["t_is_start"] for S in sets])
        tb["pos"] = np.concatenate([S["pos"] + b for S, b in zip(sets, np.cumsum([0] + [len(S["tokens"]) for S in sets]))])
        if a.reroute_every or a.label_mode == "replacement_gain":
            from .windows import apply_windows
            tb = apply_windows(tb, tb["pos"], a.reroute_every, a.cadence)
        return tb, tokens
    fit, ftok = load("fit", a.fit)
    ev, etok = load("eval", a.eval)
    d = W / "runs" / a.seed
    if not (d / "master.pt").exists():
        s3.download_dir(a.seed, d)
    model, cfg, _ = ec.load_model(str(d), str(C.PARENT_DIR), dev)
    if os.environ.get("MIX_CARRY", "") == "1":
        assert a.from_router, "MIX_CARRY is for scoring a trained router only"
        model.cfg.route_every = 1 << 30
    if a.reroute_every or a.label_mode == "replacement_gain":
        model.cfg.route_every = 0
    n_train = mr.freeze_like_an_expert(model)
    NE = int(fit["turn_pair"].shape[1])
    HEADS = heads_for(NE, a.label_mode, a.slots)
    C_all = sum(c for _, c in HEADS)
    heads = mr.make_head(cfg.d_model, C_all).to(dev)
    non_head_total, saved_total, n_head = check_router_weight_budget(model, heads)
    log(
        f"[mrouter] {a.name}: body {n_train / 1e6:.2f}M train, heads {n_head / 1e6:.3f}M, "
        f"saved {saved_total / 1e6:.3f}M, non-head total {non_head_total / 1e6:.3f}M (<= 81.000M)"
    )
    if a.from_router:
        rf = W / "mrouter_src" / a.from_router / "router.pt"
        rf.parent.mkdir(parents=True, exist_ok=True)
        if not rf.exists():
            s3.client.download_file(s3.bucket, s3.key(f"mix/mrouter/{a.from_router}/router.pt"), str(rf))
        ck = torch.load(rf, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict({k: v.float() for k, v in ck["body"].items()}, strict=False)
        assert not unexpected, unexpected
        heads.load_state_dict(ck["head"])
        a.epochs = 0
        log(f"[mrouter] {a.name}: the weights of {a.from_router}, no training")
    lo, hi = (float(x) for x in a.keep.split(":"))
    seg_n = np.diff(fit["off"])
    has = fit["seg_t0"][1:] > fit["seg_t0"][:-1]
    train_segs, val_segs = document_split(fit["seg_doc"], has & (seg_n >= a.min_scored), (lo, hi), a.val_fraction)
    val_all = val_segs
    val_segs = np.sort(np.random.default_rng(3).permutation(val_segs)[:3000])
    if a.limit:
        train_segs = train_segs[:a.limit]
    gain_labels = None
    raw_cache = None
    if a.label_mode == "replacement_gain" or a.reroute_every:
        from .gain import replacement_gain, window_statistics
        if not a.label_cache:
            raise ValueError('replacement_gain/periodic labels require --label_cache with hidden states or raw logits; log-probability tables cannot supply panel labels')
        with np.load(a.label_cache.format(which="fit")) as raw:
            raw_cache = dict(raw)
        if not np.array_equal(raw_cache['targets'], np.asarray(ftok)[fit['pos']]):
            raise ValueError('raw label cache targets/order do not match fit text')
        values = raw_cache.get('hidden', raw_cache.get('logits'))
        if values is not None and values.shape[1] != NE + 1:
            raise ValueError('raw label cache must contain seed then every library expert in table order')
    if a.label_mode == "replacement_gain":
        gain_labels = torch.as_tensor(replacement_gain(raw_cache, fit["t_off"], a.slots))
    else:
        if a.reroute_every:
            fit['turn_lp'], fit['turn_pair'] = window_statistics(raw_cache, fit['t_off'])
        f_lp, f_pair, _ = rest_means(fit)
        f_lp_t, f_pair_t = torch.as_tensor(f_lp), torch.as_tensor(f_pair)

    def objective(z, turns):
        if gain_labels is not None:
            return torch.nn.functional.cross_entropy(z.reshape(-1, NE), gain_labels[turns].to(dev).reshape(-1))
        return loss_of(z, f_lp_t[turns].to(dev), f_pair_t[turns].to(dev), a.tau, a.tau_pair)
    rng = np.random.default_rng(0)
    plan = []
    TOOL = [k for k, _ in C.KINDS].index("pi tool sessions")
    reads = lambda sg: np.minimum(fit["seg_t0"][sg + 1] - fit["seg_t0"][sg], R_MAX)          # noqa: E731
    tool_segs = train_segs[fit["kind"][train_segs] == TOOL]
    n_tool, n_all = int(reads(tool_segs).sum()), int(reads(train_segs).sum())
    rep = 1
    if a.tool_share > 0 and 0 < n_tool < n_all:
        rep = max(1, int(round(a.tool_share / (1 - a.tool_share) * (n_all - n_tool) / n_tool)))
    epoch_segs = np.concatenate([train_segs] + [tool_segs] * (rep - 1))
    tool_info = {"tool_segments": int(tool_segs.size), "tool_reads": n_tool, "all_reads": n_all, "repeat": rep, "tool_share_of_reads_after": rep * n_tool / max(1, n_all + (rep - 1) * n_tool),
                 "tool_scored_tokens": int(seg_n[tool_segs].sum()), "all_scored_tokens": int(seg_n[train_segs].sum())}
    log(f"[mrouter] tool sessions in the fit fold: {tool_info}")
    val_tool = np.sort(val_all[fit["kind"][val_all] == TOOL])
    for e in range(int(math.ceil(a.epochs)) if a.allow_caps else 1):
        b = batches_of(fit, epoch_segs, a.batch_tokens, R_MAX, rng)
        plan += b if not a.allow_caps or e + 1 <= a.epochs else b[:int(len(b) * (a.epochs - e))]
    updates = max(1, len(plan) // a.accum)
    body = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": body, "lr": a.lr}, {"params": list(heads.parameters()), "lr": a.lr_head}], weight_decay=0.01, betas=(0.9, 0.95))
    sched = lambda k: min(1.0, (k + 1) / 100) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, k / updates))))        # noqa: E731
    log(f"[mrouter] {train_segs.size:,} segments train (document fold {a.keep}), {val_segs.size:,} validation segments; stop on validation plateau, caps={a.allow_caps}")

    def validate() -> dict:
        model.eval(); heads.eval()
        tot, n, hit, hit_n = 0.0, 0, np.zeros(5), 0
        kk = min(3, NE)
        with torch.no_grad():
            for sg in batches_of(fit, val_segs, 4 * a.batch_tokens, R_MAX):
                z, turns = read_batch(model, heads, ftok, fit, sg, dev, R_MAX)
                tot += float(objective(z, turns)) * turns.size
                n += turns.size
                if gain_labels is not None:
                    continue
                bp = f_pair_t[turns].argmax(-1).to(dev)                             # the expert that adds the most
                bl = f_lp_t[turns][:, 1:].argmax(-1).to(dev)                        # the expert with the lowest loss on what follows (the label of amin)
                for i, o in enumerate((NE + 1, NE + 1 + NE, NE + 1 + 2 * NE)):
                    hit[i] += float((z[:, o:o + NE].topk(kk, -1).indices == bp[:, None]).any(-1).sum())
                za = z[:, NE + 1 + 2 * NE:NE + 1 + 3 * NE]
                hit[3] += float((za.topk(kk, -1).indices == bl[:, None]).any(-1).sum())
                hit[4] += float((za.argmax(-1) == bl).sum())
                hit_n += turns.size
            tl = {}
            if val_tool.size and gain_labels is None:                                                       # tool sessions alone: does the amin head name their best expert
                h3 = h1 = nt = 0
                for sg in batches_of(fit, val_tool[:1000], 4 * a.batch_tokens, R_MAX):
                    z, turns = read_batch(model, heads, ftok, fit, sg, dev, R_MAX)
                    bl = f_lp_t[turns][:, 1:].argmax(-1).to(dev)
                    za = z[:, NE + 1 + 2 * NE:NE + 1 + 3 * NE]
                    h3 += float((za.topk(kk, -1).indices == bl[:, None]).any(-1).sum()); h1 += float((za.argmax(-1) == bl).sum()); nt += turns.size
                tl = {"tool_turns": nt, "tool_top3_of_amin_holds_the_lowest_loss_expert": h3 / max(1, nt), "tool_top1_of_amin_is_the_lowest_loss_expert": h1 / max(1, nt)}
        model.train(); heads.train()
        if gain_labels is not None:
            return {"loss": tot / n, "label_mode": "replacement_gain"}
        return dict({"loss": tot / max(1, n), "top3_of_nll_holds_the_best_adder": hit[0] / max(1, hit_n), "top3_of_pair_holds_the_best_adder": hit[1] / max(1, hit_n),
                     "top3_of_amin_holds_the_best_adder": hit[2] / max(1, hit_n), "top3_of_amin_holds_the_lowest_loss_expert": hit[3] / max(1, hit_n),
                     "top1_of_amin_is_the_lowest_loss_expert": hit[4] / max(1, hit_n)}, **tl)
    hist, vals = [], []
    v = validate()
    vals.append(dict(v, update=0))
    log(f"[mrouter] update 0: validation {v}")
    t0, run, seen, tok = time.time(), 0.0, 0, 0
    opt.zero_grad(set_to_none=True)
    stopper = Plateau(a.patience, a.min_delta)
    stopper.observe(v["loss"])
    def snapshot():
        return ({k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith(("embed.", "head.", "bank.", "router."))},
                {k: v.detach().cpu().clone() for k, v in heads.state_dict().items()})
    best_state = snapshot()
    def training_batches():
        while True:
            yield from batches_of(fit, epoch_segs, a.batch_tokens, R_MAX, rng)
    stream = () if a.from_router else (plan[:updates * a.accum] if a.allow_caps else training_batches())
    for i, sg in enumerate(stream):
        z, turns = read_batch(model, heads, ftok, fit, sg, dev, R_MAX)
        l = objective(z, turns)
        if not torch.isfinite(l):
            raise FloatingPointError(f"non-finite loss at batch {i}")
        (l / a.accum).backward()
        run += float(l.detach())
        seen += 1
        tok += int(z.shape[0])
        if (i + 1) % a.accum:
            continue
        k = (i + 1) // a.accum
        for g, base in zip(opt.param_groups, (a.lr, a.lr_head)):
            g["lr"] = base * sched(k - 1)
        torch.nn.utils.clip_grad_norm_(body + list(heads.parameters()), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if k % 50 == 0 or k == updates:
            dt = time.time() - t0
            hist.append({"update": k, "loss": run / seen, "seconds": dt})
            log(f"[mrouter] update {k:,} train loss {run / seen:.4f}, {dt / 60:.1f} min")
            if k == 50:                                                     # a mark that this router is training (a plan's other rounds wait for it: one working first)
                try:
                    store.put_new(s3, _note(W, {"name": a.name, "update": k, "loss": run / seen, "validation_0": vals[0], "tool": tool_info}), f"mix/mrouter/{a.name}/started.json")
                except Exception:  # noqa: BLE001
                    pass
            run, seen = 0.0, 0
        if k % 400 == 0 or k % updates == 0:
            v = validate()
            vals.append(dict(v, update=k))
            log(f"[mrouter] update {k}: validation {v}")
            improved, done = stopper.observe(v["loss"])
            if improved:
                best_state = snapshot()
            if done:
                break
    model.load_state_dict(best_state[0], strict=False)
    heads.load_state_dict(best_state[1])
    model.eval(); heads.eval()
    out = W / "mrouter" / a.name
    out.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().half().cpu() for k, v in model.state_dict().items() if not k.startswith(("embed.", "head.", "bank.", "router."))}
    torch.save({"body": sd, "head": {k: v.detach().cpu() for k, v in heads.state_dict().items()}, "heads": HEADS, "reroute_every": a.reroute_every, "cadence": a.cadence, "label_mode": a.label_mode, "experts": list(fit["experts"])}, out / "router.pt")
    meta = {"name": a.name, "seed": a.seed, "label": a.label, "keep": a.keep, "epochs": a.epochs, "tau": a.tau, "tau_pair": a.tau_pair, "heads": HEADS, "r_max": R_MAX,
            "reroute_every": a.reroute_every, "cadence": a.cadence, "label_mode": a.label_mode, "patience": a.patience, "min_delta": a.min_delta, "best_validation_loss": stopper.best, "allow_caps": a.allow_caps,
            "train_documents": np.unique(fit["seg_doc"][train_segs]).tolist(), "validation_documents": np.unique(fit["seg_doc"][val_segs]).tolist(),
            "body_weights": n_train, "head_weights": n_head, "train_segments": int(train_segs.size), "tool": tool_info, "tool_share": a.tool_share, "history": hist, "validation": vals, "experts": [str(x) for x in fit["experts"]]}
    (out / "train.json").write_text(json.dumps(meta))
    s3.upload_file(out / "router.pt", f"mix/mrouter/{a.name}/router.pt")
    for which, tb, toks in (("fit", fit, ftok), ("eval", ev, etok)):
        N = tb["t_seg"].size
        z_all = np.zeros((N, C_all), dtype=np.float32)
        segs = np.flatnonzero(tb["seg_t0"][1:] > tb["seg_t0"][:-1])
        with torch.no_grad():
            for sg in batches_of(tb, segs, 4 * a.batch_tokens, 1 << 30):
                z, turns = read_batch(model, heads, toks, tb, sg, dev, 1 << 30)
                z_all[turns] = z.float().cpu().numpy()
        f = out / f"logits_{which}.npz"
        np.savez(f, logits=z_all.astype(np.float16), reroute_every=a.reroute_every, cadence=a.cadence, t_first=tb["t_first"], heads=np.asarray([h for h, _ in HEADS]), sizes=np.asarray([c for _, c in HEADS]), fold=document_draw(tb["seg_doc"]) if which == "fit" else np.zeros(0),
                 keep=np.asarray([lo, hi]))
        s3.upload_file(f, f"mix/mrouter/{a.name}/logits_{which}.npz")
        log(f"[mrouter] {which}: scores of {N:,} assistant turns stored")
    s3.upload_file(out / "train.json", f"mix/mrouter/{a.name}/train.json")                 # last: the router is there iff its record is
    log(f"[mrouter] {a.name} finished in {(time.time() - t0) / 60:.0f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
