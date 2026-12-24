"""Routing labels: balanced spherical k-means over hashed tf-idf of the token ids of each segment.

A routing label is a cluster id per segment computed from the segment's tokens alone, so it exists
before any model is trained and is identical at train and inference time (the c-BTM recipe: tf-idf
embedding, balanced k-means, nearest centroid at inference):

1. every *content* token id (``< 199,999``: ``<|endoftext|>``, ``<|endofprompt|>`` and the SOMA
   control tokens carry no content and are left out) is hashed into one of ``n_buckets`` buckets
   (multiplicative Fibonacci hash, pure integer arithmetic, so the same on every device);
2. a segment is its bag of bucket counts, built for a whole batch with one ``scatter_add_``;
3. tf-idf (tf = count / segment length, smooth idf fitted once on a sample of segments), L2-normalized;
4. spherical k-means (cosine similarity, greedy k-means++ seeding). The fit is *balanced*: each
   Lloyd iteration assigns points greedily by descending similarity with at most ceil(N / K) points
   per cluster, so the K expert sets get equal load. When the fitting sample comes with group ids
   (the training windows the segments were cut from) the centroids are seeded hierarchically: a
   window is one source and 8-250x longer than a segment, so k-means on the window bags (with
   restarts, best objective kept) finds the gross structure that a single-segment seed cannot;
   the segment-level balanced iterations then refine it.
   During the iterations a point's similarity to its *current* cluster is leave-one-out (its own
   row removed from the centroid sum): in a sparse sample the self-term otherwise freezes any
   random partition; for large clusters it is an O(1 / cluster size) correction.
   ``label`` (train / inference time) is the plain cosine argmax, no balancing.

Pure torch + numpy; deterministic for a given seed (all random draws come from a CPU generator).

    python -m soma_bptt.data.cluster --data_dir data/shards --mix fineweb_edu:0.7,fineweb2:0.2,code:0.1 \
        --k 8 --n_segments 100000 --seq_len 8192 --batch_size 16 --seed 0 --out clusters_k8.pt
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..model.segments import SegmentTable, build_segments

HASH_MULT = 0x9E3779B1          # 2^32 / golden ratio (Knuth's multiplicative hash constant)
MASK32 = (1 << 32) - 1
DEFAULT_BUCKETS = 16384
SEGMENT_TOKEN = 200025          # ``<|segment|>`` in the o200k_soma tokenizer (data/tokenizer.py)
CONTENT_VOCAB = 199_999         # ids >= this are control tokens (<|endoftext|> = 199,999 and above)
EPS = 1e-12
ROW_CHUNK = 4096                # rows per chunk when transforming a large count matrix


# ── features ───────────────────────────────────────────────────────────────────────────────────────
def hash_bucket(ids: torch.Tensor, n_buckets: int = DEFAULT_BUCKETS) -> torch.Tensor:
    """Multiplicative hash of token ids into ``[0, n_buckets)``: ``((ids * 0x9E3779B1) & (2^32 - 1))
    >> (32 - log2(n_buckets))``. ``n_buckets`` must be a power of two. Integer-only, hence identical
    on every device (int64 wrap-around keeps the low 32 bits exact for any id)."""
    n_buckets = int(n_buckets)
    if n_buckets <= 0 or n_buckets & (n_buckets - 1):
        raise ValueError(f"n_buckets must be a power of two, got {n_buckets}")
    shift = 32 - (n_buckets.bit_length() - 1)
    return ((ids.long() * HASH_MULT) & MASK32) >> shift


def segment_features(tokens: torch.Tensor, seg_id: torch.Tensor, n_seg_max: int,
                     n_buckets: int = DEFAULT_BUCKETS, content_vocab: Optional[int] = CONTENT_VOCAB,
                     pos_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Bucket counts per segment: ``(B, S, n_buckets)`` float32 where ``out[b, s, j]`` is the number
    of tokens of segment ``s`` of row ``b`` whose id hashes to bucket ``j``. Tokens with id
    ``>= content_vocab`` (control tokens) are not counted (``content_vocab=None`` counts every
    token). One ``scatter_add_`` on the tokens' device, no Python loop over tokens or segments.
    Segments ``>= n_seg[b]`` (and segments made of control tokens only) are all-zero rows.
    ``pos_weight`` ``(B, T)`` multiplies every token's count (0/1 to restrict a segment to its first
    ``window`` tokens: the target-blind routing features of inference)."""
    B, T = tokens.shape
    S = int(n_seg_max)
    bucket = hash_bucket(tokens, n_buckets)
    flat = seg_id.long() * n_buckets + bucket                                   # (B, T) in [0, S * n_buckets)
    if content_vocab is None:
        weight = torch.ones(B, T, dtype=torch.float32, device=tokens.device)
    else:
        weight = (tokens < content_vocab).to(torch.float32)
    if pos_weight is not None:
        weight = weight * pos_weight.to(torch.float32)
    out = torch.zeros(B, S * n_buckets, dtype=torch.float32, device=tokens.device)
    out.scatter_add_(1, flat, weight)
    return out.view(B, S, n_buckets)


def tfidf_transform(counts: torch.Tensor, idf: torch.Tensor) -> torch.Tensor:
    """Bucket counts ``(..., D)`` -> L2-normalized tf-idf rows (tf = count / row total). All-zero
    rows stay all-zero."""
    tf = counts / counts.sum(-1, keepdim=True).clamp_min(1.0)
    x = tf * idf
    return x / x.norm(dim=-1, keepdim=True).clamp_min(EPS)


def _normalize_rows(m: torch.Tensor) -> torch.Tensor:
    return m / m.norm(dim=-1, keepdim=True).clamp_min(EPS)


# ── k-means pieces ─────────────────────────────────────────────────────────────────────────────────
def kmeans_pp_init(x: torch.Tensor, K: int, gen: torch.Generator, n_local_trials: Optional[int] = None
                   ) -> torch.Tensor:
    """Greedy k-means++ on unit rows ``x (N, D)``: D(p) = 1 - cos(p, nearest centre), each new centre
    is the best of ``2 + log(K)`` candidates drawn with probability proportional to D(p)^2 (as sklearn
    does). Sampling uses the CPU generator ``gen``, so the init is seed-deterministic on any device."""
    N, D = x.shape
    if n_local_trials is None:
        n_local_trials = 2 + int(math.log(max(K, 1)))
    centres = torch.empty(K, D, dtype=x.dtype, device=x.device)
    first = int(torch.randint(N, (1,), generator=gen))
    centres[0] = x[first]
    best = (1.0 - x @ centres[0]).clamp_min(0.0)                                # (N,) distance to nearest centre
    for k in range(1, K):
        p = best.cpu().double().pow(2)                                          # (N,) on CPU in float64 (MPS has no float64)
        total = float(p.sum())
        if total <= 0.0:                                                        # every point sits on a centre
            idx = torch.randint(N, (n_local_trials,), generator=gen)
        else:
            idx = torch.multinomial(p / total, n_local_trials, replacement=True, generator=gen)
        cand = x[idx.to(x.device)]                                              # (n_trials, D)
        d_cand = (1.0 - cand @ x.T).clamp_min(0.0)                              # (n_trials, N)
        new_best = torch.minimum(best.unsqueeze(0), d_cand)
        potential = new_best.pow(2).sum(1)                                      # (n_trials,)
        j = int(potential.argmin())
        centres[k] = cand[j]
        best = new_best[j]
    return centres


def balanced_assign(sim: torch.Tensor, cap: int) -> torch.Tensor:
    """Greedy balanced assignment with a cap of ``cap`` points per cluster.

    Semantics: walk every (point, cluster) pair in descending similarity; a pair is taken iff the
    point is still unassigned and the cluster has fewer than ``cap`` members. That sequential rule is
    reproduced exactly in at most K + 1 vectorized rounds: a round looks at the first remaining
    pair of every unassigned point, ranks those pairs within their cluster and commits everything
    up to the first pair that finds its cluster full (the pairs before it are exactly what the
    sequential walk takes; that cluster is then full for good and all its pairs are dropped).
    Cost: one sort of N*K keys plus O(N K) work per round."""
    N, K = sim.shape
    device = sim.device
    if cap * K < N:
        raise ValueError(f"cap {cap} * K {K} < N {N}: not every point can be assigned")
    order = torch.argsort(sim.reshape(-1), descending=True, stable=True)       # (N*K,) ties by index -> deterministic
    pts = torch.div(order, K, rounding_mode="floor")
    cls = order - pts * K
    assign = torch.full((N,), -1, dtype=torch.long, device=device)
    count = torch.zeros(K, dtype=torch.long, device=device)
    for _ in range(K + 1):
        keep = (assign[pts] < 0) & (count[cls] < cap)
        pts, cls = pts[keep], cls[keep]
        M = pts.numel()
        if M == 0:
            break
        pos = torch.arange(M, device=device)
        first = torch.full((N,), M, dtype=torch.long, device=device).scatter_reduce(0, pts, pos, reduce="amin")
        is_first = first[pts] == pos                                            # the pair each point would take next
        cp, cc = pts[is_first], cls[is_first]
        onehot = F.one_hot(cc, K).to(torch.int32)                               # (M', K)
        rank = onehot.cumsum(0).gather(1, cc.unsqueeze(1)).squeeze(1).long()    # 1-based rank inside the cluster
        ok = rank <= (cap - count)[cc]
        rejected = torch.nonzero(~ok)
        if rejected.numel():
            r = int(rejected[0])
            ok = ok.clone()
            ok[r:] = False                                                      # commit only up to the first full cluster
        assign[cp[ok]] = cc[ok]
        count += torch.bincount(cc[ok], minlength=K)
        if rejected.numel() == 0:
            break
    if bool((assign < 0).any()):
        raise RuntimeError("balanced assignment left points unassigned")
    return assign


def spherical_kmeans(x: torch.Tensor, centroids: torch.Tensor, iters: int, cap: Optional[int] = None,
                     leave_one_out: bool = True, tol: float = 0.0, verbose: bool = False, tag: str = ""
                     ) -> tuple[torch.Tensor, torch.Tensor, list[int], bool]:
    """Lloyd iterations of spherical k-means on unit rows ``x (N, D)`` from unit ``centroids (K, D)``.
    ``cap``: balanced assignment with that many points per cluster at most (None = plain argmax).
    Stops when at most ``tol * N`` points change cluster. Returns
    ``(assignment (N,), centroids (K, D) L2-normalized, points changed per iteration, converged)``."""
    N, D = x.shape
    K = centroids.shape[0]
    device = x.device
    assign = torch.full((N,), -1, dtype=torch.long, device=device)
    sums = centroids.clone()                                                    # unnormalized centroid sums
    xx = x.pow(2).sum(1).cpu().double()                                         # ||x||^2 (1 except all-zero rows)
    changes: list[int] = []
    converged = False
    for it in range(int(iters)):
        norms = sums.norm(dim=1)
        dots = x @ sums.T                                                       # (N, K)
        sim = dots / norms.clamp_min(EPS)                                       # cosine to the normalized centroids
        if leave_one_out and it > 0:
            # (N,)-sized vectors in float64 on CPU: the cancellation in ||sum - x||^2 wants the precision,
            # and MPS has no float64.
            own = dots.gather(1, assign.unsqueeze(1)).squeeze(1).cpu().double()
            own_norm_sq = (norms[assign].cpu().double().pow(2) - 2.0 * own + xx).clamp_min(0.0)
            loo = ((own - xx) / own_norm_sq.sqrt().clamp_min(EPS)).to(device=device, dtype=sim.dtype)
            sim = sim.scatter(1, assign.unsqueeze(1), loo.unsqueeze(1))
        new = balanced_assign(sim, cap) if cap is not None else sim.argmax(1)
        n_changed = int((new != assign).sum())
        assign = new
        changes.append(n_changed)
        new_sums = torch.zeros(K, D, dtype=x.dtype, device=device).index_add_(0, assign, x)
        sizes = torch.bincount(assign, minlength=K)
        sums = torch.where((sizes > 0).unsqueeze(1), new_sums, sums)            # an empty cluster keeps its centroid
        if verbose:
            mean_cos = float((x @ _normalize_rows(sums).T).gather(1, assign.unsqueeze(1)).mean())
            print(f"  {tag}iter {it + 1}/{iters}: changed {n_changed}  mean cos {mean_cos:.4f}", flush=True)
        if n_changed <= tol * N:
            converged = True
            break
    return assign, _normalize_rows(sums), changes, converged


def mean_cosine(x: torch.Tensor, centroids: torch.Tensor, assign: torch.Tensor) -> float:
    return float((x @ centroids.T).gather(1, assign.unsqueeze(1)).mean())


def group_init(x: torch.Tensor, groups: torch.Tensor, K: int, gen: torch.Generator, n_init: int = 10,
               iters: int = 50, leave_one_out: bool = True, balanced: bool = True) -> tuple[torch.Tensor, dict]:
    """Hierarchical seeding: cluster the group bags (normalized sum of each group's rows, e.g. one
    bag per training window) with ``n_init`` restarts of greedy-k-means++ + spherical Lloyd
    (balanced over the groups when ``balanced``, so a dominant source is already split by content
    instead of by cap spill later) and keep the restart with the highest mean cosine; the initial
    row-level centroids are the normalized sums of the rows whose group landed in each cluster."""
    N, D = x.shape
    device = x.device
    _, g = torch.unique(groups.to(device).long(), return_inverse=True)
    G = int(g.max()) + 1
    if G < K:
        return kmeans_pp_init(x, K, gen), {"init": "kmeans++", "n_groups": G}
    gx = _normalize_rows(torch.zeros(G, D, dtype=x.dtype, device=device).index_add_(0, g, x))
    group_cap = -(-G // K) if balanced else None
    best: Optional[tuple] = None
    for r in range(int(n_init)):
        ga, gc, ch, conv = spherical_kmeans(gx, kmeans_pp_init(gx, K, gen), iters, cap=group_cap,
                                            leave_one_out=leave_one_out, tol=0.0)
        obj = mean_cosine(gx, gc, ga)
        if best is None or obj > best[0]:
            best = (obj, ga, len(ch), conv, r)
    obj, ga, n_it, conv, r = best
    row_assign = ga[g]
    sums = torch.zeros(K, D, dtype=x.dtype, device=device).index_add_(0, row_assign, x)
    sizes = torch.bincount(row_assign, minlength=K)
    if bool((sizes == 0).any()):                                                # cannot happen unless rows are all-zero
        empty = torch.nonzero(sizes == 0).squeeze(1)
        sums[empty] = x[torch.randint(N, (empty.numel(),), generator=gen).to(device)]
    info = {"init": "groups", "n_groups": G, "group_n_init": int(n_init), "group_balanced": group_cap is not None,
            "group_best_restart": r,
            "group_mean_cos": obj, "group_iters": n_it, "group_converged": conv,
            "group_usage": (torch.bincount(ga, minlength=K).float() / G).tolist()}
    return _normalize_rows(sums), info


# ── the clusterer ──────────────────────────────────────────────────────────────────────────────────
class SegmentClusterer:
    """tf-idf + spherical k-means over hashed token-id bags. ``fit`` learns ``idf`` and L2-normalized
    ``centroids``; ``label`` / ``similarity`` score the segments of a batch against them."""

    def __init__(self, K: int = 0, n_buckets: int = DEFAULT_BUCKETS, idf: Optional[torch.Tensor] = None,
                 centroids: Optional[torch.Tensor] = None, stats: Optional[dict] = None,
                 content_vocab: Optional[int] = CONTENT_VOCAB) -> None:
        self.K = int(K)
        self.n_buckets = int(n_buckets)
        self.idf = idf if idf is not None else torch.ones(self.n_buckets)
        self.centroids = centroids if centroids is not None else torch.zeros(self.K, self.n_buckets)
        self.stats: dict = dict(stats or {})
        self.content_vocab = content_vocab

    @property
    def device(self) -> torch.device:
        return self.centroids.device

    def to(self, device) -> "SegmentClusterer":
        self.idf = self.idf.to(device)
        self.centroids = self.centroids.to(device)
        return self

    # ── fitting ────────────────────────────────────────────────────────────────────────────────
    def fit(self, counts: torch.Tensor, K: int, balanced: bool = True, iters: int = 30, seed: int = 0,
            groups: Optional[torch.Tensor] = None, n_init: int = 10, leave_one_out: bool = True,
            tol: float = 5e-3, verbose: bool = False) -> torch.Tensor:
        """Fit on bucket counts ``(N, n_buckets)``. Returns the final assignment ``(N,)`` long and
        records ``usage`` (fraction of the fitting segments per cluster), iterations, convergence
        and the mean cosine to the assigned centroid in ``self.stats``.

        ``groups``: optional ``(N,)`` group id per row (the window each segment came from); when
        given the centroids are seeded by ``group_init`` (``n_init`` restarts at the group level),
        otherwise by greedy k-means++ on the rows. ``leave_one_out``: see ``spherical_kmeans``.
        ``tol``: stop when at most ``tol * N`` points change cluster (with a hard cap a few points
        on the boundary keep swapping; 0.5% is converged for every practical purpose)."""
        t0 = time.time()
        counts = counts.float()
        N, D = counts.shape
        K = int(K)
        if N < K:
            raise ValueError(f"need at least K={K} segments, got {N}")
        df = (counts > 0).sum(0).float()
        idf = torch.log((1.0 + N) / (1.0 + df)) + 1.0                           # smooth idf, never zero
        x = torch.empty_like(counts)
        for i in range(0, N, ROW_CHUNK):
            x[i:i + ROW_CHUNK] = tfidf_transform(counts[i:i + ROW_CHUNK], idf)
        gen = torch.Generator().manual_seed(int(seed))
        if groups is not None:
            centroids, init_info = group_init(x, groups, K, gen, n_init=n_init, leave_one_out=leave_one_out,
                                              balanced=balanced)
        else:
            centroids, init_info = kmeans_pp_init(x, K, gen), {"init": "kmeans++"}
        t_init = time.time()
        cap = -(-N // K) if balanced else None
        assign, centroids, changes, converged = spherical_kmeans(
            x, centroids, iters, cap=cap, leave_one_out=leave_one_out, tol=tol, verbose=verbose, tag="k-means ")
        usage = torch.bincount(assign, minlength=K).float() / N
        self.K, self.n_buckets, self.idf, self.centroids = K, D, idf, centroids
        self.stats = {
            "n_fit": int(N), "K": K, "n_buckets": int(D), "balanced": bool(balanced),
            "cap": int(cap) if cap is not None else None, "seed": int(seed),
            "leave_one_out": bool(leave_one_out), "tol": float(tol), "iters": len(changes),
            "max_iters": int(iters), "converged": converged, "changes_per_iter": changes,
            "mean_cos": mean_cosine(x, centroids, assign), "usage": usage.tolist(),
            "content_vocab": self.content_vocab, "init_seconds": t_init - t0,
            "fit_seconds": time.time() - t0, **init_info,
        }
        return assign

    # ── inference ──────────────────────────────────────────────────────────────────────────────
    def similarity(self, tokens: torch.Tensor, seg: SegmentTable, window: int = 0) -> torch.Tensor:
        """Cosine of every segment's tf-idf feature against the centroids: ``(B, S, K)`` on the
        tokens' device (invalid segments, and segments without content tokens, score 0 everywhere).
        ``window > 0``: only the first ``window`` tokens of each segment count (what a router sees
        before it has to decide; 0 = the whole segment, the training labels)."""
        pos_weight = None
        if window and window > 0:
            T = tokens.shape[1]
            start_tok = torch.gather(seg.start, 1, seg.seg_id)
            pos_weight = ((torch.arange(T, device=tokens.device).unsqueeze(0) - start_tok) < int(window)).to(torch.float32)
        feats = segment_features(tokens, seg.seg_id, seg.max_segments, self.n_buckets, self.content_vocab, pos_weight)
        x = tfidf_transform(feats, self.idf.to(tokens.device))
        return x @ self.centroids.to(tokens.device).T

    def label(self, tokens: torch.Tensor, seg: SegmentTable, window: int = 0) -> torch.Tensor:
        """Routing label per segment ``(B, S)`` long: argmax cosine (no balancing); invalid -> 0."""
        lab = self.similarity(tokens, seg, window).argmax(-1)
        return lab.masked_fill(~seg.valid, 0)

    # ── persistence ────────────────────────────────────────────────────────────────────────────
    def state_dict(self) -> dict:
        return {"K": self.K, "n_buckets": self.n_buckets, "idf": self.idf.detach().cpu().clone(),
                "centroids": self.centroids.detach().cpu().clone(), "stats": self.stats,
                "content_vocab": self.content_vocab}

    def save(self, path) -> None:
        torch.save(self.state_dict(), str(path))

    @classmethod
    def load(cls, path, device="cpu") -> "SegmentClusterer":
        d = torch.load(str(path), map_location="cpu")
        return cls(d["K"], d["n_buckets"], d["idf"].to(device), d["centroids"].to(device), d.get("stats", {}),
                   d.get("content_vocab", CONTENT_VOCAB))


# ── sampling segments from the training stream ─────────────────────────────────────────────────────
def collect_segments(loader, n_segments: int, segment_token: int = SEGMENT_TOKEN, route_every: int = 1024,
                     n_buckets: int = DEFAULT_BUCKETS, device="cpu", content_vocab: Optional[int] = CONTENT_VOCAB,
                     verbose: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str], dict]:
    """Pull batches from a ``MixedLoader`` until ``n_segments`` valid segments are collected, with the
    trainer's exact segmentation (``x = window[:, :-1]``, ``build_segments(x, segment_token,
    route_every)``). Returns ``(counts (N, n_buckets) float32 on device, source index per segment
    (N,) long, window index per segment (N,) long, source names, info)``; the index tensors are on CPU."""
    n_segments = int(n_segments)
    names = list(loader.names)
    name_idx = {n: i for i, n in enumerate(names)}
    counts = torch.empty(n_segments, n_buckets, dtype=torch.float32, device=device)
    src = torch.empty(n_segments, dtype=torch.long)
    win = torch.empty(n_segments, dtype=torch.long)
    n = n_batches = n_tokens = 0
    t0 = time.time()
    while n < n_segments:
        windows, row_names = loader.next_batch()
        B = windows.shape[0]
        x = torch.from_numpy(np.ascontiguousarray(windows[:, :-1])).to(device)
        seg = build_segments(x, segment_token, route_every)
        feats = segment_features(x, seg.seg_id, seg.max_segments, n_buckets, content_vocab)
        rows = feats[seg.valid]                                                 # (n_valid, D), row-major (b, s)
        b_of = torch.nonzero(seg.valid)[:, 0].cpu()
        take = min(int(rows.shape[0]), n_segments - n)
        counts[n:n + take] = rows[:take]
        src[n:n + take] = torch.tensor([name_idx[s] for s in row_names], dtype=torch.long)[b_of[:take]]
        win[n:n + take] = n_batches * B + b_of[:take]
        n += take
        n_batches += 1
        n_tokens += int(x.numel())
        if verbose and (n_batches % 20 == 0 or n >= n_segments):
            print(f"  collected {n}/{n_segments} segments from {n_batches} batches ({time.time() - t0:.1f}s)", flush=True)
    info = {"n_batches": n_batches, "n_tokens": n_tokens, "seq_len": int(loader.seq_len),
            "batch_size": int(loader.batch_size), "collect_seconds": time.time() - t0}
    return counts, src, win, names, info


def fit_from_loader(loader, K: int, n_segments: int = 100_000, segment_token: int = SEGMENT_TOKEN,
                    route_every: int = 1024, seed: int = 0, balanced: bool = True,
                    n_buckets: int = DEFAULT_BUCKETS, device="cpu", iters: int = 30, n_init: int = 10,
                    leave_one_out: bool = True, verbose: bool = False) -> SegmentClusterer:
    """Sample ``n_segments`` segments from ``loader``, fit a ``SegmentClusterer`` with ``K`` clusters
    (seeded from the window-level clustering) and record usage / per-source composition in its
    ``stats``."""
    counts, src, win, names, info = collect_segments(loader, n_segments, segment_token, route_every, n_buckets,
                                                     device, verbose=verbose)
    cl = SegmentClusterer()
    assign = cl.fit(counts, K, balanced=balanced, iters=iters, seed=seed, groups=win, n_init=n_init,
                    leave_one_out=leave_one_out, verbose=verbose).cpu()
    N = int(src.numel())
    comp = torch.zeros(int(K), len(names)).index_put_((assign, src), torch.ones(N), accumulate=True)
    cl.stats.update(info)
    cl.stats.update({
        "route_every": int(route_every), "segment_token": int(segment_token), "sources": names,
        "source_frac": (torch.bincount(src, minlength=len(names)).float() / N).tolist(),
        "cluster_by_source": (comp / comp.sum(1, keepdim=True).clamp_min(1.0)).tolist(),   # (K, n_sources)
    })
    return cl


# ── CLI ────────────────────────────────────────────────────────────────────────────────────────────
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Fit balanced tf-idf k-means routing labels on training segments.")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--mix", required=True, help="e.g. fineweb_edu:0.7,fineweb2:0.2,code:0.1")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n_segments", type=int, default=100_000)
    ap.add_argument("--seq_len", type=int, default=8192)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--route_every", type=int, default=1024)
    ap.add_argument("--n_buckets", type=int, default=DEFAULT_BUCKETS)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--n_init", type=int, default=10, help="restarts of the window-level seeding")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--unbalanced", action="store_true", help="plain (unbalanced) k-means assignment during the fit")
    ap.add_argument("--no_loo", action="store_true", help="disable the leave-one-out similarity in the iterations")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True, help="output .pt (a .json summary is written next to it)")
    args = ap.parse_args(argv)

    from ..data.packing import MixedLoader
    from ..data.tokenizer import get_tokenizer
    from ..train.train import parse_mix

    sources = parse_mix(args.mix, args.data_dir)
    loader = MixedLoader(sources, args.seq_len, args.batch_size, "train", args.seed)
    segment_token = get_tokenizer().segment
    t0 = time.time()
    cl = fit_from_loader(loader, args.k, n_segments=args.n_segments, segment_token=segment_token,
                         route_every=args.route_every, seed=args.seed, balanced=not args.unbalanced,
                         n_buckets=args.n_buckets, device=args.device, iters=args.iters, n_init=args.n_init,
                         leave_one_out=not args.no_loo, verbose=True)
    wall = time.time() - t0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cl.save(out)
    summary = {"out": str(out), "args": vars(args), "wall_seconds": wall, **cl.stats}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    st = cl.stats
    usage = " ".join(f"{u:.4f}" for u in st["usage"])
    print(f"K={cl.K} n_buckets={cl.n_buckets} fit on {st['n_fit']} segments from {st['n_groups']} windows "
          f"({st['n_batches']} batches): window seeding best of {st['group_n_init']} (mean cos {st['group_mean_cos']:.4f}), "
          f"segment k-means {st['iters']} iters (converged={st['converged']}, mean cos {st['mean_cos']:.4f}); "
          f"collect {st['collect_seconds']:.1f}s + init {st['init_seconds']:.1f}s + fit {st['fit_seconds']:.1f}s = {wall:.1f}s")
    print(f"usage: [{usage}]")
    for k, row in enumerate(st["cluster_by_source"]):
        print(f"  cluster {k}: " + ", ".join(f"{n} {f:.2f}" for n, f in zip(st["sources"], row)))
    print(f"wrote {out} and {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
