"""The combiner design study (PIMIX.md section 12): which network should turn four bodies' predictions into one.

    python -m pi_harness.mix.cstudy --label r --tag seq1 --specs gru:512:2,mamba:192:2,mamba:192:2+g

Four bodies: the seed and the router's three (a stored choice, ``mix/comb.py --choice_out``). Inputs: ``mix/cfeat.py``. Every design
is trained on the SAME fit tokens (the fit sets of the choice, nine tenths of the segments; the epoch is taken on the other tenth,
the split of ``mix/comb.py``) and reported once on the eval sets. Nothing is chosen on an eval set.

DESIGNS (a spec; attn = axial: along time per body, then across the bodies; attnj = one joint attention over window x bodies; ``+g`` = its scores are ADDED to the trained recurrent combiner's log-weights, its last layer starting at zero)
  c2:<variant>            the research's ``grow/combiner2.py`` unchanged. ``c2:rich+conf+hid:gru:192`` (the current combiner) is always
                          trained first: the baseline of every table and the base of every ``+g``.
  gru:<d>:<layers>        the same inputs (33 evidence features per body + the seed's reduced state), a wider / deeper GRU
  mamba:<d>:<layers>      the same inputs, Mamba-2 layers in place of the GRU (``soma_bptt/model/mamba2.py``; one state per body, the
                          bodies' mean passed between layers)
  attn:<inputs>:<n>[:<layers>:<d>]   sliding-window attention across the 4 bodies x the trailing n positions (2 layers, 64 wide, 4 heads,
                          a learned bias per distance). inputs, joined by +:
                            logit  per body: its 8 largest log-probabilities, entropy, lead, its log-probability of every body's
                                   top token, whether its top token is the seed's, the share of bodies with the same top token, the
                                   router's log-weight; and of the PREVIOUS position: its log-probability of the realised token,
                                   whether its top token was right, its advantage over the seed, the rank of the realised token
                            ev     the 33 evidence features of the recurrent combiner (decayed means: memory beyond the window)
                            hid    the body's final hidden vector as 256 principal components;  hraw  the vector itself (1,024)
  corr:<d>:<r>            weights per token from a GRU of width d AND a correction of the mixed log-probabilities of the union of the
                          bodies' 4 most likely tokens (at most 16): a small network on each candidate's four log-probabilities plus
                          a rank-r product of the combiner's state and the candidate's (frozen) output embedding; the rest of the
                          vocabulary is rescaled. The only design that can beat the best convex mixture.
BOUNDS  the best fixed weights of every segment (hindsight, EM), the per-token oracle (the best body at every token).
-> ``pi_harness/mix/comb/<label>_<choice>_cs-<tag>.json`` and ``.pt``."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np

from . import common as C

HELD = 0.1
BASE = "rich+conf+hid:gru:192"
N_LOGIT = 23
CHUNK = 64                                                               # the Mamba combiner's scan chunk
D_HID = {"hid": 256, "hraw": 1024}


# ── inputs ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def load_feats(s3, label: str, role: str, hid: str = "", draw: int = 0, log=print) -> dict:
    """The shards of ``mix/cfeat/<label>/<role>/`` as one, in the order of the sets' scored tokens. ``hid``: "" | hid | hraw.
    ``draw`` > 0: only the segments whose number is a multiple of it (the ones that have raw hidden vectors)."""
    from concurrent.futures import ThreadPoolExecutor
    pre = f"mix/cfeat/{label}/{role}/"
    done = sorted(k.rsplit("/", 1)[1][:-5] for k in s3.list_keys(pre) if k.endswith(".json"))
    assert done, f"no shard under {pre}"
    shards = int(done[0].split("of")[1])
    assert sorted(done) == sorted(f"{i}of{shards}" for i in range(shards)), f"{pre}: shards {done} of {shards}"
    d = C.work() / "cfeat_in" / label / role
    d.mkdir(parents=True, exist_ok=True)

    def get(name: str):
        f = d / name
        if not f.exists():
            from pi_harness import store
            m = store.mine()                                            # (a client per thread)
            m.client.download_file(m.bucket, m.key(pre + name), str(f) + ".part")
            (d / (name + ".part")).rename(f)
        return f
    with ThreadPoolExecutor(4) as ex:
        files = list(ex.map(lambda s: get(s + ".npz"), done))
    parts = []
    for f in files:
        with np.load(f) as z:
            parts.append({k: z[k] for k in z.files})
        C.drop_cache(f)
    out = {}
    tok = np.concatenate([p["tok"] for p in parts])
    order = np.argsort(tok, kind="stable")
    for k in ("lp", "ent", "topv", "top1", "uid", "ulp", "yu"):
        out[k] = np.concatenate([p[k] for p in parts])[order]
    out["tok"] = tok[order]
    out["segs"] = np.sort(np.concatenate([p["segs"] for p in parts]))
    sizes = [p["tok"].size for p in parts]
    del parts
    if hid:
        rank = np.empty(order.size, dtype=np.int64)
        rank[order] = np.arange(order.size)
        if hid == "hid":
            H = np.zeros((order.size, out["lp"].shape[1], D_HID["hid"]), dtype=np.float16)
            a = 0
            for s, nrow in zip(done, sizes):
                f = get(s + "_hp.npy")
                H[rank[a:a + nrow]] = np.load(f)
                C.drop_cache(f)
                f.unlink()
                a += nrow
                log(f"[cstudy] hidden vectors of shard {s} read")
            out["hid"] = H
        else:                                                            # the raw vectors exist for the draw only: rows of the shard
            assert draw > 0, "hraw needs --draw"
            rows, hs = [], []
            a = 0
            for s, nrow in zip(done, sizes):
                f = get(s + "_hraw.npz")
                with np.load(f) as z:
                    rows.append(rank[a + z["rows"]])
                    hs.append(z["h"])
                C.drop_cache(f)
                f.unlink()
                a += nrow
            rows = np.concatenate(rows)
            o2 = np.argsort(rows)
            out["hraw_rows"], out["hraw"] = rows[o2], np.concatenate(hs)[o2]
    return out


def narrow(F: dict, rows: np.ndarray, segs: np.ndarray) -> dict:
    """The feature rows ``rows`` (ascending) only; ``segs`` their segments."""
    out = {k: v[rows] for k, v in F.items() if k not in ("segs", "hraw", "hraw_rows")}
    out["segs"] = segs
    if "hraw" in F:
        assert np.array_equal(F["hraw_rows"], rows), "the raw hidden vectors are not those of the draw"
        out["hraw"] = F["hraw"]
    return out


def logit_features(F: dict, lw_tok, first, dev, stats=None, chunk: int = 1 << 20):
    """((T, M, N_LOGIT) float16 on the CPU, standardised; the statistics (mean, sd), taken from the first 2M tokens when ``stats`` is
    None; ``stats`` = False: float32, not standardised). ``F``: lp, ent (T, M), topv (T, M, 8), top1 (T, M), uid (T, U), ulp (T, M, U)
    as numpy; ``lw_tok`` (T, M) the router's log-weights; ``first`` (T,) bool: the first scored token of its segment.
    Everything about the token a position predicts (its log-probability, whether the top token was right) enters at the NEXT position."""
    import torch
    T, M = F["lp"].shape
    pos = np.arange(T) - np.maximum.accumulate(np.where(first, np.arange(T), 0))

    def chunks(stop: int):
        carry = None                                                     # the previous token's values across a chunk boundary
        for a in range(0, stop, chunk):
            sl = slice(a, min(stop, a + chunk))
            g = lambda k: torch.as_tensor(F[k][sl], device=dev)          # noqa: E731
            lp, ent, topv, top1, uid, ulp = g("lp").float(), g("ent").float(), g("topv").float().clamp(min=-20), g("top1").long(), g("uid").long(), g("ulp").float().clamp(min=-20)
            at = (uid[:, None, :] == top1[:, :, None]).float().argmax(dim=-1)             # (n, M): where body j's top token is in the union
            xl = torch.gather(ulp, 2, at[:, None, :].expand(-1, M, -1))                   # (n, M, M): body m's log-probability of body j's top token
            same = top1[:, :, None] == top1[:, None, :]
            flag = torch.zeros((lp.shape[0], M), device=dev)
            flag[:, 0] = 1.0
            now = torch.cat([topv, ent[..., None], (topv[..., 0] - topv[..., 1])[..., None], xl, same[:, :, 0].float()[..., None], same.float().mean(dim=-1)[..., None],
                             torch.as_tensor(np.asarray(lw_tok[sl]), device=dev).float()[..., None], flag[..., None]], dim=-1)
            rank = (topv > lp[..., None] + 1e-3).float().sum(dim=-1) / topv.shape[-1]
            post = torch.stack([lp.clamp(min=-12), (lp >= topv[..., 0] - 2e-3).float(), (lp - lp[:, :1]).clamp(-4, 4), rank], dim=-1)   # known once the token is seen
            prev = torch.cat([carry if carry is not None else torch.zeros_like(post[:1]), post[:-1]])
            prev[torch.as_tensor(first[sl], device=dev)] = 0.0
            carry = post[-1:]
            yield sl, torch.cat([now, prev, torch.log1p(torch.as_tensor(pos[sl], device=dev).float())[:, None, None].expand(-1, M, 1)], dim=-1)
    if stats is False:
        out = torch.zeros((T, M, N_LOGIT), dtype=torch.float32)
        for sl, x in chunks(T):
            out[sl] = x.cpu()
        return out, None
    if stats is None:
        sub = torch.cat([x.reshape(-1, N_LOGIT) for _, x in chunks(min(T, 2 * chunk))])
        stats = (sub.mean(dim=0).cpu(), sub.std(dim=0).clamp(min=1e-3).cpu())
        del sub
    out = torch.zeros((T, M, N_LOGIT), dtype=torch.float16)
    mu, sd = stats[0].to(dev), stats[1].to(dev)
    for sl, x in chunks(T):
        out[sl] = ((x - mu) / sd).clamp(-30, 30).half().cpu()
    return out, stats


def batches(off: np.ndarray, segs: np.ndarray, budget: int, pad_to: int = 1) -> list:
    """Batches of segments of similar length: (B, L) int64 arrays of token rows, -1 after a segment's end. ``pad_to``: the network pads
    a batch to a multiple of this, so the budget counts the padded length (2026-11-30: 8,192 one-token pi segments padded to 64 ran the
    Mamba combiner out of memory)."""
    n = np.diff(off)
    segs = np.asarray(segs)
    segs = segs[n[segs] > 0]
    order = segs[np.argsort(-n[segs], kind="stable")]
    out, i = [], 0
    while i < order.size:
        L = int(n[order[i]])
        B = max(1, min(order.size - i, budget // (-(-L // pad_to) * pad_to)))
        idx = np.full((B, L), -1, dtype=np.int64)
        for r, s in enumerate(order[i:i + B]):
            idx[r, :n[s]] = np.arange(off[s], off[s + 1])
        out.append(idx)
        i += B
    return out


# ── networks ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def seq_comb(n_in: int, kind: str, d: int, layers: int, zero_out: bool = False):
    import torch
    import torch.nn as nn

    class SeqComb(nn.Module):
        """A recurrent state per body along the segment, weights shared by the bodies; the head sees a body and the bodies' mean."""

        def __init__(self):
            super().__init__()
            self.kind, self.d, self.n_layers = kind, d, layers
            self.a = nn.Sequential(nn.Linear(n_in, d), nn.SiLU())
            if kind == "gru":
                self.core = nn.GRU(d, d, num_layers=layers, batch_first=True)
            else:
                from soma_bptt.model.mamba2 import Mamba2Mixer
                self.mix = nn.ModuleList([Mamba2Mixer(d, d_state=64, headdim=32 if d < 256 else 64, chunk_size=CHUNK) for _ in range(layers)])
                self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
                self.cross = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
                for c in self.cross:
                    nn.init.zeros_(c.weight)
                    nn.init.zeros_(c.bias)
            self.b = nn.Sequential(nn.Linear(4 * d, d), nn.SiLU(), nn.Linear(d, 1))
            if zero_out:
                nn.init.zeros_(self.b[2].weight)
                nn.init.zeros_(self.b[2].bias)

        def states(self, x):                                           # (B, L, M, F) -> (B, L, M, 2 d)
            B, L, M, _ = x.shape
            e = self.a(x)
            if self.kind == "gru":
                g = self.core(e.transpose(1, 2).reshape(B * M, L, -1))[0].reshape(B, M, L, -1).transpose(1, 2)
            else:
                # the scan's kernels are tuned once per chunk length, and the mixer takes min(chunk, L): a batch is padded at its END to a
                # multiple of CHUNK so that every batch runs the same kernels (2026-11-30: 546 s for 10 batches of short pi segments)
                pad = (-L) % CHUNK
                g = torch.nn.functional.pad(e, (0, 0, 0, 0, 0, pad)) if pad else e
                L = L + pad
                for mix, norm, cross in zip(self.mix, self.norm, self.cross):
                    g = g + cross(g.mean(dim=2, keepdim=True))
                    y, _ = mix(norm(g).transpose(1, 2).reshape(B * M, L, -1).contiguous())
                    g = g + y.reshape(B, M, L, -1).transpose(1, 2)
                g = g[:, :e.shape[1]]
            return torch.cat([e, g], dim=-1)

        def forward(self, x, with_state: bool = False):
            z = self.states(x)
            u = self.b(torch.cat([z, z.mean(dim=2, keepdim=True).expand_as(z)], dim=-1)).squeeze(-1)
            return (u, z) if with_state else u
    return SeqComb()


def window_attention(q, k, v, bias, n: int, G: int = 1):
    """Causal attention inside a sliding window, in blocks. ``q``, ``k``, ``v`` (N, L * G, heads, dh): L positions of G tokens each,
    position-major; ``bias`` (heads, n) a score per distance. A token of position t sees every token of positions t - n + 1 .. t.
    Every block of n positions is a query set against the keys of [the previous block, itself]: memory O(L G x 2 n G), exact."""
    import torch
    import torch.nn.functional as Fn
    N, LG, heads, dh = q.shape
    L = LG // G
    bn = min(n, L)                                                      # a sequence shorter than the window is one block
    nb = -(-L // bn)
    pad = nb * bn * G - LG
    if pad:
        q, k, v = (Fn.pad(t, (0, 0, 0, 0, 0, pad)) for t in (q, k, v))
    tq = torch.arange(bn, device=q.device).repeat_interleave(G) + bn
    tk = torch.arange(2 * bn, device=q.device).repeat_interleave(G)
    rel = tq[:, None] - tk[None, :]
    ok = (rel >= 0) & (rel < n)
    b = bias[:, rel.clamp(0, n - 1)].float()                            # (heads, bn G, 2 bn G)
    ninf = torch.full_like(b, float("-inf"))
    mask = torch.where(ok[None], b, ninf)
    m0 = torch.where((ok & (tk >= bn)[None, :])[None], b, ninf)         # the first block has no previous block
    qb = q.view(N, nb, bn * G, heads, dh).permute(0, 1, 3, 2, 4)        # (N, nb, heads, bn G, dh)

    def with_prev(t):                                                   # the keys of [the previous block, this block]
        t = t.view(N, nb, bn * G, heads, dh)
        prev = torch.cat([torch.zeros_like(t[:, :1]), t[:, :-1]], dim=1)
        return torch.cat([prev, t], dim=2).permute(0, 1, 3, 2, 4)       # (N, nb, heads, 2 bn G, dh)
    kb, vb = with_prev(k), with_prev(v)
    y0 = Fn.scaled_dot_product_attention(qb[:, 0], kb[:, 0], vb[:, 0], attn_mask=m0[None].to(q.dtype))
    if nb > 1:
        y1 = Fn.scaled_dot_product_attention(qb[:, 1:].reshape(N * (nb - 1), heads, bn * G, dh), kb[:, 1:].reshape(N * (nb - 1), heads, 2 * bn * G, dh),
                                             vb[:, 1:].reshape(N * (nb - 1), heads, 2 * bn * G, dh), attn_mask=mask[None].to(q.dtype))
        y = torch.cat([y0[:, None], y1.view(N, nb - 1, heads, bn * G, dh)], dim=1)
    else:
        y = y0[:, None]
    return y.permute(0, 1, 3, 2, 4).reshape(N, nb * bn * G, heads * dh)[:, :LG]


def win_attn(n: int, groups: dict, d: int = 64, heads: int = 4, layers: int = 2, joint: bool = False):
    """``groups`` {input name: its width}. Body i at position t sees the four bodies at positions t - n + 1 .. t.
    AXIAL (the default): a layer is attention along TIME inside the window, per body (weights shared by the bodies), then attention
    ACROSS the bodies at the position, then a two-layer map; two layers, so a body's score reads every body's window. ``joint``: one
    attention over the window x the bodies at once (PIMIX 4.4's form): four times the keys per query."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    dh = d // heads

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.q, self.k, self.v, self.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
            self.bias = nn.Parameter(torch.zeros(heads, n))                 # per head, per distance 0 .. n - 1
            self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
            if not joint:
                self.bq, self.bk, self.bv, self.bo = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
                self.lnb = nn.LayerNorm(d)

        def forward(self, e):                                               # (B, L, M, d)
            B, L, Mm, _ = e.shape
            if joint:
                q, k, v = (m(e).view(B, L * Mm, heads, dh) for m in (self.q, self.k, self.v))
                z = self.ln1(e + self.o(window_attention(q, k, v, self.bias, n, Mm).view(B, L, Mm, d)))
            else:
                x = e.transpose(1, 2).reshape(B * Mm, L, d)                  # a sequence per body
                q, k, v = (m(x).view(B * Mm, L, heads, dh) for m in (self.q, self.k, self.v))
                y = window_attention(q, k, v, self.bias, n, 1).view(B, Mm, L, d).transpose(1, 2)
                z = self.ln1(e + self.o(y))
                t = z.reshape(B * L, Mm, d)                                  # the bodies of a position
                q, k, v = (m(t).view(B * L, Mm, heads, dh).transpose(1, 2) for m in (self.bq, self.bk, self.bv))
                y = Fn.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L, Mm, d)
                z = self.lnb(z + self.bo(y))
            return self.ln2(z + self.ff(z))

    class WinAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.n, self.d, self.heads, self.n_layers, self.groups, self.joint = n, d, heads, layers, dict(groups), joint
            self.inp = nn.ModuleDict({g: nn.Linear(w, d) for g, w in groups.items()})
            self.flag = nn.Parameter(torch.zeros(2, d))
            self.ln0 = nn.LayerNorm(d)
            self.layers = nn.ModuleList([Layer() for _ in range(layers)])
            self.out = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 1))
            nn.init.zeros_(self.out[2].weight)
            nn.init.zeros_(self.out[2].bias)

        def forward(self, feats: dict):                                     # {name: (B, L, M, width)} -> (B, L, M)
            e = sum(self.inp[g](feats[g]) for g in self.groups)
            Mm = e.shape[2]
            e = self.ln0(e + torch.cat([self.flag[:1], self.flag[1:].expand(Mm - 1, -1)]))
            for layer in self.layers:
                e = layer(e)
            return self.out(torch.cat([e, e.mean(dim=2, keepdim=True).expand_as(e)], dim=-1)).squeeze(-1)
    return WinAttn()


def corr_net(n_in: int, d: int, r: int, ctx: int, M: int = 4, d_emb: int = 1024):
    import torch
    import torch.nn as nn

    class Corr(nn.Module):
        """Weights per token (a GRU, as the recurrent combiner) and a correction of the union tokens' mixed log-probabilities."""

        def __init__(self):
            super().__init__()
            self.d, self.r = d, r
            self.seq = seq_comb(n_in, "gru", d, 1)
            self.zs = nn.Linear(4 * d + ctx, 32)                            # the state the candidate network sees
            self.zp = nn.Linear(4 * d + ctx, r)                             # the rank-r product: the state's side ...
            self.ep = nn.Linear(d_emb, r, bias=False)                       # ... and the candidate's side, on its frozen output embedding
            self.cand = nn.Sequential(nn.Linear(2 * M + 2 + 32, 64), nn.SiLU(), nn.Linear(64, 1))
            for layer in (self.cand[2], self.zp):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

        def forward(self, x, ctx_, lp, ulp, uid, yu, E, base=None):
            """x (B, L, M, F), ctx_ (B, L, ctx), lp (B, L, M), ulp (B, L, M, U), uid (B, L, U) (-1 = none), yu (B, L) (-1 = the true
            token is not in the union), E (V, d_emb) -> (the log-probability of the true token (B, L), log-weights (B, L, M))."""
            u, z = self.seq(x, with_state=True)
            logw = torch.log_softmax(u if base is None else base + u, dim=-1)
            mix_y = torch.logsumexp(logw + lp, dim=-1)
            ok = uid >= 0
            mix_u = torch.logsumexp(logw[..., None] + ulp, dim=2)                            # (B, L, U)
            pool = torch.cat([z.mean(dim=2), z.max(dim=2).values, ctx_], dim=-1)             # (B, L, 4 d + ctx)
            cf = torch.cat([ulp.transpose(2, 3) / 5.0, mix_u[..., None] / 5.0, ((ulp.max(dim=2).values - ulp.min(dim=2).values) / 5.0)[..., None], logw[:, :, None, :].expand(-1, -1, uid.shape[-1], -1),
                            self.zs(pool)[:, :, None, :].expand(-1, -1, uid.shape[-1], -1)], dim=-1)
            delta = self.cand(cf).squeeze(-1) + (self.zp(pool)[:, :, None, :] * self.ep(E[uid.clamp(min=0)].float())).sum(dim=-1)
            delta = torch.where(ok, delta.clamp(-8, 8), torch.zeros_like(delta))
            grow = (mix_u.exp() * torch.expm1(delta) * ok).sum(dim=-1)                       # the change of the total mass
            dy = torch.gather(delta, 2, yu.clamp(min=0)[..., None]).squeeze(-1) * (yu >= 0)
            return mix_y + dy - torch.log1p(grow.clamp(min=-0.999999)), logw
    return Corr()


def cost(spec: str, net, M: int = 4, ctx: int = 64, d_model: int = 1024) -> dict:
    """What a design adds at decode time, per token: weights, the state it keeps and reads (float16 bytes), multiply-adds."""
    w = sum(p.numel() for p in net.parameters())
    mats = sum(p.numel() for p in net.parameters() if p.dim() > 1)
    kind = spec.split(":")[0].replace("attnj", "attn")
    out = {"weights": int(w), "weight_bytes_float16": int(2 * w)}
    if kind in ("gru", "mamba", "corr"):
        s = net.seq if kind == "corr" else net
        if s.kind == "gru":
            state = s.n_layers * s.d * M
        else:
            state = sum((mx.conv_dim * (mx.d_conv - 1) + mx.n_heads * mx.headdim * mx.d_state) * M for mx in s.mix)
        mac = sum(p.numel() for p in s.parameters() if p.dim() > 1) * M + ctx * d_model
        if kind == "corr":
            U = 4 * M
            mac += U * (net.ep.weight.numel() + sum(p.numel() for p in net.cand.parameters() if p.dim() > 1)) + net.zs.weight.numel() + net.zp.weight.numel()
            out["reads_output_embedding_rows"] = U
        out.update(state_values=int(state), state_bytes_float16=int(2 * state), multiply_adds_per_token=int(mac))
    elif kind == "attn":
        d, n, L = net.d, net.n, net.n_layers
        state = L * n * M * d * 2                                              # keys and values of the trailing n positions x M bodies, per layer (both forms)
        mac = 0
        for g, wd in net.groups.items():
            mac += M * (d_model if g in D_HID else wd) * d                       # the hidden vector's map folds the reduction: 1,024 -> d
        if net.joint:
            per_layer = M * (n * M) * d * 2 + M * (4 * d * d + 4 * d * d)        # scores and the weighted sum over n x M keys; q, k, v, o; the two-layer map
        else:
            per_layer = M * n * d * 2 + M * M * d * 2 + M * (8 * d * d + 4 * d * d)   # along time (n keys), across the bodies (M keys); two sets of q, k, v, o; the map
        mac += L * per_layer + M * (2 * d * d + d) + (ctx * d_model if "ev" in net.groups else 0)
        out.update(state_values=int(state), state_bytes_float16=int(2 * state), multiply_adds_per_token=int(mac), window=n)
    out["matrix_weights"] = int(mats)
    return out


# ── the study ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
class Data:
    """One role's tokens (fit or eval): the baseline's features on the device, the study's on the CPU."""

    def __init__(self, s3, label: str, role: str, meta: dict, choice, stats, dev, log, hid: str = "", draw: int = 0, agree: bool = False, want_logit: bool = True, lstats=None):
        import torch
        from soma_bptt.grow import combiner2 as c2
        from soma_bptt.grow.library import ranges_index
        from pi_harness.mix import ceil as Z
        stag = C.seed_tag(meta["seed"])
        sets = [C.load_set(s3, sp) for sp in meta[role].split(",")]
        D = Z.cat_sets(sets, [C.turns_of(S) for S in sets])
        n_all = np.diff(D["off"])
        F = load_feats(s3, label, role, hid, draw, log)
        segs = F["segs"]
        assert np.array_equal(F["tok"], ranges_index(D["off"][segs], n_all[segs])), "the shards do not hold whole segments of this cut"
        if draw:
            keep = segs % draw == 0
            F = narrow(F, np.flatnonzero(np.repeat(keep, n_all[segs])), segs[keep])
            segs = F["segs"]
        self.D, self.segs, self.tok = D, segs, F["tok"]
        self.whole = [bool(np.isin(np.flatnonzero((D["spec"] == i) & (n_all > 0)), segs).all()) for i in range(len(D["specs"]))]      # every scored segment of the set is here
        self.n = n_all[segs]
        self.off = np.concatenate([[0], np.cumsum(self.n)])
        self.T, self.S = int(self.tok.size), int(segs.size)
        self.spec_of_seg = D["spec"][segs]
        read = int(meta["read"])
        self.count_np = (D["pos"][self.tok] - np.repeat(D["seg_start"][segs], self.n)) >= read if read > 0 else np.ones(self.T, dtype=bool)
        self.read = read
        self.lw = choice[f"lw_{role}"][segs].astype(np.float32)
        G = {"lp": F["lp"].T.astype(np.float32), "ent": F["ent"].T.astype(np.float32), "lmax": F["topv"][:, :, 0].T.astype(np.float32)}
        if agree:
            G["top"], G["l2"] = F["top1"].T.astype(np.float64), F["topv"][:, :, 1].T.astype(np.float32)
        if stats is None:                                                # the statistics of the features: 2,000 training segments, as mix/comb.py
            held = np.random.default_rng(0).random(D["S"] if "S" in D else n_all.size)[segs] < HELD
            cand = np.flatnonzero(~held & (self.n > 0))
            sg = np.sort(np.random.default_rng(1).choice(cand, size=min(cand.size, 2000), replace=False))
            raw = c2.build(G["lp"], self.lw, self.off, dev, G, segments=sg)["X"]
            raw = raw.reshape(-1, raw.shape[-1])
            stats = (raw.mean(dim=0), raw.std(dim=0).clamp(min=1e-3))
            del raw
        self.stats = stats
        b = c2.build(G["lp"], self.lw, self.off, dev, G, stats)
        self.X, self.bayes = b["X"], b["bayes"]
        self.lp = torch.as_tensor(G["lp"].T.copy(), device=dev)
        self.count = torch.as_tensor(self.count_np, device=dev)
        hs = np.concatenate([np.asarray(C.load_hid(s3, sp, stag)) for sp in D["specs"]])
        self.H = torch.as_tensor(np.ascontiguousarray(hs[self.tok]), device=dev)
        del hs
        self.lw_tok = torch.as_tensor(np.repeat(self.lw, self.n, axis=0), device=dev)
        self.cpu = {"ulp": torch.from_numpy(F["ulp"]), "uid": torch.from_numpy(F["uid"]), "yu": torch.from_numpy(F["yu"])}
        if want_logit:
            first = np.zeros(self.T, dtype=bool)
            first[self.off[:-1][self.n > 0]] = True
            self.cpu["logit"], lstats = logit_features(F, np.repeat(self.lw, self.n, axis=0), first, dev, lstats)
        self.lstats = lstats
        for k in ("hid", "hraw"):
            if k in F:
                self.cpu[k] = torch.from_numpy(F[k])
        self.dev = dev
        self.base = {}                                                   # name -> (T, M) log-weights on the device

    def feats(self, j, groups) -> dict:
        """``j`` (B, L) rows on the device -> {group: (B, L, M, width) float}; ev = the 33 evidence features."""
        import torch
        out = {}
        jc = None
        for g in groups:
            if g == "ev":
                out[g] = self.X[j].float()[..., :33]
            else:
                jc = j.cpu() if jc is None else jc
                out[g] = self.cpu[g][jc].to(self.dev, non_blocking=True).float()
        return out

    def seq_x(self, j):
        import torch
        x = self.X[j].float()[..., :33]
        return torch.cat([x, self.H[j].float().unsqueeze(-2).expand(*x.shape[:-1], self.H.shape[1])], dim=-1)


def parse(spec: str) -> dict:
    stacked = spec.endswith("+g")
    p = (spec[:-2] if stacked else spec).split(":")
    if p[0] == "c2":
        return {"kind": "c2", "variant": ":".join(p[1:]), "stacked": False}
    if p[0] in ("gru", "mamba"):
        return {"kind": p[0], "d": int(p[1]), "layers": int(p[2]) if len(p) > 2 else 1, "stacked": stacked}
    if p[0] in ("attn", "attnj"):
        return {"kind": "attn", "joint": p[0] == "attnj", "groups": p[1].split("+"), "n": int(p[2]), "layers": int(p[3]) if len(p) > 3 else 2, "d": int(p[4]) if len(p) > 4 else 64, "stacked": stacked}
    if p[0] == "corr":
        return {"kind": "corr", "d": int(p[1]), "r": int(p[2]) if len(p) > 2 else 32, "stacked": stacked}
    raise ValueError(spec)


class Design:
    def __init__(self, spec: str, n_ctx: int, dev, E=None):
        self.spec, self.p, self.dev, self.E = spec, parse(spec), dev, E
        p = self.p
        if p["kind"] in ("gru", "mamba"):
            self.net = seq_comb(33 + n_ctx, p["kind"], p["d"], p["layers"], zero_out=p["stacked"])
        elif p["kind"] == "attn":
            self.net = win_attn(p["n"], {g: (33 if g == "ev" else N_LOGIT if g == "logit" else D_HID[g]) for g in p["groups"]}, d=p["d"], layers=p["layers"], joint=p["joint"])
        elif p["kind"] == "corr":
            self.net = corr_net(33 + n_ctx, p["d"], p["r"], n_ctx, d_emb=int(E.shape[1]))
        self.net.to(dev)
        self.amp = p["kind"] in ("attn", "mamba") and str(dev).startswith("cuda")       # bf16, as the bodies run
        self.hist = []
        self.pad = CHUNK if p["kind"] == "mamba" else 1

    def budget(self) -> int:
        p = self.p
        if p["kind"] == "attn":
            return 4096 if p["n"] > 256 and p["joint"] else 8192 if p["n"] > 256 else 16384
        if p["kind"] == "mamba":
            return 32768 if p["d"] * p["layers"] <= 512 else 8192
        if p["kind"] == "corr":
            return 16384
        return max(8192, 120_000 * 48 // max(48, p["d"] * p["layers"] * (2 if p["kind"] == "mamba" else 1)))

    def lr(self) -> float:
        if self.p["kind"] == "mamba" and self.p["d"] * self.p["layers"] > 512:
            return 3e-4                                                  # 1e-3 broke the 4-layer 384-wide one after its first epoch (held-out 1.79 -> 1.87, 2026-11-30)
        return 2e-3 if self.p["kind"] in ("gru", "corr") else 1e-3

    def mix(self, Dt: Data, j):
        """(the log-probability of the true token (B, L), the seed's weight (B, L)) at the rows ``j`` (B, L), on the device."""
        import torch
        p = self.p
        lpb = Dt.lp[j]
        base = Dt.base["gru"][j] if p["stacked"] else None
        if p["kind"] == "corr":
            jc = j.cpu()
            g = lambda k: Dt.cpu[k][jc].to(self.dev)                     # noqa: E731
            m, logw = self.net(Dt.seq_x(j), Dt.H[j].float(), lpb, g("ulp").float(), g("uid").long(), g("yu").long(), self.E, base)
            return m, logw[..., 0].exp()
        if p["kind"] == "attn":
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                u = self.net(Dt.feats(j, p["groups"]))
            base = base if base is not None else Dt.lw_tok[j]            # alone, the attention corrects the router's weights
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                u = self.net(Dt.seq_x(j))
        logw = torch.log_softmax(u.float() if base is None else base + u.float(), dim=-1)
        return torch.logsumexp(logw + lpb, dim=-1), logw[..., 0].exp()

    def fit(self, Dt: Data, tr: np.ndarray, va: np.ndarray, epochs: int, log=print) -> float:
        import torch
        torch.manual_seed(0)
        trb, vab = batches(Dt.off, tr, self.budget(), self.pad), batches(Dt.off, va, self.budget(), self.pad)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr(), weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr(), total_steps=max(1, epochs * len(trb)), pct_start=0.1)
        best, best_sd = float("inf"), None
        rng = np.random.default_rng(0)
        t0, seen = time.time(), 0
        for e in range(epochs):
            self.net.train()
            tot, cnt = 0.0, 0
            for bi in rng.permutation(len(trb)):
                idx = torch.as_tensor(trb[bi], device=self.dev)
                j = idx.clamp(min=0)
                w = (idx >= 0) & Dt.count[j]
                c = int(w.sum())
                if c:
                    m, _ = self.mix(Dt, j)
                    loss = -(m * w).sum() / c
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                    opt.step()
                    tot += float(loss.detach()) * c
                    cnt += c
                sched.step()
            v = self.held(Dt, vab)
            seen += cnt
            self.hist.append({"epoch": e + 1, "train": tot / max(1, cnt), "held": v, "tokens": seen, "seconds": time.time() - t0})
            if not math.isfinite(v):
                raise FloatingPointError(f"{self.spec}: the held-out loss is not finite at epoch {e + 1}")
            if v < best:
                best, best_sd = v, {k: t.detach().clone() for k, t in self.net.state_dict().items()}
            log(f"    {self.spec} epoch {e + 1}: train {tot / max(1, cnt):.4f}, held-out {v:.4f} ({time.time() - t0:.0f}s)")
        self.net.load_state_dict(best_sd)
        self.net.eval()
        return best

    def held(self, Dt: Data, vab: list) -> float:
        import torch
        self.net.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for b in vab:
                idx = torch.as_tensor(b, device=self.dev)
                j = idx.clamp(min=0)
                w = (idx >= 0) & Dt.count[j]
                m, _ = self.mix(Dt, j)
                tot += float(-(m * w).sum())
                cnt += int(w.sum())
        return tot / max(1, cnt)

    def tokens(self, Dt: Data):
        """(T,) the log-probability of every token, (T,) the seed's weight."""
        import torch
        out, w0 = torch.zeros(Dt.T, device=self.dev), torch.zeros(Dt.T, device=self.dev)
        self.net.eval()
        with torch.no_grad():
            for b in batches(Dt.off, np.arange(Dt.S), self.budget(), self.pad):
                idx = torch.as_tensor(b, device=self.dev)
                j = idx.clamp(min=0)
                m, s = self.mix(Dt, j)
                ok = idx >= 0
                out[j[ok]], w0[j[ok]] = m[ok].float(), s[ok].float()
        return out, w0


def em_segments(lp, count, off: np.ndarray, iters: int = 40):
    """(T,) the mixture under the best fixed weights of every segment (hindsight), fitted on the segment's tokens that count."""
    import torch
    n = np.diff(off)
    unit = torch.as_tensor(np.repeat(np.arange(n.size), n), device=lp.device)
    M = lp.shape[1]
    lw = torch.full((n.size, M), -math.log(M), device=lp.device)
    c = count.float()[:, None]
    for _ in range(iters):
        r = torch.softmax(lp + lw[unit], dim=1) * c
        w = torch.zeros((n.size, M), device=lp.device).index_add_(0, unit, r)
        lw = torch.log((w / w.sum(1, keepdim=True).clamp(min=1e-9)).clamp(min=1e-12))
    return torch.logsumexp(lp + lw[unit], dim=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--specs", default="")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--attn_epochs", type=int, default=10)
    ap.add_argument("--base_epochs", type=int, default=8, help="the baseline's epochs (mix/comb.py: 8)")
    ap.add_argument("--agree", type=int, default=0, help="1 = the agreement features of combiner2 too (c2:rich+conf+agree+hid:gru:192)")
    ap.add_argument("--draw", type=int, default=0, help="only the segments whose number is a multiple of this (the ones with raw hidden vectors)")
    ap.add_argument("--choice_label", default="", help="the label whose stored choice is used (default: --label)")
    ap.add_argument("--share", type=float, default=1.0, help="train on this share of the training segments (the data axis)")
    a = ap.parse_args(argv)
    import torch
    from pi_harness import store
    from pi_harness.mix.attn import mem_note
    from pi_harness.mix.comb import comb_logw
    from soma_bptt.grow import combiner2 as c2
    s3, rs = store.mine(), store.research()
    W = C.work()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log = lambda s: print(s, flush=True)                                          # noqa: E731
    t00 = time.time()
    f = W / "cfeat" / a.label / "choice.npz"
    f.parent.mkdir(parents=True, exist_ok=True)
    s3.client.download_file(s3.bucket, s3.key(f"mix/cfeat/{a.choice_label or a.label}/choice.npz"), str(f))
    with np.load(f) as z:
        choice = {k: z[k] for k in ("lw_fit", "lw_eval", "ch_fit", "ch_eval")}
        meta, wfix = json.loads(str(z["meta"])), float(z["wfix"])
    nm = f"{a.label}_{meta['choice'].replace(':', '-').replace('@', '-').replace('/', '-')}_cs-{a.tag}"
    if store.exists(s3, f"mix/comb/{nm}.json"):
        log(f"[cstudy] mix/comb/{nm}.json is there already")
        return 0
    specs = [x for x in a.specs.split(",") if x]
    kinds = [parse(sp) for sp in specs]
    hid = "hraw" if any("hraw" in p.get("groups", []) for p in kinds) else "hid" if any("hid" in p.get("groups", []) for p in kinds) else ""
    if hid == "hraw" and any("hid" in p.get("groups", []) for p in kinds):
        hid = "both"
    want_logit = any("logit" in p.get("groups", []) for p in kinds)
    res = {"label": a.label, "meta": meta, "specs": specs, "epochs": a.epochs, "attn_epochs": a.attn_epochs, "draw": a.draw, "share": a.share, "held_share": HELD}

    def data(role, stats=None, lstats=None):
        if hid == "both":                                                # the draw: the reduced vectors and the raw ones of the same rows
            Dt = Data(s3, a.label, role, meta, choice, stats, dev, log, "hid", a.draw, bool(a.agree), want_logit, lstats)
            Fr = load_feats(s3, a.label, role, "hraw", a.draw, log)
            assert Fr["hraw"].shape[0] == Dt.T
            Dt.cpu["hraw"] = torch.from_numpy(Fr["hraw"])
            return Dt
        return Data(s3, a.label, role, meta, choice, stats, dev, log, hid, a.draw, bool(a.agree), want_logit, lstats)
    Fi = data("fit")
    held = np.random.default_rng(0).random(Fi.D["off"].size - 1)[Fi.segs] < HELD   # whole SEGMENTS are held out: the split of mix/comb.py
    tr_seg, va_seg = np.flatnonzero(~held), np.flatnonzero(held)
    if a.share < 1.0:
        tr_seg = np.sort(np.random.default_rng(2).permutation(tr_seg)[:max(1, int(round(a.share * tr_seg.size)))])
    hk = torch.as_tensor(np.repeat(held, Fi.n), device=dev) & Fi.count
    trk = torch.as_tensor(np.repeat(np.isin(np.arange(Fi.S), tr_seg), Fi.n), device=dev) & Fi.count
    res["train_tokens"], res["train_segments"] = int(trk.sum()), int(tr_seg.size)
    res["held_out"] = {"tokens": int(hk.sum()), "segments": int(va_seg.size), "seed": float(-Fi.lp[hk, 0].double().mean()),
                       "router": float(-torch.logsumexp(Fi.lw_tok + Fi.lp, dim=-1)[hk].double().mean()), "bayes": float(-Fi.bayes[hk].double().mean()),
                       "token_oracle": float(-Fi.lp.max(dim=-1).values[hk].double().mean()), "segment_weights": float(-em_segments(Fi.lp, Fi.count, Fi.off)[hk].double().mean())}
    log(f"[cstudy] {nm}: {res['train_tokens']:,} training tokens in {tr_seg.size:,} segments, {res['held_out']['tokens']:,} held out: {res['held_out']} ({time.time() - t00:.0f}s; {mem_note()})")

    # the baseline: the research's recurrent combiner, unchanged
    Fn = int(Fi.X.shape[-1])
    c2specs = [BASE] + [p["variant"] for p in kinds if p["kind"] == "c2" and p["variant"] != BASE]
    fitted, costs, hist = {}, {}, {}
    for v in c2specs:
        t0 = time.time()
        cmb = c2.Combiner(v, Fn, int(Fi.H.shape[1]))
        best = cmb.fit(Fi.X, Fi.lp, Fi.off, tr_seg, va_seg, Fi.count, a.base_epochs, log=log, H=Fi.H)
        fitted["c2:" + v] = cmb
        res["held_out"]["c2:" + v] = best
        hist["c2:" + v] = cmb.history
        costs["c2:" + v] = cmb.cost(members=4)
        log(f"[cstudy] c2:{v}: held-out {best:.4f} ({time.time() - t0:.0f}s)")
    Fi.base["gru"] = comb_logw(fitted["c2:" + BASE], Fi.X, Fi.lp, Fi.off, Fi.H)
    E = None
    if any(p["kind"] == "corr" for p in kinds):                           # the frozen output embedding every body shares
        from pi_harness.train.post import pull_parent
        pull_parent(rs)
        sd = torch.load(C.PARENT_DIR / "master.pt", map_location="cpu")
        key = next(k for k in sd if k.endswith("embed.weight"))
        E = sd[key].half().to(dev)
        del sd
    from soma_bptt.model import mamba2 as m2
    log(f"[cstudy] Mamba-2 kernels: mamba_ssm {'present' if m2.HAVE_MAMBA_SSM else 'ABSENT (' + m2.MAMBA_IMPORT_ERROR[:120] + '): the pure PyTorch scan runs'}")
    designs = {}
    for sp, p in zip(specs, kinds):
        if p["kind"] == "c2":
            continue
        t0 = time.time()
        try:
            dz = Design(sp, int(Fi.H.shape[1]), dev, E)
            best = dz.fit(Fi, tr_seg, va_seg, a.attn_epochs if p["kind"] == "attn" else a.epochs, log)
        except Exception as ex_:  # noqa: BLE001      (one design must not lose the others)
            import traceback
            res.setdefault("errors", {})[sp] = traceback.format_exc()[-2000:]
            log(f"[cstudy] {sp} FAILED: {type(ex_).__name__}: {str(ex_)[:300]}")
            torch.cuda.empty_cache()
            continue
        designs[sp] = dz
        res["held_out"][sp] = best
        hist[sp] = dz.hist
        costs[sp] = cost(sp, dz.net)
        log(f"[cstudy] {sp}: held-out {best:.4f}, {costs[sp]} ({time.time() - t0:.0f}s; {mem_note()})")
        torch.cuda.empty_cache()
    res["history"], res["cost"] = hist, costs
    stats, lstats = Fi.stats, Fi.lstats
    del Fi
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    Ev = data("eval", stats, lstats)
    Ev.base["gru"] = comb_logw(fitted["c2:" + BASE], Ev.X, Ev.lp, Ev.off, Ev.H)
    spec_tok = torch.as_tensor(Ev.spec_of_seg[np.repeat(np.arange(Ev.S), Ev.n)], device=dev)
    full_sets = {i for i, w_ in enumerate(Ev.whole) if w_}
    kind_tok = torch.as_tensor(Ev.D["kind"][Ev.segs][np.repeat(np.arange(Ev.S), Ev.n)], device=dev)
    rows = {}

    def put(name: str, m, w0=None, extra: dict = None):
        full = torch.where(Ev.count, m, Ev.lp[:, 0]) if Ev.read > 0 else m           # the research's convention: the seed alone before the router's read
        r = dict({"loss": float(-full.double().mean()), "by_set": {}}, **(extra or {}))
        for i, sp in enumerate(Ev.D["specs"]):
            k_ = spec_tok == i
            if not k_.any():
                continue
            r["by_set"][sp] = {"all": float(-full[k_].double().mean()), "after": float(-m[k_ & Ev.count].double().mean()), "tokens": int(k_.sum()), "whole_set": i in full_sets}
            if not sp.startswith("research:"):                           # pi text: by kind of session too (chat, long answers, memory chats, pi tool sessions)
                r["by_set"][sp]["by_kind"] = {C.KINDS[int(q)][0]: {"loss": float(-full[k_ & (kind_tok == q)].double().mean()), "tokens": int((k_ & (kind_tok == q)).sum())}
                                              for q in torch.unique(kind_tok[k_]).tolist()}
            if w0 is not None:
                r["by_set"][sp]["seed_weight"] = float(w0[k_ & Ev.count].double().mean())
            if sp.endswith(":AA-dev") and i in full_sets:
                from soma_bptt.grow import aa_target
                arr = np.zeros(Ev.D["spec_len"][i], dtype=np.float32)
                arr[Ev.D["spec_pos"][i][Ev.tok[k_.cpu().numpy()] - int(Ev.D["spec_tok"][i])]] = full[k_].float().cpu().numpy()
                r["by_set"][sp]["aa_index"] = float(aa_target.index_loss(Ev.D["dirs"][i], arr)["index_weighted"]["loss_tasks"])
        rows[name] = r
        log(f"[cstudy] eval {name}: " + ", ".join(f"{k_} {v_['all']:.4f}" + (f" (AA proxy {v_['aa_index']:.4f})" if "aa_index" in v_ else "") for k_, v_ in r["by_set"].items()))
    put("seed", Ev.lp[:, 0])
    put("router", torch.logsumexp(Ev.lw_tok + Ev.lp, dim=-1))
    k = Ev.lp.shape[1] - 1
    put("fixed", torch.logsumexp(torch.tensor([math.log(wfix)] + [math.log((1 - wfix) / k)] * k, device=dev)[None] + Ev.lp, dim=-1), extra={"seed_weight": wfix})
    put("bayes", Ev.bayes)
    put("segment_weights", em_segments(Ev.lp, Ev.count, Ev.off))
    put("token_oracle", Ev.lp.max(dim=-1).values)
    res["true_token_in_union"] = float((Ev.cpu["yu"] >= 0).float().mean())
    for name, cmb in fitted.items():
        m, w0 = cmb.tokens(Ev.X, Ev.lp, Ev.off, H=Ev.H, seed_weight=True)
        put(name, m, w0)
    for sp, dz in designs.items():
        try:
            m, w0 = dz.tokens(Ev)
            put(sp, m, w0)
        except Exception as ex_:  # noqa: BLE001
            import traceback
            res.setdefault("errors", {})[sp + " (eval)"] = traceback.format_exc()[-2000:]
            log(f"[cstudy] {sp} FAILED on the eval sets: {type(ex_).__name__}: {str(ex_)[:300]}")
    res["rows"] = rows
    res["eval_tokens"], res["seconds"] = Ev.T, time.time() - t00
    fp = W / f"cstudy_{nm}.pt"
    torch.save({"stats": [t.cpu() for t in stats], "logit_stats": None if lstats is None else [t.cpu() for t in lstats], "c2": {k_: v_.state() for k_, v_ in fitted.items()},
                "nets": {sp: {k_: v_.cpu() for k_, v_ in dz.net.state_dict().items()} for sp, dz in designs.items()}, "meta": meta}, fp)
    store.put_new(s3, fp, f"mix/comb/{nm}.pt")
    fj = W / f"cstudy_{nm}.json"
    fj.write_text(json.dumps(res))
    store.put_new(s3, fj, f"mix/comb/{nm}.json")
    log(f"[cstudy] {nm} done in {time.time() - t00:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
