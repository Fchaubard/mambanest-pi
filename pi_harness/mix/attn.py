"""An ATTENTION combiner for the seed and the three paged-in experts (PIMIX.md, the design comparison).

François's design (SOMA_LADDER_PLAN_v1_STE.md, section 4.3 item 8, a planned run; no code and no measured result of it was found in
SOMA-Research): "sliding-window attention over the trailing n in {64, 256} positions x 4 slots' pre-head hidden vectors, residual to
the softmax sum". Built here from that sentence:

  input     for every scored token t and member i (the seed, then the router's three): the member's final hidden state BEFORE the
            output layer (1,024 numbers), the vector its prediction of token t is read from. Nothing of token t itself.
  network   one linear map 1,024 -> d shared by the members, a seed/expert flag, ONE causal attention layer (4 heads): the vector of
            (t, i) looks at the vectors of all four members at positions t - n + 1 .. t (a learned bias per distance), then a small
            two-layer head gives one score per member (with the mean over the members as context).
  output    the scores are ADDED to the baseline's log-weights; the mixture's weights are the softmax. The last layer starts at zero:
            training starts exactly at the baseline.
Variants (name: inputs, baseline):
  hid:n          hidden vectors only; the router's fixed weights                        (the design as written)
  hid+ev:n       hidden vectors and the 33 evidence features of ``grow.combiner2`` (how well each member predicted the earlier
                 tokens, how sure it is now); the router's fixed weights
  gru+hid+ev:n   the same inputs; the baseline is the trained recurrent combiner ``rich+conf+hid:gru:192`` (my variant: the
                 attention corrects the recurrent combiner instead of replacing it)
With attention in the combiner the SYSTEM is no longer attention-free, though every body still is.

The hidden vectors are not cached anywhere (8 KB per token and member): ``extract`` runs the seed and every chosen expert once over a
draw of the segments and writes them to a file on the node's disk."""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

D_IN = 1024


def memory() -> dict:
    """GB: this process, what is free on the machine, the container's limit and use, the pages waiting for the disk (Linux; {} elsewhere)."""
    out = {}
    try:
        mi = {ln.split(":")[0]: int(ln.split()[1]) / 1048576 for ln in open("/proc/meminfo") if ln.split()[1].isdigit()}
        out = {"free": mi.get("MemAvailable", 0.0), "dirty": mi.get("Dirty", 0.0) + mi.get("Writeback", 0.0)}
        for ln in open("/proc/self/status"):
            if ln.startswith("VmRSS"):
                out["rss"] = int(ln.split()[1]) / 1048576
        for lim, cur in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                         ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
            if Path(lim).exists():
                v = Path(lim).read_text().strip()
                if v.isdigit() and int(v) < 1 << 50:
                    out["limit"], out["used"] = int(v) / 2 ** 30, int(Path(cur).read_text()) / 2 ** 30
                break
    except Exception:  # noqa: BLE001
        pass
    return out


def room() -> float:
    """GB that can still be taken (the smaller of the machine's free memory and the container's)."""
    m = memory()
    return min(m.get("free", 1e9), m["limit"] - m["used"] if "limit" in m else 1e9)


def mem_note() -> str:
    return ", ".join(f"{k} {v:.0f} GB" for k, v in memory().items())


def extract(D: dict, ch, segs: np.ndarray, load_seed, load_expert, used_names: dict, path: Path, dev, log=print) -> tuple:
    """The members' pre-head hidden vectors at the scored tokens of the segments ``segs`` (ascending): (T_sub, 1 + k, 1,024) float16,
    and ``tok`` (T_sub,) the set's token index of every row. ``ch`` (S, k) the choice (a tensor).
    The array is held IN MEMORY when it fits with 24 GB to spare, else it is a memmap at ``path``. 2026-11-29: the research run wrote a
    21 GB memmap in scattered pieces (an expert's rows are spread over the file) and its node stopped answering between the 16th and the
    32nd expert, four times on four machines; every progress line now says the memory."""
    import torch
    from soma_bptt.grow.library import ranges_index
    from pi_harness.mix.score import score_scored
    n = np.diff(D["off"])
    tok = ranges_index(D["off"][segs], n[segs])
    row0 = np.concatenate([[0], np.cumsum(n[segs])])
    chn = ch.cpu().numpy()[segs]
    k = chn.shape[1]
    path.parent.mkdir(parents=True, exist_ok=True)
    shape = (int(tok.size), 1 + k, D_IN)
    need = shape[0] * shape[1] * shape[2] * 2 / 2 ** 30
    in_ram = need + 24 < room()
    log(f"[attn] {shape[0]:,} tokens x {shape[1]} members = {need:.1f} GB, {'in memory' if in_ram else 'a memmap at ' + str(path)} ({mem_note()})")
    mm = np.zeros(shape, dtype=np.float16) if in_ram else np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=shape)
    t0 = time.time()

    def run(model, which: np.ndarray, slot: int) -> None:
        """``which``: indices into ``segs``."""
        if not which.size:
            return
        sg = segs[which]
        sub = {"tokens": D["tokens"], "mask": D["mask"], "seg_start": D["seg_start"][sg], "seg_len": D["seg_len"][sg], "pos": D["pos"][ranges_index(D["off"][sg], n[sg])]}
        rows = ranges_index(row0[which], n[sg])

        def put(h, j):
            mm[rows[j], slot] = h.half().cpu().numpy()
        score_scored(model, sub, dev, on_h=put, stats=False)
    m = load_seed()
    run(m, np.arange(segs.size), 0)
    del m
    used = np.unique(chn)
    fetch = getattr(load_expert, "fetch", None)
    if fetch is not None:                                             # the snapshots of every chosen expert, eight at a time (one after another took 45 s each, 2026-11-29)
        from concurrent.futures import ThreadPoolExecutor
        from pi_harness.mix.common import drop_cache

        def get(e):
            drop_cache(fetch(int(e)))                                 # written, and out of the page cache
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(get, used))
        log(f"[attn] {used.size} expert snapshots are on the disk ({time.time() - t0:.0f}s; {mem_note()})")
    for i, e in enumerate(used):
        m = load_expert(int(e))
        if fetch is not None:
            drop_cache(fetch(int(e)))
        for j in range(k):
            run(m, np.flatnonzero(chn[:, j] == e), 1 + j)
        del m
        torch.cuda.empty_cache()
        if (i + 1) % 4 == 0:
            log(f"[attn] hidden vectors: {i + 1} of {used.size} experts read ({time.time() - t0:.0f}s; {mem_note()})")
            if room() < 6:
                raise MemoryError(f"under 6 GB of memory left while the hidden vectors are read ({mem_note()})")
    if not in_ram:
        mm.flush()
    log(f"[attn] hidden vectors of {tok.size:,} tokens x {1 + k} members written ({mm.nbytes / 1e9:.1f} GB, {time.time() - t0:.0f}s)")
    return mm, tok


def make(n: int, feat: int, d: int = 64, heads: int = 4, M: int = 4):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class AttnComb(nn.Module):
        def __init__(self):
            super().__init__()
            self.n, self.heads, self.d = n, heads, d
            self.proj = nn.Linear(D_IN, d)
            self.feat = nn.Linear(feat, d) if feat else None
            self.flag = nn.Parameter(torch.zeros(2, d))
            self.ln0 = nn.LayerNorm(d)
            self.q, self.k, self.v, self.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
            self.bias = nn.Parameter(torch.zeros(heads, n))                 # per head, per distance 0 .. n - 1
            self.ln1 = nn.LayerNorm(d)
            self.out = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 1))
            nn.init.zeros_(self.out[2].weight)
            nn.init.zeros_(self.out[2].bias)
            self._frames = {}

        def frame(self, bn: int, Mm: int, dev):
            """For blocks of ``bn`` positions (``bn`` = n, or the whole sequence when it is shorter): per query and key of the frame
            [previous block, this block] the distance, whether it is inside the window, and whether the key is in this block."""
            if (bn, Mm) not in self._frames:
                tq = torch.arange(bn, device=dev).repeat_interleave(Mm) + bn
                tk = torch.arange(2 * bn, device=dev).repeat_interleave(Mm)
                rel = tq[:, None] - tk[None, :]
                self._frames[(bn, Mm)] = (rel.clamp(0, self.n - 1), (rel >= 0) & (rel < self.n), (tk >= bn)[None, :].expand(bn * Mm, -1).clone())
            return self._frames[(bn, Mm)]

        def forward(self, h, x=None):
            """``h`` (B, L, M, 1024), ``x`` (B, L, M, F) or None -> scores (B, L, M). Position t sees positions t - n + 1 .. t."""
            B, L, Mm, _ = h.shape
            e = self.proj(h)
            if self.feat is not None:
                e = e + self.feat(x)
            flag = torch.cat([self.flag[:1], self.flag[1:].expand(Mm - 1, -1)])
            e = self.ln0(e + flag)
            bn = min(self.n, L)                                             # a sequence shorter than the window is one block (short pi segments: no padding to n)
            nb = -(-L // bn)
            pad = nb * bn - L
            ep = F.pad(e, (0, 0, 0, 0, 0, pad)) if pad else e
            dh = self.d // self.heads
            rel, ok, first = self.frame(bn, Mm, h.device)

            def blocks(t):                                                  # (B, nb, bn M, heads, dh) -> (B nb, heads, bn M, dh)
                return t.view(B, nb, bn * Mm, self.heads, dh).permute(0, 1, 3, 2, 4).reshape(B * nb, self.heads, bn * Mm, dh)
            q, k, v = blocks(self.q(ep)), self.k(ep), self.v(ep)

            def with_prev(t):
                t = t.view(B, nb, bn * Mm, self.heads, dh)
                prev = torch.cat([torch.zeros_like(t[:, :1]), t[:, :-1]], dim=1)
                return torch.cat([prev, t], dim=2).permute(0, 1, 3, 2, 4).reshape(B * nb, self.heads, 2 * bn * Mm, dh)
            k, v = with_prev(k), with_prev(v)
            bias = self.bias[:, rel].float()                                # (heads, bn M, 2 bn M)
            mask = torch.where(ok[None], bias, torch.full_like(bias, float("-inf")))
            m0 = torch.where(first[None], mask, torch.full_like(mask, float("-inf")))
            if nb == 1:
                am = m0[None].to(q.dtype)                                   # (1, heads, bn M, 2 bn M): shared by the batch
            else:
                am = mask[None, None].expand(B, nb, -1, -1, -1).clone()
                am[:, 0] = m0
                am = am.reshape(B * nb, self.heads, bn * Mm, 2 * bn * Mm).to(q.dtype)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=am)
            y = y.view(B, nb, self.heads, bn * Mm, dh).permute(0, 1, 3, 2, 4).reshape(B, nb * bn, Mm, self.d)[:, :L]
            z = self.ln1(e + self.o(y))
            return self.out(torch.cat([z, z.mean(dim=2, keepdim=True).expand_as(z)], dim=-1)).squeeze(-1)
    return AttnComb()


def cost(net, M: int = 4) -> dict:
    """What the combiner adds: its weights, and at decode time the state it keeps and reads for every token."""
    w = sum(p.numel() for p in net.parameters())
    state = net.n * M * net.d * 2                                          # the keys and values of the trailing n positions x M members, after the projection
    return {"weights": int(w), "window": net.n, "state_values": int(state), "state_bytes_float16": int(2 * state), "read_per_token_bytes_float16": int(2 * state),
            "raw_hidden_window_values": net.n * M * D_IN,
            "note": "the keys and values are stored after the 1,024 -> d map, so the decode state is n x 4 x d x 2 values, not n x 4 x 1,024"}


def batches(off: np.ndarray, segs: np.ndarray, budget: int) -> list:
    """Batches of segments of similar length: (B, L) int64 arrays of subset token rows, -1 after a segment's end."""
    n = np.diff(off)
    segs = segs[n[segs] > 0]
    order = segs[np.argsort(-n[segs], kind="stable")]
    out, i = [], 0
    while i < order.size:
        L = int(n[order[i]])
        B = max(1, min(order.size - i, budget // L))
        idx = np.full((B, L), -1, dtype=np.int64)
        for r, s in enumerate(order[i:i + B]):
            idx[r, :n[s]] = np.arange(off[s], off[s + 1])
        out.append(idx)
        i += B
    return out


class Trainer:
    """Several attention combiners trained together on the same batches (the hidden vectors are read from the disk once per batch)."""

    def __init__(self, specs: list, feat: int, dev, lr: float = 1e-3):
        import torch
        self.dev, self.specs, self.nets, self.opts = dev, specs, {}, {}
        for sp in specs:
            kind, nn_ = sp.rsplit(":", 1)
            net = make(int(nn_), feat if "ev" in kind.split("+") else 0).to(dev)
            self.nets[sp] = net
            self.opts[sp] = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        self.hist = {sp: [] for sp in specs}

    def _batch(self, idx: np.ndarray, mm, gt: np.ndarray, lp, X, base: dict, count):
        """The tensors of one batch. ``idx`` (B, L) subset rows; ``gt`` the set's token of every row; ``base`` {name: (T, M) log-weights}."""
        import torch
        j = np.maximum(idx, 0)
        h = torch.from_numpy(np.ascontiguousarray(mm[j.reshape(-1)])).to(self.dev).view(idx.shape[0], idx.shape[1], -1, D_IN)
        g = torch.as_tensor(gt[j], device=self.dev)
        valid = torch.as_tensor(idx >= 0, device=self.dev)
        return h, g, valid & count[g], lp[g].float(), (X[g].float() if X is not None else None), {k: v[g].float() for k, v in base.items()}

    def _mix(self, sp: str, h, x, lpb, base):
        import torch
        net = self.nets[sp]
        kind = sp.rsplit(":", 1)[0]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.dev).startswith("cuda")):
            u = net(h.to(torch.bfloat16) if str(self.dev).startswith("cuda") else h.float(), x if net.feat is not None else None)
        b = base["gru"] if kind.startswith("gru") else base["router"]
        logw = torch.log_softmax(b + u.float(), dim=-1)
        return torch.logsumexp(logw + lpb, dim=-1), logw

    def fit(self, mm, gt, off, tr, va, lp, X, base, count, epochs: int = 5, budget: int = 12288, log=print):
        import torch
        trb, vab = batches(off, tr, budget), batches(off, va, budget)
        steps = epochs * len(trb)
        scheds = {sp: torch.optim.lr_scheduler.OneCycleLR(o, max_lr=o.param_groups[0]["lr"], total_steps=max(1, steps), pct_start=0.1) for sp, o in self.opts.items()}
        best = {sp: (float("inf"), None) for sp in self.specs}
        rng = np.random.default_rng(0)
        t0 = time.time()
        for e in range(epochs):
            for net in self.nets.values():
                net.train()
            tot, cnt = {sp: 0.0 for sp in self.specs}, 0
            for bi in rng.permutation(len(trb)):
                h, g, w, lpb, x, bs = self._batch(trb[bi], mm, gt, lp, X, base, count)
                c = int(w.sum())
                if c == 0:
                    for s_ in scheds.values():
                        s_.step()
                    continue
                for sp in self.specs:
                    m, _ = self._mix(sp, h, x, lpb, bs)
                    loss = -(m * w).sum() / c
                    self.opts[sp].zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.nets[sp].parameters(), 1.0)
                    self.opts[sp].step()
                    scheds[sp].step()
                    tot[sp] += float(loss.detach()) * c
                cnt += c
            held = self.evaluate(mm, gt, vab, lp, X, base, count)
            for sp in self.specs:
                self.hist[sp].append({"epoch": e + 1, "train": tot[sp] / max(1, cnt), "held": held[sp]})
                if held[sp] < best[sp][0]:
                    best[sp] = (held[sp], {k: v.detach().clone() for k, v in self.nets[sp].state_dict().items()})
            log(f"    attention combiners, pass {e + 1} ({time.time() - t0:.0f}s): " + ", ".join(f"{sp} train {tot[sp] / max(1, cnt):.4f} held-out {held[sp]:.4f}" for sp in self.specs))
        for sp in self.specs:
            self.nets[sp].load_state_dict(best[sp][1])
            self.nets[sp].eval()
        return {sp: best[sp][0] for sp in self.specs}

    def evaluate(self, mm, gt, bl, lp, X, base, count) -> dict:
        import torch
        tot, cnt = {sp: 0.0 for sp in self.specs}, 0
        for net in self.nets.values():
            net.eval()
        with torch.no_grad():
            for idx in bl:
                h, g, w, lpb, x, bs = self._batch(idx, mm, gt, lp, X, base, count)
                for sp in self.specs:
                    m, _ = self._mix(sp, h, x, lpb, bs)
                    tot[sp] += float(-(m * w).sum())
                cnt += int(w.sum())
        return {sp: tot[sp] / max(1, cnt) for sp in self.specs}

    def tokens(self, mm, gt, off, lp, X, base, count, budget: int = 12288) -> dict:
        """{spec: (mixture log-probability (T_sub,), the seed's weight (T_sub,))} for every row of a subset."""
        import torch
        T = int(off[-1])
        out = {sp: (torch.zeros(T, device=self.dev), torch.zeros(T, device=self.dev)) for sp in self.specs}
        with torch.no_grad():
            for idx in batches(off, np.arange(off.size - 1), budget):
                h, g, w, lpb, x, bs = self._batch(idx, mm, gt, lp, X, base, count)
                ok = torch.as_tensor(idx >= 0, device=self.dev)
                rows = torch.as_tensor(idx, device=self.dev)[ok]
                for sp in self.specs:
                    m, logw = self._mix(sp, h, x, lpb, bs)
                    out[sp][0][rows] = m[ok]
                    out[sp][1][rows] = logw[..., 0].exp()[ok]
        return out
