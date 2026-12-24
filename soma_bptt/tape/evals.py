"""Measures of the self-grep pilot next to the needle grid (docs/SELF_GREP.md, "Pilot results").

    val      loss on the seed's own validation windows with the tool off (the same windows the seed's trainer scores), by
             source, and the tax: the mean of -log(1 - p(call marker)) over those windows (what the call option costs)
    sites    on held-out tape documents, teacher forced: p(call marker) at the builder's sites and elsewhere, whether the
             model writes the builder's call, and the loss of the document tokens (results not counted)
    freegen  free continuation of held-out documents with the tool on: calls per 1,000 written tokens, share with a hit
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import tool as T


def _ac(device):
    import torch
    cuda = torch.device(device).type == "cuda"
    return torch.autocast(device_type="cuda" if cuda else "cpu", dtype=torch.bfloat16, enabled=cuda)


def _load(ckpt, device):
    from ..grow.evalcache import load_model
    return load_model(ckpt, device=device)


def cmd_val(ckpt: str, data_dir: str, mix: str, out: str, device: str = "cuda", batches: int = 64, batch_size: int = 16, seed: int = 1,
            holdout_frac: float = 0.01) -> dict:
    import torch
    from ..data.packing import MixedLoader
    from ..train.train import parse_mix
    model, cfg, st = _load(ckpt, device)
    loader = MixedLoader(parse_mix(mix, data_dir), cfg.seq_len, batch_size, "holdout", seed, holdout_frac)
    I = T.ids()
    tot = {}
    t0 = time.time()
    with torch.no_grad():
        for _ in range(batches):
            batch, names = loader.next_batch()
            tok = torch.from_numpy(batch).to(device)
            x, y = tok[:, :-1], tok[:, 1:]
            with _ac(device):
                h = model(x, tokens_cpu=batch[:, :-1]).hidden
                nll = model.per_token_nll(h, y).float()
                lp_call = -model.per_token_nll(h, torch.full_like(y, I.call)).float()
            tax = -torch.log1p(-lp_call.exp().clamp(max=1 - 1e-6))
            for b, name in enumerate(names):
                for key in (name, "all"):
                    a = tot.setdefault(key, [0.0, 0.0, 0, 0.0])
                    a[0] += float(nll[b].sum())
                    a[1] += float(tax[b].sum())
                    a[2] += int(nll[b].numel())
                    a[3] = max(a[3], float(lp_call[b].exp().max()))
    res = {"ckpt": str(ckpt), "step": st.get("step"), "run": st.get("run"), "batches": batches, "batch_size": batch_size, "seed": seed, "mix": mix,
           "seconds": round(time.time() - t0, 1),
           "by_source": {k: {"loss": v[0] / v[2], "call_tax": v[1] / v[2], "tokens": v[2], "max_p_call": v[3]} for k, v in tot.items()}}
    res["val_loss"] = res["by_source"]["all"]["loss"]
    res["call_tax"] = res["by_source"]["all"]["call_tax"]
    Path(out).write_text(json.dumps(res, indent=1))
    print(f"[val] {ckpt}: loss {res['val_loss']:.4f} call tax {res['call_tax']:.5f} over {tot['all'][2]:,} tokens", flush=True)
    return res


def _holdout_docs(src_dir, min_len: int, max_docs: int, holdout_frac: float = 0.01) -> list[np.ndarray]:
    from ..data.shards import ShardReader, iter_source_shards
    out = []
    for sid in iter_source_shards(src_dir):
        try:
            r = ShardReader.open(src_dir, sid)
        except FileNotFoundError:
            continue
        for i in range(r.split_point(holdout_frac), r.n_docs):
            if r.doc_len(i) >= min_len:
                out.append(np.asarray(r.doc(i), dtype=np.int64))
                if len(out) >= max_docs:
                    return out
    return out


def cmd_sites(ckpt: str, tape_dir: str, out: str, device: str = "cuda", max_docs: int = 2000, seed_ckpt: str = "", batch_tokens: int = 1 << 16,
              holdout_frac: float = 0.01) -> dict:
    """Teacher forced on held-out tape documents, each cut every 4,096 tokens from its start (cold pieces)."""
    import torch
    from ..grow.evalcache import score_segments
    from .build import _layout
    model, cfg, st = _load(ckpt, device)
    docs = _holdout_docs(tape_dir, 64, max_docs, holdout_frac)
    I = T.ids()
    flat = np.concatenate(docs)
    off, seg_start, seg_len = _layout([d.shape[0] for d in docs], [0] * len(docs))
    logp = score_segments(model, flat, seg_start, seg_len, device, batch_tokens, bf16=True)
    # p(call marker) at every position: score the same pieces with the target replaced by the marker
    lp_call = _logp_of_token(model, flat, seg_start, seg_len, I.call, device, batch_tokens)
    scored = np.ones(flat.shape[0], dtype=bool)
    scored[seg_start] = False
    is_call_start = flat == I.call
    in_call = np.zeros(flat.shape[0], dtype=bool)
    in_res = np.zeros(flat.shape[0], dtype=bool)
    after = np.zeros(flat.shape[0], dtype=bool)                  # the 32 document tokens after a result
    exact = []
    for di, d in enumerate(docs):
        o = int(off[di])
        for c, r, e in T.grep_spans(d):
            in_call[o + c:o + r] = True
            in_res[o + r:o + e] = True
            after[o + e:o + min(d.shape[0], e + 32)] = True
            seg = slice(o + c + 1, o + r)                        # the call's tokens after the marker, its end marker included
            exact.append(bool(scored[seg].all() and (logp[seg] > np.log(0.5)).all()))
    doc_tok = scored & ~in_call & ~in_res & (flat != I.flag)
    site = scored & is_call_start
    p_site = np.exp(lp_call[site])
    p_else = np.exp(lp_call[doc_tok])
    res = {"ckpt": str(ckpt), "step": st.get("step"), "documents": len(docs), "tokens": int(flat.shape[0]), "sites": int(site.sum()),
           "p_call_at_sites": {"mean": float(p_site.mean()), "median": float(np.median(p_site)),
                               **{f"share_ge_{t}": float((p_site >= t).mean()) for t in (0.5, 0.2, 0.1, 0.05, 0.02)}} if p_site.size else {},
           "p_call_elsewhere": {"mean": float(p_else.mean()), **{f"share_ge_{t}": float((p_else >= t).mean()) for t in (0.5, 0.2, 0.1, 0.05, 0.02)},
                                "positions": int(p_else.size)},
           "call_written_as_built": float(np.mean(exact)) if exact else None,
           "loss_doc_tokens": float(-logp[doc_tok].mean()), "loss_after_result_32": float(-logp[scored & after & ~in_call & ~in_res].mean()) if after.any() else None,
           "loss_call_tokens": float(-logp[scored & in_call].mean()) if in_call.any() else None,
           "doc_tokens": int(doc_tok.sum()), "call_tokens": int(in_call.sum()), "result_tokens": int(in_res.sum())}
    if seed_ckpt:
        # the seed on the same documents without calls, same cut points in the plain text
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        seed, _c, _s = _load(seed_ckpt, device)
        plain = [T.tape_of(d) for d in docs]
        pflat = np.concatenate(plain)
        poff, ps, pl = _layout([d.shape[0] for d in plain], [0] * len(plain))
        plogp = score_segments(seed, pflat, ps, pl, device, batch_tokens, bf16=True)
        psc = np.ones(pflat.shape[0], dtype=bool)
        psc[ps] = False
        pafter = np.zeros(pflat.shape[0], dtype=bool)
        for di, d in enumerate(docs):
            keep = d != I.flag
            spans = T.grep_spans(d)
            for c, r, e in spans:
                keep[c:e] = False
            before = np.concatenate(([0], np.cumsum(keep)))       # tape tokens before each position
            for c, r, e in spans:
                t = int(before[c])                                # the site in the plain document
                pafter[int(poff[di]) + t:int(poff[di]) + min(plain[di].shape[0], t + 32)] = True
        res["seed_plain"] = {"ckpt": str(seed_ckpt), "loss_doc_tokens": float(-plogp[psc].mean()),
                             "loss_after_site_32": float(-plogp[psc & pafter].mean()) if pafter.any() else None, "doc_tokens": int(psc.sum())}
    Path(out).write_text(json.dumps(res, indent=1))
    print(f"[sites] {json.dumps(res)}", flush=True)
    return res


def _logp_of_token(model, tokens: np.ndarray, seg_start: np.ndarray, seg_len: np.ndarray, token: int, device, batch_tokens: int) -> np.ndarray:
    """log p(``token`` | prefix) at every position of every piece (0 at piece starts), by the batching of ``score_segments``."""
    import torch
    from ..grow.evalcache import ranges_index
    dev = torch.device(device)
    out = np.zeros(int(tokens.shape[0]), dtype=np.float32)
    order = np.argsort(-seg_len, kind="stable")
    order = order[seg_len[order] >= 2]
    i = 0
    with torch.no_grad():
        while i < order.size:
            Lb = int(seg_len[order[i]])
            idx = order[i:i + max(1, min(1024, batch_tokens // Lb))]
            i += idx.size
            lens = seg_len[idx]
            src = ranges_index(seg_start[idx], lens)
            row = np.repeat(np.arange(idx.size), lens)
            col = np.arange(src.size) - np.repeat(np.cumsum(lens) - lens, lens)
            batch = np.zeros((idx.size, Lb), dtype=np.int64)
            batch[row, col] = np.asarray(tokens)[src]
            x_cpu = np.ascontiguousarray(batch[:, :-1])
            x = torch.from_numpy(x_cpu).to(dev)
            with _ac(device):
                nll = model.per_token_nll(model(x, tokens_cpu=x_cpu).hidden, torch.full_like(x, int(token)))
            nll = nll.float().cpu().numpy()
            keep = col >= 1
            out[src[keep]] = -nll[row[keep], col[keep] - 1]
    return out


def cmd_freegen(ckpt: str, src_dirs: list[str], out: str, device: str = "cuda", prompt_len: int = 6000, new_tokens: int = 200, docs_per_source: int = 64,
                threshold: float = 0.0, batch: int = 32, flag: bool = False) -> dict:
    from .decode import TapeDecoder
    model, cfg, st = _load(ckpt, device)
    dec = TapeDecoder(model, tool=True, threshold=threshold, max_calls=8, flag=flag)
    res = {"ckpt": str(ckpt), "step": st.get("step"), "threshold": threshold, "prompt_len": prompt_len, "new_tokens": new_tokens, "sources": {}}
    from ..data.tokenizer import get_tokenizer
    tok = get_tokenizer()
    for src in src_dirs:
        docs = _holdout_docs(src, prompt_len + new_tokens, docs_per_source)
        if not docs:
            continue
        P = np.stack([d[:prompt_len] for d in docs])
        rows = []
        for i in range(0, P.shape[0], batch):
            rows.extend(dec.generate(P[i:i + batch], max_new=new_tokens))
        written = sum(len(r.out) for r in rows)
        calls = sum(r.calls for r in rows)
        res["sources"][Path(src).name] = {
            "documents": len(rows), "written_tokens": written, "calls": calls, "calls_per_1000": 1000 * calls / max(1, written),
            "hit_share": sum(r.hits for r in rows) / max(1, calls), "call_tokens": sum(r.call_tokens for r in rows),
            "result_tokens": sum(r.result_tokens for r in rows), "other_tool_calls": sum(r.other_calls for r in rows),
            "overhead": (sum(r.call_tokens for r in rows) + sum(r.result_tokens for r in rows)) / max(1, written),
            "samples": [T.show(r.transcript)[:600] for r in rows if r.calls][:4]}
        print(f"[freegen] {Path(src).name}: {json.dumps({k: v for k, v in res['sources'][Path(src).name].items() if k != 'samples'})}", flush=True)
    Path(out).write_text(json.dumps(res, indent=1))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["val", "sites", "freegen"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_dir", default="")
    ap.add_argument("--mix", default="fineweb_edu_full:280,code_v4:60,math_v4:20,longdoc_v4:32,target_pool:55")
    ap.add_argument("--batches", type=int, default=64)
    ap.add_argument("--tape_dir", default="")
    ap.add_argument("--seed_ckpt", default="")
    ap.add_argument("--src", default="", help="freegen: comma list of source directories")
    ap.add_argument("--threshold", type=float, default=0.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max_docs", type=int, default=2000)
    ap.add_argument("--flag", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "val":
        cmd_val(a.ckpt, a.data_dir, a.mix, a.out, a.device, a.batches)
    elif a.cmd == "sites":
        cmd_sites(a.ckpt, a.tape_dir, a.out, a.device, a.max_docs, a.seed_ckpt)
    else:
        cmd_freegen(a.ckpt, [s for s in a.src.split(",") if s], a.out, a.device, threshold=a.threshold, flag=bool(a.flag))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
