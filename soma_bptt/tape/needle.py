"""The recall tests of the self-grep pilot (docs/SELF_GREP.md, "Pilot results").

Needle grid, after Figure 4 of arXiv 2510.04800: a random 7-digit number tied to a random city name sits at depth 0 to 100%
of a haystack of held-out long-document text; the prompt ends with the same sentence cut before the number and the model
must write the 7 digits. Plain text completion (the model is a base model). One cell = one context length and one depth.

Lookup test (MQAR-like): N key => value pairs, optionally followed by filler text, then one of the keys; the model must
write that key's 5-digit value.

Context lengths stop a few hundred tokens short of a multiple of 4,096, so that no forced state restart falls between the
question and the answer. The test cities, the test keys and the haystack (the held-out split of a long-document shard)
are never used by the training-data builder (``tape/synth.py`` imports the lists below only to exclude them).

    python -m soma_bptt.tape.needle run --ckpt <step dir> --hay <longdoc dir> --out grid.json --tool 1
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Optional

import numpy as np

from . import tool as T

LENGTHS = (512, 1024, 2048, 3800, 7800, 16000, 32000, 64000)
DEPTHS = tuple(round(0.1 * i, 1) for i in range(11))
MQAR_PAIRS = (8, 32, 128)
MQAR_LENGTHS = (0, 7800)            # 0 = the pairs and the question alone; else the context is filled up to this length

TEST_CITIES = (
    "Lisbon", "Nairobi", "Osaka", "Lima", "Helsinki", "Tashkent", "Montevideo", "Hanoi", "Zagreb", "Accra",
    "Vancouver", "Marseille", "Kraków", "Casablanca", "Auckland", "Bogotá", "Tbilisi", "Chennai", "Antwerp", "Dakar",
    "Sapporo", "Valparaíso", "Reykjavik", "Kampala", "Bratislava", "Jakarta", "Porto", "Almaty", "Adelaide", "Havana",
    "Gothenburg", "Kathmandu", "Tunis", "Quito", "Riga", "Mombasa", "Busan", "Calgary", "Naples", "Yerevan",
    "Colombo", "Tallinn", "Lagos", "Salzburg", "Phnom Penh", "Asunción", "Leipzig", "Muscat", "Cebu", "Windhoek",
)
DEV_CITIES = (
    "Ljubljana", "Kigali", "Nagoya", "Cusco", "Tampere", "Samarkand", "Rosario", "Da Nang", "Split", "Kumasi",
    "Halifax", "Toulouse", "Gdańsk", "Fez", "Wellington", "Medellín", "Batumi", "Kochi", "Ghent", "Bamako",
)
TEST_KEY_WORDS = (
    "Amber", "Falcon", "Juniper", "Quartz", "Meadow", "Cobalt", "Thistle", "Harbor", "Lantern", "Sable",
    "Orchid", "Granite", "Willow", "Ember", "Saffron", "Pebble", "Raven", "Cedar", "Mirage", "Tundra",
    "Velvet", "Compass", "Indigo", "Marble", "Sparrow", "Glacier", "Hazel", "Onyx", "Prairie", "Zephyr",
)
NEEDLE = "The special magic number for {city} is {number}."
QUERY = "The special magic number for {city} is"
PAIR = "{key} => {value}"


def _tok():
    from ..data.tokenizer import get_tokenizer
    return get_tokenizer()


# ── the haystack ───────────────────────────────────────────────────────────────────────────────────
def holdout_tokens(shard_dir, max_tokens: int = 20_000_000, holdout_frac: float = 0.01, min_doc: int = 2000) -> np.ndarray:
    """The held-out documents of a source (the trainer never reads them), special tokens removed, as one array."""
    from ..data.shards import ShardReader, iter_source_shards
    from .tool import is_special
    parts, n = [], 0
    for sid in iter_source_shards(shard_dir):
        try:
            r = ShardReader.open(shard_dir, sid)
        except FileNotFoundError:
            continue
        for i in range(r.split_point(holdout_frac), r.n_docs):
            d = np.asarray(r.doc(i), dtype=np.int64)
            if d.shape[0] < min_doc:
                continue
            d = d[~is_special(d)]
            parts.append(d)
            n += d.shape[0]
            if n >= max_tokens:
                break
        if n >= max_tokens:
            break
    if not parts:
        raise RuntimeError(f"no held-out documents of at least {min_doc} tokens in {shard_dir}")
    return np.concatenate(parts)


def _snap(hay: np.ndarray, cut: int, ends: np.ndarray, reach: int = 48) -> int:
    """The nearest position within ``reach`` that follows a sentence or line end; else ``cut``."""
    lo, hi = max(1, cut - reach), min(hay.shape[0], cut + reach)
    c = np.flatnonzero(ends[lo - 1:hi - 1]) + lo
    return int(c[np.argmin(np.abs(c - cut))]) if c.size else int(cut)


def sentence_ends(tok, tokens: np.ndarray) -> np.ndarray:
    """True where a token ends a sentence or a line (its text ends with ``.``, ``!``, ``?`` or a newline)."""
    uniq = np.unique(tokens)
    good = np.asarray([tok.decode([int(u)]).rstrip(" ").endswith((".", "!", "?", "\n")) for u in uniq])
    return good[np.searchsorted(uniq, tokens)]


# ── the prompts ────────────────────────────────────────────────────────────────────────────────────
def needle_prompt(tok, hay: np.ndarray, ends: Optional[np.ndarray], L: int, depth: float, city: str, number: str, rng,
                  align_end: bool = True) -> np.ndarray:
    """``<|segment|>`` + haystack with the needle at ``depth`` + the question; exactly ``L`` tokens. ``align_end``: the
    haystack ends at a sentence or line end, so the question does not follow a sentence cut in the middle (the first
    version of the test cut it anywhere; a model that has only seen questions after whole sentences then does not take
    the last line for a question)."""
    needle = tok.encode("\n\n" + NEEDLE.format(city=city, number=number) + "\n\n")
    query = tok.encode("\n\n" + QUERY.format(city=city))
    n_hay = L - 1 - len(needle) - len(query)
    assert n_hay >= 0, "context too short for the needle"
    s = int(rng.integers(0, hay.shape[0] - n_hay)) if hay.shape[0] > n_hay else 0
    if align_end and ends is not None and hay.shape[0] > n_hay + 400:
        s = max(s, 400)                                  # room to move the window back to the last sentence end
        e = s + n_hay
        j = np.flatnonzero(ends[e - 400:e])              # ends[i]: token i closes a sentence, so the window may stop after it
        if j.size:
            s = e - 400 + int(j[-1]) + 1 - n_hay
    h = hay[s:s + n_hay]
    cut = int(round(depth * n_hay))
    if ends is not None and 0 < cut < n_hay:
        cut = _snap(h, cut, ends[s:s + n_hay])
    out = np.concatenate([[tok.segment], h[:cut], needle, h[cut:], query]).astype(np.int64)
    assert out.shape[0] == L, (out.shape, L)
    return out


def mqar_prompts(tok, hay: np.ndarray, n_pairs: int, L: int, n_queries: int, rng, ends: Optional[np.ndarray] = None) -> tuple[np.ndarray, list[str]]:
    """One context of ``n_pairs`` pairs (then filler up to ``L`` tokens when ``L`` > 0) and ``n_queries`` questions about
    it: ``(prompts (n_queries, P), answers)``. The questions of one context have one length (keys are padded by choice)."""
    words = TEST_KEY_WORDS
    keys = set()
    while len(keys) < n_pairs:
        a, b = rng.choice(len(words), size=2, replace=False)
        keys.add(f"{words[a]} {words[b]}")
    keys = sorted(keys)
    rng.shuffle(keys)
    vals = [str(int(rng.integers(10000, 100000))) for _ in keys]
    block = tok.encode("\n\n" + "\n".join(PAIR.format(key=k, value=v) for k, v in zip(keys, vals)) + "\n\n")
    qlen = {}
    for i, k in enumerate(keys):
        qlen.setdefault(len(tok.encode("\n" + k + " =>")), []).append(i)
    pool = max(qlen.values(), key=len)                      # the questions of the most common token length
    pick = rng.choice(pool, size=min(n_queries, len(pool)), replace=False)
    prompts, answers = [], []
    for i in pick:
        q = tok.encode("\n" + keys[i] + " =>")
        n_fill = max(0, L - 1 - len(block) - len(q)) if L else 0
        s = int(rng.integers(0, max(1, hay.shape[0] - n_fill)))
        if ends is not None and n_fill > 400 and hay.shape[0] > n_fill + 400:      # the filler ends at a sentence end
            s = max(s, 400)
            j = np.flatnonzero(ends[s + n_fill - 400:s + n_fill])
            if j.size:
                s = s + n_fill - 400 + int(j[-1]) + 1 - n_fill
        fill = hay[s:s + n_fill]
        prompts.append(np.concatenate([[tok.segment], block, fill, q]).astype(np.int64))
        answers.append(vals[i])
    return np.stack(prompts), answers


def first_number(text: str) -> str:
    m = re.search(r"\d+", text)
    return m.group(0) if m else ""


# ── the runs ───────────────────────────────────────────────────────────────────────────────────────
def _batches(n: int, tail: int, batch_tokens: int) -> list[slice]:
    b = max(1, min(n, batch_tokens // max(1, tail)))
    return [slice(i, min(n, i + b)) for i in range(0, n, b)]


def run_cell(dec, tok, prompts: np.ndarray, answers: list[str], max_new: int, batch_tokens: int) -> dict:
    R = int(dec.cfg.route_every) or prompts.shape[1]
    tail = min(R, int(prompts.shape[1] * 1.02) + 8)        # the tokens after the last restart: at most R (the flags shift where it falls)
    rows = []
    for sl in _batches(prompts.shape[0], tail, batch_tokens):
        rows.extend(dec.generate(prompts[sl], max_new=max_new))
    # tool.show, not tok.decode: with the tool off a model trained on tape data can still write a tape token, which the
    # tokenizer cannot decode (seen on the seed, 2026-11-14); such a call gets no result and counts as whatever number follows
    from .tool import show
    got = [first_number(show(r.out)) for r in rows]
    ok = [g == a for g, a in zip(got, answers)]
    n = len(rows)
    return {"n": n, "acc": float(np.mean(ok)), "calls": sum(r.calls for r in rows) / n, "called": float(np.mean([r.calls > 0 for r in rows])),
            "hit": float(np.mean([r.hits > 0 for r in rows])), "call_tokens": sum(r.call_tokens for r in rows) / n,
            "result_tokens": sum(r.result_tokens for r in rows) / n, "p_call": float(np.mean([r.p_call for r in rows])),
            "sample": T.show(rows[0].transcript)[:300], "sample_ok": bool(ok[0])}


def run(ckpt: str, hay_dir: str, out: str, tool: bool, threshold: float = 0.0, trials: int = 100, lengths=LENGTHS, depths=DEPTHS,
        cities=TEST_CITIES, seed: int = 0, device: str = "cuda", mqar: bool = True, part: int = 0, parts: int = 1,
        batch_tokens: int = 200_000, hay_tokens: int = 20_000_000, mqar_contexts: int = 25, flag: bool = False, align_end: bool = True) -> dict:
    import torch
    from ..grow.evalcache import load_model
    from .decode import TapeDecoder
    tok = _tok()
    model, _cfg, st = load_model(ckpt, device=device)
    dec = TapeDecoder(model, tool=tool, threshold=threshold, flag=flag)
    hay = holdout_tokens(hay_dir, hay_tokens)
    ends = sentence_ends(tok, hay)
    res = {"ckpt": str(ckpt), "step": st.get("step"), "run": st.get("run"), "tool": bool(tool), "flag": bool(flag), "align_end": bool(align_end), "threshold": threshold, "trials": trials,
           "seed": seed, "lengths": list(lengths), "depths": list(depths), "hay_tokens": int(hay.shape[0]), "cells": {}, "mqar": {}}
    cells = [(L, d) for L in lengths for d in depths]
    t0 = time.time()
    for ci, (L, d) in enumerate(cells):
        if ci % parts != part:
            continue
        rng = np.random.default_rng([seed, L, int(round(d * 10))])
        cs = [cities[int(i)] for i in rng.integers(0, len(cities), size=trials)]
        nums = [str(int(rng.integers(1_000_000, 10_000_000))) for _ in range(trials)]
        P = np.stack([needle_prompt(tok, hay, ends, L, d, c, n, rng, align_end) for c, n in zip(cs, nums)])
        res["cells"][f"{L}:{d}"] = run_cell(dec, tok, P, nums, 8, batch_tokens)
        print(f"[needle] L={L} depth={d} acc={res['cells'][f'{L}:{d}']['acc']:.2f} called={res['cells'][f'{L}:{d}']['called']:.2f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    if mqar:
        mc = [(n, L) for n in MQAR_PAIRS for L in MQAR_LENGTHS]
        for ci, (n, L) in enumerate(mc):
            if ci % parts != part:
                continue
            rng = np.random.default_rng([seed, 7, n, L])
            agg = []
            for _ in range(mqar_contexts):
                P, ans = mqar_prompts(tok, hay, n, L, 8, rng, ends if align_end else None)
                agg.append((run_cell(dec, tok, P, ans, 6, batch_tokens), len(ans)))
            tot = sum(k for _, k in agg)
            res["mqar"][f"{n}:{L}"] = {"n": tot, **{key: float(sum(c[key] * k for c, k in agg) / tot) for key in ("acc", "calls", "called", "hit", "p_call")},
                                       "sample": agg[0][0]["sample"]}
            print(f"[mqar] pairs={n} L={L} acc={res['mqar'][f'{n}:{L}']['acc']:.2f} called={res['mqar'][f'{n}:{L}']['called']:.2f}", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    return res


def merge(paths: list[str], out: str) -> dict:
    res = None
    for p in paths:
        r = json.loads(Path(p).read_text())
        if res is None:
            res = r
        else:
            res["cells"].update(r["cells"])
            res["mqar"].update(r["mqar"])
            res["seconds"] = max(res.get("seconds", 0), r.get("seconds", 0))
    Path(out).write_text(json.dumps(res, indent=1))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "merge"])
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--hay", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tool", type=int, default=1)
    ap.add_argument("--threshold", type=float, default=0.0)
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--lengths", default=",".join(str(x) for x in LENGTHS))
    ap.add_argument("--cities", default="test", choices=["test", "dev"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mqar", type=int, default=1)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--batch_tokens", type=int, default=200_000)
    ap.add_argument("--hay_tokens", type=int, default=20_000_000)
    ap.add_argument("--inputs", default="", help="merge: comma list of part files")
    ap.add_argument("--flag", type=int, default=0, help="the decoder feeds the tape-on flag (a model trained on flagged tape text)")
    ap.add_argument("--align_end", type=int, default=1, help="1 = the haystack ends at a sentence end before the question; 0 = cut anywhere (first version)")
    a = ap.parse_args(argv)
    if a.cmd == "merge":
        merge([p for p in a.inputs.split(",") if p], a.out)
        return 0
    run(a.ckpt, a.hay, a.out, bool(a.tool), a.threshold, a.trials, tuple(int(x) for x in a.lengths.split(",")),
        cities=TEST_CITIES if a.cities == "test" else DEV_CITIES, seed=a.seed, device=a.device, mqar=bool(a.mqar), part=a.part,
        parts=a.parts, batch_tokens=a.batch_tokens, hay_tokens=a.hay_tokens, flag=bool(a.flag), align_end=bool(a.align_end))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
