"""Self-grep on common and uncommon text: where the tool is used and where it is not (docs/PI_HARNESS.md, part C).

The research's needle grid (``soma_bptt/tape/needle.py``) asks one thing: a 7-digit number tied to a city, in the one sentence
"The special magic number for {city} is". This eval keeps that cell as the reference and moves ONE thing at a time away from it:

  value   what must be copied:    num7 (reference) | hex8 | ident (snake_case) | name (invented two-word name) | path | word (two rare words)
  key     what is searched for:   city (reference) | name (invented) | ident | code (letters and digits)
  frame   how it is said and asked:
            magic    "The special magic number for {k} is {v}."  asked by the same sentence cut before the value (reference)
            attr     a frame of the training kind with an attribute the data never used ("The {attr} for {k} is {v}.")
            prose    said in running prose, asked in other words ("... {k} ended up with {v} ..." / "What did {k} end up with? {k} ended up with")
            kv       a config line "{k}: {v}" among others, asked by "{k}:"
            code     an assignment ``{k} = "{v}"`` in a code block, asked by ``print({k})  # prints``
            chat     a chat: the user states the fact in an early turn, long turns follow, the user asks; the model answers as the assistant
                     (the answer is started for it up to the value); chatfree: the same with the assistant's turn left empty

Every trial is ``<|segment|>`` + held-out long-document text with the statement at ``depth`` + the question; the model writes
``max_new`` tokens greedily and the trial counts when the value is in them. The decoder is the research's ``TapeDecoder`` (state
restart every 4,096 tokens, tape, flag). Reported per cell: accuracy, share of trials with a call, share with a hit, and the
accuracy among trials with a hit (does it copy what it found).

    python -m pi_harness.tape.grep_eval --ckpt <step dir> --hay <longdoc dir> --out out.json [--tool 1] [--flag 1] [--trials 100]

Nothing here is training text: the names, attributes and wordings of this file are for tests only (``pi_harness/tape`` builders
import ``EVAL_ONLY`` to exclude them)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

LENGTHS = (1024, 3800, 7800, 16000)
DEPTHS = (0.1, 0.5, 0.9)

SYL = ("zor", "quel", "vash", "trin", "mox", "bry", "kelt", "nuv", "dra", "fenn", "ysk", "olm", "prax", "thu", "gwi", "lorn", "xan", "eph", "jub", "sked",
       "ravi", "onth", "ulm", "tesk", "byr", "caz", "wex", "hib", "qor", "ald")
RARE_WORDS = ("sphygmoid", "quillon", "tessitura", "vellichor", "gabion", "orrery", "zugzwang", "piscine", "calenture", "nacelle", "threnody", "ullage",
              "widdershins", "bailiwick", "catafalque", "dragoman", "eidolon", "fardel", "gnomon", "haruspex", "inglenook", "jeremiad", "kelpie", "lanyard")
IDENT_PARTS = ("frob", "qux", "zeta", "blit", "mung", "snarf", "kludge", "twiddle", "grok", "thunk", "vax", "bogon", "nybble", "glork", "spline", "xyzzy",
               "plugh", "wibble", "crufty", "foon")
NEW_ATTRS = ("docking bay", "spare key hook", "bee hive count", "kiln setting", "tide gauge reading", "ferry berth", "loom number", "orchard row")
EVAL_ONLY = {"syl": SYL, "rare_words": RARE_WORDS, "ident_parts": IDENT_PARTS, "attrs": NEW_ATTRS}


def _value(kind: str, rng) -> str:
    if kind == "num7":
        return str(int(rng.integers(1_000_000, 10_000_000)))
    if kind == "hex8":
        return "".join("0123456789abcdef"[int(i)] for i in rng.integers(0, 16, size=8))
    if kind == "ident":
        a, b = rng.choice(len(IDENT_PARTS), size=2, replace=False)
        return f"{IDENT_PARTS[a]}_{IDENT_PARTS[b]}_{int(rng.integers(2, 99))}"
    if kind == "name":
        return _name(rng)
    if kind == "path":
        a, b = rng.choice(len(IDENT_PARTS), size=2, replace=False)
        return f"/srv/{IDENT_PARTS[a]}/{IDENT_PARTS[b]}_{int(rng.integers(100, 999))}.log"
    if kind == "word":
        a, b = rng.choice(len(RARE_WORDS), size=2, replace=False)
        return f"{RARE_WORDS[a]} {RARE_WORDS[b]}"
    raise ValueError(kind)


def _name(rng) -> str:
    w = lambda: "".join(SYL[int(i)] for i in rng.integers(0, len(SYL), size=2)).capitalize()
    return f"{w()} {w()}"


def _key(kind: str, rng, cities) -> str:
    if kind == "city":
        return cities[int(rng.integers(0, len(cities)))]
    if kind == "name":
        return _name(rng)
    if kind == "ident":
        a, b = rng.choice(len(IDENT_PARTS), size=2, replace=False)
        return f"{IDENT_PARTS[a]}_{IDENT_PARTS[b]}"
    if kind == "code":
        return "".join("ABCDEFGHJKLMNPQRSTUVWXYZ"[int(i)] for i in rng.integers(0, 24, size=3)) + "-" + str(int(rng.integers(1000, 9999)))
    raise ValueError(kind)


def _frame(frame: str, k: str, v: str, rng) -> tuple:
    """(statement text, question text). The statement is put into the haystack; the question ends the prompt."""
    if frame == "magic":
        return f"\n\nThe special magic number for {k} is {v}.\n\n", f"\n\nThe special magic number for {k} is"
    if frame == "attr":
        a = NEW_ATTRS[int(rng.integers(0, len(NEW_ATTRS)))]
        return f"\n\nThe {a} for {k} is {v}.\n\n", f"\n\nThe {a} for {k} is"
    if frame == "prose":
        return (f"\n\nAfter a long back and forth, {k} ended up with {v}, and nobody argued about it again.\n\n",
                f"\n\nWhat did {k} end up with? {k} ended up with")
    if frame == "kv":
        return f"\n\nsettings:\n  mode: fast\n  {k}: {v}\n  retries: 3\n\n", f"\n\n  {k}:"
    if frame == "code":
        kk = k.replace(" ", "_").replace("-", "_")
        return f"\n\n```python\n{kk} = \"{v}\"\n```\n\n", f"\n\n```python\nprint({kk})  # prints"
    raise ValueError(frame)


def prompt(tok, hay, ends, L: int, depth: float, frame: str, k: str, v: str, rng) -> np.ndarray:
    from soma_bptt.tape.needle import _snap
    if frame in ("chat", "chatfree"):
        return chat_prompt(tok, hay, ends, L, depth, k, v, rng, lead_in=frame == "chat")
    st, q = _frame(frame, k, v, rng)
    st, q = tok.encode(st), tok.encode(q)
    n_hay = L - 1 - len(st) - len(q)
    s = max(400, int(rng.integers(0, hay.shape[0] - n_hay - 1)))
    e = s + n_hay
    j = np.flatnonzero(ends[e - 400:e])                    # the haystack ends at a sentence end
    if j.size:
        s = e - 400 + int(j[-1]) + 1 - n_hay
    h = hay[s:s + n_hay]
    cut = int(round(depth * n_hay))
    if 0 < cut < n_hay:
        cut = _snap(h, cut, ends[s:s + n_hay])
    out = np.concatenate([[tok.segment], h[:cut], st, h[cut:], q]).astype(np.int64)
    assert out.shape[0] == L, (out.shape, L)
    return out


CHAT_FACTS = (("By the way, the {a} for {k} is {v}. Please keep that in mind.", "What is the {a} for {k}?", "The {a} for {k} is"),)


def chat_prompt(tok, hay, ends, L: int, depth: float, k: str, v: str, rng, lead_in: bool = True) -> np.ndarray:
    """A chat in the training format: turns of held-out text ("Here is a passage ..." / a short acknowledgement), the fact in a user
    turn at ``depth``, and the question as the last user turn. The assistant's answer is started with the frame up to the value, so
    that the scoring is the same as in the other frames (the value must be the next thing written)."""
    a = NEW_ATTRS[int(rng.integers(0, len(NEW_ATTRS)))]
    fact, ask, lead = (x.format(a=a, k=k, v=v) for x in CHAT_FACTS[0])
    nl = tok.encode("\n")
    turn = lambda role, ids: [tok.im_start] + tok.encode(role + "\n") + list(ids) + [tok.im_end] + nl
    ack = tok.encode("Thanks, I have read it.")
    intro = tok.encode("Here is a passage for you to read:\n\n")
    tail = turn("user", tok.encode(ask)) + [tok.im_start] + tok.encode("assistant\n") + (tok.encode(lead) if lead_in else [])
    fact_t = turn("user", tok.encode(fact)) + turn("assistant", tok.encode("Noted."))
    piece = 600                                             # tokens of passage per filler turn
    per = len(turn("user", intro)) + piece + len(turn("assistant", ack))
    budget = L - 1 - len(tail) - len(fact_t)
    n_turns = max(0, budget // per)
    slack = budget - n_turns * per                          # the first filler turn takes the rest, so the length is exact
    fill = []
    for t in range(n_turns):
        n = piece + (slack if t == 0 else 0)
        s = int(rng.integers(0, hay.shape[0] - n - 1))
        fill.append(turn("user", list(intro) + [int(x) for x in hay[s:s + n]]) + turn("assistant", ack))
    if n_turns == 0:
        fill, slack_ids = [], [int(x) for x in hay[:max(0, slack - len(turn("user", intro)) - len(turn("assistant", ack)))]]
        if slack >= len(turn("user", intro)) + len(turn("assistant", ack)):
            fill = [turn("user", list(intro) + slack_ids) + turn("assistant", ack)]
    at = int(round(depth * len(fill)))
    ids = [tok.segment]
    for i, f in enumerate(fill):
        if i == at:
            ids += fact_t
        ids += f
    if at >= len(fill):
        ids += fact_t
    ids += tail
    out = np.asarray(ids, dtype=np.int64)
    if out.shape[0] < L:                                    # (only when no filler turn fits) pad is not possible in a chat: accept a shorter prompt
        pass
    return out


def run_cell(dec, prompts: np.ndarray, answers: list, max_new: int, batch_tokens: int) -> dict:
    from soma_bptt.tape.needle import _batches
    from soma_bptt.tape.tool import show
    R = int(dec.cfg.route_every) or prompts.shape[1]
    tail = min(R, int(prompts.shape[1] * 1.02) + 8)
    rows = []
    for sl in _batches(prompts.shape[0], tail, batch_tokens):
        rows.extend(dec.generate(prompts[sl], max_new=max_new))
    ok = np.asarray([a in show(r.out) for r, a in zip(rows, answers)])
    called = np.asarray([r.calls > 0 for r in rows])
    hit = np.asarray([r.hits > 0 for r in rows])
    n = len(rows)
    return {"n": n, "acc": float(ok.mean()), "called": float(called.mean()), "hit": float(hit.mean()),
            "acc_when_hit": float(ok[hit].mean()) if hit.any() else None, "acc_no_call": float(ok[~called].mean()) if (~called).any() else None,
            "p_call": float(np.mean([r.p_call for r in rows])), "result_tokens": float(np.mean([r.result_tokens for r in rows])),
            "samples": [{"ok": bool(ok[i]), "answer": answers[i], "wrote": show(rows[i].transcript)[:240]} for i in range(min(3, n))]}


# the cells: (name, frame, key kind, value kind). The first is the research's grid; each other row moves one or two things.
CELLS = (
    ("reference", "magic", "city", "num7"),
    ("value:hex8", "magic", "city", "hex8"),
    ("value:ident", "magic", "city", "ident"),
    ("value:name", "magic", "city", "name"),
    ("value:path", "magic", "city", "path"),
    ("value:word", "magic", "city", "word"),
    ("key:name", "magic", "name", "num7"),
    ("key:ident", "magic", "ident", "num7"),
    ("key:code", "magic", "code", "num7"),
    ("frame:attr", "attr", "city", "num7"),
    ("frame:prose", "prose", "city", "num7"),
    ("frame:kv", "kv", "ident", "num7"),
    ("frame:code", "code", "ident", "num7"),
    ("frame:chat", "chat", "city", "num7"),
    ("all:attr+name+hex8", "attr", "name", "hex8"),
    ("all:prose+name+word", "prose", "name", "word"),
    ("all:kv+ident+path", "kv", "ident", "path"),
    ("all:code+ident+ident", "code", "ident", "ident"),
    ("all:chat+name+hex8", "chat", "name", "hex8"),
    ("all:chat+code+path", "chat", "code", "path"),
    # the assistant's turn is open and empty (what pi sends): the value must be within the first ``max_new`` tokens it writes
    ("free:chat+city+num7", "chatfree", "city", "num7"),
    ("free:chat+name+hex8", "chatfree", "name", "hex8"),
    ("free:chat+code+path", "chatfree", "code", "path"),
    ("free:chat+ident+ident", "chatfree", "ident", "ident"),
)


def run(ckpt: str, hay_dir: str, out: str, tool: bool = True, flag: bool = True, trials: int = 100, lengths=LENGTHS, depths=DEPTHS, seed: int = 0,
        device: str = "cuda", batch_tokens: int = 200_000, cells: str = "", max_new: int = 24, threshold: float = 0.0, min_after: int = 0, backoff: bool = False, fuzzy: bool = False) -> dict:
    from soma_bptt.data.tokenizer import get_tokenizer
    from soma_bptt.grow.evalcache import load_model
    from soma_bptt.tape.decode import TapeDecoder
    from soma_bptt.tape.needle import TEST_CITIES, holdout_tokens, sentence_ends
    tok = get_tokenizer()
    model, _cfg, st = load_model(ckpt, device=device)
    dec = TapeDecoder(model, tool=tool, flag=flag, threshold=threshold)
    hay = holdout_tokens(hay_dir, 20_000_000)
    ends = sentence_ends(tok, hay)
    want = [c for c in CELLS if not cells or c[0] in cells.split(",")]
    res = {"ckpt": str(ckpt), "step": st.get("step"), "run": st.get("run"), "tool": bool(tool), "flag": bool(flag), "trials": trials, "seed": seed,
           "lengths": list(lengths), "depths": list(depths), "max_new": max_new, "threshold": threshold, "cells": {}}
    t0 = time.time()
    from .tool_x import patched
    res["min_after"], res["backoff"], res["fuzzy"] = min_after, backoff, fuzzy
    px = patched(min_after, backoff, fuzzy=fuzzy)
    px.__enter__()                                          # the decoder's tool, with the two helps when asked for (left on to the end of the process)
    for ci, (name, frame, kk, vk) in enumerate(CELLS):
        if (name, frame, kk, vk) not in want:
            continue
        for L in lengths:
            agg = []
            for d in depths:
                rng = np.random.default_rng([seed, ci, L, int(round(d * 10))])
                ks = [_key(kk, rng, TEST_CITIES) for _ in range(trials)]
                vs = [_value(vk, rng) for _ in range(trials)]
                P = [prompt(tok, hay, ends, L, d, frame, k, v, rng) for k, v in zip(ks, vs)]
                n = min(p.shape[0] for p in P)              # chat prompts may differ by a few tokens: the batch shares one length (cut at the front, after <|segment|>)
                P = np.stack([np.concatenate([p[:1], p[1 + p.shape[0] - n:]]) for p in P])
                agg.append(run_cell(dec, P, vs, max_new if frame != "chatfree" else max(max_new, 40), batch_tokens))
            keys = ("acc", "called", "hit", "p_call", "result_tokens")
            cell = {k: float(np.mean([a[k] for a in agg])) for k in keys}
            hits = [(a["acc_when_hit"], a["hit"]) for a in agg if a["acc_when_hit"] is not None]
            cell["acc_when_hit"] = float(sum(x * w for x, w in hits) / sum(w for _, w in hits)) if hits else None
            nc = [(a["acc_no_call"], 1 - a["called"]) for a in agg if a["acc_no_call"] is not None and a["called"] < 1]
            cell["acc_no_call"] = float(sum(x * w for x, w in nc) / sum(w for _, w in nc)) if nc else None
            cell["by_depth"] = {str(d): a["acc"] for d, a in zip(depths, agg)}
            cell["samples"] = agg[len(agg) // 2]["samples"]
            cell["n"] = trials * len(depths)
            res["cells"][f"{name}|{L}"] = cell
            print(f"[grep_eval] {name:24s} L={L:6d} acc={cell['acc']:.2f} called={cell['called']:.2f} hit={cell['hit']:.2f} "
                  f"acc|hit={cell['acc_when_hit'] if cell['acc_when_hit'] is None else round(cell['acc_when_hit'], 2)} ({time.time() - t0:.0f}s)", flush=True)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1))
    res["seconds"] = round(time.time() - t0, 1)
    Path(out).write_text(json.dumps(res, indent=1))
    return res


def table(paths: list) -> str:
    """Markdown: one row per cell, one column pair (accuracy / called) per context length, for each result file."""
    out = []
    for p in paths:
        r = json.loads(Path(p).read_text())
        Ls = r["lengths"]
        out.append(f"\n`{r.get('run')}` step {r.get('step')}, tool {'on' if r['tool'] else 'off'}, flag {'on' if r['flag'] else 'off'}, {r['trials']} trials x {len(r['depths'])} depths; found / called\n")
        out.append("| cell | " + " | ".join(f"{L:,}" for L in Ls) + " |")
        out.append("|---|" + "---|" * len(Ls))
        names = []
        for k in r["cells"]:
            n = k.split("|")[0]
            if n not in names:
                names.append(n)
        for n in names:
            out.append(f"| {n} | " + " | ".join(f"{100 * r['cells'][f'{n}|{L}']['acc']:.0f}% / {100 * r['cells'][f'{n}|{L}']['called']:.0f}%" if f"{n}|{L}" in r["cells"] else "" for L in Ls) + " |")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--hay", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--tool", type=int, default=1)
    ap.add_argument("--flag", type=int, default=1)
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--lengths", default=",".join(str(x) for x in LENGTHS))
    ap.add_argument("--cells", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_new", type=int, default=24)
    ap.add_argument("--threshold", type=float, default=0.0)
    ap.add_argument("--batch_tokens", type=int, default=60_000)
    ap.add_argument("--min_after", type=int, default=0)
    ap.add_argument("--backoff", type=int, default=0)
    ap.add_argument("--fuzzy", type=int, default=0)
    ap.add_argument("--table", default="", help="comma list of result files: print the tables and stop")
    a = ap.parse_args(argv)
    if a.table:
        print(table(a.table.split(",")))
        return 0
    run(a.ckpt, a.hay, a.out, bool(a.tool), bool(a.flag), a.trials, tuple(int(x) for x in a.lengths.split(",")), seed=a.seed, cells=a.cells,
        max_new=a.max_new, threshold=a.threshold, batch_tokens=a.batch_tokens, min_after=a.min_after, backoff=bool(a.backoff), fuzzy=bool(a.fuzzy))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
