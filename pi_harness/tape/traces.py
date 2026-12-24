"""Self-grep in the pi data: the tape flag in every document, and memory chats whose answer is looked up (docs/PI_HARNESS.md, part C).

The tool is the research's, unchanged (``soma_bptt/tape/tool.py``): ``<|grep|> B A key <|end_grep|>`` written by the model,
``<|grep_result|> hit … hit <|end_grep_result|>`` written by the decoder, exact token match on the tape, newest first, 3 hits.

What this module adds for the pi harness:

  with_flags      a chat document with ``<|tape_on|>`` where the decoder feeds it (after ``<|segment|>``, every 64 tokens). The
                  flag carries no loss. EVERY pi-harness document gets it: in pi the tape is always on.
  memory_doc      a chat built for recall of UNCOMMON text. The user states a fact with a value nobody could guess (a code, a
                  hash, an invented name, a path, a number); unrelated exchanges follow (real teacher chats used as filler, a few
                  hundred to several thousand tokens); the user asks for the fact; the assistant looks it up and answers.
                  The call is written in one of two places: at the START of the assistant's turn, with a key taken from the
                  question ("ask first, then answer"), or right before the value, with the words just written as the key (the
                  research's site). The builder tries keys and keeps one whose result holds the value.
                  A share of the questions ask for a fact that was never stated: the call finds only the question itself and
                  the assistant says that it was not told.
  value kinds     ``VALUE_KINDS``: generators of uncommon strings. None of them can produce the test strings of
                  ``pi_harness/tape/grep_eval.py`` or of the research's needle test (checked at import).
"""
from __future__ import annotations

import random
from typing import Optional, Sequence

import numpy as np

from soma_bptt.tape import tool as T

from .grep_eval import EVAL_ONLY

_C = "bcdfghjklmnprstvwz"
_V = "aeiou"
_SYL2 = tuple(c + v for c in _C for v in _V)                 # "ba", "be", ... : names made of these never equal an eval name (other syllables)
WORDS = ("anchor", "basil", "copper", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "juniper", "kestrel", "lumen", "maple", "nectar", "onyx", "pebble", "quartz", "russet",
         "saffron", "tundra", "umber", "velvet", "willow", "yarrow", "zenith", "alder", "birch", "cedar", "dune", "elm", "flint", "grove", "heron", "iris", "jade", "kelp", "larch", "moss")
IDENT = ("user", "order", "cache", "retry", "batch", "queue", "token", "shard", "index", "event", "audit", "probe", "relay", "route", "frame", "chunk", "sync", "lease", "quota", "merge",
         "parse", "render", "fetch", "store", "limit", "trace", "guard", "stage", "build", "deploy")
TLDS = ("example.com", "example.org", "internal", "corp.local", "lab.test", "dev.invalid")
for _name, _mine in (("ident_parts", IDENT), ("rare_words", WORDS)):
    assert not set(_mine) & set(EVAL_ONLY[_name]), f"a training list shares words with the eval's {_name}"
assert not any(s in _SYL2 for s in EVAL_ONLY["syl"])


def _name(rng) -> str:
    w = lambda: "".join(rng.choice(_SYL2) for _ in range(rng.randint(2, 3))).capitalize()
    return f"{w()} {w()}"


def _hex(rng, n: int) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


VALUE_KINDS = {
    "a number": lambda r: str(r.randint(10 ** r.randint(2, 6), 10 ** 7)),
    "a short hexadecimal id": lambda r: _hex(r, r.choice((6, 7, 8, 10, 12))),
    "an identifier in snake_case": lambda r: "_".join(r.sample(IDENT, r.randint(2, 3))) + r.choice(("", "", f"_{r.randint(2, 64)}", "_v2", "_id")),
    "the invented name of a person": _name,
    "a file path": lambda r: r.choice(("/srv", "/var/data", "/opt/app", "/home/deploy", "~/projects", "/mnt/store", "./build")) + "/" + "/".join(r.sample(IDENT, r.randint(1, 2))) + r.choice((".log", ".json", ".yaml", ".db", "", ".tar.gz", ".py")),
    "a host name": lambda r: f"{r.choice(WORDS)}-{r.randint(1, 99)}.{r.choice(TLDS)}",
    "an email address": lambda r: f"{r.choice(_SYL2)}{r.choice(_SYL2)}.{r.choice(WORDS)}@{r.choice(TLDS)}",
    "a code of letters and digits": lambda r: "".join(r.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(r.randint(2, 4))) + "-" + str(r.randint(100, 99999)),
    "a version number": lambda r: f"{r.randint(0, 12)}.{r.randint(0, 40)}.{r.randint(0, 99)}" + r.choice(("", "", "-rc1", "-beta")),
    "a port number": lambda r: str(r.randint(1024, 65000)),
    "a date": lambda r: f"{r.randint(2019, 2031)}-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}",
    "a time of day": lambda r: f"{r.randint(0, 23)}:{r.randint(0, 59):02d}",
    "two unusual words": lambda r: " ".join(r.sample(WORDS, 2)),
    "an amount of money": lambda r: f"${r.randint(3, 9999)}.{r.randint(0, 99):02d}",
    "a phone extension": lambda r: f"x{r.randint(1000, 9999)}",
    "a git commit hash": lambda r: _hex(r, r.choice((7, 8, 12))),
    "a branch name": lambda r: r.choice(("feature", "fix", "release", "hotfix")) + "/" + "-".join(r.sample(IDENT, 2)),
    "a measurement": lambda r: f"{r.randint(1, 999)}.{r.randint(0, 9)} {r.choice(('mm', 'kg', 'ms', 'MB', 'km', 'V', 'psi'))}",
    "a street address": lambda r: f"{r.randint(1, 999)} {r.choice(WORDS).capitalize()} {r.choice(('Street', 'Lane', 'Road', 'Avenue', 'Court'))}",
    "a license plate": lambda r: "".join(r.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(3)) + " " + str(r.randint(100, 9999)),
}


KEY_KINDS = (_name, VALUE_KINDS["an identifier in snake_case"], VALUE_KINDS["a code of letters and digits"], VALUE_KINDS["a host name"],
             lambda r: " ".join(w.capitalize() for w in r.sample(WORDS, 2)), lambda r: f"{r.choice(WORDS)}-{r.randint(2, 99)}")


# ── flags ─────────────────────────────────────────────────────────────────────────────────
GUARD = T.FLAG_GUARD


def place_flags(ids: np.ndarray, mask: np.ndarray, open_turn: bool = False, at: int = 0, due: bool = False) -> tuple:
    """The document with the tape flag where the pi runtime feeds it, and the mask carried along (0 at a flag).

    ONE causal rule for the data and for the runtime (``pi_harness/runtime/session.py`` follows it token for token):
      - a flag right after ``<|segment|>``;
      - a flag is due at every index of the stream that is a multiple of 64;
      - a due flag is fed at the first place that is allowed. Not allowed: inside a grep call or its result; in the last 8
        tokens before the assistant starts to write (the end of the prompt, role header included); before the assistant has
        written 8 tokens of its turn. After a grep result a flag may come at once.
    ``mask``: 1 = written by the assistant. ``open_turn``: the tokens are a prompt and the assistant writes next (the last 8
    tokens are guarded). ``at``, ``due``: the tokens continue a stream of ``at`` tokens (a flag may be waiting): the runtime's case. Returns (ids with flags, mask, due): ``due`` = a flag is still waiting at the end."""
    I = T.ids()
    ids = np.asarray(ids).astype(np.int64)
    mask = np.asarray(mask).astype(np.uint8)
    n = int(ids.shape[0])
    in_span = np.zeros(n, dtype=bool)                       # inside a grep call or its result
    after_result = np.zeros(n + 1, dtype=bool)
    for c, _r, e in T.grep_spans(ids):
        in_span[c:e] = True
        after_result[e] = True
    asst = (mask == 1) & ~in_span                           # text the assistant writes
    written = asst | in_span
    starts = np.flatnonzero(written & ~np.concatenate([[False], written[:-1]]))      # where the assistant begins to write
    tail = np.zeros(n, dtype=bool)                          # the last GUARD tokens before such a start
    for s0 in list(starts) + ([n] if open_turn else []):
        tail[max(0, s0 - GUARD):s0] = True
    start_at = np.zeros(n, dtype=bool)
    start_at[starts] = True
    out, m = [], []
    since = GUARD
    for i in range(n):
        if start_at[i]:
            since = 0
        if after_result[i]:
            since = GUARD
        if (at + len(out)) % T.FLAG_EVERY == 0 and at + len(out) > 0:
            due = True
        ok = not in_span[i] and not tail[i] and (not asst[i] or since >= GUARD)
        if due and ok:
            out.append(I.flag)
            m.append(0)
            due = False
        t = int(ids[i])
        out.append(t)
        m.append(int(mask[i]))
        if asst[i]:
            since += 1
        if t == I.segment:
            out.append(I.flag)
            m.append(0)
            due = False
    return np.asarray(out, dtype=np.int64), np.asarray(m, dtype=np.uint8), due


def with_flags(ids: np.ndarray, mask: np.ndarray) -> tuple:
    out, m, _ = place_flags(ids, mask)
    return out, m


# ── the call ──────────────────────────────────────────────────────────────────────────────
def _has(res, value: str, tok) -> bool:
    """The value is in the text of a result."""
    I = T.ids()
    return value in tok.decode([int(x) for x in res if int(x) < I.first_special])


def best_call(tape: np.ndarray, cue: Sequence[int], value: str, rng, tok, max_n: int = 4, slack: int = 0) -> Optional[np.ndarray]:
    """A call whose result holds ``value`` (as text): the key is an n-gram of ``cue`` (the question, or the words before the
    value). Among the keys that work, the one with the fewest matches on the tape; ties go to the longer key. None when no key works."""
    I = T.ids()
    cue = [int(x) for x in cue]
    best = None
    for n in range(min(max_n, len(cue)), 0, -1):
        for s in range(len(cue) - n + 1):
            key = cue[s:s + n]
            if any(k >= I.first_special for k in key):
                continue
            hits = T.find(tape, key)
            if hits.size == 0 or hits.size > 12:
                continue
            cand = (int(hits.size), -n)
            if best is not None and cand >= best[0]:
                continue
            for j, after in enumerate(T.AFTER_MENU):
                before = rng.choice(T.BEFORE_MENU)
                res = T.run(tape, [I.num[before], I.num[after], *key])
                if _has(res, value, tok):
                    if slack:                                # ask for more than the value needs (pifix: a value cut at the result's end was copied cut)
                        after = T.AFTER_MENU[min(j + slack, len(T.AFTER_MENU) - 1)]
                        res = T.run(tape, [I.num[before], I.num[after], *key])
                    best = (cand, np.concatenate([T.make_call(key, before, after), res]))
                    break
    return None if best is None else best[1]


def miss_call(tape: np.ndarray, cue: Sequence[int], rng) -> Optional[np.ndarray]:
    """A call for something that was never said: a key of 2 or 3 tokens from the question, not its first words, the one made of the
    least common tokens (a larger id is a rarer token in this vocabulary): the words that name the thing, as in a call that hits."""
    I = T.ids()
    cue = [int(x) for x in cue if int(x) < I.first_special]
    cands = []
    for n in (3, 2):
        for s in range(1 if len(cue) > n else 0, len(cue) - n + 1):
            key = cue[s:s + n]
            cands.append((-sum(key) / n, key))
    if not cands:
        return None
    key = min(cands)[1]
    before, after = rng.choice(T.BEFORE_MENU), rng.choice(T.AFTER_MENU[:3])
    return np.concatenate([T.make_call(key, before, after), T.run(tape, [I.num[before], I.num[after], *key])])


# ── memory chats ──────────────────────────────────────────────────────────────────────────
ACKS = ("Noted.", "Got it.", "Okay, noted.", "Understood.", "Thanks, I'll keep that in mind.", "Okay.", "Noted, thanks.", "Got it, I have that.")
NOT_TOLD = ("You have not told me that in this conversation.", "I don't see that anywhere in our conversation, so I can't say.", "That has not come up in this chat. Could you tell me?",
            "I can't find that in what you have told me.", "You did not mention that earlier, so I don't know.")


def memory_doc(rng, tok, item: dict, fillers: list, n_fill_tokens: int, where: str = "start", miss: bool = False, system: str = "") -> Optional[tuple]:
    """(ids, mask) of one memory chat, flags not yet added; None when no call can be built.

    ``item``: {"statement", "question", "answer", "kind"} with the placeholder ``{V}`` (``pi_harness/data/chat_gen.py``, family
    memitem). ``fillers``: [(user text, assistant text), ...] taken until ``n_fill_tokens`` tokens are between the fact and the
    question. ``where``: "start" = the call opens the assistant's turn; "value" = the call comes right before the value.
    ``miss``: the fact is NOT stated; the assistant says it was not told."""
    from soma_bptt.data import chatfmt
    from soma_bptt.data.chatfmt import Turn
    I = T.ids()
    gen = VALUE_KINDS.get(item.get("kind"))
    if gen is None or "{V}" not in item["statement"] or "{V}" not in item["answer"]:
        return None
    v = gen(rng)
    if "{K}" in item["statement"]:                                   # an uncommon name for the thing itself: the key the model must write is rare text too
        k = KEY_KINDS[rng.randrange(len(KEY_KINDS))](rng)
        item = {f: item[f].replace("{K}", k) for f in ("statement", "question", "answer")} | {"kind": item.get("kind")}
    turns = [Turn("system", system)] if system else []
    pre = rng.randint(0, min(2, len(fillers)))                       # a little chat before the fact, too
    it = iter(fillers)
    for _ in range(pre):
        u, a = next(it)
        turns += [Turn("user", u), Turn("assistant", a)]
    if not miss:
        turns += [Turn("user", item["statement"].replace("{V}", v)), Turn("assistant", rng.choice(ACKS))]
    n = 0
    for u, a in it:
        if n >= n_fill_tokens:
            break
        turns += [Turn("user", u), Turn("assistant", a)]
        n += (len(u) + len(a)) // 4
    answer = rng.choice(NOT_TOLD) if miss else item["answer"].replace("{V}", v)
    turns += [Turn("user", item["question"]), Turn("assistant", answer)]
    ids, mask = chatfmt.encode_conversation(turns, tok)
    ids, mask = ids.astype(np.int64), mask.astype(np.uint8)
    # the last assistant turn: <|im_start|> "assistant\n" [answer] <|im_end|> "\n" <|endoftext|>
    a_ids = tok.encode(answer)
    end = ids.shape[0] - 1 - len(tok.encode("\n")) - 1               # index of the answer's <|im_end|>
    a0 = end - len(a_ids)
    assert list(ids[a0:end]) == a_ids, "the answer is not where it should be"
    q_ids = tok.encode(item["question"])
    if miss:
        site = a0
        call = miss_call(ids[:site], q_ids, rng)
    elif where == "start":
        site = a0
        call = best_call(ids[:site], q_ids, v, rng, tok)
    else:
        lead = tok.encode(answer[:answer.find(v)].rstrip(" "))
        if list(ids[a0:a0 + len(lead)]) != lead or len(lead) < 2:    # the value does not start at a token boundary of the answer
            return None
        site = a0 + len(lead)
        call = best_call(ids[:site], lead[-8:], v, rng, tok)
    if call is None:
        return None
    n_call = int(np.flatnonzero(call == I.end_call)[0]) + 1
    cm = np.concatenate([np.ones(n_call, dtype=np.uint8), np.zeros(call.shape[0] - n_call, dtype=np.uint8)])     # the call is the model's, the result is the decoder's
    ids = np.concatenate([ids[:site], call, ids[site:]])
    mask = np.concatenate([mask[:site], cm, mask[site:]])
    return ids, mask


def add_tape(ids: np.ndarray, mask: np.ndarray, rng, share: float, tok) -> tuple:
    """Used by the builder on every document: with probability ``share`` the document gets the flag."""
    if rng.random() >= share:
        return np.asarray(ids), np.asarray(mask)
    return with_flags(ids, mask)
