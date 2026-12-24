"""Self-grep where the seed never asks: facts said in running PROSE and asked in other words, and values ASSIGNED IN CODE and
used later (agent pifix, 2026-11-28). The pi seed finds 4% there (docs/PI_HARNESS.md section 10; grep_eval cells frame:prose,
frame:code); the research's tape data and the memory chats never had these shapes.

One document = ``<|segment|>`` + real text of the research corpus (TRAINING split only: documents before each shard's 1% held-out
cut; long documents for prose, code for code) with 2 to 4 facts put in, each asked for once or twice later, 300 to 7,000 tokens
on, most of them across a state restart:

  prose   "In the end, Lena Okafor settled on 48213, as everyone expected."  ...  "What did Lena Okafor settle on? Lena Okafor settled on"
          <|grep|> 0 10 settled on <|end_grep|> <|grep_result|>... <|end_grep_result|> " 48213" ...
          Twenty-four verb phrases, each with its question form; leads and tails around them. The grep_eval wording ("ended up with")
          is never produced.
  code    an assignment in one of eight languages ("cache_dir = \"/var/lib/x\"", "const RETRY_LIMIT = 7;", ...) and later a line that uses
          the name and shows its value in a comment ("print(cache_dir)  # ->", "assert RETRY_LIMIT ==", "console.log(apiHost); //", ...),
          then a call whose key is the NAME and the assignment operator ("cache_dir =") and the value. The grep_eval wording
          (``print(x)  # prints``) is never produced.

The call is the research's (``soma_bptt/tape/tool.py``); its result is the tool's own answer on the tape before it. Loss: every
token is scored except the flag and the grep results (the research's tape documents are scored the same way). Names and words
come from ``soma_bptt/tape/synth.py`` (checked there against the needle test) and ``traces.py`` (checked against grep_eval).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from soma_bptt.tape import synth as S
from soma_bptt.tape import tool as T

from . import traces as TR
from .grep_eval import EVAL_ONLY

PHRASES = (("settled on", "What did {k} settle on?"), ("went with", "What did {k} go with?"), ("was given", "What was {k} given?"), ("was assigned", "What was {k} assigned?"),
           ("chose", "What did {k} choose?"), ("picked", "Which one did {k} pick?"), ("received", "What did {k} receive?"), ("wound up with", "What did {k} wind up with?"),
           ("landed on", "What did {k} land on?"), ("kept", "What did {k} keep?"), ("was handed", "What was {k} handed?"), ("walked away with", "What did {k} walk away with?"),
           ("opted for", "What did {k} opt for?"), ("decided on", "What did {k} decide on?"), ("came away with", "What did {k} come away with?"), ("was left with", "What was {k} left with?"),
           ("took home", "What did {k} take home?"), ("ordered", "What did {k} order?"), ("voted for", "What did {k} vote for?"), ("bought", "What did {k} buy?"),
           ("brought", "What did {k} bring?"), ("asked for", "What did {k} ask for?"), ("signed for", "What did {k} sign for?"), ("was promised", "What was {k} promised?"))
PRE = ("", "", "In the end, ", "After a long discussion, ", "That spring, ", "Eventually ", "By the end of the meeting, ", "Once the votes were counted, ", "Without much fuss, ",
       "To everyone's surprise, ", "Later that week, ", "According to the minutes, ", "After some hesitation, ")
POST = (".", ".", ", as everyone expected.", ", which surprised no one.", " and moved on.", ", and that settled it.", " without complaint.", ", or so the story goes.", " that day.")
ASK = ("{q}", "{q}", "So, {ql}", "Quick check: {ql}", "{q} Let me look back.", "Now, {ql}", "{q} I had forgotten.", "And {ql}")
CODE = (  # (assignment, use lines that end right before the value; {n} = the name, {v} = the value as written)
    ("python", "{n} = {v}", ("print({n})  # ->", "print({n})  # output:", "assert {n} ==", ">>> {n}\n", "log.info(\"%s\", {n})  # logs", "# {n} is")),
    ("javascript", "const {n} = {v};", ("console.log({n}); //", "// {n} is", "expect({n}).toBe(")),
    ("shell", "{N}={v}", ("echo \"${N}\"   # gives", "# {N} is set to")),
    ("go", "{n} := {v}", ("fmt.Println({n}) // ->", "// {n} holds")),
    ("rust", "let {n} = {v};", ("println!(\"{{}}\", {n}); // ->", "assert_eq!({n},")),
    ("ruby", "{n} = {v}", ("puts {n}  # =>", "p {n} # =>")),
    ("c", "#define {N} {v}", ("printf(\"%d\\n\", {N}); /* ->", "/* {N} is")),
    ("yaml", "{n}: {v}", ("# {n} is", "# value of {n}:")),
)
_BAN_EVAL = ("ended up with", "# prints")
assert not any(b in x for b in _BAN_EVAL for p in PHRASES for x in p) and not any(b in u for b in _BAN_EVAL for c in CODE for u in c[2])
NAME_PARTS = TR.IDENT
assert not set(NAME_PARTS) & set(EVAL_ONLY["ident_parts"])


class _R:
    """numpy Generator with the random.Random methods traces.py's value generators use."""

    def __init__(self, g) -> None:
        self.g = g

    def random(self):
        return float(self.g.random())

    def randint(self, a, b):
        return int(self.g.integers(a, b + 1))

    def choice(self, s):
        return s[int(self.g.integers(len(s)))]

    def sample(self, s, k):
        return [s[int(i)] for i in self.g.choice(len(s), size=k, replace=False)]


def _prose_item(r: _R) -> tuple:
    """(statement text, ask text, restatement up to the value, value)."""
    k = r.choice((S._entity(r.g), TR._name(r), S._key(r.g)))
    kind = r.choice(list(TR.VALUE_KINDS))
    v = TR.VALUE_KINDS[kind](r)
    ph, q = r.choice(PHRASES)
    st = f"{r.choice(PRE)}{k} {ph} {v}{r.choice(POST)}"
    if st[0].islower():
        st = st[0].upper() + st[1:]
    qq = q.format(k=k)
    ask = r.choice(ASK).format(q=qq, ql=qq[0].lower() + qq[1:])
    return st, ask + " ", f"{k} {ph}", v


def _code_item(r: _R) -> tuple:
    """(assignment line, use line up to the value, key text, value as written)."""
    lang, asg, uses = r.choice(CODE)
    parts = r.sample(NAME_PARTS, r.randint(2, 3))
    n = "_".join(parts) if lang not in ("javascript",) or r.random() < 0.5 else parts[0] + "".join(p.capitalize() for p in parts[1:])
    N = "_".join(p.upper() for p in parts)
    kind = r.choice(("a number", "a short hexadecimal id", "a file path", "a host name", "a version number", "a port number", "an identifier in snake_case", "a code of letters and digits", "a date"))
    raw = TR.VALUE_KINDS[kind](r)
    num = raw.isdigit()
    v = raw if (num or lang == "yaml") else (f"\"{raw}\"" if lang != "shell" or r.random() < 0.7 else raw)
    if lang == "c" and not num:
        v = f"\"{raw}\""
    line = asg.format(n=n, N=N, v=v)
    use = r.choice(uses).format(n=n, N=N)
    name = N if lang in ("shell", "c") else n
    key = asg.split("{v}")[0].format(n=n, N=N).rstrip()               # "cache_dir =", "const RETRY_LIMIT =", "#define RETRY_LIMIT", "API_HOST="
    if lang == "c":
        key = f"#define {N}"
    return line, use, key, raw, name


def make_doc(tok, hay: np.ndarray, ends: Optional[np.ndarray], g, family: str) -> Optional[tuple]:
    """(ids, mask) of one document of ``family`` (prose | code) with the flags in place, or None."""
    r = _R(g)
    I = T.ids()
    L = int(np.exp(g.uniform(np.log(1500), np.log(9000))))
    s0 = int(g.integers(0, max(1, hay.shape[0] - L)))
    h = hay[s0:s0 + L]
    e = None if ends is None else ends[s0:s0 + L]
    events = []                                                       # (pos, order, kind, payload)
    for _ in range(int(g.integers(2, 5))):
        p0 = int(g.integers(0, max(1, int(0.45 * h.shape[0]))))
        if e is not None:
            p0 = S._snap(h, p0, e) if 0 < p0 < h.shape[0] else p0
        if family == "prose":
            st, ask, re_, v = _prose_item(r)
            events.append((p0, 0, "state", "\n\n" + st + "\n\n"))
            at = p0
            for _k in range(int(g.integers(1, 3))):
                at += int(np.exp(g.uniform(np.log(300), np.log(7000))))
                if at >= h.shape[0]:
                    break
                p1 = S._snap(h, at, e) if e is not None else at
                events.append((max(p1, p0), 1, "ask", ("\n\n" + ask + re_, " " + v, v)))
        else:
            line, use, key, raw, name = _code_item(r)
            events.append((p0, 0, "state", "\n\n```\n" + line + "\n```\n\n"))
            at = p0
            for _k in range(int(g.integers(1, 3))):
                at += int(np.exp(g.uniform(np.log(300), np.log(7000))))
                if at >= h.shape[0]:
                    break
                p1 = S._snap(h, at, e) if e is not None else at
                sep = "" if use.endswith(("\n", "(")) else " "
                events.append((max(p1, p0), 1, "ask", ("\n\n```\n" + use, sep + raw + ("" if use.endswith("(") else ""), raw, key)))
    events.sort(key=lambda x: (x[0], x[1]))
    out = [np.asarray([tok.segment], dtype=np.int64)]
    mask = [np.ones(1, dtype=np.uint8)]
    at, n_calls = 0, 0
    for pos, order, kind, pay in events:
        out.append(h[at:pos].astype(np.int64))
        mask.append(np.ones(pos - at, dtype=np.uint8))
        at = pos
        if kind == "state":
            t = np.asarray(tok.encode(pay), dtype=np.int64)
            out.append(t)
            mask.append(np.ones(t.shape[0], dtype=np.uint8))
            continue
        lead = np.asarray(tok.encode(pay[0]), dtype=np.int64)
        val = np.asarray(tok.encode(pay[1] + ("\n```\n\n" if family == "code" else "\n\n")), dtype=np.int64)
        tape = T.tape_of(np.concatenate(out + [lead]))
        rng_ = __import__("random").Random(int(g.integers(1 << 30)))
        if family == "prose":
            call = TR.best_call(tape, lead[-8:], pay[2], rng_, tok, slack=1)
        else:
            call = None
            for key in (pay[3], pay[3].split()[-1] if " " in pay[3] else pay[3]):
                kt = tok.encode(key)
                if not kt or len(kt) > T.MAX_KEY:
                    continue
                for j, after in enumerate(T.AFTER_MENU):
                    res = T.run(tape, [I.num[0], I.num[after], *kt])
                    if TR._has(res, pay[2], tok):
                        after = T.AFTER_MENU[min(j + 1, len(T.AFTER_MENU) - 1)]       # one step more than the value needs (build v5)
                        call = np.concatenate([T.make_call(kt, 0, after), T.run(tape, [I.num[0], I.num[after], *kt])])
                        break
                if call is not None:
                    break
        out.append(lead)
        mask.append(np.ones(lead.shape[0], dtype=np.uint8))
        if call is not None:
            nc = int(np.flatnonzero(call == I.end_call)[0]) + 1
            out.append(call)
            mask.append(np.concatenate([np.ones(nc, dtype=np.uint8), np.zeros(call.shape[0] - nc, dtype=np.uint8)]))
            n_calls += 1
        out.append(val)
        mask.append(np.ones(val.shape[0], dtype=np.uint8))
    out.append(h[at:].astype(np.int64))
    mask.append(np.ones(h.shape[0] - at, dtype=np.uint8))
    out.append(np.asarray([tok.eot], dtype=np.int64))
    mask.append(np.ones(1, dtype=np.uint8))
    if n_calls == 0:
        return None
    ids = T.add_flags(np.concatenate(out))                            # the research's flag rule for plain text (no flag just before a call)
    return ids, (~T.result_mask(ids)).astype(np.uint8)               # results and flags carry no loss; every other token does


def train_tokens(shard_dir, max_tokens: int = 30_000_000, holdout_frac: float = 0.01, min_doc: int = 1500) -> np.ndarray:
    """Documents of the TRAINING split of a source (before each shard's held-out cut), special tokens removed, as one array."""
    from soma_bptt.data.shards import ShardReader, iter_source_shards
    parts, n = [], 0
    for sid in iter_source_shards(shard_dir):
        r = ShardReader.open(shard_dir, sid)
        for i in range(0, r.split_point(holdout_frac)):
            d = np.asarray(r.doc(i), dtype=np.int64)
            if d.shape[0] < min_doc:
                continue
            d = d[~T.is_special(d)]
            parts.append(d)
            n += d.shape[0]
            if n >= max_tokens:
                return np.concatenate(parts)
    return np.concatenate(parts)
