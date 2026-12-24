"""The self-grep tool: the model searches its own tape (docs/SELF_GREP.md).

One implementation for the data builder and the decode harness, so training text and inference agree token for token.

The tool has five tokens of its own. They sit in rows of the vocabulary that nothing else uses (ids 200,027 to 200,031;
the model's vocabulary is padded to 200,064, so the head keeps its size). The first version wrote the call on the
``<|tool_call|>`` / ``<|tool_result|>`` markers of the agent data; a model trained on it then expected ``grep`` after
every ``<|tool_call|>`` and lost 13 nats on the first token of every real tool call (pilot, 2026-11-14).

    <|tape_on|>        the flag: the tape tool is on
    <|grep|> B A key <|end_grep|>                          the call, written by the model
    <|grep_result|> hit "…" hit "…" hit <|end_grep_result|>    the result, written by the decoder

B and A are one token each (decimal 0..64), the key is 1 to ``MAX_KEY`` ordinary tokens. A hit is an exact token match
of the key on the tape with at least one tape token after it (so the words the model just wrote before the call are not
a hit), newest first, at most ``MAX_HITS``. A hit is rendered as up to B tokens before it, the key, and up to A tokens
after it; the context stops at a special token and at the ends of the tape. No hit gives the empty result.

The tape is every token of the session except the calls, their results and the flag (``tape_of``).

The flag. The decoder feeds it after every ``<|segment|>`` and at every position that is a multiple of ``FLAG_EVERY`` (so
also at every forced state restart); the tape documents of the training data carry it in the same places
(``add_flags``). The model learns to call only where the flag is in its state: text without the flag (the plain corpus,
a decoder with the tool off) is not touched.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional, Sequence

import numpy as np

MAX_HITS = 3
CAP = 64            # most tokens of context on either side of a hit
MAX_KEY = 16        # most tokens in a key
MAX_CALL = 2 + MAX_KEY          # most tokens between the two call markers
BEFORE_MENU = (0, 5, 10)
AFTER_MENU = (10, 20, 40, 64)
FLAG_EVERY = 64
FLAG_GUARD = 8      # no flag within this many tokens before a call (the key is the text right before the call)


NAMES = {200027: "<|tape_on|>", 200028: "<|grep|>", 200029: "<|end_grep|>", 200030: "<|grep_result|>", 200031: "<|end_grep_result|>"}


class Ids:
    """Token ids of the format (one instance, built from the tokenizer once)."""

    def __init__(self) -> None:
        from ..data.tokenizer import get_tokenizer
        t = get_tokenizer()
        one = lambda s: self._one(t, s)
        self.flag, self.call, self.end_call, self.result, self.end_result = sorted(NAMES)
        assert self.flag >= t.n_vocab, "the tape tokens must sit above every token the tokenizer knows"
        # SOMA_TAPE_FORMAT=v1: the first format, on the agents' tool markers with the word "grep". Only for scoring
        # sites with the reader of the pilot (mn-tape-reader), which was trained on it; nothing is written in it.
        self.legacy = os.environ.get("SOMA_TAPE_FORMAT", "") == "v1"
        if self.legacy:
            self.call, self.end_call, self.result, self.end_result = int(t.tool_call), int(t.end_tool_call), int(t.tool_result), int(t.end_tool_result)
            self.flag = int(t.special_id("<|endofprompt|>"))
            self.grep, self.space = one("grep"), one(" ")
        self.segment, self.eot = int(t.segment), int(t.eot)
        self.sep = one("…")
        self.num = {n: one(str(n)) for n in range(CAP + 1)}          # value -> token
        self.num_of = {v: k for k, v in self.num.items()}            # token -> value
        self.first_special = int(t.eot)                              # 199,999: every id from here on is a special token
        assert len(self.num_of) == CAP + 1

    @staticmethod
    def _one(t, s: str) -> int:
        e = t.encode(s)
        assert len(e) == 1, f"{s!r} is not one token: {e}"
        return int(e[0])


def show(tokens) -> str:
    """Text of a token sequence that may hold tape tokens (the tokenizer does not know them)."""
    from ..data.tokenizer import get_tokenizer
    t = get_tokenizer()
    out, run = [], []
    for x in (int(v) for v in tokens):
        if x in NAMES:
            if run:
                out.append(t.decode(run))
                run = []
            out.append(NAMES[x])
        else:
            run.append(x)
    if run:
        out.append(t.decode(run))
    return "".join(out)


@lru_cache(maxsize=1)
def ids() -> Ids:
    return Ids()


def is_special(tokens: np.ndarray) -> np.ndarray:
    return np.asarray(tokens) >= ids().first_special


# ── the call ───────────────────────────────────────────────────────────────────────────────────────
def make_call(key: Sequence[int], before: int, after: int) -> np.ndarray:
    """The whole call, both markers included."""
    I = ids()
    key = [int(k) for k in key]
    assert 1 <= len(key) <= MAX_KEY and 0 <= before <= CAP and 0 <= after <= CAP
    assert all(k < I.first_special for k in key), "a key holds no special token"
    if I.legacy:
        return np.asarray([I.call, I.grep, I.space, I.num[int(before)], I.space, I.num[int(after)], *key, I.end_call], dtype=np.int64)
    return np.asarray([I.call, I.num[int(before)], I.num[int(after)], *key, I.end_call], dtype=np.int64)


def parse_call(body: Sequence[int]) -> Optional[tuple[int, int, list[int]]]:
    """The tokens between the two call markers -> (before, after, key), or None when the call is not well formed."""
    I = ids()
    b = [int(x) for x in body]
    if I.legacy:
        if len(b) < 6 or b[0] != I.grep or b[1] != I.space or b[3] != I.space:
            return None
        b = [b[2], b[4], *b[5:]]
    if len(b) < 3 or len(b) > MAX_CALL or b[0] not in I.num_of or b[1] not in I.num_of:
        return None
    key = b[2:]
    if any(k >= I.first_special for k in key):
        return None
    return I.num_of[b[0]], I.num_of[b[1]], key


# ── the search ─────────────────────────────────────────────────────────────────────────────────────
def find(tape: np.ndarray, key: Sequence[int]) -> np.ndarray:
    """Start positions of every exact match of ``key`` that has at least one tape token after it, ascending."""
    tape = np.asarray(tape)
    k = len(key)
    n = int(tape.shape[0])
    if k == 0 or n < k + 1:
        return np.zeros(0, dtype=np.int64)
    pos = np.flatnonzero(tape[:n - k] == int(key[0]))
    for j in range(1, k):
        if pos.size == 0:
            break
        pos = pos[tape[pos + j] == int(key[j])]
    return pos.astype(np.int64)


def hit_spans(tape: np.ndarray, key: Sequence[int], before: int, after: int, max_hits: int = MAX_HITS) -> list[tuple[int, int, int]]:
    """``[(context start, match start, context end)]`` of the newest ``max_hits`` hits, newest first."""
    tape = np.asarray(tape)
    I = ids()
    k = len(key)
    n = int(tape.shape[0])
    before, after = min(int(before), CAP), min(int(after), CAP)
    out = []
    for p in find(tape, key)[::-1][:max_hits]:
        p = int(p)
        a = p
        while a > 0 and p - a < before and tape[a - 1] < I.first_special:
            a -= 1
        e = p + k
        while e < n and e - (p + k) < after and tape[e] < I.first_special:
            e += 1
        out.append((a, p, e))
    return out


def render(tape: np.ndarray, spans: Sequence[tuple[int, int, int]]) -> np.ndarray:
    """The result, both markers included."""
    I = ids()
    tape = np.asarray(tape)
    parts: list[int] = [I.result]
    for i, (a, _p, e) in enumerate(spans):
        if i:
            parts.append(I.sep)
        parts.extend(int(x) for x in tape[a:e])
    parts.append(I.end_result)
    return np.asarray(parts, dtype=np.int64)


def run(tape: np.ndarray, body: Sequence[int]) -> np.ndarray:
    """Answer one call (``body``: the tokens between the call markers). A malformed call gets the empty result."""
    c = parse_call(body)
    if c is None:
        return render(tape, [])
    before, after, key = c
    return render(tape, hit_spans(tape, key, before, after))


def call_and_result(tape: np.ndarray, key: Sequence[int], before: int, after: int) -> np.ndarray:
    """What the data builder inserts at a site: the call followed by the tool's answer on ``tape``."""
    call = make_call(key, before, after)
    return np.concatenate([call, run(tape, call[1:-1])])


# ── the tape and the masks ─────────────────────────────────────────────────────────────────────────
def grep_spans(tokens: np.ndarray) -> list[tuple[int, int, int]]:
    """``[(call start, result start, end)]`` of every call in ``tokens`` (end exclusive; result start = end of the
    call; a call with no result yet has result start = end). A call or a result cut off by the end of ``tokens`` runs to
    the end."""
    I = ids()
    tokens = np.asarray(tokens)
    n = int(tokens.shape[0])
    out = []
    for c in np.flatnonzero(tokens == I.call):
        c = int(c)
        ends = np.flatnonzero(tokens[c:c + MAX_CALL + 2] == I.end_call)
        if ends.size == 0:
            out.append((c, n, n) if c + MAX_CALL + 2 >= n else (c, c + MAX_CALL + 2, c + MAX_CALL + 2))
            continue
        r = c + int(ends[0]) + 1
        if r < n and int(tokens[r]) == I.result:
            close = np.flatnonzero(tokens[r:] == I.end_result)
            e = r + int(close[0]) + 1 if close.size else n
        else:
            e = r
        out.append((c, r, e))
    return out


def tape_of(tokens: np.ndarray) -> np.ndarray:
    """The session without its grep calls, their results and the flag."""
    tokens = np.asarray(tokens)
    keep = tokens != ids().flag
    for c, _r, e in grep_spans(tokens):
        keep[c:e] = False
    return tokens[keep]


def result_mask(window: np.ndarray, dangling: bool = False) -> np.ndarray:
    """True at every token of ``window`` that the decoder writes, not the model: a result with its two markers, and the
    flag. ``dangling``: the window may start inside a result (a window cut from a tape document): the tokens up to and
    including a leading result end that no result start of this window opened are masked too."""
    I = ids()
    w = np.asarray(window)
    n = int(w.shape[0])
    m = w == I.flag                                   # the flag is the decoder's token too
    closes = np.flatnonzero(w == I.end_result)
    opens = np.flatnonzero(w == I.result)
    if dangling and closes.size and (opens.size == 0 or closes[0] < opens[0]):
        m[:int(closes[0]) + 1] = True
    for o in opens:
        o = int(o)
        j = int(np.searchsorted(closes, o))
        e = int(closes[j]) + 1 if j < closes.size else n
        m[o:e] = True
    return m


def add_flags(tokens: np.ndarray, every: int = FLAG_EVERY, guard: int = FLAG_GUARD, end_guard: int = 0) -> np.ndarray:
    """The stream with the flag in place: after every ``<|segment|>``, and at every index that is a multiple of ``every``
    (the next free place when that index is inside a grep call or result, or within ``guard`` tokens before a call).
    ``end_guard``: no flag within that many tokens of the end either (a prompt: a call may follow it). The input holds
    no flag."""
    I = ids()
    tokens = np.asarray(tokens).astype(np.int64)
    n = int(tokens.shape[0])
    spans = grep_spans(tokens)
    if not spans and n and int(tokens[0]) == I.segment and not (tokens[1:] == I.segment).any():
        k = np.arange(1, (n + n // every + 2) // every + 2)          # plain text of one file: the places are known
        at = np.concatenate(([1], every * k - k))
        at = at[at <= n - end_guard] if end_guard else at[at <= n]
        return np.insert(tokens, at, I.flag)
    blocked = np.zeros(n + 1, dtype=bool)             # blocked[i]: no flag may be put before token i
    for c, _r, e in spans:
        blocked[max(0, c - guard) + 1:e] = True
    if end_guard:
        blocked[max(0, n - end_guard) + 1:] = True
    out: list = []
    due = False
    for i in range(n):
        if (len(out) % every == 0 and len(out) > 0) or due:
            if blocked[i]:
                due = True
            else:
                out.append(I.flag)
                due = False
        t = int(tokens[i])
        out.append(t)
        if t == I.segment:
            out.append(I.flag)
            due = False
    return np.asarray(out, dtype=np.int64)
