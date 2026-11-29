"""Self-grep: the model searches the text of its own session ("the tape").

The tool has five tokens of its own, in rows of the vocabulary that nothing else uses (ids 200,027 to 200,031):

    <|tape_on|>                                             the flag: the tool is on (fed by the runtime)
    <|grep|> B A key <|end_grep|>                           the call, written by the model
    <|grep_result|> hit "…" hit "…" hit <|end_grep_result|>   the result, written by the runtime

B and A are one token each (decimal 0..64), the key is 1 to ``MAX_KEY`` ordinary tokens. A hit is an exact token match of
the key on the tape with at least one tape token after it, newest first, at most ``MAX_HITS``. A hit is shown as up to B
tokens before it, the key, and up to A tokens after it; the context stops at a control token and at the ends of the tape.
No hit gives the empty result.

The tape is every token of the session except the calls, their results and the flag (``tape_of``). None of this is sent to
the client: pi never sees a grep call or its result.

The flag is fed after ``<|segment|>`` and whenever the stream reaches a multiple of ``FLAG_EVERY`` tokens, at the first
place that is allowed (``place_flags``). The model was trained with the flag in the same places.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional, Sequence

import numpy as np

MAX_HITS = 3
CAP = 64            # most tokens of context on either side of a hit
MAX_KEY = 16        # most tokens in a key
MAX_CALL = 2 + MAX_KEY          # most tokens between the two call markers
FLAG_EVERY = 64
GUARD = 8           # no flag within this many tokens before the model starts to write, nor in its first 8 tokens

NAMES = {200027: "<|tape_on|>", 200028: "<|grep|>", 200029: "<|end_grep|>", 200030: "<|grep_result|>", 200031: "<|end_grep_result|>"}


class Ids:
    """Token ids of the format (one instance, built from the tokenizer once)."""

    def __init__(self) -> None:
        from .tokenizer import get_tokenizer
        t = get_tokenizer()
        self.flag, self.call, self.end_call, self.result, self.end_result = sorted(NAMES)
        assert self.flag >= t.n_vocab, "the tape tokens must sit above every token the tokenizer knows"
        self.segment, self.eot = int(t.segment), int(t.eot)
        self.sep = self._one(t, "…")
        self.num = {n: self._one(t, str(n)) for n in range(CAP + 1)}   # value -> token
        self.num_of = {v: k for k, v in self.num.items()}              # token -> value
        self.first_special = int(t.eot)                                # 199,999: every id from here on is a control token
        assert len(self.num_of) == CAP + 1

    @staticmethod
    def _one(t, s: str) -> int:
        e = t.encode(s)
        assert len(e) == 1, f"{s!r} is not one token: {e}"
        return int(e[0])


@lru_cache(maxsize=1)
def ids() -> Ids:
    return Ids()


# ── the call ───────────────────────────────────────────────────────────────────────────────────────
def parse_call(body: Sequence[int]) -> Optional[tuple[int, int, list[int]]]:
    """The tokens between the two call markers -> (before, after, key), or None when the call is not well formed."""
    I = ids()
    b = [int(x) for x in body]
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


def run(tape: np.ndarray, body: Sequence[int], min_after: int = 0, backoff: bool = False) -> np.ndarray:
    """Answer one call (``body``: the tokens between the call markers). A malformed call gets the empty result.

    ``min_after``: return at least this many tokens after each hit, whatever the call asks for.
    ``backoff``: a key that finds nothing is tried again without its first token, down to 2 tokens."""
    c = parse_call(body)
    if c is None:
        return render(tape, [])
    before, after, key = c
    after = max(after, min(int(min_after), CAP))
    while True:
        spans = hit_spans(tape, key, before, after)
        if spans or not backoff or len(key) <= 2:
            return render(tape, spans)
        key = key[1:]


# ── the tape ───────────────────────────────────────────────────────────────────────────────────────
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


# ── the flag ───────────────────────────────────────────────────────────────────────────────────────
def place_flags(ids_in: np.ndarray, mask: np.ndarray, open_turn: bool = False, at: int = 0, due: bool = False) -> tuple:
    """The tokens with the tape flag where the runtime feeds it, and the mask carried along (0 at a flag).

    The rule (the training text follows the same one):
      - a flag right after ``<|segment|>``;
      - a flag is due at every index of the stream that is a multiple of 64;
      - a due flag is fed at the first place that is allowed. Not allowed: inside a grep call or its result; in the last 8
        tokens before the assistant starts to write (the end of the prompt, role header included); before the assistant has
        written 8 tokens of its turn. After a grep result a flag may come at once.
    ``mask``: 1 = written by the assistant. ``open_turn``: the tokens are a prompt and the assistant writes next (the last 8
    tokens are guarded). ``at``, ``due``: the tokens continue a stream of ``at`` tokens (a flag may be waiting).
    Returns (ids with flags, mask, due): ``due`` = a flag is still waiting at the end."""
    I = ids()
    toks = np.asarray(ids_in).astype(np.int64)
    mask = np.asarray(mask).astype(np.uint8)
    n = int(toks.shape[0])
    in_span = np.zeros(n, dtype=bool)                       # inside a grep call or its result
    after_result = np.zeros(n + 1, dtype=bool)
    for c, _r, e in grep_spans(toks):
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
        if (at + len(out)) % FLAG_EVERY == 0 and at + len(out) > 0:
            due = True
        ok = not in_span[i] and not tail[i] and (not asst[i] or since >= GUARD)
        if due and ok:
            out.append(I.flag)
            m.append(0)
            due = False
        t = int(toks[i])
        out.append(t)
        m.append(int(mask[i]))
        if asst[i]:
            since += 1
        if t == I.segment:
            out.append(I.flag)
            m.append(0)
            due = False
    return np.asarray(out, dtype=np.int64), np.asarray(m, dtype=np.uint8), due
