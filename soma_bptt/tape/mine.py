"""Candidate sites for a grep call in a real document (docs/SELF_GREP.md section 4), and the augmented document.

A site is a position ``t`` where the text is a few tokens into a passage that occurred earlier in the same document: the
``k`` tokens before ``t`` (the key) and at least ``m`` tokens from ``t`` on (the continuation) are found together earlier.
The call goes just before the continuation: the model has written the key, it greps the key, the tool shows the earlier
passage, the document goes on. Whether a call is kept is decided later by the seed's loss (``tape/build.py``); this module
only proposes sites and writes the calls with the real tool, so the text agrees with inference token for token.

Rules (all on token ids):
  * the key is the shortest of ``kmin..kmax`` tokens for which every hit of the tool continues like the document for at
    least ``m`` tokens; failing that, the shortest for which one hit does, and the call then asks for 10 tokens before
    each hit so that the passages can be told apart;
  * the earlier passage ends at least ``min_gap`` tokens before the site, unless a ``<|segment|>`` (a new file) lies
    between: a nearer one is still in the recurrent state;
  * sites are at least ``spacing`` tokens apart (far earlier passages take their place first), at most ``per_run`` per
    repeated passage, at most ``max_same_key`` per key;
  * in a chat only the assistant's own text takes a call (never inside another tool call, never in a user or tool turn).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from . import tool as T

_P = np.uint64(0x100000001B3)


@dataclass
class Params:
    kmin: int = 3
    kmax: int = 8
    m: int = 6
    min_gap: int = 96
    spacing: int = 192
    per_run: int = 2
    max_same_key: int = 2
    min_tail: int = 8                 # tokens that must follow a site in the document


@dataclass
class Site:
    t: int            # the call is inserted before document token t
    k: int            # key = doc[t-k:t]
    before: int
    after: int
    c: int            # tokens of the continuation that the tool's best hit shows (capped at 64)
    gap: int          # tokens between the end of the earlier key and the site's key
    cross: bool       # a <|segment|> lies between them


def ngram_hash(doc: np.ndarray, n: int) -> np.ndarray:
    """Polynomial hash of every n-gram (uint64 wrap-around); length ``len(doc) - n + 1``."""
    d = np.asarray(doc).astype(np.uint64)
    L = d.shape[0] - n + 1
    if L <= 0:
        return np.zeros(0, dtype=np.uint64)
    h = np.zeros(L, dtype=np.uint64)
    for j in range(n):
        h = h * _P + d[j:j + L] + np.uint64(1)
    return h


def previous_occurrence(doc: np.ndarray, n: int) -> np.ndarray:
    """For every n-gram start: the start of its most recent earlier occurrence, or -1. N-grams with a special token are
    left out."""
    doc = np.asarray(doc)
    L = doc.shape[0] - n + 1
    prev = np.full(max(L, 0), -1, dtype=np.int64)
    if L <= 1:
        return prev
    h = ngram_hash(doc, n)
    sp = np.concatenate(([0], np.cumsum(T.is_special(doc))))
    ok = (sp[n:n + L] - sp[:L]) == 0
    idx = np.flatnonzero(ok)
    if idx.size < 2:
        return prev
    order = idx[np.argsort(h[idx], kind="stable")]
    hs = h[order]
    same = hs[1:] == hs[:-1]
    prev[order[1:][same]] = order[:-1][same]
    return prev


def assistant_mask(doc: np.ndarray) -> np.ndarray:
    """True where a call may be inserted *before* the token: any ordinary token of a plain document; in a chat only the
    assistant's message text (not its JSON tool calls, not other roles)."""
    from ..data.tokenizer import get_tokenizer
    tok = get_tokenizer()
    doc = np.asarray(doc)
    special = T.is_special(doc)
    starts = np.flatnonzero(doc == tok.im_start)
    if starts.size == 0:
        return ~special
    I = T.ids()
    head = _assistant_header()
    ok = np.zeros(doc.shape[0], dtype=bool)
    ends = np.flatnonzero(doc == tok.im_end)
    for s in starts:
        s = int(s)
        if doc[s + 1:s + 1 + len(head)].tolist() != head:
            continue
        j = int(np.searchsorted(ends, s))
        e = int(ends[j]) if j < ends.size else doc.shape[0]
        ok[s + 1 + len(head):e] = True
    depth = np.cumsum((doc == tok.tool_call).astype(np.int64)) - np.cumsum((doc == tok.end_tool_call).astype(np.int64))
    ok &= (depth == 0) & ~special
    return ok


_HEAD: Optional[list] = None


def _assistant_header() -> list:
    global _HEAD
    if _HEAD is None:
        from ..data.tokenizer import get_tokenizer
        _HEAD = [int(x) for x in get_tokenizer().encode("assistant\n")]
    return _HEAD


def _common(a: np.ndarray, b: np.ndarray) -> int:
    n = min(a.shape[0], b.shape[0])
    if n == 0:
        return 0
    d = np.flatnonzero(a[:n] != b[:n])
    return int(d[0]) if d.size else n


def _try_site(doc: np.ndarray, t: int, seg_cum: np.ndarray, p: Params) -> Optional[tuple[int, int, int, bool, bool]]:
    """The key at ``t``: ``(k, c, gap, cross, ambiguous)``. The shortest key of ``kmin..kmax`` tokens for which every hit of
    the tool continues like the document for at least ``m`` tokens; if no length does that, the shortest for which one
    hit does (``ambiguous``: the result also shows passages that go on differently)."""
    tape = doc[:t]
    fallback = None
    for k in range(p.kmin, p.kmax + 1):
        if t - k < 1:
            break
        key = doc[t - k:t]
        if T.is_special(key).any():
            break
        spans = T.hit_spans(tape, key, 0, T.CAP)
        if not spans:
            break                                      # a longer key has no hit either
        best, n_match = None, 0
        for (_a, pos, e) in spans:
            c = _common(doc[pos + k:e], doc[t:t + T.CAP])
            if c >= p.m:
                n_match += 1
                if best is None:                       # the newest passage that continues like the document
                    best = (c, (t - k) - (pos + k), bool(seg_cum[t] - seg_cum[pos] > 0))
        if best is None:
            continue
        c, gap, cross = best
        if gap < p.min_gap and not cross:
            return None                                # the newest matching passage is still in the state
        if n_match == len(spans):
            return k, c, gap, cross, False
        if fallback is None:
            fallback = (k, c, gap, cross, True)
    return fallback


def candidates(doc: np.ndarray, rng: np.random.Generator, p: Params = Params(), allowed: Optional[np.ndarray] = None) -> list[Site]:
    """Every site the rules allow, before spacing: up to ``per_run`` per repeated passage."""
    doc = np.asarray(doc).astype(np.int64)
    n = p.kmin + p.m
    L = doc.shape[0]
    if L < 2 * n + p.min_gap:
        return []
    if allowed is None:
        allowed = assistant_mask(doc)
    prev = previous_occurrence(doc, n)
    has = prev >= 0
    if not has.any():
        return []
    I = T.ids()
    seg_cum = np.concatenate(([0], np.cumsum(doc == I.segment)))
    starts = np.flatnonzero(has & ~np.concatenate(([False], has[:-1])))
    ends = np.flatnonzero(has & ~np.concatenate((has[1:], [False])))      # last n-gram start of each run
    out: list[Site] = []
    for i, e in zip(starts, ends):
        i, run_end = int(i), int(e) + n                 # the repeated passage is doc[i:run_end]
        t = i + p.kmin
        made = tries = 0
        while made < p.per_run:
            if t + p.m > run_end or t + p.min_tail > L or not allowed[t - 1:t + p.m].all():
                break
            got = _try_site(doc, t, seg_cum, p)
            if got is None:
                if made == 0 and tries < p.kmax - p.kmin:
                    t += 1                              # a longer run-up may make the key unique enough
                    tries += 1
                    continue
                break
            k, c, gap, cross, amb = got
            after = next(a for a in T.AFTER_MENU if a >= min(c, T.CAP))
            before = T.BEFORE_MENU[-1] if amb else int(rng.choice(T.BEFORE_MENU, p=(0.6, 0.3, 0.1)))   # context tells the hits apart
            out.append(Site(t, k, before, after, c, gap, cross))
            made += 1
            t += max(min(c, after), p.spacing)          # further into a long passage: read on from where the result ends
    return out


def select(doc: np.ndarray, cands: Sequence[Site], p: Params = Params()) -> list[Site]:
    """Sites at least ``spacing`` apart, at most ``max_same_key`` per key. Far ones first: an earlier passage in another
    file or beyond a forced restart (4,096 tokens) cannot be in the state, so it takes the place before a near one."""
    order = sorted(cands, key=lambda s: (not (s.cross or s.gap >= 4096), -s.gap, s.t))
    taken: list[int] = []
    keys: dict = {}
    out = []
    for s in order:
        key = tuple(int(x) for x in doc[s.t - s.k:s.t])
        if keys.get(key, 0) >= p.max_same_key:
            continue
        j = int(np.searchsorted(taken, s.t))
        if (j > 0 and s.t - taken[j - 1] < p.spacing) or (j < len(taken) and taken[j] - s.t < p.spacing):
            continue
        taken.insert(j, s.t)
        keys[key] = keys.get(key, 0) + 1
        out.append(s)
    return sorted(out, key=lambda s: s.t)


def find_sites(doc: np.ndarray, rng: np.random.Generator, p: Params = Params(), allowed: Optional[np.ndarray] = None) -> list[Site]:
    doc = np.asarray(doc).astype(np.int64)
    return select(doc, candidates(doc, rng, p, allowed), p)


def augment(doc: np.ndarray, sites: Sequence[Site]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The document with a call and its result before every site. Returns ``(tokens, pos, ins)``: ``pos[i]`` is where
    site i's document token ``t`` sits in the new text, ``ins[i]`` the length of what was inserted before it. The tape of
    every call is the plain document up to the site."""
    doc = np.asarray(doc).astype(np.int64)
    parts, pos, ins = [], [], []
    at, shift = 0, 0
    for s in sorted(sites, key=lambda s: s.t):
        add = T.call_and_result(doc[:s.t], doc[s.t - s.k:s.t], s.before, s.after)
        parts.append(doc[at:s.t])
        parts.append(add)
        shift += add.shape[0]
        pos.append(s.t + shift)
        ins.append(add.shape[0])
        at = s.t
    parts.append(doc[at:])
    return np.concatenate(parts), np.asarray(pos, dtype=np.int64), np.asarray(ins, dtype=np.int64)
