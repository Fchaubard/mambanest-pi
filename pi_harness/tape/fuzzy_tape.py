"""Upgraded MemGPT-style local self-grep tape responder (``<|grep|> B A key <|end_grep|>``).

Preserves 100% wire-token compatibility with ``soma_bptt/tape/tool.py`` (ids 200027..200031)
across both PyTorch (``TapeDecoder``, ``PiSession``, ``MixEngine``) and Mac MLX (``PiSession``):

  0. **Session-History Meta-Transcript & Persona Fast Paths**:
     - Meta-session transcript queries (``first message``, ``opening message``, ``last thing``, ``recent messages``,
       ``conversation summary``, ``talked about``) deterministically return User Turn #1 (+ recent user/assistant turns).
     - Persona / user-name declarations (``your name``, ``call me``) return only genuine historical user declaration turns
       (including ``no, your name is Toby`` / lowercase declarations).
  1. **Exact-match fast path**: Vectorized exact token search + BPE leading-whitespace / punctuation
     variants + rare-token left/right backoff on historical tape before trailing prompt echo.
  2. **Incremental Cached Substring + BM25 / Rare-Token Line Fallback**.
  3. **Line-Boundary & Identifier Snapping**.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Optional, Sequence

import numpy as np

from soma_bptt.tape import tool as T

DEFAULT_MAX_HIT_TOKENS = 48
MAX_HITS = T.MAX_HITS

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "could",
    "did", "do", "does", "done", "end", "ended", "for", "from", "get", "got", "had",
    "has", "have", "he", "her", "here", "him", "his", "how", "i", "if", "in", "into",
    "is", "it", "its", "just", "keep", "let", "like", "look", "make", "me", "mind",
    "my", "no", "not", "now", "of", "on", "one", "only", "or", "our", "out", "please",
    "print", "prints", "return", "said", "say", "see", "set", "she", "should", "so",
    "some", "tell", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "to", "told", "up", "us", "use", "used", "value", "was", "way",
    "we", "were", "what", "when", "where", "which", "who", "why", "will", "with",
    "would", "you", "your",
})

_IDENT_CHARS = frozenset(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_./:~$-")
_WORD_RE = re.compile(r"[A-Za-z0-9_./-]+")
_ALNUM_RE = re.compile(r"[a-z0-9]+")

_TOK_CACHE = None
_TOK_BYTES: dict[int, bytes] = {}
_SPECIAL_IDS: dict[str, object] = {}


def _tok_and_meta():
    global _TOK_CACHE
    if _TOK_CACHE is None:
        from soma_bptt.data.tokenizer import get_tokenizer
        tok = get_tokenizer()
        I = T.ids()
        _SPECIAL_IDS["im_start"] = int(tok.im_start)
        _SPECIAL_IDS["im_end"] = int(tok.im_end)
        _SPECIAL_IDS["tool_call"] = int(tok.tool_call)
        _SPECIAL_IDS["end_tool_call"] = int(tok.end_tool_call)
        _SPECIAL_IDS["sys_head"] = [int(x) for x in tok.encode("system\n")]
        _SPECIAL_IDS["user_head"] = [int(x) for x in tok.encode("user\n")]
        _SPECIAL_IDS["asst_head"] = [int(x) for x in tok.encode("assistant\n")]
        _SPECIAL_IDS["first_special"] = int(I.first_special)
        _SPECIAL_IDS["grep_call"] = int(I.call)
        _SPECIAL_IDS["end_grep"] = int(I.end_call)
        _SPECIAL_IDS["end_grep_res"] = int(I.end_result)
        _TOK_CACHE = tok
    return _TOK_CACHE, _SPECIAL_IDS


def _token_bytes(tid: int) -> bytes:
    b = _TOK_BYTES.get(tid)
    if b is not None:
        return b
    tok, meta = _tok_and_meta()
    if tid >= int(meta["first_special"]) or tid < 0:
        b = b""
    else:
        try:
            b = tok.enc.decode_single_token_bytes(tid)
        except Exception:
            b = tok.decode([tid]).encode("utf-8", errors="ignore")
    _TOK_BYTES[tid] = b
    return b


def _starts_ident(b: bytes) -> bool:
    return bool(b) and b[0] in _IDENT_CHARS


def _ends_ident(b: bytes) -> bool:
    return bool(b) and b[-1] in _IDENT_CHARS


def _has_newline(b: bytes) -> bool:
    return b"\n" in b


def _has_indent_after_newline(b: bytes) -> bool:
    if b"\n" not in b:
        return False
    tail = b.rsplit(b"\n", 1)[-1]
    return bool(tail) and all(c in (32, 9) for c in tail)


def extract_terms(text: str) -> tuple[list[str], list[str]]:
    low = text.lower()
    terms: list[str] = []
    words: list[str] = []
    for raw in _WORD_RE.findall(low):
        cleaned = raw.strip("./-_")
        if not cleaned:
            continue
        if ("_" in cleaned or "/" in cleaned or "-" in cleaned) and len(cleaned) >= 3:
            terms.append(cleaned)
        for sub in _ALNUM_RE.findall(cleaned):
            if len(sub) < 2 and not (sub.isdigit() and cleaned == sub):
                continue
            if sub in STOPWORDS:
                continue
            terms.append(sub)
            if len(sub) >= 4:
                words.append(sub)
    return terms, words


def _historical_cutoff(tape: np.ndarray) -> int:
    n = int(tape.shape[0])
    if n <= 24:
        return n
    _tok, meta = _tok_and_meta()
    im_start = int(meta["im_start"])
    user_head = meta["user_head"]
    uh_len = len(user_head)

    search_lo = max(0, n - 768)
    im_pos = np.flatnonzero(tape[search_lo:] == im_start)
    for rel in im_pos[::-1]:
        p = search_lo + int(rel)
        if p + 1 + uh_len <= n and [int(x) for x in tape[p + 1:p + 1 + uh_len]] == user_head:
            if p >= 8:
                return p
            break

    tail_lo = max(0, n - 56)
    for i in range(n - 2, tail_lo - 1, -1):
        tb = _token_bytes(int(tape[i]))
        if b"\n\n" in tb:
            return max(0, i)
    return max(0, n - 36)


def snap_span(
    tape: np.ndarray,
    match_start: int,
    match_end: int,
    before: int = 8,
    after: int = 32,
    max_tokens: int = DEFAULT_MAX_HIT_TOKENS,
) -> tuple[int, int, int]:
    _tok, meta = _tok_and_meta()
    first_special = int(meta["first_special"])
    n = int(tape.shape[0])
    p = max(0, min(int(match_start), n - 1))
    pend = max(p + 1, min(int(match_end), n))

    win_bound = T.CAP + max_tokens + 16
    min_lo = max(0, p - win_bound)
    seg_lo = p
    while seg_lo > min_lo and int(tape[seg_lo - 1]) < first_special:
        seg_lo -= 1
    max_hi = min(n, pend + win_bound)
    seg_hi = pend
    while seg_hi < max_hi and int(tape[seg_hi]) < first_special:
        seg_hi += 1
    scan_lo = seg_lo

    line_lo = p
    while line_lo > scan_lo:
        prev_b = _token_bytes(int(tape[line_lo - 1]))
        if _has_newline(prev_b):
            if _has_indent_after_newline(prev_b):
                line_lo -= 1
            break
        line_lo -= 1

    line_hi = pend
    while line_hi < seg_hi:
        cur_b = _token_bytes(int(tape[line_hi - 1])) if line_hi > pend else b""
        if line_hi > pend and _has_newline(cur_b):
            break
        tb = _token_bytes(int(tape[line_hi]))
        line_hi += 1
        if _has_newline(tb):
            break

    eff_cap = min(T.CAP, max(int(max_tokens), min(T.CAP, int(before) + (pend - p) + int(after))))
    target_cap = min(eff_cap, int(max_tokens)) if (int(before) + int(after)) <= int(max_tokens) else eff_cap

    def _next_line_end(pos: int) -> int:
        q = pos
        while q < seg_hi:
            tb = _token_bytes(int(tape[q]))
            q += 1
            if _has_newline(tb):
                break
        return q

    def _prev_line_start(pos: int) -> int:
        q = pos
        if q > scan_lo and _has_indent_after_newline(_token_bytes(int(tape[q]))):
            q -= 1
        while q > scan_lo:
            pb = _token_bytes(int(tape[q - 1]))
            if _has_newline(pb):
                if _has_indent_after_newline(pb):
                    q -= 1
                break
            q -= 1
        return q

    if (line_hi - line_lo) <= target_cap:
        a, e = line_lo, line_hi
        want_after = max(int(after), 20)
        want_before = max(int(before), 6)
        while e < seg_hi and (e - pend) < want_after:
            nhi = _next_line_end(e)
            if nhi <= e or (nhi - a) > target_cap:
                break
            e = nhi
        while a > scan_lo and (p - a) < want_before:
            plo = _prev_line_start(a)
            if plo >= a or (e - plo) > target_cap:
                break
            a = plo
        return int(a), int(p), int(e)

    k = pend - p
    budget = max(k, target_cap)
    rem = max(0, budget - k)
    b_alloc = min(max(int(before), min(10, rem // 4)), rem)
    a_alloc = rem - b_alloc

    a = max(line_lo, p - b_alloc)
    used_b = p - a
    e = min(line_hi, pend + a_alloc + (b_alloc - used_b))
    if e == line_hi and (e - a) < budget:
        a = max(line_lo, e - budget)

    guard_r = 0
    while e < seg_hi and guard_r < 10:
        if _ends_ident(_token_bytes(int(tape[e - 1]))) and _starts_ident(_token_bytes(int(tape[e]))):
            e += 1
            guard_r += 1
        else:
            break

    guard_l = 0
    while a > scan_lo and guard_l < 8:
        if _ends_ident(_token_bytes(int(tape[a - 1]))) and _starts_ident(_token_bytes(int(tape[a]))):
            a -= 1
            guard_l += 1
        else:
            break

    return int(a), int(p), int(e)


def deduplicate_spans(
    spans: Sequence[tuple[int, int, int]],
    max_hits: int = MAX_HITS,
) -> list[tuple[int, int, int]]:
    kept: list[tuple[int, int, int]] = []
    for a, p, e in spans:
        if e <= a:
            continue
        overlap = False
        for ka, _kp, ke in kept:
            inter = min(e, ke) - max(a, ka)
            if inter > 0 and inter >= 0.5 * min(e - a, ke - ka):
                overlap = True
                break
        if not overlap:
            kept.append((a, p, e))
            if len(kept) >= max_hits:
                break
    return kept


class _IncrementalLineIndex:
    CHUNK_MAX_TOKENS = 40

    def __init__(self) -> None:
        self.tokens = np.zeros(0, dtype=np.int32)
        # (lo, hi, text_low, terms_tuple, is_core_user)
        self.chunks: list[tuple[int, int, str, tuple[str, ...], bool]] = []
        self.core_user_cids: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.prefix4: dict[str, set[str]] = {}
        self.total_terms = 0
        self._tail_unfinished = False

    def matches_prefix(self, tape: np.ndarray) -> bool:
        m = int(self.tokens.shape[0])
        if m == 0 or int(tape.shape[0]) < m:
            return False
        if int(self.tokens[0]) != int(tape[0]) or int(self.tokens[m - 1]) != int(tape[m - 1]):
            return False
        return bool(np.array_equal(tape[:m], self.tokens))

    def update(self, tape: np.ndarray) -> None:
        tok, meta = _tok_and_meta()
        first_special = int(meta["first_special"])
        im_start = int(meta["im_start"])
        im_end = int(meta["im_end"])
        user_head = meta["user_head"]
        uh_len = len(user_head)
        n = int(tape.shape[0])

        if not self.matches_prefix(tape):
            self.tokens = np.zeros(0, dtype=np.int32)
            self.chunks.clear()
            self.core_user_cids.clear()
            self.postings.clear()
            self.prefix4.clear()
            self.total_terms = 0
            self._tail_unfinished = False

        start_tok = int(self.tokens.shape[0])
        if start_tok == n:
            return

        if self._tail_unfinished and self.chunks:
            last_id = len(self.chunks) - 1
            last_lo, _last_hi, _ltxt, lwords, was_core = self.chunks.pop()
            if was_core and self.core_user_cids and self.core_user_cids[-1] == last_id:
                self.core_user_cids.pop()
            self.total_terms -= len(lwords)
            for term in set(lwords):
                plist = self.postings.get(term)
                if plist and plist[-1][0] == last_id:
                    plist.pop()
            start_tok = last_lo

        self.tokens = np.asarray(tape, dtype=np.int32).copy()

        # Identify short conversational user turns (<= 320 tokens) in [max(0, start_tok - 400)..n] for Tier-1 Core Memory priority
        scan_u_lo = max(0, start_tok - 400)
        core_ranges: list[tuple[int, int]] = []
        im_pos = np.flatnonzero(self.tokens[scan_u_lo:n] == im_start)
        for rel_p in im_pos:
            p = scan_u_lo + int(rel_p)
            b_lo = p + 1 + uh_len
            if b_lo < n and [int(x) for x in self.tokens[p + 1 : b_lo]] == user_head:
                rem_slice = self.tokens[b_lo : min(n, b_lo + 340)]
                ends = np.flatnonzero(rem_slice == im_end)
                if ends.size > 0 and int(ends[0]) <= 320:
                    b_hi = b_lo + int(ends[0])
                    if b_hi > b_lo:
                        core_ranges.append((p + 1, b_hi))

        def _is_in_core(pos_lo: int) -> bool:
            if not core_ranges:
                return False
            # Binary search core_ranges
            lo_r, hi_r = 0, len(core_ranges)
            while lo_r < hi_r:
                mid_r = (lo_r + hi_r) // 2
                if core_ranges[mid_r][1] <= pos_lo:
                    lo_r = mid_r + 1
                else:
                    hi_r = mid_r
            return lo_r < len(core_ranges) and core_ranges[lo_r][0] <= pos_lo < core_ranges[lo_r][1]

        # Fast vectorized segmentation across non-special spans (scales to 1,048,576+ tokens in ~165 ms via decode_batch!)
        sub = self.tokens[start_tok:n]
        spec_rel = np.flatnonzero(sub >= first_special)
        seg_bounds: list[tuple[int, int]] = []
        cur_s = 0
        for sr in spec_rel:
            sri = int(sr)
            if sri > cur_s:
                seg_bounds.append((start_tok + cur_s, start_tok + sri))
            cur_s = sri + 1
        if cur_s < int(sub.size):
            seg_bounds.append((start_tok + cur_s, n))

        raw_spans: list[tuple[int, int, bool]] = []
        step_w = self.CHUNK_MAX_TOKENS
        for s_lo, s_hi in seg_bounds:
            seg_len = s_hi - s_lo
            if seg_len <= step_w + 12:
                raw_spans.append((s_lo, s_hi, _is_in_core(s_lo)))
            else:
                i = s_lo
                while i < s_hi:
                    max_hi = min(s_hi, i + 56)
                    if max_hi == s_hi and (s_hi - i) <= step_w + 12:
                        hi = s_hi
                    else:
                        # Prefer breaking right after a newline in [i + 12 .. max_hi] so lines/paragraphs stay intact in one chunk
                        nl_hi = 0
                        target_hi = min(s_hi, i + step_w)
                        for k_pos in range(target_hi, max(i + 12, i) - 1, -1):
                            if _has_newline(_token_bytes(int(self.tokens[k_pos - 1]))):
                                nl_hi = k_pos
                                break
                        if nl_hi == 0:
                            for k_pos in range(target_hi + 1, max_hi + 1):
                                if _has_newline(_token_bytes(int(self.tokens[k_pos - 1]))):
                                    nl_hi = k_pos
                                    break
                        if nl_hi > i:
                            hi = nl_hi
                        else:
                            hi = target_hi
                            guard = 0
                            while hi < s_hi and guard < 8:
                                if _ends_ident(_token_bytes(int(self.tokens[hi - 1]))) and _starts_ident(_token_bytes(int(self.tokens[hi]))):
                                    hi += 1
                                    guard += 1
                                else:
                                    break
                    raw_spans.append((i, hi, _is_in_core(i)))
                    i = hi

        if not raw_spans:
            self._tail_unfinished = False
            return

        if len(raw_spans) >= 16:
            batch_lists = [self.tokens[lo:hi].tolist() for lo, hi, _ic in raw_spans]
            decoded_texts = tok.enc.decode_batch(batch_lists, errors="replace")
        else:
            decoded_texts = [tok.decode(self.tokens[lo:hi].tolist()) for lo, hi, _ic in raw_spans]

        for (lo, hi, in_core), raw_txt in zip(raw_spans, decoded_texts):
            text_low = raw_txt.lower()
            stripped = re.sub(r"^(?:user|assistant)\s+", "", text_low).strip()
            is_core_decl = bool(
                in_core
                and stripped
                and not stripped.endswith("?")
                and not _QUESTION_OPEN_RE.match(stripped)
            )
            terms, _rare = extract_terms(text_low)
            cid = len(self.chunks)
            self.chunks.append((lo, hi, text_low, tuple(terms), is_core_decl))
            if is_core_decl:
                self.core_user_cids.append(cid)
            self.total_terms += len(terms)
            if terms:
                for term, tf in Counter(terms).items():
                    self.postings.setdefault(term, []).append((cid, tf))
                    if len(term) >= 4:
                        self.prefix4.setdefault(term[:4], set()).add(term)

        last_hi = raw_spans[-1][1]
        self._tail_unfinished = (last_hi == n) and ("\n" not in decoded_texts[-1])

    def search(
        self,
        query_text: str,
        hist_cutoff: int,
        max_candidates: int = 8,
        *,
        personal_query: bool = False,
        require_core_user: bool = False,
        full_question: str = "",
        skip_questions: bool = False,
    ) -> list[tuple[int, int]]:
        n_chunks = len(self.chunks)
        if n_chunks == 0 or hist_cutoff <= 0:
            return []

        q_clean = query_text.strip().strip("?:;,()[]\"'`").strip().lower()
        q_terms, q_words = extract_terms(q_clean)
        if full_question:
            fq_terms, fq_words = extract_terms(full_question.lower())
            for t in fq_terms:
                if t not in q_terms:
                    q_terms.append(t)
            for w in fq_words:
                if w not in q_words:
                    q_words.append(w)
        if not q_terms and len(q_clean) < 3 and not personal_query:
            return []

        lo_idx, hi_idx = 0, n_chunks
        while lo_idx < hi_idx:
            mid = (lo_idx + hi_idx) // 2
            if self.chunks[mid][0] < hist_cutoff:
                lo_idx = mid + 1
            else:
                hi_idx = mid
        max_cid = lo_idx
        if max_cid <= 0:
            return []

        avgdl = max(4.0, self.total_terms / max(1, n_chunks))
        k1, b_bm25 = 1.2, 0.45

        scores: dict[int, float] = {}
        matched_informative: set[int] = set()
        chunk_rare_terms: dict[int, set[str]] = {}
        term_idfs: dict[str, float] = {}
        unique_q_terms = list(dict.fromkeys(q_terms))

        # Expand query terms with O(1) prefix4 compound/subword matches (e.g. 'country' -> 'countryberto', 'planet' -> 'planetberto')
        expanded_terms: list[tuple[str, str, float]] = []  # (indexed_term, root_q_term, scale)
        seen_idx_terms: set[str] = set()
        for term in unique_q_terms:
            if term in self.postings:
                expanded_terms.append((term, term, 1.0))
                seen_idx_terms.add(term)
            if len(term) >= 4:
                for cand in self.prefix4.get(term[:4], ()):
                    if cand in seen_idx_terms:
                        continue
                    if cand.startswith(term) or (len(cand) >= 5 and term.startswith(cand)):
                        expanded_terms.append((cand, term, 0.90))
                        seen_idx_terms.add(cand)

        for idx_term, root_term, t_scale in expanded_terms:
            plist = self.postings.get(idx_term)
            if not plist:
                continue
            # Binary search plist cutoff (`cid < max_cid`) so even frequent terms stay O(df_hist)
            hi_p = len(plist)
            if plist[-1][0] >= max_cid:
                lo_p, r_p = 0, hi_p
                while lo_p < r_p:
                    mp = (lo_p + r_p) // 2
                    if plist[mp][0] < max_cid:
                        lo_p = mp + 1
                    else:
                        r_p = mp
                hi_p = lo_p
            if hi_p <= 0:
                continue
            df = hi_p
            idf = math.log((max_cid - df + 0.5) / (df + 0.5) + 1.0)
            term_idfs[root_term] = max(term_idfs.get(root_term, 0.0), idf)
            is_informative = (
                len(idx_term) >= 4
                or (len(idx_term) >= 2 and any(ch.isdigit() or ch in "_/-." for ch in idx_term))
                or df <= max(2, int(0.08 * max_cid))
            )
            term_boost = (1.35 if ("_" in idx_term or "/" in idx_term or "-" in idx_term) else 1.0) * t_scale
            for p_i in range(hi_p):
                cid, tf = plist[p_i]
                dl = max(1, len(self.chunks[cid][3]))
                denom = tf + k1 * (1.0 - b_bm25 + b_bm25 * (dl / avgdl))
                w = idf * ((tf * (k1 + 1.0)) / denom) * term_boost
                scores[cid] = scores.get(cid, 0.0) + w
                if is_informative and (idf >= 0.85 or (personal_query and self.chunks[cid][4])):
                    matched_informative.add(cid)
                    if idf >= 1.4:
                        chunk_rare_terms.setdefault(cid, set()).add(root_term)

        # Tier-1 Core Conversational User Memory boost on 1st/2nd-person recall queries (fast: scans only short user turns!)
        if personal_query and self.core_user_cids:
            fq_low = (full_question or q_clean).lower()
            ask_origin = bool(re.search(r"\b(?:from|live|born|country|planet|city|home|hometown|state|location|where\s+am\s+i|where\s+do\s+i)\b", fq_low))
            ask_name = bool(re.search(r"\b(?:my\s+name|who\s+am\s+i|what\s+did\s+i\s+tell\s+you|find\s+it)\b", fq_low))
            for cid in self.core_user_cids:
                if cid >= max_cid:
                    break
                ctxt = self.chunks[cid][2]
                bonus = 0.0
                if cid in scores:
                    bonus += scores[cid] * 2.5 + 4.5
                if ask_origin and re.search(r"\b(?:i'm\s+from|im\s+from|i\s+am\s+from|i\s+live\s+in|i\s+come\s+from|born\s+in|my\s+(?:home|country|city|planet))\b", ctxt):
                    bonus += 9.5
                if ask_name and (
                    _USER_NAME_ASSIGN_RE.search(ctxt)
                    or _USER_IM_REMEMBER_RE.search(ctxt)
                    or _is_valid_bare_im_name(ctxt)
                ):
                    bonus += 11.5
                for qt in unique_q_terms:
                    if len(qt) >= 4 and qt in ctxt and cid not in scores:
                        bonus += 7.5
                if bonus > 0.0:
                    scores[cid] = scores.get(cid, 0.0) + bonus
                    matched_informative.add(cid)

        sub_probes: list[str] = []
        if len(q_clean) >= 4 and q_clean not in STOPWORDS:
            sub_probes.append(q_clean)
        if len(q_words) >= 2:
            sub_probes.append(" ".join(q_words[-2:]))
            if len(q_words) >= 3:
                sub_probes.append(" ".join(q_words))

        if scores:
            for cid in list(scores):
                ctxt = self.chunks[cid][2]
                for sp in sub_probes:
                    if sp in ctxt:
                        scores[cid] += 6.0 + 0.25 * min(len(sp), 24)
                        matched_informative.add(cid)
                if personal_query and self.chunks[cid][4]:
                    scores[cid] *= 1.8

        denom = float(max(1, max_cid))
        valid = [
            (sc * (1.0 + (0.35 if (not personal_query or self.chunks[cid][4]) else 0.05) * (cid / denom)), cid)
            for cid, sc in scores.items()
            if cid in matched_informative
            and sc >= 1.6
            and (not require_core_user or self.chunks[cid][4])
            and not (skip_questions and self.chunks[cid][2].rstrip().endswith("?"))
        ]
        if not valid:
            return []

        valid.sort(key=lambda pair: (pair[0], pair[1]), reverse=True)

        # Submodular query-term coverage reranking across top pool so multi-needle queries (Alpha, Beta, Gamma at 100k/500k/900k) retrieve all distinct needles!
        pool = valid[: min(len(valid), max(24, max_candidates * 4))]
        selected_cids: list[int] = []
        seen_chunk_texts: set[str] = set()
        covered_terms: set[str] = set()
        first_val = 0.0
        while pool and len(selected_cids) < max_candidates:
            best_i = 0
            best_val = -1e18
            best_nov = 0.0
            for idx_p, (base_sc, cid) in enumerate(pool):
                rterms = chunk_rare_terms.get(cid, ())
                nov_gain = sum(2.5 * term_idfs.get(rt, 1.5) for rt in rterms if rt not in covered_terms)
                val = base_sc + nov_gain
                if val > best_val:
                    best_val = val
                    best_i = idx_p
                    best_nov = nov_gain
            _, chosen_cid = pool.pop(best_i)
            if not selected_cids:
                first_val = best_val
            elif first_val >= 8.0 and best_nov <= 0.0 and best_val < 0.38 * first_val:
                break
            c_lo = self.chunks[chosen_cid][0]
            c_txt = self.chunks[chosen_cid][2].strip()
            if any(abs(c_lo - self.chunks[kc][0]) < 24 for kc in selected_cids) or (c_txt and c_txt in seen_chunk_texts):
                continue
            selected_cids.append(chosen_cid)
            if c_txt:
                seen_chunk_texts.add(c_txt)
            covered_terms.update(chunk_rare_terms.get(chosen_cid, ()))

        self._last_top_score = float(first_val)
        self._last_selected_cids = list(selected_cids)
        self._last_chunk_rare_terms = chunk_rare_terms
        out: list[tuple[int, int]] = []
        for cid in selected_cids:
            clo, chi, _ctxt, _cwords, _ic = self.chunks[cid]
            p_lo, p_hi = self._refine_token_focus(clo, min(chi, hist_cutoff), unique_q_terms, q_clean, term_idfs=term_idfs)
            out.append((p_lo, p_hi))
        return out

    def _refine_token_focus(
        self,
        clo: int,
        chi: int,
        q_terms: Sequence[str],
        q_clean: str,
        term_idfs: Optional[dict[str, float]] = None,
    ) -> tuple[int, int]:
        if chi <= clo + 1:
            return clo, max(clo + 1, chi)
        focus_terms = [t for t in q_terms if len(t) >= 3 or any(ch.isdigit() for ch in t)] or list(q_terms)
        if not focus_terms and not q_clean:
            return clo, min(chi, clo + 4)

        # Split [clo, chi) into newline-delimited sub-lines and pick the sub-line with highest matched query-term IDF
        # so multi-paragraph chunks always focus on the paragraph containing the queried entity/fact rather than an earlier line.
        idfs = term_idfs or {}
        line_spans: list[tuple[int, int]] = []
        seg_s = clo
        for idx in range(clo, chi):
            tb = _token_bytes(int(self.tokens[idx]))
            if _has_newline(tb):
                if idx + 1 > seg_s:
                    line_spans.append((seg_s, idx + 1))
                seg_s = idx + 1
        if seg_s < chi:
            line_spans.append((seg_s, chi))

        best_span = (clo, chi)
        best_line_sc = -1.0
        tok, _ = _tok_and_meta()
        for l_lo, l_hi in line_spans:
            l_txt = tok.decode([int(x) for x in self.tokens[l_lo:l_hi] if int(x) < 199999]).lower()
            if not l_txt.strip():
                continue
            l_words = set(_ALNUM_RE.findall(l_txt))
            sc = 0.0
            for ft in focus_terms:
                w_idf = float(idfs.get(ft, 1.5))
                if ft in l_txt and ("-" in ft or "_" in ft or "/" in ft):
                    sc += 2.2 * w_idf
                elif ft in l_words:
                    sc += 1.5 * w_idf
                elif len(ft) >= 4 and any(lw.startswith(ft[:4]) and (lw.startswith(ft) or ft.startswith(lw)) for lw in l_words if len(lw) >= 4):
                    sc += 1.1 * w_idf
            if sc > best_line_sc:
                best_line_sc = sc
                best_span = (l_lo, l_hi)

        b_lo, b_hi = best_span
        best_tok_idx = None
        best_tok_w = -1.0
        for idx in range(b_lo, b_hi):
            tb_low = _token_bytes(int(self.tokens[idx])).decode("utf-8", errors="ignore").lower().strip()
            tb_alnum = "".join(ch for ch in tb_low if ch.isalnum())
            if len(tb_alnum) < 3 and not any(ch.isdigit() for ch in tb_alnum):
                continue
            for ft in focus_terms:
                if tb_alnum == ft or (len(tb_alnum) >= 4 and len(ft) >= 4 and (ft.startswith(tb_alnum) or tb_alnum.startswith(ft))):
                    w = float(idfs.get(ft, 1.5))
                    if w > best_tok_w:
                        best_tok_w = w
                        best_tok_idx = idx
        if best_tok_idx is not None:
            return best_tok_idx, min(b_hi, best_tok_idx + 6)
        return b_lo, min(b_hi, b_lo + 6)


class _IndexRing:
    def __init__(self, slots: int = 6) -> None:
        self.slots = [_IncrementalLineIndex() for _ in range(slots)]
        self.clock = 0
        self.last_used = 0

    def get(self, tape: np.ndarray) -> _IncrementalLineIndex:
        n = int(tape.shape[0])
        last_slot = self.slots[self.last_used]
        if int(last_slot.tokens.shape[0]) == n and n > 0 and last_slot.matches_prefix(tape):
            return last_slot
        best_idx = None
        best_len = -1
        for idx, slot in enumerate(self.slots):
            if slot.matches_prefix(tape) and int(slot.tokens.shape[0]) > best_len:
                best_len = int(slot.tokens.shape[0])
                best_idx = idx
        if best_idx is not None:
            self.last_used = best_idx
            slot = self.slots[best_idx]
            slot.update(tape)
            return slot
        target = self.clock % len(self.slots)
        self.clock += 1
        self.last_used = target
        slot = self.slots[target]
        slot.update(tape)
        return slot


_INDEX_RING = _IndexRing(slots=6)
_VARIANT_CACHE: dict[tuple[tuple[int, ...], bool], list[list[int]]] = {}


def _parse_flexible_call(body: Sequence[int]) -> Optional[tuple[int, int, list[int]]]:
    c = T.parse_call(body)
    if c is not None:
        return c
    I = T.ids()
    b = [int(x) for x in body if int(x) < I.first_special]
    if not b:
        return None
    if len(b) >= 3 and b[0] in I.num_of and b[1] in I.num_of:
        return I.num_of[b[0]], I.num_of[b[1]], b[2:2 + T.MAX_KEY]
    if len(b) >= 2 and b[0] in I.num_of:
        return 0, I.num_of[b[0]], b[1:1 + T.MAX_KEY]
    return 8, 36, b[:T.MAX_KEY]


def _candidate_key_variants(key: list[int], backoff: bool = True) -> list[list[int]]:
    ck = (tuple(key), bool(backoff))
    cached = _VARIANT_CACHE.get(ck)
    if cached is not None:
        return cached
    tok, meta = _tok_and_meta()
    first_special = int(meta["first_special"])
    out: list[list[int]] = [key]
    seen: set[tuple[int, ...]] = {tuple(key)}

    def _add(cand: Sequence[int]) -> None:
        c = [int(x) for x in cand if int(x) < first_special]
        if 1 <= len(c) <= T.MAX_KEY:
            t = tuple(c)
            if t not in seen:
                seen.add(t)
                out.append(c)

    raw_text = tok.decode(key)
    stripped = raw_text.strip().strip("?:;,()[]\"'`").strip()
    if stripped:
        for prefix in (" ", "", "\n"):
            _add(tok.encode(prefix + stripped))

    if backoff and len(key) >= 2:
        for cut in range(1, min(len(key), 3)):
            sub = key[cut:]
            if len(sub) >= 2:
                _add(sub)
            elif len(sub) == 1:
                s1 = tok.decode(sub).strip().lower()
                if len(s1) >= 4 and s1 not in STOPWORDS:
                    _add(sub)
        sub_r = key[:-1]
        if len(sub_r) >= 2:
            _add(sub_r)
        elif len(sub_r) == 1:
            s1 = tok.decode(sub_r).strip().lower()
            if len(s1) >= 4 and s1 not in STOPWORDS:
                _add(sub_r)
    if len(_VARIANT_CACHE) > 4096:
        _VARIANT_CACHE.clear()
    _VARIANT_CACHE[ck] = out
    return out


def _mask_non_content_spans(tape: np.ndarray) -> np.ndarray:
    _tok, meta = _tok_and_meta()
    n = int(tape.shape[0])
    if n == 0:
        return tape
    sentinel = int(meta["first_special"])
    im_start = int(meta["im_start"])
    im_end = int(meta["im_end"])
    tc = int(meta["tool_call"])
    etc = int(meta["end_tool_call"])
    g_call = int(meta["grep_call"])
    g_end = int(meta["end_grep"])
    gr_end = int(meta["end_grep_res"])
    sys_head = meta["sys_head"]
    sh_len = len(sys_head)

    has_sys = bool(n > sh_len + 2 and (tape[: min(n, 64)] == im_start).any())
    has_tc = bool((tape == tc).any())
    has_gc = bool((tape == g_call).any())
    if not (has_sys or has_tc or has_gc):
        return tape

    out = np.array(tape, dtype=np.int32, copy=True)

    if has_sys:
        for p in np.flatnonzero(tape[: min(n, 512)] == im_start):
            pi = int(p)
            if pi + 1 + sh_len <= n and [int(x) for x in tape[pi + 1 : pi + 1 + sh_len]] == sys_head:
                ends = np.flatnonzero(tape[pi:] == im_end)
                hi = (pi + int(ends[0]) + 1) if ends.size > 0 else n
                out[pi:hi] = sentinel

    if has_tc:
        tc_pos = np.flatnonzero(tape == tc)
        etc_pos = np.flatnonzero(tape == etc)
        ei = 0
        for p in tc_pos:
            pi = int(p)
            while ei < etc_pos.size and int(etc_pos[ei]) < pi:
                ei += 1
            hi = (int(etc_pos[ei]) + 1) if ei < etc_pos.size else n
            out[pi:hi] = sentinel

    if has_gc:
        for p in np.flatnonzero(tape == g_call):
            pi = int(p)
            er = np.flatnonzero(tape[pi:] == gr_end)
            if er.size > 0 and int(er[0]) <= 220:
                out[pi : pi + int(er[0]) + 1] = sentinel
            else:
                ec = np.flatnonzero(tape[pi:] == g_end)
                if ec.size > 0 and int(ec[0]) <= 32:
                    out[pi : pi + int(ec[0]) + 1] = sentinel

    return out


_NON_NAME_ADJECTIVES = frozenset({
    "wrong", "right", "correct", "incorrect", "dumb", "stupid", "crazy", "insane",
    "broken", "slow", "fast", "good", "great", "awesome", "bad", "terrible", "useless",
    "helpful", "funny", "weird", "annoying", "welcome", "sure", "ready", "there", "here",
    "an", "a", "the", "not", "so", "very", "pretty", "really", "just", "still", "always",
    "fine", "ok", "okay", "done", "stuck", "confused", "trying", "looking", "working",
    "asking", "testing", "talking", "using", "running", "waiting", "happy", "sad", "mad",
    "angry", "tired", "busy", "home", "awake", "sorry", "going", "having", "making",
    "getting", "doing", "saying", "thinking", "wondering", "afraid", "glad", "new", "old",
    "human", "user", "assistant", "bot", "model", "ai", "from", "in", "on", "at", "with",
    "for", "to", "of", "your", "my", "his", "her", "our", "back", "again", "today",
})
_QUESTION_OPEN_RE = re.compile(
    r"^\s*(?:and\s+|cool[, ]+|ok[, ]+|so\s+|wait[, ]+|hey[, ]+|btw[, ]+)?(?:what(?:'s|s|\s+is|\s+was)|who\s+(?:are|am|is)|do\s+you\s+remember|remind\s+me)\b",
    re.I,
)
_ASST_NAME_ASSIGN_RE = re.compile(
    r"\b(?:your\s+(?:new\s+)?name\s+is|name\s+is\s+now|change\s+your\s+name\s+to|rename\s+yourself\s+to|call\s+yourself|from\s+now\s+on\s+you(?:'re|\s+are))\b",
    re.I,
)
_ASST_BARE_YOU_ARE_RE = re.compile(r"^\s*(?:(?:no|nope|actually|now|ok|okay)[,\s]+)*(?:you(?:'re|\s+are)|your)\s+([a-zA-Z][a-zA-Z0-9_-]{1,18})\b", re.I)
_USER_NAME_ASSIGN_RE = re.compile(
    r"\b(?:call\s+me|my\s+(?:new\s+)?name(?:'s|\s+is)|refer\s+to\s+me\s+as|address\s+me\s+as)\b",
    re.I,
)
_USER_IM_REMEMBER_RE = re.compile(r"\b(?:i'm|im|i\s+am)\s+([a-zA-Z][a-zA-Z0-9_-]{1,18})\b.*\bremember\b", re.I)
_USER_BARE_IM_NAME_RE = re.compile(
    r"^\s*(?:(?:user)\s+)?(?:(?:hi|hello|hey|yo|no|nope|nah|actually|btw|well|ok|okay)[,!.\s]+)*(?:i'm|im|i\s+am)\s+([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9_-]{1,22})(?=$|[,;.!?\n]|\s+(?:and|here|ok|okay|btw)\b)",
    re.I,
)


def _is_valid_bare_im_name(text: str) -> bool:
    m = _USER_BARE_IM_NAME_RE.match((text or "").strip())
    if m is None:
        return False
    cand = m.group(1).lower()
    return cand not in _NON_NAME_ADJECTIVES and "name" not in cand


def _meta_history_turn_spans(tape: np.ndarray, search_tape: np.ndarray, hist_cut: int, query_text: str) -> Optional[list[tuple[int, int, int]]]:
    """Deterministic meta-session transcript lookup for questions about the CURRENT session's message history:
      - 'first message' / 'opening message' / 'how did i start': returns User Turn #1!
      - 'last thing' / 'recent messages' / 'conversation summary' / 'talked about': returns User Turn #1 + the last 2 User turns!
    Returns `None` if `query_text` is NOT a meta-transcript query."""
    _tok, meta = _tok_and_meta()
    im_start = int(meta["im_start"])
    im_end = int(meta["im_end"])
    first_special = int(meta["first_special"])
    user_head = meta["user_head"]
    uh_len = len(user_head)

    if hist_cut <= uh_len + 2 or not bool((tape[: min(int(tape.shape[0]), 64)] == im_start).any()):
        return None

    q_clean = re.sub(r"\s+", " ", query_text.strip().strip("?:;,()[]\"'`").strip().lower())
    is_first_plural = bool(
        re.search(
            r"\bfirst\s+(?:few|\d+|two|three|four|five)\s+(?:messages?|questions?|things?|prompts?|turns?)\b|"
            r"\bfirst\s+(?:messages|questions|things|prompts)\b",
            q_clean,
        )
    )
    is_first_msg = is_first_plural or q_clean in ("first message", "opening message", "first thing i sent", "first thing i said", "very first message") or bool(
        re.search(r"\b(?:first|opening)\s+(?:message|question|thing|prompt)\b|\bhow\s+did\s+(?:i|we)\s+start\b", q_clean)
    )
    is_recent_hist = q_clean in ("recent messages", "last thing", "last message", "conversation summary", "talked about", "session summary") or bool(
        re.search(
            r"\b(?:recent|last|previous|earlier)\s+(?:few\s+|\d+\s+)?(?:messages?|questions?|things?|topics?)\b|"
            r"\b(?:conversation|chat|session)\s+summary\b|\btalked\s+about\b|\bwhat\s+(?:have|did)\s+i\s+ask(?:ed)?\b",
            q_clean,
        )
    )
    if not (is_first_msg or is_recent_hist):
        return None

    user_spans: list[tuple[int, int, int]] = []
    for p_raw in np.flatnonzero(tape[:hist_cut] == im_start):
        p = int(p_raw)
        body_lo = p + 1 + uh_len
        if body_lo >= hist_cut or [int(x) for x in tape[p + 1 : body_lo]] != user_head:
            continue
        ends = np.flatnonzero(tape[body_lo:hist_cut] == im_end)
        body_hi = (body_lo + int(ends[0])) if ends.size > 0 else hist_cut
        lo = body_lo
        while lo < body_hi and int(search_tape[lo]) >= first_special:
            lo += 1
        hi = min(body_hi, lo + 32)
        while hi > lo and int(search_tape[hi - 1]) >= first_special:
            hi -= 1
        if hi > lo:
            # Include the `user\n` header (`p + 1`) so `<|grep_result|>` clearly labels each user turn!
            h_lo = p + 1
            while h_lo < hi and int(search_tape[h_lo]) >= first_special:
                h_lo += 1
            user_spans.append((h_lo, lo, min(hi, h_lo + 36)))

    if not user_spans:
        return []
    if is_first_plural:
        return user_spans[:MAX_HITS]
    if is_first_msg:
        return [user_spans[0]]
    # For `recent messages` / `last thing`: return Turn #1 + up to last 2 non-meta historical user turns in chronological order!
    chosen: list[tuple[int, int, int]] = [user_spans[0]]
    for sp in user_spans[-2:]:
        if all(sp[0] != c[0] for c in chosen):
            chosen.append(sp)
    chosen.sort(key=lambda s: s[0])
    return chosen[:MAX_HITS]


_CLAUSE_SEP_RE = re.compile(r"[,;.!?\n]|\s+(?:and|but|also|plus|while)\b", re.I)


def _clause_token_span(
    tok,
    tape: np.ndarray,
    body_lo: int,
    body_hi: int,
    first_special: int,
    match_re: re.Pattern,
    *,
    bare_match: bool = False,
) -> Optional[tuple[int, int]]:
    """Map a regex match inside a multi-clause user turn to the exact `(clause_lo, clause_hi)` token slice on `tape`."""
    pieces: list[str] = []
    offsets: list[tuple[int, int, int]] = []
    pos = 0
    for ti in range(body_lo, body_hi):
        tid = int(tape[ti])
        if tid >= first_special:
            continue
        seg = tok.decode([tid])
        c0 = pos
        pos += len(seg)
        pieces.append(seg)
        offsets.append((ti, c0, pos))
    if not offsets:
        return None
    full_txt = "".join(pieces)
    stripped = full_txt.strip()
    if not stripped or stripped.endswith("?") or _QUESTION_OPEN_RE.match(stripped):
        return None
    m = match_re.match(full_txt) if bare_match else match_re.search(full_txt)
    if m is None:
        return None
    if bare_match:
        grp = m.group(1).lower()
        if grp in _NON_NAME_ADJECTIVES or "name" in grp:
            return None
    char_lo = m.start()
    sep = _CLAUSE_SEP_RE.search(full_txt[m.end() :])
    char_hi = (m.end() + sep.start()) if sep is not None else len(full_txt)
    while char_lo < char_hi and full_txt[char_lo].isspace():
        char_lo += 1
    while char_hi > char_lo and full_txt[char_hi - 1].isspace():
        char_hi -= 1
    if char_hi <= char_lo:
        return None
    tok_lo = next((ti for ti, _c0, c1 in offsets if c1 > char_lo), body_lo)
    tok_hi = next((ti for ti, c0, _c1 in reversed(offsets) if c0 < char_hi), tok_lo) + 1
    return (int(tok_lo), int(min(body_hi, max(tok_lo + 1, min(tok_hi, tok_lo + 16)))))


def _persona_user_turn_matches(tape: np.ndarray, hist_cut: int, query_text: str) -> Optional[list[tuple[int, int]]]:
    """For persona/user-name queries in chat sessions, match ONLY genuine historical user assignment clauses."""
    tok, meta = _tok_and_meta()
    im_start = int(meta["im_start"])
    im_end = int(meta["im_end"])
    first_special = int(meta["first_special"])
    user_head = meta["user_head"]
    uh_len = len(user_head)

    if hist_cut <= uh_len + 2 or not bool((tape[: min(int(tape.shape[0]), 64)] == im_start).any()):
        return None

    q_clean = re.sub(r"\s+", " ", query_text.strip().strip("?:;,()[]\"'`").strip().lower())
    cur_toks = [int(x) for x in tape[hist_cut:] if int(x) < first_special]
    cur_txt = tok.decode(cur_toks).lower() if cur_toks else ""
    ask_asst = bool(re.search(r"\b(?:your\s+name|who\s+are\s+you)\b", cur_txt))
    ask_user = bool(re.search(r"\b(?:my\s+name|who\s+am\s+i)\b", cur_txt))
    is_asst_q = q_clean in ("your name", "your new name", "call yourself", "your name is", "who are you", "you are", "assistant")
    is_user_q = q_clean in ("call me", "my name", "my name is", "who am i", "whats my name", "i am", "im")
    if ask_asst and not ask_user:
        is_asst_q, is_user_q = True, False
    elif ask_user and not ask_asst:
        is_asst_q, is_user_q = False, True
    elif q_clean == "name":
        is_asst_q, is_user_q = True, True
    if not (is_asst_q or is_user_q):
        return None

    matches: list[tuple[int, int]] = []
    im_positions = np.flatnonzero(tape[:hist_cut] == im_start)
    for p_raw in im_positions:
        p = int(p_raw)
        body_lo = p + 1 + uh_len
        if body_lo >= hist_cut or [int(x) for x in tape[p + 1 : body_lo]] != user_head:
            continue
        ends = np.flatnonzero(tape[body_lo:hist_cut] == im_end)
        body_hi = (body_lo + int(ends[0])) if ends.size > 0 else hist_cut
        while body_lo < body_hi and int(tape[body_lo]) >= first_special:
            body_lo += 1
        while body_hi > body_lo and int(tape[body_hi - 1]) >= first_special:
            body_hi -= 1
        if body_hi <= body_lo:
            continue
        if is_asst_q:
            sp_a = _clause_token_span(tok, tape, body_lo, body_hi, first_special, _ASST_NAME_ASSIGN_RE)
            if sp_a is None:
                sp_a = _clause_token_span(tok, tape, body_lo, body_hi, first_special, _ASST_BARE_YOU_ARE_RE, bare_match=True)
            if sp_a is not None:
                matches.append(sp_a)
        if is_user_q:
            sp_u = _clause_token_span(tok, tape, body_lo, body_hi, first_special, _USER_NAME_ASSIGN_RE)
            if sp_u is None:
                sp_u = _clause_token_span(tok, tape, body_lo, body_hi, first_special, _USER_IM_REMEMBER_RE)
            if sp_u is None:
                sp_u = _clause_token_span(tok, tape, body_lo, body_hi, first_special, _USER_BARE_IM_NAME_RE, bare_match=True)
            if sp_u is not None:
                matches.append(sp_u)

    if is_asst_q and not matches:
        return None

    return matches[-MAX_HITS:]


def run_fuzzy(
    tape: np.ndarray,
    body: Sequence[int],
    *,
    min_after: int = 36,
    backoff: bool = True,
    fuzzy: bool = True,
    line_snap: bool = True,
    max_hit_tokens: int = DEFAULT_MAX_HIT_TOKENS,
) -> np.ndarray:
    """Execute upgraded self-grep lookup on ``tape`` and return ``<|grep_result|> ... <|end_grep_result|>``."""
    tape = np.asarray(tape, dtype=np.int64)
    parsed = _parse_flexible_call(body)
    if parsed is None or tape.size == 0:
        return T.render(tape, [])

    before, after, key = parsed
    eff_after = max(int(after), min(int(min_after), T.CAP))
    eff_before = max(int(before), 6 if line_snap else 0)
    hist_cut = _historical_cutoff(tape)
    search_tape = _mask_non_content_spans(tape)
    hist_tape = search_tape[:hist_cut]

    def _make_spans(src_tape: np.ndarray, matches: Sequence[tuple[int, int]]) -> list[tuple[int, int, int]]:
        raw_spans: list[tuple[int, int, int]] = []
        for m_lo, m_hi in matches:
            if line_snap:
                raw_spans.append(snap_span(src_tape, m_lo, m_hi, eff_before, eff_after, max_tokens=max_hit_tokens))
            else:
                I = T.ids()
                a = m_lo
                while a > 0 and m_lo - a < before and src_tape[a - 1] < I.first_special:
                    a -= 1
                e = m_hi
                while e < src_tape.shape[0] and e - m_hi < eff_after and src_tape[e] < I.first_special:
                    e += 1
                raw_spans.append((a, m_lo, e))
        chosen = deduplicate_spans(raw_spans, max_hits=MAX_HITS)
        chosen.sort(key=lambda s: s[0])
        return chosen

    # 0. META-TRANSCRIPT & PERSONA FAST PATHS in chat sessions
    if fuzzy and hist_tape.size > 0:
        tok_p, _ = _tok_and_meta()
        q_decoded = tok_p.decode(key)
        meta_spans = _meta_history_turn_spans(tape, search_tape, hist_cut, q_decoded)
        if meta_spans is not None:
            return T.render(tape, meta_spans)
        persona_hits = _persona_user_turn_matches(tape, hist_cut, q_decoded)
        if persona_hits is not None:
            if not persona_hits:
                return T.render(tape, [])
            return T.render(tape, [(lo, lo, hi) for lo, hi in persona_hits])

    # 1. FAST PATH: Exact token match (+ BPE leading-space / backoff variants) on historical tape
    variants = _candidate_key_variants(key, backoff=backoff) if (fuzzy or backoff) else [key]
    exact_matches: list[tuple[int, int]] = []
    if hist_tape.size > 0:
        for kv in variants:
            pos = T.find(hist_tape, kv)
            if pos.size > 0:
                klen = len(kv)
                exact_matches = [(int(p), int(p) + klen) for p in pos[::-1][:MAX_HITS * 3]]
                if not fuzzy:
                    spans = _make_spans(search_tape, exact_matches)
                    if spans:
                        return T.render(tape, spans)
                break

    # 2. CASE-INSENSITIVE SUBSTRING + TWO-TIER CORE/ARCHIVAL BM25 + SUBWORD FALLBACK on historical tape
    if fuzzy and hist_tape.size > 0:
        tok, _meta = _tok_and_meta()
        query_text = tok.decode(key)
        tail_toks = [int(x) for x in tape[hist_cut : min(int(tape.size), hist_cut + 256)] if int(x) < int(_meta["first_special"])]
        tail_user_txt = tok.decode(tail_toks).strip() if tail_toks else ""
        is_personal_q = bool(
            re.search(
                r"\b(?:i|me|my|mine|am\s+i|do\s+i|did\s+i|was\s+i|where\s+am\s+i|who\s+am\s+i|you\s+remember|told\s+you)\b",
                tail_user_txt.lower(),
            )
            and not re.search(r"\b[\w.-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|txt|md|json|yaml|yml|toml|csv)\b|https?://", tail_user_txt.lower())
        )
        idx = _INDEX_RING.get(search_tape)
        bm25_matches = idx.search(
            query_text,
            hist_cut,
            max_candidates=MAX_HITS * 3,
            personal_query=is_personal_q,
            full_question=tail_user_txt if is_personal_q else "",
        )
        if exact_matches and bm25_matches:
            if is_personal_q:
                # On personal recall queries, Tier-1 Core Conversational User Memory & compound subword matches ('Countryberto') precede bulk-paste exact tokens!
                merged = bm25_matches + [m for m in exact_matches if m not in bm25_matches]
            else:
                newest_exact = max(m[0] for m in exact_matches)
                newer_bm25 = [m for m in bm25_matches if m[0] > newest_exact]
                merged = newer_bm25 + exact_matches + [m for m in bm25_matches if m[0] <= newest_exact]
            spans = _make_spans(search_tape, merged)
            if spans:
                return T.render(tape, spans)
        elif exact_matches:
            spans = _make_spans(search_tape, exact_matches)
            if spans:
                return T.render(tape, spans)
        elif bm25_matches:
            spans = _make_spans(search_tape, bm25_matches)
            if spans:
                return T.render(tape, spans)
    elif exact_matches:
        spans = _make_spans(search_tape, exact_matches)
        if spans:
            return T.render(tape, spans)

    # 3. TRAILING-CONTEXT / EXACT BACKWARD-COMPATIBLE FALLBACK on plain non-chat documents ONLY
    _, _m3 = _tok_and_meta()
    if hist_cut >= tape.size or int(tape[hist_cut]) != int(_m3["im_start"]):
        for kv in (variants[:3] if (backoff or fuzzy) else [key]):
            pos = T.find(search_tape, kv)
            if pos.size > 0:
                klen = len(kv)
                matches = [(int(p), int(p) + klen) for p in pos[::-1][:MAX_HITS * 2]]
                spans = _make_spans(search_tape, matches)
                if spans:
                    return T.render(tape, spans)

    return T.render(tape, [])


_NON_ENTITY_PROPER_WORDS = frozenset({
    "senator", "president", "speaker", "representative", "congressman", "governor", "mayor",
    "doctor", "professor", "general", "admiral", "captain", "king", "queen", "prince", "princess",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday", "celsius", "fahrenheit", "kelvin", "python", "javascript", "typescript",
    "rust", "golang", "question", "task", "prompt", "summary", "document", "based", "according",
})
_GENERIC_METRIC_CODES = frozenset({
    "p99", "p95", "p90", "p50", "2d", "3d", "4f", "v1", "v2", "v3", "v4", "v5",
})


def _extract_clean_paragraph_snippet(
    tok,
    tape: np.ndarray,
    search_tape: np.ndarray,
    m_lo: int,
    m_hi: int,
    first_special: int,
) -> str:
    """Extract a clean single-paragraph text snippet around `(m_lo, m_hi)` without crossing `\\n\\n` or special tokens."""
    n = int(search_tape.shape[0])
    p = max(0, min(int(m_lo), n - 1))
    pend = max(p + 1, min(int(m_hi), n))

    line_lo = p
    while line_lo > 0 and int(search_tape[line_lo - 1]) < first_special:
        pb = _token_bytes(int(search_tape[line_lo - 1]))
        if _has_newline(pb):
            break
        line_lo -= 1

    line_hi = pend
    max_hi = min(n, pend + 64)
    while line_hi < max_hi and int(search_tape[line_hi]) < first_special:
        if line_hi > pend and _has_newline(_token_bytes(int(search_tape[line_hi - 1]))):
            break
        tb = _token_bytes(int(search_tape[line_hi]))
        line_hi += 1
        if _has_newline(tb):
            break

    tok_ids = [int(x) for x in tape[line_lo:line_hi] if int(x) < first_special]
    cur_line = re.sub(r"\s+", " ", tok.decode(tok_ids)).strip()

    # If cur_line is a heading or short incomplete clause (not ending in sentence punctuation) and not followed by a blank line, append next line
    if cur_line and (len(cur_line) < 42 or not re.search(r"""[.!?][\]\)"']*$""", cur_line)) and line_hi < n and int(search_tape[line_hi]) < first_special:
        prev_tb = _token_bytes(int(search_tape[line_hi - 1])) if line_hi > line_lo else b""
        if b"\n\n" not in prev_tb:
            next_hi = line_hi
            lim_hi = min(n, line_hi + 48)
            while next_hi < lim_hi and int(search_tape[next_hi]) < first_special:
                tb2 = _token_bytes(int(search_tape[next_hi]))
                next_hi += 1
                if _has_newline(tb2):
                    break
            next_ids = [int(x) for x in tape[line_hi:next_hi] if int(x) < first_special]
            next_line = re.sub(r"\s+", " ", tok.decode(next_ids)).strip()
            if len(next_line) >= 6:
                cur_line = f"{cur_line} {next_line}".strip()

    return cur_line[:360].strip()


def retrieve_archival_snippets(
    archival_tape: np.ndarray,
    question_text: str,
    *,
    personal_query: bool = False,
    min_score: float = 4.0,
    max_hits: int = 3,
) -> list[str]:
    """Fast (< 2 ms warm at 1,048,576+ tokens) MemGPT archival lookup returning clean natural-language line snippets
    with strict entity-presence gating so external web/general queries never false-hit large haystacks."""
    if archival_tape is None or int(archival_tape.size) < 12 or not question_text.strip():
        return []
    tok, meta = _tok_and_meta()
    first_special = int(meta["first_special"])
    tape = np.asarray(archival_tape, dtype=np.int32)
    search_tape = _mask_non_content_spans(tape)
    hist_cut = int(search_tape.size)
    idx = _INDEX_RING.get(search_tape)

    entity_ids: list[str] = []
    prop_words: list[str] = []
    if not personal_query:
        raw_codes = re.findall(
            r"\b(?:[A-Za-z]+-[A-Za-z0-9-]+|[A-Za-z]{2,}\d+[A-Za-z0-9]*|\d+[A-Za-z]{2,}[A-Za-z0-9]*)\b",
            question_text,
        )
        for rc in raw_codes:
            cl_c = rc.lower().strip("./-_")
            if cl_c and cl_c not in _GENERIC_METRIC_CODES and cl_c not in entity_ids:
                entity_ids.append(cl_c)

        entity_parts = {sub for eid in entity_ids for sub in _ALNUM_RE.findall(eid)}
        # Extract non-sentence-initial capitalized proper words (e.g. 'Mike', 'Johnson' in 'Who is Senator Mike Johnson...')
        for clause in re.split(r"[.?!:\n]+", question_text):
            words_c = clause.strip().split()
            for wi, raw_w in enumerate(words_c):
                if wi == 0:
                    continue
                clean_w = raw_w.strip(",.!?;:()[]{}\"'`")
                if re.match(r"^[A-Z][a-z]{2,}$", clean_w):
                    lw = clean_w.lower()
                    if lw not in STOPWORDS and lw not in _NON_ENTITY_PROPER_WORDS and lw not in entity_parts and lw not in prop_words:
                        prop_words.append(lw)

        def _term_indexed(t_low: str) -> bool:
            if t_low in idx.postings:
                return True
            if len(t_low) >= 4:
                for cand in idx.prefix4.get(t_low[:4], ()):
                    if cand.startswith(t_low) or (len(cand) >= 5 and t_low.startswith(cand)):
                        return True
            return False

        if entity_ids:
            # At least one queried identifier (or all >=3-char subparts of one identifier) must exist in the index
            any_eid_present = False
            for eid in entity_ids:
                if _term_indexed(eid):
                    any_eid_present = True
                    break
                subs = [s for s in _ALNUM_RE.findall(eid) if len(s) >= 3]
                if subs and all(_term_indexed(s) for s in subs):
                    any_eid_present = True
                    break
            if not any_eid_present:
                return []
        elif prop_words:
            # Every word of a queried proper name (e.g. BOTH 'mike' and 'johnson') must exist in the index
            if not all(_term_indexed(pw) for pw in prop_words):
                return []

    idx._last_top_score = 0.0
    idx._last_selected_cids = []
    idx._last_chunk_rare_terms = {}
    matches = idx.search(
        question_text,
        hist_cut,
        max_candidates=max_hits * 2,
        personal_query=personal_query,
        require_core_user=personal_query,
        full_question=question_text,
        skip_questions=True,
    )
    top_sc = float(getattr(idx, "_last_top_score", 0.0))
    if not matches or top_sc < float(min_score):
        return []

    sel_cids = list(getattr(idx, "_last_selected_cids", ()))
    rare_map = getattr(idx, "_last_chunk_rare_terms", {})
    if not personal_query:
        if not entity_ids and prop_words and sel_cids:
            # Require at least one selected chunk (plus immediate +-1 neighbor) to co-contain all proper-name words
            co_ok = False
            for scid in sel_cids[:max_hits]:
                lo_c = max(0, scid - 1)
                hi_c = min(len(idx.chunks), scid + 2)
                win_txt = " ".join(idx.chunks[k][2] for k in range(lo_c, hi_c))
                if all(pw in win_txt for pw in prop_words):
                    co_ok = True
                    break
            if not co_ok:
                return []
        elif not entity_ids and not prop_words:
            # Generic lowercase non-personal question: require >= 2 distinct rare query terms in top chunk
            if top_sc < max(float(min_score), 7.5):
                return []
            if sel_cids and len(rare_map.get(sel_cids[0], ())) < 2:
                return []

    paired: list[tuple[int, str]] = []
    seen_low: list[str] = []
    for m_lo, m_hi in matches:
        sn = _extract_clean_paragraph_snippet(tok, tape, search_tape, m_lo, m_hi, first_special)
        sn = re.sub(r"^(?:user|assistant)\s+", "", sn).strip()
        if len(sn) < 6:
            continue
        if sn.endswith("?") or _QUESTION_OPEN_RE.match(sn):
            continue
        sn_l = sn.lower()
        if any(sn_l in prev or prev in sn_l for prev in seen_low):
            continue
        seen_low.append(sn_l)
        paired.append((int(m_lo), sn))
        if len(paired) >= max_hits:
            break

    if entity_ids:
        eid_matched = [p for p in paired if any(eid in p[1].lower() for eid in entity_ids)]
        if eid_matched:
            paired = eid_matched
    paired.sort(key=lambda x: x[0])
    return [sn for _pos, sn in paired]


def retrieve_archival_evidence(
    archival_tape: np.ndarray,
    question_text: str,
    *,
    personal_query: bool = False,
    min_score: float = 4.0,
    max_hits: int = 3,
    max_hit_tokens: int = 56,
) -> Optional[tuple[list[int], np.ndarray]]:
    """Fast (< 3 ms at 1,048,576 tokens) MemGPT archival tape lookup returning ``(query_key_ids, rendered_grep_result_ids)``
    when ``archival_tape`` holds high-specificity evidence for ``question_text``."""
    if archival_tape is None or int(archival_tape.size) < 12 or not question_text.strip():
        return None
    tok, meta = _tok_and_meta()
    tape = np.asarray(archival_tape, dtype=np.int32)
    search_tape = _mask_non_content_spans(tape)
    hist_cut = int(search_tape.size)
    idx = _INDEX_RING.get(search_tape)
    idx._last_top_score = 0.0
    matches = idx.search(
        question_text,
        hist_cut,
        max_candidates=max_hits * 2,
        personal_query=personal_query,
        full_question=question_text,
        skip_questions=True,
    )
    if not matches or float(getattr(idx, "_last_top_score", 0.0)) < float(min_score):
        return None
    raw_spans = [
        snap_span(search_tape, m_lo, m_hi, before=12, after=40, max_tokens=max_hit_tokens)
        for m_lo, m_hi in matches
    ]
    chosen = deduplicate_spans(raw_spans, max_hits=max_hits)
    if not chosen:
        return None
    chosen.sort(key=lambda s: s[0])
    rendered = T.render(tape, chosen)
    if int(rendered.size) <= 2:
        return None
    q_terms, _ = extract_terms(question_text.lower())
    key_str = " " + (" ".join(q_terms[:3]) if q_terms else "memory")
    key_ids = [int(x) for x in tok.encode(key_str)[:8] if int(x) < int(meta["first_special"])]
    return key_ids, rendered


def search_chat_tape_history(
    tape: np.ndarray,
    topic_query: str = "",
    *,
    max_hits: int = 5,
) -> dict:
    """Search the encoded session `int32` token `tape` directly across all historical `<|im_start|>user` / `<|im_start|>assistant` turns,
    using both exact phrase/term verification and `_INDEX_RING` BM25 postings.

    Returns:
      {
        "exchanges": [{"num": 1, "user": "...", "asst": "..."}, ...],
        "found": bool,
        "matches": [{"num": k, "user": "...", "asst": "...", "score": float}, ...],
      }
    """
    if tape is None or int(tape.size) < 8:
        return {"exchanges": [], "found": False, "matches": []}
    tok, meta = _tok_and_meta()
    im_start = int(meta["im_start"])
    im_end = int(meta["im_end"])
    first_special = int(meta["first_special"])
    user_head = meta["user_head"]
    asst_head = meta["asst_head"]
    uh_len = len(user_head)
    ah_len = len(asst_head)

    tape_i32 = np.asarray(tape, dtype=np.int32)
    n = int(tape_i32.size)
    im_positions = [int(x) for x in np.flatnonzero(tape_i32 == im_start)]

    exchanges: list[dict] = []
    cur_ex: Optional[dict] = None
    for idx_p, p in enumerate(im_positions):
        next_im = im_positions[idx_p + 1] if (idx_p + 1) < len(im_positions) else n
        if p + 1 + uh_len <= next_im and [int(x) for x in tape_i32[p + 1 : p + 1 + uh_len]] == user_head:
            b_lo = p + 1 + uh_len
            ends = np.flatnonzero(tape_i32[b_lo:next_im] == im_end)
            b_hi = (b_lo + int(ends[0])) if ends.size > 0 else next_im
            u_ids = [int(x) for x in tape_i32[b_lo:b_hi] if 0 <= int(x) < first_special]
            u_txt = tok.decode(u_ids).strip()
            if u_txt:
                cur_ex = {"num": len(exchanges) + 1, "u_lo": b_lo, "u_hi": b_hi, "user": u_txt, "asst": ""}
                exchanges.append(cur_ex)
        elif cur_ex is not None and p + 1 + ah_len <= next_im and [int(x) for x in tape_i32[p + 1 : p + 1 + ah_len]] == asst_head:
            b_lo = p + 1 + ah_len
            ends = np.flatnonzero(tape_i32[b_lo:next_im] == im_end)
            b_hi = (b_lo + int(ends[0])) if ends.size > 0 else next_im
            # Mask out `<|tool_call|>...<|end_tool_call|>` and `<|grep|>...<|end_grep_result|>` inside assistant turn
            search_sub = _mask_non_content_spans(tape_i32[b_lo:b_hi])
            a_ids = [int(x) for x in search_sub if 0 <= int(x) < first_special]
            a_txt = tok.decode(a_ids).strip()
            if a_txt:
                cur_ex["asst"] = (cur_ex["asst"] + " " + a_txt).strip() if cur_ex["asst"] else a_txt

    q_raw = (topic_query or "").strip()
    if not q_raw or not exchanges:
        return {"exchanges": exchanges, "found": False, "matches": []}

    # Warm / update the incremental BM25 tape index over `tape_i32`
    search_tape = _mask_non_content_spans(tape_i32)
    idx = _INDEX_RING.get(search_tape)

    q_low = re.sub(r"\s+", " ", re.sub(r"[?!.,;:\"'`()\[\]]+", " ", q_raw.lower())).strip()
    _META_CHAT_STOP = STOPWORDS | {
        "ask", "asked", "asking", "mention", "mentioned", "talk", "talked", "talking",
        "chat", "chatted", "discuss", "discussed", "bring", "brought", "earlier",
        "before", "previously", "already", "ever", "anything", "something", "about",
        "regarding", "question", "questions", "message", "messages", "conversation",
        "session", "remember", "recall", "wrote", "written", "write", "give", "gave",
    }
    q_terms = [w for w in _ALNUM_RE.findall(q_low) if (len(w) >= 2 or w.isdigit()) and w not in _META_CHAT_STOP]
    if not q_terms:
        q_terms = [w for w in _ALNUM_RE.findall(q_low) if len(w) >= 3]
    if not q_terms:
        return {"exchanges": exchanges, "found": False, "matches": []}

    phrase_str = " ".join(q_terms)
    n_chunks = max(1, len(idx.chunks))
    term_idf: dict[str, float] = {}
    for qt in q_terms:
        df = len(idx.postings.get(qt, ()))
        if df == 0 and len(qt) >= 4:
            for cand_t in idx.prefix4.get(qt[:4], ()):
                if cand_t.startswith(qt) or qt.startswith(cand_t):
                    df += len(idx.postings.get(cand_t, ()))
        term_idf[qt] = math.log(1.0 + (n_chunks + 1.0) / (df + 1.0)) + 1.0

    scored: list[dict] = []
    min_needed = len(q_terms) if len(q_terms) <= 2 else max(2, int(math.ceil(0.67 * len(q_terms))))
    for ex in exchanges:
        u_l = ex["user"].lower()
        a_l = ex["asst"].lower()
        comb_l = f"{u_l}\n{a_l}"
        comb_words = set(_ALNUM_RE.findall(comb_l))
        matched_t = []
        for qt in q_terms:
            if qt in comb_words:
                matched_t.append(qt)
            elif len(qt) >= 4 and any(cw.startswith(qt) or qt.startswith(cw) for cw in comb_words if len(cw) >= 4):
                matched_t.append(qt)
        if len(matched_t) < min_needed and not (len(phrase_str) >= 4 and phrase_str in comb_l):
            continue
        sc = sum(term_idf.get(mt, 1.5) for mt in matched_t)
        if len(phrase_str) >= 4 and phrase_str in u_l:
            sc += 5.0
        elif len(phrase_str) >= 4 and phrase_str in a_l:
            sc += 3.0
        if all(mt in set(_ALNUM_RE.findall(u_l)) for mt in matched_t):
            sc += 2.0
        scored.append({
            "num": ex["num"],
            "user": ex["user"],
            "asst": ex["asst"],
            "score": round(sc, 3),
        })

    scored.sort(key=lambda r: (-r["score"], r["num"]))
    chosen = sorted(scored[:max_hits], key=lambda r: r["num"])
    return {"exchanges": exchanges, "found": bool(chosen), "matches": chosen}
