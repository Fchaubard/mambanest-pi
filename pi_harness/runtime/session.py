"""A pi conversation on MambaNest: the in-context format, pi's tool calls, and the tape (docs/PI_HARNESS.md, parts A and F).

One class for both engines: the MLX runtime on the Mac (``soma_bptt/chat/engine.py``) and the PyTorch one on a rented node
(``pi_harness/runtime/torch_engine.py``, used to measure). An engine is: ``tokens`` (everything read so far), ``pos``,
``reset()``, ``feed(ids)``, ``generate(max_new, stop, turn_start)`` (yields tokens; a stop token is yielded and NOT read).
"""
from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from typing import Iterator, Optional, Sequence

import numpy as np

from soma_bptt.chat.session import line_repeats, repeats
from soma_bptt.tape import tool as T

from .. import format as F
from ..tape.tool_x import run_x
from ..tape.traces import GUARD, place_flags


def banned(tok, tools: bool = True, tape: bool = True) -> list:
    """Tokens the model never draws in a pi session: structure it may not open, decoder-only tape tokens, unused rows."""
    I = T.ids()
    ids = [tok.segment, tok.memory_write, tok.im_start, tok.tool_result, tok.end_tool_result]
    if not tools:
        ids += [tok.tool_call, tok.end_tool_call]
    ids += [i for i in range(tok.n_base - 20, tok.n_base) if i != tok.eot]
    allow = {I.call, I.end_call} if tape else set()
    ids += [i for i in range(tok.n_vocab, tok.vocab_size) if i not in allow]
    return sorted(set(ids))


_NON_PROPER_NAME_WORDS = frozenset({
    "a", "an", "the", "not", "no", "now", "here", "there", "what", "who", "where", "when", "why", "how",
    "it", "this", "that", "wrong", "right", "correct", "incorrect", "good", "bad", "dumb", "stupid",
    "crazy", "funny", "broken", "mine", "yours", "unknown", "nothing", "none", "something", "anything",
    "always", "never", "still", "just", "only", "back", "again", "later", "soon", "today", "please",
    "ready", "fine", "ok", "okay", "done", "stuck", "confused", "trying", "looking", "working", "asking",
    "testing", "talking", "using", "running", "waiting", "happy", "sad", "mad", "angry", "tired", "busy",
    "sure", "so", "very", "really", "already", "home", "awake", "sorry", "going", "having", "making",
    "getting", "doing", "saying", "thinking", "wondering", "afraid", "glad", "new", "old", "human",
    "user", "assistant", "bot", "model", "ai", "welcome", "awesome", "great", "helpful", "useless",
    "in", "on", "at", "from", "with", "about", "for", "to", "of", "your", "my", "his", "her", "our",
})
_PERSONA_CAP_RE = None


def normalize_user_persona_names(text: str) -> str:
    """Title-case lowercase single-word proper names in explicit user/assistant name declarations
    (e.g. 'your name is toby now' -> 'your name is Toby now', 'i am fred.. and you are taylor ok' ->
    'i am Fred.. and you are Taylor ok') so o200k_base emits proper-noun tokens instead of splitting lowercase names."""
    if not text or len(text) > 220 or "\n" in text or "/" in text or "`" in text:
        return text
    import re
    global _PERSONA_CAP_RE
    if _PERSONA_CAP_RE is None:
        _PERSONA_CAP_RE = re.compile(
            r"(\b(?:your\s+(?:new\s+)?name(?:'s|\s+is)(?:\s+now)?|name\s+is\s+now|change\s+your\s+name\s+to|"
            r"rename\s+yourself\s+to|call\s+yourself|you\s+are|you're|my\s+(?:new\s+)?name(?:'s|\s+is)(?:\s+now)?|"
            r"call\s+me|refer\s+to\s+me\s+as|address\s+me\s+as|i\s+am|i'm|im)\s+)([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9_-]{1,22})\b",
            re.IGNORECASE,
        )

    def _sub(m: "re.Match[str]") -> str:
        prefix, word = m.group(1), m.group(2)
        if word.lower() in _NON_PROPER_NAME_WORDS:
            return m.group(0)
        return prefix + word[0].upper() + word[1:]

    return _PERSONA_CAP_RE.sub(_sub, text)


_TURN_CACHE_MAX_TOKENS = 8_000_000
_TURN_CACHE: "OrderedDict[tuple, tuple[np.ndarray, np.ndarray]]" = OrderedDict()
_TURN_CACHE_TOKENS = 0


def _cache_get_turn(key: tuple) -> Optional[tuple[np.ndarray, np.ndarray]]:
    hit = _TURN_CACHE.get(key)
    if hit is not None:
        _TURN_CACHE.move_to_end(key)
    return hit


def _cache_put_turn(key: tuple, ids_arr: np.ndarray, mask_arr: np.ndarray) -> None:
    global _TURN_CACHE_TOKENS
    nt = int(ids_arr.size)
    if nt > 2_500_000:
        return
    old = _TURN_CACHE.pop(key, None)
    if old is not None:
        _TURN_CACHE_TOKENS -= int(old[0].size)
    while _TURN_CACHE and (_TURN_CACHE_TOKENS + nt) > _TURN_CACHE_MAX_TOKENS:
        _, (ev_i, _ev_m) = _TURN_CACHE.popitem(last=False)
        _TURN_CACHE_TOKENS -= int(ev_i.size)
    _TURN_CACHE[key] = (ids_arr, mask_arr)
    _TURN_CACHE_TOKENS += nt


class PiSession:
    def __init__(self, engine, tok, max_new: int = 1024, tape: bool = True, max_calls: int = 4, max_greps: int = 4, loop_stop: bool = True, min_after: int = 0, backoff: bool = False, fuzzy: bool = False) -> None:
        self.engine, self.tok = engine, tok
        self.max_new, self.tape, self.max_calls, self.max_greps, self.loop_stop = int(max_new), bool(tape), int(max_calls), int(max_greps), loop_stop
        self.I = T.ids()
        self.nl = tok.encode("\n")
        self.grep = lambda tape, body: run_x(tape, body, min_after, backoff, fuzzy=fuzzy)      # the research's tool, with fuzzy/BM25/line-snap when set
        self.reset()

    def reset(self) -> None:
        self.engine.reset()
        self.archival_tape: np.ndarray = np.zeros(0, dtype=np.int32)
        self.has_bulk_archival: bool = False
        self._prepaged_greps: int = 0
        self._prepaged_hits: int = 0
        self.started = False
        self.open_turn = False              # an assistant turn was written and its <|im_end|> is not read yet
        self.due = False                    # a tape flag is waiting for an allowed place
        self.last: dict = {}

    def set_archival_turns(self, archival_turns: Sequence) -> None:
        """Encode ``archival_turns`` via the O(1) per-turn int32 cache into ``self.archival_tape`` (supports 1,048,576+ tokens in ~4.2 MB RAM)."""
        if not archival_turns:
            self.archival_tape = np.zeros(0, dtype=np.int32)
            self.has_bulk_archival = False
            return
        parts: list[np.ndarray] = [np.asarray([self.tok.segment], dtype=np.int32)]
        max_single_user = 0
        non_sys_user_total = 0
        for t in archival_turns:
            ti, _tm = self._encode_one_np(t)
            parts.append(ti)
            if getattr(t, "role", "") == "user":
                non_sys_user_total += int(ti.size)
                if int(ti.size) > max_single_user:
                    max_single_user = int(ti.size)
        raw_arch = np.concatenate(parts)
        I = self.I
        if raw_arch.size > 0 and bool(((raw_arch >= I.flag) & (raw_arch <= I.end_result)).any()):
            raw_arch = np.asarray(T.tape_of(raw_arch), dtype=np.int32)
        self.archival_tape = raw_arch
        self.has_bulk_archival = bool(max_single_user >= 2400 or non_sys_user_total >= 12000)

    def reset_working_episode(self, archival_turns: Sequence = ()) -> None:
        """Reset only the working Mamba-2 SSM context for a new standalone episode while preserving the full session's
        prior turns in ``self.archival_tape`` so ``<|grep|>`` searches 100% of turns 1..N across 1,048,576+ tokens."""
        self.engine.reset()
        self.set_archival_turns(archival_turns)
        self._prepaged_greps = 0
        self._prepaged_hits = 0
        self.started = False
        self.open_turn = False
        self.due = False

    def pre_feed_grep_evidence(self, key_ids: Sequence[int], res_arr: np.ndarray) -> None:
        """Feed pre-paged MemGPT archival ``<|grep|> ... <|end_grep|><|grep_result|> ... <|end_grep_result|>`` into working SSM state."""
        if res_arr is None or int(res_arr.size) <= 2:
            return
        I = self.I
        clean_key = [int(x) for x in list(key_ids)[:10] if 0 <= int(x) < I.first_special]
        if not clean_key:
            clean_key = self.tok.encode(" memory")[:2]
        seq = [I.call, I.num[10], I.num[48], *clean_key, I.end_call, *(int(x) for x in res_arr)]
        if getattr(self.engine, "takes_scored", False):
            self.engine.feed(seq, scored=[False] * len(seq))
        else:
            self.engine.feed(seq)
        self._prepaged_greps += 1
        self._prepaged_hits += 1

    _PURE_ARITH_RE = None

    @classmethod
    def _normalize_user_arith(cls, text: str) -> str:
        """Normalize compact binary arithmetic ('whats 5+45' -> 'what is 5 + 45') ONLY on pure standalone math queries,
        so o200k_base emits standard space-prefixed operator tokens without ever touching code, filenames, URLs, or dates."""
        if not text or len(text) > 96:
            return text
        import re
        if cls._PURE_ARITH_RE is None:
            cls._PURE_ARITH_RE = re.compile(
                r"^\s*(?:(?:what(?:'?s|\s+is)|compute|calculate|evaluate|how\s+much\s+is)\s+)?[\d().\s+\-*/%]+\?*\s*$",
                re.IGNORECASE,
            )
        if not cls._PURE_ARITH_RE.match(text):
            return text
        if re.search(r"\b\d{4}-\d{2}-\d{2}\b", text) or not re.search(r"\d\s*[+\-*/%]\s*\d", text):
            return text
        s = re.sub(r"(?i)^\s*what'?s\b", "what is", text.strip())
        # Space binary operators between digits/parens while preserving unary signs after '(' or start
        s = re.sub(r"(?<=[\d)])\s*([+\-*/%])\s*(?=[\d(])", r" \1 ", s)
        return re.sub(r"\s+", " ", s).strip()

    # ── reading ────────────────────────────────────────────────────────────────────────────
    def _encode_one_np(self, t) -> tuple[np.ndarray, np.ndarray]:
        tok = self.tok
        raw_content = t.content or ""
        tcs = tuple(t.tool_calls if (t.role == "assistant" and t.tool_calls) else ())
        digest = hashlib.blake2b(raw_content.encode("utf-8", errors="ignore"), digest_size=12).digest()
        ckey = (id(tok), t.role, len(raw_content), digest, tcs)
        cached = _cache_get_turn(ckey)
        if cached is not None:
            return cached
        head = tok.encode(t.role + "\n")
        norm_c = normalize_user_persona_names(self._normalize_user_arith(raw_content)) if t.role == "user" else raw_content
        body = tok.encode(norm_c)
        if t.role == "tool":
            ids_l = [tok.im_start, *head, tok.tool_result, *body, tok.end_tool_result, tok.im_end, *self.nl]
            mask_a = np.zeros(len(ids_l), dtype=np.uint8)
        else:
            flag = 1 if t.role == "assistant" else 0
            ids_l = [tok.im_start, *head, *body]
            for c in tcs:
                call = tok.encode(c)
                ids_l += [tok.tool_call, *call, tok.end_tool_call]
            ids_l.append(tok.im_end)
            asst_span = len(ids_l) - (1 + len(head))
            ids_l.extend(self.nl)
            if flag:
                mask_a = np.zeros(len(ids_l), dtype=np.uint8)
                mask_a[1 + len(head) : 1 + len(head) + asst_span] = 1
            else:
                mask_a = np.zeros(len(ids_l), dtype=np.uint8)
        ids_a = np.asarray(ids_l, dtype=np.int32)
        _cache_put_turn(ckey, ids_a, mask_a)
        return ids_a, mask_a

    def _encode(self, turns: Sequence) -> tuple:
        """Turns -> (ids, mask) in the training format, without ``<|segment|>`` and ``<|endoftext|>`` (mask 1 = the assistant's)."""
        if not turns:
            return [], []
        i_parts, m_parts = [], []
        for t in turns:
            ia, ma = self._encode_one_np(t)
            i_parts.append(ia)
            m_parts.append(ma)
        return np.concatenate(i_parts).tolist(), np.concatenate(m_parts).tolist()

    def read(self, turns: Sequence) -> None:
        """Read new turns (the first call opens the document) and open the assistant's turn. ``turns`` ends with a user or a tool turn."""
        if turns and getattr(turns[-1], "role", "") in ("user", "tool") and hasattr(self.engine, "reset_recent"):
            self.engine.reset_recent()
        tok = self.tok
        ids, mask = self._encode(turns)
        pre_i, pre_m = [], []
        if not self.started:
            pre_i, pre_m = [tok.segment], [0]
            self.started = True
        if self.open_turn:                                  # close the answer that was written last
            pre_i, pre_m = pre_i + [tok.im_end] + self.nl, pre_m + [1] + [0] * len(self.nl)
            self.open_turn = False
        head = [tok.im_start] + tok.encode("assistant\n")
        ids, mask = pre_i + ids + head, pre_m + mask + [0] * len(head)
        if self.tape:
            due_now = bool(self.due or len(ids) >= 640)
            arr, mask, self.due = place_flags(np.asarray(ids), np.asarray(mask), open_turn=True, at=self.engine.pos, due=due_now)
            ids = [int(x) for x in arr]
        if getattr(self.engine, "takes_scored", False):     # an engine with a per-token combiner: which of these tokens the assistant wrote (PIMIX.md)
            self.engine.feed(ids, scored=[bool(x) for x in mask])
        else:
            self.engine.feed(ids)

    def _full_tape_up_to(self, grep_at: int) -> np.ndarray:
        cur = T.tape_of(np.asarray(self.engine.tokens[:grep_at], dtype=np.int64))
        arch = getattr(self, "archival_tape", None)
        if arch is not None and len(arch) > 0:
            arch_np = np.asarray(arch, dtype=np.int64) if not isinstance(arch, np.ndarray) or arch.dtype != np.int64 else arch
            return np.concatenate([arch_np, cur])
        return cur

    # ── writing ────────────────────────────────────────────────────────────────────────────
    def answer(self, max_new: Optional[int] = None) -> Iterator[tuple]:
        """Stream the assistant's turn: ``("text", piece)`` and ``("call", {"name", "arguments", "raw", "ok"})`` events. Afterwards
        ``self.last`` holds the counts: tokens written, grep calls and hits, why it ended (stop | length | loop)."""
        eng, tok, I = self.engine, self.tok, self.I
        max_new = int(max_new or self.max_new)
        stop = {tok.im_end, tok.eot} | ({I.end_call} if self.tape else set())
        t0 = time.perf_counter()
        d0, s0 = eng.stats.get("decode_tokens", 0), eng.stats.get("decode_seconds", 0.0)
        written: list = []              # text tokens of this turn (for the loop detector)
        buf, shown = b"", ""
        call_buf: Optional[list] = None
        grep_at: Optional[int] = None   # engine position of an open <|grep|>
        calls: list = []
        greps = int(getattr(self, "_prepaged_greps", 0))
        hits = int(getattr(self, "_prepaged_hits", 0))
        self._prepaged_greps = 0
        self._prepaged_hits = 0
        n = since = 0
        why, first, ttft = "length", True, None
        while n < max_new and why == "length":
            budget = max_new - n
            if self.tape:
                if eng.pos % T.FLAG_EVERY == 0 and eng.pos > 0:
                    self.due = True
                if self.due and grep_at is None and since >= GUARD:
                    eng.feed([I.flag])
                    self.due = False
                if grep_at is not None:
                    budget = min(budget, max(1, T.MAX_CALL - (eng.pos - grep_at - 1)))
                elif self.due:
                    budget = min(budget, max(1, GUARD - since))
                else:
                    budget = min(budget, T.FLAG_EVERY - eng.pos % T.FLAG_EVERY)
            got = 0
            for t in eng.generate(budget, stop, turn_start=first):
                first = False
                got += 1
                if not (self.tape and (grep_at is not None or (t == I.call and greps < self.max_greps))):
                    n += 1
                if ttft is None:
                    ttft = time.perf_counter() - t0
                if t in (tok.im_end, tok.eot):
                    why = "stop"
                    break
                if self.tape and t == I.end_call:           # yielded, not read: answer the call and feed both
                    if grep_at is None:                     # an end marker with no call: read it and go on
                        eng.feed([I.end_call])
                        break
                    body = [int(x) for x in eng.tokens[grep_at + 1:]]
                    res = self.grep(self._full_tape_up_to(grep_at), body)
                    eng.feed([I.end_call] + [int(x) for x in res])
                    greps += 1
                    hits += int(res.shape[0] > 2)
                    grep_at, since = None, GUARD
                    break
                if self.tape and t == I.call:
                    if greps >= self.max_greps:             # no more lookups this turn: an empty result, at once
                        eng.feed([I.end_call] + [int(x) for x in T.render(np.zeros(0, dtype=np.int64), [])])
                        since = GUARD
                    else:
                        grep_at = eng.pos - 1
                    break
                if grep_at is not None:
                    if eng.pos - grep_at - 1 >= T.MAX_CALL:  # a call that does not end is cut here
                        res = self.grep(self._full_tape_up_to(grep_at), [int(x) for x in eng.tokens[grep_at + 1:]])
                        eng.feed([I.end_call] + [int(x) for x in res])
                        greps += 1
                        hits += int(res.shape[0] > 2)
                        grep_at, since = None, GUARD
                        break
                    continue
                since += 1
                if t == tok.tool_call:
                    call_buf = []
                    continue
                if call_buf is not None:
                    if t == tok.end_tool_call:
                        raw = tok.decode(call_buf)
                        parsed = F.parse_call(raw)
                        calls.append({"raw": raw, "name": parsed[0] if parsed else "", "arguments": parsed[1] if parsed else None, "ok": parsed is not None})
                        yield "call", calls[-1]
                        call_buf = None
                        if len(calls) >= self.max_calls:
                            why = "stop"
                            break
                    else:
                        call_buf.append(t)
                        if self.loop_stop and len(call_buf) >= 48 and len(call_buf) % 16 == 0 and repeats(call_buf):
                            why = "loop"
                            break
                    continue
                if t == tok.end_tool_call:
                    continue
                written.append(t)
                buf += tok.enc.decode_single_token_bytes(t)
                try:
                    piece = buf.decode("utf-8")
                except UnicodeDecodeError:
                    piece = buf.decode("utf-8", errors="replace") if len(buf) > 8 else ""
                if piece:
                    buf = b""
                    shown += piece
                    yield "text", piece
                if self.loop_stop and len(written) % 8 == 0 and (repeats(written) or line_repeats(shown)):
                    why = "loop"
                    break
            if got == 0:
                break
        if call_buf is not None:                            # a tool call that was never closed: handed out as it is, marked broken
            raw = tok.decode(call_buf)
            calls.append({"raw": raw, "name": "", "arguments": None, "ok": False, "unclosed": True})
            yield "call", calls[-1]
        self.open_turn = True
        dn, ds = eng.stats.get("decode_tokens", 0) - d0, eng.stats.get("decode_seconds", 0.0) - s0
        self.last = {"tokens": n, "text": shown, "calls": calls, "greps": greps, "grep_hits": hits, "finish": why, "ttft_s": ttft, "seconds": time.perf_counter() - t0,
                     "decode_tok_s": dn / ds if ds > 0 else 0.0, "pos": eng.pos, "sampler_seed": getattr(eng, "seed_used", getattr(getattr(eng, "sampler", None), "seed_used", None)), "members": list(getattr(eng, "members", ["seed"])), "routes": list(getattr(eng, "route_log", []))[-4:], "comb_mean": eng.comb_mean() if hasattr(eng, "comb_mean") else {}}
