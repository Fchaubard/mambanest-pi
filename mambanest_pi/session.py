"""A pi conversation on the model: the in-context format, pi's tool calls, and self-grep.

The engine is ``engine.Engine``: ``tokens`` (everything read so far), ``pos``, ``reset()``, ``feed(ids)``,
``generate(max_new, stop, turn_start)`` (yields tokens; a stop token is yielded and NOT read).

  tools   the assistant may write ``<|tool_call|>{"name": ..., "arguments": {...}}<|end_tool_call|>``; ``answer`` hands each call
          out as an event, and a tool turn is read back as ``<|im_start|>tool\\n<|tool_result|>...<|end_tool_result|><|im_end|>``;
  tape    the flag ``<|tape_on|>`` is fed by the rule of ``tape.place_flags``, and a ``<|grep|> B A key <|end_grep|>`` the model
          writes is answered from the session's own tokens (``tape.run``) and fed back; none of this is shown to the client.
"""
from __future__ import annotations

import time
from typing import Iterator, Optional, Sequence

import numpy as np

from . import format as F
from . import tape as T
from .format import Turn
from .tape import GUARD, place_flags


def repeats(ids: Sequence[int], min_len: int = 6, max_len: int = 48, times: int = 3) -> int:
    """The length n of a run of ``times`` identical n-grams at the end of ``ids`` (0 = none): the model is going in circles."""
    for n in range(min_len, max_len + 1):
        if len(ids) < n * times:
            break
        tail = ids[-n:]
        if all(ids[-(j + 1) * n:len(ids) - j * n] == tail for j in range(1, times)):
            return n
    return 0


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


class PiSession:
    def __init__(self, engine, tok, max_new: int = 1024, tape: bool = True, max_calls: int = 4, max_greps: int = 4, loop_stop: bool = True, min_after: int = 0, backoff: bool = False) -> None:
        self.engine, self.tok = engine, tok
        self.max_new, self.tape, self.max_calls, self.max_greps, self.loop_stop = int(max_new), bool(tape), int(max_calls), int(max_greps), loop_stop
        self.I = T.ids()
        self.nl = tok.encode("\n")
        self.grep = lambda tape, body: T.run(tape, body, min_after, backoff)
        self.reset()

    def reset(self) -> None:
        self.engine.reset()
        self.started = False
        self.open_turn = False              # an assistant turn was written and its <|im_end|> is not read yet
        self.due = False                    # a tape flag is waiting for an allowed place
        self.last: dict = {}

    # ── reading ────────────────────────────────────────────────────────────────────────────
    def _encode(self, turns: Sequence) -> tuple:
        """Turns -> (ids, mask) in the training format, without ``<|segment|>`` and ``<|endoftext|>`` (mask 1 = the assistant's)."""
        tok = self.tok
        ids: list = []
        mask: list = []
        for t in turns:
            head = tok.encode(t.role + "\n")
            body = tok.encode(t.content or "")
            ids.append(tok.im_start)
            ids.extend(head)
            mask.extend([0] * (1 + len(head)))
            if t.role == "tool":
                ids += [tok.tool_result] + body + [tok.end_tool_result, tok.im_end]
                mask.extend([0] * (len(body) + 3))
            else:
                flag = 1 if t.role == "assistant" else 0
                ids.extend(body)
                mask.extend([flag] * len(body))
                for c in (t.tool_calls if t.role == "assistant" else []):
                    call = tok.encode(c)
                    ids += [tok.tool_call] + call + [tok.end_tool_call]
                    mask.extend([flag] * (len(call) + 2))
                ids.append(tok.im_end)
                mask.append(flag)
            ids.extend(self.nl)
            mask.extend([0] * len(self.nl))
        return ids, mask

    def read(self, turns: Sequence) -> None:
        """Read new turns (the first call opens the document) and open the assistant's turn. ``turns`` ends with a user or a tool turn."""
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
            arr, _m, self.due = place_flags(np.asarray(ids), np.asarray(mask), open_turn=True, at=self.engine.pos, due=self.due)
            ids = [int(x) for x in arr]
        self.engine.feed(ids)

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
        greps = hits = 0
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
                    res = self.grep(T.tape_of(np.asarray(eng.tokens[:grep_at], dtype=np.int64)), body)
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
                        res = self.grep(T.tape_of(np.asarray(eng.tokens[:grep_at], dtype=np.int64)), [int(x) for x in eng.tokens[grep_at + 1:]])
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
                if self.loop_stop and len(written) % 8 == 0 and repeats(written):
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
                     "decode_tok_s": dn / ds if ds > 0 else 0.0, "pos": eng.pos, "members": list(getattr(eng, "members", ["seed"])), "routes": list(getattr(eng, "route_log", []))[-4:]}


class PiChat:
    """The plain terminal chat (``./mambanest chat``) over a ``PiSession``: no tools are offered and none are run."""

    def __init__(self, engine, tok, system: str = "", max_new: int = 1024, **pi_kw) -> None:
        self.engine, self.tok, self.system, self.max_new = engine, tok, system, int(max_new)
        self.pi = PiSession(engine, tok, max_new, **pi_kw)
        self.tape = self.pi.tape
        self.reset()

    def reset(self) -> None:
        self.pi.reset()
        self.open_turn, self.turns, self.started, self.last = False, [], False, {}

    def ask(self, text: str, max_new: Optional[int] = None) -> Iterator[str]:
        """Read the user's message and stream the answer as text. Afterwards ``self.last`` holds its counts and timings."""
        new = []
        if not self.started and self.system:
            new.append(Turn("system", self.system))
        self.started = True
        new.append(Turn("user", text))
        self.turns.append(("user", text))
        self.pi.read(new)
        shown = ""
        for kind, val in self.pi.answer(max_new or self.max_new):
            piece = val if kind == "text" else "\n[tool call, not run in this chat] " + val["raw"] + "\n"
            shown += piece
            yield piece
        self.open_turn = True
        self.turns.append(("assistant", shown))
        self.last = dict(self.pi.last, text=shown)
