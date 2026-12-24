"""Self-grep inside pi sessions (agent pifix, 2026-11-28). The pi seed made 0 grep calls in 52 task sessions: no pi session of its
data had one. This module puts one in where a pi session needs something it read or was told earlier, at the START of the
assistant turn that uses it (the place the memory chats taught, ``traces.memory_doc`` "start"), with a key taken from the user's
request, kept only when the tool's own answer on the session's tokens holds the value:

  memory  (fix_memory sessions) the value told in the first message, needed after long tool output: the turn that writes or says it
  edit    (fix_edit and the plain pi sessions) the first edit of a session: the line its oldText starts with, found in the earlier
          read result by a word of the request ("Remove the line about soap" -> key "soap" -> "- soap")

The result is the decoder's answer (``soma_bptt/tape/tool.py``) on the tokens before the call, so the text is what the runtime
would feed; the call is scored, the result is not.
"""
from __future__ import annotations

import json
from typing import Optional

import numpy as np

from soma_bptt.tape import tool as T

from .traces import best_call


SLACK = 1                       # the call asks for one step more context after the key than the value needs (build v5 on; v4 had 0)


def assistant_starts(ids: np.ndarray, tok) -> list:
    """Index of the first content token of every assistant turn (right after ``<|im_start|>assistant\\n``)."""
    head = [tok.im_start] + tok.encode("assistant\n")
    ids = np.asarray(ids)
    out = []
    for p in np.flatnonzero(ids == tok.im_start):
        p = int(p)
        if [int(x) for x in ids[p:p + len(head)]] == head:
            out.append(p + len(head))
    return out


def _turn_text(t) -> str:
    return (t.content or "") + " " + " ".join(t.tool_calls or [])


def site(turns: list, fam: str, meta: dict, rng, p_edit: float = 0.5) -> Optional[tuple]:
    """(k-th assistant turn, cue text, value text) for one record, or None."""
    asst = [i for i, t in enumerate(turns) if t.role == "assistant"]
    if fam == "fix_memory":
        v = str((meta.get("case") or {}).get("value") or "")
        users = [i for i, t in enumerate(turns) if t.role == "user"]
        if not v or len(users) < 2:
            return None
        u = users[-1]
        for k, i in enumerate(asst):
            if i > u and v in _turn_text(turns[i]):
                return k, turns[u].content, v
        return None
    if fam in ("fix_edit", "pi") and rng.random() < p_edit:
        for k, i in enumerate(asst):
            for c in turns[i].tool_calls or []:
                try:
                    d = json.loads(c)
                except ValueError:
                    continue
                if d.get("name") != "edit":
                    continue
                old = str(((d.get("arguments") or {}).get("edits") or [{}])[0].get("oldText") or "")
                line = old.strip("\n").split("\n")[0].strip()[:60]
                if len(line) < 4 or not any(t.role == "tool" and line in t.content for t in turns[:i]):
                    return None
                cue = next((turns[j].content for j in range(i - 1, -1, -1) if turns[j].role == "user"), "")
                return (k, cue, line) if cue else None
            if turns[i].tool_calls and any('"name": "edit"' in c for c in turns[i].tool_calls):
                return None
    return None


def insert(ids: np.ndarray, mask: np.ndarray, spec: tuple, tok, rng) -> Optional[tuple]:
    """(ids, mask) with the call and its result at the start of the spec's assistant turn, or None when no key works."""
    I = T.ids()
    k, cue, value = spec
    starts = assistant_starts(ids, tok)
    if k >= len(starts):
        return None
    s = starts[k]
    call = best_call(T.tape_of(np.asarray(ids[:s], dtype=np.int64)), tok.encode(cue), value, rng, tok, slack=SLACK)
    if call is None:
        return None
    nc = int(np.flatnonzero(call == I.end_call)[0]) + 1
    cm = np.concatenate([np.ones(nc, dtype=np.uint8), np.zeros(call.shape[0] - nc, dtype=np.uint8)])
    return np.concatenate([np.asarray(ids[:s], dtype=np.int64), call, np.asarray(ids[s:], dtype=np.int64)]), np.concatenate([np.asarray(mask[:s], dtype=np.uint8), cm, np.asarray(mask[s:], dtype=np.uint8)])
