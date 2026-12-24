"""Chat and agent text: one internal turn list, its token form, and the exclusion list.

Format (docs/GROW_IMPL.md, protocol decision 6). One conversation is one document::

    <|segment|>
    <|im_start|> role "\\n" content <|im_end|> "\\n"            (roles: system, user, assistant, tool)
    ...
    <|endoftext|>

An assistant turn carries its tool calls after its text, each as ``<|tool_call|> json <|end_tool_call|>``.
A tool turn wraps its text: ``<|im_start|>tool\\n<|tool_result|> text <|end_tool_result|><|im_end|>\\n``.

``encode_conversation`` returns the ids and a parallel uint8 mask: 1 = a token the assistant wrote (its message
text, its tool calls with their two markers, and its closing ``<|im_end|>``), 0 = everything else (``<|segment|>``,
``<|im_start|>``, the role header, the newline after ``<|im_end|>``, every other role, ``<|endoftext|>``).
The mask marks the *target* position: ``mask[i] = 1`` means "the loss of predicting ``ids[i]`` is scored".

Every text piece is encoded on its own with ``encode_ordinary`` (a literal ``<|im_end|>`` inside a message stays
text), so the mask is exact at token level and never depends on a merge across a boundary.

The second half of this module is the leakage guard shared by ``soma_bptt.grow.target`` (which writes
``exclude.json``) and ``soma_bptt.data.sources_v4`` (the target pool applies it before it emits a conversation).
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np

ROLES = ("system", "user", "assistant", "tool")

_ROLE_MAP = {
    "system": "system", "developer": "system",
    "user": "user", "human": "user", "prompter": "user",
    "assistant": "assistant", "gpt": "assistant", "ai": "assistant", "bot": "assistant", "model": "assistant",
    "chatgpt": "assistant", "bing": "assistant", "bard": "assistant",
    "tool": "tool", "function": "tool", "observation": "tool", "function_response": "tool", "tool_response": "tool",
    "ipython": "tool", "environment": "tool",
}
_CALL_ROLES = {"function_call", "tool_call", "tool_calls"}          # ShareGPT-style: the turn's value IS the call
_MESSAGE_KEYS = ("messages", "conversations", "conversation", "trajectory", "traj")
_CONTENT_KEYS = ("content", "value", "text")


@dataclass
class Turn:
    role: str
    content: str = ""
    tool_calls: list[str] = field(default_factory=list)     # assistant only: canonical JSON strings
    scored: bool = True                                     # assistant only: False = prompt text in the assistant's voice (a few-shot example)

    def text(self) -> str:
        return self.content + "".join(self.tool_calls)


# ── normaliser ─────────────────────────────────────────────────────────────────────────────
def canonical_call(name: Any, arguments: Any = None) -> str:
    """One tool call as ``{"name": ..., "arguments": ...}``. ``arguments`` given as a JSON string is parsed, so the
    same call has the same text whatever the source schema; a string that is not JSON is kept as a string."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, TypeError):
            pass
    if arguments is None:
        arguments = {}
    return json.dumps({"name": "" if name is None else str(name), "arguments": arguments}, ensure_ascii=False)


def tools_text(tools: Any) -> str:
    """The tool list as context text (a system turn): a header line, then one JSON definition per line."""
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except (ValueError, TypeError):
            return "# Tools\n" + tools.strip()
    if isinstance(tools, dict):
        tools = [tools]
    return "# Tools\n" + "\n".join(json.dumps(t, ensure_ascii=False) for t in (tools or []))


def _content_text(c: Any) -> str:
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, (list, tuple)):                 # OpenAI content parts; non-text parts (images) carry no text
        out = []
        for p in c:
            if isinstance(p, str):
                out.append(p)
            elif isinstance(p, dict) and isinstance(p.get("text"), str):
                out.append(p["text"])
        return "".join(out)
    if isinstance(c, dict):
        return c["text"] if isinstance(c.get("text"), str) else json.dumps(c, ensure_ascii=False)
    return str(c)


def _calls_of(m: dict) -> list[str]:
    calls = []
    tc = m.get("tool_calls")
    if isinstance(tc, str):
        try:
            tc = json.loads(tc)
        except (ValueError, TypeError):
            tc = None
    for c in tc or []:
        if not isinstance(c, dict):
            continue
        f = c.get("function") if isinstance(c.get("function"), dict) else c
        if f.get("name") is None and f.get("arguments") is None:
            continue
        calls.append(canonical_call(f.get("name"), f.get("arguments", f.get("parameters"))))
    fc = m.get("function_call")
    if isinstance(fc, dict) and (fc.get("name") is not None or fc.get("arguments") is not None):
        calls.append(canonical_call(fc.get("name"), fc.get("arguments")))
    return calls


def _call_from_value(value: str) -> str:
    """A ShareGPT ``function_call`` turn: the value is the call, usually ``{"name": ..., "arguments": ...}``."""
    try:
        d = json.loads(value)
        if isinstance(d, dict) and "name" in d:
            return canonical_call(d.get("name"), d.get("arguments", d.get("parameters")))
    except (ValueError, TypeError):
        pass
    return value


def normalize(obj: Any, system: Optional[str] = None, tools: Any = None) -> list[Turn]:
    """A row or a message list in one of the common schemas -> the internal turn list.

    Accepted: OpenAI ``messages`` (role/content, ``tool_calls``, ``function_call``, role ``tool``/``function``),
    ShareGPT ``conversations`` (from/value; ``human``, ``gpt``, ``system``, ``function_call``, ``observation``),
    WildChat ``conversation`` (role/content), nebius trajectories (role ``ai``, ``text``, ``system_prompt``).
    A row-level ``system`` / ``system_prompt`` / ``tools`` field (or the same given as an argument) becomes the
    leading system turn. Empty turns are dropped. An unknown role raises ``ValueError``."""
    msgs = obj
    if isinstance(obj, dict):
        msgs = None
        for k in _MESSAGE_KEYS:
            if isinstance(obj.get(k), (list, tuple)):
                msgs = obj[k]
                break
        if msgs is None:
            raise ValueError(f"no message list under any of {_MESSAGE_KEYS}")
        if system is None:
            system = obj.get("system") if isinstance(obj.get("system"), str) else obj.get("system_prompt") if isinstance(obj.get("system_prompt"), str) else None
        if tools is None and obj.get("tools") is not None and not isinstance(obj.get("tools"), (int, float, bool)):
            tools = obj["tools"]
    turns: list[Turn] = []
    for m in msgs:
        if not isinstance(m, dict):
            raise ValueError(f"message is not a mapping: {type(m).__name__}")
        raw_role = m.get("role", m.get("from"))
        raw_role = "" if raw_role is None else str(raw_role).strip().lower()
        content = ""
        for k in _CONTENT_KEYS:
            if m.get(k) is not None:
                content = _content_text(m[k])
                break
        if raw_role in _CALL_ROLES:
            turns.append(Turn("assistant", "", [_call_from_value(content)]))
            continue
        role = _ROLE_MAP.get(raw_role)
        if role is None:
            raise ValueError(f"unknown role {raw_role!r}")
        if role == "system" and not content and isinstance(m.get("system_prompt"), str):
            content = m["system_prompt"]
        if role == "assistant":
            t = Turn(role, content, _calls_of(m), scored=m.get("loss") is not False)
        else:
            t = Turn(role, content)
        if t.content or t.tool_calls:
            turns.append(t)
    head = []
    if isinstance(system, str) and system.strip():
        head.append(system)
    if tools is not None and tools != [] and tools != "":
        head.append(tools_text(tools))
    if head:
        if turns and turns[0].role == "system":
            turns[0] = Turn("system", "\n\n".join(head + [turns[0].content]))
        else:
            turns.insert(0, Turn("system", "\n\n".join(head)))
    return turns


def is_trainable(turns: Sequence[Turn]) -> bool:
    """A conversation worth keeping: at least one user turn and one assistant turn that says or calls something."""
    return any(t.role == "user" for t in turns) and any(t.role == "assistant" and (t.content or t.tool_calls) for t in turns)


# ── tokens and mask ────────────────────────────────────────────────────────────────────────
def _tok(tok=None):
    if tok is None:
        from .tokenizer import get_tokenizer
        tok = get_tokenizer()
    return tok


def encode_conversations(convs: Sequence[Sequence[Turn]], tok=None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Batch form of ``encode_conversation``: one tokenizer call for every text piece of every conversation."""
    tok = _tok(tok)
    pieces: list[str] = []
    for turns in convs:
        for t in turns:
            if t.role not in ROLES:
                raise ValueError(f"role {t.role!r} is not one of {ROLES}")
            pieces.append(t.role + "\n")
            pieces.append(t.content or "")
            if t.role == "assistant":
                pieces.extend(t.tool_calls)
    pieces.append("\n")
    enc = tok.encode_batch(pieces) if len(pieces) > 8 else [tok.encode(p) for p in pieces]
    nl = enc[-1]
    out = []
    k = 0
    for turns in convs:
        ids: list[int] = [tok.segment]
        mask: list[int] = [0]
        for t in turns:
            head, body = enc[k], enc[k + 1]
            k += 2
            ids.append(tok.im_start)
            ids.extend(head)
            mask.extend([0] * (1 + len(head)))
            if t.role == "tool":
                ids.append(tok.tool_result)
                ids.extend(body)
                ids.append(tok.end_tool_result)
                ids.append(tok.im_end)
                mask.extend([0] * (len(body) + 3))
            else:
                flag = 1 if (t.role == "assistant" and t.scored) else 0
                ids.extend(body)
                mask.extend([flag] * len(body))
                if t.role == "assistant":
                    for _ in t.tool_calls:
                        call = enc[k]
                        k += 1
                        ids.append(tok.tool_call)
                        ids.extend(call)
                        ids.append(tok.end_tool_call)
                        mask.extend([flag] * (len(call) + 2))
                ids.append(tok.im_end)
                mask.append(flag)
            ids.extend(nl)
            mask.extend([0] * len(nl))
        ids.append(tok.eot)
        mask.append(0)
        out.append((np.asarray(ids, dtype=np.uint32), np.asarray(mask, dtype=np.uint8)))
    assert k == len(enc) - 1
    return out


def encode_conversation(turns: Sequence[Turn], tok=None) -> tuple[np.ndarray, np.ndarray]:
    """Turn list -> (ids uint32, mask uint8), both of the same length."""
    return encode_conversations([turns], tok)[0]


def decode_conversation(ids: Iterable[int], tok=None) -> list[Turn]:
    """Inverse of ``encode_conversation`` (the ``scored`` flag is not in the tokens and comes back True)."""
    tok = _tok(tok)
    ids = [int(i) for i in ids]
    assert ids and ids[0] == tok.segment and ids[-1] == tok.eot, "not a framed chat document"
    turns: list[Turn] = []
    i, n = 1, len(ids) - 1
    while i < n:
        assert ids[i] == tok.im_start, f"expected <|im_start|> at {i}"
        j = ids.index(tok.im_end, i)
        body = ids[i + 1:j]
        cut = next(p for p, x in enumerate(body) if "\n" in tok.decode([x]))        # the header is role + "\n"
        role = tok.decode(body[:cut + 1])[:-1]
        body = body[cut + 1:]
        if role == "tool":
            assert body[0] == tok.tool_result and body[-1] == tok.end_tool_result
            turns.append(Turn("tool", tok.decode(body[1:-1])))
        else:
            calls = []
            while tok.tool_call in body:
                a = body.index(tok.tool_call)
                b = body.index(tok.end_tool_call, a)
                calls.append(tok.decode(body[a + 1:b]))
                body = body[:a] + body[b + 1:]
            turns.append(Turn(role, tok.decode(body), calls))
        i = j + 1
        while i < n and ids[i] != tok.im_start:      # the newline after <|im_end|>
            i += 1
    return turns


# ── hashes ─────────────────────────────────────────────────────────────────────────────────
_WS = re.compile(r"\s+")
FIRST_USER_PREFIX = 400         # normalised characters of the first user turn that define a near-duplicate
FIRST_USER_MIN = 32             # a shorter first turn ("hi", "hello") identifies nothing: not used to exclude
NGRAM_N = 13                    # words per shingle (the 13-gram overlap rule)
_NGRAM_MULT = np.uint64(0x9E3779B97F4A7C15)


def norm_text(s: str) -> str:
    """Normalised text for hashing: NFKC, lower case, every character that is not a letter or a digit becomes a
    space, runs of spaces collapse. ``"Hello,   World!"`` and ``"hello world"`` are the same text."""
    s = unicodedata.normalize("NFKC", s or "").lower()
    return _WS.sub(" ", "".join(ch if ch.isalnum() else " " for ch in s)).strip()


def _h64(b: bytes) -> str:
    return hashlib.blake2b(b, digest_size=8).hexdigest()


def text_hash(s: str) -> str:
    return _h64(norm_text(s).encode("utf-8"))


def first_user_text(turns: Sequence[Turn]) -> str:
    for t in turns:
        if t.role == "user":
            return t.content
    return ""


def first_user_hash(turns: Sequence[Turn]) -> Optional[str]:
    """Hash of the first ``FIRST_USER_PREFIX`` normalised characters of the first user turn; None if that turn is
    shorter than ``FIRST_USER_MIN`` normalised characters (too short to identify a conversation)."""
    n = norm_text(first_user_text(turns))
    if len(n) < FIRST_USER_MIN:
        return None
    return _h64(n[:FIRST_USER_PREFIX].encode("utf-8"))


def conversation_hash(turns: Sequence[Turn]) -> str:
    """Hash of the whole conversation (roles and normalised texts, tool calls included)."""
    return _h64("\x1e".join(t.role + "\x1f" + norm_text(t.text()) for t in turns).encode("utf-8"))


_word_cache: dict[str, int] = {}


def ngram_hashes(text: str, n: int = NGRAM_N) -> np.ndarray:
    """Sorted unique uint64 hashes of every run of ``n`` consecutive normalised words of ``text``."""
    words = norm_text(text).split()
    if len(words) < n:
        return np.empty(0, dtype=np.uint64)
    if len(_word_cache) > 2_000_000:
        _word_cache.clear()
    w = np.empty(len(words), dtype=np.uint64)
    for i, x in enumerate(words):
        h = _word_cache.get(x)
        if h is None:
            h = int.from_bytes(hashlib.blake2b(x.encode("utf-8"), digest_size=8).digest(), "little")
            _word_cache[x] = h
        w[i] = h
    m = len(words) - n + 1
    acc = np.zeros(m, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n):
            acc = acc * _NGRAM_MULT + w[j:j + m]
    return np.unique(acc)


# ── the exclusion list ─────────────────────────────────────────────────────────────────────
class ExclusionList:
    """What the training side must never contain (``exclude.json``, written by ``soma_bptt.grow.target``).

    Keys of the JSON object (every one optional):
      ``conversation_hashes``  ``conversation_hash`` of every TARGET document.
      ``first_user_hashes``    ``first_user_hash`` of every TARGET document and of every benchmark task statement.
      ``source_ids``           {namespace: [ids]}: the publisher's own identifiers (WildChat ``conversation_hash``).
      ``user_hashes``          WildChat ``hashed_ip`` of every user with a conversation in TARGET.
      ``task_ids``             {benchmark: [task ids]}: every task of the benchmarks, used in TARGET or not.
      ``repos``                repositories whose code holds the reference solutions (SWE-bench Verified).
      ``canaries``             canary strings of the benchmarks; a document that holds one is dropped.
      ``ngrams``               {"n": 13, "min_hits": 2, "hashes": [uint64]}: shingles of the task statements and
                               reference solutions; a conversation with ``min_hits`` or more of them is dropped.
    """

    def __init__(self, d: Optional[dict] = None) -> None:
        d = d or {}
        self.raw_meta = {k: d.get(k) for k in ("version", "seed", "built") if k in d}
        self.conv = set(d.get("conversation_hashes", ()))
        self.first_user = set(d.get("first_user_hashes", ()))
        self.source_ids = {ns: set(v) for ns, v in (d.get("source_ids") or {}).items()}
        self.users = set(d.get("user_hashes", ()))
        self.task_ids = {ns: set(str(x) for x in v) for ns, v in (d.get("task_ids") or {}).items()}
        self.all_task_ids = set().union(*self.task_ids.values()) if self.task_ids else set()
        self.repos = {r.lower() for r in d.get("repos", ())}
        self.repo_names = {r.split("/")[-1] for r in self.repos}
        self.canaries = [c for c in d.get("canaries", ()) if c]
        ng = d.get("ngrams") or {}
        self.ngram_n = int(ng.get("n", NGRAM_N))
        self.ngram_min_hits = int(ng.get("min_hits", 2))
        self.ngrams = np.unique(np.asarray(ng.get("hashes", ()), dtype=np.uint64))
        self.stats: Counter = Counter()

    @classmethod
    def load(cls, path) -> "ExclusionList":
        return cls(json.loads(Path(path).read_text()))

    def __bool__(self) -> bool:
        return bool(self.conv or self.first_user or self.source_ids or self.users or self.task_ids or self.repos
                    or self.canaries or self.ngrams.size)

    # each check returns the reason (a short string) or None, and counts it in ``stats``
    def _hit(self, reason: Optional[str]) -> Optional[str]:
        self.stats[reason or "kept"] += 1
        return reason

    def repo_excluded(self, repo: Optional[str]) -> bool:
        """True for a listed repository and for any repository of the same name (a fork holds the same code)."""
        if not repo or not self.repos:
            return False
        r = repo.lower()
        return r in self.repos or r.split("/")[-1] in self.repo_names

    def check_text(self, text: str) -> Optional[str]:
        """Plain-text documents: only the canary strings (cheap; every data_v4 source applies it)."""
        for c in self.canaries:
            if c in text:
                return self._hit("canary")
        return self._hit(None)

    def ngram_hits(self, text: str) -> int:
        if not self.ngrams.size:
            return 0
        h = ngram_hashes(text, self.ngram_n)
        if not h.size:
            return 0
        pos = np.searchsorted(self.ngrams, h)
        pos[pos == self.ngrams.size] = 0
        return int((self.ngrams[pos] == h).sum())

    def check_chat(self, turns: Sequence[Turn], meta: Optional[dict] = None) -> Optional[str]:
        """A conversation of the target pool. ``meta`` may carry ``task_id``, ``user``, ``repo`` and
        ``source_id`` = (namespace, id)."""
        meta = meta or {}
        tid = meta.get("task_id")
        if tid is not None and str(tid) in self.all_task_ids:
            return self._hit("task_id")
        if meta.get("user") is not None and meta["user"] in self.users:
            return self._hit("user")
        sid = meta.get("source_id")
        if sid is not None and sid[1] in self.source_ids.get(sid[0], ()):
            return self._hit("source_id")
        if self.repo_excluded(meta.get("repo")):
            return self._hit("repo")
        if self.conv and conversation_hash(turns) in self.conv:
            return self._hit("conversation_hash")
        if self.first_user:
            fh = first_user_hash(turns)
            if fh is not None and fh in self.first_user:
                return self._hit("first_user")
        if self.canaries or self.ngrams.size:
            text = "\n".join(t.text() for t in turns)
            for c in self.canaries:
                if c in text:
                    return self._hit("canary")
            if self.ngrams.size and self.ngram_hits(text) >= self.ngram_min_hits:
                return self._hit("ngram")
        return self._hit(None)
