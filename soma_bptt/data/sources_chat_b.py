"""More chat, tool and agent text for the experts: the components of ``target_pool_b`` (François, 2026-11-16: "lets take all
the data we can get ... lets go find it").

The first pool (``sources_v4.target_pool_components``) is 13.75B tokens. These are open datasets it does not use, each read
without a token (none is gated; the licence on every card was read on 2026-11-16). Two lists:

  ``target_pool_b``          conversations whose tool results came from a real environment (a sandbox, a live MCP server,
                             a web search), plain chat, and human questions with human answers.
  ``target_pool_b_noexec``   kept APART: conversations whose tool results were written by a model playing the environment
                             (Nemotron-SFT-Agentic), and execution-free trajectories (SWE-Zero: the agent reads and edits a
                             real checkout but is forbidden to run anything). Whether the experts train on these is a
                             decision, not a default.
  ``agent_exec_free``        on its own: AlienKevin/SWE-ZERO-12M-trajectories, 12.3M rollouts (100 per pull request) of a
                             1.7B-parameter model. "Execution-free" on its card means: no container, no test, no build; the
                             shell commands of the agent (grep, find, cat, sed, git) DID run on a checkout of the
                             repository, so the tool results are real output. Built without the cap on rollouts.

Every component maps a row to ``ChatDocument`` s in the pool's own form (``chatfmt``): OpenAI-style tool calls become
``canonical_call`` s, tool outputs become tool turns, a tool list becomes the leading ``# Tools`` system text. A reasoning
trace that the dataset stores beside the answer is kept in the assistant turn inside ``<think>`` tags (``KEEP_REASONING``).

``meta`` of a document, read by ``build_chat_b``:
  ``component``  the component's name          ``kind``  chat | tool | coding_agent | terminal_agent | qa
  ``task_id``    the publisher's task id, when there is one (checked against the benchmark task ids, and one of the two keys of
                 the cap on rollouts per task)
  ``repo``       owner/name of the repository the task is about: from a column, from the task id, or read off the first user
                 turn (``repo_from_text``); a repository of the benchmark (SWE-bench Verified) drops the conversation.

Files are parquet or JSON lines (three NVIDIA sets ship ``.jsonl`` only and the hub's parquet conversion failed for them).
"""
from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence

from .chatfmt import Turn, _content_text, normalize
from .sources import Document
from .sources_v4 import ChatDocument, repo_of_instance

KEEP_REASONING = True          # reasoning_content -> "<think>\n...\n</think>\n\n" before the assistant's text
KINDS = ("chat", "tool", "coding_agent", "terminal_agent", "qa", "reasoning", "math")
NOEXEC = "target_pool_b_noexec"
MAIN = "target_pool_b"
EXECFREE = "agent_exec_free"   # the 112B-token SWE-ZERO 12M set, in a directory of its own (François, 2026-11-16: "Yes, add them")
REASON = "target_pool_c"       # batch 2: model-written questions with reasoning traces, general topics, science and code
MATH = "target_pool_math"      # batch 2: model-written solutions of mathematics problems


@dataclass
class ComponentB:
    name: str
    repo: str
    include: str                                   # regex over the repository's file paths (parquet or jsonl)
    mapper: Callable[[dict, dict], Iterable[Document]]
    kind: str
    licence: str                                   # as read on the card on 2026-11-16
    columns: Optional[tuple] = None                # parquet columns to read (None = all)
    revision: Optional[str] = None
    written_by: str = ""
    note: str = ""
    whole_files: bool = False                      # a file is one unit of the build (the mapper needs every row of a file in order)
    finish: Optional[Callable[[dict], Iterable[Document]]] = None      # called when a unit's rows are through: documents held back


# ── small helpers ──────────────────────────────────────────────────────────────────────────
def think(content: Any, reasoning: Any) -> str:
    """The assistant's text with its reasoning trace in front, in ``<think>`` tags."""
    c = content if isinstance(content, str) else ""
    r = reasoning.strip() if isinstance(reasoning, str) else ""
    if not r or not KEEP_REASONING:
        return c
    return f"<think>\n{r}\n</think>\n\n{c}" if c.strip() else f"<think>\n{r}\n</think>"


def with_reasoning(msgs: Sequence[dict]) -> list[dict]:
    """Messages with ``reasoning_content`` folded into the assistant's content (the other keys are kept)."""
    out = []
    for m in msgs:
        if isinstance(m, dict) and m.get("reasoning_content") and str(m.get("role", m.get("from", ""))).lower() in ("assistant", "gpt", "ai"):
            m = dict(m)
            m["content"] = think(_content_text(m.get("content")), m["reasoning_content"])
        out.append(m)
    return out


def merge_assistant(turns: Sequence[Turn]) -> list[Turn]:
    """Consecutive assistant turns as one turn (several datasets store the text, the reasoning and each call of ONE step
    as separate messages). Not merged: text that follows a call, since a turn is its text and then its calls."""
    out: list[Turn] = []
    for t in turns:
        p = out[-1] if out else None
        if p is not None and p.role == "assistant" and t.role == "assistant" and p.scored == t.scored and not (p.tool_calls and t.content):
            out[-1] = Turn("assistant", "\n\n".join(x for x in (p.content, t.content) if x), list(p.tool_calls) + list(t.tool_calls), p.scored)
        else:
            out.append(t)
    return out


_WORKSPACE_REPO = re.compile(r"/workspace/([A-Za-z0-9][\w.\-]*?)__([\w.\-]+?)__[\w.\-]+")
_GITHUB_REPO = re.compile(r"github\.com/([A-Za-z0-9][\w.\-]*)/([\w.\-]+?)(?:\.git|/|\s|$)")


def repo_from_text(text: str) -> Optional[str]:
    """owner/name of the repository an agent task is about, read off its statement: the OpenHands upload path
    ``/workspace/<owner>__<name>__<version>``, else a github.com link in the first 2,000 characters."""
    head = (text or "")[:2000]
    m = _WORKSPACE_REPO.search(head)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    m = _GITHUB_REPO.search(head)
    return f"{m.group(1)}/{m.group(2)}" if m else None


_TOOL_ROLES = ("tool", "function", "observation", "tool_response", "function_response", "ipython", "environment")


def _part_text(p: Any) -> str:
    """The text of one content part of a tool message: a plain ``text`` part, or a ``tool-result`` part whose result sits
    under ``output`` (OpenCode: ``{"type": "tool-result", "output": {"type": "text", "value": ...}}``), ``content`` or
    ``result``. A result that is not a string is written as JSON."""
    if isinstance(p, str):
        return p
    if not isinstance(p, dict):
        return ""
    if isinstance(p.get("text"), str):
        return p["text"]
    for k in ("output", "content", "result"):
        o = p.get(k)
        if o is None:
            continue
        if isinstance(o, dict):
            o = o.get("value", o.get("text", o))
        return o if isinstance(o, str) else json.dumps(o, ensure_ascii=False)
    return ""


def tool_results_as_text(msgs: Sequence[dict]) -> list[dict]:
    """Tool messages whose content is a list (or a mapping) of parts get their parts' text as content. Without this the
    normaliser, which only knows ``text`` parts, sees an empty tool message and drops it: the conversation would keep its
    calls and lose every result (found on 2026-11-16 in a built pool: OpenCode sessions with ten calls and no result)."""
    out = []
    for m in msgs:
        if isinstance(m, dict) and str(m.get("role", m.get("from", ""))).lower() in _TOOL_ROLES:
            c = m.get("content", m.get("value"))
            if isinstance(c, dict):
                c = [c]
            if isinstance(c, (list, tuple)):
                m = dict(m)
                m.pop("value", None)
                c = m["content"] = "\n".join(t for t in (_part_text(p) for p in c) if t)
            if c is None or (isinstance(c, str) and not c):       # a tool that returned nothing keeps its turn
                m = dict(m)
                m.pop("value", None)
                m["content"] = "\n"
        out.append(m)
    return out


def chat_b(msgs: Any, component: str, kind: str, meta: Optional[dict] = None, system: Optional[str] = None, tools: Any = None,
           find_repo: bool = False) -> Iterator[ChatDocument]:
    """One conversation in the pool's form, or nothing when the row cannot be read (the caller counts it)."""
    assert kind in KINDS, kind
    try:
        turns = merge_assistant(normalize(with_reasoning(tool_results_as_text(msgs or [])), system=system, tools=tools))
    except (ValueError, TypeError, KeyError, AttributeError):
        return
    if not turns:
        return
    m = {"component": component, "kind": kind}
    m.update({k: v for k, v in (meta or {}).items() if v is not None})
    if m.get("task_id") is not None:
        m["task_id"] = str(m["task_id"])
    if find_repo and not m.get("repo"):
        r = repo_from_text(next((t.content for t in turns if t.role == "user"), ""))
        if r:
            m["repo"] = r
    yield ChatDocument(turns=turns, meta=m)


def _json(v: Any) -> Any:
    if isinstance(v, str):
        try:
            return json.loads(v)
        except ValueError:
            return None
    return v


# ── HTML of a Stack Exchange post -> markdown-like text ────────────────────────────────────────
class _Post(HTMLParser):
    """Paragraphs, code blocks (fenced), inline code, lists, quotes, headings, links (text and address), emphasis. Unknown
    tags are dropped, their text is kept."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.pre = 0
        self.lists: list[list] = []
        self.href: list[Optional[str]] = []
        self.quote = 0

    def _nl(self, n: int = 1) -> None:
        tail = "".join(self.out[-3:])
        have = len(tail) - len(tail.rstrip("\n"))
        if self.out and have < n:
            self.out.append("\n" * (n - have))

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "pre":
            self._nl(2)
            self.out.append("```\n")
            self.pre += 1
        elif tag == "code" and not self.pre:
            self.out.append("`")
        elif tag in ("p", "div"):
            self._nl(2)
        elif tag == "br":
            self.out.append("\n")
        elif tag in ("ul", "ol"):
            self._nl(2 if not self.lists else 1)
            self.lists.append([tag, 0])
        elif tag == "li":
            self._nl(1)
            if self.lists and self.lists[-1][0] == "ol":
                self.lists[-1][1] += 1
                self.out.append("  " * (len(self.lists) - 1) + f"{self.lists[-1][1]}. ")
            else:
                self.out.append("  " * max(0, len(self.lists) - 1) + "- ")
        elif tag == "blockquote":
            self._nl(2)
            self.quote += 1
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._nl(2)
            self.out.append("#" * int(tag[1]) + " ")
        elif tag in ("strong", "b") and not self.pre:
            self.out.append("**")
        elif tag in ("em", "i") and not self.pre:
            self.out.append("*")
        elif tag == "a":
            self.href.append(a.get("href"))
        elif tag == "img":
            self.out.append(f"[image: {a.get('alt') or ''}]")
        elif tag == "hr":
            self._nl(2)
            self.out.append("---")
            self._nl(2)

    def handle_endtag(self, tag):
        if tag == "pre" and self.pre:
            self.pre -= 1
            if not "".join(self.out[-1:]).endswith("\n"):
                self.out.append("\n")
            self.out.append("```")
            self._nl(2)
        elif tag == "code" and not self.pre:
            self.out.append("`")
        elif tag in ("p", "div"):
            self._nl(2)
        elif tag in ("ul", "ol") and self.lists:
            self.lists.pop()
            self._nl(2 if not self.lists else 1)
        elif tag == "blockquote" and self.quote:
            self.quote -= 1
            self._nl(2)
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._nl(2)
        elif tag in ("strong", "b") and not self.pre:
            self.out.append("**")
        elif tag in ("em", "i") and not self.pre:
            self.out.append("*")
        elif tag == "a" and self.href:
            h = self.href.pop()
            last = self.out[-1] if self.out else ""
            if h and h.startswith("http") and h not in last:
                self.out.append(f" ({h})")

    def handle_data(self, data):
        if self.pre:
            self.out.append(data)
            return
        data = re.sub(r"\s+", " ", data)
        if self.out and self.out[-1].endswith("\n"):
            data = data.lstrip(" ")
        if data:
            self.out.append(data)

    def text(self) -> str:
        s = "".join(self.out)
        if self.quote:                                    # an unclosed quote: nothing to mark
            pass
        s = re.sub(r"[ \t]+\n", "\n", s)
        return re.sub(r"\n{3,}", "\n\n", s).strip()


def html_to_text(s: str) -> str:
    """A Stack Exchange post body as plain text with markdown marks (code fenced, lists, headings, links with their address)."""
    if not isinstance(s, str) or not s:
        return ""
    if "<" not in s:
        return html.unescape(s).strip()
    p = _Post()
    try:
        p.feed(s)
        p.close()
    except Exception:                                     # a malformed post: tags stripped, entities resolved
        return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()
    return p.text()


# ── mappers ────────────────────────────────────────────────────────────────────────────────
def _openai(component: str, kind: str, key: str = "messages", task_col: Optional[str] = None, repo_col: Optional[str] = None,
            tools_col: Optional[str] = "tools", find_repo: bool = False, json_string: bool = False, task_prefix: str = "",
            text_protocol: bool = False):
    """Rows of OpenAI-style messages (role / content / tool_calls / reasoning_content), the tool list in a column.
    ``text_protocol``: a row without any tool call or tool message is read as mini-swe-agent's text protocol
    (``mini_swe_text_turns``): a dataset that mixes agent harnesses stores those runs as plain user and assistant text."""
    def m(row: dict, state: dict) -> Iterator[Document]:
        msgs = _json(row.get(key)) if json_string else row.get(key)
        if text_protocol and isinstance(msgs, (list, tuple)) and not any(
                isinstance(x, dict) and (x.get("tool_calls") or x.get("function_call") or x.get("role") in ("tool", "function")) for x in msgs):
            msgs = [dict(x, **y) for x, y in zip(msgs, mini_swe_text_turns(msgs))] if all(isinstance(x, dict) for x in msgs) else msgs
        tools = row.get(tools_col) if tools_col else None
        tools = tools if isinstance(tools, (list, tuple, str)) and len(tools) else None
        meta = {}
        if task_col and row.get(task_col) is not None:
            meta["task_id"] = task_prefix + str(row[task_col])
            meta["repo"] = repo_of_instance(str(row[task_col]))
        if repo_col and isinstance(row.get(repo_col), str) and "/" in row[repo_col]:
            meta["repo"] = row[repo_col]
        yield from chat_b(msgs, component, kind, meta, tools=tools, find_repo=find_repo)
    return m


_TOOL_TEMPLATE = re.compile(r"^\s*(<\|im_system\|>tool_declare|# Tools\s)|<tools>", re.S)


def _toucan(component: str):
    """Agent-Ark/Toucan-1.5M: ``messages`` is a JSON string in the generating model's own template. The system message
    only declares the tools (Kimi's ``<|im_system|>tool_declare``, the Hermes ``<tools>`` block): it is replaced by the pool's
    ``# Tools`` text built from ``available_tools``. Calls are ``function_call`` messages, results have the role ``function``."""
    def m(row: dict, state: dict) -> Iterator[Document]:
        msgs = _json(row.get("messages"))
        if not isinstance(msgs, list):
            return
        msgs = [x for x in msgs if not (isinstance(x, dict) and x.get("role") == "system" and _TOOL_TEMPLATE.search(str(x.get("content") or "")))]
        tools = row.get("available_tools") or row.get("tools")
        yield from chat_b(msgs, component, "tool", {"subset": row.get("subset_name") or row.get("subset")}, tools=tools if tools else None)
    return m


def _agenttrove(row: dict, state: dict) -> Iterator[Document]:
    """open-thoughts/AgentTrove: terminus-2 conversations (the form of the Nemotron Terminal Corpus, which the first pool
    holds as it is: the assistant answers in JSON with its keystrokes, the terminal's output comes back as a user turn).
    The task is ``task`` or the trial name without its random suffix; the same task may have up to 64 episodes."""
    task = row.get("task")
    if not task and isinstance(row.get("trial_name"), str):
        task = row["trial_name"].rsplit("__", 1)[0]
    src = row.get("original_source") or ""
    meta = {"task_id": f"agenttrove:{src}:{task}" if task else None, "teacher": row.get("original_teacher"), "task_source": src,
            "repo": repo_of_instance(str(task)) if task else None}
    yield from chat_b(row.get("conversations"), "agenttrove", "terminal_agent", meta, find_repo=True)


_BASH_BLOCK = re.compile(r"```bash[ \t]*\n(.*?)\n?```", re.S)
_OBSERVATION = "Observation: "


def mini_swe_text_turns(msgs: Sequence[dict]) -> list[dict]:
    """mini-swe-agent's text protocol -> tool calls. An assistant message with exactly one ```` ```bash ```` block and no text
    after it becomes its text plus one ``bash`` call; the user message that follows with ``<returncode>`` is the tool's
    result. Anything else is left as it is. (TARGET part B holds mini-SWE-agent runs as bash tool calls.)"""
    out, called = [], False
    for m in msgs:
        role, c = m.get("role"), m.get("content")
        c = c if isinstance(c, str) else ""
        if role == "assistant":
            blocks = list(_BASH_BLOCK.finditer(c))
            if len(blocks) == 1 and not c[blocks[0].end():].strip() and blocks[0].group(1).strip():
                out.append({"role": "assistant", "content": c[:blocks[0].start()].rstrip(),
                            "tool_calls": [{"function": {"name": "bash", "arguments": {"command": blocks[0].group(1).strip("\n")}}}]})
                called = True
                continue
            called = False
            out.append({"role": "assistant", "content": c})
        elif role == "user" and called and c.lstrip().startswith("<returncode>"):
            out.append({"role": "tool", "content": c})
            called = False
        elif role == "user" and called and c.startswith(_OBSERVATION):       # SWE-ZERO's harness: "Observation: <output>"
            out.append({"role": "tool", "content": c[len(_OBSERVATION):] or "\n"})     # a command that printed nothing keeps its turn
            called = False
        else:
            called = False
            out.append({"role": role, "content": c})
    return out


def _mini_coder(row: dict, state: dict) -> Iterator[Document]:
    msgs = row.get("messages")
    if not isinstance(msgs, (list, tuple)):
        return
    iid = row.get("instance_id")
    yield from chat_b(mini_swe_text_turns(msgs), "mini_coder", "coding_agent",
                      {"task_id": iid, "repo": repo_of_instance(str(iid)) if iid else None, "verified": row.get("verified")})


def _swe_zero_12m(row: dict, state: dict) -> Iterator[Document]:
    """AlienKevin/SWE-ZERO-12M-trajectories: mini-swe-agent v1 text protocol, 100 rollouts per pull request."""
    msgs = row.get("messages")
    if not isinstance(msgs, (list, tuple)):
        return
    iid = row.get("instance_id")
    repo = row.get("repo") if isinstance(row.get("repo"), str) and "/" in row["repo"] else (repo_of_instance(str(iid)) if iid else None)
    yield from chat_b(mini_swe_text_turns(msgs), "swe_zero_12m", "coding_agent", {"task_id": iid, "repo": repo, "exit_status": row.get("exit_status")})


def _arena(languages: Sequence[str] = ("en",)):
    """lmarena-ai/arena-human-preference-140k: one row is a vote between two models on one conversation. Both sides are
    kept as two conversations (the same user turns, two assistants). Rows with an image are skipped."""
    langs = set(languages or ())

    def side(conv) -> Optional[list]:
        if not isinstance(conv, (list, tuple)) or not conv:
            return None
        for msg in conv:
            c = msg.get("content") if isinstance(msg, dict) else None
            for p in (c if isinstance(c, (list, tuple)) else []):
                if isinstance(p, dict) and (p.get("image") or (p.get("type") not in (None, "text"))):
                    return None
        return list(conv)

    def m(row: dict, state: dict) -> Iterator[Document]:
        if langs and row.get("language") not in langs:
            state["src"].stats["arena_other_language"] += 1
            return
        for s, model in (("conversation_a", row.get("model_a")), ("conversation_b", row.get("model_b"))):
            conv = side(row.get(s))
            if conv is None:
                state["src"].stats["arena_skipped_side"] += 1
                continue
            yield from chat_b(conv, "arena", "chat", {"model": model, "source_id": ("arena", f"{row.get('id')}:{s[-1]}")})
    return m


_META_SITE = re.compile(r"^https?://(?:[\w\-]+\.)?meta\.|^https?://meta\.")


def _stack_exchange(min_score: int = 1, min_chars: int = 40):
    """HuggingFaceH4/stack-exchange-preferences: a question with its answers (people wrote both). One conversation per
    question: the question as the user turn, the best answer (accepted first, then the highest score) as the assistant's.
    ``pm_score`` is log2(1 + upvotes) rounded, plus 1 when accepted: answers under ``min_score`` are not used. The meta
    sites (questions about the site itself) are skipped.

    THE DATASET HAS WRONG PAIRS. In every site's files, runs of consecutive questions carry one and the same list of
    answers (seen 2026-11-16 in rows read at nine offsets: 6 to 25 of every 60 rows). The answers belong to at most one
    question of a run, sometimes the first, sometimes none of them (the true question is not in the dataset), and nothing in
    the row says which. So a question is used only when NO other row of its file carries the same set of answer ids: the
    rows are held back until the file ends (``finish``), and the component is built file by file (``whole_files``).
    In the rows read, every question whose answers were its own alone had answers that fit it."""
    def build(row: dict, st, md) -> Optional[Document]:
        answers = [a for a in (row.get("answers") or []) if isinstance(a, dict) and isinstance(a.get("text"), str)]
        answers = [a for a in answers if (a.get("pm_score") or 0) >= min_score]
        if not answers:
            st["stackexchange_no_good_answer"] += 1
            return None
        best = max(answers, key=lambda a: (bool(a.get("selected")), a.get("pm_score") or 0, -(a.get("answer_id") or 0)))
        q, a = html_to_text(row.get("question") or ""), html_to_text(best["text"])
        if len(q) < min_chars or len(a) < min_chars:
            st["stackexchange_too_short"] += 1
            return None
        site = re.sub(r"^https?://", "", md[1]) if len(md) > 1 and isinstance(md[1], str) else None
        return next(chat_b([{"role": "user", "content": q}, {"role": "assistant", "content": a}], "stack_exchange", "qa",
                           {"source_id": ("stackexchange", f"{site}/{row.get('qid')}"), "site": site}), None)

    def m(row: dict, state: dict) -> Iterator[Document]:
        st = state["src"].stats
        md = row.get("metadata") or []
        url = md[0] if md else ""
        if isinstance(url, str) and _META_SITE.search(url):
            st["stackexchange_meta_site"] += 1
            return iter(())
        ids = tuple(sorted(str(a.get("answer_id")) for a in (row.get("answers") or []) if isinstance(a, dict)))
        if not ids:
            st["stackexchange_no_good_answer"] += 1
            return iter(())
        # answer-id set -> the document of the only row that carries it so far; False: that row gave no document; None: shared
        sets = state.setdefault("stackexchange_sets", {})
        if ids in sets:
            st["stackexchange_shared_answers"] += 1 if sets[ids] is None else 2          # this row, and the first one once
            sets[ids] = None
        else:
            sets[ids] = build(row, st, md) or False
        return iter(())

    def finish(state: dict) -> Iterator[Document]:
        for d in state.pop("stackexchange_sets", {}).values():
            if d:
                yield d
    return m, finish


_SE = _stack_exchange()


def _opencode(row: dict, state: dict) -> Iterator[Document]:
    """nvidia/Nemotron-SFT-OpenCode-v1: OpenCode CLI sessions. The tool definitions (10 to 35 thousand characters, the same
    in every row of a subset) are NOT written out: the system prompt already describes the tools, and it is itself 12 to 30
    thousand characters of every row."""
    yield from chat_b(row.get("messages"), "nemotron_opencode", "coding_agent", {"subset": row.get("hf_split"), "source_id": ("opencode", row.get("uuid"))})


# ── the two lists ──────────────────────────────────────────────────────────────────────────
def target_pool_b_components(languages: Sequence[str] = ("en",)) -> list[ComponentB]:
    return [
        ComponentB("toucan_kimi", "Agent-Ark/Toucan-1.5M", r"^Kimi-K2/.*\.parquet$", _toucan("toucan_kimi"), "tool", "apache-2.0",
                   columns=("messages", "available_tools", "subset_name"), written_by="Kimi-K2 on live MCP servers",
                   note="real tool executions on 495 MCP servers (card); the SFT config is a subset of the three and is not read"),
        ComponentB("toucan_oss", "Agent-Ark/Toucan-1.5M", r"^OSS/.*\.parquet$", _toucan("toucan_oss"), "tool", "apache-2.0",
                   columns=("messages", "available_tools", "subset_name"), written_by="GPT-OSS-120B on live MCP servers"),
        ComponentB("toucan_qwen3", "Agent-Ark/Toucan-1.5M", r"^Qwen3/.*\.parquet$", _toucan("toucan_qwen3"), "tool", "apache-2.0",
                   columns=("messages", "available_tools", "subset_name"), written_by="Qwen3-32B on live MCP servers"),
        ComponentB("agenttrove", "open-thoughts/AgentTrove", r"^data/.*\.parquet$", _agenttrove, "terminal_agent", "apache-2.0",
                   columns=("conversations", "task", "trial_name", "original_source", "original_teacher"),
                   written_by="GLM-4.6/4.7, GPT-5 nano/mini, Kimi K2, MiniMax M2, Qwen3 in Harbor sandboxes",
                   note="terminus-2 traces from 219 source datasets, failed runs included; up to 64 episodes per task (the rollout cap applies)"),
        ComponentB("nemotron_swe_v3", "nvidia/Nemotron-SFT-SWE-v3", r"^data/.*\.parquet$",
                   _openai("nemotron_swe_v3", "coding_agent", tools_col=None, find_repo=True, text_protocol=True), "coding_agent",
                   "cc-by-4.0 (additional: apache-2.0, mit, bsd-3-clause, bsd-2-clause)", columns=("messages", "uuid"),
                   written_by="not stated per row; OpenHands, SWE-agent and mini-SWE-agent harnesses",
                   note="no task id column: the repository is read off the task statement"),
        ComponentB("nemotron_opencode", "nvidia/Nemotron-SFT-OpenCode-v1", r"^[a-z_]+/data\.jsonl$", _opencode, "coding_agent", "cc-by-4.0",
                   written_by="Qwen3-Coder-480B in the OpenCode CLI; questions by GPT-OSS-120B",
                   note="the card does not say in so many words that the tools ran in a sandbox (it speaks of rollouts)"),
        ComponentB("mini_coder", "ricdomolm/mini-coder-trajs-400k", r"^data/.*\.parquet$", _mini_coder, "coding_agent", "mit",
                   columns=("messages", "instance_id", "verified"), written_by="Qwen3-Coder-30B with mini-swe-agent on SWE-smith tasks",
                   note="the text protocol (one bash block per answer) is rewritten as bash tool calls"),
        ComponentB("swe_rebench_openhands", "nebius/SWE-rebench-openhands-trajectories", r"\.parquet$",
                   _openai("swe_rebench_openhands", "coding_agent", key="trajectory", task_col="instance_id", repo_col="repo"), "coding_agent", "cc-by-4.0",
                   columns=("trajectory", "tools", "instance_id", "repo", "resolved"), written_by="Qwen3-Coder-480B with OpenHands",
                   note="resolved and unresolved trajectories"),
        ComponentB("nemotron_agentic_v2_search", "nvidia/Nemotron-SFT-Agentic-v2", r"^data/search\.jsonl$",
                   _openai("nemotron_agentic_v2_search", "tool"), "tool", "cc-by-4.0 (additional: apache-2.0, mit)",
                   written_by="a model with a web-search tool", note="5,968 web-search trajectories; the search results are real"),
        ComponentB("stack_exchange", "HuggingFaceH4/stack-exchange-preferences", r"^data/.*\.parquet$", _SE[0], "qa", "cc-by-sa-4.0",
                   columns=("qid", "question", "answers", "metadata"), written_by="people (Stack Exchange data dump)", whole_files=True, finish=_SE[1],
                   note="share-alike licence; one conversation per question with its best answer; meta sites skipped; questions whose "
                        "answer list is also on another question of the file dropped (a fault of the dataset: answers on the wrong question)"),
        ComponentB("orca_agentinstruct", "microsoft/orca-agentinstruct-1M-v1", r"^data/.*\.parquet$",
                   _openai("orca_agentinstruct", "chat", tools_col=None, json_string=True), "chat", "cdla-permissive-2.0",
                   columns=("messages",), written_by="models (AgentInstruct flows), prompts and answers"),
        ComponentB("arena", "lmarena-ai/arena-human-preference-140k", r"^data/.*\.parquet$", _arena(languages), "chat",
                   "cc-by-4.0 for the user prompts; the model outputs are under their providers' terms (card)",
                   columns=("id", "model_a", "model_b", "conversation_a", "conversation_b", "language"),
                   written_by="real users; answers by the arena's models", note="English rows only, both sides of every vote"),
    ]


def target_pool_b_noexec_components() -> list[ComponentB]:
    return [
        ComponentB("nemotron_agentic_v4_tool_calling", "nvidia/Nemotron-SFT-Agentic-v4", r"^data/tool_calling\.jsonl$",
                   _openai("nemotron_agentic_v4_tool_calling", "tool"), "tool", "openmdw-1.1", written_by="Qwen3.5-397B and GLM-5.2",
                   note="tool results written by a model; replaces the tool_calling split of v2, which is not read"),
        ComponentB("nemotron_agentic_v4_knowledge_agent", "nvidia/Nemotron-SFT-Agentic-v4", r"^data/knowledge_agent\.jsonl$",
                   _openai("nemotron_agentic_v4_knowledge_agent", "tool"), "tool", "openmdw-1.1", written_by="Qwen3.5-397B and GLM-5.2",
                   note="tool results and policy documents written by a model"),
        ComponentB("nemotron_agentic_v2_customer_service", "nvidia/Nemotron-SFT-Agentic-v2", r"^data/interactive_agent\.jsonl$",
                   _openai("nemotron_agentic_v2_customer_service", "tool"), "tool", "cc-by-4.0 (additional: apache-2.0, mit)",
                   written_by="DeepSeek-V3.2 and GLM-4.6", note="user, agent and tool environment all simulated (card)"),
        ComponentB("swe_zero_openhands", "nvidia/SWE-Zero-openhands-trajectories", r"^data/.*\.parquet$",
                   _openai("swe_zero_openhands", "coding_agent", key="trajectory", task_col="instance_id", repo_col="repo", tools_col=None),
                   "coding_agent", "cc-by-4.0 (repositories: mit, apache-2.0, bsd-2-clause, bsd-3-clause)",
                   columns=("trajectory", "instance_id", "repo", "dataset"), written_by="Qwen3-Coder-480B with OpenHands",
                   note="execution-free: the agent reads and edits a real checkout and is told not to run tests or any code"),
    ]


def agent_exec_free_components() -> list[ComponentB]:
    return [
        ComponentB("swe_zero_12m", "AlienKevin/SWE-ZERO-12M-trajectories", r"^data/.*\.parquet$", _swe_zero_12m, "coding_agent", "apache-2.0",
                   columns=("messages", "instance_id", "repo", "exit_status"), written_by="mini-coder-1.7b (1.7B parameters) with mini-swe-agent v1",
                   note="12,290,800 rollouts of 122,908 pull requests (nebius/SWE-rebench-V2-PRs), at most 15 turns each; no container, test or "
                        "build was run, the agent's shell commands ran on a checkout; no rollout cap (François asked for the tokens)"),
    ]


# ── batch 2: reasoning traces and mathematics (all written by models) ──────────────────────────
def _prompt_response(component: str, kind: str, q: str = "prompt", a: str = "response"):
    """A question column and an answer column (the answer already holds its ``<think>`` block)."""
    def m(row: dict, state: dict) -> Iterator[Document]:
        p, r = row.get(q), row.get(a)
        if not isinstance(p, str) or not isinstance(r, str) or not p.strip() or r.strip().lower() in ("", "n/a"):
            return
        yield from chat_b([{"role": "user", "content": p}, {"role": "assistant", "content": r}], component, kind)
    return m


def _synth(languages: Sequence[str] = ("en",)):
    """PleIAs/SYNTH: a query, a reasoning trace and an answer, amplified from Wikipedia articles. The exercise ``rag`` gives
    its sources in ``constraints``: they go in front of the query. Other languages than ``languages`` are skipped."""
    langs = set(languages or ())

    def m(row: dict, state: dict) -> Iterator[Document]:
        if langs and row.get("language") not in langs:
            state["src"].stats["synth_other_language"] += 1
            return
        q, a = row.get("query"), row.get("synthetic_answer")
        if not isinstance(q, str) or not isinstance(a, str) or not q.strip() or not a.strip():
            return
        ctx = row.get("constraints")
        if row.get("exercise") == "rag" and isinstance(ctx, str) and ctx.strip():
            q = ctx.strip() + "\n\n" + q
        yield from chat_b([{"role": "user", "content": q}, {"role": "assistant", "content": think(a, row.get("synthetic_reasoning"))}], "synth_en", "reasoning",
                          {"exercise": row.get("exercise"), "source_id": ("synth", row.get("synth_id"))})
    return m


def _nemotron_pt(component: str, kind: str):
    """nvidia/Nemotron-Post-Training-Dataset-v1: rows whose prompt was withheld (the user turn is empty or "-": prompts of
    datasets NVIDIA could not redistribute) are skipped; an answer without its question teaches nothing."""
    def m(row: dict, state: dict) -> Iterator[Document]:
        msgs = row.get("messages")
        if not isinstance(msgs, (list, tuple)):
            return
        fu = next((x.get("content") for x in msgs if isinstance(x, dict) and x.get("role") == "user"), None)
        if not isinstance(fu, str) or fu.strip() in ("", "-"):
            state["src"].stats["nemotron_pt_prompt_withheld"] += 1
            return
        yield from chat_b(msgs, component, kind, {"generator": row.get("generator")})
    return m


def target_pool_c_components(languages: Sequence[str] = ("en",)) -> list[ComponentB]:
    npt = "nvidia/Nemotron-Post-Training-Dataset-v1"
    return [
        ComponentB("glaive_reasoning", "glaiveai/reasoning-v1-20m", r"^data/.*\.parquet$", _prompt_response("glaive_reasoning", "reasoning"), "reasoning",
                   "apache-2.0", columns=("prompt", "response"), written_by="DeepSeek-R1-Distill-Llama-70B, questions and answers",
                   note="22.2M general questions with a reasoning trace; the card says the answers were not verified"),
        ComponentB("openthoughts3", "open-thoughts/OpenThoughts3-1.2M", r"^data/.*\.parquet$",
                   _openai("openthoughts3", "reasoning", key="conversations", tools_col=None), "reasoning", "apache-2.0", columns=("conversations", "domain"),
                   written_by="QwQ-32B", note="850k mathematics, 250k code and 100k science questions; several answers per question (the rollout cap applies)"),
        ComponentB("synth_en", "PleIAs/SYNTH", r"^synth_\d+\.parquet$", _synth(languages), "reasoning", "cc-by-4.0",
                   columns=("synth_id", "language", "exercise", "query", "constraints", "synthetic_reasoning", "synthetic_answer"),
                   written_by="Qwen3-8B and DeepSeek-Prover fine-tunes, seeded with 58,698 Wikipedia articles", note="English rows only"),
        ComponentB("nemotron_pt_stem", npt, r"^data/stem-.*\.parquet$", _nemotron_pt("nemotron_pt_stem", "reasoning"), "reasoning", "cc-by-4.0",
                   columns=("messages", "generator"), written_by="DeepSeek-R1-0528 and Qwen3-235B"),
        ComponentB("nemotron_pt_code", npt, r"^data/code-.*\.parquet$", _nemotron_pt("nemotron_pt_code", "reasoning"), "reasoning", "cc-by-4.0",
                   columns=("messages", "generator"), written_by="DeepSeek-R1-0528 and Qwen3-235B", note="rows whose prompt was withheld are skipped"),
    ]


def target_pool_math_components() -> list[ComponentB]:
    om = "nvidia/OpenMathReasoning"
    return [
        ComponentB("nemotron_pt_math", "nvidia/Nemotron-Post-Training-Dataset-v1", r"^data/math-.*\.parquet$", _nemotron_pt("nemotron_pt_math", "math"), "math",
                   "cc-by-4.0", columns=("messages", "generator"), written_by="DeepSeek-R1-0528 and Qwen3-235B"),
        ComponentB("nemotron_math_v2", "nvidia/Nemotron-Math-v2", r"^data/(high_part\d+|medium|low)\.parquet$", _openai("nemotron_math_v2", "math"), "math",
                   "cc-by-4.0, cc-by-sa-4.0", columns=("messages", "tools"), written_by="gpt-oss-120b, with and without a Python tool",
                   note="7M solutions of 347k problems (about 20 per problem: the rollout cap applies); the Python tool's results come from real execution"),
        ComponentB("openmath_cot", om, r"^data/cot-.*\.parquet$", _prompt_response("openmath_cot", "math", "problem", "generated_solution"), "math", "cc-by-4.0",
                   columns=("problem", "generated_solution"), written_by="DeepSeek-R1 and QwQ-32B"),
        ComponentB("openmath_tir", om, r"^data/tir-.*\.parquet$", _prompt_response("openmath_tir", "math", "problem", "generated_solution"), "math", "cc-by-4.0",
                   columns=("problem", "generated_solution"), written_by="DeepSeek-R1 and QwQ-32B", note="tool-integrated reasoning, the code and its output inside the answer text"),
        ComponentB("openmath_genselect", om, r"^data/genselect-.*\.parquet$", _prompt_response("openmath_genselect", "math", "problem", "generated_solution"), "math",
                   "cc-by-4.0", columns=("problem", "generated_solution"), written_by="QwQ-32B", note="choosing the best of several candidate solutions"),
    ]


SOURCES_B = {MAIN: target_pool_b_components, NOEXEC: target_pool_b_noexec_components, EXECFREE: agent_exec_free_components,
             REASON: target_pool_c_components, MATH: target_pool_math_components}
ORDER = (MAIN, NOEXEC, EXECFREE, REASON, MATH)
CAPS = {MAIN: 8, NOEXEC: 8, EXECFREE: 0, REASON: 8, MATH: 8}       # rollouts kept per task; 0 = all (the build reports what 8 would have kept)
BATCH_1 = (MAIN, NOEXEC)       # the default of the build: batch 2 and the SWE-ZERO set are asked for by name

# Left out on purpose (2026-11-16):
LEFT_OUT = {
    "togethercomputer/CoderForge-Preview": "no licence stated on the card",
    "nvidia/Nemotron-SFT-Instruction-Following-Chat-v2 / -v3": "seeded with WildChat-1M and lmsys prompts: risk of leaking TARGET part A",
    "lmsys/lmsys-chat-1m": "gated",
    "allenai/WildChat-4.8M (languages other than English)": "TARGET part A is English",
    "Agent-Ark/Toucan-1.5M (SFT config)": "a subset of the three configs that are read",
    "nvidia/Nemotron-SFT-Agentic-v2 (tool_calling split)": "replaced by the tool_calling split of v4 (v4's card)",
    "nvidia/Nemotron-Post-Training-Dataset-v1 (chat split)": "its user turns are withheld (they came from lmsys-chat-1m)",
    "nvidia/Nemotron-Post-Training-Dataset-v1 (tool_calling split)": "not checked whether the tool results were executed",
    "nvidia/OpenMathReasoning (additional_problems split)": "problems without solutions",
    "PleIAs/SYNTH (languages other than English)": "TARGET part A is English",
}
