"""The wire format of pi and the in-context format of the model, in one place.

ON THE WIRE (pi 1.6.1): an OpenAI chat-completions request with ``messages`` (system, user with content parts, assistant
with ``content`` and ``tool_calls``, tool with ``tool_call_id``), ``tools`` (read, bash, edit, write, and the two web tools
when they are on), ``stream: true``, ``max_completion_tokens``. The answer is a stream of deltas; a tool call is
``delta.tool_calls[{index, id, type: "function", function: {name, arguments}}]`` and the turn ends with
``finish_reason: "tool_calls"``.

IN CONTEXT: the chat format the model was trained in, with the control tokens of the vocabulary:

    <|segment|>
    <|im_start|>system\\n {system text} <|im_end|>\\n
    <|im_start|>user\\n {text} <|im_end|>\\n
    <|im_start|>assistant\\n {text}<|tool_call|>{"name": "read", "arguments": {"path": "a.py"}}<|end_tool_call|><|im_end|>\\n
    <|im_start|>tool\\n<|tool_result|>{text of the result}<|end_tool_result|><|im_end|>\\n
    <|im_start|>assistant\\n {text} <|im_end|>\\n

A call is ``canonical_call``: ``json.dumps({"name": ..., "arguments": {...}}, ensure_ascii=False)`` with Python's default
separators, the arguments in the order of the tool's schema.

THE SYSTEM TURN. pi's own system prompt and its tool definitions are about 1,200 tokens. The model was trained with a
short one, so the server does not paste pi's: when it sees pi's prompt it writes ``pi_system(cwd)`` instead (about 220
tokens). Any other client's system prompt is passed through, followed by ``tools_block(tools)`` when tools are offered.

TOOL RESULTS are pi's text, cut to ``RESULT_BUDGET`` tokens by ``clip_result`` (head and tail kept, the cut marked).

SELF-GREP is not on the wire. The runtime feeds ``<|tape_on|>`` and answers ``<|grep|> B A key <|end_grep|>`` with
``<|grep_result|> ... <|end_grep_result|>`` inside the assistant turn (``tape.py``); pi never sees these tokens.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence


@dataclass
class Turn:
    role: str                                               # system, user, assistant or tool
    content: str = ""
    tool_calls: list[str] = field(default_factory=list)     # assistant only: canonical JSON strings


PI_MARK = "You are a coding assistant running inside pi"
RESULT_BUDGET = 1200            # tokens of one tool result kept in context
RESULT_HEAD = 800               # of them from its start; the rest from its end

# the four tools of pi 1.6.1, compact: name, one line, parameters in schema order ("?" = optional)
PI_TOOLS = (
    {"name": "read", "description": "Read a file. Use offset and limit for large files.", "parameters": {"path": "string", "offset": "number?", "limit": "number?"}},
    {"name": "bash", "description": "Run a shell command in the working directory. Returns stdout and stderr.", "parameters": {"command": "string", "timeout": "number?"}},
    {"name": "edit", "description": "Replace exact text in a file. Each oldText must match exactly once.", "parameters": {"path": "string", "edits": [{"oldText": "string", "newText": "string"}]}},
    {"name": "write", "description": "Create or overwrite a file.", "parameters": {"path": "string", "content": "string"}},
)
# the two web tools of pi/web.ts (an extension; offered when it is loaded)
WEB_TOOLS = (
    {"name": "web_search", "description": "Search the web. Returns titles, links and snippets.", "parameters": {"query": "string"}},
    {"name": "web_fetch", "description": "Fetch a web page as text. Use start to read further.", "parameters": {"url": "string", "start": "number?"}},
)
PI_ARG_ORDER = {"read": ("path", "offset", "limit"), "bash": ("command", "timeout"), "edit": ("path", "edits"), "write": ("path", "content"), "web_search": ("query",), "web_fetch": ("url", "start")}

PI_SYSTEM_HEAD = ("You are a coding assistant in pi, a terminal coding agent. Use the tools to look at files, run commands and change code. "
                  "Read before you edit. Be concise. If you do not know, say so.")


def tools_block(tools: Sequence[dict]) -> str:
    """``# Tools`` and one compact JSON definition per line."""
    return "# Tools\n" + "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)


def pi_system(cwd: str = "", tools: Sequence[dict] = PI_TOOLS) -> str:
    return PI_SYSTEM_HEAD + "\n\n" + tools_block(tools) + (f"\n\ncwd: {cwd}" if cwd else "")


def compact_tool(t: dict) -> dict:
    """An OpenAI tool definition -> the compact form (a pi tool gets exactly its ``PI_TOOLS`` entry)."""
    f = t.get("function", t)
    name = str(f.get("name", ""))
    for p in PI_TOOLS + WEB_TOOLS:
        if p["name"] == name:
            return dict(p)
    props = ((f.get("parameters") or {}).get("properties") or {})
    req = set((f.get("parameters") or {}).get("required") or [])
    desc = str(f.get("description") or "").strip().split("\n")[0][:160]
    return {"name": name, "description": desc, "parameters": {k: str((v or {}).get("type", "string")) + ("" if k in req else "?") for k, v in props.items()}}


def cwd_of(system: str) -> str:
    m = re.search(r"<cwd>\s*(.*?)\s*</cwd>", system or "", re.S)
    return m.group(1).strip() if m else ""


def system_for(system: str, tools: Optional[Sequence[dict]]) -> str:
    """The system turn's text for a request: pi's prompt becomes the short one; another client's is kept, with its tools."""
    tl = [compact_tool(t) for t in (tools or [])]
    if (system or "").lstrip().startswith(PI_MARK):
        return pi_system(cwd_of(system), tl or PI_TOOLS) if tl else PI_SYSTEM_HEAD + (f"\n\ncwd: {cwd_of(system)}" if cwd_of(system) else "")
    parts = [p for p in ((system or "").strip(), tools_block(tl) if tl else "") if p]
    return "\n\n".join(parts)


# ── calls ─────────────────────────────────────────────────────────────────────────────────
def canonical_call(name: str, arguments: Any) -> str:
    """The text between ``<|tool_call|>`` and ``<|end_tool_call|>``. Arguments of a pi tool are put in the schema's order."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, TypeError):
            pass
    if arguments is None:
        arguments = {}
    if isinstance(arguments, dict) and name in PI_ARG_ORDER:
        order = PI_ARG_ORDER[name]
        arguments = {**{k: arguments[k] for k in order if k in arguments}, **{k: v for k, v in arguments.items() if k not in order}}
        if name == "edit" and isinstance(arguments.get("edits"), list):
            arguments["edits"] = [{**{k: e[k] for k in ("oldText", "newText") if k in e}, **{k: v for k, v in e.items() if k not in ("oldText", "newText")}} if isinstance(e, dict) else e
                                  for e in arguments["edits"]]
    return json.dumps({"name": str(name), "arguments": arguments}, ensure_ascii=False)


def parse_call(text: str) -> Optional[tuple]:
    """(name, arguments dict) of a call the model wrote, or None when it is not a JSON object with a name and an arguments object."""
    try:
        d = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(d, dict) or not isinstance(d.get("name"), str) or not isinstance(d.get("arguments", {}), dict):
        return None
    return d["name"], d.get("arguments", {})


# ── results ───────────────────────────────────────────────────────────────────────────────
def clip_result(text: str, tok, budget: int = RESULT_BUDGET, head: int = RESULT_HEAD) -> str:
    """A tool result that fits the context: whole when it is short, else its first ``head`` tokens, a line that says how much
    was cut, and its last ``budget - head`` tokens."""
    ids = tok.encode(text)
    if len(ids) <= budget:
        return text
    a, b = tok.decode(ids[:head]), tok.decode(ids[len(ids) - (budget - head):])
    return a + f"\n[... {len(ids) - budget} tokens not shown ...]\n" + b


# ── messages <-> turns ────────────────────────────────────────────────────────────────────
def _text(c) -> str:
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(p if isinstance(p, str) else p.get("text", "") if isinstance(p, dict) and isinstance(p.get("text"), str) else "" for p in c)
    return str(c)


def turns_of(messages, tools=None, tok=None) -> list:
    """OpenAI messages (and the request's ``tools``) -> ``Turn`` list in the in-context format. ``tok``: clip tool results."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("'messages' must be a non-empty list")
    system, turns = [], []
    for m in messages:
        role, text = str(m.get("role", "")).lower(), _text(m.get("content"))
        if role in ("system", "developer"):
            if text.strip():
                system.append(text)
        elif role == "user":
            turns.append(Turn("user", text))
        elif role == "assistant":
            calls = []
            for c in m.get("tool_calls") or []:
                f = c.get("function") or {}
                calls.append(canonical_call(f.get("name", ""), f.get("arguments")))
            if text or calls:
                turns.append(Turn("assistant", text, calls))
        elif role in ("tool", "function"):
            turns.append(Turn("tool", clip_result(text, tok) if tok is not None else text))
        else:
            raise ValueError(f"unknown role {role!r}")
    st = system_for("\n\n".join(system), tools)
    return ([Turn("system", st)] if st else []) + turns
