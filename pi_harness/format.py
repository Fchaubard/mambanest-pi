"""The pi wire format and the in-context format, in one place (docs/PI_HARNESS.md, part A).

Used by the data builders (teacher episodes -> training documents) and by the local server (pi's requests -> tokens, the
model's tokens -> pi's ``tool_calls``), so that training text and inference agree token for token.

ON THE WIRE (captured from pi 1.6.1, ``docs/data/wire/``): an OpenAI chat-completions request with ``messages`` (system, user
with content parts, assistant with ``content`` and ``tool_calls``, tool with ``tool_call_id``), ``tools`` (four functions:
read, bash, edit, write), ``stream: true``, ``max_completion_tokens``. The answer is a stream of deltas; a tool call is
``delta.tool_calls[{index, id, type: "function", function: {name, arguments}}]`` and the turn ends with
``finish_reason: "tool_calls"``.

IN CONTEXT: the chat format the seed was trained in (``soma_bptt/data/chatfmt.py``), with the control tokens the vocabulary has:

    <|segment|>
    <|im_start|>system\\n {system text} <|im_end|>\\n
    <|im_start|>user\\n {text} <|im_end|>\\n
    <|im_start|>assistant\\n {text}<|tool_call|>{"name": "read", "arguments": {"path": "a.py"}}<|end_tool_call|><|im_end|>\\n
    <|im_start|>tool\\n<|tool_result|>{text of the result}<|end_tool_result|><|im_end|>\\n
    <|im_start|>assistant\\n {text} <|im_end|>\\n

A call is ``chatfmt.canonical_call``: ``json.dumps({"name": ..., "arguments": {...}}, ensure_ascii=False)`` with Python's
default separators, the arguments in the order of the tool's schema. One call per assistant turn is what the data teaches
(pi allows several; the server passes on as many as the model writes).

THE SYSTEM TURN. pi's own system prompt is 497 tokens and its four tool definitions 716 more (measured with this tokenizer
on the captured request). The window of the model is 4,096 tokens. So the server does not paste them: when it sees pi's
prompt it writes ``pi_system(cwd)`` instead, 223 tokens, and the training data uses the same text. Any other
client's system prompt is passed through, followed by ``tools_block(tools)`` when tools are offered.

TOOL RESULTS are pi's text, cut to ``RESULT_BUDGET`` tokens by ``clip_result`` (head and tail kept, the cut marked), in the data
and in the server alike.

SELF-GREP is not on the wire. The runtime feeds ``<|tape_on|>`` and answers ``<|grep|> B A key <|end_grep|>`` with
``<|grep_result|> ... <|end_grep_result|>`` inside the assistant turn (``soma_bptt/tape/tool.py``); pi never sees these tokens.
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional, Sequence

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
# the two web tools of pi_harness/runtime/pi/web.ts (an extension; offered when it is loaded)
WEB_TOOLS = (
    {"name": "web_search", "description": "Search the web. Returns titles, links and snippets.", "parameters": {"query": "string"}},
    {"name": "web_fetch", "description": "Fetch a web page as text. Use start to read further.", "parameters": {"url": "string", "start": "number?"}},
)
PI_ARG_ORDER = {"read": ("path", "offset", "limit"), "bash": ("command", "timeout"), "edit": ("path", "edits"), "write": ("path", "content"), "web_search": ("query",), "web_fetch": ("url", "start")}
PI_REQUIRED = {"read": ("path",), "bash": ("command",), "edit": ("path", "edits"), "write": ("path", "content"), "web_search": ("query",), "web_fetch": ("url",)}
PI_TYPES = {"path": str, "offset": (int, float), "limit": (int, float), "command": str, "timeout": (int, float), "edits": list, "content": str, "query": str, "url": str, "start": (int, float)}

PI_SYSTEM_HEAD = ("You are a coding assistant in pi, a terminal coding agent. Use the tools to look at files, run commands and change code. "
                  "Read before you edit. Be concise. If you do not know, say so.")

TOOL_NAME_ALIASES = {
    "read_file": "read",
    "open_document": "read",
    "get_file_contents": "read",
    "file_read": "read",
    "read_text_file": "read",
    "write_file": "write",
    "save_file": "write",
    "edit_file": "edit",
    "run_command": "bash",
    "run_shell": "bash",
    "execute_shell": "bash",
    "search_web": "web_search",
    "fetch_url": "web_fetch",
}
TOOL_ARG_ALIASES = {
    "read": {"filename": "path", "file_path": "path", "file": "path", "filepath": "path"},
    "write": {"filename": "path", "file_path": "path", "file": "path", "filepath": "path", "text": "content", "data": "content"},
    "edit": {"filename": "path", "file_path": "path", "file": "path", "filepath": "path"},
    "bash": {"cmd": "command", "script": "command"},
    "web_search": {"q": "query", "search_term": "query"},
    "web_fetch": {"uri": "url"},
}


def tools_block(tools: Sequence[dict]) -> str:
    """``# Tools`` and one compact JSON definition per line (the layout of ``chatfmt.tools_text``)."""
    return "# Tools\n" + "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)


def pi_system(cwd: str = "", tools: Sequence[dict] = PI_TOOLS) -> str:
    return PI_SYSTEM_HEAD + "\n\n" + tools_block(tools) + (f"\n\ncwd: {cwd}" if cwd else "")


def compact_tool(t: dict) -> dict:
    """An OpenAI tool definition -> the compact form (a pi tool gets exactly its ``PI_TOOLS`` entry)."""
    f = t.get("function", t)
    raw_name = str(f.get("name", ""))
    name = TOOL_NAME_ALIASES.get(raw_name, raw_name)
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


def check_call(name: str, args: dict, tools: Sequence[dict] = PI_TOOLS + WEB_TOOLS) -> Optional[str]:
    """None when the call can be run as it is; else the reason it cannot (the validity measure of the evaluation)."""
    names = [t.get("function", t).get("name") for t in tools]
    if name not in names:
        return f"unknown tool {name!r}"
    if name not in PI_REQUIRED:
        return None                                        # not a pi tool: only the name can be checked here
    for k in PI_REQUIRED[name]:
        if k not in args:
            return f"{name}: missing {k}"
    for k, v in args.items():
        if k not in PI_TYPES or k not in PI_ARG_ORDER[name]:
            return f"{name}: unknown argument {k}"
        if not isinstance(v, PI_TYPES[k]) or isinstance(v, bool):
            return f"{name}: {k} has the wrong type"
    if name == "edit":
        if not args["edits"]:
            return "edit: no edits"
        for e in args["edits"]:
            if not isinstance(e, dict) or not isinstance(e.get("oldText"), str) or not isinstance(e.get("newText"), str) or set(e) - {"oldText", "newText"}:
                return "edit: an edit is not {oldText, newText}"
            if not e["oldText"]:
                return "edit: empty oldText"
    if name in ("read", "edit", "write") and not args["path"].strip():
        return f"{name}: empty path"
    if name == "bash" and not args["command"].strip():
        return "bash: empty command"
    if name == "web_search" and not args["query"].strip():
        return "web_search: empty query"
    if name == "web_fetch" and not args["url"].startswith(("http://", "https://")):
        return "web_fetch: not an http address"
    return None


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
    """OpenAI messages (and the request's ``tools``) -> ``chatfmt.Turn`` list in the in-context format. ``tok``: clip tool results."""
    from soma_bptt.data.chatfmt import Turn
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
                raw_nm = str(f.get("name", ""))
                canon_nm = TOOL_NAME_ALIASES.get(raw_nm, raw_nm)
                raw_args = f.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args)
                    except (ValueError, TypeError):
                        pass
                if isinstance(raw_args, dict) and canon_nm in TOOL_ARG_ALIASES:
                    amap = TOOL_ARG_ALIASES[canon_nm]
                    raw_args = {amap.get(k, k): v for k, v in raw_args.items()}
                calls.append(canonical_call(canon_nm, raw_args))
            if text or calls:
                turns.append(Turn("assistant", text, calls))
        elif role in ("tool", "function"):
            turns.append(Turn("tool", clip_result(text, tok) if tok is not None else text))
        else:
            raise ValueError(f"unknown role {role!r}")
    st = system_for("\n\n".join(system), tools)
    return ([Turn("system", st)] if st else []) + turns
