"""The pi library on the Mac: ``./mambanest pi --lib pi`` (docs/PI_HARNESS.md, part F).

The research chat builds its runtime in ``soma_bptt/chat/session.py: build``. A library whose name is ``pi`` or starts with
``pi-`` is built here instead: the same MLX engine and weight files, fetched from the pi harness's own release folder
(``s3://<bucket>/pi_harness/release/mlx/<lib>/``, or ``MAMBANEST_PI_SOURCE``), with what its manifest's ``"pi"`` entry says:

    {"tools": true, "tape": true, "window": 0, "sampler": {"temperature": 0.3, "repetition_penalty": 1.1}, "min_after": 40, "backoff": false}

``window`` 0 = the state is carried for the whole session (the post-trained copies are made for it); else the sliding window.
The research library stays the default of every command: nothing here runs unless ``--lib pi`` is given.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator, Optional, Sequence

from soma_bptt.chat.session import ChatSession

from .session import PiSession, banned, normalize_user_persona_names


WEB_EXTENSION = Path(__file__).resolve().parent / "pi" / "web.ts"


BUILTIN = ("read", "bash", "edit", "write")
CONFIG_FILES = (Path(__file__).resolve().parents[2] / "mambanest.toml", Path.home() / ".config" / "mambanest" / "mambanest.toml")


def parse_tools(spec) -> dict:
    """``off`` | ``on`` | a comma list of read, bash, edit, write, web -> {"builtin": [...], "web": bool}. True / False mean on / off."""
    if isinstance(spec, bool):
        spec = "on" if spec else "off"
    if isinstance(spec, (list, tuple)):
        spec = ",".join(str(x) for x in spec)
    s = str(spec or "off").strip().lower()
    if s in ("off", "none", "no", "false", "0", ""):
        return {"builtin": [], "web": False}
    if s in ("on", "all", "yes", "true", "1"):
        return {"builtin": list(BUILTIN), "web": True}
    names = [x.strip() for x in s.split(",") if x.strip()]
    bad = [x for x in names if x not in BUILTIN + ("web",)]
    if bad:
        raise ValueError(f"tools: {bad[0]!r} is not one of off, on, {', '.join(BUILTIN)}, web")
    return {"builtin": [x for x in BUILTIN if x in names], "web": "web" in names}


def config_tools(files=CONFIG_FILES):
    """The ``tools`` entry of the first config file that has one (``[pi] tools = "bash,read,web"``, or ``tools = ...`` at the top); None when no file says."""
    import tomllib
    for f in files:
        try:
            d = tomllib.loads(Path(f).read_text())
        except FileNotFoundError:
            continue
        v = (d.get("pi") or {}).get("tools", d.get("tools"))
        if v is not None:
            return v
    return None


def tools_choice(flag, manifest_default, files=CONFIG_FILES) -> tuple:
    """(choice, where it came from): the flag wins over the config file, the config file over the library's manifest."""
    if flag not in (None, "", False):
        return parse_tools(flag), "--tools"
    c = config_tools(files)
    if c is not None:
        return parse_tools(c), "mambanest.toml"
    return parse_tools(manifest_default), "the library's default"


def describe(choice: dict) -> str:
    names = choice["builtin"] + (["web"] if choice["web"] else [])
    return ", ".join(names) if names else "off"


# Measured on François's MacBook (base M5, 16 GB) through real pi, 2026-11-28 (pi_harness/docs/data/profile_pi_mac.json).
TOK_S = {1: 333, 4: 189}


TOK_S_BY_SEED = {
    "80m": "210-580 tok/s",
    "400m": "110-320 tok/s",
    "800m": "90-265 tok/s",
    "4b": "40-125 tok/s",
}


def speed_note(k: int, seed_size: str = "") -> str:
    sz = (seed_size or os.environ.get("MAMBANEST_SEED_SIZE") or "800m").strip().lower()
    rng_txt = TOK_S_BY_SEED.get(sz, "90-265 tok/s")
    if k == 1:
        return f"1 body (the {sz} pi seed alone): {rng_txt} across Apple Silicon Macs. Default k=4 pairs the seed with 3 routed 81M experts."
    return (
        f"{k} bodies ({sz} pi seed + {k - 1} routed 81M experts): {rng_txt} across Apple Silicon Macs "
        f"(switch live in pi via /seed_size 80m|400m|800m|4b or /k 1..16)."
    )


PI_MANIFEST = "v3"          # the release ./mambanest --lib pi runs when no --manifest is given (v1 = pi-seed-v3-final; v2 = pi-seed-x1-a; v3 = pi-seed-x1-g, agent pifix)
PI_LIB_DEFAULT_MANIFESTS = {"pi-wholenest-v10": "wholenest_v10", "pi-memgpt-v2": "v8", "pi-memgpt-2048": "v1", "pi-memgpt-4096": "v5_8192_r2", "pi-memgpt-8192": "v5_8192_r2"}
PI_LIB_ALIASES = {"pi-memgpt-8192": "pi-memgpt-4096"}


def default_manifest_for_lib(lib: str) -> str:
    return PI_LIB_DEFAULT_MANIFESTS.get(str(lib), PI_MANIFEST)


def resolve_pi_lib_and_manifest(lib: str, manifest: Optional[str] = None) -> tuple[str, str]:
    eff_man = manifest or default_manifest_for_lib(lib)
    eff_lib = PI_LIB_ALIASES.get(str(lib), str(lib))
    return eff_lib, eff_man


def is_pi(lib: str) -> bool:
    return lib == "pi" or str(lib).startswith("pi-")


def source(given: str = "", lib: str = "") -> str:
    if given:
        return given
    if os.environ.get("MAMBANEST_PI_SOURCE"):
        return os.environ["MAMBANEST_PI_SOURCE"]
    if os.environ.get("MAMBANEST_SOURCE"):
        return os.environ["MAMBANEST_SOURCE"]
    from soma_bptt.chat import fetch as F
    local_weights = Path(__file__).resolve().parents[2] / "weights"
    if local_weights.is_dir() and ((not lib) or (local_weights / lib).is_dir()):
        return str(local_weights)
    if os.environ.get("MAMBANEST_OFFLINE", "") not in ("", "0"):
        return str(F.default_cache())
    return F.default_source()


def first_user(tokens: Sequence[int], im_start: int, user: Sequence[int]) -> int:
    """The position of the first ``<|im_start|>user`` (0 when there is none): where a pi router starts to read (PIMIX.md: no router
    reads the system prompt)."""
    n, u = len(tokens), list(user)
    for i in range(n - len(u)):
        if tokens[i] == im_start and list(tokens[i + 1:i + 1 + len(u)]) == u:
            return i
    return 0


def last_user(tokens: Sequence[int], im_start: int, user: Sequence[int]) -> int:
    """The position of the last ``<|im_start|>user`` (0 when there is none): where the router starts to read under the manifest flag
    ``pi.mix.router_read: "last_user"`` (ROUNDS.md section 5 step 1, config ``rlast``)."""
    u = list(user)
    for i in range(len(tokens) - len(u) - 1, -1, -1):
        if tokens[i] == im_start and list(tokens[i + 1:i + 1 + len(u)]) == u:
            return i
    return 0


_FOLLOWUP_RE = None
_SELF_CONTAINED_RE = None
_EPISODE_RECALL_RE = None
_EPISODE_LINK_RE = None
_EPISODE_SHORT_ANAPHORA_RE = None
_EPISODE_FILE_RE = None


def active_episode_start_idx(turns: Sequence) -> int:
    """Partition ``turns`` into persistent MemGPT archival turns ``turns[non_sys:ep_start]`` and active working
    SSM episode turns ``turns[ep_start:]``. Keeps referential follow-ups, clarification answers, short reactions/pushbacks
    (e.g. '?', 'no my name is francois', 'thats not funny', 'tomorrow', 'look it up!'), and multi-step workspace/tool flows
    in the active episode, while starting standalone new topics and archival `<|grep|>` recall queries in a clean working SSM context."""
    import re
    global _EPISODE_RECALL_RE, _EPISODE_LINK_RE, _EPISODE_SHORT_ANAPHORA_RE, _EPISODE_FILE_RE
    non_sys = 1 if (turns and getattr(turns[0], "role", "") == "system") else 0
    u_idxs = [i for i in range(non_sys, len(turns)) if getattr(turns[i], "role", "") == "user"]
    if len(u_idxs) <= 1:
        return non_sys
    if _EPISODE_RECALL_RE is None:
        _EPISODE_RECALL_RE = re.compile(
            r"(\b(?:remember|asked\s+you|told\s+you|earlier|from\s+the\s+start|start\s+of\s+our\s+chat|"
            r"first\s+(?:few\s+|\d+\s+|two\s+|three\s+|four\s+|five\s+)?(?:messages?|questions?|things?|prompts?)|opening\s+message|last\s+thing\s+you\s+remember|what\s+have\s+we\s+(?:talked|chatted|discussed)|"
            r"(?:did|have)\s+(?:i|we)\s+(?:ever\s+)?(?:ask(?:ed)?|mention(?:ed)?|talk(?:ed)?\s+about|discuss(?:ed)?|bring\s+up)|"
            r"what\s+(?:questions?|messages?|topics?)\s+(?:have|did)\s+(?:i|we)\s+(?:ask(?:ed)?|send|sent|discuss(?:ed)?)|"
            r"summarize\s+our\s+(?:chat|conversation)|memory\s+check)\b|"
            r"^\s*(?:(?:and|cool|ok|okay|so|hey|wait|btw|now|quick)[,\s]+)*(?:who|what|whats|what's|where|when|which)\s+"
            r"(?:(?:is|was|are|were)\s+(?:my|your)\s+[a-z][a-z0-9'_-]*(?:\s+[a-z][a-z0-9'_-]*){0,2}|"
            r"(?:[a-z][a-z0-9_,-]*\s+){0,6}(?:am|was|do|did)\s+i\b|"
            r"(?:am|was)\s+i\s+from\b|"
            r"(?:do|did)\s+i\s+(?:live|work|come\s+from|tell\s+you|say)\b))",
            re.IGNORECASE,
        )
        _EPISODE_LINK_RE = re.compile(
            r"(^\s*(?:(?:hmm+|hm+|uh+|um+|oh|ah|well|hey|bro|man|dude|wait)[,!.\s]+)*(?:now\b|next[,:\s]|also\b|and\b|but\b|wait\b|no\b|nope\b|nah\b|yes\b|yeah\b|yep\b|actually\b|instead\b|"
            r"that(?:'s|\s+is)\s+(?:not|wrong|incorrect|false|right)\b|it(?:'s|\s+is)\s+(?:not|wrong|incorrect|false)\b|its\s+(?:not|wrong|incorrect|false)\b|try\s+again\b|"
            r"keep\s+going\b|continue\b|go\s+on\b|finish\s+(?:it|that|this|the\s+(?:code|script|function|implementation))\b|"
            r"(?:please\s+)?(?:write|output|show|print|give(?:\s+me)?)\s+(?:the|teh|that|this|it|full|complete|actual)\s+(?:[a-z0-9_+-]+\s+){0,2}(?:code|script|function|class|implementation|solution)\s*[.!]*$|"
            r"i\s+(?:did|just|already|told\s+you)\b|check\s+(?:again|earlier|above|our\s+chat|the\s+chat)\b|"
            r"what\s+about\b|how\s+about\b|what\s+else\b|what\s+other\s+(?:questions?|messages?|things?|topics?)\b|are\s+(?:you|u)\s+sure\b|is\s+that\s+(?:right|true|correct)\b|double\s+check\b|why\s+did\b|how\s+come\b|"
            r"(?:ok|okay|great|awesome|cool|nice|perfect|thanks)[,!.\s]+(?:now|and|also|next|can\s+you\s+(?:move|rename|delete|scale|make|adapt|update))\b|"
            r"(?:scale|adapt|rewrite|modify|update|convert|translate|summarize|double|halve|amend|reformulate|revise|reformat|restructure|rephrase|paraphrase|shorten|condense|expand|polish|parallelize|vectorize|optimize|refactor)\s+(?:that|it|this|them|your|the)\b|"
            r"(?:can|could|would|will)\s+you\s+(?:also\s+|please\s+)?(?:parallelize|optimize|refactor|simplify|shorten|expand|translate|convert|reformat|revise|amend|reformulate|update|modify|fix|improve|touch\s+up|polish|make)\s+(?:it|that|this|them|the\s+\w+|your\s+\w+)\b|"
            r"(?:move|copy|delete|remove|rename|read|open)\s+it\b|"
            r"(?:divide|multiply)\s+(?:that|it)\b|"
            r"(?:add|subtract)\s+\S+\s+(?:to|from)\s+(?:that|it)\b|"
            r"(?:please\s+)?(?:list|show|name|cite|give(?:\s+me)?|tell\s+me|write(?:\s+out)?)\s+(?:all(?:\s+\d+)?(?:\s+of\s+them)?|the\s+\d+|both|each(?:\s+one|\s+of\s+them)?|them(?:\s+all)?)(?:\s+please)?\s*[?!.]*$|"
            r"(?:please\s+)?all\s+\d+(?:\s+of\s+them)?(?:\s+please)?\s*[?!.]*$|"
            r"(?:please\s+)?(?:(?:give|show|send|write|share|list)\s+(?:me\s+)?)?(?:the\s+|a\s+|full\s+)?(?:recipe|ingredients|instructions|steps|directions|example|examples|details|summary|breakdown|citations?|sources?|amendments?)(?:\s+please|\s+for\s+(?:it|that|this|them))?\s*[?!.]*$)|"
            r"\b(?:we\s+just|you\s+just|just\s+(?:fixed|created|wrote|made|gave|showed|mentioned|computed|calculated)|"
            r"(?:your|the|my)\s+(?:previous|earlier|last|prior|above|preceding)\s+(?:reply|answer|response|output|message|code|program|script|solution|list|table|json|poem|story|draft|explanation|summary|points?|title|year'?s?)\b|"
            r"maintains?\s+the\s+same\b|the\s+same\s+(?:strategy|rate|pattern|rule|formula|approach|method|company|startup|list|data|text)\b|"
            r"from\s+(?:above|the\s+last|the\s+previous)|"
            r"that\s+(?:recipe|poem|haiku|function|code|file|note|number|result|answer|joke|forecast|city|company|stock|document|list|title)|"
            r"this\s+(?:title|draft|paragraph|code|function|script|list|json|table|answer|reply)\b|"
            r"(?:the|that|this|which)\s+(?:[a-z0-9_-]+\s+){0,2}ones?\b|"
            r"the\s+(?:stock|shares?|share\s+price|ticker|market\s+cap|forecast)|"
            r"(?:what|how)\s+about\b|"
            r"^\s*(?:and\s+|what\s+about\s+|how\s+about\s+)?(?:in|for|at)\s+[A-Za-z]{2,}|"
            r"not\s+funny|tell\s+me\s+another|another\s+one|"
            r"use\s+web_search|web_search|look\s+it\s+up|check\s+online|google\s+it|search\s+for\s+it|"
            r"(?:about|for|with|using|test|testing|run|running|call|calling|debug|explain)\s+(?:it|that|this|them|her|him)\b|"
            r"does\s+(?:it|that|this)\s+work|did\s+you\s+test\s+(?:it|that|this)|how\s+does\s+(?:it|that|this)\s+work|"
            r"chance\s+of\s+(?:rain|snow|precipitation)|"
            r"filepath|file\s+path|full\s+path|absolute\s+path)\b|"
            r"^\s*(?:\?+|what\s*\?*|huh\s*\?*|why\s*\?*|how\s*\?*|really\s*\?*)\s*$)",
            re.IGNORECASE,
        )
        _EPISODE_SHORT_ANAPHORA_RE = re.compile(
            r"\b(?:it|its|that|that's|thats|this|those|them|he|she|him|her|his|hers|they|their|"
            r"first|second|third|fourth|fifth|sixth|last|lowest|highest|thickest|thinnest|smallest|largest|biggest|top|bottom|"
            r"wrong|false|incorrect|wdym|try\s+again|"
            r"tomorrow|tonight|this\s+week|this\s+weekend|next\s+\d+\s+days?|next\s+week|"
            r"for\s+\d+\s*(?:people|servings?|guests?|persons?)|spicier|vegan|shorter|longer)\b",
            re.IGNORECASE,
        )
        _EPISODE_FILE_RE = re.compile(r"\b([a-zA-Z0-9_.-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|txt|md|json|yaml|yml|toml|csv))\b", re.IGNORECASE)

    cum_chars = len((getattr(turns[u_idxs[-1]], "content", "") or ""))
    for pos in range(len(u_idxs) - 1, 0, -1):
        idx = u_idxs[pos]
        prev_u = u_idxs[pos - 1]
        txt = (getattr(turns[idx], "content", "") or "").strip()
        low = txt.lower()
        words = low.split()
        if not words:
            continue
        prev_slice = turns[prev_u:idx]
        prev_had_tools = any(
            getattr(t_s, "role", "") == "tool" or bool(getattr(t_s, "tool_calls", None))
            for t_s in prev_slice
        )
        prev_slice_chars = sum(len((getattr(t_s, "content", "") or "")) for t_s in prev_slice)
        prev_mentions_fs = any(
            re.search(r"\b(?:file|files|folder|directory|computer|machine|disk|repo|pytest|bash|find|stat|du)\b", (getattr(t_s, "content", "") or "").lower())
            for t_s in prev_slice
        )
        prev_u_low_chk = (getattr(turns[prev_u], "content", "") or "").lower()
        is_new_wx_or_stk = (
            bool(re.search(r"\b(?:weather|forecast|temperature|stock\s+price|share\s+price|trading\s+at|market\s+cap|ticker)\b", low))
            and not bool(re.search(r"\b(?:weather|forecast|temperature|stock|share|trading|market|ticker)\b", prev_u_low_chk))
        )
        is_anaphoric_code_cont = bool(
            re.match(
                r"^(?:please\s+)?(?:keep\s+going|continue|go\s+on|finish\s+(?:it|that|this|the\s+(?:code|script|function))|"
                r"(?:write|output|show|print|give(?:\s+me)?)\s+(?:the|teh|that|this|full|complete|actual)\s+(?:[a-z0-9_+-]+\s+){0,2}(?:code|script|function|class|implementation|solution))\s*[.!]*$",
                low,
            )
        )
        starts_heavy_task = (not is_anaphoric_code_cont) and (
            is_new_wx_or_stk
            or bool(
                re.match(
                    r"^(?:please\s+)?(?:write|implement|code|create|draft|compose|explain\s+how|compare|contrast|"
                    r"run\s+pytest|list\s+all|cite\s+all|find\s+the\s+(?:largest|biggest|smallest)|compute|calculate|evaluate|"
                    r"how\s+(?:many|tall|high|far)\b|what\s+files\b|which\s+is\s+(?:bigger|larger|smaller)\b|"
                    r"what(?:'?s|\s+is)\s+(?:tanh|sin|cos|sqrt|the\s+(?:largest|biggest|smallest|bill|declaration|capital|population|president|prime\s+minister|governor|mayor|ceo|founder|weather|forecast|temperature|stock)|[\d(])|"
                    r"\d+\s*(?:[+\-*/%^]|\*\*)\s*\d+|"
                    r"who\s+(?:is|was)\s+(?!you\b|i\b)[a-z]{2,}|did\s+[a-z]{3,}\s+[a-z]{3,}|how\s+do\s+you\s+make)\b",
                    low,
                )
            )
        )
        # Keep consecutive pure-chat turns (zero tools, <= 1,800 chars each, <= 3,200 cumulative chars)
        # in one continuous Mamba-2 working state so multi-turn follow-ups never suffer turn-by-turn amnesia!
        if (
            not prev_had_tools
            and not prev_mentions_fs
            and prev_slice_chars <= 1800
            and (cum_chars + prev_slice_chars) <= 3200
            and len(txt) <= 450
            and not starts_heavy_task
            and not _EPISODE_FILE_RE.search(low)
        ):
            cum_chars += prev_slice_chars
            continue
        # Explicit archival memory recall ("whats my name", "what was my staging port from the start", etc.)
        # starts a clean working episode when the declaration lies further back past tool/heavy turns.
        if _EPISODE_RECALL_RE.search(low) and not re.match(r"^\s*(?:no|nope|nah|yes|yeah|yep|actually)\b", low):
            return idx
        # If the immediately preceding assistant turn asked a short clarification question ending in '?',
        # keep the user's answer in the same active episode (unless the user explicitly pivoted to an unrelated command).
        prev_asst_txts = [
            (getattr(turns[j], "content", "") or "").strip()
            for j in range(prev_u + 1, idx)
            if getattr(turns[j], "role", "") == "assistant" and (getattr(turns[j], "content", "") or "").strip()
        ]
        if prev_asst_txts and len(prev_asst_txts[-1]) <= 280 and prev_asst_txts[-1].endswith("?"):
            if not re.match(
                r"^(?:write|create|run|compute|calculate|evaluate|give\s+me\s+a|tell\s+me\s+a|who\s+is|"
                r"what(?:'?s|\s+is|\s+are)\b|how\s+(?:much|many|tall|old|far)\b|where\s+(?:is|was)\b|when\s+(?:is|was)\b)",
                low,
            ) or _EPISODE_LINK_RE.search(low):
                continue
        # Self-contained creative writing reset ("write me a poem", "no you write me a poem right now") starts a clean episode
        # so prior misrouted tool results never pollute creative generation.
        if re.match(
            r"^\s*(?:(?:no|nope|nah|stop|hey|ok|okay|please)[,!\s]+)*(?:you\s+)?(?:please\s+)?(?:just\s+)?"
            r"(?:write|compose|draft|tell)\s+(?:me\s+)?(?:a|an|some)\s+(?:short\s+|funny\s+|new\s+|original\s+)*"
            r"(?:poem|haiku|sonnet|limerick|short\s+story|joke)\b",
            low,
        ) and not re.search(r"\b(?:that|it|this|shorter|longer|spicier|about\s+that)\b", low):
            return idx
        # 1. Explicit cross-turn discourse link (unbounded length)
        if _EPISODE_LINK_RE.search(low):
            continue
        # 2. Shared filename continuity with the immediately preceding turn slice (`turns[prev_u:idx]`)
        cur_files = {m.lower() for m in _EPISODE_FILE_RE.findall(low)}
        if cur_files:
            prev_blob = "\n".join(
                (getattr(turns[j], "content", "") or "") + " " + " ".join(getattr(turns[j], "tool_calls", ()) or ())
                for j in range(prev_u, idx)
            ).lower()
            if any(fn in prev_blob for fn in cur_files):
                continue
        # 3. Short anaphoric / elliptical follow-up (<= 9 words, e.g. 'Is that prime?', 'tomorrow', 'for 6 people')
        if len(words) <= 9 and _EPISODE_SHORT_ANAPHORA_RE.search(low):
            if is_anaphoric_code_cont or (not starts_heavy_task and not re.match(r"^(?:write|create|implement|run\s+pytest|give\s+me\s+a|tell\s+me\s+a\s+joke|who\s+is)\b", low)):
                continue
        # 3b. Emphatic follow-up / exasperation ('whats the weather!!??') or short elliptical topic retry sharing domain noun with turns[prev_u]
        if len(words) <= 10 and re.search(r"[!?]{2,}", txt):
            continue
        if len(words) <= 9:
            prev_u_low = (getattr(turns[prev_u], "content", "") or "").lower()
            wx_dom = ("weather", "forecast", "temperature", "rain", "raining", "precipitation", "precip", "snow", "wind", "humidity", "sunny", "cloudy", "overcast")
            both_wx = any(w in low for w in wx_dom) and any(w in prev_u_low for w in wx_dom)
            shared_dom = both_wx or any(
                dw in low and dw in prev_u_low
                for dw in ("stock", "share", "price", "market", "recipe", "amendment", "bill", "declaration")
            )
            if shared_dom and (both_wx or len(words) <= len(prev_u_low.split())):
                continue
        # 4. Short 1-to-4 word reactions/acknowledgments ("fuck ya", "thanks!", "nice one") that are NOT standalone wh-/command queries
        if len(words) <= 4 and not re.match(
            r"^(?:hi|hello|hey|who|what|whats|what's|where|when|which|write|create|run|compute|calculate|evaluate|give|show|list|find|fix)\b",
            low,
        ):
            continue
        # Standalone new topic! Commit turns[:idx] to archival_tape and start active SSM episode at `idx`.
        return idx
    return non_sys


def router_context_ids(tokens: Sequence[int], tok, read: str = "session") -> list[int]:
    """Slice ``tokens`` for the router. Under ``last_user``, short referential or ordinal/file-lifecycle follow-ups
    (e.g. 'use web_search', 'in order of the strings', 'whats the first string', 'what is the FULL filepath',
    'can you use mv to move it to my ~/Desktop/') prepend ONLY the preceding anchor user turn(s)
    (never long assistant/tool dumps), preserving clean topic switches on standalone questions and long-range memory queries."""
    import re
    global _FOLLOWUP_RE, _SELF_CONTAINED_RE
    ids = list(tokens)
    u = tok.encode("user\n")
    if read != "last_user":
        a = first_user(ids, tok.im_start, u)
        return ids[a:]
    starts = [i for i in range(len(ids) - len(u)) if ids[i] == tok.im_start and ids[i + 1:i + 1 + len(u)] == u]
    if not starts:
        return ids
    last = starts[-1]
    # Slice ONLY the latest user turn (+ open assistant header), never mid-turn `<|tool_result|>` pytest/web stdout!
    im_end = tok.im_end
    u_body_start = last + 1 + len(u)
    u_body_end = next((j for j in range(u_body_start, len(ids)) if ids[j] == im_end), len(ids))
    asst_head = [tok.im_start] + tok.encode("assistant\n")
    u_turn_end = min(len(ids), u_body_end + 1 + len(tok.encode("\n")))
    if (u_body_end - u_body_start) > 360:
        # Focus router view on the opening framing + trailing question/instruction so middle document prose does not drown out user intent
        tail = (
            ids[last : u_body_start + 96]
            + ids[max(u_body_start + 96, u_body_end - 180) : u_turn_end]
            + (asst_head if u_body_end < len(ids) else [])
        )
    else:
        tail = ids[last:u_turn_end] + (asst_head if u_body_end < len(ids) else [])
    txt = tok.decode([t for t in ids[max(u_body_start, u_body_end - 220):u_body_end] if t < 199999]).strip()
    norm_persona = normalize_user_persona_names(txt) if (u_body_end - u_body_start) <= 120 else txt
    low = norm_persona.lower()
    if (u_body_end - u_body_start) <= 120 and norm_persona != txt:
        specials = [t for t in ids[u_body_start:u_body_end] if t >= 199999]
        tail = ids[last:u_body_start] + specials + tok.encode(norm_persona) + [im_end] + tok.encode("\n") + asst_head
        txt = norm_persona
    if (
        len(txt) <= 120
        and "/" not in txt
        and not re.search(r"\b\d{4}-\d{2}-\d{2}\b|\.(?:py|js|ts|rs|go|sh|c|cpp|h|csv|txt|json|yaml|yml|toml|md|log)\b", low)
        and re.search(r"(?<=\d)-(?=\d)", txt)
    ):
        specials = [t for t in ids[u_body_start:u_body_end] if t >= 199999]
        norm_txt = re.sub(r"(?<=\d)-(?=\d)", " - ", txt)
        norm_txt = re.sub(r"(?i)^what'?s\b", "what is", norm_txt)
        tail = ids[last:u_body_start] + specials + tok.encode(norm_txt) + [im_end] + tok.encode("\n") + asst_head
    is_meta_web_followup = bool(re.search(r"\b(?:use\s+web_search|web_search|look\s+it\s+up|check\s+online|google\s+it|search\s+for\s+it)\b", low)) and (u_body_end - last) <= 32
    if len(starts) < 2 or ((u_body_end - last) > 52 and not is_meta_web_followup):
        return tail
    if _FOLLOWUP_RE is None:
        _FOLLOWUP_RE = re.compile(
            r"(\b(?:it|that|that's|thats|this|those|them|he|she|him|her|his|hers|they|their|"
            r"wrong|false|incorrect|wdym|not\s+funny|another\s+one|tell\s+me\s+another|try\s+again|"
            r"tomorrow|tonight|this\s+week|this\s+weekend|next\s+\d+\s+days?|next\s+week|\d+\s*-?\s*days?\b|"
            r"the\s+stock|the\s+shares?|the\s+share\s+price|the\s+ticker|the\s+market\s+cap|the\s+weather|the\s+forecast|the\s+price|"
            r"(?:what|how)\s+about\b|^\s*(?:and\s+)?(?:in|for)\s+[a-z]{2,}|[!?]{2,}|"
            r"full|complete|more|again|instead|also|same|above|"
            r"all\s+\d+|all\s+of\s+them|(?:the|that|this|which)\s+(?:[a-z0-9_-]+\s+){0,2}ones?|"
            r"first|second|third|fourth|fifth|sixth|last|next|previous|order|string\s+by\s+string|step\s+by\s+step|one\s+by\s+one|which\s+one|"
            r"filepath|file\s+path|full\s+path|absolute\s+path|just\s+created|just\s+wrote|just\s+made|"
            r"move\s+it|copy\s+it|delete\s+it|remove\s+it|rename\s+it|read\s+it|open\s+it|"
            r"for\s+\d+\s*(?:people|servings?|guests?|persons?)|halve|double|scale|"
            r"use\s+web_search|web_search|look\s+it\s+up|look\s+up|check\s+online|google\s+it|search\s+for\s+it|"
            r"valid|fix|iterative|recursive|explain|why|how\s+come)\b|"
            r"^\s*(?:please\s+)?(?:(?:give|show|send|write|share|list)\s+(?:me\s+)?)?(?:the\s+|a\s+|full\s+)?(?:recipe|ingredients|instructions|steps|directions|example|examples|details|summary|breakdown|citations?|sources?|amendments?)(?:\s+please|\s+for\s+(?:it|that|this|them))?\s*[?!.]*$|"
            r"^\s*(?:why|how)\s*\?*\s*$)",
            re.IGNORECASE,
        )
        # NOTE: `(?:my|your)\b` ONLY (never `the`!) so 'whats the first string' / 'what is the FULL filepath' check _FOLLOWUP_RE!
        _SELF_CONTAINED_RE = re.compile(
            r"(\b(?:remember|asked\s+you|told\s+you|earlier|in\s+this\s+workspace|across\s+both|"
            r"first\s+message|opening\s+message|last\s+thing\s+you\s+remember|what\s+have\s+we\s+talked|summarize\s+our\s+(?:chat|conversation))\b|"
            r"\brename\s+[`'\"]?[a-zA-Z_]\w*|"
            r"^\s*(?:(?:and|cool|ok|okay|so|hey|wait|btw|now)[,\s]+)*(?:who|what|whats|what's|where|when|which)\s+(?:(?:is|was|are|were)\s+)?(?:my|your)\b|"
            r"\b(?:your\s+(?:new\s+)?name\s+is|call\s+me|my\s+name\s+is|you\s+are|you're)\b|"
            r"^\s*(?:stop\s+saying\s+that|stop\s+it)\s*[?!.]*\s*$)",
            re.IGNORECASE,
        )
    if _SELF_CONTAINED_RE.search(low):
        return tail
    # Also detect when the intervening assistant message was a short clarification question ending in '?'
    a_hdr = tok.encode("assistant\n")
    prev_asst_q = False
    for j in range(starts[-2] + 1, last - len(a_hdr)):
        if ids[j] == tok.im_start and ids[j + 1 : j + 1 + len(a_hdr)] == a_hdr:
            a_end = next((m for m in range(j + 1 + len(a_hdr), last) if ids[m] == im_end), last)
            a_txt = tok.decode([t for t in ids[j + 1 + len(a_hdr) : a_end] if t < 199999]).strip()
            if a_txt and len(a_txt) <= 280 and a_txt.endswith("?"):
                prev_asst_q = True
    # Bare 1-word "why?" / "how?" reactions are referential follow-ups, NOT standalone wh-questions
    is_bare_reaction = bool(re.match(r"^\s*(?:why|how)\s*\?*\s*$", low))
    is_standalone_wh = (not is_bare_reaction) and bool(re.match(r"^(who|what|whats|what's|where|when|which)\b", low)) and not bool(_FOLLOWUP_RE.search(low))
    if not prev_asst_q and (is_standalone_wh or not bool(_FOLLOWUP_RE.search(low))):
        return tail

    # Prepend preceding user turn(s); if `starts[-2]` was itself a short follow-up (<= 22 tokens), chain up to 3 user turns
    # (bounded to <= 192 total prefix tokens) so 3-to-4-turn follow-up chains ('guitar -> in order -> whats the first string' or
    # 'create imadethis.txt -> file path -> FULL filepath -> mv it to ~/Desktop/') keep their anchor turn!
    prefix_chunks: list[list[int]] = []
    tot_prefix = 0
    for back in range(2, min(len(starts) + 1, 6)):
        p_idx = starts[-back]
        next_bound = starts[-back + 1]
        p_end = next((j for j in range(p_idx + 1 + len(u), next_bound) if ids[j] == im_end), next_bound)
        chunk = ids[p_idx : min(next_bound, p_end + 2)]
        if len(chunk) > 192:
            chunk = chunk[:192]
        if prefix_chunks and tot_prefix + len(chunk) > 192:
            break
        prefix_chunks.append(chunk)
        tot_prefix += len(chunk)
        # Stop walking back once we hit a substantive anchor turn (> 18 tokens or containing no follow-up pronoun)
        p_txt = tok.decode([t for t in ids[p_idx + 1 + len(u) : p_end] if t < 199999]).strip().lower()
        if (p_end - (p_idx + 1 + len(u))) > 18 or not _FOLLOWUP_RE.search(p_txt):
            break
    prefix_ids: list[int] = []
    for ch in reversed(prefix_chunks):
        prefix_ids.extend(ch)
    return prefix_ids + tail


def load_combiner(path, info: dict):
    """``chat/combiner.py``'s combiner. It reads its file with the safetensors package, which the Mac's chat environment does not
    install (mlx, numpy, tiktoken only): without the package the file is read with MLX's own safetensors reader."""
    try:
        import safetensors.numpy  # noqa: F401
    except ImportError:
        import sys
        import types

        import mlx.core as mx
        import numpy as np
        mod = types.ModuleType("safetensors.numpy")
        mod.load_file = lambda f: {k: np.array(v) for k, v in mx.load(str(f)).items()}
        pkg = types.ModuleType("safetensors")
        pkg.numpy = mod
        sys.modules.setdefault("safetensors", pkg)
        sys.modules["safetensors.numpy"] = mod
    from soma_bptt.chat.combiner import Combiner
    return Combiner(path, info)


def pi_tfidf_router(path, info: dict, tok, allowed=None):
    """The tf-idf router of a four-body system of PIMIX.md (``mix/ceil.py`` trained it): it reads the first user turn, at most 1,024
    tokens from its start (``read_user``), or the first 256 tokens of the session (``read256``)."""
    from soma_bptt.chat.router import TfidfRouter

    class PiTfidf(TfidfRouter):
        reads_window = True                                          # the engine passes the text from the session's start

        def scores(self, ids):
            ids = list(ids)
            if info.get("read", "read_user") == "read256":
                return super().scores(ids[:256])
            a = first_user(ids, tok.im_start, tok.encode("user\n"))
            if info.get("read") == "read_turn":
                return super().scores(ids[max(a, len(ids) - 512):])
            return super().scores(ids[a:a + 1024])
    return PiTfidf(path, info["classes"], int(info.get("window", 1024)), allowed=allowed)


def pi_mamba_router(path, info: dict, tok, dtype, seed_weight: float, k: int, allowed=None, read: str = "session"):
    """The Mamba router of PIMIX.md (``mix/mrouter.py``): the body reads the session from its first user turn; the head is read at the
    last token before the assistant's turn. A head that does not score the seed (``pair``, ``nll``): the seed gets ``seed_weight`` and
    the chosen experts share the rest by their scores (``mix/comb.py: share_lw``). ``read``: "session" (from the first user turn, every
    shipped system) or "last_user" (from the last user turn: ROUNDS.md ``rlast``, behind the manifest flag ``pi.mix.router_read``)."""
    import math

    import numpy as np
    from soma_bptt.chat.mrouter import MambaRouter

    class PiMamba(MambaRouter):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.Wn, self.bn = np.array(self.W), np.array(self.b)        # numpy, made here: the pi server answers in another thread, and MLX arrays made in this one cannot be used there ("There is no Stream(cpu, 0) in current thread")

        def head(self, h):
            import mlx.core as mx
            return np.array(h.astype(mx.float32)) @ self.Wn.T + self.bn

        def scores(self, ids):
            ctx = router_context_ids(ids, tok, read=read)
            names, z = super().scores(ctx)
            if not info.get("seed_class", False):
                live_k = int(getattr(self.engine, "k", k) or k)
                z = np.array(z, dtype=np.float32)
                top = np.sort(z[1:][np.isfinite(z[1:])])[::-1][:max(1, live_k - 1)].astype(np.float64)
                z[0] = math.log(seed_weight / (1.0 - seed_weight)) + float(top.max() + np.log(np.exp(top - top.max()).sum()))
            return names, z
    return PiMamba(path, dict(info, read=1), dtype, allowed=allowed)       # (the research router's "read" is a token count; ours reads the whole session from the first user turn)


class SwitchEngine:
    """One body at a time (PIMIX.md section 11.5): engine ``a`` runs the pi seed, engine ``b`` the tool-session expert in the seed's
    slot. At the start of an assistant turn, once the session has tools (rule ``call``: a tool call or a tool result is in it; rule
    ``sys``: the system turn names read, bash, edit and write), ``b`` reads the session so far and decodes from then on. One way per
    session; ``reset`` goes back to the seed. Everything else is the active engine's."""

    takes_scored = False

    def __init__(self, a, b, rule: str, tok) -> None:
        object.__setattr__(self, "_e", [a, b])
        object.__setattr__(self, "_i", 0)
        object.__setattr__(self, "rule", rule)
        object.__setattr__(self, "tok", tok)
        object.__setattr__(self, "switches", [])

    def __getattr__(self, name):
        return getattr(self._e[self._i], name)

    @property
    def members(self):
        return ["seed"] if self._i == 0 else [self.expert_name]

    def reset(self) -> None:
        for e in self._e:
            e.reset()
        object.__setattr__(self, "_i", 0)

    def feed(self, ids, scored=None) -> None:
        self._e[self._i].feed(ids)

    def _has_tools(self, tk) -> bool:
        if "call" in self.rule and (self.tok.tool_call in tk or self.tok.tool_result in tk):
            return True
        if "sys" in self.rule:
            s = self.tok.encode("system\n")
            ims = [i for i, t in enumerate(tk[:8000]) if t == self.tok.im_start][:2]
            if ims and list(tk[ims[0] + 1:ims[0] + 1 + len(s)]) == s:
                txt = self.tok.decode([t for t in tk[ims[0]:ims[1] if len(ims) > 1 else len(tk)] if t < 199999]).lower()
                return all(w in txt for w in ("read", "bash", "edit", "write"))
        return False

    def generate(self, max_new: int = 512, stop=(), turn_start: bool = True):
        a, b = self._e
        if turn_start and self._i == 0 and self._has_tools(a.tokens):
            import time
            t0 = time.perf_counter()
            hist = list(a.tokens)
            b.reset()
            b.feed(hist)
            object.__setattr__(self, "_i", 1)
            self.switches.append({"pos": len(hist), "seconds": round(time.perf_counter() - t0, 3)})
        yield from self._e[self._i].generate(max_new, stop, turn_start)


class PiChat(ChatSession):
    """``ChatSession``'s interface (the terminal chat and the research server use it) over a ``PiSession``: the tape is on, tool
    calls are shown as text (the terminal chat runs no tools)."""

    is_pi = True

    def __init__(self, engine, tok, system: str = "", max_new: int = 1024, **pi_kw) -> None:
        self.pi = PiSession(engine, tok, max_new, **pi_kw)
        self.tape = self.pi.tape
        super().__init__(engine, tok, system, max_new)

    def reset(self) -> None:
        self.pi.reset()
        self.open_turn, self.turns, self.started, self.last = False, [], False, {}

    def load_history(self, turns: Sequence[tuple]) -> None:
        from soma_bptt.data.chatfmt import Turn
        self.reset()
        self._pending = [Turn(r, t) for r, t in turns]
        self.turns, self.started = list(turns), True

    def ask(self, text: Optional[str], max_new: Optional[int] = None, stop_text: Sequence[str] = ()) -> Iterator[str]:
        from soma_bptt.data.chatfmt import Turn
        new = list(getattr(self, "_pending", []))
        self._pending = []
        if not self.started and self.system:
            new.append(Turn("system", self.system))
        self.started = True
        if text is not None:
            new.append(Turn("user", text))
            self.turns.append(("user", text))
        self.pi.read(new)
        shown = ""
        for kind, val in self.pi.answer(max_new or self.max_new):
            piece = val if kind == "text" else "\n[tool call, not run here] " + val["raw"] + "\n"
            shown += piece
            yield piece
            if any(s and s in shown for s in stop_text):
                break
        self.open_turn = True
        self.turns.append(("assistant", shown))
        self.last = dict(self.pi.last, text=shown, overall_tok_s=self.pi.last.get("decode_tok_s", 0.0))


def build(a, log=print):
    """(session, engine, library) for a pi library, from the parsed arguments of ``python -m soma_bptt.chat``."""
    from soma_bptt.chat import engine as E
    from soma_bptt.chat import fetch as F
    from soma_bptt.chat.router import TfidfRouter
    from soma_bptt.data.tokenizer import get_tokenizer
    tok = get_tokenizer()
    eff_lib, eff_man = resolve_pi_lib_and_manifest(a.lib, getattr(a, "manifest", None))
    library = F.Library(source(getattr(a, "source", ""), eff_lib), eff_lib, eff_man, log=log)
    man = library.man
    cfg = man.get("pi", {})
    head = E.load_head(library.path("head"), E.DTYPES[a.dtype])
    from soma_bptt.chat.session import body_cache
    bodies = body_cache(library, eff_lib, a.dtype, 16, getattr(a, "preload_mb", None), log=log)   # --preload-mb; keep=16 pins top 12-16 experts while staying lean on 16 GB Macs
    router, combiner = None, None
    routers = man.get("router", {})
    mix = cfg.get("mix") or {}                                       # a four-body system of PIMIX.md (release/make_mix.py): its router's read, cadence and weights
    if mix:
        from .routing import validate_router_coverage
        info = routers.get("mamba", routers.get("tfidf", {}))
        validate_router_coverage({"experts": list(library.experts), "forced_only": mix.get("forced_only", [])}, info.get("classes", []))
    hidden_mix = bool(mix and mix.get("mix_space") == "hidden")
    allowed_experts = set(library.experts)
    if hidden_mix:
        # Never mix raw pretrain-only web leaves (`leaf_ctree7_*` or `warm_seed == "mn-seed-a-final-81m"`) in `pi` chat/tool/tape
        # hidden space: pretrain-only leaves never saw `<|im_start|>`, `<|im_end|>`, `<|tool_call|>`, or `<|tape_on|>`, whereas all
        # `3,023` `piseed-81m` / `pi_harness` experts share the exact `pi` chat/tool/tape token grammar and hidden frame.
        pi_aligned = {
            e.get("vertex", e.get("id")) for e in man.get("experts", [])
            if bool(e.get("pi_post_trained") or e.get("v10_post_trained"))
            or ("leaf_ctree7_" not in str(e.get("source", "")) and str(e.get("warm_seed", "")) != "mn-seed-a-final-81m")
        }
        if pi_aligned:
            allowed_experts = pi_aligned & set(library.experts)
    if os.environ.get("MAMBANEST_OFFLINE", "") not in ("", "0"):
        local_on_disk = set(library.cached()) & allowed_experts
        if local_on_disk:
            allowed_experts = local_on_disk
    if mix and "mamba" in routers and "centroids" in routers:
        from .router_2048_mlx import build_pi_2048_router
        router = build_pi_2048_router(library, tok, E.DTYPES[a.dtype], mix, allowed=allowed_experts)
    elif mix and "mamba" in routers:
        router = pi_mamba_router(library.path("router:mamba"), routers["mamba"], tok, E.DTYPES[a.dtype], float(mix.get("seed_weight") or 0.95), int(mix.get("k", 4)), allowed=allowed_experts,
                                 read=str(mix.get("router_read") or "session"))
    elif mix and "tfidf" in routers:
        router = pi_tfidf_router(library.path("router:tfidf"), routers["tfidf"], tok, allowed=allowed_experts)
    elif "tfidf" in routers:
        info = routers["tfidf"]
        router = TfidfRouter(library.path("router:tfidf"), info["classes"], info.get("window", 256), allowed=allowed_experts)
    weights = a.weights
    if mix:
        if hidden_mix:
            if "correction" in routers:
                raise ValueError("hidden-state mixture bundles cannot use legacy probability corrections")
            if "combiner" in routers and a.weights in ("auto", "combiner"):
                from .hidden_mlx import HiddenCombinerMLX
                combiner = HiddenCombinerMLX.load(library.path("router:combiner"), routers["combiner"])
            weights = "combiner" if combiner is not None else ("router" if a.weights in ("auto", "combiner") else a.weights)
        else:
            if "combiner" in routers and a.weights in ("auto", "combiner"):
                combiner = load_combiner(library.path("router:combiner"), routers["combiner"])
            weights = "combiner" if combiner is not None else ("router" if a.weights in ("auto", "combiner") else a.weights)
            if combiner is not None and "correction" in routers and os.environ.get("MAMBANEST_PI_CORR", "1") != "0":      # the logit correction (PIMIX.md section 13; runtime/corr.py)
                from .corr import CorrCombiner, Correction
                combiner = CorrCombiner(combiner, Correction.load(library.path("router:correction"), routers["correction"]))
    sm = dict(cfg.get("sampler", {}))
    cg = os.environ.get("MAMBANEST_PI_CALL_GREEDY", "")                # "1" / "0": the most likely token inside a tool call, whatever the manifest says
    call_greedy_on = (cg == "1") if cg != "" else bool(sm.get("call_greedy", True))
    # Clean anti-repetition defaults (`temp=0.18`, `min_p=0.08`, `rep=1.05`) that preserve Python code identifiers/brackets while preventing prose loops
    if call_greedy_on:
        sm.setdefault("temperature", 0.18)
        sm.setdefault("min_p", 0.08)
        sm.setdefault("repetition_penalty", 1.05)
        sm.setdefault("frequency_penalty", 0.0)
        sm.setdefault("presence_penalty", 0.0)
    for key, var in (("temperature", "MAMBANEST_PI_TEMP"), ("min_p", "MAMBANEST_PI_MIN_P"), ("repetition_penalty", "MAMBANEST_PI_REP"),
                     ("frequency_penalty", "MAMBANEST_PI_FREQ"), ("presence_penalty", "MAMBANEST_PI_PRES")):   # a measurement's override of the manifest's sampler (docs/agents/macparity.md)
        if os.environ.get(var, "") != "":
            sm[key] = float(os.environ[var])
    sampler = E.Sampler(float(sm.get("temperature", a.temp)), float(sm.get("min_p", a.min_p)), a.top_k, float(sm.get("repetition_penalty", a.rep)), -1 if getattr(a, "seed", None) is None else int(a.seed),
                        call_greedy=call_greedy_on, call_tokens=(tok.tool_call, tok.end_tool_call),
                        frequency_penalty=float(sm.get("frequency_penalty", 0.0)), presence_penalty=float(sm.get("presence_penalty", 0.0)))
    env_tools = os.environ.get("MAMBANEST_PI_TOOLS")                 # set by the launcher: what was chosen for this run ("off" or a comma list)
    tools = (env_tools not in ("off", "")) if env_tools is not None else any(parse_tools(cfg.get("tools", False)).values())
    tape = bool(cfg.get("tape", True))
    window = int(cfg.get("window", 0)) or (1 << 40)
    from .device_k import runtime_k
    k = runtime_k(a, man, os.environ.get("MAMBANEST_K_TABLE", "~/.cache/mambanest/device_k.json"),
                  1 + len(library.experts), log) if router is not None and library.experts else 1
    cadence = a.reroute if a.reroute in ("once", "turn") else int(a.reroute)
    sw = cfg.get("switch") or {}
    if sw:                                                           # one body at a time: the seed, or the tool-session expert once the session has tools
        def one(get):
            return E.Engine(head, get, man["model"]["vocab_size"], man["model"]["d_model"], None, 1, "once", "router", window=window, stride=int(cfg.get("stride", 2048)),
                            dtype=a.dtype, sampler=sampler, ban=banned(tok, tools, tape), ensure=library.ensure)
        xname = sw["expert"]
        engine = SwitchEngine(one(bodies), one(lambda n: bodies(xname if n == "seed" else n)), sw.get("rule", "call"), tok)
        object.__setattr__(engine, "expert_name", xname)
        library.in_use = lambda: (xname,)
        session = PiChat(engine, tok, a.system, a.max_tokens, tape=tape, min_after=int(cfg.get("min_after", 0)), backoff=bool(cfg.get("backoff", False)), fuzzy=bool(cfg.get("fuzzy", False)))
        session.tools = tools
        return session, engine, library
    if mix:                                                          # as the system was trained and tested: the choice at the first assistant turn (or at every one), the seed always in
        Eng = E.Engine
        eng_extra = {}
        if hidden_mix:
            from .hidden_mlx import hidden_engine
            from .seed_upgrade_mlx import TShirtSeedStore, default_tshirt_source, dual_width_seed_engine
            Eng = dual_width_seed_engine(hidden_engine(E.Engine))
            bmap: dict[str, int] = {}
            for idx, e in enumerate(man.get("experts", [])):
                pos_i = int(e.get("position", idx))
                for k_nm in (e.get("id"), e.get("vertex")):
                    if k_nm:
                        bmap[str(k_nm)] = pos_i
            eng_extra["body_id_map"] = bmap
            eng_extra["seed_size"] = getattr(a, "seed_size", None) or os.environ.get("MAMBANEST_SEED_SIZE", "800m")
            eng_extra["tshirt_store"] = TShirtSeedStore(default_tshirt_source(source(getattr(a, "source", ""), a.lib)), log=log)
            eng_extra["manifest_seed_floor"] = float(mix.get("seed_floor", 0.0) or 0.0)
            if "dual_width_gate" in routers and library.have("router:dual_width_gate"):
                eng_extra["gate_override_path"] = library.path("router:dual_width_gate", quiet=True)
        elif combiner is not None and hasattr(combiner, "corr"):
            from .corr import corr_engine
            Eng = corr_engine(E.Engine)
        mix_cad = cadence if getattr(a, "reroute_explicit", False) else mix.get("cadence", "once")
        default_re = 0 if mix_cad == "turn" else 2048
        if getattr(a, "reroute_every", None) is not None:
            eff_re = int(a.reroute_every)
        elif mix_cad in ("once", "turn"):
            eff_re = 0
        elif getattr(a, "reroute_explicit", False):
            eff_re = int(mix_cad)
        else:
            eff_re = int(mix.get("reroute_every", default_re))
        engine = Eng(head, bodies, man["model"]["vocab_size"], man["model"]["d_model"], router, k, mix_cad, weights, window=window, stride=int(cfg.get("stride", 2048)),
                          dtype=a.dtype, sampler=sampler, ban=banned(tok, tools, tape), route_window=1, seed_slot="forced", ensure=library.ensure, route_first="prompt", combiner=combiner,
                          state_dtype=os.environ.get("MAMBANEST_STATE") or str(cfg.get("state") or ""),
                          reroute_every=eff_re,
                          **eng_extra)   # the manifest's pi.state (release/make_mix.py --state); the variable wins
        engine.have_body = library.have
        engine.takes_scored = (combiner is not None) and not hidden_mix   # hidden-space mixing does not rebuild legacy probability histories
        if router is not None:
            router.engine = engine
    else:
        engine = E.Engine(head, bodies, man["model"]["vocab_size"], man["model"]["d_model"], router, k, cadence, a.weights, window=window, stride=int(cfg.get("stride", 2048)),
                          dtype=a.dtype, sampler=sampler, ban=banned(tok, tools, tape), seed_slot=a.seed_slot, ensure=library.ensure,
                          route_first="prompt" if a.first_route == "prompt" else "window")
        engine.have_body = library.have
    library.in_use = lambda: tuple(engine.members)
    session = PiChat(engine, tok, a.system, a.max_tokens, tape=tape, min_after=int(cfg.get("min_after", 0)), backoff=bool(cfg.get("backoff", False)), fuzzy=bool(cfg.get("fuzzy", False)))
    session.tools = tools
    session.tools_configured = [x.strip() for x in (env_tools or "").split(",") if x.strip() and x.strip() != "off"] if env_tools is not None else (
        list(BUILTIN) + ["web_search", "web_fetch"] if tools else []
    )
    return session, engine, library


def app(session, engine, library):
    """The server application: pi's tool calls on the wire when the manifest switches tools on."""
    from .server import PiApp
    ap = PiApp(session.pi, engine, library, tok=session.tok, tools=bool(getattr(session, "tools", False)), log=answer_log(os.environ.get("MAMBANEST_PI_LOG", "")))
    ap.tools_configured = list(getattr(session, "tools_configured", []))
    return ap


def answer_log(path: str):
    """``MAMBANEST_PI_LOG=<file>``: one JSON line per answer (speed, time to first token, bodies, calls); used by the profile. None = no log."""
    if not path:
        return None
    import json

    class Log(list):
        def append(self, r) -> None:
            with open(path, "a") as f:
                f.write(json.dumps(r) + "\n")
    return Log()


def manifest_tools(a):
    """The library's own default for pi's tools (its manifest's ``pi.tools``: true, false or a list)."""
    from soma_bptt.chat import fetch as F
    eff_lib, eff_man = resolve_pi_lib_and_manifest(a.lib, getattr(a, "manifest", None))
    return F.Library(source(getattr(a, "source", ""), eff_lib), eff_lib, eff_man, log=lambda s: None).man.get("pi", {}).get("tools", False)
