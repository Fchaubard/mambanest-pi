"""Structured Conversational Session Memory, Persona Separation, Casual Input Normalization,
and Multi-Turn Entity/Pronoun Follow-Up Grounding for the MambaNest `pi` Harness.

Solves four systemic small-SSM (`812M` / `4B` Mamba-2) failure classes without breaking live token streaming:
  1. **Casual terminal contractions & typos**: normalizes `im francois` -> `I'm francois`, `bday` -> `birthday`,
     `whats` -> `what's`, `tmrw` -> `tomorrow`, etc. on natural-language chat turns (never touching code/paths/math).
  2. **Strict user-vs-assistant identity separation**: extracts `user_name`, `assistant_name` (default `pi`), and
     explicit `user_facts` strictly from `user` turns (most recent declaration wins; never polluted by assistant mistakes),
     appends a compact `# Session Context` block to the system prompt, bans external tools on self-introductions
     (`im francois`, `call me francois`), and blocks `"I'm <user_name>"` role-inversion.
  3. **Multi-turn entity & pronoun follow-up resolution**: tracks `active_entity` + `active_entity_evidence` across
     `web_search` / `web_fetch` turns so follow-ups like `whats her birthday`, `when is her bday?`, `how old is she?`,
     `where was she born?`, `how tall is he?`, `whats their stock price?`, `whats its capital?` resolve pronouns to
     `active_entity`, archive the prior long assistant summary (eliminating Mamba-2 self-parroting), and either surface
     the already-retrieved verified fact directly or trigger a clean resolved `web_search`.
  4. **Anti-parroting detection**: detects if an initial zero-tool generation starts parroting the previous assistant
     turn verbatim on a new question.
"""
from __future__ import annotations

import datetime
import re
from dataclasses import dataclass, field
from typing import Optional, Sequence

NON_NAME_WORDS = frozenset({
    "a", "an", "the", "not", "no", "yes", "yeah", "yep", "nope", "nah",
    "here", "there", "back", "ready", "done", "finished", "set",
    "good", "great", "fine", "ok", "okay", "well", "alright", "cool", "awesome",
    "tired", "exhausted", "sleepy", "hungry", "thirsty", "full",
    "happy", "glad", "excited", "pumped", "proud", "grateful",
    "sad", "upset", "mad", "angry", "annoyed", "frustrated", "disappointed", "worried", "afraid", "scared",
    "confused", "lost", "stuck", "unsure", "uncertain", "sure", "certain", "positive",
    "busy", "free", "available", "away", "online", "offline", "home", "outside", "inside",
    "sick", "ill", "cold", "hot", "warm", "freezing", "bored", "curious", "interested",
    "new", "old", "young", "late", "early", "on", "in", "at", "from", "with", "for", "to", "of", "about",
    "just", "still", "also", "really", "very", "so", "too", "pretty", "quite", "super",
    "trying", "looking", "working", "testing", "using", "running", "asking", "wondering", "thinking",
    "going", "doing", "having", "getting", "making", "writing", "building", "debugging", "fixing",
    "checking", "reading", "learning", "studying", "coding", "programming", "training", "calling",
    "talking", "chatting", "hoping", "waiting", "starting", "stopping", "leaving", "coming",
    "sorry", "kidding", "joking", "serious", "right", "wrong", "correct",
    "pi", "mambanest", "assistant", "ai", "bot", "model", "agent", "user", "human",
    "years", "year", "months", "days", "male", "female", "student", "professor", "engineer", "developer", "doctor",
    "awake", "asleep", "alone", "broke", "rich", "poor", "tall", "short", "single", "married",
    "american", "french", "british", "canadian", "german", "indian", "chinese", "japanese", "korean", "spanish", "italian", "mexican", "australian",
    "founder", "ceo", "cto", "researcher", "scientist", "physicist", "mathematician", "analyst", "manager", "director", "intern", "author", "writer", "designer", "artist", "teacher", "lawyer", "nurse",
})

_CODE_OR_CMD_RE = re.compile(
    r"(?:```|`[^`]+`|https?://|(?:^|\s)(?:\./|\.\./|~/|/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+)|"
    r"\b(?:def|class|import|from|return|SELECT|INSERT|UPDATE|DELETE|sudo|chmod|chown|mkdir|pytest|python3?|pip|uv|git|npm|node)\b|"
    r"\b[\w.-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|txt|md|json|yaml|yml|toml|csv|log|sql|html|css|zip|safetensors)\b)"
)

_CASUAL_SUBS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"(?i)(^|[.!?,;\s]+)\bim\s+(?=[A-Za-zÀ-ÖØ-öø-ÿ])"), r"\1I'm "),
    (re.compile(r"(?i)\bwhats\b"), "what's"),
    (re.compile(r"(?i)\bwhos\b"), "who's"),
    (re.compile(r"(?i)\bwheres\b"), "where's"),
    (re.compile(r"(?i)\bwhens\b"), "when's"),
    (re.compile(r"(?i)\bhows\b"), "how's"),
    (re.compile(r"(?i)\bdont\b"), "don't"),
    (re.compile(r"(?i)\bcant\b"), "can't"),
    (re.compile(r"(?i)\bwont\b"), "won't"),
    (re.compile(r"(?i)\bdidnt\b"), "didn't"),
    (re.compile(r"(?i)\bisnt\b"), "isn't"),
    (re.compile(r"(?i)\barent\b"), "aren't"),
    (re.compile(r"(?i)\bhavent\b"), "haven't"),
    (re.compile(r"(?i)\bwouldnt\b"), "wouldn't"),
    (re.compile(r"(?i)\bcouldnt\b"), "couldn't"),
    (re.compile(r"(?i)\bshouldnt\b"), "shouldn't"),
    (re.compile(r"(?i)\bthats\b"), "that's"),
    (re.compile(r"(?i)\btheres\b"), "there's"),
    (re.compile(r"(?i)\bheres\b"), "here's"),
    (re.compile(r"(?i)\byoure\b"), "you're"),
    (re.compile(r"(?i)\btheyre\b"), "they're"),
    (
        re.compile(
            r"(?i)\bits\s+(?=(?:not|wrong|incorrect|false|true|right|correct|broken|empty|missing|working|fine|good|bad|ok|okay|a|an|the|still|just|only|actually|really|too|so|very)\b)"
        ),
        "it's ",
    ),
    (re.compile(r"(?i)\bteh\b"), "the"),
    (re.compile(r"(?i)\bbday\b|\bb-day\b"), "birthday"),
    (re.compile(r"(?i)\bdob\b"), "date of birth"),
    (re.compile(r"(?i)\btmrw\b|\btmr\b"), "tomorrow"),
    (re.compile(r"(?i)\bpls\b|\bplz\b"), "please"),
)


def normalize_casual_user_text(text: str) -> str:
    """Normalize casual terminal contractions (`im francois` -> `I'm francois`, `bday` -> `birthday`, `whats` -> `what's`)
    strictly on short conversational prompts, leaving code, commands, URLs, and file paths untouched."""
    s = (text or "").strip()
    if not s or len(s) > 280 or "\n" in s or _CODE_OR_CMD_RE.search(s):
        return text
    out = s
    for pat, rep in _CASUAL_SUBS:
        out = pat.sub(rep, out)
    if "^" in out and "xor" not in out.lower() and "bitwise" not in out.lower():
        out = re.sub(r"(\d+)\s*\^\s*(\d+)", r"\1 to the power of \2", out)
    return out


def _format_name(raw_first: str, raw_last: str = "") -> str:
    def _cap(part: str) -> str:
        p = part.strip(" .,!?;:'\"")
        if not p:
            return ""
        if p.islower() or p.isupper():
            return "-".join(seg[:1].upper() + seg[1:].lower() for seg in p.split("-"))
        return p

    f = _cap(raw_first)
    l = _cap(raw_last) if raw_last else ""
    if l and l.lower() in NON_NAME_WORDS:
        l = ""
    return f"{f} {l}".strip() if l else f


def _title_entity(s: str) -> str:
    words = s.split()
    if all(w.islower() for w in words):
        return " ".join(w.capitalize() if w not in ("of", "the", "in", "and", "for") else w for w in words)
    return s


def extract_user_name_from_utterance(txt: str) -> tuple[Optional[str], bool]:
    """Return `(extracted_name, is_pure_intro)` if `txt` declares the user's name, else `(None, False)`."""
    s = (txt or "").strip()
    if not s or len(s) > 220 or "\n" in s or _CODE_OR_CMD_RE.search(s):
        return None, False
    norm = normalize_casual_user_text(s)

    # Pattern 1: explicit "my name is X", "call me X", "you can call me X"
    m1 = re.search(
        r"(?i)(?:^|[.!?,;\s]+)(?:(?:no|nope|nah|actually|wait|hey|hi|hello|yo|ok|okay)[,!\s]+)*"
        r"(?:my\s+name\s+is|my\s+name'?s|(?:you\s+can\s+|please\s+|just\s+)?call\s+me)\s+"
        r"([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ'-]{1,24})"
        r"(?:\s+([A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'-]{1,24}))?(?=$|[.!?,;]|\s+(?:and|by\s+the\s+way|btw|nice|pleased)\b)",
        norm,
    )
    if m1:
        w1 = m1.group(1)
        w2 = m1.group(2) or ""
        if w1.lower() not in NON_NAME_WORDS:
            nm = _format_name(w1, w2)
            rem = (norm[: m1.start()] + " " + norm[m1.end() :]).strip(" .,!?;:-")
            rem_clean = re.sub(
                r"(?i)^(?:(?:hi|hey|hello|yo|no|nope|nah|actually|wait|ok|okay|well|btw)[,!\s]*|"
                r"(?:nice|pleased|glad)\s+to\s+meet\s+you[,!\s]*|how\s+are\s+you[?!.\s]*)+$",
                "",
                rem,
            ).strip()
            is_pure = ("?" not in s) and (len(norm.split()) <= 10) and (not rem_clean)
            return nm, is_pure

    # Pattern 2: "I'm Francois" / "I am Francois" / "no I am Francois" / "hi im sarah"
    m2 = re.match(
        r"(?i)^\s*(?:(?:hi|hey|hello|yo|sup|good\s+(?:morning|afternoon|evening)|no|nope|nah|actually|wait|ok|okay)[,!.\s]+)*"
        r"(?:i\s+am|i'm|i’m)\s+"
        r"([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ'-]{1,24})"
        r"(?:\s+([A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'-]{1,24}))?"
        r"\s*(?:[!.]+)?\s*(?:(?:nice|pleased|glad)\s+to\s+meet\s+you[!.\s]*)?$",
        norm,
    )
    if m2:
        w1 = m2.group(1)
        w2 = m2.group(2) or ""
        if w1.lower() not in NON_NAME_WORDS:
            return _format_name(w1, w2), True

    # Pattern 2b: "I'm Francois, and I ..." / "i am francois and my server port is 54321"
    m2b = re.match(
        r"(?i)^\s*(?:(?:hi|hey|hello|yo|sup|no|nope|nah|actually|wait|ok|okay)[,!.\s]+)*(?:i\s+am|i'm|i’m)\s+"
        r"([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ'-]{1,24})"
        r"(?:\s+([A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'-]{1,24}))?"
        r"(?:\s*[,;.]\s+|\s+(?:and|but|also|btw|by\s+the\s+way)\s+)",
        norm,
    )
    if m2b and m2b.group(1).lower() not in NON_NAME_WORDS:
        return _format_name(m2b.group(1), m2b.group(2) or ""), False

    return None, False


def extract_assistant_rename(txt: str) -> tuple[Optional[str], bool]:
    s = (txt or "").strip()
    if not s or len(s) > 160 or "?" in s or "\n" in s or _CODE_OR_CMD_RE.search(s):
        return None, False
    m = re.match(
        r"(?i)^\s*(?:(?:hi|hey|hello|ok|okay|from\s+now\s+on|actually|no)[,!.\s]+)*"
        r"(?:your\s+name\s+is|your\s+new\s+name\s+is|i(?:'ll|\s+will|\s+want\s+to)?\s+call\s+you|(?:please\s+)?call\s+yourself)\s+"
        r"([A-Za-z][A-Za-z0-9_-]{1,24})\s*[!.]*$",
        s,
    )
    if m:
        cand = m.group(1)
        if cand.lower() not in NON_NAME_WORDS or cand.lower() in ("pi", "mambanest"):
            return _format_name(cand), True
    return None, False


@dataclass
class SessionState:
    user_name: str = ""
    assistant_name: str = "pi"
    user_facts: dict[str, str] = field(default_factory=dict)
    active_entity: str = ""
    active_entity_evidence: str = ""
    active_place: str = ""
    today_iso: str = ""
    today_human: str = ""


def extract_session_state(turns: Sequence) -> SessionState:
    """Deterministically scan `turns` (strictly reading `user` turns for persona/personal facts and `tool` turns for
    `active_entity` evidence, never trusting `assistant` turns for user facts)."""
    now = datetime.datetime.now()
    st = SessionState(
        today_iso=now.strftime("%Y-%m-%d"),
        today_human=now.strftime("%A, %B %d, %Y"),
    )

    non_sys = 1 if (turns and getattr(turns[0], "role", "") == "system") else 0
    last_u_idx = max((i for i in range(non_sys, len(turns)) if getattr(turns[i], "role", "") == "user"), default=-1)

    for idx in range(non_sys, len(turns)):
        t = turns[idx]
        role = getattr(t, "role", "")
        content = (getattr(t, "content", "") or "").strip()
        if not content:
            continue

        if role == "user":
            u_nm, _ = extract_user_name_from_utterance(content)
            if u_nm:
                st.user_name = u_nm
                st.user_facts["name"] = f"Your name is {u_nm}."

            a_nm, _ = extract_assistant_rename(content)
            if a_nm:
                st.assistant_name = a_nm

            if len(content) <= 320 and "?" not in content and not _CODE_OR_CMD_RE.search(content):
                norm_c = normalize_casual_user_text(content)
                for clause in re.split(r"(?:[.!;]|\band\b)", norm_c):
                    cl = re.sub(
                        r"(?i)^\s*(?:please\s+)?remember(?:\s+two\s+details(?:\s+for\s+later)?|\s+that|\s+these\s+details|\s+these\s+facts)?\s*[:,-]?\s*",
                        "",
                        clause,
                    ).strip()
                    cl = re.sub(r"(?i)^\s*(?:actually|no|wait)[,\s]+", "", cl).strip()
                    m_kv = re.match(
                        r"(?i)^(?:my|our)\s+([a-z][a-z0-9_'-]*(?:\s+[a-z][a-z0-9_'-]*){0,4})\s+(?:is|are|was)\s+([^\n,.!?]{1,80})$",
                        cl,
                    )
                    if m_kv:
                        k_raw = m_kv.group(1).strip().lower()
                        v_raw = m_kv.group(2).strip()
                        if k_raw != "name" and not k_raw.startswith(("question", "problem", "issue", "code", "goal", "turn")):
                            st.user_facts[k_raw] = f"Your {k_raw} is {v_raw}."
                    m_live = re.match(r"(?i)^(?:i\s+live\s+in|i'm\s+from|i\s+am\s+from|i'm\s+based\s+in)\s+([A-Za-z][A-Za-z\s,.-]{1,48})$", cl)
                    if m_live:
                        loc_v = m_live.group(1).strip(" .,")
                        st.user_facts["location"] = f"You live in {loc_v}."
                    m_work = re.match(r"(?i)^(?:i\s+work\s+(?:at|for)|i\s+study\s+at)\s+([A-Za-z0-9][A-Za-z0-9\s&.,'-]{1,48})$", cl)
                    if m_work:
                        wk_v = m_work.group(1).strip(" .,")
                        st.user_facts["workplace"] = f"You work/study at {wk_v}."

            if idx < last_u_idx and len(content) <= 420:
                is_quant_wp = (
                    len(content) >= 75
                    and len(re.findall(r"\b\d+(?:\.\d+)?\b|\$\d+", content)) >= 2
                    and bool(re.search(r"(?i)\b(?:how\s+(?:many|much)|altogether|total|remaining|left|budget|spent|costs?|saving|sold|pages|clips|twice\s+as|half\s+as)\b", content))
                )
                m_dish = None if is_quant_wp else re.search(
                    r"(?i)(?:\brecipe\s+for\s+|how\s+(?:do\s+(?:you|i|we)|to|can\s+i)\s+(?:make|cook|bake|prepare|braise|roast)\s+)([A-Za-z][A-Za-z\s'-]{2,42}?)(?:\s+recipe)?\s*[?.!]*$",
                    content,
                )
                if m_dish:
                    st.active_entity = _title_entity(m_dish.group(1).strip())
                    st.active_entity_evidence = ""
                elif is_quant_wp or _LOCAL_ACTION_WORDS_RE.search(content) or re.search(r"\d+\s*(?:[+\-*/%^]|\*\*)\s*\d+", content):
                    # Clear encyclopedic `active_entity` when the user pivots to a local filesystem, shell, coding, or math task
                    # so prior entities (e.g. 'Alphabet Inc.', 'Sydney Sweeney') never leak into later turns.
                    st.active_entity = ""
                    st.active_entity_evidence = ""
                elif len(content) <= 160:
                    m_subj = re.match(
                        r"(?i)^\s*(?:please\s+)?(?:who\s+(?:is|was)|what\s+(?:is|was)|tell\s+me\s+about|look\s+up)\s+"
                        r"(?:the\s+)?([A-Za-z][A-Za-z0-9.'-]+(?:\s+[A-Za-z][A-Za-z0-9.'-]+){0,4})\s*[?.!]*$",
                        content,
                    )
                    if m_subj:
                        cand_e = m_subj.group(1).strip()
                        if not re.search(r"(?i)\b(?:my|your|our|i|me|you|he|she|her|his|it|its|they|their|weather|time|date|largest|biggest|file|folder|bill\s+of\s+rights|declaration)\b", cand_e):
                            st.active_entity = _title_entity(cand_e)

        elif role == "tool" and idx < last_u_idx:
            m_wx = re.search(r"1\.\s+(?:Current Weather in|Tomorrow's Weather Forecast for|Live Weather & (?:7-Day )?Forecast for)\s+([^\n(]+)", content)
            if m_wx:
                plc = m_wx.group(1).strip()
                st.active_place = plc
                st.active_entity = plc
                st.active_entity_evidence = content
                continue
            m_stk = re.search(r"1\.\s+Live Stock Quote:\s+([^\n(]+)", content)
            if m_stk:
                comp = m_stk.group(1).strip()
                st.active_entity = comp
                st.active_entity_evidence = content
                continue
            m_wb = re.search(r"(?:^|\n)1\.\s+([^\n]+?)\s+Recipe\s+\([^)]+\)\n\s+https://(?:en\.wikibooks\.org|www\.themealdb\.com)/", content)
            if m_wb:
                st.active_entity = m_wb.group(1).strip()
                st.active_entity_evidence = content
                continue
            m_wk = re.search(r"(?:^|\n)1\.\s+([^\n]+)\n\s+https://en\.wikipedia\.org/wiki/", content)
            if m_wk:
                tit = m_wk.group(1).strip()
                if not tit.lower().startswith(("weather location", "market listing", "mambanest architecture")):
                    st.active_entity = tit
                    st.active_entity_evidence = content
                    continue
            m_wf = re.match(r"Title:\s+([^\n]+?)(?:\s+-\s+Wikipedia)?\nURL:\s+https?://", content)
            if m_wf:
                tit = m_wf.group(1).strip()
                st.active_entity = tit
                st.active_entity_evidence = content

    return st


def is_pure_personal_fact_declaration(txt: str) -> bool:
    """Return True when the user turn is a pure declarative personal fact statement (e.g. 'my bicycle is bronze',
    'i am francois and my server port is 54321', 'i live in Austin') with no question or tool request, so tools should be banned."""
    s = (txt or "").strip()
    if not s or len(s) > 240 or "?" in s or "\n" in s or _CODE_OR_CMD_RE.search(s):
        return False
    norm = normalize_casual_user_text(s)
    if re.search(r"(?i)\b(?:search|look\s+up|google|find|compute|calculate|run|write|create|edit|read|list|show|explain|tell\s+me)\b", norm):
        return False
    clauses = [c.strip(" .!,;") for c in re.split(r"(?:\s*[,;.]\s*(?:and\s+)?|\s+\band\b\s+)", norm) if c.strip(" .!,;")]
    if not clauses:
        return False
    fact_pat = re.compile(
        r"(?i)^(?:(?:my|our)\s+[a-z][a-z0-9_'-]*(?:\s+[a-z][a-z0-9_'-]*){0,4}\s+(?:is|are|was)\s+[^\n.!?]{1,80}|"
        r"(?:i\s+live\s+in|i'm\s+from|i\s+am\s+from|i'm\s+based\s+in|i\s+work\s+(?:at|for)|i\s+study\s+at)\s+[^\n.!?]{1,60})$"
    )
    for raw_cl in clauses:
        cl = re.sub(r"(?i)^\s*(?:(?:actually|no|wait|hey|hi|hello|btw|also|and|please\s+remember(?:\s+that)?|remember(?:\s+that)?)[,:\s]+)+", "", raw_cl).strip()
        if not cl:
            continue
        if fact_pat.match(cl):
            continue
        nm_cl, _ = extract_user_name_from_utterance(cl)
        if nm_cl:
            continue
        return False
    return True


def sanitize_turns_and_augment_system(turns: Sequence, state: SessionState) -> list:
    """1. Keep `sys_turns[0]` 100% byte-identical to its 223 training tokens so Mamba-2's initial recurrent state `h_0` never shifts!
       2. Sanitize any historical assistant turn that mistakenly claimed `I'm <user_name>` so resumed sessions self-heal.
       3. Normalize short conversational user turns (`im` -> `I'm`, `bday` -> `birthday`, `whats` -> `what's`, `2^10` -> `2**10`)."""
    from soma_bptt.data.chatfmt import Turn

    out = []
    u_nm = state.user_name
    a_nm = state.assistant_name or "pi"
    inv_re = (
        re.compile(rf"""(?i)(?<!["'“‘])\b(?:i\s+am|i'm|i’m|my\s+name\s+is)\s+{re.escape(u_nm)}\b""")
        if (u_nm and u_nm.lower() != a_nm.lower())
        else None
    )

    for t in turns:
        role = getattr(t, "role", "")
        content = getattr(t, "content", "") or ""
        tcalls = getattr(t, "tool_calls", ())
        if role == "system":
            out.append(t)
        elif role == "assistant" and inv_re is not None and content and inv_re.search(content):
            healed = f"Nice to meet you, {u_nm}! I'm {a_nm} - how can I help you?"
            out.append(Turn("assistant", healed, tcalls))
        elif role == "user" and content:
            out.append(Turn("user", normalize_casual_user_text(content), tcalls))
        else:
            out.append(t)
    return out


_LOCAL_ACTION_WORDS_RE = re.compile(
    r"(?i)\b(?:file|files|folder|folders|directory|repo|workspace|script|function|class|method|code|bug|pytest|unittest|"
    r"bash|shell|command|run|execute|fix|edit|read|open|write|save|delete|remove|move|copy|rename|print|sort|"
    r"divide|multiply|add|subtract|round|compute|calculate|evaluate|prime|factorial|sqrt|tanh|sin|cos|log)\b"
)

_PRONOUN_3P_RE = re.compile(r"(?i)\b(?:he|him|his|she|her|hers|it|its|they|them|their|there)\b")


def resolve_entity_pronoun_query(user_txt: str, active_entity: str, active_entity_evidence: str = "") -> Optional[str]:
    """If `user_txt` is a short third-person pronoun or elliptical attribute follow-up referring to `active_entity`,
    return an explicit standalone question naming `active_entity`; else return `None`."""
    if not active_entity:
        return None
    s = normalize_casual_user_text((user_txt or "").strip())
    words = s.split()
    if not words or len(words) > 16 or "\n" in s or _CODE_OR_CMD_RE.search(s):
        return None
    if _LOCAL_ACTION_WORDS_RE.search(s):
        return None
    # Reject multi-clause utterances whose opening clause introduces a new pronoun-free subject
    # (e.g. "who is sydney sweeney? where was she born?", "tell me about paris. what is its population?")
    clauses = [c.strip() for c in re.split(r"[?!.;]+", s) if c.strip()]
    if len(clauses) >= 2 and not _PRONOUN_3P_RE.search(clauses[0]):
        return None
    # Reject single- or multi-clause queries that explicitly introduce a new non-pronoun, non-attribute entity
    # (e.g. "who is sydney sweeney and where was she born?", "tell me about Ada Lovelace and her work")
    if re.search(
        r"(?i)(?:^|[?!.;]\s*)(?:please\s+)?(?:who\s+(?:is|was|are|were)|what\s+(?:is|was|are|were)|tell\s+me\s+about|look\s+up|search\s+for)\s+"
        r"(?!he\b|him\b|his\b|she\b|her\b|hers\b|it\b|its\b|they\b|them\b|their\b|there\b|"
        r"(?:the|a|an)\s+(?:birthday|birth\s*date|date\s+of\s+birth|age|birthplace|hometown|height|weight|spouse|wife|husband|partner|"
        r"children|kids|parents|mother|father|education|college|university|alma\s+mater|net\s+worth|salary|awards?|movies?|films?|shows?|series|roles?|"
        r"capital|population|currency|president|prime\s+minister|ceo|founder|headquarters|stock\s+price|share\s+price|market\s+cap|ticker|"
        r"weather|forecast|temperature|author|director|plot|summary|meaning|history)\b)[A-Za-z]",
        s,
    ):
        return None
    # Reject pronoun gender mismatches against unambiguous biography evidence (never map 'she/her' to a male bio or 'he/him/his' to a female bio)
    if active_entity_evidence:
        ev_has_he = bool(re.search(r"\b[Hh]e\s+(?:is|was|has|had|served|graduated|became|starred|received|won)\b", active_entity_evidence))
        ev_has_she = bool(re.search(r"\b[Ss]he\s+(?:is|was|has|had|served|graduated|became|starred|received|won)\b", active_entity_evidence))
        if ev_has_he and not ev_has_she and re.search(r"(?i)\b(?:she|her|hers)\b", s):
            return None
        if ev_has_she and not ev_has_he and re.search(r"(?i)\b(?:he|him|his)\b", s):
            return None
    # Reject conversational pushbacks, negations, affirmations, and verification checks ("hmm no its not", "that's wrong", "are you sure?")
    if re.match(
        r"(?i)^\s*(?:(?:hmm+|hm+|uh+|um+|oh|ah|wait|well|bro|man|dude)[,!.\s]+)*"
        r"(?:no\b|nope\b|nah\b|yes\b|yeah\b|yep\b|are\s+(?:you|u)\s+sure\b|really\b|try\s+again\b|"
        r"that(?:'s|\s+is)\s+(?:not|wrong|incorrect|false|right|true)|it(?:'s|\s+is)\s+(?:not|wrong|incorrect|false|right|true))\b",
        s,
    ):
        return None
    # Skip 1st/2nd person personal queries (except polite phrasing like "can you tell me her birthday" / "tell me about her")
    s_no_polite = re.sub(r"(?i)^\s*(?:can\s+you\s+|could\s+you\s+)?(?:please\s+)?(?:tell\s+me|show\s+me|give\s+me)\s+", "", s)
    if re.search(r"(?i)\b(?:i|me|my|mine|myself|you|your|yours|yourself|we|our|ours)\b", s_no_polite):
        return None
    if active_entity.lower() in s.lower():
        return None

    has_3p = bool(_PRONOUN_3P_RE.search(s))
    is_short_attr_ellipsis = (
        len(words) <= 6
        and bool(
            re.search(
                r"(?i)^\s*(?:and\s+|what\s+about\s+|how\s+about\s+)?(?:the\s+)?"
                r"(?:birthday|birth\s*date|date\s+of\s+birth|age|birthplace|hometown|height|spouse|wife|husband|partner|"
                r"children|kids|parents|education|college|alma\s+mater|net\s+worth|awards?|movies?|films?|shows?|"
                r"capital|population|currency|president|prime\s+minister|ceo|founder|headquarters|stock\s+price|share\s+price|market\s+cap|ticker)\s*[?!.]*$",
                s,
            )
        )
    )
    if not has_3p and not is_short_attr_ellipsis:
        return None

    # Exclude non-referential expletive "it" ("what time is it", "what day is it", "is it raining", "how's it going")
    if not re.search(r"(?i)\b(?:he|him|his|she|her|hers|its|they|them|their|there)\b", s) and not is_short_attr_ellipsis:
        if re.search(r"(?i)\b(?:what\s+(?:time|day|date|year)\s+is\s+it|how(?:'s|\s+is)\s+it\s+going|is\s+it\s+(?:raining|snowing|cold|hot|sunny|true))\b", s):
            return None
        # Only rewrite bare "it" when asking an encyclopedic attribute question ("when was it founded", "who wrote it", "where is it located", "how tall is it")
        if not re.search(r"(?i)\b(?:founded|created|written|wrote|invented|discovered|built|located|directed|released|published|tall|high|old|big|large|population|capital|author|founder|ceo|cost|price|grow|hard\s+to)\b", s):
            return None

    ent = active_entity.strip()
    poss = f"{ent}'" if ent.endswith("s") else f"{ent}'s"

    if is_short_attr_ellipsis and not has_3p:
        attr_clean = re.sub(r"(?i)^\s*(?:and\s+|what\s+about\s+|how\s+about\s+)", "", s).strip(" ?!.,")
        return f"What is {poss} {attr_clean}?"

    # Weather "there" -> "in <entity>"
    if re.search(r"(?i)\bthere\b", s) and re.search(r"(?i)\b(?:weather|temperature|forecast|raining|snowing|time)\b", s):
        q_there = re.sub(r"(?i)\bthere\b", f"in {ent}", s, count=1).strip(" ?!.")
        return q_there + "?"

    q = s
    # Replace possessive pronouns first: his / her (before noun!) / its / their -> "<Entity>'s"
    # Note: distinguish possessive "her <noun>" from object "about her" / "with her" / "to her" / "married to her"
    q = re.sub(r"(?i)\b(?:his|its|their)\b", poss, q)
    q = re.sub(r"(?i)\bhers\b|\btheirs\b", poss, q)
    q = re.sub(
        r"(?i)\bher\b(?=\s+(?:[a-z]+\s+){0,2}(?:birthday|birth\s*date|date\s+of\s+birth|age|name|full\s+name|middle\s+name|birthplace|hometown|height|weight|spouse|husband|wife|partner|boyfriend|girlfriend|children|kids|son|daughter|parents|mother|mom|father|dad|family|education|college|university|alma\s+mater|net\s+worth|salary|career|movies?|films?|shows?|series|roles?|books?|songs?|albums?|awards?|nominations?|nationality|party|office|title|company|website)\b)",
        poss,
        q,
    )
    # Also "what's her <X>" / "when is her <X>" / "when her <X>" / "where is her <X>" / "who is her <X>"
    q = re.sub(r"(?i)\b(what(?:'s|\s+is|\s+are|\s+was|\s+were)|when(?:'s|\s+is|\s+was)|where(?:'s|\s+is|\s+was)|who(?:'s|\s+is|\s+was))\s+her\s+", rf"\1 {poss} ", q)
    q = re.sub(rf"(?i)^\s*when\s+{re.escape(poss)}\s+", f"When is {poss} ", q)

    # Subject / object pronouns: she / he / they / him / her / them / it
    # Fix plural verb agreement when "they are / were / do / did / have" becomes singular `<Entity>`
    q = re.sub(r"(?i)\bare\s+they\b", f"is {ent}", q)
    q = re.sub(r"(?i)\bwere\s+they\b", f"was {ent}", q)
    q = re.sub(r"(?i)\bdo\s+they\b", f"does {ent}", q)
    q = re.sub(r"(?i)\bthey\s+are\b", f"{ent} is", q)
    q = re.sub(r"(?i)\bthey\s+were\b", f"{ent} was", q)
    q = re.sub(r"(?i)\b(?:she|he|they|him|her|them|it)\b", ent, q, count=1)

    q = q.strip()
    if q and q[-1] not in ".?!":
        q += "?"
    return q[0].upper() + q[1:] if q else None


def extract_cached_entity_evidence(resolved_q: str, active_entity: str, evidence: str) -> Optional[str]:
    """If `evidence` (from the prior `web_search` / `web_fetch` on `active_entity`) ALREADY contains the exact
    verified fact requested by `resolved_q`, return a concise 1-3 line verified fact snippet for instant (`0.25s`)
    zero-tool grounded answering; else return `None` so `web_search(resolved_q)` runs."""
    if not evidence or not active_entity:
        return None
    ql = resolved_q.lower()

    # 0. Cached live weather observation follow-up (e.g. 'what is the chance of rain', 'whats the humidity', 'how windy is it')
    if re.search(r"1\.\s+(?:Current Weather in|Tomorrow's Weather Forecast for|Live Weather & (?:7-Day )?Forecast for)\s+", evidence):
        if not re.search(r"\b(?:tomorrow|weekend|next\s+\d+\s+days?|week|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", ql):
            if re.search(r"\b(?:chance\s+of\s+(?:rain|snow|precipitation)|precipitation|rain|humidity|wind|windy|feels\s+like|high|low)\b", ql):
                wx_lines = [ln.strip() for ln in evidence.splitlines() if ln.strip() and not ln.strip().startswith(("Results for:", "1.", "(Complete"))]
                if wx_lines:
                    return " ".join(ln.replace("Verified current weather:", "Current weather:") for ln in wx_lines[:2])
        return None

    # Never shortcut live weather / live stock follow-ups with cached Wikipedia text
    if re.search(r"\b(?:weather|forecast|temperature|stock\s+price|share\s+price|trading\s+at|market\s+cap|ticker)\b", ql):
        return None

    # 1. Birthday / birth date / when born
    if re.search(r"\b(?:birthday|birth\s*date|date\s+of\s+birth|when\s+was\b.*\bborn|born\s+when)\b", ql):
        m_b = re.search(r"Born\s+([A-Z][a-z]+\s+\d{1,2},\s+\d{4})(?:\s+in\s+([^;()\]]+))?(?:\s*\((\d+\s+years\s+old)\))?", evidence)
        if m_b:
            dt, bp, age = m_b.group(1), (m_b.group(2) or "").strip(" ."), (m_b.group(3) or "").strip()
            extra = f" ({age})" if age else ""
            bp_s = f" in {bp}" if bp else ""
            return f"{active_entity} was born on {dt}{bp_s}{extra}."

    # 2. Age / how old
    if re.search(r"\b(?:how\s+old\b|\bage\b)", ql):
        m_a = re.search(r"Age\s+as\s+of\s+(\d{4}-\d{2}-\d{2}):\s+(\d+\s+years\s+old);\s+Born\s+([A-Z][a-z]+\s+\d{1,2},\s+\d{4})", evidence)
        if m_a:
            return f"As of {m_a.group(1)}, {active_entity} is {m_a.group(2)} (born {m_a.group(3)})."
        m_d = re.search(r"Born\s+([A-Z][a-z]+\s+\d{1,2},\s+\d{4})[^;\]]*;\s*died\s+([A-Z][a-z]+\s+\d{1,2},\s+\d{4})", evidence)
        if m_d:
            return f"{active_entity} was born on {m_d.group(1)} and died on {m_d.group(2)}."

    # 3. Birthplace / where born / where from
    if re.search(r"\b(?:where\s+was\b.*\bborn|birth\s*place|hometown|where\s+is\b.*\bfrom)\b", ql):
        m_bp = re.search(r"Born\s+([A-Z][a-z]+\s+\d{1,2},\s+\d{4})\s+in\s+([^;()\]]+)", evidence)
        if m_bp:
            return f"{active_entity} was born in {m_bp.group(2).strip(' .')} (on {m_bp.group(1)})."

    # 3b. Notable works / shows / movies / roles / fame / specific named work check (e.g. "how did she become famous?", "was she in euphoria?")
    ev_body_clean = re.sub(r"\[[^\]]*\]", " ", evidence)
    ev_sents = [
        sn.strip()
        for sn in re.split(r"(?<=[a-z0-9)\"'])\.\s+|\n+", ev_body_clean)
        if len(sn.strip()) >= 18 and not sn.strip().startswith(("Results for:", "http", "Verified ", "(Complete", "1. "))
    ]
    ent_toks = set(re.findall(r"[a-z0-9]{3,}", active_entity.lower()))
    q_cand_terms = [
        w for w in re.findall(r"[a-z0-9]{4,}", ql)
        if w not in ent_toks
        and w not in {
            "what", "when", "where", "which", "who", "whom", "whose", "how", "does", "did", "was", "were", "have", "has",
            "that", "this", "with", "from", "into", "about", "after", "before", "ever", "also", "play", "played", "star",
            "starred", "act", "acted", "appear", "appeared", "feature", "featured", "movie", "movies", "film", "films",
            "show", "shows", "series", "role", "roles", "character", "famous", "become", "became", "known",
        }
    ]
    if q_cand_terms:
        term_sents = [sn for sn in ev_sents if all(re.search(rf"\b{re.escape(qt)}\b", sn, re.I) for qt in q_cand_terms)]
        if term_sents:
            return " ".join(s if s.endswith(".") else s + "." for s in term_sents[:2])
    if re.search(r"\b(?:movies?|shows?|series|films?|roles?|acted|starred|known\s+for|famous|breakout|breakthrough|recognition|career)\b", ql):
        sents = [
            sn
            for sn in ev_sents
            if re.search(r"\b(?:series|film|films|movies?|portraying|roles?|known\s+for|recognition|starred|appeared\s+in|famous|breakthrough)\b", sn, re.I)
        ]
        if sents:
            return " ".join(s if s.endswith(".") else s + "." for s in sents[:2])

    # 4. Structured bracketed infobox fields already present in `evidence`
    TAG_PATTERNS = (
        (r"\b(?:how\s+tall|height)\b", r"(?:Height|Elevation / height):\s*([^;\]]+)"),
        (r"\b(?:spouse|wife|husband|married|partner)\b", r"Spouse:\s*([^;\]]+)"),
        (r"\b(?:college|university|education|alma\s+mater|study|studied)\b", r"(?:Education|Alma mater):\s*([^;\]]+)"),
        (r"\b(?:award|awards|prize|nobel|oscar|emmy|grammy)\b", r"(?:Major awards|Awards|Verified awards record[^:]*):\s*([^;\n\]]+)"),
        (r"\b(?:founder|founders|founded\s+by|who\s+founded)\b", r"Founders:\s*([^;\]]+)"),
        (r"\b(?:ceo|chief\s+executive)\b", r"Key people / CEO:\s*([^;\]]+)"),
        (r"\b(?:capital)\b", r"Capital:\s*([^;\]]+)"),
        (r"\b(?:population|how\s+many\s+people)\b", r"Population:\s*([^;\]]+)"),
        (r"\b(?:headquarters|headquartered|based)\b", r"Headquarters:\s*([^;\]]+)"),
        (r"\b(?:when\s+was\b.*\bfounded|founded\s+when)\b", r"Founded:\s*([^;\]]+)"),
    )
    for q_pat, ev_pat in TAG_PATTERNS:
        if re.search(q_pat, ql):
            m_ev = re.search(ev_pat, evidence, re.I)
            if m_ev:
                return f"{active_entity} - {m_ev.group(0).strip()}."

    return None


_META_CHAT_STAT_OR_ORDER_RE = re.compile(
    r"(?:\b(?:longest|shortest)\s+(?:response|answer|reply|message)\b|"
    r"\b(?:first|opening|last|recent|previous|earlier)\s+(?:few\s+|\d+\s+|two\s+|three\s+|four\s+|five\s+)?(?:responses?|answers?|replies|messages?|questions?|things?|prompts?|turns?)\b.*\b(?:in\s+this\s+(?:chat|conversation|session)|you(?:'ve|\s+have)?\s+(?:written|given|said|sent)|(?:i|we)(?:'ve|\s+have)?\s+(?:asked|said|sent)|so\s+far)\b|"
    r"\bwhat\s+(?:is|are|was|were)\s+(?:the\s+|my\s+)?(?:first|opening)(?:\s+(?:few|\d+|two|three|four|five))?\s+(?:questions?|messages?|things?|prompts?)\b|"
    r"\bwhat\s+(?:did|have)\s+i\s+ask(?:ed)?(?:\s+you)?\s+(?:first|at\s+the\s+start|so\s+far|earlier)\b|"
    r"\b(?:how\s+many)\s+(?:messages?|turns?|questions?|responses?|replies)\s+(?:have\s+(?:we|you|i)|did\s+(?:we|you|i)|in\s+this\s+(?:chat|conversation|session)|so\s+far)\b|"
    r"\b(?:summarize|recap)\s+(?:our|this)\s+(?:chat|conversation|session)\b|"
    r"\bwhat\s+(?:have\s+we|did\s+we)\s+(?:talk(?:ed)?|chat(?:ted)?|discuss(?:ed)?)\s+about\b|"
    r"\bwhat\s+(?:questions?|topics?)\s+(?:have|did)\s+i\s+(?:ask(?:ed)?|bring\s+up|mention(?:ed)?)\b)",
    re.I,
)

_META_CHAT_TOPIC_SEARCH_RE = re.compile(
    r"^(?:(?:hey|hi|ok|okay|wait|quick(?:\s+check)?|btw|and|also|so)[,!\s]+)*"
    r"(?:(?:did|have)\s+(?:i|we)\s+(?:ever\s+|already\s+)?(?:ask(?:ed)?(?:\s+you)?(?:\s+about)?|mention(?:ed)?(?:\s+to\s+you)?|talk(?:ed)?\s+about|chat(?:ted)?\s+about|discuss(?:ed)?|bring\s+up|brought\s+up)\s+(.+?)|"
    r"(?:what|when)\s+did\s+(?:i|we)\s+(?:ask(?:\s+you)?|say|talk|discuss|mention)\s+(?:about|regarding)\s+(.+?)|"
    r"what\s+did\s+you\s+(?:say|write|answer|tell\s+me)\s+(?:about|regarding|earlier\s+about)\s+(.+?))\s*[?!.]*$",
    re.I,
)

_META_CHAT_CONT_RE = re.compile(
    r"^\s*(?:and\s+|ok\s+)?(?:what\s+else(?:\s+did\s+(?:i|we)\s+(?:ask|say|talk\s+about|discuss))?|what\s+other\s+(?:questions?|messages?|topics?|things?)(?:\s+did\s+i\s+ask)?|and\s+after\s+that|any\s+others?)\s*[?!.]*$",
    re.I,
)


def _is_meta_chat_utterance(txt: str) -> bool:
    s = normalize_casual_user_text((txt or "").strip())
    if not s or len(s) > 220 or "\n" in s or _CODE_OR_CMD_RE.search(s):
        return False
    low = s.lower()
    return bool(_META_CHAT_STAT_OR_ORDER_RE.search(low) or _META_CHAT_TOPIC_SEARCH_RE.match(s))


def build_meta_chat_grounding(turns: Sequence, user_txt: str, session=None) -> tuple[Optional[str], int, int]:
    """Search the encoded session token tape (via `fuzzy_tape.search_chat_tape_history`) for questions about the past
    conversation itself ('what is the first few questions i asked you', 'what else', 'did i ask about sydney sweeney',
    'whats the longest response you have written in this chat').

    Returns `(grounded_prompt_or_None, tape_lookups, tape_hits)`.
    """
    s = normalize_casual_user_text((user_txt or "").strip())
    if not s or len(s) > 220 or "\n" in s or _CODE_OR_CMD_RE.search(s):
        return None, 0, 0
    low = s.lower()

    non_sys = 1 if (turns and getattr(turns[0], "role", "") == "system") else 0
    end_idx = len(turns) - 1 if (turns and getattr(turns[-1], "role", "") == "user") else len(turns)
    prior_turns = list(turns[non_sys:end_idx])

    prev_user_txt = ""
    prev_asst_txt = ""
    for t_p in reversed(prior_turns):
        r_p = getattr(t_p, "role", "")
        c_p = (getattr(t_p, "content", "") or "").strip()
        if not prev_asst_txt and r_p == "assistant" and c_p:
            prev_asst_txt = c_p
        elif not prev_user_txt and r_p == "user" and c_p:
            prev_user_txt = c_p
        if prev_user_txt and prev_asst_txt:
            break

    is_cont = bool(_META_CHAT_CONT_RE.match(s) and prev_user_txt and _is_meta_chat_utterance(prev_user_txt))
    m_topic = None if is_cont else _META_CHAT_TOPIC_SEARCH_RE.match(s)
    is_stat_order = (not is_cont) and (m_topic is None) and bool(_META_CHAT_STAT_OR_ORDER_RE.search(low))
    if not (is_cont or m_topic is not None or is_stat_order):
        return None, 0, 0

    # Encode all prior session turns onto a contiguous int32 token tape and run `fuzzy_tape.search_chat_tape_history`
    import numpy as _np
    from pi_harness.tape.fuzzy_tape import search_chat_tape_history

    tape_arr = None
    if session is not None and hasattr(session, "_encode_one_np") and prior_turns:
        try:
            parts_t = [_np.asarray([session.tok.segment], dtype=_np.int32)]
            for pt in prior_turns:
                ti, _ = session._encode_one_np(pt)
                parts_t.append(ti)
            tape_arr = _np.concatenate(parts_t)
        except Exception:  # noqa: BLE001
            tape_arr = None

    prior_users: list[str] = []
    asst_records: list[tuple[int, int, str, str]] = []
    last_u_seen = ""
    for t in prior_turns:
        role = getattr(t, "role", "")
        c = (getattr(t, "content", "") or "").strip()
        if role == "user" and c:
            prior_users.append(c)
            last_u_seen = c
        elif role == "assistant" and c:
            asst_records.append((len(c.split()), len(c), last_u_seen, c))

    if not prior_users and not asst_records:
        return (
            "Context:\n"
            "- No earlier messages were sent in this chat before this question.\n\n"
            f"Using ONLY the context above, answer directly in one sentence: {s}",
            1,
            0,
        )

    # 1. Topic / entity search across the session token tape ("did i ask about sydney sweeney", "did i mention mel gibson")
    if m_topic is not None:
        topic_q = (m_topic.group(1) or m_topic.group(2) or m_topic.group(3) or "").strip(" ?!.,\"'`")
        topic_q = re.sub(r"(?i)\s+(?:earlier|before|in\s+this\s+(?:chat|conversation|session)|so\s+far|yet)\s*$", "", topic_q).strip()
        if not topic_q:
            return None, 0, 0
        topic_disp = _title_entity(topic_q)
        if tape_arr is not None:
            t_res = search_chat_tape_history(tape_arr, topic_q, max_hits=2)
            found = bool(t_res["found"])
            matches = t_res["matches"]
        else:
            matches = [
                {"num": i + 1, "user": u_c, "asst": ""}
                for i, u_c in enumerate(prior_users)
                if topic_q.lower() in u_c.lower()
            ][:2]
            found = bool(matches)
        if found and matches:
            mh0 = matches[0]
            u_ex = re.sub(r"\s+", " ", mh0["user"]).strip()[:95]
            a_ex = re.sub(r"\s+", " ", mh0.get("asst") or "").strip()
            a_first = a_ex.split(". ")[0].strip()[:110] if a_ex else ""
            ans_part = f" (and pi answered: {a_first})" if a_first else ""
            return (
                "Context:\n"
                f"- Yes: in message #{mh0['num']} of this chat, the user asked \"{u_ex}\"{ans_part}.\n\n"
                f"Using ONLY the context above, reply in second person (\"Yes, in message #{mh0['num']} you asked...\") in one sentence: {s}",
                1,
                1,
            )
        return (
            "Context:\n"
            f"- Verification: {topic_disp} was never mentioned in this chat.\n\n"
            f"Using ONLY the context above, reply in one sentence starting with \"No, you haven't asked about {topic_disp}\".",
            1,
            0,
        )

    # 2. Continuation ("what else") after a prior chat-history / opening-questions turn
    if is_cont:
        prev_a_low = prev_asst_txt.lower()
        start_after = 5 if re.search(r"\bfirst\b", prev_user_txt.lower()) and len(prior_users) > 6 else 0
        rem_items = []
        for pu in prior_users[start_after:-1]:
            pu_clean = re.sub(r"\s+", " ", pu).strip()
            if pu_clean.lower() not in prev_a_low and pu_clean not in rem_items:
                rem_items.append(pu_clean[:65])
        if not rem_items:
            rem_items = [re.sub(r"\s+", " ", pu).strip()[:65] for pu in prior_users[:-1]]
        rem_slice = rem_items[:6]
        n_rem = len(rem_slice)
        rem_numbered = ", ".join(f"({i + 1}) \"{it}\"" for i, it in enumerate(rem_slice))
        return (
            "Context:\n"
            f"- Later in this chat, you also asked these {n_rem} questions: {rem_numbered}.\n\n"
            f"Using ONLY the context above, reply in one sentence starting with \"Later in this chat, you also asked:\" and list all {n_rem} numbered items.",
            1,
            1,
        )

    # 3. Transcript metrics & chronological turn queries ("longest response", "first few questions i asked you", "how many messages")
    if "longest" in low and asst_records:
        lw, lc, lq, _ltxt = max(asst_records, key=lambda r: (r[0], r[1]))
        return (
            "Context:\n"
            f"- The longest response written so far in this chat is {lw} words ({lc} characters), answering \"{lq[:70]}\".\n\n"
            f"Using ONLY the context above, reply in one sentence starting with \"The longest response\" and state {lw} words: {s}",
            1,
            1,
        )
    if "shortest" in low and asst_records:
        sw, sc, sq, _stxt = min(asst_records, key=lambda r: (r[0], r[1]))
        return (
            "Context:\n"
            f"- The shortest response written so far in this chat is {sw} words ({sc} characters), answering \"{sq[:70]}\".\n\n"
            f"Using ONLY the context above, reply in one sentence starting with \"The shortest response\" and state {sw} words: {s}",
            1,
            1,
        )
    if re.search(r"\bhow\s+many\b", low):
        return (
            "Context:\n"
            f"- So far in this chat, you have sent {len(prior_users)} messages and received {len(asst_records)} responses.\n\n"
            f"Using ONLY the context above, answer directly in one sentence: {s}",
            1,
            1,
        )
    if re.search(r"\b(?:first|opening)\b", low) and prior_users:
        word_num_map = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
        m_k = re.search(r"\bfirst\s+(\d+|two|three|four|five|six|few)\b", low)
        is_plur = bool(re.search(r"\b(?:questions|messages|things|prompts|turns)\b", low))
        if m_k:
            tok_k = m_k.group(1)
            k_n = int(tok_k) if tok_k.isdigit() else word_num_map.get(tok_k, 5)
        elif is_plur:
            k_n = 5
        else:
            k_n = 1
        k_n = max(1, min(k_n, len(prior_users), 6))
        if k_n == 1:
            return (
                "Context:\n"
                f"- The very first message you sent in this chat was \"{prior_users[0][:100]}\".\n\n"
                f"Using ONLY the context above, answer directly in one sentence: {s}",
                1,
                1,
            )
        first_list = ", ".join(f"({i + 1}) \"{re.sub(r'\\s+', ' ', prior_users[i]).strip()[:65]}\"" for i in range(k_n))
        return (
            "Context:\n"
            f"- The first {k_n} messages you sent in this chat were: {first_list}.\n\n"
            f"Using ONLY the context above, reply in one sentence starting with \"The first {k_n} messages you sent were:\" and list all {k_n} items.",
            1,
            1,
        )

    dedup_topics = [f"\"{re.sub(r'\\s+', ' ', pu).strip()[:60]}\"" for pu in prior_users[:10]]
    return (
        "Context:\n"
        f"- In this chat ({len(prior_users)} messages so far), you asked: " + ", ".join(dedup_topics) + ".\n\n"
        f"Using ONLY the context above, answer directly in one sentence: {s}",
        1,
        1,
    )


def fix_role_inversion_text(text: str, state: SessionState) -> str:
    """Guarantee the assistant never outputs `I'm <user_name>` or `You are <assistant_name>`."""
    u_nm = state.user_name
    a_nm = state.assistant_name or "pi"
    if not u_nm or u_nm.lower() == a_nm.lower() or not text:
        return text
    pat_i_am_user = re.compile(rf"""(?i)(?<!["'“‘])\b(?:you\s+are\s+right[,!\s]+)?(i\s+am|i'm|i’m|my\s+name\s+is)\s+{re.escape(u_nm)}\b""")
    pat_you_are_asst = re.compile(rf"""(?i)(?<!["'“‘])\b(you\s+are|you're|you’re|your\s+name\s+is)\s+{re.escape(a_nm)}\b""")
    if not pat_i_am_user.search(text) and not pat_you_are_asst.search(text):
        return text
    # If the whole short reply is an identity/greeting utterance, return a clean disambiguated greeting
    if len(text.strip()) <= 72 and re.match(r"(?i)^\s*(?:hi|hey|hello|nice\s+to\s+meet|you\s+are|you're|i\s+am|i'm|my\s+name|your\s+name)\b", text.strip()):
        return f"You're {u_nm}, and I'm {a_nm} - how can I help you?"
    # Otherwise surgically repair only the inverted name span in-place so non-identity answers are preserved
    fixed = pat_i_am_user.sub(lambda m: f"{m.group(1)} {a_nm}", text)
    fixed = pat_you_are_asst.sub(lambda m: f"{m.group(1)} {u_nm}", fixed)
    return fixed


def is_parroting_previous_assistant(candidate_text: str, prev_asst_text: str, user_prompt: str) -> bool:
    """Return True ONLY if `candidate_text` is repeating a substantial, non-boilerplate span (>= 14 words / >= 96 chars)
    of `prev_asst_text` verbatim on an unrelated non-repeat prompt (never triggering on standard CoT/code openings)."""
    if not candidate_text or not prev_asst_text:
        return False
    if re.search(r"(?i)\b(?:repeat|again|restate|copy)\b", user_prompt or ""):
        return False
    c_clean = re.sub(r"\s+", " ", candidate_text).strip().lower()
    p_clean = re.sub(r"\s+", " ", prev_asst_text).strip().lower()
    if len(c_clean) < 96 or len(p_clean) < 96:
        return False
    if re.match(r"^(?:let'?s\s+break|to\s+(?:solve|determine|find|calculate|compute)|here(?:'s|\s+is)\s+(?:a|the)|```)", c_clean):
        return False
    if c_clean[:96] == p_clean[:96]:
        return True
    c_words = re.findall(r"[a-z0-9]+", c_clean[:140])
    p_words = re.findall(r"[a-z0-9]+", p_clean[:140])
    if len(c_words) >= 14 and len(p_words) >= 14 and c_words[:14] == p_words[:14]:
        return True
    return False
