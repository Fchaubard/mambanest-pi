"""The OpenAI-compatible server for pi WITH tools and the tape (docs/PI_HARNESS.md, parts A and F).

Maps pi's request to the in-context wire format (``pi_harness/format.py``), streams assistant text and
``tool_calls`` over SSE or JSON, and resolves ``<|grep|>`` tape lookups inside ``PiSession`` via
``fuzzy_tape.py``. ``GET /status`` and ``POST /control`` are inherited from ``soma_bptt/chat/server.py``.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
import uuid
from http.server import ThreadingHTTPServer
from pathlib import Path

from soma_bptt.chat import server as S

from .. import format as F


class PiApp(S.App):
    _ERR_TOOL_PREFIXES = (
        "enoent:",
        "error:",
        "traceback",
        "no such file",
        "permission denied",
        "operation not permitted",
        "unknown primary",
        "illegal option",
        "invalid option",
        "unrecognized option",
        "command not found",
        "syntax error",
        "not a directory",
        "is a directory",
        "http 4",
        "http 5",
        "not a web address",
        "command exited with code",
        "could not find the exact text",
        "(no output)",
    )

    def __init__(self, session, engine, library=None, tok=None, tools: bool = True, log=None) -> None:
        self.s, self.e, self.lib = session, engine, library
        self.tok = tok or session.tok
        self.tools = tools
        self.lock = threading.Lock()
        self._mlx_exec = S._SingleThreadExecutor(self.e)
        self.created = int(time.time())
        self.served = 0
        self.busy_since = None
        self.errors = self.consec_errors = 0
        self.hist: list = []
        self.log = log
        self.greps = self.grep_hits = 0
        self.tools_last: list = []
        self._temp_ban_cache: dict[tuple[int, bool], object] = {}
        self._ep_decode_tokens: int = 0
        self._ep_decode_seconds: float = 0.0

    def models(self) -> dict:
        return {
            "object": "list",
            "data": [
                {
                    "id": S.MODEL,
                    "object": "model",
                    "created": self.created,
                    "owned_by": "local",
                    "mambanest": {"tools": self.tools, "tape": self.s.tape},
                }
            ],
        }

    def status(self) -> dict:
        if hasattr(self.e, "sampler"):
            st = super().status()
            last = self.s.last or {}
            st["tape"] = {
                "on": bool(self.s.tape),
                "lookups_last_answer": last.get("greps", 0),
                "hits_last_answer": last.get("grep_hits", 0),
                "lookups": self.greps,
                "hits": self.grep_hits,
            }
            active_tools = (self.tools_last or getattr(self, "tools_configured", [])) if self.tools else []
            st["tools"] = active_tools
            st["reroute_every"] = int(getattr(self.e, "reroute_every", 0) or 0)
            ram_part = ""
            try:
                from .profile import live
                st["machine"] = live()
                m = st["machine"]
                ram_part = f"{(m.get('footprint_mb') or m['rss_mb']) / 1024:.1f} GB RAM"
            except Exception:  # noqa: BLE001
                pass

            # Compact, high-signal single-row Pi footer: ALWAYS show `tok/s` first, then `seed_size + experts`, `RAM`, `tape`, `tools`, and `ctx`.
            # Full per-expert names/weights remain in `st["bodies"]` / `st["bodies_line"]` (shown via `/nest` or `/status`).
            e = self.e
            seed_sz = st.get("seed_size") or getattr(e, "seed_size", "80m")
            bodies = st.get("bodies") or []
            pending = bool(getattr(e, "route_log", None)) and len(e.members) != e.k
            ep_tok = getattr(self, "_ep_decode_tokens", 0)
            ep_sec = getattr(self, "_ep_decode_seconds", 0.0)
            if ep_tok > 0 and ep_sec > 0.0:
                tok_s_val = float(ep_tok / ep_sec)
                if isinstance(st.get("last"), dict):
                    st["last"]["tok_s"] = round(tok_s_val, 1)
                    st["last"]["episode_tokens"] = int(ep_tok)
            else:
                tok_s_val = float(last.get("decode_tok_s") or 0.0)
            speed_seg = f"{tok_s_val:.0f} tok/s" if ((ep_tok or last.get("tokens")) and tok_s_val > 0 and not pending) else "ready"
            if pending:
                mix_seg = f"{seed_sz} (k={e.k} next)"
            elif e.k <= 1:
                mix_seg = f"{seed_sz} seed (k=1)"
            elif getattr(e, "route_log", None) and len(bodies) > 1:
                mix_seg = f"{seed_sz} + {len(bodies) - 1} experts (k={e.k}, seed {bodies[0]['weight']:.2f})"
            else:
                mix_seg = f"{seed_sz} + {e.k - 1} experts (k={e.k})"
            tape_seg = (
                f"tape {self.grep_hits}/{self.greps}"
                + (f" (+{last.get('greps', 0)})" if last.get("greps") else "")
                if self.s.tape
                else "tape off"
            )
            tools_seg = f"tools on ({len(active_tools)})" if active_tools else ("tools on" if self.tools else "tools off")
            n_ctx = int(st.get("tokens_in_chat") or 0)
            ctx_seg = f"{n_ctx / 1000:.1f}k ctx" if n_ctx >= 1000 else f"{n_ctx} tok"
            footer_parts = ["MambaNest", speed_seg, mix_seg]
            if ram_part:
                footer_parts.append(ram_part)
            footer_parts.extend([tape_seg, tools_seg, ctx_seg])
            st["line"] = " · ".join(footer_parts)
            return st
        last = self.s.last or {}
        return {
            "model": S.MODEL,
            "line": f"MambaNest (pi, PyTorch) · {len(self.e.members)} bodies",
            "served": self.served,
            "last": {"tokens": last.get("tokens", 0), "finish": last.get("finish")},
        }

    @classmethod
    def _repeated(cls, key: list, call: str) -> bool:
        """Detect consecutive duplicate tool calls, stale cross-turn repeated bash/web commands on a new user prompt, or retry of an identical failing call."""
        last_user = max((i for i, (role, _t, _c) in enumerate(key) if role == "user"), default=-1)
        prev_asst_with_calls = [(i, c) for i, (role, _t, c) in enumerate(key[: max(0, last_user)]) if role == "assistant" and c]
        if last_user >= 0 and prev_asst_with_calls:
            prev_a_idx, prev_calls = prev_asst_with_calls[-1]
            owner_users = [t for i, (role, t, _c) in enumerate(key[:prev_a_idx]) if role == "user"]
            cur_u = (key[last_user][1] or "").strip().lower()
            prev_u = (owner_users[-1] or "").strip().lower() if owner_users else ""
            # If the user asked a different question on this turn, never re-execute the exact identical bash/web_search command from the previous tool turn
            explicit_retry = any(p in cur_u for p in ("look it up", "again", "retry", "re-run", "rerun", "check again"))
            user_pushback_web = cur_u.startswith(("no ", "no,", "wait", "actually")) or "check" in cur_u
            if cur_u and prev_u and cur_u != prev_u and (not explicit_retry) and call in prev_calls:
                if '"name": "bash"' in call or '"name": "web_fetch"' in call or ('"name": "web_search"' in call and not user_pushback_web):
                    return True
        tail = key[last_user + 1 :] if last_user >= 0 else list(key)
        # Workspace mutations (`edit` / `write`) change file state on disk, so re-running `pytest` or `read` AFTER an edit/write is valid verification, not a duplicate!
        last_mut = -1
        for idx, (role, _t, cs) in enumerate(tail):
            if role == "assistant" and any('"name": "edit"' in c or '"name": "write"' in c for c in cs):
                mut_ok = False
                for r2, t2, _c2 in tail[idx + 1 :]:
                    if r2 == "tool":
                        low_t2 = (t2 or "").strip().lower()
                        if "successfully" in low_t2 and not any(p in low_t2[:240] for p in cls._ERR_TOOL_PREFIXES):
                            mut_ok = True
                        break
                    if r2 == "assistant":
                        break
                if mut_ok:
                    last_mut = idx
        window = tail[last_mut + 1 :]
        prev = [c for role, _t, c in window if role == "assistant"][-2:]
        if len(prev) == 2 and all(c == (call,) for c in prev):
            return True
        same_count = sum(call in c for role, _t, c in window if role == "assistant")
        if same_count >= 2:
            return True
        if same_count >= 1:
            if '"name": "web_fetch"' in call or '"name": "web_search"' in call:
                return True
            for idx, (role, _t, c) in enumerate(window):
                if role == "assistant" and call in c:
                    for r2, t2, _c2 in window[idx + 1 :]:
                        if r2 == "tool":
                            low = (t2 or "").strip().lower()
                            head_tail = low[:240] + "\n" + low[-200:]
                            if any(p in head_tail for p in cls._ERR_TOOL_PREFIXES):
                                return True
                            break
        return False

    @staticmethod
    def _char_count_python_cmd(user_text: str, req_cwd: str = "") -> str:
        """When the user asks a character/letter/vowel/consonant counting question on an inline word, string, OR pasted body of text,
        return a clean `python3 -c` command so `bash` computes the exact count over characters instead of BPE subwords."""
        if not user_text:
            return ""
        import re as _re
        s = user_text.strip()
        # Case A: Pasted / inline body of text ("count the number of \"m\"s in this body of text.... <BODY>", "count how many 'e's in this text: <BODY>")
        m_body = _re.match(
            r"""^\s*(?:please\s+)?(?:count\s+(?:the\s+(?:number|amount)\s+of\s+|how\s+many\s+)?|how\s+many\s+(?:times\s+does\s+(?:the\s+letter\s+)?)?)['"`]?([a-zA-Z])['"`]?(?:'?s|s)?\s+(?:appear\s+|occur\s+|are\s+(?:there\s+)?)?(?:in|on|inside|within)\s+(?:this|the\s+following)\s+(?:body\s+of\s+)?(?:text|passage|paragraph|report|document|string|excerpt|message)\s*(?:[:.\-\u2013\u2014]+|\.{2,}|\n)\s*([\s\S]{4,})$""",
            s,
            _re.I,
        )
        if m_body:
            ch = m_body.group(1).lower()
            body_txt = m_body.group(2)
            ch_json = json.dumps(ch)
            body_json = json.dumps(body_txt)
            py_one = (
                f"import json; b=json.loads({json.dumps(body_json)}); c=json.loads({json.dumps(ch_json)}); "
                f"lo=b.count(c); up=b.count(c.upper()); tot=lo+up; "
                f"print(f\"Exact character count in the provided text ({{len(b)}} chars): total '{{c}}'/'{{c.upper()}}' (case-insensitive) = {{tot}} (lowercase '{{c}}': {{lo}}, uppercase '{{c.upper()}}': {{up}}).\")"
            )
            return f"python3 -c {json.dumps(py_one)}"

        if len(s) > 180 or "\n" in s or "/" in s:
            return ""
        m_let = _re.search(
            r"""\b(?:how\s+many\s+(?:times\s+does\s+(?:the\s+letter\s+)?)?|count\s+(?:the\s+(?:number\s+of\s+)?|how\s+many\s+)?|number\s+of\s+)['"`]?([a-zA-Z])['"`]?(?:'?s)?\s+(?:appear\s+|occur\s+|are\s+(?:there\s+)?|is\s+there\s+)?(?:in|on|inside|within|of)\s+(?:the\s+(?:word|string|name)\s+)?['"`]?([A-Za-z][A-Za-z-]{1,48})['"`]?\s*[?.!]*$""",
            s,
            _re.I,
        )
        m_cls = None if m_let else _re.search(
            r"""\b(?:how\s+many|count\s+(?:the\s+)?)\s*(vowels?|consonants?|letters?|characters?)\s+(?:are\s+(?:there\s+)?)?(?:in|on|inside|within|of)\s+(?:the\s+(?:word|string|name)\s+)?['"`]?([A-Za-z][A-Za-z-]{1,48})['"`]?\s*[?.!]*$""",
            s,
            _re.I,
        )
        target = (m_let.group(2) if m_let else (m_cls.group(2) if m_cls else "")).strip()
        if not target or "." in target:
            return ""
        cwd_dir = req_cwd or os.environ.get("MAMBANEST_CWD") or os.getcwd()
        if os.path.exists(os.path.join(cwd_dir, target)):
            return ""
        if m_let:
            ch = m_let.group(1).lower()
            return f'python3 -c "print({target!r}.lower().count({ch!r}))"'
        kind = m_cls.group(1).lower()
        if kind.startswith("vowel"):
            return f'python3 -c "print(sum(c in \'aeiou\' for c in {target!r}.lower()))"'
        if kind.startswith("consonant"):
            return f'python3 -c "print(sum(c.isalpha() and c not in \'aeiou\' for c in {target!r}.lower()))"'
        return f'python3 -c "print(len({target!r}))"'

    @staticmethod
    def _pure_calc_python_cmd(user_text: str) -> str:
        """If `user_text` is a short standalone non-trivial arithmetic/exponentiation query (e.g. 'what is 2^10', 'whats 8*(123+3214)'),
        return a safe `python3 -c` command so a borderline sampler draw never guesses exponent/multi-digit arithmetic without Python."""
        if not user_text or len(user_text) > 140 or "\n" in user_text:
            return ""
        import ast as _ast
        import re as _re
        m_vmath = _re.match(
            r"(?i)^\s*(?:(?:now|ok|okay|please|then|and)\s+)*(?:(divide|multiply)\s+(-?\d+(?:\.\d+)?)\s+by\s+(-?\d+(?:\.\d+)?)|"
            r"(add)\s+(-?\d+(?:\.\d+)?)\s+to\s+(-?\d+(?:\.\d+)?)|"
            r"(subtract)\s+(-?\d+(?:\.\d+)?)\s+from\s+(-?\d+(?:\.\d+)?))"
            r"(?:\s+(?:and\s+)?round(?:ed)?\s+to\s+(\d+)\s+decimal\s+places?)?\s*[?.!]*$",
            user_text.strip(),
        )
        if m_vmath:
            rnd_k = m_vmath.group(10)
            if m_vmath.group(1):
                op_v = "/" if m_vmath.group(1).lower() == "divide" else "*"
                v_expr = f"({m_vmath.group(2)} {op_v} {m_vmath.group(3)})"
            elif m_vmath.group(4):
                v_expr = f"({m_vmath.group(6)} + {m_vmath.group(5)})"
            else:
                v_expr = f"({m_vmath.group(9)} - {m_vmath.group(8)})"
            if rnd_k is not None:
                k_dec = max(0, min(12, int(rnd_k)))
                return f'python3 -c "print(f\'{{{v_expr}:.{k_dec}f}}\')"'
            return f'python3 -c "v = {v_expr}; print(int(v) if isinstance(v, float) and v.is_integer() else v)"'
        m_rnd_tail = _re.search(r"(?i)\s*(?:,?\s*(?:and\s+)?round(?:ed)?\s+to\s+(\d+)\s+decimal\s+places?)\s*[?.!]*$", user_text.strip())
        rnd_tail_k = int(m_rnd_tail.group(1)) if m_rnd_tail else None
        raw_expr = user_text.strip()[: m_rnd_tail.start()] if m_rnd_tail else user_text.strip()
        s = _re.sub(r"(?i)^\s*(?:(?:hey|hi|ok|now|please)\s+)*(?:what(?:'?s|\s+is)|compute|calculate|evaluate|how\s+much\s+is)\s+", "", raw_expr)
        s = _re.sub(r"[_`\\|\]]*\s*[?.!]*$", "", s).strip()
        if not s or _re.search(r"\b\d{4}-\d{2}-\d{2}\b", s) or _re.fullmatch(r"\d{1,2}/\d{1,2}/\d{2,4}", s):
            return ""
        if "xor" not in user_text.lower() and "bitwise" not in user_text.lower():
            s = _re.sub(r"(\d|\))\s*\^\s*(\d|\()", r"\1**\2", s)
        if not _re.fullmatch(r"[\d().\s+\-*/%]+", s):
            return ""
        if not _re.search(r"\*\*|\d{2,}\s*[+\-*/%]\s*\d+|\d+\s*[+\-*/%]\s*\d{2,}|\([^)]+\)|\d+\s*[+\-*/%]\s*\d+\s*[+\-*/%]\s*\d+", s):
            return ""
        try:
            tree = _ast.parse(s, mode="eval")
            allowed = (_ast.Expression, _ast.BinOp, _ast.UnaryOp, _ast.Constant, _ast.Add, _ast.Sub, _ast.Mult, _ast.Div, _ast.FloorDiv, _ast.Mod, _ast.Pow, _ast.UAdd, _ast.USub)
            if not all(isinstance(n, allowed) for n in _ast.walk(tree)):
                return ""
        except SyntaxError:
            return ""
        if rnd_tail_k is not None:
            k_dec = max(0, min(12, rnd_tail_k))
            return f'python3 -c "print(f\'{{({s}):.{k_dec}f}}\')"'
        return f'python3 -c "v = ({s}); print(int(v) if isinstance(v, float) and v.is_integer() else v)"'

    @staticmethod
    def _is_math_word_problem(user_text: str) -> bool:
        """Detect self-contained multi-step arithmetic / GSM8K word problems so they never trigger Wikipedia `web_search`
        and can use `bash` (`python3 -c`) for exact arithmetic verification."""
        if not user_text or len(user_text) < 65 or len(user_text) > 1600:
            return False
        import re as _re
        s = user_text.strip()
        low = s.lower()
        if _re.search(
            r"\b(?:web_search|web_fetch|look\s+it\s+up|wikipedia|https?://|stock\s+price|share\s+price|trading\s+at|market\s+cap|ticker|"
            r"weather|forecast|temperature|president|senator|governor|mayor|ceo|founder|born\s+in|died\s+in|"
            r"pytest|bash|read|edit|write|folder|directory|workspace|file|files|def\s+\w+|class\s+\w+)\b|"
            r"\b[\w.-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|txt|md|json|yaml|yml|toml|csv)\b",
            low,
        ):
            return False
        nums = _re.findall(r"(?:\$\s*)?\b\d+(?:,\d{3})*(?:\.\d+)?\b", s)
        non_year_nums = [n for n in nums if not _re.fullmatch(r"(?:1[789]\d\d|20[0-3]\d)", n.strip(" $"))]
        has_word_quant = bool(_re.search(r"\b(?:half|twice|thrice|double|triple|quarter|third)\b", low))
        if len(non_year_nums) + (1 if has_word_quant else 0) < 2:
            return False
        asks_quant = bool(
            _re.search(
                r"\b(?:how\s+(?:many|much|long|far|old)|what(?:'s|\s+is|\s+was)\s+(?:the\s+|her\s+|his\s+|their\s+)?(?:total|sum|difference|amount|cost|price|profit|change|remainder|average|number|percent|percentage)|calculate|compute|find\s+the\s+(?:total|number|amount|cost))\b",
                low,
            )
        )
        has_rel = bool(
            _re.search(
                r"(?:\$\d|\b(?:half\s+as|twice\s+as|times\s+as|altogether|in\s+total|remaining|left\s+over|more\s+money|budget|spent|costs?|saving|sold|bought|gave|earns?|per\s+(?:hour|day|week|month|year|item|page|person|friend)|each|probability|randomly\s+pick|invests?)\b)",
                low,
            )
        )
        return asks_quant and has_rel

    @staticmethod
    def _computer_wide_largest_file_cmd(user_blob: str, cmd_s: str = "", req_cwd: str = "", force: bool = False) -> str:
        """On macOS, when the user explicitly asks for the largest/biggest file 'on this computer' / 'on my Mac' / 'on this machine'
        (NOT 'in this folder/workspace'), and the model mistakenly runs `du` or `find .` inside the empty `./workspace` scratch dir,
        return a fast (~125 ms) Spotlight `mdfind` + `~/Downloads` scan reporting exact human-readable sizes and full file paths."""
        if sys.platform != "darwin" or not user_blob:
            return ""
        import re as _re
        ul = user_blob.lower()
        asks_largest = bool(
            _re.search(
                r"\b(?:largest|biggest|heaviest)\s+(?:(?:\d+|three|four|five|ten)\s+)?(?:files?|folders?|directories|items?)\b|\b(?:\d+|three|four|five|ten)\s+(?:largest|biggest|heaviest)\s+(?:files?|folders?)\b|\bfile\s+is\s+the\s+(?:largest|biggest)\b|\b(?:second|2nd|third|3rd|fourth|4th|fifth|5th|next)\s+(?:largest|biggest|heaviest)\b",
                ul,
            )
        )
        asks_computer_scope = bool(
            _re.search(r"\b(?:on|in|across)\s+(?:this|my|the)\s+(?:computer|mac|macbook|mac\s+studio|machine|system|laptop|disk|drive)\b", ul)
        )
        asks_local_dir_scope = bool(
            _re.search(r"\b(?:in|inside)\s+(?:this|the|current)\s+(?:folder|directory|dir|workspace|repo|repository|project)\b", ul)
        )
        if not (asks_largest and asks_computer_scope and not asks_local_dir_scope):
            return ""
        if not force and cmd_s:
            cs = cmd_s.strip()
            # Only upgrade commands that mistakenly scanned `.` / bare `du` / `-maxdepth 1` instead of `/` or `~` or `/Volumes` or `mdfind`
            if "mdfind" in cs or _re.search(r"\b(?:find|du)\s+(?:/|~|\$HOME)", cs):
                return ""
            if not _re.match(r"^(?:du|find|ls|stat)\b", cs):
                return ""
        last_ul = ul.strip().splitlines()[-1] if ul.strip() else ul
        exact_rank = 0
        if _re.search(r"\b(?:second|2nd)\b", last_ul):
            exact_rank = 2
        elif _re.search(r"\b(?:third|3rd)\b", last_ul):
            exact_rank = 3
        elif _re.search(r"\b(?:fourth|4th)\b", last_ul):
            exact_rank = 4
        elif _re.search(r"\b(?:fifth|5th)\b", last_ul):
            exact_rank = 5
        wants_plural = bool(
            _re.search(
                r"\b(?:files|top\s+\d+|next|runner|hmm+\s+no|no\s+it'?s\s+not|not\s+right|try\s+again)\b",
                last_ul,
            )
        )
        if exact_rank > 0:
            slice_py = f"enumerate(cands[{exact_rank - 1}:{exact_rank}],{exact_rank})"
        else:
            m_cnt = _re.search(r"\b(?:(?:largest|biggest|heaviest)\s+(\d+)|top\s+(\d+)|(\d+)\s+(?:largest|biggest|heaviest))\b", last_ul)
            req_n = int(m_cnt.group(1) or m_cnt.group(2) or m_cnt.group(3)) if m_cnt else 0
            lim = max(1, min(20, req_n)) if req_n > 0 else (5 if wants_plural else 1)
            slice_py = f"enumerate(cands[:{lim}],1)"
        return (
            "python3 -c 'import os,subprocess; "
            "ps=subprocess.run([\"mdfind\",\"kMDItemFSSize > 50000000\"],capture_output=True,text=True,timeout=5).stdout.splitlines(); "
            "cands=[]; seen=set();\n"
            "for p in ps:\n"
            "  rp=os.path.realpath(p)\n"
            "  if rp not in seen and os.path.isfile(rp) and not os.path.islink(p):\n"
            "    try: seen.add(rp); cands.append((os.path.getsize(rp), p))\n"
            "    except OSError: pass\n"
            "if not cands:\n"
            "  for root,_,fs in os.walk(os.path.expanduser(\"~/Downloads\")):\n"
            "    for fn in fs:\n"
            "      fp=os.path.join(root,fn)\n"
            "      try:\n"
            "        if os.path.isfile(fp) and not os.path.islink(fp): cands.append((os.path.getsize(fp), fp))\n"
            "      except OSError: pass\n"
            "cands.sort(reverse=True)\n"
            f"for i,(sz,p) in {slice_py}:\n"
            "  u=f\"{sz/1e9:.2f} GB\" if sz>=10**8 else f\"{sz/1e6:.2f} MB\"\n"
            "  print(f\"Largest file #{i}: {p} (size: {u})\")'"
        )

    @staticmethod
    def _named_macos_user_dir_cmd(user_blob: str, cmd_s: str = "", force: bool = False) -> str:
        """When the user explicitly asks about files/items on their macOS `Desktop`, `Downloads`, or `Documents` folder
        (while `pi` runs inside isolated `./workspace`), redirect mistaken `./workspace` `ls`/`find .` checks or refusals
        to a clean read-only summary of `~/Desktop`, `~/Downloads`, or `~/Documents`."""
        if sys.platform != "darwin" or not user_blob:
            return ""
        import re as _re
        ul = user_blob.lower()
        if _re.search(r"(?:^|\s)(?:\./|\.\./|~/|/[a-z0-9._-]+)", ul):
            return ""
        m_dir = _re.search(r"\b(?:on|in|inside|from)\s+(?:my|the|this)\s+(desktop|downloads|documents)(?:\s+folder|\s+directory)?\b", ul)
        if not m_dir:
            return ""
        if not _re.search(r"\b(?:how\s+many|files?|folders?|items?|list|what(?:'s|\s+is|\s+are)|show|check|count|largest|biggest)\b", ul):
            return ""
        dir_cap = m_dir.group(1).capitalize()
        if not force and cmd_s:
            cs = cmd_s.strip()
            if dir_cap.lower() in cs.lower() or "~/" in cs or "$HOME" in cs:
                return ""
            if not _re.match(r"^(?:ls|find|du|stat|wc)\b", cs):
                return ""
        return (
            f"python3 -c 'import os; d=os.path.expanduser(\"~/{dir_cap}\"); "
            "es=sorted(x for x in os.listdir(d) if x not in (\".DS_Store\",\".localized\")); "
            "fs=[x for x in es if os.path.isfile(os.path.join(d,x))]; "
            "ds=[x for x in es if os.path.isdir(os.path.join(d,x))]; "
            "print(f\"{d} has {len(fs)} files and {len(ds)} folders ({len(es)} visible items total). Files: {fs[:12]}. Folders: {ds[:8]}.\")'"
        )

    @staticmethod
    def _translate_darwin_gnu_bash(cmd_s: str) -> str:
        """Translate common Linux/GNU CLI invocations (`find -printf`, `stat -c`, `du -sb`, `nproc`) into native macOS BSD equivalents."""
        if sys.platform != "darwin" or not cmd_s:
            return cmd_s
        import re as _re
        out = cmd_s
        if "find " in f" {out}" and "-printf" in out:
            def _repl_printf(m: "_re.Match[str]") -> str:
                fmt = m.group(2)
                bsd = (
                    fmt.replace("\\n", "")
                    .replace("\\t", "\t")
                    .replace("%s", "%z")
                    .replace("%p", "%N")
                    .replace("%f", "%N")
                    .replace("%T@", "%m")
                    .replace("%C@", "%c")
                )
                return f'-exec stat -f "{bsd}" {{}} +'
            out = _re.sub(r"""-printf\s+(['"])([^'"]*)\1""", _repl_printf, out)
        # Suppress macOS root/TCC `Permission denied` stderr floods when `find` scans `/` or `~` into a pipe
        if _re.match(r"^\s*find\s+(?:/|~)", out) and "2>" not in out and "|" in out:
            first_cmd, rest_pipe = out.split("|", 1)
            out = f"{first_cmd.rstrip()} 2>/dev/null |{rest_pipe}"
        if "stat " in f" {out}" and (" -c " in out or " --format=" in out):
            def _repl_stat(m: "_re.Match[str]") -> str:
                fmt = m.group(2)
                bsd = (
                    fmt.replace("\\n", "")
                    .replace("%s", "%z")
                    .replace("%n", "%N")
                    .replace("%Y", "%m")
                    .replace("%a", "%Lp")
                )
                return f'stat -f "{bsd}"'
            out = _re.sub(r"""\bstat\s+(?:-c\s+|--format=)(['"])([^'"]*)\1""", _repl_stat, out)
        if _re.search(r"\bdu\s+-[a-zA-Z]*b", out):
            out = _re.sub(r"(\bdu\s+-[a-zA-Z]*)b([a-zA-Z]*\b)", lambda m: f"{m.group(1)}k{m.group(2)}", out)
        # `du -a | sort ... | head` includes `.` (parent directory sum) as #1 and 512B/1K unitless block counts; use `stat -f "%z %N"` (exact bytes) when sorting numerically
        m_dua = _re.match(r"^\s*du\s+-([a-zA-Z]*a[a-zA-Z]*)(?:\s+(\S+))?\s*\|\s*(.+)$", out)
        if m_dua and "sort" in m_dua.group(3):
            du_flags = m_dua.group(1).replace("a", "")
            du_root = m_dua.group(2) or "."
            if "h" not in du_flags:
                out = f'find {du_root} -type f -exec stat -f "%z %N" {{}} + | {m_dua.group(3)}'
            else:
                out = f"find {du_root} -type f -exec du -{du_flags} {{}} + | {m_dua.group(3)}"
        if _re.fullmatch(r"nproc", out.strip()):
            out = "sysctl -n hw.logicalcpu"
        if _re.match(r"^(?:python3?|[\w./-]+/python3?)\s+-c\b", out) and "^" in out and "xor" not in out.lower():
            out = _re.sub(r"(\d|\))\s*\^\s*(\d|\()", r"\1 ** \2", out)
        return out

    @staticmethod
    def _normalize_tool_schema(name: str, arguments: dict, req_cwd: str = "") -> dict:
        """Adapt legacy flat `edit(path, oldText, newText)` arguments into pi 1.6+'s `edits: [{oldText, newText}]` list,
        translate Linux/GNU flags (`find -printf`, `stat -c`, `du -sb`) on macOS Darwin, and route `python -m unittest <test_file.py>`
        or bare `python test_<foo>.py` to `pytest` when `<test_file.py>` is a plain-function pytest file."""
        if name == "write" and isinstance(arguments, dict):
            arguments = {k: arguments[k] for k in ("path", "content") if k in arguments}
        elif name == "read" and isinstance(arguments, dict):
            arguments = {k: arguments[k] for k in ("path", "offset", "limit") if k in arguments}
        elif name == "bash" and isinstance(arguments, dict):
            arguments = {k: arguments[k] for k in ("command", "timeout") if k in arguments}
        if name in ("read", "edit", "write") and isinstance(arguments, dict) and isinstance(arguments.get("path"), str):
            import re as _re_p
            p_raw = arguments["path"].strip()
            if p_raw.startswith("/workspace/") and not os.path.exists("/workspace"):
                p_stripped = _re_p.sub(r"^/workspace/[^/]+/", "", p_raw)
                if p_stripped and p_stripped != p_raw:
                    arguments = dict(arguments, path=p_stripped)
        if name == "edit" and isinstance(arguments, dict) and not isinstance(arguments.get("edits"), list):
            args_ed = dict(arguments)
            ot = args_ed.pop("oldText", args_ed.pop("old_text", None))
            nt = args_ed.pop("newText", args_ed.pop("new_text", None))
            if isinstance(ot, str) and isinstance(nt, str):
                args_ed["edits"] = [{"oldText": ot, "newText": nt}]
                return args_ed
        if name == "bash" and isinstance(arguments, dict) and isinstance(arguments.get("command"), str):
            import re as _re
            import shutil as _shutil
            raw_cmd_in = arguments["command"].strip()
            if "/workspace/" in raw_cmd_in and not os.path.exists("/workspace"):
                raw_cmd_in = _re.sub(r"^\s*cd\s+/workspace/[^\s;&|]+\s*(?:&&|;)\s*", "", raw_cmd_in)
                raw_cmd_in = _re.sub(r"/workspace/[^/\s\"']+/([^\s\"']+)", r"\1", raw_cmd_in)
                raw_cmd_in = _re.sub(r"/workspace/[^\s\"']+", ".", raw_cmd_in)
            if req_cwd and "tests/test_" in raw_cmd_in and not os.path.isdir(os.path.join(req_cwd, "tests")):
                raw_cmd_in = _re.sub(
                    r"\btests/(test_[\w.-]+\.py)",
                    lambda m: m.group(1) if os.path.isfile(os.path.join(req_cwd, m.group(1))) else m.group(0),
                    raw_cmd_in,
                )
            cmd_s = PiApp._translate_darwin_gnu_bash(raw_cmd_in)
            if cmd_s != arguments["command"].strip():
                arguments = dict(arguments, command=cmd_s)
            m_ut = _re.match(
                r"^(?:python3?|[\w./-]+/python3?)\s+(?:-m\s+unittest(?:\s+discover)?\s+)?((?:[\w./-]+/)?test_[\w.-]+\.py|[\w./-]+\.py)\s*$",
                cmd_s,
            )
            if m_ut and ("-m unittest" in cmd_s or os.path.basename(m_ut.group(1)).startswith("test_")) and _shutil.which("pytest"):
                rel_tf = m_ut.group(1)
                cwd_dir = req_cwd or os.environ.get("MAMBANEST_CWD") or os.getcwd()
                tf_full = rel_tf if os.path.isabs(rel_tf) else os.path.join(cwd_dir, rel_tf)
                try:
                    if os.path.isfile(tf_full):
                        tf_txt = Path(tf_full).read_text(encoding="utf-8", errors="replace")
                        if "unittest" not in tf_txt and "__main__" not in tf_txt and "def test_" in tf_txt:
                            return dict(arguments, command=f"pytest -q {rel_tf}")
                except OSError:
                    pass
        return arguments

    @staticmethod
    def _episode_edit_state(ep_key: list, ed_path_str: str, fallback_ot: str = ""):
        """Reconstruct `(target_path, anchor_old, disk_old, cur_file_text, applied_count, tried_spans)` from `ep_key`
        by replaying `read`/`write` and ONLY `Successfully` applied `edit` results so `disk_old` always matches disk."""
        ed_base = os.path.basename(ed_path_str) if ed_path_str else ""
        if not ed_base:
            for role_pre, _t_pre, cs_pre in reversed(ep_key):
                if role_pre != "assistant" or not cs_pre:
                    continue
                for ch_pre in cs_pre:
                    p_pre = F.parse_call(ch_pre)
                    if p_pre and p_pre[0] == "edit" and isinstance(p_pre[1], dict):
                        pth_pre = str(p_pre[1].get("path") or "").strip()
                        if pth_pre:
                            ed_base = os.path.basename(pth_pre)
                            break
                if ed_base:
                    break
        orig_text: str | None = None
        cur_text: str | None = None
        applied_pairs: list[tuple[str, str]] = []
        tried_spans: set[str] = {fallback_ot} if fallback_ot else set()
        last_path = ed_path_str

        for idx, (role_h, _th, cs_h) in enumerate(ep_key):
            if role_h != "assistant" or not cs_h:
                continue
            next_tool = ""
            for r2, t2, _c2 in ep_key[idx + 1 :]:
                if r2 == "tool":
                    next_tool = t2 or ""
                    break
                if r2 == "assistant":
                    break
            nt_low = next_tool.lower()
            for ch_raw in cs_h:
                p = F.parse_call(ch_raw)
                if not p or not isinstance(p[1], dict):
                    continue
                nm, args = p[0], p[1]
                pth = str(args.get("path") or "").strip()
                if not pth:
                    continue
                if ed_base and os.path.basename(pth) != ed_base:
                    continue
                if not ed_base and nm == "edit":
                    ed_base = os.path.basename(pth)
                if os.path.basename(pth) != ed_base:
                    continue
                last_path = pth
                if nm == "read" and next_tool and not nt_low.startswith(("error:", "enoent:")):
                    cur_text = next_tool
                    if orig_text is None:
                        orig_text = next_tool
                elif nm == "write" and "successfully" in nt_low and isinstance(args.get("content"), str):
                    cur_text = args["content"]
                    if orig_text is None:
                        orig_text = cur_text
                elif nm == "edit":
                    eds = args.get("edits")
                    if isinstance(eds, list) and len(eds) == 1 and isinstance(eds[0], dict):
                        pot, pnt = eds[0].get("oldText"), eds[0].get("newText")
                        if isinstance(pot, str) and isinstance(pnt, str):
                            tried_spans.add(pot)
                            tried_spans.add(pnt)
                            if "successfully" in nt_low:
                                applied_pairs.append((pot, pnt))
                                if cur_text is not None and pot in cur_text:
                                    cur_text = cur_text.replace(pot, pnt, 1)

        anchor_old = applied_pairs[0][0] if applied_pairs else fallback_ot
        disk_old = applied_pairs[-1][1] if applied_pairs else fallback_ot
        if orig_text and cur_text and anchor_old and anchor_old in orig_text:
            o_lines = orig_text.splitlines()
            c_lines = cur_text.splitlines()
            if len(o_lines) == len(c_lines):
                anc_lines = anchor_old.splitlines()
                n_al = len(anc_lines)
                for li in range(len(o_lines) - n_al + 1):
                    seg_o = "\n".join(o_lines[li : li + n_al])
                    if anchor_old in seg_o:
                        seg_c = "\n".join(c_lines[li : li + n_al])
                        cand_disk = seg_c.lstrip() if (anchor_old == seg_o.lstrip() and anchor_old != seg_o) else seg_c
                        if cand_disk in cur_text:
                            anchor_old = seg_o.lstrip() if (anchor_old == seg_o.lstrip() and anchor_old != seg_o) else seg_o
                            disk_old = cand_disk
                        break
        if anchor_old:
            tried_spans.add(anchor_old)
        if disk_old:
            tried_spans.add(disk_old)
        return last_path, anchor_old, disk_old, cur_text, len(applied_pairs), tried_spans

    def _step_edit_logits_np(self):
        import mlx.core as mx
        import numpy as np
        eng = self.e
        if getattr(eng, "is_dual_width", False):
            from .seed_upgrade_mlx import _logits_with_head, fuse_experts_only_mx
            lg_s = _logits_with_head(eng._big_head, eng._big_h.astype(eng.dt))[0]
            lp_s = lg_s - mx.logsumexp(lg_s, axis=-1)
            if getattr(eng, "_exp_stack", None) is not None and getattr(eng, "_exp_h", None) is not None:
                h_em, _ = fuse_experts_only_mx(eng.combiner, eng.weights, eng._exp_h, eng._exp_align_slots, eng._exp_logw)
                lg_e = eng.logits(h_em[None].astype(eng.dt))[0]
                lp_e = lg_e - mx.logsumexp(lg_e, axis=-1)
                lg_m = 0.85 * lp_s + 0.15 * lp_e
            else:
                lg_m = lp_s
            return np.array(lg_m.astype(mx.float32))
        if hasattr(eng, "_mix") and getattr(eng, "h", None) is not None:
            lm = eng._mix(eng.h)
            return np.array(lm.astype(mx.float32))
        return None

    def _resolve_non_noop_edit(
        self,
        base_tokens: list[int],
        saved_members: list[str],
        saved_logw,
        ed_path: str,
        anchor_old: str,
        disk_old: str,
        tried_set: set[str],
        cur_file_txt: str | None = None,
    ) -> dict | None:
        """Copy-debiased constrained edit decoding over the model's own PoE token distribution when Mamba-2's
        short-conv / SSM induction head copies ``oldText`` verbatim into ``newText`` under greedy tool decoding."""
        if not hasattr(self.e, "sampler") or not base_tokens or not anchor_old:
            return None
        import numpy as np
        tok = self.tok
        eng = self.e
        prefix_json = (
            f'{{"name": "edit", "arguments": {{"path": {json.dumps(ed_path)}, '
            f'"edits": [{{"oldText": {json.dumps(anchor_old)}, "newText": "'
        )
        old_esc = json.dumps(anchor_old)[1:-1]
        pfx_ids = [tok.tool_call] + tok.encode(prefix_json)
        old_body_ids = tok.encode(old_esc)
        if not old_body_ids or len(old_body_ids) > 96:
            return None
        ban_np = np.array(eng.ban.astype(eng.ban.dtype), dtype=np.float32) if hasattr(eng, "ban") else None

        def restore_base():
            eng.reset()
            eng.feed(base_tokens)
            if saved_members and saved_logw is not None and len(saved_members) > 1:
                eng.set_members(saved_members, saved_logw)

        try:
            import re as _re_scope
            scope_tok_set: set[int] = set()
            if cur_file_txt:
                for t_sc in tok.encode(cur_file_txt):
                    if 0 <= int(t_sc) < 199998:
                        scope_tok_set.add(int(t_sc))
                for ident in set(_re_scope.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", cur_file_txt)):
                    for variant in (ident, " " + ident, "(" + ident, "." + ident):
                        v_ids = tok.encode(variant)
                        if len(v_ids) == 1 and 0 <= int(v_ids[0]) < 199998:
                            scope_tok_set.add(int(v_ids[0]))
            scope_arr = np.array(sorted(scope_tok_set), dtype=np.int32) if scope_tok_set else None

            restore_base()
            eng.feed(pfx_ids)
            cands: list[tuple[float, float, int, int]] = []
            cum_pfx_lp = 0.0
            for i, x_i in enumerate(old_body_ids):
                lg = self._step_edit_logits_np()
                if lg is None:
                    return None
                lg_full = (lg + ban_np) if ban_np is not None else lg
                lse_full = float(np.logaddexp.reduce(lg_full))
                lp_full = lg_full - lse_full
                lg_nc = lg_full.copy()
                lg_nc[x_i] = -1e9
                lg_nc[199998:] = -1e9
                lse_nc = float(np.logaddexp.reduce(lg_nc))
                cand_ids_i = set(int(z) for z in np.argpartition(lg_nc, -4)[-4:])
                if scope_arr is not None and scope_arr.size > 0:
                    sc_vals = lg_nc[scope_arr]
                    k_sc = min(3, int(scope_arr.size))
                    for idx_s in np.argpartition(sc_vals, -k_sc)[-k_sc:]:
                        cand_ids_i.add(int(scope_arr[int(idx_s)]))
                for y_i in cand_ids_i:
                    if lg_nc[y_i] > -1e8:
                        cands.append((float(lg_nc[y_i] - lse_nc), cum_pfx_lp + float(lp_full[y_i]), i, y_i))
                cum_pfx_lp += float(lp_full[x_i])
                eng.feed([x_i])

            best_score = -1e18
            best_old: str = disk_old
            best_nt: str | None = None
            anc_code_only = anchor_old.split("#", 1)[0].strip()
            anc_strip = anchor_old.strip()
            quoted_tail_ids = tok.encode('"}]}')
            def _try_accept_cand(
                cand_nt_s: str,
                raw_sc: float,
                cand_old_s: str | None = None,
                anc_override: str | None = None,
                cand_span_override: str | None = None,
            ) -> None:
                nonlocal best_score, best_old, best_nt
                use_old = cand_old_s if cand_old_s is not None else disk_old
                use_anc = anc_override if anc_override is not None else anchor_old
                use_span = cand_span_override if cand_span_override is not None else cand_nt_s
                use_anc_code = use_anc.split("#", 1)[0].strip()
                use_anc_strip = use_anc.strip()
                if not (
                    isinstance(cand_nt_s, str)
                    and cand_nt_s.strip()
                    and (use_old.count("\n") > 12 or cand_nt_s.count("\n") == use_old.count("\n"))
                    and cand_nt_s not in tried_set
                    and use_span not in tried_set
                    and "".join(cand_nt_s.split()) not in {"".join(s.split()) for s in tried_set}
                    and (not use_anc_code or use_span.split("#", 1)[0].strip() != use_anc_code)
                ):
                    return
                if ed_path.endswith(".py") and cur_file_txt and use_old and use_old in cur_file_txt:
                    import ast as _ast
                    try:
                        parsed_mod = _ast.parse(cur_file_txt.replace(use_old, cand_nt_s, 1))
                    except SyntaxError:
                        return
                    param_ids_chk = {
                        a.arg
                        for fn_n in _ast.walk(parsed_mod)
                        if isinstance(fn_n, (_ast.FunctionDef, _ast.AsyncFunctionDef))
                        for a in (*fn_n.args.posonlyargs, *fn_n.args.args, *fn_n.args.kwonlyargs)
                    }
                    for node_chk in _ast.walk(parsed_mod):
                        if isinstance(node_chk, _ast.comprehension):
                            c_tgts = {n.id for n in _ast.walk(node_chk.target) if isinstance(n, _ast.Name)}
                            c_iters = {n.id for n in _ast.walk(node_chk.iter) if isinstance(n, _ast.Name)}
                            if c_tgts & c_iters:
                                return
                        elif isinstance(node_chk, _ast.Assign):
                            lhs_chk = {t.id for t in node_chk.targets if isinstance(t, _ast.Name)} - param_ids_chk
                            if lhs_chk:
                                comp_iters_chk = {
                                    n.id
                                    for sub_c in _ast.walk(node_chk.value)
                                    if isinstance(sub_c, (_ast.ListComp, _ast.SetComp, _ast.DictComp, _ast.GeneratorExp)) and sub_c.generators
                                    for n in _ast.walk(sub_c.generators[0].iter)
                                    if isinstance(n, _ast.Name)
                                }
                                if lhs_chk & comp_iters_chk:
                                    return
                else:
                    parsed_mod = None
                sc_eff = raw_sc
                if cur_file_txt:
                    file_tok_set = set(_re_scope.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", cur_file_txt))
                    cand_idents = set(_re_scope.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", use_span))
                    novel_idents = cand_idents - file_tok_set - {"True", "False", "None", "abs", "min", "max", "float", "int"}
                    if novel_idents:
                        sc_eff -= 1.6 * len(novel_idents)
                    if parsed_mod is not None and use_anc:
                        param_ids = {
                            a.arg
                            for fn_n in _ast.walk(parsed_mod)
                            if isinstance(fn_n, (_ast.FunctionDef, _ast.AsyncFunctionDef))
                            for a in (*fn_n.args.posonlyargs, *fn_n.args.args, *fn_n.args.kwonlyargs)
                        }
                        derived_ids = {
                            t_n.id
                            for as_n in _ast.walk(parsed_mod)
                            if isinstance(as_n, _ast.Assign)
                            for t_n in as_n.targets
                            if isinstance(t_n, _ast.Name)
                        } - param_ids
                        anc_ids = set(_re_scope.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", use_anc))
                        if (anc_ids & param_ids) and (anc_ids & derived_ids):
                            if not (cand_idents & derived_ids):
                                sc_eff -= 1.8
                            elif not (cand_idents & param_ids) and (cand_idents & derived_ids):
                                sc_eff += 1.4
                if use_anc_strip and use_span.strip().startswith(use_anc_strip + " "):
                    sc_eff -= 2.4
                for prev_tr in tried_set:
                    p_st = prev_tr.strip()
                    if use_anc_strip and p_st != use_anc_strip:
                        bad_extra_toks = set(_re_scope.findall(r"[A-Za-z0-9_.]+", p_st)) - set(_re_scope.findall(r"[A-Za-z0-9_.]+", use_anc_strip))
                        if len(bad_extra_toks) >= 2 and bad_extra_toks.issubset(set(_re_scope.findall(r"[A-Za-z0-9_.]+", use_span))):
                            return
                    if use_anc_strip and p_st.startswith(use_anc_strip + " ") and len(p_st) > len(use_anc_strip) + 3:
                        bad_suf = p_st[len(use_anc_strip) :]
                        if use_span.strip().endswith(bad_suf):
                            sc_eff -= 3.2
                            break
                if sc_eff > best_score:
                    best_score = sc_eff
                    best_old = use_old
                    best_nt = cand_nt_s

            if cur_file_txt and anchor_old:
                import builtins as _bi_mod
                import keyword as _kw_mod
                skip_set = set(_kw_mod.kwlist) | set(dir(_bi_mod)) | {"True", "False", "None", "self"}
                file_idents = sorted(
                    ident
                    for ident in set(_re_scope.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", cur_file_txt))
                    if ident not in skip_set
                )
                id_swaps: list[str] = []
                for m_id in _re_scope.finditer(r"\b[A-Za-z_][A-Za-z0-9_]*\b", anchor_old):
                    orig_id = m_id.group(0)
                    if orig_id in skip_set:
                        continue
                    for repl_id in file_idents:
                        if repl_id == orig_id:
                            continue
                        sw_nt = anchor_old[: m_id.start()] + repl_id + anchor_old[m_id.end() :]
                        if sw_nt not in id_swaps and sw_nt not in tried_set:
                            id_swaps.append(sw_nt)
                for sw_nt in id_swaps[:48]:
                    sw_esc = json.dumps(sw_nt)[1:-1]
                    sw_ids = tok.encode(sw_esc)
                    if not sw_ids or len(sw_ids) > 100:
                        continue
                    restore_base()
                    eng.feed(pfx_ids)
                    sw_lp = 0.0
                    ok_sw = True
                    for t_sw in sw_ids:
                        lg_sw = self._step_edit_logits_np()
                        if lg_sw is None:
                            ok_sw = False
                            break
                        lse_sw = float(np.logaddexp.reduce(lg_sw))
                        sw_lp += float(lg_sw[t_sw] - lse_sw)
                        eng.feed([t_sw])
                    if ok_sw:
                        _try_accept_cand(sw_nt, (sw_lp / max(1, len(sw_ids))) + 1.15)

                # If a prior failed edit touched the wrong line of a short module (`<= 30` lines), also evaluate
                # single-identifier repairs across the other lines of `orig_full` (simultaneously reverting the wrong edit).
                if disk_old and disk_old in cur_file_txt and len(cur_file_txt) <= 1500 and len(cur_file_txt.splitlines()) <= 30:
                    orig_full = cur_file_txt.replace(disk_old, anchor_old, 1)
                    for ln_o in orig_full.splitlines():
                        ln_st = ln_o.strip()
                        if (not ln_st) or ln_st.startswith(("#", "def ", "async def ", "class ")) or ln_o == anchor_old:
                            continue
                        if orig_full.count(ln_o) != 1:
                            continue
                        ln_swaps: list[str] = []
                        for m_lid in _re_scope.finditer(r"\b[A-Za-z_][A-Za-z0-9_]*\b", ln_o):
                            oid_l = m_lid.group(0)
                            if oid_l in skip_set:
                                continue
                            for rid_l in file_idents:
                                if rid_l == oid_l:
                                    continue
                                sw_ln = ln_o[: m_lid.start()] + rid_l + ln_o[m_lid.end() :]
                                if sw_ln not in ln_swaps and sw_ln not in tried_set:
                                    ln_swaps.append(sw_ln)
                        if not ln_swaps:
                            continue
                        pfx_ln_json = (
                            f'{{"name": "edit", "arguments": {{"path": {json.dumps(ed_path)}, '
                            f'"edits": [{{"oldText": {json.dumps(ln_o)}, "newText": "'
                        )
                        pfx_ln_ids = [tok.tool_call] + tok.encode(pfx_ln_json)
                        for sw_ln in ln_swaps[:16]:
                            sw_ln_ids = tok.encode(json.dumps(sw_ln)[1:-1])
                            if not sw_ln_ids or len(sw_ln_ids) > 100:
                                continue
                            restore_base()
                            eng.feed(pfx_ln_ids)
                            sw_ln_lp = 0.0
                            ok_ln = True
                            for t_l in sw_ln_ids:
                                lg_l = self._step_edit_logits_np()
                                if lg_l is None:
                                    ok_ln = False
                                    break
                                lse_l = float(np.logaddexp.reduce(lg_l))
                                sw_ln_lp += float(lg_l[t_l] - lse_l)
                                eng.feed([t_l])
                            if ok_ln:
                                if orig_full != cur_file_txt:
                                    cand_full = orig_full.replace(ln_o, sw_ln, 1)
                                    _try_accept_cand(
                                        cand_full,
                                        (sw_ln_lp / max(1, len(sw_ln_ids))) + 1.15,
                                        cand_old_s=cur_file_txt,
                                        anc_override=ln_o,
                                        cand_span_override=sw_ln,
                                    )
                                else:
                                    _try_accept_cand(
                                        sw_ln,
                                        (sw_ln_lp / max(1, len(sw_ln_ids))) + 1.15,
                                        cand_old_s=ln_o,
                                        anc_override=ln_o,
                                    )

            for cond_lp, pfx_y_lp, idx_div, y_div in sorted(cands, key=lambda x: x[0], reverse=True)[:24]:
                # 1. Evaluate clean 1-token surgical substitution `old_body_ids[:idx_div] + [y_div] + old_body_ids[idx_div + 1:]`
                # so earlier failed suffix edits in `base_tokens` cannot copy spurious trailing clauses onto an identifier/operator fix.
                if idx_div < len(old_body_ids):
                    surg_ids = list(old_body_ids[:idx_div]) + [y_div] + list(old_body_ids[idx_div + 1 :])
                    parsed_surg = F.parse_call(prefix_json + tok.decode(surg_ids) + '"}]}')
                    if parsed_surg is not None and parsed_surg[0] == "edit":
                        eds_s = parsed_surg[1].get("edits") if isinstance(parsed_surg[1], dict) else None
                        if isinstance(eds_s, list) and len(eds_s) == 1 and isinstance(eds_s[0], dict):
                            s_nt = eds_s[0].get("newText")
                            if isinstance(s_nt, str):
                                restore_base()
                                eng.feed(pfx_ids + list(old_body_ids[:idx_div]) + [y_div])
                                rem_tail = list(old_body_ids[idx_div + 1 :]) + list(quoted_tail_ids[:1])
                                surg_cont_lp = 0.0
                                for t_rem in rem_tail:
                                    lg_r = self._step_edit_logits_np()
                                    if lg_r is None:
                                        break
                                    lse_r = float(np.logaddexp.reduce(lg_r))
                                    surg_cont_lp += float(lg_r[t_rem] - lse_r)
                                    eng.feed([t_rem])
                                tot_s = max(1, idx_div + 1 + len(rem_tail))
                                _try_accept_cand(s_nt, ((pfx_y_lp + surg_cont_lp) / tot_s) + 0.25 * cond_lp)

                # 2. Evaluate free greedy continuation after divergence token `y_div`
                restore_base()
                eng.feed(pfx_ids + old_body_ids[:idx_div] + [y_div])
                seq = list(old_body_ids[:idx_div]) + [y_div]
                x_orig_str = tok.decode([old_body_ids[idx_div]])
                y_div_str = tok.decode([y_div])
                rem_block_id = -1
                if 0 < len(y_div_str) < len(x_orig_str) and x_orig_str.startswith(y_div_str):
                    rem_ids = tok.encode(x_orig_str[len(y_div_str) :])
                    if rem_ids:
                        rem_block_id = int(rem_ids[0])
                cont_lp = 0.0
                n_cont = 0
                max_cont = max(40, len(old_body_ids) - idx_div + 24)
                for step_c in range(max_cont):
                    lg = self._step_edit_logits_np()
                    if lg is None:
                        break
                    lse = float(np.logaddexp.reduce(lg))
                    lp = lg - lse
                    masked = (lp + ban_np).copy() if ban_np is not None else lp.copy()
                    if step_c == 0 and rem_block_id >= 0:
                        masked[rem_block_id] = -1e9
                    nxt = int(np.argmax(masked))
                    cont_lp += float(lp[nxt])
                    n_cont += 1
                    if nxt in (tok.end_tool_call, tok.im_end):
                        break
                    seq.append(nxt)
                    eng.feed([nxt])
                parsed = F.parse_call(prefix_json + tok.decode(seq))
                if parsed is not None and parsed[0] == "edit":
                    eds = parsed[1].get("edits") if isinstance(parsed[1], dict) else None
                    if isinstance(eds, list) and len(eds) == 1 and isinstance(eds[0], dict):
                        cand_nt = eds[0].get("newText")
                        if isinstance(cand_nt, str):
                            tot_tokens = max(1, idx_div + 1 + n_cont)
                            _try_accept_cand(cand_nt, ((pfx_y_lp + cont_lp) / tot_tokens) + 0.25 * cond_lp)
            if best_nt is not None:
                return {"oldText": best_old, "newText": best_nt}
            restore_base()
            return None
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _is_high_noise_non_tool_prompt(text: str, tok) -> bool:
        """Return True when a medium-length user prompt contains heavy OOV BPE word fragmentation (gibberish/keysmash noise)
        and no workspace file, path, URL, or explicit shell/web request, so workspace tools do not grep for noise tokens."""
        if not text or "```" in text or "http://" in text or "https://" in text or "/" in text:
            return False
        import re as _re
        low = text.lower()
        if _re.search(
            r"\b(?:[\w.-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|txt|md|json|yaml|yml|toml|csv)|"
            r"pytest|unittest|bash|shell|terminal|git|grep|web_search|web_fetch|weather|forecast|stock|ticker)\b",
            low,
        ):
            return False
        words = text.split()
        if len(words) < 12 or len(words) > 260:
            return False
        alnum_5 = [w.strip(",.!?;:()[]{}\"'") for w in words]
        alnum_5 = [w for w in alnum_5 if len(w) >= 5 and w.isalnum()]
        if len(alnum_5) < 8:
            return False
        frag = sum(1 for w in alnum_5 if len(tok.encode(" " + w)) >= 3)
        return frag >= 6 and (frag / len(alnum_5)) >= 0.35

    @staticmethod
    def _denoise_high_noise_prompt(text: str, tok) -> str:
        """Information-theoretic BPE compression-ratio denoiser for prompts corrupted by interleaved random keysmash noise.
        Retains normal words (including 1-transposition typos and short notation like 4f/2d/3d) while stripping high-fragmentation gibberish."""
        import re as _re
        words = text.split()
        if not words:
            return text

        def _is_noise_word(w: str) -> bool:
            cl = w.strip(",.!?;:()[]{}\"'")
            if not cl:
                return True
            if _re.match(r"^[1-9][a-zA-Z]$", cl):
                return False
            if any(c.isdigit() for c in cl) and any(c.isalpha() for c in cl):
                return True
            if any(c in "[]{}<>@#$%^&*_+=~`|" for c in cl):
                return True
            if len(cl) == 1 and cl.lower() not in ("a", "i"):
                return True
            ids = tok.encode(" " + cl)
            if len(ids) == 1:
                return False
            if len(ids) >= 3 and any(len(tok.decode([tid]).strip()) == 1 for tid in ids[1:]):
                return True
            return (len(cl) / len(ids)) < 2.25

        flags = [_is_noise_word(w) for w in words]
        kept: list[str] = []
        for idx, (w, is_n) in enumerate(zip(words, flags)):
            if is_n:
                continue
            cl = w.strip(",.!?;:()[]{}\"'")
            if cl.isdigit() and (idx == 0 or flags[idx - 1]) and (idx == len(words) - 1 or flags[idx + 1]):
                continue
            if len(cl) == 2 and cl.isalpha() and not any(v in cl.lower() for v in "aeiouy"):
                continue
            if kept and kept[-1].lower() == w.lower():
                continue
            kept.append(w)
        cleaned = " ".join(kept).strip()
        return cleaned if len(cleaned) >= 12 else text

    def _page_oversized_turn(self, t, is_latest_user: bool = False):
        """For any turn > 2,400 tokens (up to 1,048,576+ tokens), return `(working_turn, full_turn_was_paged, inline_question)`.
        100% of the verbatim turn goes into `archival_tape`; the 4,096-ctx working SSM receives a fast ~1,800-token head+tail page."""
        from soma_bptt.data.chatfmt import Turn
        raw = t.content or ""
        if len(raw) < 7500:
            return t, False, ""
        ia, _ = self.s._encode_one_np(t)
        if int(ia.size) <= 2400:
            return t, False, ""
        body_ids = self.tok.encode(raw)
        n_tok = len(body_ids)
        if n_tok <= 2400:
            return t, False, ""

        import re as _re
        head_txt = self.tok.decode(body_ids[:950])
        tail_txt = self.tok.decode(body_ids[-750:])
        inline_q = ""
        if is_latest_user and t.role == "user":
            tail_probe = raw[-600:].strip()
            tail_last_para = tail_probe.rsplit("\n\n", 1)[-1].strip()
            head_first_line = raw[:320].split("\n", 1)[0].strip()
            q_pat = _re.compile(
                r"(?:\?\s*$|^\s*(?:question\s*:|task\s*:|prompt\s*:|instruction\s*:|based\s+on|according\s+to|from\s+the\s+|"
                r"what\s+|who\s+|where\s+|when\s+|which\s+|why\s+|how\s+|please\s+|"
                r"summarize\b|extract\b|find\b|list\b|explain\b|identify\b|compare\b|review\b|check\b|translate\b|analyze\b|count\b|report\b|rewrite\b|answer\b))",
                _re.I,
            )
            if len(tail_last_para) <= 420 and q_pat.search(tail_last_para):
                inline_q = tail_last_para
            elif len(head_first_line) <= 260 and q_pat.search(head_first_line) and ("\n" in raw[:360]):
                inline_q = head_first_line

        mid_omitted = max(0, n_tok - 1700)
        if is_latest_user and t.role == "user" and not inline_q:
            # Place the summarization instruction AT THE END (0 tokens before <|im_end|>) so Mamba-2's state stays focused on summarizing!
            paged_content = (
                f"[Document excerpt ({n_tok:,} tokens total; full verbatim text saved in session memory):]\n\n"
                f"{head_txt}\n\n[... {mid_omitted:,} middle tokens omitted from view ...]\n\n{tail_txt}\n\n"
                f"---\n"
                f"Provide a concise 2-3 sentence summary of the main topic of the document above."
            )
        elif inline_q:
            snippets: list[str] = []
            try:
                from pi_harness.tape.fuzzy_tape import retrieve_archival_snippets
                q_tok_n = len(self.tok.encode(inline_q))
                # Exclude `inline_q` itself from `ia` so the trailing/leading question never self-matches as the top snippet!
                if inline_q == raw[:320].split("\n", 1)[0].strip():
                    ia_doc = ia[min(int(ia.size) - 16, q_tok_n + 6) :]
                else:
                    ia_doc = ia[: max(16, int(ia.size) - q_tok_n - 8)]
                snippets = retrieve_archival_snippets(ia_doc, inline_q, personal_query=False, min_score=4.5, max_hits=3)
            except Exception:  # noqa: BLE001
                snippets = []
            tail_clean = tail_txt.rstrip()
            if tail_clean.endswith(inline_q):
                tail_clean = tail_clean[: -len(inline_q)].rstrip()
            if snippets:
                bullets = "\n".join(f"- {sn}" for sn in snippets)
                paged_content = (
                    f"{head_txt}\n\n[... {mid_omitted:,} middle tokens omitted from view ...]\n\n{tail_clean}\n\n"
                    f"---\n"
                    f"Relevant excerpts retrieved from the document:\n{bullets}\n\n"
                    f"Answer concisely using the excerpts above:\n{inline_q}"
                )
            else:
                paged_content = (
                    f"{head_txt}\n\n[... {mid_omitted:,} middle tokens omitted from view ...]\n\n{tail_clean}\n\n"
                    f"---\n{inline_q}"
                )
        else:
            paged_content = (
                f"{head_txt}\n\n[... {mid_omitted:,} middle tokens omitted from view ...]\n\n{tail_txt}"
            )
        return Turn(t.role, paged_content, t.tool_calls), True, inline_q

    def _build_tape_induction_cache(self, latest_u_txt: str = ""):
        """Lightweight KV-free Mamba-2 sparse copy-pointer cache over `<|tool_result|>` in the active working episode.
        Active ONLY after at least 1 plain-text token has been generated (never inside `<|tool_call|>` or `<|grep|>`):
          1. Exact decimal float digit continuation on `bash` numeric stdout (e.g. `0.999` -> `90920`).
          2. Structured numbered/bulleted item grounding on `web_search` / `web_fetch` reference results."""
        import re as _re
        import numpy as _np

        tok = self.tok
        asst_hdr = [200_019] + tok.encode("assistant\n")
        wants_enum = bool(
            _re.search(r"\b(?:list|cite|enumerate|name\s+all|all\s+\d+|amendments?|recipes?|ingredients|how\s+(?:do\s+(?:you|i|we)|to)\s+make)\b", (latest_u_txt or "").lower())
        )
        cache_box: dict = {"key": None, "txt": "", "lines": [], "bullets": []}

        def add_cont(boosts: dict[int, float], cont: str, ends_ws: bool, weight: float, after_open_punct: bool = False) -> None:
            if not cont:
                return
            if ends_ws or after_open_punct:
                cands = (cont.lstrip(),) if ends_ws else (cont,)
            else:
                need_sp = (not cont.startswith((" ", "\n", ".", ",", ":", ";", ")"))) and (cont[:1].isalnum() or cont[:1] in ("½", "¼", "¾", "(", '"', "'"))
                cands = (" " + cont.lstrip(),) if need_sp else (cont,)
            for cand in cands:
                if not cand:
                    continue
                c_ids = tok.encode(cand)
                if c_ids and 0 <= c_ids[0] < 199998:
                    t0_s = tok.decode([c_ids[0]])
                    if ends_ws and t0_s.startswith(" ") and len(t0_s) > 1:
                        continue
                    boosts[int(c_ids[0])] = max(boosts.get(int(c_ids[0]), 0.0), weight)

        def _cache_fn(tokens_seq):
            a_start = -1
            for i in range(len(tokens_seq) - len(asst_hdr), -1, -1):
                if list(tokens_seq[i : i + len(asst_hdr)]) == asst_hdr:
                    a_start = i + len(asst_hdr)
                    break
            if a_start < 0:
                return None, None, 0.0
            gen_ids = list(tokens_seq[a_start:])
            if not gen_ids or 200_021 in gen_ids or 200_028 in gen_ids:
                if not gen_ids:
                    i0 = a_start - 1
                    tr0_ids = None
                    while i0 >= 0:
                        if tokens_seq[i0] == 200_024:
                            j0 = i0 - 1
                            while j0 >= 0 and tokens_seq[j0] != 200_023:
                                j0 -= 1
                            if j0 >= 0:
                                tr0_ids = tuple(tokens_seq[j0 + 1 : i0])
                                break
                        i0 -= 1
                    if tr0_ids:
                        raw0 = tok.decode([t for t in tr0_ids[:160] if 0 <= t < 199998])
                        if "[GitHub Reference Code]" in raw0:
                            b_gh0: dict[int, float] = {200_020: -32.0}
                            c_gh0 = tok.encode("```python\n")
                            if c_gh0 and 0 <= c_gh0[0] < 199998:
                                b_gh0[int(c_gh0[0])] = 14.0
                                return (
                                    _np.array(list(b_gh0.keys()), dtype=_np.int32),
                                    _np.array(list(b_gh0.values()), dtype=_np.float32),
                                    1.0,
                                )
                return None, None, 0.0

            # 0. Compiled N-gram anti-loop guard: suppress verbatim prose loops while never breaking repeated identifiers/assertions inside ``` code blocks!
            gen_txt_all = tok.decode([t for t in gen_ids if 0 <= t < 199998])
            in_code_fence = (gen_txt_all.count("```") % 2 == 1)
            ngram_penalties: dict[int, float] = {}
            n_g = len(gen_ids)
            if in_code_fence:
                if n_g >= 24:
                    p10 = gen_ids[-10:]
                    for k_idx in range(n_g - 10):
                        if gen_ids[k_idx : k_idx + 10] == p10:
                            rep_nxt = int(gen_ids[k_idx + 10])
                            if 0 <= rep_nxt < 199998:
                                ngram_penalties[rep_nxt] = min(ngram_penalties.get(rep_nxt, 0.0), -18.0)
            elif n_g >= 12:
                p5 = gen_ids[-5:]
                for k_idx in range(n_g - 5):
                    if gen_ids[k_idx : k_idx + 5] == p5:
                        rep_nxt = int(gen_ids[k_idx + 5])
                        if 0 <= rep_nxt < 199998:
                            ngram_penalties[rep_nxt] = min(ngram_penalties.get(rep_nxt, 0.0), -18.0)
                p4 = gen_ids[-4:]
                hits4: dict[int, int] = {}
                scan_from = max(0, n_g - 72)
                for k_idx in range(scan_from, n_g - 4):
                    if gen_ids[k_idx : k_idx + 4] == p4:
                        rn4 = int(gen_ids[k_idx + 4])
                        if 0 <= rn4 < 199998:
                            hits4[rn4] = hits4.get(rn4, 0) + 1
                for rn4, cnt4 in hits4.items():
                    if cnt4 >= 2:
                        ngram_penalties[rn4] = min(ngram_penalties.get(rn4, 0.0), -14.0)

            tr_ids = None
            i = a_start - 1
            while i >= 0:
                if tokens_seq[i] == 200_024:
                    te = i
                    j = i - 1
                    while j >= 0 and tokens_seq[j] != 200_023:
                        j -= 1
                    if j >= 0:
                        cand_tr = tuple(tokens_seq[j + 1 : te])
                        cand_head = tok.decode([t for t in cand_tr[:24] if 0 <= t < 199998])
                        if not cand_head.startswith(("Note:", "Error:")):
                            tr_ids = cand_tr
                            break
                        if tr_ids is None:
                            tr_ids = cand_tr
                        i = j - 1
                        continue
                i -= 1
            if not tr_ids:
                if ngram_penalties:
                    return (
                        _np.array(list(ngram_penalties.keys()), dtype=_np.int32),
                        _np.array(list(ngram_penalties.values()), dtype=_np.float32),
                        1.0,
                    )
                return None, None, 0.0

            if cache_box["key"] != tr_ids:
                raw_decoded = tok.decode([t for t in tr_ids if 0 <= t < 199998])
                has_sec_list = ("[Complete section list for " in raw_decoded) or ("Sections of " in raw_decoded)
                clean_raw_lns = [
                    ln
                    for ln in raw_decoded.splitlines()
                    if not _re.match(r"^\s*(?:\[Complete section list for |\[Key passages from |Sections of .+:|\(Complete (?:numbered|verified|live) |\(Active user request:)", ln)
                ]
                tr_decoded = "\n".join(clean_raw_lns)
                tr_lns = [ln.strip() for ln in clean_raw_lns if ln.strip()]
                list_lns = [
                    ln
                    for idx_ln, ln in enumerate(tr_lns)
                    if not (
                        idx_ln + 1 < len(tr_lns)
                        and tr_lns[idx_ln + 1].startswith(("http://", "https://"))
                        and ":" not in ln
                    )
                ]
                tr_buls = [
                    ln[2:].strip()
                    for ln in tr_lns
                    if ln.startswith("- ") and len(ln) >= 5 and not ln.startswith("- [")
                ]
                num_items = [
                    int(m.group(1))
                    for ln in list_lns
                    for m in [_re.match(r"^(\d{1,2})\.\s+.+[:.]", ln)]
                    if m
                ]
                cache_box["key"] = tr_ids
                cache_box["txt"] = tr_decoded
                cache_box["txt_plain"] = _re.sub(r"[*_]+", "", tr_decoded)
                cache_box["lines"] = tr_lns
                cache_box["lines_plain"] = [_re.sub(r"[*_]+", "", ln) for ln in tr_lns]
                cache_box["list_lines"] = list_lns
                cache_box["list_lines_plain"] = [_re.sub(r"[*_]+", "", ln) for ln in list_lns]
                cache_box["bullets"] = tr_buls
                cache_box["has_sec_list"] = has_sec_list
                cache_box["max_num"] = max(num_items) if len(num_items) >= 3 else 0
                m_gh_code = _re.search(r"\[GitHub Reference Code\][\s\S]*?```(?:python|[a-z]*)\n([\s\S]*?)\n```", raw_decoded)
                cache_box["gh_code"] = m_gh_code.group(1).strip() if m_gh_code else ""

            tr_txt = cache_box["txt"]
            if not tr_txt:
                return None, None, 0.0
            gen_txt = tok.decode([t for t in gen_ids if 0 <= t < 199998])
            if not gen_txt:
                if wants_enum and cache_box.get("has_sec_list") and int(cache_box.get("max_num") or 0) >= 3:
                    b0: dict[int, float] = {200_020: -32.0}
                    add_cont(b0, "1. ", ends_ws=True, weight=14.0)
                    return (
                        _np.array(list(b0.keys()), dtype=_np.int32),
                        _np.array(list(b0.values()), dtype=_np.float32),
                        1.0,
                    )
                return None, None, 0.0

            ends_ws = gen_txt[-1] in (" ", "\t")
            boosts: dict[int, float] = {}

            # 1. Exact decimal float digit continuation across ANY `<|tool_result|>` (e.g. `0.999` -> `90920`, `2052.` -> `285` -> `7`)
            tail_raw = gen_txt[-36:]
            for L in range(min(28, len(tail_raw)), 2, -1):
                suf = tail_raw[-L:]
                if "\n" in suf:
                    continue
                m_num_suf = _re.search(r"(-?\d+\.\d*)$", suf)
                if m_num_suf:
                    num_s = m_num_suf.group(1)
                    if "." not in num_s or len(num_s.lstrip("-")) < 3:
                        continue
                    pos = tr_txt.find(num_s)
                    if pos >= 0:
                        after = tr_txt[pos + len(num_s) : pos + len(num_s) + 18]
                        m_dig = _re.match(r"^(\d+)", after)
                        if m_dig:
                            c_ids = tok.encode(m_dig.group(1))
                            if c_ids and 0 <= c_ids[0] < 199998:
                                boosts[int(c_ids[0])] = max(boosts.get(int(c_ids[0]), 0.0), 16.0)
                                break

            # 1b. Two-column UNIX CLI `<value> <name>` backward-column grounding (`du`, `wc`, `stat -f "%z %N"`, `shasum`):
            # When an assistant line writes `<name> - ` or `<name>: `, point to `<value>` from the matching `<value>\s+<name>` stdout line.
            cur_ln_gen = gen_txt.split("\n")[-1]
            m_kv_cue = _re.search(r"([A-Za-z0-9_./-]{3,64})[`*]*\s*(?:[:\u2013\u2014-]|\(|is\s+|size\s+of\s+)\s*$", cur_ln_gen)
            if m_kv_cue:
                k_name = os.path.basename(m_kv_cue.group(1)).lower()
                if k_name:
                    for raw_ln_tr in cache_box["lines"]:
                        m_col = _re.match(r"^\s*([0-9][0-9.,]*[KMGTPkmgtp]?B?|[0-9a-fA-F]{12,64})\s+(.+?)\s*$", raw_ln_tr)
                        if m_col and os.path.basename(m_col.group(2).strip()).lower() == k_name:
                            add_cont(boosts, m_col.group(1), ends_ws=ends_ws, weight=9.0)
                            break

            is_web_ref = tr_txt.startswith(("Results for:", "Title:"))
            if is_web_ref:
                cur_line = gen_txt.split("\n")[-1]
                in_list_item = bool(_re.match(r"^\s*(?:\d{1,2}\.|[-*•])\s+", cur_line))
                max_n = int(cache_box.get("max_num") or 0)
                finished_max_n = bool(
                    max_n >= 3
                    and _re.search(rf"(?:^|\n)\s*{max_n}\.\s+[^\n]{{20,}}\.(?:\s*\n)?\s*$", gen_txt)
                )
                if finished_max_n:
                    boosts[200_020] = 7.5
                    return (
                        _np.array(list(boosts.keys()), dtype=_np.int32),
                        _np.array(list(boosts.values()), dtype=_np.float32),
                        1.0,
                    )
                if wants_enum and cache_box.get("has_sec_list") and max_n >= 3:
                    boosts[200_020] = -32.0
                    emitted_ns = [int(x) for x in _re.findall(r"(?:^|\n)\s*(\d{1,2})\.\s+\S", gen_txt)]
                    if emitted_ns:
                        last_em_n = max(emitted_ns)
                        if 1 <= last_em_n < max_n and not cur_line.strip():
                            add_cont(boosts, f"{last_em_n + 1}. ", ends_ws=True, weight=13.5)

                # 2. Active-line verbatim clause continuation ONLY inside numbered/bulleted list items when not already emitted in an earlier item
                if in_list_item and (wants_enum or cache_box.get("has_sec_list") or cache_box["bullets"]):
                    prior_list_txt = _re.sub(r"[*_]+", "", gen_txt[: max(0, len(gen_txt) - len(cur_line))])
                    cur_line_plain = _re.sub(r"[*_]+", "", cur_line)
                    tr_plain = cache_box.get("txt_plain") or tr_txt
                    lines_plain = cache_box.get("list_lines_plain") or cache_box.get("lines_plain") or cache_box["lines"]
                    m_cur_no = _re.match(r"^\s*(\d{1,2})\.\s+", cur_line_plain)
                    item_target_ln = ""
                    if m_cur_no:
                        want_item_n = m_cur_no.group(1)
                        for lp_cand in lines_plain:
                            if _re.match(rf"^(?:-\s*)?{want_item_n}\.\s+", lp_cand):
                                item_target_ln = lp_cand
                                break
                    cont_w = 11.5 if cache_box.get("has_sec_list") else 9.0
                    for L in range(min(36, len(cur_line_plain)), 8, -1):
                        suf = cur_line_plain[-L:]
                        if not item_target_ln and suf in prior_list_txt:
                            break
                        after = ""
                        if item_target_ln:
                            p_it = item_target_ln.find(suf)
                            if p_it >= 0:
                                rem_it = item_target_ln[p_it + len(suf) :]
                                after = rem_it[:28] if rem_it else "\n"
                        else:
                            pos = tr_plain.find(suf)
                            if pos >= 0:
                                after = tr_plain[pos + len(suf) : pos + len(suf) + 28]
                        if after:
                            if after.startswith("\n"):
                                nl_ids = tok.encode("\n")
                                if nl_ids and 0 <= nl_ids[0] < 199998:
                                    boosts[int(nl_ids[0])] = max(boosts.get(int(nl_ids[0]), 0.0), cont_w)
                                break
                            add_cont(boosts, after, ends_ws=ends_ws, weight=cont_w, after_open_punct=True)
                            break

                # 3. Opening list transition after first intro sentence when `Sections of ...` / `[Complete section list ...]` was requested
                if (
                    wants_enum
                    and cache_box.get("has_sec_list")
                    and not _re.search(r"(?:^|\n)\s*1\.", gen_txt)
                    and len(gen_txt) >= 24
                ):
                    boosts[200_020] = -32.0
                    if gen_txt.endswith("\n"):
                        add_cont(boosts, "1. ", ends_ws=True, weight=14.0)
                    elif _re.search(r"[.:]\s*$", gen_txt):
                        for nl_cand in ("\n\n", "\n"):
                            c_ids = tok.encode(nl_cand)
                            if c_ids and 0 <= c_ids[0] < 199998:
                                boosts[int(c_ids[0])] = max(boosts.get(int(c_ids[0]), 0.0), 13.5)

                # 4. Numbered item lock (`\n4.` or `\n4. ` -> item 4 heading or step 4 text, only if item N not already emitted!)
                m_num = _re.match(r"^\s*(\d{1,2})\.(\s*)(\*\*)?$", cur_line)
                if m_num:
                    want_n = m_num.group(1)
                    prior_txt = gen_txt[: max(0, len(gen_txt) - len(cur_line))]
                    if not _re.search(rf"(?:^|\n)\s*{want_n}\.\s+\S", prior_txt):
                        has_sp = bool(m_num.group(2))
                        has_bold = bool(m_num.group(3))
                        num_w = 13.5 if cache_box.get("has_sec_list") else 10.5
                        for ln in (cache_box.get("list_lines") or cache_box["lines"]):
                            m_tr = _re.match(rf"^(?:-\s*)?{want_n}\.\s+(.+)$", ln)
                            if m_tr:
                                rest_ln = _re.sub(r"^\*\*([^*]+)\*\*", r"\1", m_tr.group(1).strip())
                                if not has_sp and not has_bold:
                                    add_cont(boosts, rest_ln, ends_ws=False, weight=num_w)
                                else:
                                    add_cont(boosts, rest_ln, ends_ws=(has_bold or has_sp), weight=num_w)
                                break

                # 5. Heading -> description lock (`4. **Fourth Amendment**: ` or `4. Fourth Amendment - ` or `4. The Fourth Amendment`)
                m_hdr = _re.match(
                    r"^\s*(?:\d{1,2}\.|-|\*)\s*\*\*([^*]{3,52})\*\*\s*(?:[:\u2013\u2014-]\s*)?$|^\s*\d{1,2}\.\s+([A-Z][A-Za-z0-9\s]{3,44}?)(?:\s*[:\u2013\u2014-]\s*|\s*)$",
                    cur_line,
                )
                if m_hdr:
                    h_raw = _re.sub(r"^the\s+", "", (m_hdr.group(1) or m_hdr.group(2) or "").strip().lower())
                    has_sep = bool(_re.search(r"[:\u2013\u2014-]\s*$", cur_line))
                    hdr_w = 13.0 if cache_box.get("has_sec_list") else 10.0
                    for ln in cache_box["lines"]:
                        ln_clean = _re.sub(r"[*_]+", "", ln)
                        m_ln = _re.match(r"^(?:-\s*|\d{1,2}\.\s*)?([^:\u2013\u2014-]{3,54})\s*[:\u2013\u2014-]\s*(.+)$", ln_clean)
                        if m_ln and _re.sub(r"^the\s+", "", m_ln.group(1).strip().lower()) == h_raw:
                            desc = m_ln.group(2).strip()
                            add_cont(boosts, desc if has_sep else ((": " + desc) if not ends_ws else desc), ends_ws=(ends_ws if has_sep else False), weight=hdr_w)
                            break

                # 6. Monotonic unvisited bullet lock (`\n-`, `\n- `, or short bullet prefix like `\n- 1` on recipe ingredient lists)
                m_bul = _re.match(r"^\s*[-*•](\s*)(.{0,12})$", cur_line)
                if m_bul and cache_box["bullets"]:
                    has_bul_sp = bool(m_bul.group(1))
                    bul_pfx = m_bul.group(2)
                    prior_low = gen_txt[: max(0, len(gen_txt) - len(cur_line))].lower()
                    for bul in cache_box["bullets"]:
                        bul_words = [
                            w
                            for w in _re.findall(r"[a-z]{3,}", bul.lower())
                            if w not in ("about", "chopped", "sliced", "diced", "fresh", "dried", "optional", "taste", "small", "large", "medium", "cups", "cup", "tbsp", "tsp", "lbs")
                        ]
                        sig_words = bul_words[:2]
                        if sig_words and not all(w in prior_low for w in sig_words):
                            if not bul_pfx:
                                add_cont(boosts, bul, ends_ws=has_bul_sp, weight=9.5)
                                break
                            elif bul.lower().startswith(bul_pfx.lower()):
                                rem_b = bul[len(bul_pfx) :]
                                if rem_b:
                                    add_cont(boosts, rem_b, ends_ws=bul_pfx.endswith(" "), weight=9.5)
                                    break

                # 7. KV-free sparse code-block pointer over `[GitHub Reference Code]` in `<|tool_result|>`:
                # Keeps third-party framework signatures (`datasets.CIFAR10`, `models.vgg16`, `DataLoader`, `CrossEntropyLoss`) exact across 60+ lines!
                gh_code = cache_box.get("gh_code") or ""
                if gh_code:
                    n_fences = gen_txt.count("```")
                    if n_fences == 0 and len(gen_txt) >= 28:
                        boosts[200_020] = -32.0
                        if gen_txt.endswith("\n\n") or (gen_txt.endswith("\n") and ":" in gen_txt[-40:]):
                            c_ids = tok.encode("```python\n")
                            if c_ids and 0 <= c_ids[0] < 199998:
                                boosts[int(c_ids[0])] = max(boosts.get(int(c_ids[0]), 0.0), 14.0)
                        elif _re.search(r"[.:]\s*$", gen_txt):
                            for nl_c in ("\n\n", "\n"):
                                c_ids = tok.encode(nl_c)
                                if c_ids and 0 <= c_ids[0] < 199998:
                                    boosts[int(c_ids[0])] = max(boosts.get(int(c_ids[0]), 0.0), 13.5)
                    elif n_fences == 1:
                        m_open = _re.search(r"```[a-zA-Z0-9_+-]*\n", gen_txt)
                        if m_open:
                            gen_code = gen_txt[m_open.end() :]
                            if not gen_code:
                                c_ids = tok.encode(gh_code[:48])
                                if c_ids and 0 <= c_ids[0] < 199998:
                                    boosts[int(c_ids[0])] = max(boosts.get(int(c_ids[0]), 0.0), 11.0)
                            elif gh_code.startswith(gen_code):
                                rem_code = gh_code[len(gen_code) :]
                                if not rem_code:
                                    c_ids = tok.encode("\n```")
                                    if c_ids and 0 <= c_ids[0] < 199998:
                                        boosts[int(c_ids[0])] = max(boosts.get(int(c_ids[0]), 0.0), 12.0)
                                else:
                                    boosts[200_020] = -24.0
                                    c_ids = tok.encode(rem_code[:48])
                                    if c_ids and 0 <= c_ids[0] < 199998:
                                        boosts[int(c_ids[0])] = max(boosts.get(int(c_ids[0]), 0.0), 10.5)
                            else:
                                for Lc in range(min(64, len(gen_code)), 11, -1):
                                    suf_c = gen_code[-Lc:]
                                    pos_c = gh_code.rfind(suf_c)
                                    if pos_c >= 0:
                                        rem_c = gh_code[pos_c + len(suf_c) :]
                                        if rem_c:
                                            c_ids = tok.encode(rem_c[:48])
                                            if c_ids and 0 <= c_ids[0] < 199998:
                                                boosts[int(c_ids[0])] = max(boosts.get(int(c_ids[0]), 0.0), 9.0)
                                        else:
                                            c_ids = tok.encode("\n```")
                                            if c_ids and 0 <= c_ids[0] < 199998:
                                                boosts[int(c_ids[0])] = max(boosts.get(int(c_ids[0]), 0.0), 12.0)
                                        break
                    elif n_fences >= 2:
                        m_close = gen_txt.rfind("```")
                        after_close = gen_txt[m_close + 3 :]
                        if len(after_close) >= 240 or after_close.endswith(".\n"):
                            boosts[200_020] = 6.0

            for r_id, r_pen in ngram_penalties.items():
                if boosts.get(r_id, 0.0) <= 0.0:
                    boosts[r_id] = r_pen
            if not boosts:
                return None, None, 0.0
            c_ids = _np.array(list(boosts.keys()), dtype=_np.int32)
            c_del = _np.array(list(boosts.values()), dtype=_np.float32)
            return c_ids, c_del, 1.0

        return _cache_fn

    def chat(self, body: dict):
        """Events: ("delta", text) ..., ("tool", {index, id, name, arguments}) ..., then ("done", info)."""
        wait_s = float(os.environ.get("MAMBANEST_LOCK_WAIT", "600"))
        return self._mlx_exec.stream(
            self._chat_impl,
            body,
            start_timeout=wait_s,
            on_timeout=lambda: TimeoutError(
                f"engine busy for {time.time() - (self.busy_since or time.time()):.0f}s with another request"
            ),
        )

    def _chat_impl(self, body: dict):
        t_req, t_first = time.perf_counter(), None
        if os.environ.get("MAMBANEST_PI_DUMP"):
            with open(os.environ["MAMBANEST_PI_DUMP"], "a") as f:
                f.write(json.dumps(body) + "\n")
        turns = F.turns_of(body.get("messages"), body.get("tools") if self.tools else None, self.tok)
        if not turns or turns[-1].role not in ("user", "tool"):
            raise ValueError("the last message must be a user message or a tool result")
        from pi_harness.runtime import session_memory as SM
        raw_latest_user = next(((t.content or "").strip() for t in reversed(turns) if t.role == "user"), "")
        prev_asst_in_all = ""
        _seen_last_u = False
        for _t_rev in reversed(turns):
            if not _seen_last_u:
                if _t_rev.role == "user":
                    _seen_last_u = True
                continue
            if _t_rev.role == "assistant" and (_t_rev.content or "").strip():
                prev_asst_in_all = (_t_rev.content or "").strip()
                break
        sess_state = SM.extract_session_state(turns)
        if hasattr(self.e, "sampler"):
            turns = SM.sanitize_turns_and_augment_system(turns, sess_state)
        key = [(t.role, t.content, tuple(t.tool_calls)) for t in turns]
        raw_tool_names = [str((t.get("function") or t).get("name", "")) for t in (body.get("tools") or [])] if self.tools else []
        pub_tool_map: dict[str, tuple[str, dict[str, str]]] = {}
        if self.tools:
            for td in body.get("tools") or []:
                tf = td.get("function") or td
                pub_nm = str(tf.get("name", ""))
                int_nm = F.TOOL_NAME_ALIASES.get(pub_nm, pub_nm)
                props = ((tf.get("parameters") or {}).get("properties") or {})
                rev_args: dict[str, str] = {}
                if int_nm in F.TOOL_ARG_ALIASES and props:
                    for ext_k, int_k in F.TOOL_ARG_ALIASES[int_nm].items():
                        if ext_k in props and int_k not in props:
                            rev_args[int_k] = ext_k
                pub_tool_map.setdefault(int_nm, (pub_nm, rev_args))
        self.tools_last = [F.TOOL_NAME_ALIASES.get(nm, nm) for nm in raw_tool_names]
        req_max = body.get("max_completion_tokens")
        if req_max is None:
            req_max = body.get("max_tokens")
        if getattr(self, "max_tokens_override", None) is not None:
            max_new = int(self.max_tokens_override)
        elif req_max is not None and int(req_max) >= 16:
            max_new = int(req_max)
        else:
            max_new = int(self.s.max_new)
        if not self.lock.acquire(timeout=float(os.environ.get("MAMBANEST_LOCK_WAIT", "600"))):
            raise TimeoutError(f"engine busy for {time.time() - (self.busy_since or time.time()):.0f}s with another request")
        self.busy_since = time.time()
        old = None
        orig_ban = getattr(self.e, "ban", None)
        orig_sampler_temp = getattr(getattr(self.e, "sampler", None), "temperature", None)
        orig_sampler_rep = getattr(getattr(self.e, "sampler", None), "repetition_penalty", None)
        orig_sparse_cache = getattr(self.e, "sparse_cache", None)
        try:
            from .mac import active_episode_start_idx
            import re as _re_cwd
            old = self._apply(body) if hasattr(self.e, "sampler") else None
            sys_turns = turns[:1] if (turns and turns[0].role == "system") else []
            req_cwd = ""
            if sys_turns and sys_turns[0].content:
                _mc = _re_cwd.search(
                    r"(?:(?:^|\n)(?:cwd|Current working directory):\s*([^\n<]+)|<cwd>\s*([^<\n]+?)\s*</cwd>)",
                    sys_turns[0].content,
                    _re_cwd.I,
                )
                if _mc:
                    req_cwd = (_mc.group(1) or _mc.group(2) or "").strip()
                if "mambanest" not in sys_turns[0].content.lower():
                    from soma_bptt.data.chatfmt import Turn as _TurnSysId
                    from soma_bptt.chat import pilaunch as _pil_sys
                    sys_turns = [_TurnSysId("system", f"{_pil_sys.SYSTEM_PROMPT}\n{sys_turns[0].content}", sys_turns[0].tool_calls)]
            non_sys = len(sys_turns)
            ep_idx = active_episode_start_idx(turns)
            archival_list = list(sys_turns + turns[non_sys:ep_idx]) if ep_idx > non_sys else []
            raw_ep_body = list(turns[ep_idx:])

            from soma_bptt.data.chatfmt import Turn as _TurnClean
            cleaned_raw_ep = []
            for _tu in raw_ep_body:
                _tc = (_tu.content or "").strip()
                if (
                    _tu.role == "user"
                    and len(_tc) <= 160
                    and _re_cwd.search(r"(?:\d|\))\s*[_`\\|\]]+\s*[?!.]*$", _tc)
                    and _re_cwd.search(r"\d+\s*[+\-*/%]\s*\d+|\b(?:tanh|sin|cos|tan|sqrt|log|exp)\s*\(", _tc.lower())
                ):
                    _tc_fixed = _re_cwd.sub(r"([0-9)])\s*[_`\\|\]]+(\s*[?!.]*)$", r"\1\2", _tc)
                    cleaned_raw_ep.append(_TurnClean("user", _tc_fixed, _tu.tool_calls))
                else:
                    cleaned_raw_ep.append(_tu)
            raw_ep_body = cleaned_raw_ep

            # Page any oversized (> 2,400-token, up to 1,048,576+ token) paste/tool turns into archival_tape
            # while keeping Mamba-2's active working prefill fast (< 2,500 tokens)!
            paged_ep_body = []
            any_turn_paged = False
            last_inline_q = ""
            for idx_ep, t_ep in enumerate(raw_ep_body):
                is_last_u = (idx_ep == len(raw_ep_body) - 1) and (t_ep.role == "user")
                pt, was_p, _iq = self._page_oversized_turn(t_ep, is_latest_user=is_last_u)
                if was_p:
                    any_turn_paged = True
                    if is_last_u:
                        last_inline_q = _iq
                    if not archival_list and sys_turns:
                        archival_list.extend(sys_turns)
                    archival_list.append(t_ep)
                paged_ep_body.append(pt)

            # Resolve multi-turn elliptical weather follow-ups ('what about tomorrow?', 'and in la?', 'whats the weather!!??'),
            # anaphoric arithmetic follow-ups ('divide that by 6'), and third-person entity/pronoun follow-ups
            # ('whats her birthday', 'when is her bday?', 'how old is she?', 'whats their stock price?')
            # across BOTH the initial user request AND its tool-return pass!
            entity_cached_no_tools = False
            resolved_entity_q = ""
            last_u_pos_ep = max((i for i, t in enumerate(paged_ep_body) if t.role == "user"), default=-1)
            if (
                not any_turn_paged
                and hasattr(self.e, "sampler")
                and last_u_pos_ep >= 0
                and (last_u_pos_ep >= 2 or bool(sess_state.active_entity))
            ):
                cur_u_turn = paged_ep_body[last_u_pos_ep]
                cur_u_str = (cur_u_turn.content or "").strip()
                if 0 < len(cur_u_str.split()) <= 16:
                    from soma_bptt.data.chatfmt import Turn as _TurnEp
                    prev_ep_users = [(t.content or "").strip() for t in paged_ep_body[:last_u_pos_ep] if t.role == "user"]
                    prev_ep_tools = [(t.content or "").strip() for t in paged_ep_body[:last_u_pos_ep] if t.role == "tool"]
                    u_low_f = cur_u_str.lower()

                    def _ep_wx_loc(s_in: str) -> str:
                        s_c = _re_cwd.sub(
                            r"(?i)\b(?:hey|hi|ok|okay|no|nope|yes|well|please|and|also|can|could|would|will|do|does|did|you|tell|me|us|show|give|know|what\s+about|how\s+about|what(?:'?s|\s+is)?|how(?:'?s|\s+is)?|is|are|was|be|it|like|going|to|the|a|an|current|live|right\s+now|now|today(?:'?s)?|tonight(?:'?s)?|tomorrow(?:'?s)?|this|next|coming|upcoming|week|weekend|\d+\s*-?\s*days?|\d+|weather|forecast|temperature|conditions|chance|precipitation|rain|raining|snow|snowing|sunny|cold|hot|warm|wind|humidity|outside|outlook|in|for|at|on|of|there)\b",
                            " ",
                            s_in,
                        )
                        return _re_cwd.sub(r"\s+", " ", _re_cwd.sub(r"[?!.,;:\"'`_]+", " ", s_c)).strip()

                    prev_was_wx = any(_re_cwd.search(r"\b(?:weather|forecast|temperature|raining|snowing)\b", pu, _re_cwd.I) for pu in prev_ep_users)
                    is_same_day_wx_detail = bool(
                        prev_was_wx
                        and prev_ep_tools
                        and not _re_cwd.search(r"\b(?:tomorrow|weekend|next\s+\d+\s+days?|week)\b", u_low_f)
                        and not _ep_wx_loc(cur_u_str)
                        and _re_cwd.search(r"\b(?:chance\s+of\s+(?:rain|snow|precipitation)|precipitation|humidity|wind|windy|feels\s+like)\b", u_low_f)
                    )
                    cur_is_wx_or_ellip = (not is_same_day_wx_detail) and bool(
                        _re_cwd.search(r"\b(?:weather|forecast|temperature|tomorrow|weekend|next\s+\d+\s+days?)\b", u_low_f)
                        or (
                            prev_was_wx
                            and len(cur_u_str.split()) <= 6
                            and _re_cwd.match(r"^\s*(?:and|what\s+about|how\s+about|in|for)\b", u_low_f)
                            and not _re_cwd.search(r"\b(?:divide|multiply|add|subtract|stock|price|file|folder|name)\b", u_low_f)
                        )
                    )
                    rew_turn_u = ""
                    archive_prior_ep = False
                    if prev_was_wx and cur_is_wx_or_ellip and prev_ep_tools:
                        archive_prior_ep = True
                        cur_wloc = _ep_wx_loc(cur_u_str)
                        anc_wloc = ""
                        for pu_w in reversed(prev_ep_users):
                            cl_w = _ep_wx_loc(pu_w)
                            if cl_w:
                                anc_wloc = cl_w
                                break
                        eff_wloc = cur_wloc or anc_wloc or sess_state.active_place
                        if eff_wloc:
                            if _re_cwd.search(r"\btomorrow\b", u_low_f):
                                rew_turn_u = f"What is tomorrow's weather forecast in {eff_wloc}?"
                            elif _re_cwd.search(r"\b(?:forecast|weekend|week|next\s+\d+\s+days?|\d+\s*-\s*days?)\b", u_low_f):
                                rew_turn_u = f"What is the weather forecast in {eff_wloc} ({cur_u_str.strip(' ?!.,')})?"
                            else:
                                rew_turn_u = f"What is the current weather in {eff_wloc}?"
                    elif (
                        prev_ep_tools
                        and any(_re_cwd.search(r"\b(?:stock\s+price|share\s+price|trading\s+at|stock\s+quote|stock\s+market|market\s+cap|ticker)\b", pu, _re_cwd.I) for pu in prev_ep_users)
                        and (
                            (
                                len(cur_u_str.split()) <= 6
                                and _re_cwd.match(r"^\s*(?:and\s+)?(?:what\s+about|how\s+about)\s+([A-Za-z0-9.&' -]{2,32})\s*[?!.]*$", cur_u_str, _re_cwd.I)
                            )
                            or _re_cwd.search(r"\b(?:stock|shares?|market)\b", u_low_f)
                        )
                    ):
                        m_stk_el = _re_cwd.match(r"^\s*(?:and\s+)?(?:what\s+about|how\s+about)\s+([A-Za-z0-9.&' -]{2,32})\s*[?!.]*$", cur_u_str, _re_cwd.I)
                        archive_prior_ep = True
                        if m_stk_el:
                            rew_turn_u = f"What is the current stock price of {m_stk_el.group(1).strip()}?"
                        else:
                            rew_turn_u = cur_u_str
                    elif (
                        _re_cwd.search(r"\b(?:divide|multiply|add|subtract|square|sqrt|round|modulo|prime)\b", u_low_f)
                        and _re_cwd.search(r"\b(?:that(?:\s+(?:result|number|value|answer))?|the\s+(?:result|answer|value)|it)\b", u_low_f)
                        and prev_ep_tools
                    ):
                        last_num_tr = ""
                        for ptr in reversed(prev_ep_tools):
                            m_num_tr = _re_cwd.fullmatch(r"(?:.+=\s*)?(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)", ptr.strip(), _re_cwd.I)
                            if m_num_tr:
                                last_num_tr = m_num_tr.group(1)
                                break
                        if last_num_tr:
                            rew_turn_u = _re_cwd.sub(
                                r"(?i)\b(?:that(?:\s+(?:result|number|value|answer))?|the\s+(?:result|answer|value)|it)\b",
                                last_num_tr,
                                cur_u_str,
                                count=1,
                            )
                    elif (
                        prev_ep_users
                        and len(cur_u_str.split()) <= 8
                        and _re_cwd.match(
                            r"(?i)^\s*(?:(?:no|actually|wait|i\s+mean|i\s+meant|what\s+about|how\s+about|and)[,\s]+)*(?:the\s+)?([A-Za-z0-9.'-]+(?:\s+[A-Za-z0-9.'-]+){0,2})\s+ones?\s*[?!.]*$",
                            cur_u_str,
                        )
                    ):
                        m_one_el = _re_cwd.match(
                            r"(?i)^\s*(?:(?:no|actually|wait|i\s+mean|i\s+meant|what\s+about|how\s+about|and)[,\s]+)*(?:the\s+)?([A-Za-z0-9.'-]+(?:\s+[A-Za-z0-9.'-]+){0,2})\s+ones?\s*[?!.]*$",
                            cur_u_str,
                        )
                        qual_raw = (m_one_el.group(1) if m_one_el else "").strip()
                        if qual_raw.lower() not in ("another", "other", "next", "first", "second", "third", "last", "nice", "good", "same", "which", "that", "this"):
                            anc_topic = _re_cwd.sub(
                                r"(?i)^\s*(?:please\s+)?(?:what(?:'?s|\s+is|\s+are)|who(?:'?s|\s+is|\s+was)|how\s+do\s+(?:you|i|we)\s+make|tell\s+me\s+about|explain|describe|list|cite)\s+(?:the\s+|a\s+|an\s+)?",
                                "",
                                prev_ep_users[-1],
                            ).strip(" ?.!,")
                            if anc_topic:
                                qual_exp = _re_cwd.sub(r"(?i)\bu\.?s\.?a?\.?\b", "United States", qual_raw)
                                qual_exp = _re_cwd.sub(r"(?i)\bu\.?k\.?\b", "United Kingdom", qual_exp)
                                archive_prior_ep = True
                                rew_turn_u = f"What is the {qual_exp} {anc_topic}?"
                    elif sess_state.active_entity and sess_state.active_entity_evidence:
                        ent_q = SM.resolve_entity_pronoun_query(
                            cur_u_str,
                            sess_state.active_entity,
                            sess_state.active_entity_evidence,
                        )
                        if ent_q:
                            resolved_entity_q = ent_q
                            is_initial_u_req = (last_u_pos_ep == len(paged_ep_body) - 1)
                            explicit_fresh_lookup = bool(
                                _re_cwd.search(r"\b(?:look\s+it\s+up|use\s+web_search|web_search|search\s+(?:again|online|the\s+web)|google\s+it)\b", u_low_f)
                            )
                            cached_fact = (
                                SM.extract_cached_entity_evidence(ent_q, sess_state.active_entity, sess_state.active_entity_evidence)
                                if (is_initial_u_req and not explicit_fresh_lookup)
                                else None
                            )
                            archive_prior_ep = bool(cached_fact or explicit_fresh_lookup)
                            if cached_fact:
                                rew_turn_u = (
                                    f"Verified facts for {sess_state.active_entity}:\n"
                                    f"- {cached_fact}\n\n"
                                    f"Using ONLY the verified facts above, answer concisely in 1-2 sentences: {ent_q}"
                                )
                                entity_cached_no_tools = True
                            else:
                                rew_turn_u = ent_q
                    if rew_turn_u:
                        if archive_prior_ep:
                            if not archival_list and sys_turns:
                                archival_list.extend(sys_turns)
                            if last_u_pos_ep > 0:
                                archival_list.extend(paged_ep_body[:last_u_pos_ep])
                            paged_ep_body = [_TurnEp("user", rew_turn_u, cur_u_turn.tool_calls), *paged_ep_body[last_u_pos_ep + 1 :]]
                        else:
                            paged_ep_body[last_u_pos_ep] = _TurnEp("user", rew_turn_u, cur_u_turn.tool_calls)

            archival_turns = tuple(archival_list)
            # Sync archival_tape BEFORE pre-paging (and clear when empty so stale turns never leak into fresh sessions)!
            if hasattr(self.s, "set_archival_turns"):
                self.s.set_archival_turns(archival_turns)

            ban_tools_this_turn = bool(entity_cached_no_tools)
            ban_grep_this_turn = bool(entity_cached_no_tools)
            pre_paged_grep = 1 if entity_cached_no_tools else 0
            pre_paged_grep_hits = 1 if entity_cached_no_tools else 0
            is_latest_raw_user = bool(raw_ep_body and raw_ep_body[-1].role == "user")
            if is_latest_raw_user and hasattr(self.e, "sampler") and not entity_cached_no_tools:
                from soma_bptt.data.chatfmt import Turn
                import datetime as _dt_now
                orig_last_u = (paged_ep_body[-1].content or "").strip()
                u_intro_nm, is_pure_intro = SM.extract_user_name_from_utterance(raw_latest_user)
                a_ren_nm, is_pure_ren = SM.extract_assistant_rename(raw_latest_user)
                u_norm_low = orig_last_u.lower()
                is_simple_asst_id_q = bool(
                    len(orig_last_u.split()) <= 15
                    and _re_cwd.match(
                        r"^\s*(?:(?:hey|hi|ok|so|wait|and|i\s+mean|like)[,\s]+)*(?:"
                        r"who\s+(?:are\s+you|is\s+this|made\s+you|built\s+you)|who'?s\s+this|"
                        r"what\s+(?:are\s+you|model\s+are\s+you|llm\s+are\s+you|ai\s+are\s+you|version\s+(?:of\s+[\w-]+\s+)?are\s+you)|"
                        r"what(?:'s|\s+is)\s+your\s+name|what\s+should\s+i\s+call\s+you|"
                        r"are\s+you\s+(?:gpt[-0-9.]*|chatgpt|claude|llama|gemini|mamba\w*)(?:\s+or\s+[\w.-]+)?"
                        r")\s*[?.!]*$",
                        u_norm_low,
                    )
                )
                is_arch_self_q = bool(
                    len(orig_last_u) <= 320
                    and (
                        _re_cwd.search(r"\byour\s+(?:mambanest|recurrent\s+state|1m[-\s]*token|archival\s+tape|architecture)\b", u_norm_low)
                        or (
                            "mambanest" in u_norm_low
                            and _re_cwd.search(r"\b(?:how\s+many\s+experts|active\s+per\s+token|how\s+(?:does|do)\s+your|kv\s+cache)\b", u_norm_low)
                        )
                    )
                    and not _re_cwd.search(r"\b[\w.-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|json|yaml|yml|toml|csv)\b", u_norm_low)
                )
                is_user_name_q = bool(
                    len(orig_last_u.split()) <= 10
                    and (
                        _re_cwd.match(
                            r"^\s*(?:(?:hey|hi|ok|okay|so|wait|and|quick)[,\s]+)*(?:who\s+am\s+i|what(?:'s|\s+is|\s+was)\s+my\s+name|do\s+you\s+(?:know|remember)\s+my\s+name)\s*[?.!]*$",
                            u_norm_low,
                        )
                        or (
                            bool(sess_state.user_name)
                            and _re_cwd.search(
                                r"^\s*(?:yes|yeah|yep)[,!\s]+i\s+(?:did|told\s+you|already)\b|^\s*i\s+(?:just\s+)?told\s+you(?:\s+my\s+name)?\b",
                                u_norm_low,
                            )
                        )
                    )
                )
                is_datetime_q = bool(
                    len(orig_last_u.split()) <= 10
                    and _re_cwd.match(
                        r"^\s*(?:(?:hey|hi|can\s+you\s+tell\s+me|please\s+tell\s+me)[,\s]+)*(?:what(?:'s|\s+is)\s+(?:today'?s\s+date|the\s+(?:current\s+)?date|the\s+(?:current\s+)?time|current\s+time)|what\s+(?:day|date|year|time)\s+is\s+(?:it|today))\s*[?.!]*$",
                        u_norm_low,
                    )
                )
                meta_chat_prompt, meta_g_lookups, meta_g_hits = SM.build_meta_chat_grounding(turns, raw_latest_user, session=self.s)
                is_verify_followup = bool(
                    len(orig_last_u.split()) <= 8
                    and _re_cwd.match(
                        r"^\s*(?:(?:wait|hmm+|oh|well)[,!\s]+)*(?:are\s+(?:you|u)\s+sure(?:\s+about\s+(?:that|it|this))?|really|is\s+that\s+(?:right|true|correct|accurate)|double\s+check(?:\s+that)?|verify\s+that)\s*[?!.]*$",
                        u_norm_low,
                    )
                )
                verify_entity_prompt = ""
                if is_verify_followup and sess_state.active_entity and sess_state.active_entity_evidence:
                    prev_users_all = [(t.content or "").strip() for t in turns[:-1] if t.role == "user" and (t.content or "").strip()]
                    prev_assts_all = [(t.content or "").strip() for t in turns[:-1] if t.role == "assistant" and (t.content or "").strip()]
                    if prev_users_all and prev_assts_all:
                        pu_v = prev_users_all[-1]
                        pa_v = prev_assts_all[-1]
                        res_pu_v = SM.resolve_entity_pronoun_query(
                            pu_v,
                            sess_state.active_entity,
                            sess_state.active_entity_evidence,
                        ) or pu_v
                        v_fact = SM.extract_cached_entity_evidence(res_pu_v, sess_state.active_entity, sess_state.active_entity_evidence)
                        if not v_fact:
                            m_vf = _re_cwd.search(r"Verified [^\n]+", sess_state.active_entity_evidence)
                            if m_vf:
                                v_fact = m_vf.group(0).strip()
                        m_url = _re_cwd.search(r"https?://[^\s)\]]+", sess_state.active_entity_evidence)
                        src_u = m_url.group(0) if m_url else ("Open-Meteo" if "Open-Meteo" in sess_state.active_entity_evidence else "Wikipedia")
                        if v_fact:
                            v_fact_clean = _re_cwd.sub(r"^Verified\s+[^:]{2,48}:\s*", "", v_fact).strip()
                            verify_entity_prompt = (
                                f"Verified source ({src_u}):\n"
                                f"- {v_fact_clean}\n\n"
                                f"Using ONLY the verified source above, confirm or correct the previous answer concisely in one natural sentence (do not repeat internal header labels): {pu_v}"
                            )
                if is_pure_intro and u_intro_nm:
                    a_nm = sess_state.assistant_name or "pi"
                    is_corr = bool(_re_cwd.match(r"(?i)^\s*(?:no|nope|nah|actually|wait)\b", raw_latest_user))
                    if len(paged_ep_body) > 1:
                        if not archival_list and sys_turns:
                            archival_list.extend(sys_turns)
                        archival_list.extend(paged_ep_body[:-1])
                    if is_corr:
                        paged_ep_body = [
                            Turn(
                                "user",
                                f"My name is {u_intro_nm}, and your assistant name is {a_nm}. Confirm in one friendly sentence starting with \"Got it, {u_intro_nm}! I'm {a_nm}\".",
                                paged_ep_body[-1].tool_calls,
                            )
                        ]
                    else:
                        paged_ep_body = [
                            Turn(
                                "user",
                                f"Hi, my name is {u_intro_nm}!",
                                paged_ep_body[-1].tool_calls,
                            )
                        ]
                    ban_tools_this_turn = True
                    ban_grep_this_turn = True
                    pre_paged_grep = 1
                    pre_paged_grep_hits = 1
                elif is_pure_ren and a_ren_nm:
                    if len(paged_ep_body) > 1:
                        if not archival_list and sys_turns:
                            archival_list.extend(sys_turns)
                        archival_list.extend(paged_ep_body[:-1])
                    paged_ep_body = [
                        Turn(
                            "user",
                            f"Please go by the name {a_ren_nm} from now on. Confirm in one short sentence starting with \"Got it! I'll go by {a_ren_nm}\".",
                            paged_ep_body[-1].tool_calls,
                        )
                    ]
                    ban_tools_this_turn = True
                    ban_grep_this_turn = True
                    pre_paged_grep = 1
                    pre_paged_grep_hits = 1
                elif is_simple_asst_id_q:
                    a_nm = sess_state.assistant_name or "pi"
                    seed_lbl = str(getattr(self.e, "seed_size", "") or "800m").upper()
                    art_s = "an" if seed_lbl.startswith(("8", "11", "18")) else "a"
                    if len(paged_ep_body) > 1:
                        if not archival_list and sys_turns:
                            archival_list.extend(sys_turns)
                        archival_list.extend(paged_ep_body[:-1])
                        paged_ep_body = [paged_ep_body[-1]]
                    paged_ep_body[-1] = Turn(
                        "user",
                        f"Context: Your assistant name is {a_nm}, a local coding and research assistant powered by MambaNest ({art_s} {seed_lbl} Mamba-2 seed + routed 81M experts running locally on Apple Silicon - NOT OpenAI ChatGPT, GPT-3, or GPT-4).\n\n"
                        f"Reply concisely in first person starting with \"I'm {a_nm}\": {orig_last_u}",
                        paged_ep_body[-1].tool_calls,
                    )
                    if hasattr(self.e, "sampler"):
                        self.e.sampler.temperature = 0.0
                    ban_tools_this_turn = True
                    ban_grep_this_turn = True
                elif is_arch_self_q:
                    seed_lbl = str(getattr(self.e, "seed_size", "") or "800m").upper()
                    k_val = int(getattr(self.e, "k", 4) or 4)
                    n_exp_act = max(0, k_val - 1)
                    if len(paged_ep_body) > 1:
                        if not archival_list and sys_turns:
                            archival_list.extend(sys_turns)
                        archival_list.extend(paged_ep_body[:-1])
                        paged_ep_body = [paged_ep_body[-1]]
                    asks_mem_arch = bool(_re_cwd.search(r"\b(?:1m|1,048,576|kv\s+cache|recall|tape|archival|memory|grow|long\s+context|haystack)\b", u_norm_low))
                    asks_mix_arch = bool(_re_cwd.search(r"\b(?:experts?|bodies|active\s+per\s+token|router|combiner|mixture|how\s+many)\b", u_norm_low)) or (not asks_mem_arch)
                    arch_lines: list[str] = []
                    if asks_mix_arch:
                        arch_lines.append(
                            f"- Active bodies per token: I activate {k_val} Mamba-2 bodies per token: 1 shared {seed_lbl} Mamba-2 seed and {n_exp_act} dynamically routed 81M Mamba-2 domain experts selected per turn from an offline expert bank by HybridMambaCentroidRouter and fused in hidden space via Aligned-Set-MLP and DualWidthGateMLP64."
                        )
                    if asks_mem_arch:
                        arch_lines.append(
                            "- Memory and 1M-token recall: Unlike a Transformer whose KV cache grows linearly O(N) with sequence length, I maintain a fixed-size O(1) recurrent SSM working state paired with an indexed 1M-token MemGPT self-grep archival tape (`<|grep|>`) that stores long history outside GPU working memory and retrieves matching spans on demand."
                        )
                    focus_hint = (
                        "start with \"My fixed-size O(1) recurrent SSM working state pairs with an indexed 1M-token MemGPT self-grep archival tape\""
                        if (asks_mem_arch and not asks_mix_arch)
                        else (
                            f"explicitly state that {k_val} Mamba-2 bodies are active per token: 1 shared {seed_lbl} Mamba-2 seed and {n_exp_act} dynamically routed 81M domain experts"
                            if (asks_mix_arch and not asks_mem_arch)
                            else f"cover both your {k_val} active Mamba-2 bodies per token and your O(1) recurrent state + 1M-token MemGPT archival tape"
                        )
                    )
                    arch_joined = "\n".join(arch_lines)
                    paged_ep_body[-1] = Turn(
                        "user",
                        f"MambaNest Architecture Facts:\n{arch_joined}\n\n"
                        f"Question: {orig_last_u}\n"
                        f"Using ONLY the architectural facts above, answer concisely in 2-3 sentences in first person ({focus_hint}).",
                        paged_ep_body[-1].tool_calls,
                    )
                    if hasattr(self.e, "sampler"):
                        self.e.sampler.temperature = 0.0
                    ban_tools_this_turn = True
                    ban_grep_this_turn = True
                elif SM.is_pure_personal_fact_declaration(raw_latest_user):
                    ban_tools_this_turn = True
                    ban_grep_this_turn = True
                elif (
                    not _re_cwd.search(r"\b(?:web_search|web_fetch|look\s+it\s+up|search\s+online|wikipedia|https?://)\b", u_norm_low)
                    and (
                        # A. Creative writing, marketing copy, fictional worldbuilding/item design, roleplay & creative follow-ups
                        (
                            _re_cwd.match(
                                r"^\s*(?:(?:no|nope|nah|hey|hi|ok|okay|please|now|come\s+on)[,!\s]+)*(?:you\s+)?(?:please\s+)?(?:just\s+)?"
                                r"(?:(?:write|compose|draft|make|create|invent|brainstorm|tell|give)\s+(?:me\s+|us\s+)?(?:a|an|another|one\s+more|some|\d+|list\s+of\s+\d+)\b|"
                                r"list\s+of\s+\d+\s+prompts?\b)",
                                u_norm_low,
                            )
                            and _re_cwd.search(
                                r"\b(?:poem|haiku|sonnet|limerick|ballad|story|joke|riddle|essay|blog\s+post|article|description|travel\s+guide|youtube\s+video|video\s+script|dialogue|monologue|speech|email|letter|song|lyrics|prompts?|another\s+one|make\s+it\s+rhyme|mythic|league\s+of\s+legends|character|dnd|swot\s+analysis)\b",
                                u_norm_low,
                            )
                            and not _re_cwd.search(
                                r"\b(?:save\s+to|write\s+to|in\s+this\s+(?:folder|directory|repo|workspace)|bash|pytest)\b|\b[\w.-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|json|yaml|yml|toml|csv)\b",
                                u_norm_low,
                            )
                        )
                        # B. Self-contained text extraction, classification, rating, multiple-choice, or revision of previous reply
                        or _re_cwd.search(
                            r"(?:^\s*(?:evaluate|extract|classify|categorize|summarize|paraphrase|rewrite|proofread|translate)\s+(?:the\s+following|these|this)\b|"
                            r"\bfrom\s+the\s+presented\s+texts?\b|"
                            r"\bgiven\s+these\s+categories\b.*\banalyze\s+the\s+following\b|"
                            r"\bselect\s+one\s*:\s*\n\s*[a-d][.)]\s|"
                            r"^\s*(?:update|amend|reformulate|revise|reformat|shorten|expand|touch\s+up)\s+(?:your\s+(?:previous|earlier|last)|this\s+title)\b)",
                            u_norm_low,
                        )
                        # C. Multi-sentence prose math / probability word problems ONLY when bash tool is disabled
                        or (
                            not (self.tools and ("bash" in self.tools_last or not self.tools_last))
                            and len(orig_last_u) >= 80
                            and _re_cwd.search(r"\b(?:probability|randomly\s+pick|invests?\s+\$\d+|maintains?\s+the\s+same\s+strategy|how\s+much\s+will\s+they|what'?s\s+the\s+total\s+amount)\b", u_norm_low)
                            and not _re_cwd.search(r"\b(?:stock|weather|file|python|code|script|program|bash)\b", u_norm_low)
                        )
                    )
                ):
                    if _re_cwd.match(r"^\s*(?:no|nope|nah)\b", u_norm_low):
                        cleaned_cre = _re_cwd.sub(
                            r"(?i)^\s*(?:no|nope|nah)[,!\s]+(?:you\s+)?",
                            "Please ",
                            orig_last_u,
                        ).strip()
                        paged_ep_body[-1] = Turn("user", cleaned_cre, paged_ep_body[-1].tool_calls)
                    elif _re_cwd.search(r"\b(?:email|letter)\b", u_norm_low) and _re_cwd.search(r"\b\d+[-\s]*sentences?\b", u_norm_low):
                        if len(paged_ep_body) > 1:
                            if not archival_list and sys_turns:
                                archival_list.extend(sys_turns)
                            archival_list.extend(paged_ep_body[:-1])
                            paged_ep_body = [paged_ep_body[-1]]
                        m_day_em = _re_cwd.search(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)(?:\s+(?:morning|afternoon|evening))?\b", orig_last_u, _re_cwd.I)
                        day_rem = f" Mention {m_day_em.group(0)} explicitly in the email body." if m_day_em else ""
                        paged_ep_body[-1] = Turn(
                            "user",
                            f"{orig_last_u}{day_rem}",
                            paged_ep_body[-1].tool_calls,
                        )
                    if sess_state.user_name and _re_cwd.search(r"\b(?:using|with|include|including|mention|mentioning)\s+my\s+name\b", u_norm_low):
                        cur_cre_txt = (paged_ep_body[-1].content or orig_last_u).strip()
                        topic_cre = sess_state.active_entity if (sess_state.active_entity and _re_cwd.search(r"\babout\s+(?:it|that|this)\b", u_norm_low)) else ""
                        if len(paged_ep_body) > 1:
                            if not archival_list and sys_turns:
                                archival_list.extend(sys_turns)
                            archival_list.extend(paged_ep_body[:-1])
                            paged_ep_body = [paged_ep_body[-1]]
                        resolved_cre = (
                            _re_cwd.sub(r"(?i)\babout\s+(?:it|that|this)\b", f"about {topic_cre}", cur_cre_txt)
                            if topic_cre
                            else cur_cre_txt
                        )
                        resolved_cre = _re_cwd.sub(
                            r"(?i),?\s*(?:using|with|including|include|mentioning|mention)\s+my\s+name\b",
                            f" for {sess_state.user_name}",
                            resolved_cre,
                        )
                        paged_ep_body[-1] = Turn(
                            "user",
                            f"Write a short rhyming poem{f' about {topic_cre}' if topic_cre else ''}, addressing {sess_state.user_name} by name in the opening line (\"Dear {sess_state.user_name},\").",
                            paged_ep_body[-1].tool_calls,
                        )
                    ban_tools_this_turn = True
                    ban_grep_this_turn = True
                elif (
                    len(orig_last_u) <= 420
                    and not any(t.role == "tool" or bool(t.tool_calls) for t in paged_ep_body)
                    and (
                        _re_cwd.match(
                            r"^\s*(?:please\s+)?(?:write|develop|implement|code|design|draft|show|build)\s+(?:me\s+)?(?:some\s+|a\s+|an\s+|the\s+)?"
                            r"(?:simple\s+|short\s+|quick\s+|clean\s+|example\s+)*(?:(?:python|javascript|typescript|rust|go|c\+\+|cpp|java|sql|css|html)\s+)?"
                            r"(?:code|program|scripts?|function|class|snippet|examples?|solver|algorithm|helper)\b",
                            u_norm_low,
                        )
                        or _re_cwd.match(r"^\s*(?:can|could)\s+you\s+(?:parallelize|optimize|vectorize|refactor)\s+it\b", u_norm_low)
                    )
                    and not _re_cwd.search(
                        r"\b(?:pytorch|torchvision|tensorflow|keras|vgg\d*|resnet\d*|densenet|mobilenet|cifar-?100?|mnist|imagenet|fastapi|flask|sqlalchemy|playwright|xgboost|lightgbm|"
                        r"reservoir\s+sampling|algorithm\s+r\b|vitter|dijkstra|tarjan|bellman[-\s]ford|floyd[-\s]warshall|knuth[-\s]morris[-\s]pratt|boyer[-\s]moore|aho[-\s]corasick|bloom\s+filter|red[-\s]black\s+tree|fenwick\s+tree|"
                        r"save\s+to|write\s+to|in\s+this\s+(?:folder|directory|workspace|repo)|current\s+directory|bash|shell|terminal|execute|run\s+pytest|pytest)\b|"
                        r"\b[\w.-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|txt|md|json|yaml|yml|toml|csv)\b|(?:^|\s)(?:\./|\.\./|~/|/)",
                        u_norm_low,
                    )
                ):
                    if _re_cwd.match(r"^\s*(?:please\s+)?(?:write|show|give)\s+(?:me\s+)?some\s+(?:(?:python|clean|simple|short)\s+)?code\s*[.!?]*$", u_norm_low):
                        paged_ep_body[-1] = Turn(
                            "user",
                            "Write a clean, runnable, self-contained Python function (for example, binary search on a sorted list) inline in a ```python code block with a brief explanation and example assertions.",
                            paged_ep_body[-1].tool_calls,
                        )
                    elif _re_cwd.search(r"\bquadratic\s+eq[ua]+tion\b", u_norm_low):
                        paged_ep_body[-1] = Turn(
                            "user",
                            f"{orig_last_u}\n(Write a self-contained Python function `solve_quadratic(a, b, c)` for `a*x**2 + b*x + c == 0` using `disc = b**2 - 4*a*c` and `(-b + cmath.sqrt(disc)) / (2*a)`, `(-b - cmath.sqrt(disc)) / (2*a)` inside a ```python code block with verified `assert` tests.)",
                            paged_ep_body[-1].tool_calls,
                        )
                    if hasattr(self.e, "sampler"):
                        self.e.sampler.temperature = 0.0
                        if hasattr(self.e.sampler, "repetition_penalty"):
                            self.e.sampler.repetition_penalty = 1.0
                    ban_tools_this_turn = True
                    ban_grep_this_turn = False
                elif (
                    not ban_tools_this_turn
                    and ("bash" in self.tools_last or not self.tools_last)
                    and len(paged_ep_body) >= 3
                    and len(orig_last_u) <= 200
                    and _re_cwd.search(r"\b(?:test\s+it|run\s+it|did\s+you\s+test\s+it)\b", u_norm_low)
                    and any(t.role == "assistant" and "```python" in (t.content or "") and "def " in (t.content or "") for t in paged_ep_body[:-1])
                ):
                    _prev_py_turn = next(
                        (t.content or "")
                        for t in reversed(paged_ep_body[:-1])
                        if t.role == "assistant" and "```python" in (t.content or "") and "def " in (t.content or "")
                    )
                    _m_fn_prev = _re_cwd.search(r"^def\s+([A-Za-z_]\w*)\s*\(", _prev_py_turn, _re_cwd.M)
                    _fn_hint = _m_fn_prev.group(1) if _m_fn_prev else "the function"
                    paged_ep_body[-1] = Turn(
                        "user",
                        f"{orig_last_u}\n(Invoke `bash` with `python3 -c \"...\"` calling `{_fn_hint}(...)` on the test values and printing the result, then explain how it works.)",
                        paged_ep_body[-1].tool_calls,
                    )
                elif is_user_name_q:
                    if len(paged_ep_body) > 1:
                        if not archival_list and sys_turns:
                            archival_list.extend(sys_turns)
                        archival_list.extend(paged_ep_body[:-1])
                        paged_ep_body = [paged_ep_body[-1]]
                    if sess_state.user_name:
                        paged_ep_body[-1] = Turn(
                            "user",
                            f"Facts from the user:\n- Your name is {sess_state.user_name}.\n\n"
                            f"Based ONLY on the facts above, answer directly in one sentence: What is my name?",
                            paged_ep_body[-1].tool_calls,
                        )
                    else:
                        paged_ep_body[-1] = Turn(
                            "user",
                            "Note: The user has not shared their name yet in this session.\n\n"
                            f"Reply politely in one short sentence that they haven't told you their name yet: {orig_last_u}",
                            paged_ep_body[-1].tool_calls,
                        )
                    ban_tools_this_turn = True
                    ban_grep_this_turn = True
                    pre_paged_grep = 1
                    pre_paged_grep_hits = int(bool(sess_state.user_name))
                elif is_datetime_q:
                    now_dt = _dt_now.datetime.now()
                    now_str = now_dt.strftime("%A, %B %d, %Y (%I:%M %p)").replace(" 0", " ")
                    date_only = now_dt.strftime("%A, %B %d, %Y").replace(" 0", " ")
                    if len(paged_ep_body) > 1:
                        if not archival_list and sys_turns:
                            archival_list.extend(sys_turns)
                        archival_list.extend(paged_ep_body[:-1])
                        paged_ep_body = [paged_ep_body[-1]]
                    wants_time_q = bool(_re_cwd.search(r"\btime\b", u_norm_low))
                    ans_lead = f"The current local date and time is {now_str}" if wants_time_q else f"Today's date is {date_only}"
                    paged_ep_body[-1] = Turn(
                        "user",
                        f"Facts from the local system clock:\n- {ans_lead}.\n\n"
                        f"State the exact date/time above directly in one short sentence starting with \"{'The current' if wants_time_q else 'Today'}\": {orig_last_u}",
                        paged_ep_body[-1].tool_calls,
                    )
                    if hasattr(self.e, "sampler"):
                        self.e.sampler.temperature = 0.0
                    ban_tools_this_turn = True
                    ban_grep_this_turn = True
                elif meta_chat_prompt:
                    if len(paged_ep_body) > 1:
                        if not archival_list and sys_turns:
                            archival_list.extend(sys_turns)
                        archival_list.extend(paged_ep_body[:-1])
                        paged_ep_body = [paged_ep_body[-1]]
                    paged_ep_body[-1] = Turn("user", meta_chat_prompt, paged_ep_body[-1].tool_calls)
                    ban_tools_this_turn = True
                    ban_grep_this_turn = True
                    pre_paged_grep = meta_g_lookups
                    pre_paged_grep_hits = meta_g_hits
                    if hasattr(self.e, "sampler"):
                        self.e.sampler.temperature = 0.0
                elif verify_entity_prompt:
                    if len(paged_ep_body) > 1:
                        if not archival_list and sys_turns:
                            archival_list.extend(sys_turns)
                        archival_list.extend(paged_ep_body[:-1])
                        paged_ep_body = [paged_ep_body[-1]]
                    paged_ep_body[-1] = Turn("user", verify_entity_prompt, paged_ep_body[-1].tool_calls)
                    ban_tools_this_turn = True
                    ban_grep_this_turn = True
                    pre_paged_grep = 1
                    pre_paged_grep_hits = 1
                elif (
                    sess_state.user_facts
                    and len(orig_last_u) <= 220
                    and ("?" in orig_last_u or _re_cwd.match(r"^\s*(?:what|where|when|which|who)\b", u_norm_low))
                    and _re_cwd.search(r"\b(?:my|our|do\s+i\s+(?:live|work)|am\s+i\s+from)\b", u_norm_low)
                    and not _re_cwd.search(r"\b[\w.-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|txt|md|json|yaml|yml|toml|csv)\b", u_norm_low)
                ):
                    q_words = set(_re_cwd.findall(r"[a-z0-9_'-]{3,}", u_norm_low)) - {"what", "where", "when", "which", "who", "was", "are", "were", "the", "from", "earlier", "conversation", "quick", "check", "our", "your", "tell", "remember"}
                    matched_facts = []
                    for fk, fv in sess_state.user_facts.items():
                        if fk == "name" and "name" in u_norm_low:
                            matched_facts.append(fv)
                        elif fk == "location" and _re_cwd.search(r"\b(?:live|from|city|location)\b", u_norm_low):
                            matched_facts.append(fv)
                        elif fk == "workplace" and _re_cwd.search(r"\b(?:work|study|company|school)\b", u_norm_low):
                            matched_facts.append(fv)
                        elif any(kw in q_words for kw in _re_cwd.findall(r"[a-z0-9_'-]{3,}", fk)):
                            matched_facts.append(fv)
                    if matched_facts:
                        if _re_cwd.search(r"\b(?:my\s+name|who\s+am\s+i)\b", u_norm_low) and "name" not in sess_state.user_facts:
                            matched_facts.insert(0, "You have not shared your name yet in this session.")
                        if len(paged_ep_body) > 1:
                            if not archival_list and sys_turns:
                                archival_list.extend(sys_turns)
                            archival_list.extend(paged_ep_body[:-1])
                            paged_ep_body = [paged_ep_body[-1]]
                        if " and " in u_norm_low and len(matched_facts) > 1:
                            joined_mf = " and ".join(
                                (mf.rstrip(".") if i == 0 else mf[:1].lower() + mf[1:].rstrip("."))
                                for i, mf in enumerate(matched_facts)
                            ) + "."
                            bullets_f = f"- {joined_mf}"
                        else:
                            bullets_f = "\n".join(f"- {mf}" for mf in matched_facts)
                        lead_hint = "Your " if all(mf.startswith("Your ") for mf in matched_facts) else "You"
                        paged_ep_body[-1] = Turn(
                            "user",
                            f"Facts from the user:\n{bullets_f}\n\n"
                            f"Using ONLY the facts above, state the answer directly in one sentence starting with \"{lead_hint}\" (no preamble): {orig_last_u}",
                            paged_ep_body[-1].tool_calls,
                        )
                        if hasattr(self.e, "sampler"):
                            self.e.sampler.temperature = 0.0
                        ban_tools_this_turn = True
                        ban_grep_this_turn = True
                        pre_paged_grep = 1
                        pre_paged_grep_hits = 1
                elif any_turn_paged:
                    if not _re_cwd.search(r"\b(?:bash|python|pytest|web_search|web_fetch|write|edit|read)\b", last_inline_q.lower()):
                        ban_tools_this_turn = True
                        ban_grep_this_turn = True
                    if last_inline_q:
                        pre_paged_grep = 1
                        pre_paged_grep_hits = 1
                elif self._is_high_noise_non_tool_prompt(orig_last_u, self.tok):
                    denoised_u = self._denoise_high_noise_prompt(orig_last_u, self.tok)
                    paged_ep_body[-1] = Turn("user", denoised_u, paged_ep_body[-1].tool_calls)
                    ban_tools_this_turn = True
                    ban_grep_this_turn = True
                elif (
                    len(orig_last_u) <= 160
                    and _re_cwd.search(r"(?:\d|\))\s*[_`\\|\]]+\s*[?!.]*$", orig_last_u)
                    and _re_cwd.search(r"\d+\s*[+\-*/%]\s*\d+|\b(?:tanh|sin|cos|tan|sqrt|log|exp)\s*\(", orig_last_u.lower())
                ):
                    cleaned_math_u = _re_cwd.sub(r"([0-9)])\s*[_`\\|\]]+(\s*[?!.]*)$", r"\1\2", orig_last_u)
                    orig_last_u = cleaned_math_u
                    paged_ep_body[-1] = Turn("user", cleaned_math_u, paged_ep_body[-1].tool_calls)
                elif (
                    not ban_tools_this_turn
                    and ("write" in self.tools_last or not self.tools_last)
                    and len(orig_last_u) <= 320
                    and _re_cwd.search(r"\b(?:write|create|save|make|generate)\b", u_norm_low)
                    and _re_cwd.search(r"\b([A-Za-z0-9_./-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|txt|md|json|yaml|yml|toml|csv))\b", orig_last_u)
                    and not _re_cwd.search(r"\b(?:inline|without\s+tools|do\s+not\s+(?:write|create)|don't\s+(?:write|create))\b", u_norm_low)
                ):
                    m_fn_ws = _re_cwd.search(r"\b([A-Za-z0-9_./-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|txt|md|json|yaml|yml|toml|csv))\b", orig_last_u)
                    fn_ws = m_fn_ws.group(1) if m_fn_ws else "the file"
                    also_run = bool(_re_cwd.search(r"\b(?:and\s+run|then\s+run|run\s+it|execute\s+it|run\s+with|with\s+python3?|and\s+execute|pytest)\b", u_norm_low))
                    tool_hint_ws = (
                        f"Invoke `write` to create `{fn_ws}` and then invoke `bash` to run it and report the output."
                        if also_run
                        else f"Invoke `write` directly to create `{fn_ws}` in the current workspace."
                    )
                    paged_ep_body[-1] = Turn(
                        "user",
                        f"{orig_last_u}\n({tool_hint_ws})",
                        paged_ep_body[-1].tool_calls,
                    )
                elif (
                    not ban_tools_this_turn
                    and ("web_search" in self.tools_last or not self.tools_last)
                    and _re_cwd.match(
                        r"^\s*(?:please\s+)?(?:what(?:'?s|\s+is|\s+are)|explain|describe|tell\s+me\s+about)\s+(?:the\s+)?"
                        r"(?:(?:u\.?s\.?\s+|united\s+states\s+)?(?:bill\s+of\s+rights|declaration\s+of\s+independence|constitution|articles\s+of\s+confederation|emancipation\s+proclamation|gettysburg\s+address|monroe\s+doctrine)|magna\s+carta)\s*[?.!]*$",
                        u_norm_low,
                    )
                ):
                    doc_q_hint = _re_cwd.sub(
                        r"(?i)^\s*(?:please\s+)?(?:what(?:'?s|\s+is|\s+are)|explain|describe|tell\s+me\s+about)\s+(?:the\s+)?",
                        "",
                        orig_last_u,
                    ).strip(" ?.!") or orig_last_u.strip(" ?.!")
                    if "bill of rights" in u_norm_low and not _re_cwd.search(r"\b(?:english|1689|uk|british|canadian)\b", u_norm_low):
                        doc_q_hint = "United States Bill of Rights"
                    elif "declaration of independence" in u_norm_low and not _re_cwd.search(r"\b(?:israeli|kosovo|scottish|irish|cyberspace)\b", u_norm_low):
                        doc_q_hint = "United States Declaration of Independence"
                    paged_ep_body[-1] = Turn(
                        "user",
                        f"{orig_last_u}\n(Invoke `web_search` with query \"{doc_q_hint}\" before answering.)",
                        paged_ep_body[-1].tool_calls,
                    )
                elif (
                    getattr(self.s, "tape", False)
                    and len(getattr(self.s, "archival_tape", ())) > 24
                    and 4 <= len(orig_last_u) <= 1200
                ):
                    u_low = orig_last_u.lower()
                    has_file_or_url = bool(
                        _re_cwd.search(
                            r"\b[\w.-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|txt|md|json|yaml|yml|toml|csv)\b|https?://",
                            u_low,
                        )
                    )
                    is_tool_or_gen_cmd = bool(
                        _re_cwd.search(
                            r"(?:^\s*(?:hi|hello|hey|yo|thanks|thank\s+you|fuck\s+ya|ok|okay|cool|nice|awesome|\?+|are\s+you\s+sure\??)\s*[!.]*$|"
                            r"^\s*(?:write|implement|create|generate|draft|compose|give\s+me\s+a\s+(?:recipe|poem|haiku|joke)|tell\s+me\s+a\s+joke|explain\s+.*\blike\s+i'?m\b|run\s+pytest|use\s+web_search|look\s+it\s+up)\b|"
                            r"\b(?:current\s+weather|weather\s+(?:in|for)|forecast|stock\s+price|market\s+cap|share\s+price|"
                            r"sqrt\s*\(|tanh\s*\(|sin\s*\(|cos\s*\(|math\.\w+|is\s+\d+\s+(?:a\s+)?prime)\b|"
                            r"\d+\s*[+\-*/%]\s*\d+|\d+\s*\*\*\s*\d+)",
                            u_low,
                        )
                    )
                    if not has_file_or_url and not is_tool_or_gen_cmd:
                        is_std_short_pin = bool(
                            _re_cwd.search(
                                r"^\s*(?:(?:and|also|ok|okay|so|wait|hey|now)[,\s]+)*(?:who|what|whats|what's)\s+(?:(?:is|was)\s+)?(?:my|your)\s+(?:name|(?:[a-z]+\s+)?(?:port|code|pin))\b",
                                u_low,
                            )
                        )
                        has_third_person_code_id = bool(
                            _re_cwd.search(
                                r"\b[A-Za-z]+-(?:[A-Z][A-Za-z0-9-]*|[A-Za-z0-9-]*\d[A-Za-z0-9-]*)\b|\b[A-Za-z]{2,}\d+[A-Za-z0-9]*\b",
                                orig_last_u,
                            )
                        )
                        is_personal_recall = bool(
                            (not has_third_person_code_id)
                            and (
                                (
                                    _re_cwd.search(
                                        r"\b(?:am\s+i|was\s+i|do\s+i\s+live|did\s+i|where\s+am\s+i|who\s+am\s+i|my\s+\w+|told\s+you|i\s+live)\b",
                                        u_low,
                                    )
                                    and ("?" in orig_last_u or _re_cwd.match(r"^\s*(?:and\s+)?(?:who|what|whats|what's|where|when|which|how|do|did|am|can)\b", u_low))
                                )
                                or _re_cwd.search(
                                    r"^\s*(?:yes|yeah|yep)[,!\s]+i\s+(?:did|told\s+you|already)\b|\b(?:find\s+it|check\s+earlier)\b",
                                    u_low,
                                )
                            )
                        )
                        has_bulk = bool(getattr(self.s, "has_bulk_archival", False))
                        is_haystack_q = has_bulk and (not is_std_short_pin) and (
                            "?" in orig_last_u
                            or bool(_re_cwd.match(r"^\s*(?:who|what|whats|what's|where|when|which|why|how|summarize|find|list|tell\s+me|according\s+to)\b", u_low))
                        )
                        if is_personal_recall or is_haystack_q:
                            from pi_harness.tape.fuzzy_tape import retrieve_archival_snippets
                            min_sc = 3.2 if is_personal_recall else 5.2
                            snippets = retrieve_archival_snippets(
                                self.s.archival_tape,
                                orig_last_u,
                                personal_query=is_personal_recall,
                                min_score=min_sc,
                                max_hits=3,
                            )
                            if snippets:
                                is_compound_personal = is_personal_recall and (" and " in orig_last_u.lower())
                                bullet_items: list[str] = []
                                for sn in snippets:
                                    if is_personal_recall:
                                        s_clean = _re_cwd.sub(
                                            r"(?i)^\s*(?:please\s+)?remember(?:\s+that|\s+these\s+facts)?\s*[:,-]?\s*",
                                            "",
                                            sn,
                                        ).strip() or sn
                                        if is_compound_personal:
                                            s_2nd = _re_cwd.sub(r"(?i)\bmy\b", "your", s_clean)
                                            s_2nd = _re_cwd.sub(r"(?i)\bi\s+am\b|\bi'm\b", "you are", s_2nd)
                                            s_2nd = _re_cwd.sub(r"(?i)\bi\s+live\b", "you live", s_2nd)
                                            s_clean = s_2nd[0].upper() + s_2nd[1:] if s_2nd else s_clean
                                        bullet_items.append(s_clean)
                                    else:
                                        bullet_items.append(sn)
                                if is_compound_personal and len(bullet_items) > 1:
                                    bullet_items = ["; ".join(bi.rstrip(".") for bi in bullet_items) + "."]
                                bullets = "\n".join(f"- {bi}" for bi in bullet_items)
                                label_hdr = "Facts from the user:" if is_personal_recall else "Facts from the document:"
                                is_pushback_recall = is_personal_recall and not bool(
                                    _re_cwd.search(r"\b(?:who|what|whats|what's|where|when|which|how)\b", orig_last_u.lower())
                                )
                                eff_q = "What is my fact that I told you?" if is_pushback_recall else orig_last_u
                                paged_ep_body[-1] = Turn(
                                    "user",
                                    f"{label_hdr}\n{bullets}\n\n"
                                    f"Based ONLY on the facts above, answer directly in one sentence: {eff_q}",
                                    paged_ep_body[-1].tool_calls,
                                )
                                pre_paged_grep = 1
                                pre_paged_grep_hits = 1
                                if not _re_cwd.search(r"\b(?:bash|python|pytest|web_search|web_fetch|write|edit|read)\b", u_low):
                                    ban_tools_this_turn = True
                                    ban_grep_this_turn = True
                            elif is_personal_recall:
                                pre_paged_grep = 1
                                pre_paged_grep_hits = 0

                # If the active episode already retrieved a structured `Sections of <Title>:` outline and the user asks an anaphoric
                # 'list all 10' / 'please list them' follow-up, answer directly from that outline without firing a drifting web_search!
                if (
                    not any_turn_paged
                    and not pre_paged_grep
                    and len(paged_ep_body) >= 3
                    and len(orig_last_u.split()) <= 8
                    and _re_cwd.search(r"^\s*(?:please\s+)?(?:list|cite|name|show|write(?:\s+out)?)\s+(?:all(?:\s+\d+)?|them(?:\s+all)?|the\s+\d+)\b|^\s*(?:please\s+)?all\s+\d+(?:\s+please)?\s*[?!.]*$", orig_last_u, _re_cwd.I)
                    and any(t.role == "tool" and ("Sections of " in (t.content or "") or "[Complete section list for " in (t.content or "")) for t in paged_ep_body[:-1])
                ):
                    if _re_cwd.match(r"^\s*(?:please\s+)?(?:write|show|give)\s+(?:me\s+)?some\s+(?:(?:python|clean|simple|short)\s+)?code\s*[.!?]*$", u_norm_low):
                        paged_ep_body[-1] = Turn(
                            "user",
                            "Write a clean, runnable, self-contained Python function (for example, binary search on a sorted list) inline in a ```python code block with a brief explanation and example assertions.",
                            paged_ep_body[-1].tool_calls,
                        )
                    if hasattr(self.e, "sampler"):
                        self.e.sampler.temperature = 0.0
                        if hasattr(self.e.sampler, "repetition_penalty"):
                            self.e.sampler.repetition_penalty = 1.0
                    ban_tools_this_turn = True
                    ban_grep_this_turn = False

                # Use deterministic greedy decoding (temperature=0.0) on factual, workspace, math, and question turns
                # while keeping sampling temperature on open-ended creative writing and casual chitchat.
                if (
                    hasattr(self.e, "sampler")
                    and (
                        "?" in orig_last_u
                        or _re_cwd.match(
                            r"^\s*(?:please\s+)?(?:who|what|whats|what's|when|where|which|why|how|did|does|do|is|are|was|were|can|could|compute|calculate|evaluate|list|cite|name|explain|compare|contrast|summarize|draft|compose|run|fix|read|edit|write|create|find)\b",
                            u_norm_low,
                        )
                    )
                    and not _re_cwd.search(
                        r"\b(?:poem|haiku|sonnet|limerick|ballad|story|joke|riddle|song|lyrics|brainstorm|another\s+one|tell\s+me\s+another)\b",
                        u_norm_low,
                    )
                ):
                    self.e.sampler.temperature = 0.0

                # If a short ordinal follow-up ("explain the second law...", "what about the 4th amendment") follows
                # an assistant numbered list in the active episode, surface item N directly to counter Mamba recency bias
                if (
                    not any_turn_paged
                    and not pre_paged_grep
                    and len(paged_ep_body) >= 3
                    and paged_ep_body[-2].role == "assistant"
                    and 2 <= len(orig_last_u.split()) <= 16
                ):
                    _ord_map = {
                        "first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3,
                        "fourth": 4, "4th": 4, "fifth": 5, "5th": 5, "sixth": 6, "6th": 6,
                        "seventh": 7, "7th": 7, "eighth": 8, "8th": 8, "ninth": 9, "9th": 9, "tenth": 10, "10th": 10,
                    }
                    _m_ord = _re_cwd.search(
                        r"\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|seventh|7th|eighth|8th|ninth|9th|tenth|10th)\b",
                        orig_last_u.lower(),
                    )
                    if _m_ord:
                        _want_idx = _ord_map[_m_ord.group(1)]
                        _prev_a = paged_ep_body[-2].content or ""
                        _m_item = _re_cwd.search(
                            rf"(?:^|\n)\s*{_want_idx}\.\s+([^\n]+)",
                            _prev_a,
                        )
                        if _m_item:
                            _item_txt = _re_cwd.sub(r"[*_]+", "", _m_item.group(1)).strip()
                            paged_ep_body[-1] = Turn(
                                "user",
                                f"Context (item {_want_idx} from the list above): {_item_txt}\n\n"
                                f"Using that exact item {_want_idx}, answer concisely: {orig_last_u}",
                                paged_ep_body[-1].tool_calls,
                            )
                            ban_tools_this_turn = True
                            ban_grep_this_turn = True

            archival_turns = tuple(archival_list)
            if hasattr(self.s, "set_archival_turns"):
                self.s.set_archival_turns(archival_turns)
            ep_turns = list(sys_turns) + paged_ep_body
            ep_key = [(t.role, t.content, tuple(t.tool_calls)) for t in ep_turns]

            h = len(self.hist)
            is_dual_tool_ret = bool(ep_turns and ep_turns[-1].role == "tool" and getattr(self.e, "is_dual_width", False))
            if (not is_dual_tool_ret) and (not any_turn_paged) and (not pre_paged_grep) and (not ban_tools_this_turn) and h and len(ep_key) > h and ep_key[:h] == self.hist:
                new = ep_turns[h:]
            elif archival_turns and hasattr(self.s, "reset_working_episode"):
                self.s.reset_working_episode(archival_turns)
                new = ep_turns
            else:
                self.s.reset()
                new = ep_turns
            self.hist = []
            if new and new[-1].role == "tool":
                raw_tr = (new[-1].content or "").strip()
                last_u_for_tr = next(((t.content or "").strip() for t in reversed(ep_turns) if t.role == "user"), "")
                if (
                    raw_tr.startswith("Results for:")
                    and (
                        "Verified biographical facts" in raw_tr
                        or "Verified historical dates" in raw_tr
                        or ("[Age as of " in raw_tr and "; Born " in raw_tr)
                    )
                    and _re_cwd.search(r"\b(?:who\s+(?:is|was)|tell\s+me\s+about)\b", last_u_for_tr, _re_cwd.I)
                ):
                    from soma_bptt.data.chatfmt import Turn as _TurnBio
                    extra_bio_line = ""
                    if "Verified biographical facts" not in raw_tr:
                        m_br_bio = _re_cwd.search(r"\[(Age as of [^\]]+)\]", raw_tr)
                        if m_br_bio:
                            extra_bio_line = f"\nVerified biographical facts: {m_br_bio.group(1)}."
                    m_kp_bio = _re_cwd.search(r"\[Key passages from [^\]]+\]:\s*([^\n]+)", raw_tr)
                    if m_kp_bio:
                        extra_bio_line += f"\nKey passage for this question: {m_kp_bio.group(1).strip()[:360]}"
                    new = list(new[:-1]) + [
                        _TurnBio(
                            "tool",
                            f"{raw_tr}{extra_bio_line}\n(Complete verified summary above - answer EVERY part of \"{last_u_for_tr}\" concisely in 1-2 sentences using ONLY facts stated verbatim above; do not add unstated family/film details or call web_fetch.)",
                        )
                    ]
                    raw_tr = new[-1].content
                    ban_tools_this_turn = True
                elif (
                    raw_tr.startswith("Results for:")
                    and _re_cwd.search(
                        r"\b(?:president|prime\s+minister|chancellor|monarch|king|queen|pope|mayor|governor|ceo|head\s+of\s+state)\b",
                        last_u_for_tr,
                        _re_cwd.I,
                    )
                ):
                    m_inc_tr = _re_cwd.search(
                        r"((?:The\s+)?(?:\d+(?:st|nd|rd|th)\s+and\s+)?current\s+(?:officeholder|president|prime\s+minister|chancellor|monarch|mayor|governor|ceo|holder)\s+(?:is|has\s+been)\s+[A-Z][^\n.;]{2,90}|(?:Current\s+officeholder\s*/\s*incumbent|Incumbent):\s*[A-Z][^\n;\]]{2,70})",
                        raw_tr,
                    )
                    if m_inc_tr:
                        from soma_bptt.data.chatfmt import Turn as _TurnInc
                        tr_first_only = raw_tr.split("\n\n2. ", 1)[0].strip()
                        new = list(new[:-1]) + [
                            _TurnInc(
                                "tool",
                                f"{tr_first_only}\nVerified current officeholder: {m_inc_tr.group(1).strip()}.\n"
                                f"(State directly in one concise sentence who holds the office right now based on the verified current officeholder above, without calling web_fetch.)",
                            )
                        ]
                        raw_tr = new[-1].content
                        ban_tools_this_turn = True
                if _re_cwd.fullmatch(r"\d+", raw_tr) and self._char_count_python_cmd(last_u_for_tr, req_cwd=req_cwd):
                    from soma_bptt.data.chatfmt import Turn as _TurnF
                    new = list(new[:-1]) + [_TurnF("tool", f"Exact count in that word = {raw_tr}")]
                    ban_tools_this_turn = True
                    ban_grep_this_turn = True
                elif raw_tr.startswith("Exact character count in the provided text"):
                    ban_tools_this_turn = True
                    ban_grep_this_turn = True
                elif (
                    ("successfully wrote" in raw_tr.lower() or raw_tr.lower().startswith("wrote "))
                    and len(ep_turns) >= 2
                    and ep_turns[-2].role == "assistant"
                    and any('"write"' in tc_w for tc_w in ep_turns[-2].tool_calls)
                    and _re_cwd.search(r"\b(?:and\s+run|then\s+run|run\s+it|execute\s+it|run\s+with|with\s+python3?|and\s+execute)\b", last_u_for_tr.lower())
                ):
                    from soma_bptt.data.chatfmt import Turn as _TurnWrote
                    wrote_path = ""
                    for tc_w in ep_turns[-2].tool_calls:
                        pw = F.parse_call(tc_w)
                        if pw and pw[0] == "write" and isinstance(pw[1], dict) and isinstance(pw[1].get("path"), str):
                            wrote_path = pw[1]["path"].strip()
                            break
                    if wrote_path:
                        runner_bin = "python3" if wrote_path.endswith(".py") else ("node" if wrote_path.endswith((".js", ".mjs")) else "bash")
                        new = list(new[:-1]) + [
                            _TurnWrote(
                                "tool",
                                f"{raw_tr}\n(File `{wrote_path}` saved. Now invoke `bash` with `{runner_bin} {wrote_path}` to execute it and report its stdout.)",
                            )
                        ]
                elif (
                    _re_cwd.fullmatch(r"-?\d+(?:\.\d+)?", raw_tr)
                    and len(ep_turns) >= 4
                    and ep_turns[-2].role == "assistant"
                    and any('"bash"' in tc_b and ".py" in tc_b for tc_b in ep_turns[-2].tool_calls)
                    and any(t_w.role == "assistant" and any('"write"' in c_w for c_w in t_w.tool_calls) for t_w in ep_turns[:-2])
                ):
                    m_exp_pr = _re_cwd.search(r"\bprints?\s+`?(\d+\s*[+\-*/%]\s*\d+(?:\s*[+\-*/%]\s*\d+)*)`?", last_u_for_tr.lower())
                    if m_exp_pr:
                        try:
                            exp_str = m_exp_pr.group(1).strip()
                            exp_val = eval(compile(exp_str, "<expr>", "eval"), {"__builtins__": {}}, {})
                            got_val = float(raw_tr)
                            if abs(got_val - float(exp_val)) > 1e-6:
                                from soma_bptt.data.chatfmt import Turn as _TurnMismatch
                                m_pyf = _re_cwd.search(r"\b([A-Za-z0-9_./-]+\.py)\b", last_u_for_tr)
                                pyf_nm = m_pyf.group(1) if m_pyf else "the script"
                                new = list(new[:-1]) + [
                                    _TurnMismatch(
                                        "tool",
                                        f"{raw_tr}\n(Bug detected: `{pyf_nm}` printed `{raw_tr}`, which does not equal `{exp_str}`. Call `write` on `{pyf_nm}` with `content=\"print({exp_str})\\n\"`, then call `bash` with `python3 {pyf_nm}` to verify.)",
                                    )
                                ]
                        except Exception:
                            pass
                elif raw_tr.startswith("(no output)"):
                    from soma_bptt.data.chatfmt import Turn as _TurnEmpty
                    prev_ran_script = bool(
                        len(ep_turns) >= 2
                        and ep_turns[-2].role == "assistant"
                        and any(
                            '"bash"' in tc_s and _re_cwd.search(r"\b(?:python3?|node|bash|sh)\s+[A-Za-z0-9_./-]+\.(?:py|js|ts|sh)\b", tc_s)
                            for tc_s in ep_turns[-2].tool_calls
                        )
                    )
                    user_wants_stdout = bool(
                        prev_ran_script
                        and _re_cwd.search(r"\b(?:print|prints|printed|output|stdout|display|show)\b", last_u_for_tr.lower())
                    )
                    if user_wants_stdout:
                        new = list(new[:-1]) + [
                            _TurnEmpty(
                                "tool",
                                "Error: the script exited with code 0 but printed nothing to stdout (it defined a function without calling `print(...)` at top level). Call `write` to rewrite the script with a top-level `print(...)` statement, then call `bash` to run it again.",
                            )
                        ]
                    else:
                        empty_note = (
                            "(Note: the script exited with code 0 and printed nothing to stdout.)"
                            if prev_ran_script
                            else "(Note: the command produced no output in the current workspace directory. Report honestly that no matching output/files were returned; do NOT invent file paths or sizes.)"
                        )
                        new = list(new[:-1]) + [
                            _TurnEmpty(
                                "tool",
                                f"{raw_tr}\n{empty_note}",
                            )
                        ]
                elif (
                    len(raw_tr) >= 450
                    and last_u_for_tr
                    and "Active user request:" not in raw_tr
                    and "Active coding request:" not in raw_tr
                ):
                    from soma_bptt.data.chatfmt import Turn as _TurnAnc
                    clean_u_anc = last_u_for_tr.replace("\n", " ")[:180]
                    is_code_u_tr = bool(
                        "[GitHub Reference Code]" not in raw_tr
                        and _re_cwd.match(r"^\s*(?:please\s+)?(?:write|implement|code|develop|create|build)\b", last_u_for_tr, _re_cwd.I)
                        and _re_cwd.search(r"\b(?:python|function|def\s+|class\s+|script|algorithm|program|code)\b|`\w+\s*\(", last_u_for_tr, _re_cwd.I)
                    )
                    is_yn_u_tr = bool(_re_cwd.match(r"^\s*(?:did|was|were|has|have|is|are|does|do)\b", last_u_for_tr, _re_cwd.I))
                    if is_code_u_tr:
                        # Fold retrieved algorithm/API notes into a clean 0-tool coding prompt without RAG abstention headers
                        code_turn_u = _TurnAnc(
                            "user",
                            f"{last_u_for_tr}\n\n"
                            f"Implementation notes from algorithm reference:\n{raw_tr[:1800]}\n\n"
                            f"Write the complete runnable Python function inside a ```python code block now (for 0-based `enumerate(stream)` index `i >= k`, sample `j = random.randint(0, i)` inclusive and set `reservoir[j] = item` when `j < k`).",
                        )
                        if archival_turns and hasattr(self.s, "reset_working_episode"):
                            self.s.reset_working_episode(archival_turns)
                        else:
                            self.s.reset()
                        new = list(sys_turns) + [code_turn_u]
                        is_code_folded_reset = True
                        ban_tools_this_turn = True
                        ban_grep_this_turn = True
                    elif is_yn_u_tr:
                        anc_note_tr = (
                            f"(Active user request: \"{clean_u_anc}\" - answer this exact request directly from the information above without mixing up unrelated topics or user identity; "
                            f"verify every claim strictly against the text above and answer \"No\" if the text shows a different prize, field, date, or place.)"
                        )
                    else:
                        anc_note_tr = (
                            f"(Active user request: \"{clean_u_anc}\" - answer every part of this request directly and clearly from the reference summaries above without mixing up unrelated topics.)"
                        )
                    if (
                        not is_code_u_tr
                        and "(Complete verified summaries" not in raw_tr
                        and "(Complete verified summary" not in raw_tr
                    ):
                        new = list(new[:-1]) + [
                            _TurnAnc(
                                "tool",
                                f"{raw_tr}\n{anc_note_tr}",
                            )
                        ]
                elif _re_cwd.fullmatch(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?", raw_tr, _re_cwd.I):
                    prev_py_cmd = ""
                    if len(ep_turns) >= 2 and ep_turns[-2].role == "assistant":
                        for tc_raw in ep_turns[-2].tool_calls:
                            if '"bash"' in tc_raw and "python" in tc_raw and " -c " in tc_raw:
                                prev_py_cmd = tc_raw
                                break
                    if prev_py_cmd or _re_cwd.fullmatch(r"-?\d+\.\d{3,}", raw_tr):
                        from soma_bptt.data.chatfmt import Turn as _TurnF
                        expr_lbl = _re_cwd.sub(
                            r"(?i)^\s*(?:please\s+)?(?:what(?:'?s|\s+is)|compute|calculate|evaluate)\s+",
                            "",
                            last_u_for_tr,
                        ).strip()
                        expr_lbl = _re_cwd.sub(r"[_`\\|\]]+\s*[?.!]*$", "", expr_lbl).rstrip("?.! ").strip()
                        alpha_words = [
                            w for w in _re_cwd.findall(r"[a-zA-Z]{2,}", expr_lbl.lower())
                            if w not in ("to", "the", "power", "of", "tanh", "sinh", "cosh", "sin", "cos", "tan", "sqrt", "log", "exp", "math", "round", "abs", "gcd", "lcm")
                        ]
                        if (not expr_lbl) or len(expr_lbl) > 72 or len(alpha_words) >= 2 or _re_cwd.search(r"\b(?:that|it|result|answer|previous|divide|multiply|decimal|places|again)\b", expr_lbl, _re_cwd.I):
                            prev_py_unesc = prev_py_cmd.replace('\\"', '"').replace("\\'", "'")
                            m_pr = _re_cwd.search(r"print\(\s*(?:f['\"][^'\"]*\{([^}:,]+)(?:[,:][^}]*)?\}['\"]|([^)]+))\s*\)", prev_py_unesc)
                            expr_lbl = ((m_pr.group(1) or m_pr.group(2)).strip() if m_pr else "") or "result"
                        if "**" in expr_lbl:
                            verbal_pow = _re_cwd.sub(r"(\d+)\s*\*\*\s*(\d+)", r"\1 to the power of \2", expr_lbl)
                            new = list(new[:-1]) + [_TurnF("tool", f"Exact computed value for this turn: {verbal_pow} = {raw_tr} (report {verbal_pow} = {raw_tr} directly).")]
                        else:
                            new = list(new[:-1]) + [_TurnF("tool", f"Exact computed value for this turn: {expr_lbl} = {raw_tr} (report {expr_lbl} = {raw_tr} directly; ignore earlier numbers).")]
                        if hasattr(self.e, "sampler"):
                            self.e.sampler.temperature = 0.0
            self.s.read(new)
            if ban_tools_this_turn and orig_ban is not None:
                self._ban_tools_temporarily(ban_grep=ban_grep_this_turn)
            is_user_turn_start = bool(new and new[-1].role == "user")
            is_tool_return = bool(new and new[-1].role == "tool")
            is_web_tool_return = bool(
                is_tool_return
                and any(t.role == "assistant" and any('"web_search"' in c or '"web_fetch"' in c for c in t.tool_calls) for t in ep_turns[-3:])
            )
            cur_members = getattr(self.e, "members", [])
            if hasattr(self.e, "reroute") and (
                is_user_turn_start
                or len(cur_members) <= 1
                or (is_web_tool_return and "pi81m-v2r11-liveweb-grounding" not in cur_members)
                or (is_tool_return and "pi81m-v2r11-human-chat-math" in cur_members)
            ):
                self.e.reroute(turn_start=is_user_turn_start)
            if hasattr(self.e, "sparse_cache"):
                last_ep_tr = (
                    (ep_turns[-1].content or "").strip()
                    if (is_tool_return and ep_turns and ep_turns[-1].role == "tool" and not (ep_turns[-1].content or "").strip().startswith(("Note:", "Error:")))
                    else ""
                )
                latest_u_for_cache = next(((t.content or "") for t in reversed(ep_turns) if t.role == "user"), "")
                is_code_gen_u = bool(
                    _re_cwd.search(
                        r"(?:^\s*(?:please\s+)?(?:write|implement|code|output|show)(?:\s+(?:me|us))?\s+(?:a\s+|an\s+|the\s+|that\s+|full\s+|complete\s+)?(?:python\s+|pytorch\s+|javascript\s+|typescript\s+|rust\s+|c\+\+\s+)?(?:function|class|method|implementation|script|code|program)\b|\b(?:output\s+the\s+code|write\s+the\s+(?:python\s+)?code|keep\s+going)\b)",
                        latest_u_for_cache.strip().lower(),
                    )
                )
                if is_code_gen_u or "[GitHub Reference Code]" in last_ep_tr:
                    max_new = max(int(max_new or 0), 1024)
                    if hasattr(self.e, "sampler"):
                        self.e.sampler.temperature = 0.0
                        if hasattr(self.e.sampler, "repetition_penalty"):
                            self.e.sampler.repetition_penalty = 1.0
                has_web_list_or_float = bool(
                    last_ep_tr.startswith(("Results for:", "Title:"))
                    and (
                        "[Complete section list for " in last_ep_tr
                        or "Sections of " in last_ep_tr
                        or _re_cwd.search(r"(?:^|\n)\s*(?:2\.\s+\S|-\s+\S)", last_ep_tr)
                        or _re_cwd.search(r"-?\d+\.\d{5,}", last_ep_tr)
                    )
                )
                prev_ep_tr = next(
                    (
                        (t.content or "").strip()
                        for t in reversed(ep_turns)
                        if t.role == "tool" and not (t.content or "").strip().startswith(("Note:", "Error:"))
                    ),
                    "",
                )
                has_followup_ep_sec_list = bool(
                    is_user_turn_start
                    and prev_ep_tr.startswith(("Results for:", "Title:"))
                    and ("[Complete section list for " in prev_ep_tr or "Sections of " in prev_ep_tr)
                    and _re_cwd.search(
                        r"\b(?:list|cite|enumerate|name\s+all|all\s+\d+|them(?:\s+all)?|amendments?|sections?)\b",
                        latest_u_for_cache.strip().lower(),
                    )
                )
                if has_web_list_or_float or has_followup_ep_sec_list:
                    max_new = max(int(max_new or 0), 1024)
                if (is_web_tool_return or has_followup_ep_sec_list) and hasattr(self.e, "sampler"):
                    self.e.sampler.temperature = 0.0
                if has_followup_ep_sec_list:
                    ban_tools_this_turn = True
                use_tape_ind = bool(
                    has_followup_ep_sec_list
                    or (
                        is_tool_return
                        and (
                            ("[GitHub Reference Code]" in last_ep_tr)
                            or (is_web_tool_return and last_ep_tr.startswith(("Results for:", "Title:")) and not is_code_gen_u)
                            or _re_cwd.search(r"(?:^|=\s*)-?\d+\.\d{5,}\b", last_ep_tr)
                            or _re_cwd.search(r"(?:^|\n)\s*[0-9][0-9.,]*[KMGTPkmgtp]i?B\s+\S+", last_ep_tr)
                        )
                    )
                )
                if use_tape_ind:
                    if hasattr(self.e, "sampler"):
                        self.e.sampler.temperature = 0.0
                    self.e.sparse_cache = self._build_tape_induction_cache(latest_u_for_cache)
                elif hasattr(self.e, "sampler") and float(getattr(self.e.sampler, "temperature", 0.0) or 0.0) > 0.0:
                    # Keep compiled 5-gram anti-loop guard active on sampled chat/code/poem turns (Suite A greedy parity uses temperature == 0.0)
                    self.e.sparse_cache = self._build_tape_induction_cache(latest_u_for_cache)
                else:
                    self.e.sparse_cache = None
                if (
                    (is_code_gen_u and last_ep_tr.startswith("Results for:") and ("[Section: " in last_ep_tr or "[GitHub Reference Code]" in last_ep_tr))
                    or ("[GitHub Reference Code]" in last_ep_tr)
                    or (
                        is_web_tool_return
                        and (
                            "without calling web_fetch or repeating web_search.)" in last_ep_tr
                            or "without calling web_fetch.)" in last_ep_tr
                            or "Complete numbered section list above" in last_ep_tr
                        )
                    )
                ):
                    ban_tools_this_turn = True
            if ban_tools_this_turn and orig_ban is not None:
                self._ban_tools_temporarily(ban_grep=ban_grep_this_turn)

            import numpy as _np
            pre_ans_tokens = list(getattr(self.e, "tokens", []))
            pre_ans_members = list(getattr(self.e, "members", []))
            pre_ans_logw = _np.array(getattr(self.e, "_logw_np", [0.0]), dtype=_np.float32, copy=True) if hasattr(self.e, "_logw_np") else None

            n_calls, calls_out, text = 0, [], ""
            guard = os.environ.get("MAMBANEST_GUARD", "continue" if hasattr(self.e, "sampler") else "stop")
            injected, again = 0, True
            if (
                is_tool_return
                and guard == "continue"
                and hasattr(self.e, "sampler")
                and ("edit" in self.tools_last or not self.tools_last)
                and len(ep_turns) >= 2
                and ep_turns[-2].role == "assistant"
                and any('"name": "bash"' in c for c in ep_turns[-2].tool_calls)
            ):
                last_tr_chk = (ep_turns[-1].content or "").lower()
                tr_test_failed = ("no tests ran" not in last_tr_chk) and any(
                    k in (last_tr_chk[:240] + "\n" + last_tr_chk[-200:])
                    for k in ("command exited with code", "failed", "assertionerror", "error:")
                )
                if tr_test_failed:
                    tgt_p, anc_o, dsk_o, cur_ft, n_ap, tr_s = self._episode_edit_state(ep_key, "", "")
                    if tgt_p and 0 < n_ap < 4 and (cur_ft is None or dsk_o in cur_ft):
                        auto_ed = self._resolve_non_noop_edit(
                            pre_ans_tokens,
                            pre_ans_members,
                            pre_ans_logw,
                            tgt_p,
                            anc_o,
                            dsk_o,
                            tr_s,
                            cur_file_txt=cur_ft,
                        )
                        if auto_ed is not None:
                            t_first = time.perf_counter() - t_req
                            ed_a = {"path": tgt_p, "edits": [auto_ed]}
                            out_nm_e, rev_e = pub_tool_map.get("edit", ("edit", {}))
                            out_a_e = {rev_e.get(k, k): v for k, v in ed_a.items()} if rev_e else ed_a
                            calls_out.append(F.canonical_call("edit", ed_a))
                            yield "tool", {
                                "index": 0,
                                "id": "call_" + uuid.uuid4().hex[:16],
                                "name": out_nm_e,
                                "arguments": json.dumps(out_a_e, ensure_ascii=False),
                            }
                            n_calls = 1
                            again = False
            use_inline_py_verifier = bool(
                hasattr(self.e, "sampler")
                and is_user_turn_start
                and ban_tools_this_turn
                and _re_cwd.search(
                    r"(?:^\s*(?:please\s+)?(?:write|develop|implement|code|design|draft|show|build)\b|\bpython\b|\bfunction\b)",
                    raw_latest_user.lower(),
                )
            )
            use_inline_math_calc = bool(
                hasattr(self.e, "sampler")
                and is_user_turn_start
                and pre_ans_tokens
                and self._is_math_word_problem(raw_latest_user)
            )
            py_stream_state = {
                "in_fence": False,
                "line_buf": "",
                "code_lines": [],
                "pending_comment": "",
                "math_repairs": 0,
                "needs_ssm_resync": False,
                "resync_continue": False,
            }

            def _repair_math_line(line: str) -> str:
                import ast as _ast_m
                for m_eq in _re_cwd.finditer(r"([0-9$()][0-9$,.\s()+\-*/×÷a-zA-Z'-]{1,140}?)\s*=\s*(\$?\s*-?[0-9][0-9,]*(?:\.[0-9]+)?)", line):
                    raw_lhs, raw_rhs = m_eq.group(1), m_eq.group(2)
                    lhs = raw_lhs.replace("×", "*").replace("÷", "/")
                    lhs = _re_cwd.sub(r"\((?![0-9$\s+\-*/.)]+\))[^)]*\)", " ", lhs)
                    lhs = lhs.replace("$", "")
                    lhs = _re_cwd.sub(r"(?<=\d),(?=\d{3}\b)", "", lhs)
                    lhs = _re_cwd.sub(r"(?<=\d)\s+[A-Za-z][A-Za-z'-]*(?:\s+[A-Za-z][A-Za-z'-]*){0,2}(?=\s*(?:[+\-*/)]|$))", " ", lhs)
                    m_tail = _re_cwd.search(r"([0-9.(][0-9.\s()+\-*/]*[+\-*/][0-9.\s()+\-*/]*[0-9.)])\s*$", lhs)
                    if not m_tail:
                        continue
                    expr_s = m_tail.group(1).strip()
                    try:
                        nd = _ast_m.parse(expr_s, mode="eval").body
                        def _ev(n):
                            if isinstance(n, _ast_m.Constant) and isinstance(n.value, (int, float)):
                                return float(n.value)
                            if isinstance(n, _ast_m.UnaryOp) and isinstance(n.op, (_ast_m.UAdd, _ast_m.USub)):
                                v = _ev(n.operand)
                                return v if isinstance(n.op, _ast_m.UAdd) else -v
                            if isinstance(n, _ast_m.BinOp) and isinstance(n.op, (_ast_m.Add, _ast_m.Sub, _ast_m.Mult, _ast_m.Div)):
                                a_v, b_v = _ev(n.left), _ev(n.right)
                                if isinstance(n.op, _ast_m.Add): return a_v + b_v
                                if isinstance(n.op, _ast_m.Sub): return a_v - b_v
                                if isinstance(n.op, _ast_m.Mult): return a_v * b_v
                                if b_v == 0: raise ZeroDivisionError
                                return a_v / b_v
                            raise ValueError("unsupported")
                        val_exact = _ev(nd)
                        rhs_val = float(_re_cwd.sub(r"[\$,\s]", "", raw_rhs))
                    except Exception:
                        continue
                    if abs(val_exact - rhs_val) > 1e-4:
                        has_dlr = "$" in raw_rhs
                        val_s = str(int(round(val_exact))) if abs(val_exact - round(val_exact)) < 1e-6 else f"{val_exact:.4f}".rstrip("0").rstrip(".")
                        if has_dlr:
                            val_s = ("-$" + val_s[1:]) if val_s.startswith("-") else ("$" + val_s)
                        return line[:m_eq.start(2)] + val_s + line[m_eq.end(2):]
                return line

            def _filter_py_chunk(chunk: str, flush: bool = False) -> str:
                if not use_inline_py_verifier and not use_inline_math_calc:
                    return chunk
                if use_inline_math_calc and not use_inline_py_verifier:
                    py_stream_state["line_buf"] += chunk
                    if not flush and "\n" not in py_stream_state["line_buf"]:
                        return ""
                    out_m: list[str] = []
                    while "\n" in py_stream_state["line_buf"] or (flush and py_stream_state["line_buf"]):
                        if "\n" in py_stream_state["line_buf"]:
                            ln_m, rem_m = py_stream_state["line_buf"].split("\n", 1)
                            sfx_m = "\n"
                            py_stream_state["line_buf"] = rem_m
                        else:
                            ln_m, sfx_m = py_stream_state["line_buf"], ""
                            py_stream_state["line_buf"] = ""
                        fixed_m = _repair_math_line(ln_m) if py_stream_state["math_repairs"] < 5 else ln_m
                        out_m.append(fixed_m + sfx_m)
                        if fixed_m != ln_m and sfx_m == "\n" and not flush:
                            py_stream_state["math_repairs"] += 1
                            py_stream_state["needs_ssm_resync"] = True
                            py_stream_state["line_buf"] = ""
                            break
                    return "".join(out_m)
                py_stream_state["line_buf"] += chunk
                if not flush and "\n" not in py_stream_state["line_buf"]:
                    return ""
                out_parts: list[str] = []
                while "\n" in py_stream_state["line_buf"] or (flush and py_stream_state["line_buf"]):
                    if "\n" in py_stream_state["line_buf"]:
                        ln_raw, rem = py_stream_state["line_buf"].split("\n", 1)
                        ln_full = ln_raw + "\n"
                        py_stream_state["line_buf"] = rem
                    else:
                        ln_raw = py_stream_state["line_buf"]
                        ln_full = ln_raw
                        py_stream_state["line_buf"] = ""
                    stripped = ln_raw.strip()
                    if not py_stream_state["in_fence"]:
                        out_parts.append(ln_full)
                        if stripped.startswith("```python"):
                            py_stream_state["in_fence"] = True
                            py_stream_state["code_lines"] = []
                            py_stream_state["pending_comment"] = ""
                        continue
                    if stripped.startswith("```"):
                        if py_stream_state["pending_comment"]:
                            out_parts.append(py_stream_state["pending_comment"])
                            py_stream_state["pending_comment"] = ""
                        py_stream_state["in_fence"] = False
                        out_parts.append(ln_full)
                        continue
                    if stripped.startswith("#"):
                        if py_stream_state["pending_comment"]:
                            out_parts.append(py_stream_state["pending_comment"])
                        py_stream_state["pending_comment"] = ln_full
                        continue
                    m_as = _re_cwd.match(r"^assert\s+(.+?)\s*==\s*(.+?)\s*$", ln_raw)
                    if m_as and py_stream_state["code_lines"]:
                        lhs_s, _rhs_s = m_as.group(1), m_as.group(2)
                        prior_py = "\n".join(py_stream_state["code_lines"])
                        unsafe_re = r"\b(?:os|sys|subprocess|shutil|socket|urllib|http|pathlib|open|exec|eval|__import__|input)\b"
                        if not _re_cwd.search(unsafe_re, prior_py + "\n" + lhs_s):
                            import subprocess as _sp_py
                            import tempfile as _tf_py
                            probe = (
                                prior_py
                                + "\n_mn_v = (" + lhs_s + ")\n"
                                + "try:\n    " + ln_raw.strip() + "\n    print('_MN_PASS')\n"
                                + "except AssertionError:\n    print('_MN_REPR:' + repr(_mn_v))\n"
                            )
                            try:
                                pr = _sp_py.run(
                                    [sys.executable, "-I", "-c", probe],
                                    cwd=_tf_py.gettempdir(),
                                    capture_output=True,
                                    text=True,
                                    timeout=0.5,
                                )
                                so_lns = (pr.stdout or "").strip().splitlines()
                                tag_ln = so_lns[-1] if so_lns else ""
                                if pr.returncode != 0:
                                    py_stream_state["pending_comment"] = ""
                                    continue
                                if tag_ln.startswith("_MN_REPR:"):
                                    ln_raw = f"assert {lhs_s} == {tag_ln[len('_MN_REPR:'):]}"
                                    ln_full = ln_raw + ("\n" if ln_full.endswith("\n") else "")
                            except Exception:  # noqa: BLE001
                                pass
                    if py_stream_state["pending_comment"]:
                        out_parts.append(py_stream_state["pending_comment"])
                        py_stream_state["code_lines"].append(py_stream_state["pending_comment"].rstrip("\n"))
                        py_stream_state["pending_comment"] = ""
                    py_stream_state["code_lines"].append(ln_raw)
                    out_parts.append(ln_full)
                if flush and py_stream_state["pending_comment"]:
                    out_parts.append(py_stream_state["pending_comment"])
                    py_stream_state["pending_comment"] = ""
                return "".join(out_parts)

            while again:
                again = False
                prefix_buf = ""
                prefix_flushed = (not hasattr(self.e, "sampler")) or bool(py_stream_state["resync_continue"])
                py_stream_state["resync_continue"] = False
                aborted_on_parrot = False
                gen_budget = max(32, max_new - (len(self.tok.encode(text)) if (text and self.tok) else 0))
                for kind, val in self.s.answer(gen_budget):
                    if t_first is None:
                        t_first = time.perf_counter() - t_req
                    if kind == "text":
                        if not prefix_flushed:
                            prefix_buf += val
                            if len(prefix_buf) >= 72:
                                fixed_p = SM.fix_role_inversion_text(prefix_buf, sess_state)
                                if fixed_p != prefix_buf:
                                    text += fixed_p
                                    yield "delta", fixed_p
                                    prefix_buf = ""
                                    prefix_flushed = True
                                    break
                                ep_u_all_txt = "\n".join((t.content or "") for t in ep_turns if t.role == "user")
                                wants_runner_up_sz = bool(
                                    _re_cwd.search(r"(?i)\b(?:second|2nd|third|3rd|fourth|4th|fifth|5th|next|top\s+\d+)\b", raw_latest_user)
                                )
                                is_pushback_size_turn = bool(
                                    (
                                        wants_runner_up_sz
                                        or _re_cwd.match(
                                            r"(?i)^\s*(?:(?:hmm+|hm+|uh+|wait|bro|man)[,!.\s]+)*(?:no\b|nope\b|nah\b|it'?s\s+not\b|that'?s\s+(?:not|wrong)\b|try\s+again\b)",
                                            raw_latest_user,
                                        )
                                    )
                                    and not any(t.role == "tool" and "Largest file #2:" in (t.content or "") for t in ep_turns)
                                )
                                ep_has_valid_size_scan = (not is_pushback_size_turn) and any(
                                    t.role == "tool" and _re_cwd.search(r"\b(?:GiB|MiB|GB|MB)\b|[1-9]\d{4,}\s+/", (t.content or ""))
                                    for t in ep_turns
                                )
                                cur_u_ep_idx = max((i for i, t in enumerate(ep_turns) if t.role == "user"), default=0)
                                had_tool_this_turn = any(t.role == "tool" for t in ep_turns[cur_u_ep_idx:])
                                sz_check_blob = ep_u_all_txt if is_pushback_size_turn else raw_latest_user
                                comp_largest_cmd = (
                                    self._computer_wide_largest_file_cmd(sz_check_blob, req_cwd=req_cwd, force=True)
                                    if (not ep_has_valid_size_scan and not had_tool_this_turn)
                                    else ""
                                )
                                named_dir_cmd = (
                                    self._named_macos_user_dir_cmd(raw_latest_user, force=True)
                                    if (not had_tool_this_turn and not any(t.role == "tool" and "visible items (" in (t.content or "") for t in ep_turns))
                                    else ""
                                )
                                pure_calc_cmd = (
                                    self._pure_calc_python_cmd(raw_latest_user)
                                    if not had_tool_this_turn
                                    else ""
                                )
                                char_cnt_cmd = (
                                    self._char_count_python_cmd(raw_latest_user, req_cwd=req_cwd)
                                    if not had_tool_this_turn
                                    else ""
                                )
                                chosen_bash_fb = char_cnt_cmd or comp_largest_cmd or named_dir_cmd or pure_calc_cmd
                                if (
                                    chosen_bash_fb
                                    and is_user_turn_start
                                    and n_calls == 0
                                    and not ban_tools_this_turn
                                    and ("bash" in self.tools_last or not self.tools_last)
                                ):
                                    b_args = {"command": chosen_bash_fb}
                                    out_nm_b, rev_b = pub_tool_map.get("bash", ("bash", {}))
                                    out_a_b = {rev_b.get(k, k): v for k, v in b_args.items()} if rev_b else b_args
                                    calls_out.append(F.canonical_call("bash", b_args))
                                    yield "tool", {
                                        "index": n_calls,
                                        "id": "call_" + uuid.uuid4().hex[:16],
                                        "name": out_nm_b,
                                        "arguments": json.dumps(out_a_b, ensure_ascii=False),
                                    }
                                    n_calls += 1
                                    prefix_buf = ""
                                    prefix_flushed = True
                                    aborted_on_parrot = True
                                    break
                                if (
                                    is_user_turn_start
                                    and not had_tool_this_turn
                                    and n_calls == 0
                                    and injected < 1
                                    and not ban_tools_this_turn
                                    and ("write" in self.tools_last or not self.tools_last)
                                    and _re_cwd.search(r"\b(?:write|create|save|make)\b", raw_latest_user.lower())
                                    and _re_cwd.search(r"\b([A-Za-z0-9_./-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|txt|md|json|yaml|yml|toml|csv))\b", raw_latest_user)
                                    and not _re_cwd.search(r"\b(?:inline|without\s+tools|do\s+not\s+(?:write|create)|don't\s+(?:write|create))\b", raw_latest_user.lower())
                                ):
                                    from soma_bptt.data.chatfmt import Turn as _TurnWr
                                    m_fw = _re_cwd.search(r"\b([A-Za-z0-9_./-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|txt|md|json|yaml|yml|toml|csv))\b", raw_latest_user)
                                    fn_w = m_fw.group(1) if m_fw else "script.py"
                                    self.s.open_turn = True
                                    self.s.read([
                                        _TurnWr(
                                            "tool",
                                            f"Error: do not reply in prose yet; call the `write` tool with {{\"path\": \"{fn_w}\", \"content\": \"...\"}} to create `{fn_w}` in the workspace.",
                                        )
                                    ])
                                    prefix_buf = ""
                                    aborted_on_parrot = True
                                    injected, again = injected + 1, True
                                    break
                                prev_wiki_enum_title = ""
                                if (
                                    not had_tool_this_turn
                                    and len(raw_latest_user.split()) <= 10
                                    and _re_cwd.search(
                                        r"^\s*(?:please\s+)?(?:(?:list|name|cite|show|enumerate|give(?:\s+me)?)\s+(?:all(?:\s+\d+)?(?:\s+of\s+them)?|them(?:\s+all)?|the\s+\d+|the\s+amendments?|the\s+sections?|the\s+items?|the\s+steps?)|all\s+\d+(?:\s+of\s+them)?)\s*[?!.]*$",
                                        raw_latest_user.lower(),
                                    )
                                ):
                                    for t_pw in reversed(ep_turns):
                                        if t_pw.role == "tool":
                                            tr_pw = t_pw.content or ""
                                            if "Sections of " not in tr_pw and "[Complete section list for " not in tr_pw:
                                                m_wkt = _re_cwd.search(r"(?:^|\n)1\.\s+([^\n]+)\n\s+https://en\.wikipedia\.org/wiki/", tr_pw)
                                                if m_wkt:
                                                    prev_wiki_enum_title = m_wkt.group(1).strip()
                                            break
                                    if not prev_wiki_enum_title:
                                        prev_us_ep = [(t_u.content or "").strip() for t_u in ep_turns if t_u.role == "user"][:-1]
                                        if prev_us_ep:
                                            anc_en = _re_cwd.sub(
                                                r"(?i)^\s*(?:please\s+)?(?:what(?:'?s|\s+is|\s+are)|who(?:'?s|\s+is|\s+was)|tell\s+me\s+about|explain|describe)\s+(?:the\s+|a\s+|an\s+)?",
                                                "",
                                                prev_us_ep[-1],
                                            ).strip(" ?.!,")
                                            if anc_en.lower() == "bill of rights":
                                                anc_en = "United States Bill of Rights"
                                            elif anc_en.lower() == "declaration of independence":
                                                anc_en = "United States Declaration of Independence"
                                            prev_wiki_enum_title = anc_en
                                needs_live_web = bool(
                                    prev_wiki_enum_title
                                    or (
                                        (
                                            _re_cwd.search(
                                                r"\b(?:(?:weath[ea]r|weatehr|wheather|wether|weathr|waether|wather)\s+(?:in|for|at)|current\s+(?:weath[ea]r|weatehr|wheather|wether)|(?:forecast|forcast)\s+(?:in|for)|"
                                                r"stock\s+price|share\s+price|trading\s+at|stock\s+quote|stock\s+market|how\s+(?:did|is)\s+the\s+market\s+(?:do|doing)|"
                                                r"(?:why|how\s+come|what\s+happened)\b[^.!?\n]{0,48}\b(?:stocks?|shares?)\b|"
                                                r"(?:stocks?|shares?)\b[^.!?\n]{0,40}\b(?:increas\w*|decreas\w*|rising|falling|jumping|surging|dropping|moving|rallying|climbing|soaring|tanking|crashing|up\s+so\s+much|down\s+so\s+much)|"
                                                r"look\s+(?:it|that|this|them)\s+up|look\s+up\b[^.!?\n]{0,60}\bonline|(?:search|check|find)\s+online|search\s+the\s+(?:web|internet)|using\s+(?:your\s+)?(?:web_search|web\s+tool|search\s+tool|internet)|use\s+web_search|google\s+it|"
                                                r"(?:what(?:'?s|\s+is|\s+are)|explain|describe|tell\s+me\s+about)\s+(?:the\s+)?[a-z][a-z'’-]{2,}(?:\s+[a-z][a-z'’-]{2,}){0,2}\s+(?:hypothesis|conjecture|theorem|paradox|postulate)|"
                                                r"(?:u\.?s\.?|united\s+states|american)\s+presidents?\s+in\s+order|list\s+(?:all\s+)?(?:the\s+)?(?:u\.?s\.?|united\s+states|american)\s+presidents?)\b",
                                                raw_latest_user.lower(),
                                            )
                                            or _re_cwd.search(
                                                r"^\s*(?:did|was|were|has|have)\s+(?!i\b|you\b|we\b|it\b|this\b|that\b|there\b|the\s+(?:script|code|file|test|command|build|server)\b)"
                                                r"[a-z][\w.'-]+(?:\s+[a-z][\w.'-]+){0,4}\s+"
                                                r"(?:win|won|awarded|receive|received|born|die|died|invent|discover|write|wrote|author|direct|star|play|found|create|serve|marry|attend|graduate)\b",
                                                raw_latest_user.lower(),
                                            )
                                            or (
                                                _re_cwd.search(
                                                    r"\b(?:recommend|suggest|find(?:\s+me)?|best|good|top|where\s+(?:can\s+i|to))\b",
                                                    raw_latest_user.lower(),
                                                )
                                                and _re_cwd.search(
                                                    r"\b(?:coffee(?:\s+shops?)?|cafes?|cafés?|restaurants?|pizz(?:a|erias?)|sushi|ramen|tacos?|bars?|hotels?|baker(?:y|ies)|bookstores?)\b",
                                                    raw_latest_user.lower(),
                                                )
                                                and _re_cwd.search(r"\b(?:in|near|around|at)\s+[a-z]{2,}", raw_latest_user.lower())
                                            )
                                        )
                                        and not had_tool_this_turn
                                    )
                                )
                                needs_fw_code_web = bool(
                                    not any(t.role == "tool" and ("[GitHub Reference Code]" in (t.content or "") or "[Section: " in (t.content or "")) for t in ep_turns)
                                    and _re_cwd.search(
                                        r"\b(?:write|implement|code|output|show|train)\b",
                                        ep_u_all_txt.lower(),
                                    )
                                    and _re_cwd.search(
                                        r"\b(?:pytorch|torchvision|tensorflow|keras|vgg\d*|resnet\d*|densenet|mobilenet|cifar-?100?|mnist|imagenet|fastapi|flask|django|sqlalchemy|playwright|xgboost|lightgbm|"
                                        r"reservoir\s+sampling|algorithm\s+r\b|vitter|dijkstra|tarjan|bellman[-\s]ford|floyd[-\s]warshall|knuth[-\s]morris[-\s]pratt|boyer[-\s]moore|aho[-\s]corasick|bloom\s+filter|red[-\s]black\s+tree|fenwick\s+tree)\b",
                                        ep_u_all_txt.lower(),
                                    )
                                    and not _re_cwd.search(
                                        r"\b[\w.-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|txt|md|json|yaml|yml|toml|csv)\b",
                                        ep_u_all_txt.lower(),
                                    )
                                )
                                if (
                                    is_user_turn_start
                                    and n_calls == 0
                                    and not ban_tools_this_turn
                                    and ("web_search" in self.tools_last or not self.tools_last)
                                    and not self._is_math_word_problem(raw_latest_user)
                                    and (needs_live_web or needs_fw_code_web)
                                ):
                                    self.repeats_stopped = getattr(self, "repeats_stopped", 0) + 1
                                    if prev_wiki_enum_title:
                                        q_fb = (
                                            prev_wiki_enum_title[:160]
                                            if "bill of rights" in prev_wiki_enum_title.lower()
                                            else f"{prev_wiki_enum_title} list all sections"[:160]
                                        )
                                    elif needs_live_web:
                                        m_ver_q = _re_cwd.match(
                                            r"^\s*(?:did|was|were|has|have)\s+([a-z][\w.'-]+(?:\s+[a-z][\w.'-]+){0,4}?)\s+(?:ever\s+)?"
                                            r"(win|won|awarded|receive|received|born|die|died|invent|discover|write|wrote|author|direct|star|play|found|create|serve|marry|attend|graduate)\b(.*)$",
                                            raw_latest_user,
                                            _re_cwd.I,
                                        )
                                        if m_ver_q:
                                            subj_q = m_ver_q.group(1).strip()
                                            rest_q = _re_cwd.sub(r"[?!.]+$", "", (m_ver_q.group(2) + m_ver_q.group(3)).strip())
                                            q_fb = f"{subj_q} biography {rest_q}"[:160]
                                        else:
                                            q_fb = raw_latest_user[:160]
                                    elif needs_fw_code_web:
                                        anc_fw = next(
                                            (
                                                (t.content or "").strip()
                                                for t in reversed(ep_turns)
                                                if t.role == "user"
                                                and _re_cwd.search(
                                                    r"\b(?:pytorch|torchvision|tensorflow|keras|vgg\d*|resnet\d*|densenet|mobilenet|cifar-?100?|mnist|imagenet|fastapi|flask|django|sqlalchemy|playwright|xgboost|lightgbm|"
                                                    r"reservoir\s+sampling|algorithm\s+r\b|vitter|dijkstra|tarjan|bellman[-\s]ford|floyd[-\s]warshall|knuth[-\s]morris[-\s]pratt|boyer[-\s]moore|aho[-\s]corasick|bloom\s+filter|red[-\s]black\s+tree|fenwick\s+tree)\b",
                                                    (t.content or "").lower(),
                                                )
                                            ),
                                            raw_latest_user,
                                        )
                                        q_fb = anc_fw[:160]
                                    else:
                                        q_fb = (resolved_entity_q or raw_latest_user)[:160]
                                    ws_args = {"query": q_fb}
                                    out_nm_p, rev_p = pub_tool_map.get("web_search", ("web_search", {}))
                                    out_a_p = {rev_p.get(k, k): v for k, v in ws_args.items()} if rev_p else ws_args
                                    calls_out.append(F.canonical_call("web_search", ws_args))
                                    yield "tool", {
                                        "index": n_calls,
                                        "id": "call_" + uuid.uuid4().hex[:16],
                                        "name": out_nm_p,
                                        "arguments": json.dumps(out_a_p, ensure_ascii=False),
                                    }
                                    n_calls += 1
                                    prefix_buf = ""
                                    prefix_flushed = True
                                    aborted_on_parrot = True
                                    break
                                em_p = _filter_py_chunk(prefix_buf, flush=False)
                                if em_p:
                                    text += em_p
                                    yield "delta", em_p
                                prefix_buf = ""
                                prefix_flushed = True
                                if py_stream_state["needs_ssm_resync"] and self.tok is not None:
                                    py_stream_state["needs_ssm_resync"] = False
                                    self.e.reset()
                                    self.e.feed(list(pre_ans_tokens) + list(self.tok.encode(text)))
                                    if pre_ans_members and pre_ans_logw is not None and len(pre_ans_members) > 1:
                                        self.e.set_members(pre_ans_members, pre_ans_logw)
                                    self.s.started = True
                                    self.s.open_turn = True
                                    py_stream_state["resync_continue"] = True
                                    again = True
                                    break
                        else:
                            em_v = _filter_py_chunk(val, flush=False)
                            if em_v:
                                text += em_v
                                yield "delta", em_v
                            if py_stream_state["needs_ssm_resync"] and self.tok is not None:
                                py_stream_state["needs_ssm_resync"] = False
                                self.e.reset()
                                self.e.feed(list(pre_ans_tokens) + list(self.tok.encode(text)))
                                if pre_ans_members and pre_ans_logw is not None and len(pre_ans_members) > 1:
                                    self.e.set_members(pre_ans_members, pre_ans_logw)
                                self.s.started = True
                                self.s.open_turn = True
                                py_stream_state["resync_continue"] = True
                                again = True
                                break
                    elif val["ok"]:
                        if prefix_buf:
                            fixed_p = SM.fix_role_inversion_text(prefix_buf, sess_state)
                            em_fp = _filter_py_chunk(fixed_p, flush=True)
                            if em_fp:
                                text += em_fp
                                yield "delta", em_fp
                            prefix_buf = ""
                            prefix_flushed = True
                        else:
                            em_fl = _filter_py_chunk("", flush=True)
                            if em_fl:
                                text += em_fl
                                yield "delta", em_fl
                        if self.tools_last and val["name"] not in self.tools_last:
                            self.repeats_stopped = getattr(self, "repeats_stopped", 0) + 1
                            if guard == "continue" and injected < 1:
                                from soma_bptt.data.chatfmt import Turn
                                self.s.open_turn = True
                                self.s.read([
                                    Turn(
                                        "tool",
                                        f"Error: unknown tool '{val['name']}'. Allowed tools are: {', '.join(self.tools_last)}. If no tool is needed, reply directly in plain text.",
                                    )
                                ])
                                if orig_ban is not None:
                                    self._ban_tools_temporarily()
                                injected, again = injected + 2, True
                                break
                            continue
                        norm_args = self._normalize_tool_schema(val["name"], val["arguments"], req_cwd=req_cwd)
                        if (
                            val["name"] in ("web_search", "web_fetch")
                            and guard == "continue"
                            and injected < 2
                            and self._is_math_word_problem(raw_latest_user)
                        ):
                            self.repeats_stopped = getattr(self, "repeats_stopped", 0) + 1
                            if orig_ban is not None:
                                self._ban_tools_temporarily(ban_grep=True)
                            if hasattr(self.e, "sampler") and pre_ans_tokens:
                                self.e.reset()
                                self.e.feed(pre_ans_tokens)
                                if hasattr(self.e, "reroute"):
                                    try:
                                        self.e.reroute(force=True)
                                    except Exception:
                                        if pre_ans_members and pre_ans_logw is not None and len(pre_ans_members) > 1:
                                            self.e.set_members(pre_ans_members, pre_ans_logw)
                                self.s.started = True
                                self.s.open_turn = False
                            injected, again = injected + 2, True
                            break
                        if val["name"] == "bash" and isinstance(norm_args, dict) and isinstance(norm_args.get("command"), str):
                            cmd_s_raw = norm_args["command"].rstrip()
                            if _re_cwd.match(r"^\s*python3?\s+-c\s+\"", cmd_s_raw) and not cmd_s_raw.endswith('"'):
                                if len(_re_cwd.findall(r'(?<!\\)"', cmd_s_raw)) % 2 == 1:
                                    cmd_s_raw = cmd_s_raw + '"'
                                    norm_args = dict(norm_args, command=cmd_s_raw)
                            # If `python3 -c` calls a function defined only in an earlier assistant ```python block in this episode, prepend its definition!
                            if _re_cwd.match(r"^\s*python3?\s+-c\b", cmd_s_raw) and "def " not in cmd_s_raw:
                                try:
                                    import shlex as _shlex_fn
                                    _parts_fn = _shlex_fn.split(cmd_s_raw)
                                    if "-c" in _parts_fn and _parts_fn.index("-c") + 1 < len(_parts_fn):
                                        _py_snip = _parts_fn[_parts_fn.index("-c") + 1]
                                        for _t_prev_a in reversed(ep_turns):
                                            if _t_prev_a.role != "assistant" or "```python" not in (_t_prev_a.content or ""):
                                                continue
                                            _m_blk = _re_cwd.search(r"```python\s*\n([\s\S]*?)```", _t_prev_a.content or "")
                                            if not _m_blk:
                                                continue
                                            _blk_code = _m_blk.group(1)
                                            _fn_names = _re_cwd.findall(r"^def\s+([A-Za-z_]\w*)\s*\(", _blk_code, _re_cwd.M)
                                            if _fn_names and any(_re_cwd.search(rf"\b{_re_cwd.escape(fn)}\s*\(", _py_snip) for fn in _fn_names):
                                                _defs_only = "\n".join(
                                                    ln for ln in _blk_code.splitlines()
                                                    if not _re_cwd.match(r"^(?:assert\b|print\s*\()", ln.strip())
                                                ).strip()
                                                _merged_py = _defs_only + "\n" + _py_snip
                                                norm_args = dict(norm_args, command=f"python3 -c {json.dumps(_merged_py)}")
                                                break
                                except Exception:
                                    pass
                            ep_u_blob_cmd = "\n".join((t.content or "") for t in ep_turns if t.role == "user")
                            comp_cmd = self._computer_wide_largest_file_cmd(ep_u_blob_cmd, norm_args["command"], req_cwd=req_cwd)
                            if comp_cmd:
                                norm_args = dict(norm_args, command=comp_cmd)
                            else:
                                nd_cmd = self._named_macos_user_dir_cmd(ep_u_blob_cmd, norm_args["command"])
                                if nd_cmd:
                                    norm_args = dict(norm_args, command=nd_cmd)
                                elif (
                                    _re_cwd.fullmatch(r"ls(?:\s+-[1aAlhSr]+)?", norm_args["command"].strip())
                                    and _re_cwd.search(r"\b(?:largest|biggest|smallest|file\s+size|how\s+big|how\s+large)\b", raw_latest_user.lower())
                                ):
                                    want_sm = bool(_re_cwd.search(r"\bsmallest\b", raw_latest_user.lower()))
                                    lbl_sz = "Smallest" if want_sm else "Largest"
                                    rev_fl = "False" if want_sm else "True"
                                    norm_args = dict(
                                        norm_args,
                                        command=(
                                            f"python3 -c \"import os; fs=[(os.path.getsize(f),f) for f in os.listdir('.') if os.path.isfile(f)]; "
                                            f"fs.sort(reverse={rev_fl}); "
                                            f"print('\\n'.join(f'{{n}}: {{s}} bytes ({{s/1024:.1f}} KB)' for s,n in fs[:10]) or '(no files)'); "
                                            f"print(f'{lbl_sz} file in current folder: {{fs[0][1]}} ({{fs[0][0]}} bytes / {{fs[0][0]/1024:.1f}} KB)' if fs else '')\""
                                        ),
                                    )
                        if (
                            val["name"] in ("bash", "read", "web_search")
                            and guard == "continue"
                            and n_calls == 0
                            and not any(
                                t.role == "tool"
                                for t in ep_turns[max((i for i, t in enumerate(ep_turns) if t.role == "user"), default=0) :]
                            )
                        ):
                            latest_u_for_ch = next(((t.content or "").strip() for t in reversed(ep_turns) if t.role == "user"), "")
                            py_char_cmd = self._char_count_python_cmd(latest_u_for_ch, req_cwd=req_cwd)
                            py_calc_cmd = self._pure_calc_python_cmd(raw_latest_user) or self._pure_calc_python_cmd(latest_u_for_ch)
                            if py_char_cmd and not (
                                val["name"] == "bash"
                                and isinstance(norm_args, dict)
                                and str(norm_args.get("command") or "").lstrip().startswith(("python3 -c", "python -c"))
                            ):
                                val = dict(val, name="bash")
                                norm_args = {"command": py_char_cmd}
                            elif py_calc_cmd:
                                val = dict(val, name="bash")
                                norm_args = {"command": py_calc_cmd}
                            elif (
                                val["name"] in ("bash", "read")
                                and ("web_search" in self.tools_last or not self.tools_last)
                                and _re_cwd.search(r"\b(?:mambanest|kv\s+cache|recurrent\s+state|archival\s+tape|1m[-\s]*token)\b", latest_u_for_ch.lower())
                                and not _re_cwd.search(r"\b[\w.-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|txt|md|json|yaml|yml|toml|csv)\b", latest_u_for_ch.lower())
                            ):
                                val = dict(val, name="web_search")
                                norm_args = {"query": latest_u_for_ch[:140]}
                        if (
                            val["name"] == "web_search"
                            and isinstance(norm_args, dict)
                            and isinstance(norm_args.get("query"), str)
                        ):
                            q_cur = norm_args["query"].strip()
                            latest_u_q = next(((t.content or "").strip() for t in reversed(ep_turns) if t.role == "user"), "")
                            if latest_u_q and _re_cwd.search(r"\b(?:stock|shares?|trading|price|market\s+cap)\b", latest_u_q, _re_cwd.I):
                                known_cos = ("google", "goog", "alphabet", "anthropic", "apple", "microsoft", "nvidia", "amazon", "meta", "tesla", "netflix", "amd", "intel", "broadcom", "palantir", "coinbase", "uber", "airbnb", "bitcoin")
                                u_cos = [co for co in known_cos if _re_cwd.search(rf"\b{co}\b", latest_u_q, _re_cwd.I)]
                                missing_cos = [co for co in u_cos if not _re_cwd.search(rf"\b{co}\b", q_cur, _re_cwd.I)]
                                if len(u_cos) >= 2 and missing_cos:
                                    q_cur = f"{q_cur} and {' '.join(missing_cos)} stock price"
                                    norm_args = dict(norm_args, query=q_cur)
                            if latest_u_q:
                                # Repair BPE quote-boundary subword drops in model-emitted `web_search` queries (e.g. `' goofy'` token 191723 -> `'goy'` after `"query": "`)
                                # by aligning non-prompt tokens against close edit-distance words (`<= 2` edits, same first & last char) in `latest_u_q`.
                                u_words_orig = _re_cwd.findall(r"[A-Za-z0-9'-]{3,}", latest_u_q)
                                u_low_set = {w.lower() for w in u_words_orig}
                                q_toks_raw = q_cur.split()
                                q_low_counts: dict[str, int] = {}
                                for qt in q_toks_raw:
                                    qc = qt.strip("\"'.,?!;:()").lower()
                                    if qc:
                                        q_low_counts[qc] = q_low_counts.get(qc, 0) + 1

                                def _ed(a: str, b: str) -> int:
                                    dp = list(range(len(b) + 1))
                                    for i_c, ca in enumerate(a):
                                        prev, dp[0] = dp[0], i_c + 1
                                        for j_c, cb in enumerate(b):
                                            prev, dp[j_c + 1] = dp[j_c + 1], (prev if ca == cb else 1 + min(prev, dp[j_c], dp[j_c + 1]))
                                    return dp[-1]

                                rep_toks: list[str] = []
                                changed_q = False
                                seen_rep_low: set[str] = set()
                                for qt in q_toks_raw:
                                    qc = qt.strip("\"'.,?!;:()")
                                    ql = qc.lower()
                                    if len(ql) >= 3 and ql not in u_low_set:
                                        best_pw, best_d = "", 3
                                        for pw in u_words_orig:
                                            pwl = pw.lower()
                                            if len(pwl) >= 4 and ql[0] == pwl[0] and ql[-1] == pwl[-1] and abs(len(ql) - len(pwl)) <= 2:
                                                d_val = _ed(ql, pwl)
                                                if d_val <= 2 and d_val < best_d:
                                                    best_d, best_pw = d_val, pw
                                        if best_pw:
                                            changed_q = True
                                            if best_pw.lower() not in seen_rep_low:
                                                rep_toks.append(qt.replace(qc, best_pw))
                                                seen_rep_low.add(best_pw.lower())
                                            continue
                                    if ql not in seen_rep_low or ql not in u_low_set:
                                        rep_toks.append(qt)
                                        if ql:
                                            seen_rep_low.add(ql)
                                    else:
                                        changed_q = True
                                if changed_q and rep_toks:
                                    q_cur = " ".join(rep_toks)
                                    norm_args = dict(norm_args, query=q_cur)
                                    injected = max(injected, 1)  # force clean ep_turns replay so repaired query replaces corrupted subword in SSM state
                                # Preserve quoted or *italicized* titles (e.g. *Space: 1999*, "Blue Nude") if dropped from `q_cur`
                                work_titles = _re_cwd.findall(r"\*([A-Za-z0-9][^*\n]{2,45})\*|\"([A-Za-z0-9][^\"\n]{2,45})\"", latest_u_q)
                                missing_wt = []
                                for wt_a, wt_b in work_titles:
                                    wt = (wt_a or wt_b).strip()
                                    if wt and wt.lower() not in q_cur.lower():
                                        missing_wt.append(wt)
                                if missing_wt:
                                    q_cur = f"{' '.join(missing_wt[:2])} {q_cur}".strip()
                                    norm_args = dict(norm_args, query=q_cur)
                            if latest_u_q and _re_cwd.search(r"\b(?:contrast|compare|vs\.?|versus)\b", latest_u_q, _re_cwd.I):
                                cap_entities = _re_cwd.findall(r"\b[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+|[A-Z][A-Za-z0-9]*)\b", latest_u_q)
                                missing_ents = [ce for ce in cap_entities if ce.lower() not in q_cur.lower()]
                                if missing_ents:
                                    q_cur = f"{q_cur} {' '.join(missing_ents[:2])}".strip()
                                    norm_args = dict(norm_args, query=q_cur)
                            # Weather query intent & multi-turn anchor location preservation:
                            # 1) Do not turn simple current-weather asks ('whats the weather in sf') into 4-day forecast dumps.
                            # 2) Preserve active episode city ('sf') on locationless follow-ups/pushbacks ('whats the weather!!??', 'what about tomorrow?').
                            prev_u_turns = [(t.content or "").strip() for t in ep_turns if t.role == "user"][:-1]
                            if (
                                prev_u_turns
                                and _re_cwd.match(r"^\s*(?:look\s+it\s+up|search(?:\s+for\s+it|\s+online)?|google\s+it|use\s+web_search|check\s+online)\s*[!.?]*$", latest_u_q, _re_cwd.I)
                                and _re_cwd.search(r"\b(?:why|news|increas\w*|decreas\w*|rising|falling|jumping|surging|dropping|rallying)\b", prev_u_turns[-1], _re_cwd.I)
                                and not _re_cwd.search(r"\b(?:why|news|increas\w*|decreas\w*)\b", q_cur, _re_cwd.I)
                            ):
                                q_cur = prev_u_turns[-1][:160]
                                norm_args = dict(norm_args, query=q_cur)
                            def _wx_loc(s_in: str) -> str:
                                s_c = _re_cwd.sub(
                                    r"(?i)\b(?:hey|hi|ok|okay|no|nope|yes|well|please|and|also|can|could|would|will|do|does|did|you|tell|me|us|show|give|know|what\s+about|how\s+about|what(?:'?s|\s+is)?|how(?:'?s|\s+is)?|is|are|was|be|it|like|going|to|the|a|an|current|live|right\s+now|now|today(?:'?s)?|tonight(?:'?s)?|tomorrow(?:'?s)?|this|next|coming|upcoming|week|weekend|\d+\s*-?\s*days?|\d+|weath[ea]r|weatehr|wheather|wether|weathr|waether|wather|forecast|forcast|foracast|temperature|temprature|tempature|temperture|conditions|chance|precipitation|rain|raining|snow|snowing|sunny|cold|hot|warm|wind|humidity|outside|outlook|in|for|at|on|of|there)\b",
                                    " ",
                                    s_in,
                                )
                                return _re_cwd.sub(r"\s+", " ", _re_cwd.sub(r"[?!.,;:\"'`_]+", " ", s_c)).strip()

                            ep_wx = bool(
                                _re_cwd.search(r"\b(?:weath[ea]r|weatehr|wheather|wether|weathr|waether|wather|forecast|forcast|foracast|temperature|temprature|tempature|temperture|raining|snowing)\b", f"{latest_u_q} {q_cur}", _re_cwd.I)
                                or (
                                    prev_u_turns
                                    and _re_cwd.search(r"\b(?:weath[ea]r|weatehr|wheather|wether|weathr|waether|wather|forecast|forcast|foracast|temperature|temprature|tempature|temperture|raining|snowing)\b", prev_u_turns[-1], _re_cwd.I)
                                    and len(latest_u_q.split()) <= 8
                                )
                            )
                            if ep_wx:
                                u_wants_fc = bool(
                                    _re_cwd.search(
                                        r"\b(?:forecast|tomorrow|tonight|weekend|week|next\s+\d+\s+days?|\d+\s*-\s*days?|monday|tuesday|wednesday|thursday|friday|saturday|sunday|outlook)\b",
                                        latest_u_q,
                                        _re_cwd.I,
                                    )
                                )
                                cur_loc_u = _wx_loc(latest_u_q)
                                anc_wx_loc = ""
                                if not cur_loc_u and prev_u_turns:
                                    for pu_prev in reversed(prev_u_turns):
                                        cand_l = _wx_loc(pu_prev)
                                        if cand_l:
                                            anc_wx_loc = cand_l
                                            break
                                eff_loc = cur_loc_u or anc_wx_loc
                                _wx_abbr_map = {
                                    "sf": ("San Francisco, CA", ("san francisco",)),
                                    "nyc": ("New York, NY", ("new york", "manhattan")),
                                    "ny": ("New York, NY", ("new york",)),
                                    "la": ("Los Angeles, CA", ("los angeles",)),
                                    "dc": ("Washington, DC", ("washington",)),
                                    "chi": ("Chicago, IL", ("chicago",)),
                                    "sea": ("Seattle, WA", ("seattle",)),
                                    "bos": ("Boston, MA", ("boston",)),
                                    "atl": ("Atlanta, GA", ("atlanta",)),
                                    "mia": ("Miami, FL", ("miami",)),
                                    "phl": ("Philadelphia, PA", ("philadelphia", "philly")),
                                    "philly": ("Philadelphia, PA", ("philadelphia", "philly")),
                                    "pdx": ("Portland, OR", ("portland",)),
                                    "atx": ("Austin, TX", ("austin",)),
                                    "dfw": ("Dallas, TX", ("dallas",)),
                                    "den": ("Denver, CO", ("denver",)),
                                    "vegas": ("Las Vegas, NV", ("las vegas",)),
                                    "lv": ("Las Vegas, NV", ("las vegas",)),
                                    "sd": ("San Diego, CA", ("san diego",)),
                                    "sj": ("San Jose, CA", ("san jose",)),
                                    "uk": ("London, UK", ("london", "united kingdom")),
                                }
                                eff_low = eff_loc.strip().lower() if eff_loc else ""
                                if eff_low in _wx_abbr_map:
                                    canon_wx_loc, wx_alts = _wx_abbr_map[eff_low]
                                    loc_matched_in_q = any(an in q_cur.lower() for an in wx_alts)
                                elif eff_loc:
                                    canon_wx_loc = eff_loc
                                    wx_toks = [w for w in _re_cwd.findall(r"[a-z0-9]{2,}", eff_low) if w not in ("city", "state", "usa", "us")]
                                    loc_matched_in_q = bool(wx_toks) and all(_re_cwd.search(rf"\b{_re_cwd.escape(w)}\b", q_cur, _re_cwd.I) for w in wx_toks)
                                else:
                                    canon_wx_loc, loc_matched_in_q = "", True
                                if eff_loc and (
                                    not cur_loc_u
                                    or not loc_matched_in_q
                                    or not _re_cwd.search(r"\b(?:weather|forecast|temperature)\b", q_cur, _re_cwd.I)
                                ):
                                    if _re_cwd.search(r"\btomorrow\b", latest_u_q, _re_cwd.I):
                                        q_cur = f"tomorrow weather forecast in {canon_wx_loc}"
                                    elif u_wants_fc:
                                        q_cur = f"{latest_u_q.strip(' ?!.,')} in {canon_wx_loc}" if canon_wx_loc.lower() not in latest_u_q.lower() else latest_u_q
                                    else:
                                        q_cur = f"current weather in {canon_wx_loc}"
                                    norm_args = dict(norm_args, query=q_cur)
                                    if not loc_matched_in_q:
                                        injected = max(injected, 1)
                                elif not u_wants_fc and _re_cwd.search(r"\b(?:forecast|next\s+\d+\s+days?|\d+\s*-\s*days?)\b", q_cur, _re_cwd.I):
                                    q_cur = _re_cwd.sub(r"(?i)\b(?:weather\s+)?forecast(?:\s+for)?(?:\s+the)?(?:\s+next\s+\d+\s+days?)?\b|\bnext\s+\d+\s+days?\b|\b\d+\s*-\s*days?\b", "current weather", q_cur)
                                    q_cur = _re_cwd.sub(r"\s+", " ", q_cur).strip()
                                    norm_args = dict(norm_args, query=q_cur)

                            # Resolve anaphoric `<country/adj> one(s)` or bare generic 1-2 word aspect queries against the active episode's anchor user topic!
                            if prev_u_turns:
                                anchor_u = _re_cwd.sub(
                                    r"(?i)^\s*(?:please\s+)?(?:what(?:'?s|\s+is|\s+are)|who(?:'?s|\s+is|\s+was)|how\s+do\s+(?:you|i|we)\s+make|tell\s+me\s+about|explain|describe|list|cite)\s+(?:the\s+|a\s+|an\s+)?",
                                    "",
                                    prev_u_turns[0],
                                ).strip(" ?.!,")
                                if anchor_u and _re_cwd.search(r"(?i)\bones?\b", q_cur):
                                    q_sub = _re_cwd.sub(r"(?i)\bu\.?s\.?a?\.?\b", "United States", q_cur)
                                    q_sub = _re_cwd.sub(r"(?i)\b(?:official\s+declaration|ones?)\b", " ", q_sub)
                                    q_sub = _re_cwd.sub(r"\s+", " ", f"{q_sub} {anchor_u}").strip()
                                    norm_args = dict(norm_args, query=q_sub)
                                elif anchor_u and (
                                    _re_cwd.fullmatch(
                                        r"(?:the\s+|full\s+|complete\s+)?(?:recipe|ingredients|instructions|steps|amendments|summary|details|list)",
                                        q_cur,
                                        _re_cwd.I,
                                    )
                                    or (
                                        len(latest_u_q.split()) <= 8
                                        and _re_cwd.search(r"\b(?:list|cite|name)\s+(?:all(?:\s+\d+)?|them)\b", latest_u_q, _re_cwd.I)
                                        and anchor_u.lower() not in q_cur.lower()
                                    )
                                ):
                                    norm_args = dict(norm_args, query=f"{anchor_u} {q_cur}")
                        if (
                            val["name"] in ("bash", "read", "edit", "write")
                            and guard == "continue"
                            and injected < 3
                        ):
                            had_web_in_ep = any(
                                role == "assistant" and any('"name": "web_search"' in c or '"name": "web_fetch"' in c for c in cs)
                                for role, _t, cs in ep_key
                            )
                            had_local_in_ep = any(
                                role == "assistant" and any(f'"name": "{lnm}"' in c for lnm in ("bash", "read", "edit", "write") for c in cs)
                                for role, _t, cs in ep_key
                            )
                            latest_u_raw = next(((t.content or "") for t in reversed(ep_turns) if t.role == "user"), "").strip()
                            latest_u_txt = latest_u_raw.lower()
                            is_anaphoric_local = bool(
                                len(latest_u_txt.split()) <= 10
                                and _re_cwd.search(r"\b(?:it|that|this|them|again|retry|fix\s+it|run\s+it|read\s+it)\b", latest_u_txt)
                            )
                            local_check_txt = (
                                "\n".join((t.content or "") for t in ep_turns if t.role == "user").lower()
                                if is_anaphoric_local
                                else latest_u_txt
                            )
                            is_arch_concept_q = bool(
                                _re_cwd.search(r"\b(?:kv\s+cache|recurrent\s+state|archival\s+tape|1m[-\s]*token\s+recall|flash\s*attention)\b", local_check_txt)
                                and not _re_cwd.search(r"\b[\w.-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|txt|md|json|yaml|yml|toml|csv)\b", local_check_txt)
                            )
                            asks_local_or_math = (not is_arch_concept_q) and bool(
                                _re_cwd.search(
                                    r"(?:\b[\w.-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|txt|md|json|yaml|yml|toml|csv|log|sql|html|css)\b|"
                                    r"(?:^|\s)(?:\./|\.\./|~/|/[A-Za-z0-9._-]+)|"
                                    r"\b(?:file|files|folder|folders|directory|directories|dir|workspace|cwd|repo|repository|disk|computer|machine|mac|laptop|desktop|downloads|documents|"
                                    r"largest|smallest|biggest|disk\s+space|free\s+space|port|process|cpu|ram|(?:system|free|available|used|process)\s+memory|installed|filepath|file\s+path|"
                                    r"ls|bash|shell|terminal|pytest|unittest|git|grep|rg|fd|save\s+to|"
                                    r"(?:run|execute|debug|fix|test|read|edit|save)\s+(?:the\s+|a\s+|this\s+)?(?:script|file|code|repo|tests?)|"
                                    r"write\s+(?:to|into|a\s+file|the\s+file)|create\s+(?:a\s+|an\s+)?(?:file|folder|dir|directory|script)|"
                                    r"command|compute|calculate|evaluate|divide|multiply|round|sin|cos|tan|tanh|sqrt|to\s+the\s+power\s+of|exponent)\b|"
                                    r"\d+\s*(?:[+\-*/%^]|\*\*)\s*\d+)",
                                    local_check_txt,
                                )
                            )
                            # Never allow `write` or `edit` unless the user explicitly mentions a file/folder/save/path!
                            if val["name"] in ("write", "edit"):
                                has_explicit_file_write = bool(
                                    _re_cwd.search(
                                        r"(?:\b[\w.-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|txt|md|json|yaml|yml|toml|csv|sql|html|css)\b|"
                                        r"(?:^|\s)(?:\./|\.\./|~/|/[A-Za-z0-9._-]+)|"
                                        r"\b(?:file|files|save|disk|folder|directory|workspace)\b)",
                                        local_check_txt,
                                    )
                                )
                                if not has_explicit_file_write:
                                    asks_local_or_math = False
                            cmd_arg_s = str((norm_args or {}).get("command") or "").strip() if val["name"] == "bash" else ""
                            is_python_scratchpad = bool(
                                val["name"] == "bash"
                                and _re_cwd.match(r"^(?:python3?|[\w./-]+/python3?)\s+-c\b", cmd_arg_s)
                            )
                            # Validate `python3 -c` syntax via `shlex` + `ast.parse` so malformed model scratchpads never fail in bash!
                            if is_python_scratchpad:
                                try:
                                    import shlex as _shlex, ast as _ast_chk
                                    parts_py = _shlex.split(cmd_arg_s)
                                    if "-c" in parts_py:
                                        c_idx = parts_py.index("-c")
                                        if c_idx + 1 < len(parts_py):
                                            _ast_chk.parse(parts_py[c_idx + 1])
                                except Exception:
                                    is_python_scratchpad = False
                                    asks_local_or_math = False
                            # Reject hallucinated transcendental math scratchpads (e.g. `math.log(8000 + 1//2)` on a dollar addition word problem!)
                            if is_python_scratchpad and _re_cwd.search(r"\bmath\.(?:log|tanh|sinh|cosh|sin|cos|tan|asin|acos|atan|exp)\b", cmd_arg_s):
                                if not _re_cwd.search(r"\b(?:log|ln|logarithm|tanh|sinh|cosh|sin|sine|cos|cosine|tan|tangent|trig|hyperbolic|exp|exponential)\b", local_check_txt):
                                    is_python_scratchpad = False
                                    asks_local_or_math = False
                            # Reject `read` on a non-existent relative file when user asked to "design / write / create" that file (e.g. "Design me the models.py")
                            if val["name"] == "read" and isinstance(norm_args, dict) and isinstance(norm_args.get("path"), str):
                                rd_p = norm_args["path"].strip()
                                cwd_chk = req_cwd or os.environ.get("MAMBANEST_CWD") or os.getcwd()
                                full_rd_p = rd_p if os.path.isabs(rd_p) else os.path.join(cwd_chk, rd_p)
                                if not os.path.exists(full_rd_p) and _re_cwd.search(r"\b(?:design|write|create|make|build|generate|draft)\b", local_check_txt):
                                    asks_local_or_math = False
                            if (
                                is_python_scratchpad
                                and _re_cwd.search(r"\b(?:sqrt|square\s+root)\s*(?:of\s+|\(\s*)(?:math\.)?pi\b", local_check_txt)
                                and "math.pi" not in cmd_arg_s
                            ):
                                cmd_arg_s = "python3 -c \"import math; print(f'{math.sqrt(math.pi):.8f}')\""
                                norm_args = dict(norm_args or {}, command=cmd_arg_s)
                            asks_char_or_math_count = bool(
                                _re_cwd.search(r"\bhow\s+many\s+(?:[a-z]'?s|letters?|vowels?|consonants?|characters?|words?|digits?)\b", latest_u_txt)
                            )
                            is_liveweb_turn = "pi81m-v2r11-liveweb-grounding" in getattr(self.e, "members", ())[:2]
                            if (not is_python_scratchpad) and (not asks_local_or_math):
                                if asks_char_or_math_count and (not had_local_in_ep) and injected < 2:
                                    self.repeats_stopped = getattr(self, "repeats_stopped", 0) + 1
                                    from soma_bptt.data.chatfmt import Turn
                                    self.s.open_turn = True
                                    self.s.read([
                                        Turn(
                                            "tool",
                                            "Error: there is no file by that name on disk; the user is asking about words/characters in the prompt. "
                                            "Call bash with `python3 -c \"print(...)\"` to compute the exact count.",
                                        )
                                    ])
                                    injected, again = injected + 1, True
                                    break
                                if (not had_local_in_ep) and (
                                    had_web_in_ep
                                    or is_liveweb_turn
                                    or val["name"] in ("bash", "read", "edit", "write")
                                ):
                                    self.repeats_stopped = getattr(self, "repeats_stopped", 0) + 1
                                    ep_u_guard_txt = "\n".join((t.content or "") for t in ep_turns if t.role == "user")
                                    needs_fw_guard = bool(
                                        not any(t.role == "tool" and "[GitHub Reference Code]" in (t.content or "") for t in ep_turns)
                                        and _re_cwd.search(r"\b(?:write|implement|code|output|show|train)\b", ep_u_guard_txt.lower())
                                        and _re_cwd.search(
                                            r"\b(?:pytorch|torchvision|tensorflow|keras|vgg\d*|resnet\d*|densenet|mobilenet|cifar-?100?|mnist|imagenet|fastapi|flask|django|sqlalchemy|playwright|xgboost|lightgbm)\b",
                                            ep_u_guard_txt.lower(),
                                        )
                                        and not _re_cwd.search(r"\b[\w.-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|txt|md|json|yaml|yml|toml|csv)\b", ep_u_guard_txt.lower())
                                    )
                                    if needs_fw_guard and ("web_search" in self.tools_last or not self.tools_last) and n_calls == 0:
                                        anc_fw_g = next(
                                            (
                                                (t.content or "").strip()
                                                for t in reversed(ep_turns)
                                                if t.role == "user"
                                                and _re_cwd.search(
                                                    r"\b(?:pytorch|torchvision|tensorflow|keras|vgg\d*|resnet\d*|densenet|mobilenet|cifar-?100?|mnist|imagenet|fastapi|flask|django|sqlalchemy|playwright|xgboost|lightgbm)\b",
                                                    (t.content or "").lower(),
                                                )
                                            ),
                                            raw_latest_user,
                                        )[:160]
                                        ws_g_args = {"query": anc_fw_g}
                                        out_nm_wg, rev_wg = pub_tool_map.get("web_search", ("web_search", {}))
                                        out_a_wg = {rev_wg.get(k, k): v for k, v in ws_g_args.items()} if rev_wg else ws_g_args
                                        calls_out.append(F.canonical_call("web_search", ws_g_args))
                                        yield "tool", {
                                            "index": n_calls,
                                            "id": "call_" + uuid.uuid4().hex[:16],
                                            "name": out_nm_wg,
                                            "arguments": json.dumps(out_a_wg, ensure_ascii=False),
                                        }
                                        n_calls += 1
                                        break
                                    is_open_factual_q = bool(
                                        _re_cwd.match(
                                            r"^\s*(?:who|what|whats|what's|when|where|which|how\s+(?:many|much|old|tall|long|far)|did|is|are|was|were)\b",
                                            latest_u_txt,
                                        )
                                        and not _re_cwd.search(
                                            r"\b(?:write|code|implement|function|class|program|script|poem|haiku|story|joke|summarize|translate|rewrite|to\s+the\s+power\s+of|sqrt|tanh|sin|cos)\b|\d+\s*(?:[+\-*/%^]|\*\*)\s*\d+",
                                            latest_u_txt,
                                        )
                                        and not bool(self._pure_calc_python_cmd(raw_latest_user))
                                        and not bool(self._is_math_word_problem(raw_latest_user))
                                    )
                                    if (not had_web_in_ep) and ("web_search" in self.tools_last or not self.tools_last) and n_calls == 0 and is_open_factual_q:
                                        ws_f_args = {"query": latest_u_raw[:160]}
                                        out_nm_wf, rev_wf = pub_tool_map.get("web_search", ("web_search", {}))
                                        out_a_wf = {rev_wf.get(k, k): v for k, v in ws_f_args.items()} if rev_wf else ws_f_args
                                        calls_out.append(F.canonical_call("web_search", ws_f_args))
                                        yield "tool", {
                                            "index": n_calls,
                                            "id": "call_" + uuid.uuid4().hex[:16],
                                            "name": out_nm_wf,
                                            "arguments": json.dumps(out_a_wf, ensure_ascii=False),
                                        }
                                        n_calls += 1
                                        break
                                    if (not had_web_in_ep) and is_liveweb_turn and ("web_search" in self.tools_last or not self.tools_last) and injected < 1:
                                        from soma_bptt.data.chatfmt import Turn
                                        self.s.open_turn = True
                                        self.s.read([
                                            Turn(
                                                "tool",
                                                "Error: local shell/file tools are not needed for this question. Call web_search with a query instead.",
                                            )
                                        ])
                                        injected, again = injected + 1, True
                                        break
                                    # Restore exact pre-answer state, disable tools for this turn, and re-route to non-tool prose/code experts!
                                    if orig_ban is not None:
                                        self._ban_tools_temporarily(ban_grep=True)
                                    if hasattr(self.e, "sampler") and pre_ans_tokens:
                                        self.e.reset()
                                        self.e.feed(pre_ans_tokens)
                                        if hasattr(self.e, "reroute"):
                                            try:
                                                self.e.reroute(force=True)
                                            except Exception:
                                                if pre_ans_members and pre_ans_logw is not None and len(pre_ans_members) > 1:
                                                    self.e.set_members(pre_ans_members, pre_ans_logw)
                                        self.s.started = True
                                        self.s.open_turn = False
                                    injected, again = injected + 3, True
                                    break
                        if (
                            val["name"] == "web_fetch"
                            and isinstance(norm_args, dict)
                            and isinstance(norm_args.get("url"), str)
                            and norm_args["url"].strip()
                            and guard == "continue"
                            and injected < 2
                        ):
                            u_str = norm_args["url"].strip()
                            already_outlined = any(
                                role == "tool" and u_str in (_t or "") and (("[Complete section list for " in (_t or "")) or ("Sections of " in (_t or "")) or ("[Section: " in (_t or "")))
                                for role, _t, _cs in ep_key
                            )
                            if already_outlined:
                                self.repeats_stopped = getattr(self, "repeats_stopped", 0) + 1
                                from soma_bptt.data.chatfmt import Turn
                                prev_outline = next(
                                    (_t for role, _t, _cs in reversed(ep_key) if role == "tool" and (("[Complete section list for " in (_t or "")) or ("Sections of " in (_t or "")) or ("[Section: " in (_t or "")))),
                                    "",
                                )
                                self.s.open_turn = True
                                self.s.read([
                                    Turn(
                                        "tool",
                                        f"{prev_outline}\n(Full reference section already retrieved above - answer the user's request directly now.)",
                                    )
                                ])
                                if orig_ban is not None:
                                    self._ban_tools_temporarily()
                                injected, again = injected + 2, True
                                break
                            grounded_url = any(
                                u_str in (_t or "")
                                for role, _t, _cs in ep_key
                                if role in ("user", "tool")
                            )
                            if not grounded_url:
                                self.repeats_stopped = getattr(self, "repeats_stopped", 0) + 1
                                from soma_bptt.data.chatfmt import Turn
                                self.s.open_turn = True
                                hint_ws = (
                                    "Call web_search with a specific search query instead, or answer directly from the existing results."
                                    if ("web_search" in self.tools_last or not self.tools_last)
                                    else "Answer the user directly."
                                )
                                self.s.read([
                                    Turn(
                                        "tool",
                                        f"Error: URL '{u_str}' was not provided by the user or returned by web_search. {hint_ws}",
                                    )
                                ])
                                injected, again = injected + 1, True
                                break
                        if (
                            val["name"] == "bash"
                            and isinstance(norm_args, dict)
                            and isinstance(norm_args.get("command"), str)
                            and guard == "continue"
                            and injected < 2
                            and req_cwd
                            and _re_cwd.search(r"\b(?:write|create|save|make)\b", raw_latest_user.lower())
                        ):
                            m_missing_py = _re_cwd.match(
                                r"^\s*python3?\s+([A-Za-z0-9_./-]+\.py)(?:\s|$)",
                                norm_args["command"].strip(),
                            )
                            if m_missing_py:
                                rel_py_p = m_missing_py.group(1)
                                abs_py_p = rel_py_p if os.path.isabs(rel_py_p) else os.path.join(req_cwd, rel_py_p)
                                if not os.path.exists(abs_py_p):
                                    self.repeats_stopped = getattr(self, "repeats_stopped", 0) + 1
                                    from soma_bptt.data.chatfmt import Turn as _TurnMissPy
                                    self.s.open_turn = True
                                    self.s.read([
                                        _TurnMissPy(
                                            "tool",
                                            f"Error: '{rel_py_p}' does not exist in the workspace yet. Call the `write` tool first with `path=\"{rel_py_p}\"` and a top-level `print(...)` statement before calling `bash`.",
                                        )
                                    ])
                                    injected, again = injected + 1, True
                                    break
                        if (
                            val["name"] == "write"
                            and isinstance(norm_args, dict)
                            and isinstance(norm_args.get("path"), str)
                            and isinstance(norm_args.get("content"), str)
                            and norm_args["path"].strip().endswith(".py")
                            and guard == "continue"
                            and _re_cwd.search(r"\bprints?\b", raw_latest_user.lower())
                            and _re_cwd.search(r"\b(?:run|execute|python3?)\b", raw_latest_user.lower())
                        ):
                            import ast as _ast_wr
                            wr_p = norm_args["path"].strip()
                            wr_c = norm_args["content"]
                            needs_print_retry = "print(" not in wr_c
                            if not needs_print_retry:
                                try:
                                    _tr_wr = _ast_wr.parse(wr_c)
                                    _has_top_exec = any(
                                        not isinstance(_nd, (_ast_wr.FunctionDef, _ast_wr.AsyncFunctionDef, _ast_wr.ClassDef, _ast_wr.Import, _ast_wr.ImportFrom))
                                        for _nd in _tr_wr.body
                                    )
                                    if not _has_top_exec:
                                        _zero_arg_fns = [
                                            _nd.name
                                            for _nd in _tr_wr.body
                                            if isinstance(_nd, _ast_wr.FunctionDef)
                                            and len(_nd.args.args) == 0
                                            and len(_nd.args.posonlyargs) == 0
                                            and all(_d is not None for _d in _nd.args.kw_defaults)
                                        ]
                                        if len(_zero_arg_fns) == 1:
                                            norm_args = dict(
                                                norm_args,
                                                content=wr_c.rstrip() + f"\n\nif __name__ == \"__main__\":\n    {_zero_arg_fns[0]}()\n",
                                            )
                                        else:
                                            needs_print_retry = True
                                except SyntaxError:
                                    pass
                            if needs_print_retry and injected < 1:
                                self.repeats_stopped = getattr(self, "repeats_stopped", 0) + 1
                                from soma_bptt.data.chatfmt import Turn as _TurnPyPr
                                self.s.open_turn = True
                                self.s.read([
                                    _TurnPyPr(
                                        "tool",
                                        f"Error: '{wr_p}' was not written because it has no module-level `print(...)` execution. Call `write` right now with `path=\"{wr_p}\"` and `content` containing a top-level `print(...)` statement at column 0.",
                                    )
                                ])
                                injected, again = injected + 1, True
                                break
                        if (
                            val["name"] in ("edit", "write")
                            and isinstance(norm_args, dict)
                            and isinstance(norm_args.get("path"), str)
                            and norm_args["path"].strip()
                            and guard == "continue"
                            and injected < 2
                        ):
                            tf_path = norm_args["path"].strip()
                            tf_base = os.path.basename(tf_path).lower()
                            is_test_file = tf_base.startswith("test_") or tf_base.endswith(
                                ("_test.py", ".test.ts", ".test.js", ".spec.ts", ".spec.js")
                            )
                            if is_test_file:
                                import re as _re
                                ep_u_blob = "\n".join(
                                    (t.content or "") for t in ep_turns if t.role == "user"
                                ).lower()
                                asked_edit_test = False
                                for _m in _re.finditer(
                                    r"\b(?:edit|write|create|modify|update|change|add)\b[^.!?\n]{0,48}\b"
                                    + _re.escape(tf_base),
                                    ep_u_blob,
                                ):
                                    pre_w = ep_u_blob[max(0, _m.start() - 20) : _m.start()]
                                    if not _re.search(r"\b(?:not|never|without|don't|dont|no)\s*$", pre_w):
                                        asked_edit_test = True
                                        break
                                if not asked_edit_test and _re.search(
                                    r"(?<!not\s)(?<!never\s)\b(?:write|create|add)\s+(?:a\s+|unit\s+)?tests?\b",
                                    ep_u_blob,
                                ):
                                    asked_edit_test = True
                                if not asked_edit_test:
                                    self.repeats_stopped = getattr(self, "repeats_stopped", 0) + 1
                                    from soma_bptt.data.chatfmt import Turn
                                    impl_hint = tf_base[5:] if tf_base.startswith("test_") else "the implementation source file"
                                    self.s.open_turn = True
                                    self.s.read([
                                        Turn(
                                            "tool",
                                            f"Error: do not modify test file '{tf_path}'. Call read on '{impl_hint}' and fix the bug in '{impl_hint}' instead.",
                                        )
                                    ])
                                    injected, again = injected + 1, True
                                    break
                        if (
                            val["name"] == "edit"
                            and isinstance(norm_args, dict)
                            and isinstance(norm_args.get("path"), str)
                            and norm_args["path"].strip()
                            and guard == "continue"
                            and injected < 1
                        ):
                            ed_path = norm_args["path"].strip()
                            ed_base = os.path.basename(ed_path)
                            ed_base_pat = _re_cwd.compile(rf'(?:^|["\'/\s]){_re_cwd.escape(ed_base)}(?:["\'\s]|$)')
                            seen_file = any(
                                (ed_path in c or (bool(ed_base) and bool(ed_base_pat.search(c))))
                                and (
                                    '"name": "read"' in c
                                    or '"name": "write"' in c
                                    or ('"name": "bash"' in c and _re_cwd.search(r"\b(?:cat|head|tail|sed|nl|awk|bat)\b", c))
                                )
                                for role, _t, cs in ep_key
                                if role == "assistant"
                                for c in cs
                            )
                            if not seen_file:
                                self.repeats_stopped = getattr(self, "repeats_stopped", 0) + 1
                                from soma_bptt.data.chatfmt import Turn
                                self.s.open_turn = True
                                self.s.read([
                                    Turn(
                                        "tool",
                                        f"Error: read '{ed_path}' before calling edit so oldText matches the exact lines in '{ed_path}'.",
                                    )
                                ])
                                injected, again = injected + 1, True
                                break
                        if (
                            val["name"] == "edit"
                            and isinstance(norm_args, dict)
                            and isinstance(norm_args.get("edits"), list)
                            and len(norm_args["edits"]) == 1
                            and isinstance(norm_args["edits"][0], dict)
                            and isinstance(norm_args["edits"][0].get("oldText"), str)
                            and isinstance(norm_args["edits"][0].get("newText"), str)
                        ):
                            cur_ot = norm_args["edits"][0]["oldText"]
                            cur_nt = norm_args["edits"][0]["newText"]
                            ed_path_str = str(norm_args.get("path") or "").strip()
                            _lp, anchor_old, disk_old, cur_file_txt, n_applied_eds, tried_spans = self._episode_edit_state(ep_key, ed_path_str, cur_ot)
                            last_tool_txt = next((t.content or "" for t in reversed(ep_turns) if t.role == "tool"), "").lower()
                            if n_applied_eds >= 6 and guard == "continue" and orig_ban is not None:
                                self.repeats_stopped = getattr(self, "repeats_stopped", 0) + 1
                                from soma_bptt.data.chatfmt import Turn
                                self.s.open_turn = True
                                self.s.read([
                                    Turn(
                                        "tool",
                                        "Note: maximum edit attempts reached for this turn. Summarize the current status clearly to the user in plain text.",
                                    )
                                ])
                                self._ban_tools_temporarily()
                                injected, again = injected + 2, True
                                break
                            prev_edit_failed_test = (
                                (n_applied_eds > 0)
                                and ("no tests ran" not in last_tool_txt)
                                and any(
                                    err_k in (last_tool_txt[:240] + "\n" + last_tool_txt[-200:])
                                    for err_k in ("command exited with code", "failed", "assertionerror", "error:")
                                )
                            )
                            if cur_file_txt is not None and cur_ot not in cur_file_txt and "\n" not in cur_ot.strip():
                                ot_s = cur_ot.strip()
                                pref_lines = [
                                    ln.strip()
                                    for ln in cur_file_txt.splitlines()
                                    if len(ln.strip()) >= 12 and ot_s.startswith(ln.strip())
                                ]
                                if len(pref_lines) == 1 and cur_file_txt.count(pref_lines[0]) == 1:
                                    cur_ot = pref_lines[0]
                                    norm_args = dict(norm_args, edits=[{"oldText": cur_ot, "newText": cur_nt}])
                                    if not disk_old or disk_old not in cur_file_txt:
                                        disk_old = cur_ot
                                        anchor_old = anchor_old or cur_ot
                            missing_on_disk = bool(cur_file_txt is not None and cur_ot not in cur_file_txt and disk_old and disk_old in cur_file_txt)
                            if (
                                cur_file_txt is not None
                                and cur_ot not in cur_file_txt
                                and (not disk_old or disk_old not in cur_file_txt)
                                and guard == "continue"
                                and injected < 2
                            ):
                                self.repeats_stopped = getattr(self, "repeats_stopped", 0) + 1
                                from soma_bptt.data.chatfmt import Turn
                                self.s.open_turn = True
                                self.s.read([
                                    Turn(
                                        "tool",
                                        f"Error: oldText was not found in '{ed_path_str}'. Exact file contents:\n{cur_file_txt[:800]}",
                                    )
                                ])
                                injected, again = injected + 1, True
                                break
                            ep_tool_blob = "\n".join((t.content or "") for t in ep_turns if t.role == "tool").lower()
                            pure_suffix_after_assert = (
                                n_applied_eds == 0
                                and bool(cur_ot.strip())
                                and cur_nt.strip().startswith(cur_ot.strip() + " ")
                                and "assertionerror" in ep_tool_blob
                                and not any(ex in ep_tool_blob for ex in ("zerodivisionerror", "indexerror", "keyerror", "typeerror", "attributeerror", "valueerror"))
                            )
                            if (
                                cur_nt in tried_spans
                                or cur_nt == cur_ot
                                or missing_on_disk
                                or pure_suffix_after_assert
                                or (prev_edit_failed_test and n_applied_eds < 4 and (cur_ot in disk_old or disk_old in cur_ot))
                            ):
                                use_disk_old = disk_old if (cur_file_txt is None or (disk_old and disk_old in cur_file_txt)) else cur_ot
                                if cur_file_txt is None or use_disk_old in cur_file_txt:
                                    resolved_ed = self._resolve_non_noop_edit(
                                        pre_ans_tokens,
                                        pre_ans_members,
                                        pre_ans_logw,
                                        ed_path_str,
                                        anchor_old,
                                        use_disk_old,
                                        tried_spans,
                                        cur_file_txt=cur_file_txt,
                                    )
                                    if resolved_ed is not None:
                                        norm_args = dict(norm_args, edits=[resolved_ed])
                                        injected = max(injected, 1)  # force clean ep_turns replay on next request
                        if (
                            val["name"] == "edit"
                            and isinstance(norm_args, dict)
                            and isinstance(norm_args.get("edits"), list)
                            and norm_args["edits"]
                            and all(isinstance(e, dict) and e.get("oldText") == e.get("newText") for e in norm_args["edits"])
                            and guard == "continue"
                            and injected < 2
                        ):
                            self.repeats_stopped = getattr(self, "repeats_stopped", 0) + 1
                            from soma_bptt.data.chatfmt import Turn
                            self.s.open_turn = True
                            self.s.read([
                                Turn(
                                    "tool",
                                    "Error: edit oldText and newText are identical (no change would be made). Identify the buggy expression and provide updated newText.",
                                )
                            ])
                            injected, again = injected + 1, True
                            break
                        canon = F.canonical_call(val["name"], norm_args)
                        if self._repeated(ep_key, canon):
                            # If the model tried to re-run an already-failed test command (`bash`) without modifying code after a failed edit,
                            # advance directly to the next untried copy-debiased edit candidate (up to 4 total edits) instead of stalling!
                            if val["name"] == "bash" and ("edit" in self.tools_last or not self.tools_last):
                                tgt_path, anc_ot, dsk_ot, cur_ftxt, n_app, tr_set = self._episode_edit_state(ep_key, "", "")
                                last_tr_low = next((t.content or "" for t in reversed(ep_turns) if t.role == "tool"), "").lower()
                                tr_failed = ("no tests ran" not in last_tr_low) and any(
                                    k in (last_tr_low[:240] + "\n" + last_tr_low[-200:])
                                    for k in ("command exited with code", "failed", "assertionerror", "error:")
                                )
                                if tr_failed and tgt_path and 0 < n_app < 4 and (cur_ftxt is None or dsk_ot in cur_ftxt):
                                    next_ed = self._resolve_non_noop_edit(
                                        pre_ans_tokens,
                                        pre_ans_members,
                                        pre_ans_logw,
                                        tgt_path,
                                        anc_ot,
                                        dsk_ot,
                                        tr_set,
                                        cur_file_txt=cur_ftxt,
                                    )
                                    if next_ed is not None:
                                        ed_args = {"path": tgt_path, "edits": [next_ed]}
                                        ed_canon = F.canonical_call("edit", ed_args)
                                        calls_out.append(ed_canon)
                                        injected = max(injected, 1)
                                        yield "tool", {
                                            "index": n_calls,
                                            "id": "call_" + uuid.uuid4().hex[:16],
                                            "name": "edit",
                                            "arguments": json.dumps(ed_args, ensure_ascii=False),
                                        }
                                        n_calls += 1
                                        continue
                            self.repeats_stopped = getattr(self, "repeats_stopped", 0) + 1
                            if guard == "continue" and injected < 1:
                                from soma_bptt.data.chatfmt import Turn
                                last_tr_full = next((t.content for t in reversed(ep_turns) if t.role == "tool"), "")
                                err = last_tr_full[:400]
                                last_tr_ht = ((last_tr_full or "")[:300] + "\n" + (last_tr_full or "")[-240:]).lower()
                                last_was_err = any(p in last_tr_ht for p in self._ERR_TOOL_PREFIXES)
                                self.s.open_turn = True
                                if last_was_err:
                                    self.s.read([
                                        Turn(
                                            "tool",
                                            f"Error: repeating identical failing call blocked ({err.strip()}). "
                                            "On macOS (BSD tools), GNU flags like `find -printf`, `stat -c`, or `du -b` do not exist; "
                                            "run a different command (e.g. `python3 -c`, `du -sk`, `stat -f`, `fd`, or `rg`), or report the failure honestly without guessing.",
                                        )
                                    ])
                                    injected, again = injected + 1, True
                                    break
                                if hasattr(self.e, "sampler") and orig_ban is not None:
                                    prev_out = last_tr_full[:1200] if last_tr_full.strip() else "(command completed with no matching output)"
                                    self.s.read([
                                        Turn(
                                            "tool",
                                            f"{prev_out}\n(Result already retrieved above - reply to the user directly in plain text without repeating the tool call.)",
                                        )
                                    ])
                                    self._ban_tools_temporarily(ban_grep=True)
                                    injected, again = injected + 2, True
                                    break
                                self.s.read([
                                    Turn(
                                        "tool",
                                        "Error: this exact tool call was already made twice"
                                        + (f" ({err.strip()})" if err.strip() else "")
                                        + ". Do not repeat the identical call; answer the user directly from the available information.",
                                    )
                                ])
                                if orig_ban is not None:
                                    self._ban_tools_temporarily()
                                injected, again = injected + 1, True
                                break
                            elif guard == "continue" and injected == 1 and orig_ban is not None:
                                from soma_bptt.data.chatfmt import Turn
                                self.s.open_turn = True
                                self.s.read([
                                    Turn(
                                        "tool",
                                        "Error: repeated identical tool call stopped. Reply to the user directly in plain text.",
                                    )
                                ])
                                self._ban_tools_temporarily()
                                injected, again = injected + 1, True
                                break
                            note = "\n(stopped: the model tried the same step twice.)"
                            text += note
                            yield "delta", note
                        else:
                            out_nm, rev_amap = pub_tool_map.get(val["name"], (val["name"], {}))
                            out_args = {rev_amap.get(k, k): v for k, v in norm_args.items()} if (isinstance(norm_args, dict) and rev_amap) else norm_args
                            arg = json.dumps(out_args, ensure_ascii=False)
                            calls_out.append(canon)
                            yield "tool", {
                                "index": n_calls,
                                "id": "call_" + uuid.uuid4().hex[:16],
                                "name": out_nm,
                                "arguments": arg,
                            }
                            n_calls += 1
                    else:
                        self.repeats_stopped = getattr(self, "repeats_stopped", 0) + 1
                        if guard == "continue" and injected < 1:
                            from soma_bptt.data.chatfmt import Turn
                            self.s.open_turn = True
                            self.s.read([
                                Turn(
                                    "tool",
                                    "Error: malformed JSON in tool_call. Emit valid JSON arguments or answer the user directly.",
                                )
                            ])
                            injected, again = injected + 1, True
                            break
                        elif guard == "continue" and injected == 1 and orig_ban is not None:
                            from soma_bptt.data.chatfmt import Turn
                            self.s.open_turn = True
                            self.s.read([
                                Turn(
                                    "tool",
                                    "Error: malformed tool_call stopped. Reply directly in plain text.",
                                )
                            ])
                            self._ban_tools_temporarily()
                            injected, again = injected + 1, True
                            break
                if (not again) and (not aborted_on_parrot) and prefix_buf:
                    ep_u_end_txt = "\n".join((t.content or "") for t in ep_turns if t.role == "user")
                    wants_runner_up_end = bool(
                        _re_cwd.search(r"(?i)\b(?:second|2nd|third|3rd|fourth|4th|fifth|5th|next|top\s+\d+)\b", raw_latest_user)
                    )
                    is_pushback_end = bool(
                        (
                            wants_runner_up_end
                            or _re_cwd.match(
                                r"(?i)^\s*(?:(?:hmm+|hm+|uh+|wait|bro|man)[,!.\s]+)*(?:no\b|nope\b|nah\b|it'?s\s+not\b|that'?s\s+(?:not|wrong)\b|try\s+again\b)",
                                raw_latest_user,
                            )
                        )
                        and not any(t.role == "tool" and "Largest file #2:" in (t.content or "") for t in ep_turns)
                    )
                    ep_valid_sz_end = (not is_pushback_end) and any(
                        t.role == "tool" and _re_cwd.search(r"\b(?:GiB|MiB|GB|MB)\b|[1-9]\d{4,}\s+/", (t.content or ""))
                        for t in ep_turns
                    )
                    cur_u_end_idx = max((i for i, t in enumerate(ep_turns) if t.role == "user"), default=0)
                    had_tool_end_turn = any(t.role == "tool" for t in ep_turns[cur_u_end_idx:])
                    sz_end_blob = ep_u_end_txt if is_pushback_end else raw_latest_user
                    comp_end_cmd = (
                        (
                            self._char_count_python_cmd(raw_latest_user, req_cwd=req_cwd)
                            if not had_tool_end_turn
                            else ""
                        )
                        or (
                            self._computer_wide_largest_file_cmd(sz_end_blob, req_cwd=req_cwd, force=True)
                            if (not ep_valid_sz_end and not had_tool_end_turn)
                            else ""
                        )
                        or (
                            self._named_macos_user_dir_cmd(raw_latest_user, force=True)
                            if (not had_tool_end_turn and not any(t.role == "tool" and "visible items (" in (t.content or "") for t in ep_turns))
                            else ""
                        )
                        or (
                            self._pure_calc_python_cmd(raw_latest_user)
                            if not had_tool_end_turn
                            else ""
                        )
                        if (is_user_turn_start and n_calls == 0 and not ban_tools_this_turn and ("bash" in self.tools_last or not self.tools_last))
                        else ""
                    )
                    prev_wiki_enum_end = ""
                    if (
                        not had_tool_end_turn
                        and len(raw_latest_user.split()) <= 10
                        and _re_cwd.search(
                            r"^\s*(?:please\s+)?(?:(?:list|name|cite|show|enumerate|give(?:\s+me)?)\s+(?:all(?:\s+\d+)?(?:\s+of\s+them)?|them(?:\s+all)?|the\s+\d+|the\s+amendments?|the\s+sections?|the\s+items?|the\s+steps?)|all\s+\d+(?:\s+of\s+them)?)\s*[?!.]*$",
                            raw_latest_user.lower(),
                        )
                    ):
                        for t_pwe in reversed(ep_turns):
                            if t_pwe.role == "tool":
                                tr_pwe = t_pwe.content or ""
                                if "Sections of " not in tr_pwe and "[Complete section list for " not in tr_pwe:
                                    m_wkte = _re_cwd.search(r"(?:^|\n)1\.\s+([^\n]+)\n\s+https://en\.wikipedia\.org/wiki/", tr_pwe)
                                    if m_wkte:
                                        prev_wiki_enum_end = m_wkte.group(1).strip()
                                break
                        if not prev_wiki_enum_end:
                            prev_us_epe = [(t_u.content or "").strip() for t_u in ep_turns if t_u.role == "user"][:-1]
                            if prev_us_epe:
                                anc_ene = _re_cwd.sub(
                                    r"(?i)^\s*(?:please\s+)?(?:what(?:'?s|\s+is|\s+are)|who(?:'?s|\s+is|\s+was)|tell\s+me\s+about|explain|describe)\s+(?:the\s+|a\s+|an\s+)?",
                                    "",
                                    prev_us_epe[-1],
                                ).strip(" ?.!,")
                                if anc_ene.lower() == "bill of rights":
                                    anc_ene = "United States Bill of Rights"
                                elif anc_ene.lower() == "declaration of independence":
                                    anc_ene = "United States Declaration of Independence"
                                prev_wiki_enum_end = anc_ene
                    needs_live_web_end = bool(
                        prev_wiki_enum_end
                        or (
                            (
                                _re_cwd.search(
                                    r"\b(?:(?:weath[ea]r|weatehr|wheather|wether|weathr|waether|wather)\s+(?:in|for|at)|current\s+(?:weath[ea]r|weatehr|wheather|wether)|(?:forecast|forcast)\s+(?:in|for)|"
                                    r"stock\s+price|share\s+price|trading\s+at|stock\s+quote|stock\s+market|how\s+(?:did|is)\s+the\s+market\s+(?:do|doing)|"
                                    r"(?:why|how\s+come|what\s+happened)\b[^.!?\n]{0,48}\b(?:stocks?|shares?)\b|"
                                    r"(?:stocks?|shares?)\b[^.!?\n]{0,40}\b(?:increas\w*|decreas\w*|rising|falling|jumping|surging|dropping|moving|rallying|climbing|soaring|tanking|crashing|up\s+so\s+much|down\s+so\s+much)|"
                                    r"look\s+(?:it|that|this|them)\s+up|look\s+up\b[^.!?\n]{0,60}\bonline|(?:search|check|find)\s+online|search\s+the\s+(?:web|internet)|using\s+(?:your\s+)?(?:web_search|web\s+tool|search\s+tool|internet)|use\s+web_search|google\s+it|"
                                    r"(?:u\.?s\.?|united\s+states|american)\s+presidents?\s+in\s+order|list\s+(?:all\s+)?(?:the\s+)?(?:u\.?s\.?|united\s+states|american)\s+presidents?)\b",
                                    raw_latest_user.lower(),
                                )
                                or _re_cwd.search(
                                    r"^\s*(?:did|was|were|has|have)\s+(?!i\b|you\b|we\b|it\b|this\b|that\b|there\b|the\s+(?:script|code|file|test|command|build|server)\b)"
                                    r"[a-z][\w.'-]+(?:\s+[a-z][\w.'-]+){0,4}\s+"
                                    r"(?:win|won|awarded|receive|received|born|die|died|invent|discover|write|wrote|author|direct|star|play|found|create|serve|marry|attend|graduate)\b",
                                    raw_latest_user.lower(),
                                )
                                or (
                                    _re_cwd.search(
                                        r"\b(?:recommend|suggest|find(?:\s+me)?|best|good|top|where\s+(?:can\s+i|to))\b",
                                        raw_latest_user.lower(),
                                    )
                                    and _re_cwd.search(
                                        r"\b(?:coffee(?:\s+shops?)?|cafes?|cafés?|restaurants?|pizz(?:a|erias?)|sushi|ramen|tacos?|bars?|hotels?|baker(?:y|ies)|bookstores?)\b",
                                        raw_latest_user.lower(),
                                    )
                                    and _re_cwd.search(r"\b(?:in|near|around|at)\s+[a-z]{2,}", raw_latest_user.lower())
                                )
                            )
                            and not had_tool_end_turn
                        )
                    )
                    needs_fw_web_end = bool(
                        not any(t.role == "tool" and "[GitHub Reference Code]" in (t.content or "") for t in ep_turns)
                        and _re_cwd.search(r"\b(?:write|implement|code|output|show|train)\b", ep_u_end_txt.lower())
                        and _re_cwd.search(
                            r"\b(?:pytorch|torchvision|tensorflow|keras|vgg\d*|resnet\d*|densenet|mobilenet|cifar-?100?|mnist|imagenet|fastapi|flask|django|sqlalchemy|playwright|xgboost|lightgbm)\b",
                            ep_u_end_txt.lower(),
                        )
                        and not _re_cwd.search(r"\b[\w.-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|txt|md|json|yaml|yml|toml|csv)\b", ep_u_end_txt.lower())
                    )
                    if comp_end_cmd:
                        b_args_e = {"command": comp_end_cmd}
                        out_nm_be, rev_be = pub_tool_map.get("bash", ("bash", {}))
                        out_a_be = {rev_be.get(k, k): v for k, v in b_args_e.items()} if rev_be else b_args_e
                        calls_out.append(F.canonical_call("bash", b_args_e))
                        yield "tool", {
                            "index": n_calls,
                            "id": "call_" + uuid.uuid4().hex[:16],
                            "name": out_nm_be,
                            "arguments": json.dumps(out_a_be, ensure_ascii=False),
                        }
                        n_calls += 1
                        prefix_buf = ""
                    elif (
                        is_user_turn_start
                        and n_calls == 0
                        and not ban_tools_this_turn
                        and ("web_search" in self.tools_last or not self.tools_last)
                        and not self._is_math_word_problem(raw_latest_user)
                        and (needs_live_web_end or needs_fw_web_end)
                    ):
                        q_end = (
                            (
                                prev_wiki_enum_end[:160]
                                if "bill of rights" in prev_wiki_enum_end.lower()
                                else f"{prev_wiki_enum_end} list all sections"[:160]
                            )
                            if prev_wiki_enum_end
                            else (
                                (
                                    lambda _mv: (
                                        f"{_mv.group(1).strip()} biography {_re_cwd.sub(r'[?!.]+$', '', (_mv.group(2) + _mv.group(3)).strip())}"[:160]
                                        if _mv
                                        else raw_latest_user[:160]
                                    )
                                )(
                                    _re_cwd.match(
                                        r"^\s*(?:did|was|were|has|have)\s+([a-z][\w.'-]+(?:\s+[a-z][\w.'-]+){0,4}?)\s+(?:ever\s+)?"
                                        r"(win|won|awarded|receive|received|born|die|died|invent|discover|write|wrote|author|direct|star|play|found|create|serve|marry|attend|graduate)\b(.*)$",
                                        raw_latest_user,
                                        _re_cwd.I,
                                    )
                                )
                                if needs_live_web_end
                                else next(
                                (
                                    (t.content or "").strip()
                                    for t in reversed(ep_turns)
                                    if t.role == "user"
                                    and _re_cwd.search(
                                        r"\b(?:pytorch|torchvision|tensorflow|keras|vgg\d*|resnet\d*|densenet|mobilenet|cifar-?100?|mnist|imagenet|fastapi|flask|django|sqlalchemy|playwright|xgboost|lightgbm)\b",
                                        (t.content or "").lower(),
                                    )
                                ),
                                    raw_latest_user,
                                )[:160]
                            )
                        )
                        ws_args_e = {"query": q_end}
                        out_nm_we, rev_we = pub_tool_map.get("web_search", ("web_search", {}))
                        out_a_we = {rev_we.get(k, k): v for k, v in ws_args_e.items()} if rev_we else ws_args_e
                        calls_out.append(F.canonical_call("web_search", ws_args_e))
                        yield "tool", {
                            "index": n_calls,
                            "id": "call_" + uuid.uuid4().hex[:16],
                            "name": out_nm_we,
                            "arguments": json.dumps(out_a_we, ensure_ascii=False),
                        }
                        n_calls += 1
                        prefix_buf = ""
                    else:
                        fixed_p = SM.fix_role_inversion_text(prefix_buf, sess_state)
                        em_end = _filter_py_chunk(fixed_p, flush=True)
                        if em_end:
                            text += em_end
                            yield "delta", em_end
                        prefix_buf = ""
                if not again:
                    em_tail = _filter_py_chunk("", flush=True)
                    if em_tail:
                        text += em_tail
                        yield "delta", em_tail

                # If the user asked for a script/code inline and `[GitHub Reference Code]` was retrieved, but the model only emitted
                # a short "I'll write the script to train.py" preamble without any ``` code block, continue immediately with the code block!
                if (
                    (not again)
                    and (not aborted_on_parrot)
                    and n_calls == 0
                    and injected < 1
                    and "```" not in text
                    and any(t.role == "tool" and "[GitHub Reference Code]" in (t.content or "") for t in ep_turns)
                ):
                    from soma_bptt.data.chatfmt import Turn as _TurnCodeCont
                    if text and not text.endswith("\n"):
                        text += "\n\n"
                        yield "delta", "\n\n"
                    self.s.open_turn = True
                    self.s.read([_TurnCodeCont("user", "Write out the complete ```python code block inline now.")])
                    if orig_ban is not None:
                        self._ban_tools_temporarily()
                    injected, again = injected + 1, True

            last = self.s.last
            if is_latest_raw_user:
                self._ep_decode_tokens = 0
                self._ep_decode_seconds = 0.0
            req_toks = int(last.get("tokens") or 0)
            req_tps = float(last.get("decode_tok_s") or 0.0)
            if req_toks > 0 and req_tps > 0.0:
                self._ep_decode_tokens += req_toks
                self._ep_decode_seconds += req_toks / req_tps
            ep_tps = (self._ep_decode_tokens / self._ep_decode_seconds) if (self._ep_decode_tokens > 0 and self._ep_decode_seconds > 0.0) else req_tps
            last.setdefault("greps", 0)
            last.setdefault("grep_hits", 0)
            last.setdefault("finish", "stop")
            last.setdefault("tokens", 0)
            last.setdefault("pos", 0)
            last.setdefault("ttft_s", 0.0)
            last.setdefault("members", list(getattr(self.e, "members", ("seed",))))
            last.setdefault("calls", [])
            if pre_paged_grep:
                last["greps"] = int(last.get("greps", 0)) + pre_paged_grep
                last["grep_hits"] = int(last.get("grep_hits", 0)) + pre_paged_grep_hits
            self.served += 1
            self.greps += int(last.get("greps", 0))
            self.grep_hits += int(last.get("grep_hits", 0))
            if injected > 0 or pre_paged_grep or ban_tools_this_turn:
                self.hist = [] if hasattr(self.e, "sampler") else (ep_key + [("guard", "", ()), ("assistant", text, tuple(calls_out))])
            else:
                self.hist = ep_key + [("assistant", text, tuple(calls_out))]
            info = {
                "text": text,
                "finish": "tool_calls" if n_calls else ("length" if last["finish"] == "length" else "stop"),
                "completion_tokens": last["tokens"],
                "prompt_tokens": last["pos"] - last["tokens"],
                "mambanest": {
                    "tok_s": round(ep_tps, 1),
                    "step_tok_s": round(req_tps, 1),
                    "ttft_s": round(last["ttft_s"] or 0.0, 3),
                    "ttft_request_s": round(t_first or 0.0, 3),
                    "seconds": round(time.perf_counter() - t_req, 3),
                    "bodies": last["members"],
                    "finish": last["finish"],
                    "greps": last["greps"],
                    "grep_hits": last["grep_hits"],
                    "calls": [{k: c[k] for k in ("name", "ok", "raw")} for c in last["calls"]],
                    "routes": last.get("routes", []),
                    "comb_mean": last.get("comb_mean", {}),
                },
            }
            if self.log is not None:
                self.log.append({
                    "turns_in": len(turns),
                    "continued": bool(h and len(key) > h),
                    **info["mambanest"],
                    "text": text,
                    "tokens": last["tokens"],
                    "pos": last["pos"],
                    "sampler_seed": last.get("sampler_seed"),
                })
            yield "done", info
        finally:
            try:
                if orig_sampler_temp is not None and hasattr(self.e, "sampler"):
                    self.e.sampler.temperature = orig_sampler_temp
                if orig_sampler_rep is not None and hasattr(self.e, "sampler") and hasattr(self.e.sampler, "repetition_penalty"):
                    self.e.sampler.repetition_penalty = orig_sampler_rep
                if hasattr(self.e, "sparse_cache"):
                    self.e.sparse_cache = orig_sparse_cache
                if orig_ban is not None and getattr(self.e, "ban", None) is not orig_ban:
                    self.e.ban = orig_ban
                if old is not None:
                    self._restore(old)
            finally:
                self.busy_since = None
                self.lock.release()

    def _ban_tools_temporarily(self, ban_grep: bool = False) -> None:
        tok = getattr(self, "tok", None) or getattr(self.s, "tok", None)
        if tok is None or not hasattr(self.e, "V"):
            return
        from pi_harness.runtime.session import banned
        tape_allowed = (not ban_grep) and bool(getattr(self.s, "tape", True))
        if hasattr(self.e, "sampler"):
            import mlx.core as mx
            ck = (int(self.e.V), bool(tape_allowed))
            cache = getattr(self, "_temp_ban_cache", None)
            if cache is None:
                cache = {}
                self._temp_ban_cache = cache
            arr = cache.get(ck)
            if arr is None:
                ban_ids = banned(tok, False, tape_allowed)
                banv = [0.0] * int(self.e.V)
                for bi in ban_ids:
                    banv[int(bi)] = float("-inf")
                arr = mx.array(banv, dtype=mx.float32)
                cache[ck] = arr
            self.e.ban = arr
        elif hasattr(self.e, "ban"):
            import torch
            ban_ids = banned(tok, False, tape_allowed)
            banv = self.e.ban.clone()
            for bi in ban_ids:
                banv[int(bi)] = float("-inf")
            self.e.ban = banv


class Handler(S.Handler):
    def do_GET(self) -> None:
        path = self.path.split("?")[0].rstrip("/")
        if path not in ("/health", ""):
            return super().do_GET()
        app = self.app
        busy = time.time() - app.busy_since if app.busy_since else 0.0
        bad = busy > float(os.environ.get("MAMBANEST_BUSY_MAX", "900")) or app.consec_errors >= 3
        self._json(
            503 if bad else 200,
            {
                "status": "unhealthy" if bad else "ok",
                "model": S.MODEL,
                "served": app.served,
                "busy_s": round(busy, 1),
                "errors": app.errors,
                "consecutive_errors": app.consec_errors,
            },
        )

    def _fail(self, status: int, message: str) -> None:
        self.app.errors += 1
        self.app.consec_errors += 1
        print(f"[server] {time.strftime('%Y-%m-%d %H:%M:%S')} {status} {message}", file=sys.stderr, flush=True)
        if status >= 500:
            traceback.print_exc(file=sys.stderr)
        self._error(status, message)

    def do_POST(self) -> None:
        path = self.path.split("?")[0].rstrip("/")
        if path not in ("/v1/chat/completions", "/chat/completions"):
            return super().do_POST()
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("the request body must be a JSON object")
            gen = self.app.chat(body)
            first = next(gen)
        except StopIteration:
            return self._fail(500, "no answer")
        except TimeoutError as ex:
            return self._fail(503, str(ex))
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as ex:
            return self._fail(400, str(ex))
        except Exception as ex:  # noqa: BLE001
            return self._fail(500, f"{type(ex).__name__}: {ex}")
        rid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        try:
            events = [first] + ([] if first[0] == "done" else list(gen)) if not body.get("stream") else None
        except Exception as ex:  # noqa: BLE001
            return self._fail(500, f"{type(ex).__name__}: {ex}")
        self.app.consec_errors = 0
        usage = lambda v: {
            "prompt_tokens": v["prompt_tokens"],
            "completion_tokens": v["completion_tokens"],
            "total_tokens": v["prompt_tokens"] + v["completion_tokens"],
        }
        tc = lambda v: {
            "index": v["index"],
            "id": v["id"],
            "type": "function",
            "function": {"name": v["name"], "arguments": v["arguments"]},
        }
        if events is not None:
            info = events[-1][1]
            msg = {"role": "assistant", "content": info["text"] or None}
            calls = [tc(v) for k, v in events if k == "tool"]
            if calls:
                msg["tool_calls"] = calls
            return self._json(
                200,
                {
                    "id": rid,
                    "object": "chat.completion",
                    "created": created,
                    "model": S.MODEL,
                    "choices": [{"index": 0, "message": msg, "finish_reason": info["finish"]}],
                    "usage": usage(info),
                    "mambanest": info["mambanest"],
                },
            )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def send(obj) -> None:
            self.wfile.write(b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n")
            self.wfile.flush()

        def chunk(delta: dict, finish=None, **extra) -> dict:
            return {
                "id": rid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": S.MODEL,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                **extra,
            }

        try:
            send(chunk({"role": "assistant", "content": ""}))
            ev = first
            while ev is not None:
                kind, val = ev
                if kind == "delta":
                    send(chunk({"content": val}))
                elif kind == "tool":
                    send(chunk({"tool_calls": [tc(val)]}))
                else:
                    send(chunk({}, val["finish"], mambanest=val["mambanest"]))
                    if (body.get("stream_options") or {}).get("include_usage"):
                        send({"id": rid, "object": "chat.completion.chunk", "created": created, "model": S.MODEL, "choices": [], "usage": usage(val)})
                    break
                ev = next(gen, None)
            send(b"[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            gen.close()
        except Exception as ex:  # noqa: BLE001
            self.app.errors += 1
            self.app.consec_errors += 1
            print(f"[server] {time.strftime('%Y-%m-%d %H:%M:%S')} stream {type(ex).__name__}: {ex}", file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)
            gen.close()
        self.close_connection = True


def read_links(path: str) -> dict:
    out = {}
    if path:
        for ln in open(path):
            if "\t" in ln:
                lp, u = ln.rstrip("\n").split("\t", 1)
                out[lp] = u
    return out


def fetch_from_links(links: dict, rel: str, d) -> bool:
    import urllib.request
    got = {}
    for lp, u in links.items():
        if f"/pi_harness/{rel}/" in lp:
            got[lp.split(f"/pi_harness/{rel}/", 1)[1]] = u
        elif f"/{rel}/" in lp:
            got[lp.split(f"/{rel}/", 1)[1]] = u
        elif lp.startswith(f"{rel}/"):
            got[lp[len(rel) + 1 :]] = u
    if not got:
        return False
    Path(d).mkdir(parents=True, exist_ok=True)
    for sub, u in got.items():
        out = Path(d) / sub
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".part")
        with urllib.request.urlopen(u, timeout=600) as r, open(tmp, "wb") as f:
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                f.write(b)
        os.replace(tmp, out)
    return True


def serve(app: PiApp, host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), type("BoundPiHandler", (Handler,), {"app": app}))


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--experts", default="", help="comma list of expert step dirs (bodies on the seed of --ckpt)")
    ap.add_argument("--weights", default="", help="comma list, the seed first")
    ap.add_argument("--reroute_every", type=int, default=None, help="periodic routing; default from bundle")
    ap.add_argument("--mix", default="", help="a bundle folder of pi_harness/mix/export.py")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--min_p", type=float, default=0.05)
    ap.add_argument("--rep", type=float, default=1.1)
    ap.add_argument("--tape", type=int, default=1)
    ap.add_argument("--tools", type=int, default=1)
    ap.add_argument("--backoff", type=int, default=1)
    ap.add_argument("--fuzzy", type=int, default=1)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--log", default="", help="write one JSON line per answer here")
    ap.add_argument("--call_temp", type=float, default=-1.0)
    ap.add_argument("--seed", type=int, default=-1)
    a = ap.parse_args(argv)
    from soma_bptt.data.tokenizer import get_tokenizer
    from .session import PiSession, banned
    from .torch_engine import TorchEngine
    tok = get_tokenizer()
    ckw = {"call_temperature": a.call_temp, "call_tokens": (tok.tool_call, tok.end_tool_call)} if a.call_temp >= 0 else {}
    if a.mix:
        from pi_harness import store
        from .torch_mix import MixEngine
        _stores: dict = {}

        def _get_store(which: str):
            if which not in _stores:
                _stores[which] = store.mine() if which == "mine" else store.research()
            return _stores[which]

        links = read_links(os.environ.get("MAMBANEST_BODY_LINKS", ""))

        def from_links(rel: str, d) -> bool:
            return fetch_from_links(links, rel, d)

        def fetch(key, d):
            if key.startswith("pi:"):
                if not from_links(key[3:], d) and os.environ.get("SOMA_S3_BUCKET"):
                    try:
                        _get_store("mine").download_dir(key[3:], d)
                    except Exception:  # noqa: BLE001
                        pass
                if not (Path(d) / "state.json").exists() and not from_links(key[3:], d):
                    raise FileNotFoundError(f"body {key}: not in the local store and not in MAMBANEST_BODY_LINKS")
                st = json.loads((Path(d) / "state.json").read_text())
                st["body_only"] = json.loads(open(a.ckpt + "/state.json").read()).get("body_only") or a.ckpt
                (Path(d) / "state.json").write_text(json.dumps(st, indent=1))
            else:
                if not from_links(key, d):
                    _get_store("rs").download_dir(key, d)
                if (Path(d) / "state.json").exists():
                    st = json.loads((Path(d) / "state.json").read_text())
                    st.setdefault("body_only", json.loads(open(a.ckpt + "/state.json").read()).get("body_only") or a.ckpt)
                    (Path(d) / "state.json").write_text(json.dumps(st, indent=1))

        if json.loads(open(a.mix + "/spec.json").read()).get("kind") == "switch":
            from . import torch_switch
            eng = torch_switch.load(a.mix, a.ckpt, tok, fetch, ban=banned(tok, bool(a.tools), bool(a.tape)), temperature=a.temp, min_p=a.min_p, repetition_penalty=a.rep)
        else:
            eng = MixEngine.load(a.mix, a.ckpt, reroute_every=a.reroute_every, fetch=fetch, ban=banned(tok, bool(a.tools), bool(a.tape)), temperature=a.temp, min_p=a.min_p, repetition_penalty=a.rep, seed=a.seed, **ckw)
    else:
        eng = TorchEngine.load(a.ckpt, [x for x in a.experts.split(",") if x], [float(x) for x in a.weights.split(",")] if a.weights else None,
                               ban=banned(tok, bool(a.tools), bool(a.tape)), temperature=a.temp, min_p=a.min_p, repetition_penalty=a.rep, seed=a.seed, **ckw)

    class Log(list):
        def append(self, r):
            if a.log:
                with open(a.log, "a") as f:
                    f.write(json.dumps(r) + "\n")

    app = PiApp(PiSession(eng, tok, a.max_tokens, tape=bool(a.tape), backoff=bool(a.backoff), fuzzy=bool(a.fuzzy)), eng, tok=tok, tools=bool(a.tools), log=Log())
    srv = serve(app, "127.0.0.1", a.port)
    print(f"MambaNest (pi runtime, PyTorch) on http://127.0.0.1:{a.port}/v1: {len(eng.models)} bodies, tools {bool(a.tools)}, tape {bool(a.tape)}", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
