#!/usr/bin/env python3
"""
End-to-end Real Online Chat Traffic Harness Evaluator for MambaNest `pi`.

Drives the ACTUAL `pi` CLI (`--mode json` with `mambanest.ts` + `web.ts` extensions and all 6 tools enabled:
`read,bash,edit,write,web_search,web_fetch`) against a live `soma_bptt.chat serve --lib pi-memgpt-4096` server
across stratified real human chat sessions from:
  1. WildChat-1M (real multi-turn in-the-wild ChatGPT user sessions)
  2. MT-Bench (real 2-turn multi-turn benchmark across all 8 categories, with reference answers)
  3. LMSYS Chatbot Arena / Arena-Hard (real hard user prompts from chat.lmsys.org)
  4. AlpacaEval / OpenAssistant (real everyday human instructions)
  5. OpenAI SimpleQA (real factual queries with exact ground-truth answers)
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import uuid
from collections import Counter, defaultdict
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
REPO = EVAL_DIR.parent.parent if (EVAL_DIR.parent.parent / "soma_bptt").is_dir() else EVAL_DIR.parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def build_stratified_suite(seed: int = 42, scale: str = "standard") -> list[dict]:
    rng = random.Random(seed)
    suite: list[dict] = []

    # 1. WildChat-1M multi-turn + single-turn real user traffic
    wc_rows = [json.loads(l) for l in (EVAL_DIR / "wildchat_english.jsonl").read_text().splitlines() if l.strip()]
    wc_multi = [r for r in wc_rows if len(r["turns"]) >= 2 and all(len(t) <= 700 for t in r["turns"][:2])]
    wc_single = [r for r in wc_rows if len(r["turns"]) == 1 and 10 <= len(r["turns"][0]) <= 650]
    rng.shuffle(wc_multi)
    rng.shuffle(wc_single)
    n_wcm = 18 if scale == "standard" else 8
    n_wcs = 10 if scale == "standard" else 5
    for r in wc_multi[:n_wcm]:
        r2 = dict(r)
        r2["turns"] = r["turns"][:2]
        suite.append(r2)
    for r in wc_single[:n_wcs]:
        suite.append(r)

    # 2. MT-Bench (all 8 categories: 3 2-turn sessions per category = 24 sessions / 48 turns!)
    mt_rows = [json.loads(l) for l in (EVAL_DIR / "mt_bench_80.jsonl").read_text().splitlines() if l.strip()]
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in mt_rows:
        by_cat[r["category"]].append({
            "id": f"mtbench_{r['question_id']}",
            "source": "mt_bench",
            "category": r["category"],
            "turns": r["turns"],
            "reference": r.get("reference", []),
        })
    per_cat = 3 if scale == "standard" else 1
    for cat in sorted(by_cat.keys()):
        picks = by_cat[cat][:per_cat]
        suite.extend(picks)

    # 3. Chatbot Arena (Arena-Hard) real user queries
    ah_rows = [json.loads(l) for l in (EVAL_DIR / "arena_hard_500.jsonl").read_text().splitlines() if l.strip()]
    ah_clean = []
    for idx_a, r in enumerate(ah_rows):
        p = r.get("prompt") or (r.get("turns", [{}])[0].get("content") if isinstance(r.get("turns", [None])[0], dict) else (r.get("turns") or [""])[0])
        if p and 15 <= len(p) <= 700:
            ah_clean.append({
                "id": f"arena_{r.get('uid', idx_a)[:10]}",
                "source": "chatbot_arena",
                "category": r.get("cluster", "arena"),
                "turns": [p],
            })
    rng.shuffle(ah_clean)
    suite.extend(ah_clean[: (12 if scale == "standard" else 5)])

    # 4. AlpacaEval / OpenAssistant real human instructions
    ae_list = json.loads((EVAL_DIR / "alpaca_eval_805.json").read_text())
    ae_clean = [
        {
            "id": f"alpacaeval_{i}",
            "source": f"alpaca_{x.get('dataset', 'human')}",
            "category": x.get("dataset", "human"),
            "turns": [x["instruction"].strip()],
        }
        for i, x in enumerate(ae_list)
        if 12 <= len(x.get("instruction", "").strip()) <= 600
    ]
    rng.shuffle(ae_clean)
    suite.extend(ae_clean[: (14 if scale == "standard" else 6)])

    # 5. OpenAI SimpleQA (exact ground-truth factual verification!)
    sqa_rows = [json.loads(l) for l in (EVAL_DIR / "simpleqa_sample_300.jsonl").read_text().splitlines() if l.strip()]
    rng.shuffle(sqa_rows)
    suite.extend(sqa_rows[: (18 if scale == "standard" else 8)])

    return suite


def detect_failure_modes(
    prompt: str,
    prev_prompts: list[str],
    prev_replies: list[str],
    reply: str,
    tool_calls: list[dict],
    item: dict,
    turn_idx: int,
) -> list[str]:
    issues: list[str] = []
    txt = (reply or "").strip()

    # 1. Empty / near-empty response
    if not txt:
        issues.append("EMPTY_RESPONSE")
        return issues
    if len(txt) < 4 and not re.search(r"\d", txt):
        issues.append("TOO_SHORT_FRAGMENT")

    # 2. Raw control token / prompt-anchor / internal instruction leak
    leak_patterns = [
        r"<\|(?:tool_call|end_tool_call|tool_result|grep|end_grep|im_start|im_end|tape_on)\|>",
        r"Active user request:",
        r"Complete verified (?:Wikipedia )?summary",
        r"Facts from earlier in this conversation:",
        r"Reply warmly in first person starting with",
    ]
    for pat in leak_patterns:
        if re.search(pat, txt, re.I):
            issues.append(f"INTERNAL_PROMPT_OR_TOKEN_LEAK({pat[:28]})")
            break

    # 2b. Identity confusion & false memory refusal detectors (caught in WildChat-1M!)
    if re.search(r"\b(?:i['’]?m|i\s+am)\s+(?:gpt-[34]\b|chatgpt\b|claude\b|an?\s+ai\s+developed\s+by\s+openai)", txt, re.I):
        if not re.search(r"\b(?:pretend|act as|roleplay|imagine you are)\b", prompt, re.I):
            issues.append("WRONG_IDENTITY_CLAIM_GPT_OPENAI")
    if "you haven't told me that in this conversation" in txt.lower():
        # Only valid if user actually asked about a personal/session fact ("my name", "what did I say", etc.)
        if not re.search(r"\b(?:my\s+\w+|what\s+did\s+i\b|who\s+am\s+i\b|do\s+you\s+remember\s+my)\b", prompt, re.I):
            issues.append("FALSE_MEMORY_REFUSAL_ON_GENERAL_QUERY")

    # 3. Severe repetition / N-gram loop / line repetition
    words = txt.split()
    if len(words) >= 30:
        ngrams = [tuple(words[i : i + 6]) for i in range(len(words) - 5)]
        top_ng, top_cnt = Counter(ngrams).most_common(1)[0]
        # Ignore code boilerplate indentation/closing lines unless excessive
        if top_cnt >= 4 and not any(tok in " ".join(top_ng) for tok in ("def ", "return ", "print(", "| ---", "```")):
            issues.append(f"NGRAM_REPETITION_LOOP(x{top_cnt}: {' '.join(top_ng)[:40]})")

    lines = [ln.strip() for ln in txt.splitlines() if len(ln.strip()) >= 24 and not ln.strip().startswith(("```", "|", "#", "-", "*"))]
    if len(lines) >= 4:
        top_ln, ln_cnt = Counter(lines).most_common(1)[0]
        if ln_cnt >= 3:
            issues.append(f"LINE_REPETITION_LOOP(x{ln_cnt}: {top_ln[:45]})")

    # 4. Cross-turn parroting on multi-turn chats
    if turn_idx > 0 and prev_replies:
        last_rep = prev_replies[-1].strip()
        if len(last_rep) >= 60 and txt == last_rep:
            issues.append("MULTI_TURN_VERBATIM_PARROT")
        elif len(last_rep) >= 100 and len(txt) >= 100:
            # Jaccard overlap on 4-grams
            s1 = set(tuple(last_rep.split()[i : i + 4]) for i in range(max(0, len(last_rep.split()) - 3)))
            s2 = set(tuple(txt.split()[i : i + 4]) for i in range(max(0, len(txt.split()) - 3)))
            if s1 and s2 and (len(s1 & s2) / max(1, min(len(s1), len(s2)))) > 0.78:
                # Only flag if user wasn't asking to lightly edit/reformat/parallelize/write another variation
                if not re.search(r"\b(edit|rewrite|fix|modify|translate|format|keep|same|another|parallelize|optimize|refactor)\b", prompt, re.I):
                    issues.append("MULTI_TURN_HIGH_OVERLAP_BLEED")

    # 5. Tool misuse / tool errors
    tool_errors = [tc for tc in tool_calls if tc.get("is_error")]
    if tool_errors:
        issues.append(f"TOOL_EXECUTION_ERROR({tool_errors[0].get('name')})")
    if len(tool_calls) >= 5:
        issues.append(f"EXCESSIVE_TOOL_LOOP(n={len(tool_calls)})")

    # Unwanted workspace mutation (`write` or `edit` or destructive `bash`) when user didn't ask to create/save a file!
    p_low = prompt.lower()
    asked_file = bool(re.search(r"\b(file|save|create a script|in this directory|folder|disk|read |open |workspace)\b|\.[a-z]{1,4}\b", p_low))
    for tc in tool_calls:
        if tc.get("name") in ("write", "edit") and not asked_file:
            issues.append(f"SPURIOUS_FILE_WRITE_ON_CHAT_PROMPT({tc.get('name')})")
            break

    # 6. Python code block syntax validity check!
    py_blocks = re.findall(r"```python\s*\n([\s\S]*?)```", txt)
    for idx_b, blk in enumerate(py_blocks):
        clean_blk = "\n".join(ln for ln in blk.splitlines() if not ln.strip().startswith(("pip ", "$ ", "!pip")))
        if len(clean_blk.strip()) >= 15:
            try:
                ast.parse(clean_blk)
            except SyntaxError as e:
                issues.append(f"PYTHON_SYNTAX_ERROR({e.msg} line {e.lineno})")
                break

    # 7. Ground-truth factual check for OpenAI SimpleQA
    gt = item.get("ground_truth")
    if gt and turn_idx == 0:
        def _norm_fact(s_in: str) -> str:
            s_l = s_in.lower().strip()
            # Normalize ordinal suffixes ("24th" -> "24", "1st" -> "1") and small number words ("two" -> "2")
            s_l = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", r"\1", s_l)
            num_words = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
            for nw, nd in num_words.items():
                s_l = re.sub(rf"\b{nw}\b", nd, s_l)
            return re.sub(r"\s+", " ", s_l)

        gt_norm = _norm_fact(gt)
        rep_norm = _norm_fact(txt)
        gt_tokens = [t for t in re.findall(r"[a-z0-9]+", gt_norm) if (len(t) >= 2 or t.isdigit()) and t not in {"the", "and", "of", "in", "on", "at", "to"}]
        matched = (gt_norm in rep_norm) or (gt_tokens and all(t in rep_norm for t in gt_tokens))
        if not matched:
            used_web = any(tc.get("name") in ("web_search", "web_fetch") for tc in tool_calls)
            if not used_web:
                issues.append(f"SIMPLEQA_WRONG_NO_WEB_SEARCH(gt={gt[:40]})")
            else:
                issues.append(f"SIMPLEQA_WRONG_DESPITE_WEB_SEARCH(gt={gt[:40]})")

    # 8. MT-Bench reference answer check (for math / reasoning / coding turns that provide `reference`)
    refs = item.get("reference") or []
    if turn_idx < len(refs) and refs[turn_idx] and item.get("category") in ("math", "reasoning"):
        ref_txt = refs[turn_idx]
        # Extract final numbers or explicit final answers from short reference
        ref_nums = re.findall(r"-?\d+(?:\.\d+)?", ref_txt)
        if ref_nums and len(ref_txt) <= 180:
            final_num = ref_nums[-1]
            if final_num not in txt:
                issues.append(f"MTBENCH_MATH_REASONING_MISMATCH(expected_num={final_num})")

    # 9. Unclosed code fence (clipped mid-code)
    if txt.count("```") % 2 == 1:
        issues.append("UNCLOSED_CODE_FENCE_TRUNCATED")

    return issues


def run_pi_turn(
    pi_bin: str,
    port: int,
    session_dir: Path,
    session_id: str,
    workspace_dir: Path,
    prompt: str,
    env_base: dict,
    timeout_s: float = 75.0,
) -> dict:
    ext_main = REPO / "soma_bptt" / "chat" / "pi" / "mambanest.ts"
    ext_web = REPO / "pi_harness" / "runtime" / "pi" / "web.ts"
    cmd = [
        pi_bin,
        "-e", str(ext_main),
        "-e", str(ext_web),
        "--provider", "mambanest",
        "--model", "mambanest",
        "--no-mcp",
        "--no-extensions",
        "--no-skills",
        "--no-prompt-templates",
        "--no-context-files",
        "--tools", "read,bash,edit,write,web_search,web_fetch",
        "--session-dir", str(session_dir),
        "--session-id", session_id,
        "--mode", "json",
        "-p", prompt,
    ]
    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(workspace_dir),
            env=env_base,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        wall_s = time.time() - t0
    except subprocess.TimeoutExpired:
        return {
            "reply": "",
            "tool_calls": [],
            "wall_s": time.time() - t0,
            "timed_out": True,
            "rc": -9,
        }

    final_assistant_text = ""
    tool_calls: list[dict] = []
    tool_map: dict[str, dict] = {}

    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        etype = ev.get("type", "")
        if etype == "tool_execution_start":
            tc_id = ev.get("toolCallId", str(len(tool_calls)))
            rec = {
                "id": tc_id,
                "name": ev.get("toolName", ""),
                "args": ev.get("args", {}),
                "is_error": False,
                "result_preview": "",
            }
            tool_map[tc_id] = rec
            tool_calls.append(rec)
        elif etype == "tool_execution_end":
            tc_id = ev.get("toolCallId", "")
            rec = tool_map.get(tc_id)
            if rec is not None:
                rec["is_error"] = bool(ev.get("isError"))
                res = ev.get("result")
                if isinstance(res, dict):
                    c_list = res.get("content") or []
                    txt_parts = [c.get("text", "") for c in c_list if isinstance(c, dict)]
                    rec["result_preview"] = "\n".join(txt_parts)[:300]
                else:
                    rec["result_preview"] = str(res)[:300]
        elif etype == "message_end":
            msg = ev.get("message") or {}
            if msg.get("role") == "assistant":
                parts = []
                for c in msg.get("content") or []:
                    if isinstance(c, dict) and c.get("type") == "text":
                        parts.append(c.get("text", ""))
                if parts:
                    final_assistant_text = "".join(parts)

    # Fallback if json event format differs
    if not final_assistant_text and proc.stdout.strip() and not proc.stdout.strip().startswith("{"):
        final_assistant_text = proc.stdout.strip()

    return {
        "reply": final_assistant_text,
        "tool_calls": tool_calls,
        "wall_s": round(wall_s, 3),
        "timed_out": False,
        "rc": proc.returncode,
        "stderr_tail": "\n".join(proc.stderr.strip().splitlines()[-3:]) if proc.stderr else "",
    }


def query_nest_status(port: int) -> dict:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/status", timeout=3) as r:
            return json.loads(r.read().decode())
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["quick", "standard"], default="standard")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(EVAL_DIR / "eval_before_fixes.json"))
    args = ap.parse_args()

    suite = build_stratified_suite(seed=42, scale=args.scale)
    if args.limit > 0:
        suite = suite[: args.limit]

    venv_py = str(REPO / ".venv-chat" / "bin" / "python")
    pi_bin = str(REPO / ".pi-local" / "node_modules" / ".bin" / "pi")
    if not os.path.exists(pi_bin):
        pi_bin = shutil.which("pi") or pi_bin

    port = free_port()
    url = f"http://127.0.0.1:{port}"
    session_dir = Path(f"/tmp/mambanest_real_eval_sessions_{port}")
    workspace_dir = Path(f"/tmp/mambanest_real_eval_ws_{port}")
    session_dir.mkdir(parents=True, exist_ok=True)
    workspace_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["PATH"] = f"{REPO / '.venv-chat/bin'}:{REPO / 'bin'}:{REPO / 'runtime/node/bin'}:{REPO / 'runtime/bin'}:" + env.get("PATH", "")
    if (REPO / "runtime/tiktoken_cache").is_dir():
        env["TIKTOKEN_CACHE_DIR"] = str(REPO / "runtime/tiktoken_cache")
    if (REPO / "weights" / "pi-memgpt-4096").is_dir():
        env["MAMBANEST_CACHE"] = str(REPO / "weights")
        env["MAMBANEST_SOURCE"] = str(REPO / "weights")
        env["MAMBANEST_PI_SOURCE"] = str(REPO / "weights")
        env["MAMBANEST_TSHIRT_SOURCE"] = str(REPO / "weights/tshirt_seeds_grpo_v7")
        env["MAMBANEST_OFFLINE"] = "1"
    env["MAMBANEST_LIB"] = "pi-memgpt-4096"
    env["MAMBANEST_PRELOAD_MB"] = "680"
    env["MAMBANEST_QUANT"] = env.get("MAMBANEST_QUANT", "int4")
    env["MAMBANEST_SPEC_DRAFTER"] = env.get("MAMBANEST_SPEC_DRAFTER", "40m")
    env["MAMBANEST_URL"] = url
    env["MAMBANEST_CWD"] = str(workspace_dir)
    env["MAMBANEST_PI_TOOLS"] = "read,bash,edit,write,web_search,web_fetch"
    env["PI_OFFLINE"] = "1"

    srv_log_path = EVAL_DIR / f"server_eval_{port}.log"
    srv_cmd = [
        venv_py, "-m", "soma_bptt.chat", "serve",
        "--lib", "pi-memgpt-4096",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--preload-mb", "680",
    ]
    print(f"[1/3] Starting persistent MambaNest pi server on {url} ...", flush=True)
    srv_log_f = open(srv_log_path, "w")
    srv_proc = subprocess.Popen(srv_cmd, cwd=str(REPO), env=env, stdout=srv_log_f, stderr=subprocess.STDOUT, start_new_session=True)

    try:
        t0 = time.time()
        ready = False
        while time.time() - t0 < 180:
            if srv_proc.poll() is not None:
                raise RuntimeError(f"Server exited early! Log:\n{srv_log_path.read_text()[-1500:]}")
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
                    if json.loads(r.read().decode()).get("status") == "ok":
                        ready = True
                        break
            except Exception:
                time.sleep(0.3)
        if not ready:
            raise RuntimeError("Server failed to become ready in 180s")
        print(f"      Server ready in {time.time() - t0:.1f}s! Running {len(suite)} real chat sessions...", flush=True)

        results = []
        issue_counter: Counter = Counter()
        source_stats: dict[str, dict] = defaultdict(lambda: {"turns": 0, "clean_turns": 0, "issues": Counter()})
        tok_speeds: list[float] = []
        ram_trace: list[float] = []

        total_turns = sum(len(x["turns"]) for x in suite)
        done_turns = 0

        for s_idx, item in enumerate(suite):
            sess_uuid = str(uuid.uuid4())
            prev_prompts: list[str] = []
            prev_replies: list[str] = []
            turn_records = []

            for t_idx, user_turn in enumerate(item["turns"]):
                done_turns += 1
                res = run_pi_turn(
                    pi_bin=pi_bin,
                    port=port,
                    session_dir=session_dir,
                    session_id=sess_uuid,
                    workspace_dir=workspace_dir,
                    prompt=user_turn,
                    env_base=env,
                )
                nest = query_nest_status(port)
                last_stat = nest.get("last") or {}
                tps = float(last_stat.get("decode_tok_s") or nest.get("decode_tok_s") or 0.0)
                if tps == 0.0 and nest.get("line"):
                    m_tps = re.search(r"(\d+(?:\.\d+)?)\s*tok/s", nest["line"])
                    if m_tps:
                        tps = float(m_tps.group(1))
                mach = nest.get("machine") or {}
                ram_gb = float((mach.get("footprint_mb") or mach.get("rss_mb") or 0.0)) / 1024.0
                if tps > 0:
                    tok_speeds.append(tps)
                if ram_gb > 0:
                    ram_trace.append(ram_gb)

                issues = []
                if res["timed_out"]:
                    issues.append("TIMEOUT_75S")
                else:
                    issues = detect_failure_modes(
                        prompt=user_turn,
                        prev_prompts=prev_prompts,
                        prev_replies=prev_replies,
                        reply=res["reply"],
                        tool_calls=res["tool_calls"],
                        item=item,
                        turn_idx=t_idx,
                    )

                src = item["source"]
                source_stats[src]["turns"] += 1
                if not issues:
                    source_stats[src]["clean_turns"] += 1
                for iss in issues:
                    base_iss = iss.split("(")[0]
                    issue_counter[base_iss] += 1
                    source_stats[src]["issues"][base_iss] += 1

                prev_prompts.append(user_turn)
                prev_replies.append(res["reply"])

                rec = {
                    "turn_idx": t_idx,
                    "prompt": user_turn,
                    "reply": res["reply"],
                    "tool_calls": res["tool_calls"],
                    "wall_s": res["wall_s"],
                    "tok_per_s": round(tps, 1),
                    "rss_gb": round(ram_gb, 2),
                    "active_experts": nest.get("active_experts") or [],
                    "issues": issues,
                }
                if "ground_truth" in item:
                    rec["ground_truth"] = item["ground_truth"]
                turn_records.append(rec)

                status_tag = "OK" if not issues else "ISSUE: " + ", ".join(issues)
                tc_str = ",".join(tc["name"] for tc in res["tool_calls"]) if res["tool_calls"] else "-"
                print(
                    f"[{done_turns:3d}/{total_turns}] {item['id']:20s} t={t_idx} | {tps:5.1f} tok/s | {ram_gb:4.2f}GB | tools={tc_str:12s} | {status_tag[:75]}",
                    flush=True,
                )

            results.append({
                "id": item["id"],
                "source": item["source"],
                "category": item.get("category", ""),
                "turns": turn_records,
            })

        clean_total = sum(v["clean_turns"] for v in source_stats.values())
        summary = {
            "total_sessions": len(suite),
            "total_turns": total_turns,
            "clean_turns": clean_total,
            "clean_rate_pct": round(100.0 * clean_total / max(1, total_turns), 2),
            "median_tok_per_s": round(sorted(tok_speeds)[len(tok_speeds) // 2], 1) if tok_speeds else 0.0,
            "mean_tok_per_s": round(sum(tok_speeds) / len(tok_speeds), 1) if tok_speeds else 0.0,
            "ram_gb_start": ram_trace[0] if ram_trace else 0.0,
            "ram_gb_end": ram_trace[-1] if ram_trace else 0.0,
            "ram_gb_max": max(ram_trace) if ram_trace else 0.0,
            "issue_counts": dict(issue_counter.most_common()),
            "by_source": {
                k: {
                    "turns": v["turns"],
                    "clean_turns": v["clean_turns"],
                    "clean_rate_pct": round(100.0 * v["clean_turns"] / max(1, v["turns"]), 1),
                    "issues": dict(v["issues"]),
                }
                for k, v in source_stats.items()
            },
        }
        out_payload = {"summary": summary, "results": results}
        Path(args.out).write_text(json.dumps(out_payload, indent=2))
        print("\n=== SUMMARY ===")
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        try:
            os.killpg(srv_proc.pid, signal.SIGTERM)
        except Exception:
            srv_proc.terminate()
        srv_log_f.close()
        shutil.rmtree(session_dir, ignore_errors=True)
        shutil.rmtree(workspace_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
