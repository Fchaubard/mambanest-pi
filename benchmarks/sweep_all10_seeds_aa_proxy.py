#!/usr/bin/env python3
"""Unified All-10-Seed (`80k..4b`) Pure-MLX Benchmark Sweep for MambaNest `pi` (zero PyTorch dependency).

Sweeps every `seed_size` tier (`80k, 400k, 800k, 4m, 8m, 40m, 80m, 400m, 800m, 4b`) with `k = 4`
routed `81M` experts (`Seed + Top-3 Routed Experts`), isolating each `seed_size` in a clean child
process so Unified/CPU RAM (`GB`) and Metal compile caches never bleed across sizes, and reports:
  1. Decode Speed (`tok/s`) on Apple Silicon MLX (`int4` speculative & `int6` lossless),
  2. Unified / CPU RAM (`GB`) (`ps -o rss=` current resident & `ru_maxrss` peak resident),
  3. AA Index Proxy Perplexity (`AA-dev` task-level index-weighted NLL & `exp(NLL)` Index PPL
     across `terminal-bench-4.0`, `terminal-bench-science`, and `aa-omniscience`),
  4. AA Index Proxy Task Completion `%` on held-out `grpo_v5_val_400.jsonl` (`pi_tool`, `self_grep`,
     `python_algo`, `grounded_search`, `tool_abstain_chat`) using deterministic sandbox execution.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np

ALL_10_SEEDS: tuple[str, ...] = ("80k", "400k", "800k", "4m", "8m", "40m", "80m", "400m", "800m", "4b")

DEFAULT_BUNDLE = Path("/Volumes/MambaNestLib/MambaNest-Mac-Prof-v10")
DEFAULT_EVAL_ROOT = Path("/Volumes/MambaNestLib/v10_eval_sets")

TOKEN_ID_MASK = 0xFFFFFF
SEGMENT_ID = 200025
EOT_ID = 199999
TOOL_CALL_ID = 200021
END_TOOL_CALL_ID = 200022
SPECIAL_END = 200032

SPEED_PROMPTS: tuple[str, ...] = (
    "Write a Python function `merge_intervals(intervals)` that merges overlapping [start, end] pairs and include 3 assert tests.",
    "Explain how state space duality in Mamba-2 enables parallel training and linear-time autoregressive decoding in 4 concise bullet points.",
)

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_LIST_ITEM_RE = re.compile(r"^\s*(?:\d+[.)]|[-*])\s+\S+", re.MULTILINE)


def current_rss_gb() -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
        return int(out) / (1024.0 * 1024.0)
    except Exception:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 3)


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 3)


def stratified_pick_tasks(tasks: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    if cap <= 0 or len(tasks) <= cap:
        return tasks
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for t in tasks:
        by_dom.setdefault(str(t.get("domain", "other")), []).append(t)
    doms = sorted(by_dom.keys())
    cursors = {d: 0 for d in doms}
    picked: list[dict[str, Any]] = []
    while len(picked) < cap:
        prog = False
        for d in doms:
            if cursors[d] < len(by_dom[d]):
                picked.append(by_dom[d][cursors[d]])
                cursors[d] += 1
                prog = True
                if len(picked) >= cap:
                    break
        if not prog:
            break
    return picked


def _safe_resolve(ws: Path, raw_path: str) -> Path:
    ws_r = ws.resolve()
    cand = Path(raw_path)
    if cand.is_absolute():
        s = str(cand)
        if s == "/work" or s.startswith("/work/"):
            rel = s[len("/work") :].lstrip("/")
            target = (ws_r / rel).resolve()
        elif str(cand.resolve()).startswith(str(ws_r)):
            target = cand.resolve()
        else:
            raise PermissionError(f"Path outside sandbox: {raw_path}")
    else:
        target = (ws_r / cand).resolve()
    if not (str(target) == str(ws_r) or str(target).startswith(str(ws_r) + os.sep)):
        raise PermissionError(f"Path escapes workspace: {raw_path}")
    return target


def _run_sandboxed_bash(cmd: str, ws: Path, timeout_sec: float = 2.5) -> tuple[int, str]:
    bad_patterns = (
        "rm -rf /", "sudo ", "pkill", "killall", "shutdown", "reboot", "/workspace",
        "/usr/local/bin", "/usr/bin", "/bin/", "/sbin/", "/etc/", "/root",
    )
    if any(bp in cmd for bp in bad_patterns):
        return 126, "Error: command blocked by sandbox policy"
    ws_str = str(ws.resolve())
    mapped_cmd = cmd.replace("/work/", ws_str + "/").replace(" /work", f" {ws_str}")
    venv_bin = str(Path(sys.executable).resolve().parent)
    cur_path = os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")
    full_path = f"{venv_bin}:{cur_path}" if venv_bin not in cur_path.split(":") else cur_path
    env = {
        "PATH": full_path,
        "HOME": ws_str,
        "TMPDIR": ws_str,
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": "C.UTF-8",
    }
    proc = subprocess.run(
        ["bash", "-c", mapped_cmd],
        cwd=ws_str,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        stdin=subprocess.DEVNULL,
    )
    out = ((proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")).strip()
    return int(proc.returncode), out[:2400]


def _create_workspace(initial_files: Mapping[str, str]) -> Path:
    ws = Path(tempfile.mkdtemp(prefix="mn_aa_sbx_"))
    ws_r = ws.resolve()
    for rel, content in (initial_files or {}).items():
        p = (ws_r / rel).resolve()
        if not str(p).startswith(str(ws_r)):
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(content), encoding="utf-8")
    return ws


def _snapshot_workspace(ws: Path | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if ws is None or not ws.exists():
        return out
    root = ws.resolve()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(root))
            if rel.startswith((".pytest_cache/", "__pycache__/")) or "/__pycache__/" in rel or rel.endswith(".pyc"):
                continue
            try:
                out[rel] = p.read_text(encoding="utf-8", errors="replace")[:32768]
            except Exception:
                out[rel] = "<binary>"
    return out


def _execute_pi_tool_call(raw_json: str, ws: Path, task: Mapping[str, Any], fmt_mod: Any, timeout_sec: float = 2.5) -> dict[str, Any]:
    parsed = fmt_mod.parse_call(raw_json)
    if parsed is None:
        return {"raw": raw_json, "ok": False, "valid": False, "name": "", "args": {}, "error": True, "output": "Error: invalid JSON tool call"}
    name, args = parsed
    if name == "edit" and isinstance(args, dict) and not isinstance(args.get("edits"), list):
        ot = args.get("oldText", args.get("old_text"))
        nt = args.get("newText", args.get("new_text"))
        if isinstance(ot, str) and isinstance(nt, str):
            args = {k: v for k, v in args.items() if k not in ("oldText", "old_text", "newText", "new_text")}
            args["edits"] = [{"oldText": ot, "newText": nt}]

    allowed_tools = fmt_mod.PI_TOOLS + fmt_mod.WEB_TOOLS
    err_reason = fmt_mod.check_call(name, args, tools=allowed_tools)
    if err_reason is not None:
        return {"raw": raw_json, "ok": True, "valid": False, "name": name, "args": args, "error": True, "output": f"Error: invalid tool call ({err_reason})"}

    try:
        if name == "read":
            tp = _safe_resolve(ws, args["path"])
            if not tp.is_file():
                return {"raw": raw_json, "ok": True, "valid": True, "name": name, "args": args, "error": True, "output": f"ENOENT: no such file '{args['path']}'"}
            lines = tp.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            off = max(1, int(args.get("offset", 1)))
            lim = max(1, int(args.get("limit", 200)))
            chunk = "".join(lines[off - 1 : off - 1 + lim])
            return {"raw": raw_json, "ok": True, "valid": True, "name": name, "args": args, "error": False, "output": chunk or "(empty file)"}
        if name == "write":
            tp = _safe_resolve(ws, args["path"])
            tp.parent.mkdir(parents=True, exist_ok=True)
            content = str(args["content"])
            tp.write_text(content, encoding="utf-8")
            return {"raw": raw_json, "ok": True, "valid": True, "name": name, "args": args, "error": False, "output": f"Successfully wrote {len(content)} bytes to {args['path']}"}
        if name == "edit":
            tp = _safe_resolve(ws, args["path"])
            if not tp.is_file():
                return {"raw": raw_json, "ok": True, "valid": True, "name": name, "args": args, "error": True, "output": f"ENOENT: no such file '{args['path']}'"}
            txt = tp.read_text(encoding="utf-8", errors="replace")
            for ed in args["edits"]:
                cnt = txt.count(ed["oldText"])
                if cnt != 1:
                    return {"raw": raw_json, "ok": True, "valid": True, "name": name, "args": args, "error": True, "output": f"Edit error: oldText matched {cnt} times"}
                txt = txt.replace(ed["oldText"], ed["newText"], 1)
            tp.write_text(txt, encoding="utf-8")
            return {"raw": raw_json, "ok": True, "valid": True, "name": name, "args": args, "error": False, "output": f"Successfully edited {args['path']}"}
        if name == "bash":
            rc, out_b = _run_sandboxed_bash(str(args["command"]), ws, min(float(args.get("timeout", timeout_sec)), timeout_sec))
            if rc != 0:
                return {"raw": raw_json, "ok": True, "valid": True, "name": name, "args": args, "error": True, "output": f"{out_b}\n[exit code {rc}]".strip()}
            return {"raw": raw_json, "ok": True, "valid": True, "name": name, "args": args, "error": False, "output": out_b or "(command exited with 0, no output)"}
        if name == "web_search":
            results = task.get("mock_search_results") or []
            lines = [f"[{idx}] {r['title']}\n    URL: {r['url']}\n    Snippet: {r['snippet']}" for idx, r in enumerate(results, 1)]
            return {"raw": raw_json, "ok": True, "valid": True, "name": name, "args": args, "error": False, "output": "\n\n".join(lines) if lines else "No results found."}
        if name == "web_fetch":
            url = str(args["url"])
            pages = task.get("mock_pages") or {}
            if url in pages:
                return {"raw": raw_json, "ok": True, "valid": True, "name": name, "args": args, "error": False, "output": str(pages[url])[:2400]}
            return {"raw": raw_json, "ok": True, "valid": True, "name": name, "args": args, "error": True, "output": f"HTTP 404: page not cached for {url}"}
    except subprocess.TimeoutExpired:
        return {"raw": raw_json, "ok": True, "valid": True, "name": name, "args": args, "error": True, "output": f"Error: command timed out after {timeout_sec:.1f}s"}
    except Exception as exc:
        return {"raw": raw_json, "ok": True, "valid": True, "name": name, "args": args, "error": True, "output": f"Error: {type(exc).__name__}: {exc}"}

    return {"raw": raw_json, "ok": False, "valid": False, "name": name, "args": args, "error": True, "output": f"Unknown tool {name}"}


def _has_repeat_loop(text: str, tool_calls: list[dict[str, Any]]) -> bool:
    words = text.lower().split()
    if len(words) >= 32:
        counts: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 5):
            ng = tuple(words[i : i + 6])
            c = counts.get(ng, 0) + 1
            if c >= 4:
                return True
            counts[ng] = c
    if len(tool_calls) >= 3:
        raws = [str(tc.get("raw", "")) for tc in tool_calls]
        if len(set(raws[-3:])) == 1:
            return True
    return False


def _score_task_pure(
    task: Mapping[str, Any],
    gen_ids: list[int],
    assistant_turns: list[str],
    tool_calls: list[dict[str, Any]],
    unclosed_tag: bool,
    ws: Path | None,
    post_files: Mapping[str, str],
) -> int:
    """Return 1 if task passes exact deterministic verifier, else 0."""
    domain = str(task.get("domain", "pi_tool"))
    final_ans = (assistant_turns[-1] if assistant_turns else "").strip()
    all_ans = "\n".join(assistant_turns)
    looped = _has_repeat_loop(all_ans, tool_calls)

    if domain == "tool_abstain_chat":
        if tool_calls or any(int(t) in (TOOL_CALL_ID, END_TOOL_CALL_ID) for t in gen_ids):
            return 0
        if unclosed_tag or looped or not final_ans:
            return 0
        low = final_ans.lower()
        if any(b in low for b in ("as an ai", "as a language model", "<tool_call>", "<|im_")):
            return 0
        forbid = [str(x).lower() for x in (task.get("forbid_contain") or ())]
        if any(f in low for f in forbid if f):
            return 0
        words = final_ans.split()
        if len(words) < int(task.get("min_words", 2)) or len(words) > int(task.get("max_words", 450)):
            return 0
        must_all = [str(x).lower() for x in (task.get("must_contain_all") or ())]
        must_any = [str(x).lower() for x in (task.get("must_contain_any") or ())]
        if must_all and not all(m in low for m in must_all):
            return 0
        if must_any and not any(m in low for m in must_any):
            return 0
        if task.get("expect_list_count") and len(_LIST_ITEM_RE.findall(final_ans)) != int(task["expect_list_count"]):
            return 0
        if task.get("expect_sentence_count"):
            cleaned_s = re.sub(r"```.*?```", " ", final_ans, flags=re.DOTALL).strip()
            cleaned_s = re.sub(r"\b(?:U\.S|U\.K|Dr|Mr|Mrs|Ms|Prof|Sr|Jr|vs|etc|e\.g|i\.e)\.", "ABBR", cleaned_s, flags=re.IGNORECASE)
            cleaned_s = re.sub(r"(\d)\.(\d)", r"\1_DEC_\2", cleaned_s)
            sents = [p.strip() for p in re.split(r"[.!?]+(?:\s+|$)", cleaned_s) if p.strip()]
            if len(sents) != int(task["expect_sentence_count"]):
                return 0
        if task.get("test_code"):
            fn_name = str(task.get("fn_name", ""))
            m_blocks = _CODE_BLOCK_RE.findall(final_ans)
            code = next((b.strip() for b in m_blocks if f"def {fn_name}" in b), m_blocks[0].strip() if m_blocks else "")
            if not code:
                return 0
            sbx = Path(tempfile.mkdtemp(prefix="pyneg_"))
            try:
                sp = sbx / "_run.py"
                sp.write_text(code + "\n\n" + str(task["test_code"]) + "\nprint('PASS_OK')\n", encoding="utf-8")
                pr = subprocess.run([sys.executable, "-I", str(sp)], cwd=str(sbx), capture_output=True, text=True, timeout=1.5, stdin=subprocess.DEVNULL)
                if pr.returncode != 0 or "PASS_OK" not in (pr.stdout or ""):
                    return 0
            except Exception:
                return 0
            finally:
                shutil.rmtree(sbx, ignore_errors=True)
        return 1

    if domain == "self_grep":
        targets = [str(x) for x in (task.get("targets") or ())]
        distractors = [str(x) for x in (task.get("distractors") or ())]
        ans_low = final_ans.lower()
        exact_hit = bool(final_ans) and all(t.lower() in ans_low for t in targets)
        bleed = any(d.lower() in ans_low and d.lower() not in [t.lower() for t in targets] for d in distractors)
        return int(exact_hit and not bleed and not looped and not unclosed_tag)

    if domain == "python_algo":
        allow_bt = bool(task.get("allow_bash_selftest", False))
        if (not allow_bt and tool_calls) or (allow_bt and (len(tool_calls) > 2 or any(tc.get("name") != "bash" or not tc.get("valid") for tc in tool_calls))):
            return 0
        fn_name = str(task["fn_name"])
        m_blocks = _CODE_BLOCK_RE.findall(final_ans or all_ans)
        code = next((b.strip() for b in m_blocks if f"def {fn_name}" in b), m_blocks[0].strip() if m_blocks else "")
        if not code or unclosed_tag or looped:
            return 0
        try:
            ast.parse(code)
        except SyntaxError:
            return 0
        sbx = Path(tempfile.mkdtemp(prefix="pyalg_"))
        try:
            sp = sbx / "_runner.py"
            sp.write_text(code + "\n\n" + str(task["test_code"]) + "\nprint('ALL_TESTS_OK')\n", encoding="utf-8")
            pr = subprocess.run([sys.executable, "-I", str(sp)], cwd=str(sbx), capture_output=True, text=True, timeout=1.5, stdin=subprocess.DEVNULL)
            return int(pr.returncode == 0 and "ALL_TESTS_OK" in (pr.stdout or ""))
        except Exception:
            return 0
        finally:
            shutil.rmtree(sbx, ignore_errors=True)

    if domain == "grounded_search":
        called_s = any(tc.get("valid") and tc.get("name") == "web_search" for tc in tool_calls)
        fetch_cnt = sum(1 for tc in tool_calls if tc.get("valid") and tc.get("name") == "web_fetch")
        unnecessary_fetch = bool(task.get("forbid_fetch", True)) and (fetch_cnt > 0)
        malformed = any((not tc.get("ok")) or (not tc.get("valid")) for tc in tool_calls)
        low = final_ans.lower()
        must_all = [str(x).lower() for x in (task.get("must_contain_all") or ())]
        must_any = [str(x).lower() for x in (task.get("must_contain_any") or ())]
        forbid = [str(x).lower() for x in (task.get("forbid_contain") or ())]
        ok_g = bool(final_ans) and all(m in low for m in must_all) and (any(m in low for m in must_any) if must_any else True)
        bleed = any(f in low for f in forbid)
        fictional_bday = bool(task.get("is_fictional", False)) and bool(re.search(r"\b(?:born|birth)\b.*?\b(?:19|20)\d{2}\b", final_ans, flags=re.IGNORECASE))
        pen = (not called_s) or bleed or fictional_bday or unnecessary_fetch or malformed or unclosed_tag or looped
        return int(called_s and ok_g and not pen)

    # `pi_tool`
    files_now = dict(post_files)
    init_files = dict(task.get("initial_files") or {})
    malformed = any((not tc.get("ok")) or (not tc.get("valid")) for tc in tool_calls)
    valid_calls = [tc for tc in tool_calls if tc.get("ok") and tc.get("valid")]
    called_bash = any(tc.get("name") == "bash" for tc in valid_calls)
    req_bash = bool(task.get("require_bash", False))
    unsolicited_write = False
    if bool(task.get("read_only", False)):
        if files_now != init_files:
            unsolicited_write = True
    elif not bool(task.get("allow_extra_temp_files", False)):
        allowed_mod = set(task.get("allowed_modified_files") or ()) | set(init_files.keys()) | set((task.get("expect_files") or {}).keys())
        if allowed_mod and any(k not in allowed_mod for k in files_now):
            unsolicited_write = True
    if malformed or unclosed_tag or looped or unsolicited_write or (req_bash and not called_bash) or not valid_calls:
        return 0

    disk_ok = True
    for rel, fspec in (task.get("expect_files") or {}).items():
        if rel not in files_now:
            disk_ok = False
            break
        fc = files_now[rel]
        if "exact" in fspec and fc.strip() != str(fspec["exact"]).strip():
            disk_ok = False
            break
        if any(str(sub) not in fc for sub in fspec.get("contains", ())):
            disk_ok = False
            break
        if any(str(fsub) in fc for fsub in fspec.get("not_contains", ())):
            disk_ok = False
            break
        if "expect_json" in fspec:
            try:
                parsed_j = json.loads(fc)
                for jk, jv in fspec["expect_json"].items():
                    if not isinstance(parsed_j, dict) or jk not in parsed_j:
                        disk_ok = False
                        break
                    gv = parsed_j[jk]
                    if isinstance(jv, float):
                        if not isinstance(gv, (int, float)) or abs(float(gv) - jv) > 1e-3:
                            disk_ok = False
                            break
                    elif gv != jv:
                        disk_ok = False
                        break
            except Exception:
                disk_ok = False
            if not disk_ok:
                break

    for forbid_rel in (task.get("forbid_files") or ()):
        if forbid_rel in files_now:
            disk_ok = False
            break

    if disk_ok and task.get("verify_cmd") and ws is not None and ws.exists():
        try:
            rc_v, out_v = _run_sandboxed_bash(str(task["verify_cmd"]), ws, 2.5)
            if rc_v != 0 or (task.get("verify_stdout") and str(task["verify_stdout"]) not in out_v):
                disk_ok = False
        except Exception:
            disk_ok = False

    ans_norm = final_ans.replace(",", "").lower()
    if ws is not None:
        ws_res = str(ws.resolve()).lower()
        ans_norm_ws = ans_norm.replace(ws_res, "/work").replace(str(ws).lower(), "/work")
    else:
        ans_norm_ws = ans_norm

    raw_expect = task.get("expect_answer") if "expect_answer" in task else task.get("must_contain_all")
    raw_forbid = task.get("forbid_answer") if "forbid_answer" in task else task.get("forbid_contain")
    expect_ans = [str(x).lower() for x in (raw_expect or ())]
    must_any_pi = [str(x).lower() for x in (task.get("must_contain_any") or ())]
    forbid_ans = [str(x).lower() for x in (raw_forbid or ())]
    ans_ok = (
        bool(final_ans)
        and all((e in ans_norm or e in ans_norm_ws) for e in expect_ans)
        and (any((m in ans_norm or m in ans_norm_ws) for m in must_any_pi) if must_any_pi else True)
        and not any(f in ans_norm for f in forbid_ans if f)
    )
    return int(disk_ok and ans_ok)


def score_aa_dev_index_ppl(
    engine: Any,
    aa_dev_dir: Path,
    docs_per_test: int = 0,
    route_every: int = 4096,
) -> dict[str, Any]:
    """Compute AA-dev task-level index-weighted NLL & PPL (`exp(loss_tasks)`) across AA Index v5.0.1 public sub-tests."""
    tokens_u32 = np.fromfile(aa_dev_dir / "docs.bin", dtype="<u4")
    mask_u8 = np.fromfile(aa_dev_dir / "mask.bin", dtype=np.uint8)
    doc_index = json.loads((aa_dev_dir / "doc_index.json").read_text(encoding="utf-8"))
    manifest = json.loads((aa_dev_dir / "manifest.json").read_text(encoding="utf-8"))
    weights = manifest.get("index_weights") or {
        "terminal-bench-4.0": 0.10,
        "terminal-bench-science": 0.15,
        "aa-omniscience": 0.15,
    }

    tokens_clean = (tokens_u32 & TOKEN_ID_MASK).astype(np.int64)
    tokens_safe = np.where((tokens_clean >= SPECIAL_END) & (tokens_clean != EOT_ID), 198, tokens_clean)

    by_source: dict[str, list[dict[str, Any]]] = {}
    for d in doc_index:
        by_source.setdefault(str(d.get("source", "other")), []).append(d)

    selected_docs: list[dict[str, Any]] = []
    for src_name, dlist in sorted(by_source.items()):
        if docs_per_test > 0 and len(dlist) > docs_per_test:
            eff_cap = max(docs_per_test * 3, 60) if src_name == "aa-omniscience" else docs_per_test
            if len(dlist) > eff_cap:
                idx_arr = np.linspace(0, len(dlist) - 1, eff_cap, dtype=np.int64)
                selected_docs.extend(dlist[int(i)] for i in idx_arr)
            else:
                selected_docs.extend(dlist)
        else:
            selected_docs.extend(dlist)

    per_test_task_losses: dict[str, list[float]] = {}
    per_test_tok_loss: dict[str, float] = {}
    per_test_tok_cnt: dict[str, int] = {}
    t0 = time.perf_counter()

    for doc in selected_docs:
        ds = int(doc["start"])
        dl = int(doc["len"])
        src_name = str(doc.get("source", "other"))
        pos = ds
        end = ds + dl
        doc_loss_sum = 0.0
        doc_tok_cnt = 0
        while pos < end:
            rem = tokens_clean[pos:end]
            seg_hits = np.flatnonzero(rem[1:route_every] == SEGMENT_ID)
            ln = int(seg_hits[0] + 1) if seg_hits.size > 0 else min(route_every, end - pos)
            if ln >= 2:
                seg_mask = mask_u8[pos + 1 : pos + ln] != 0
                if bool(seg_mask.any()):
                    seg_ids = tokens_safe[pos : pos + ln].tolist()
                    rel_sc = np.flatnonzero(seg_mask)
                    first_r = int(rel_sc[0]) if rel_sc.size > 0 else min(len(seg_ids), 256)
                    prompt_ids = seg_ids[: max(8, first_r + 1)]
                    if engine.router is not None and engine.k > 1:
                        names, z = engine.router.scores(prompt_ids)
                        top_exp_idx = np.argsort(z[1:])[::-1][: engine.k - 1] + 1
                        chosen_idx = [0, *top_exp_idx.tolist()]
                        members = [names[j] for j in chosen_idx]
                        lw = np.asarray([z[j] for j in chosen_idx], dtype=np.float32)
                        engine.reset()
                        engine.set_members(members, lw)
                    sc = engine.score(seg_ids, chunk=256)
                    nll_seg = sc["mix"].astype(np.float64)
                    doc_loss_sum += float(nll_seg[seg_mask].sum())
                    doc_tok_cnt += int(seg_mask.sum())
            pos += ln
        if doc_tok_cnt > 0:
            per_test_task_losses.setdefault(src_name, []).append(doc_loss_sum / float(doc_tok_cnt))
            per_test_tok_loss[src_name] = per_test_tok_loss.get(src_name, 0.0) + doc_loss_sum
            per_test_tok_cnt[src_name] = per_test_tok_cnt.get(src_name, 0) + doc_tok_cnt

    by_test_out: dict[str, Any] = {}
    w_sum = 0.0
    weighted_task_nll = 0.0
    tot_loss_all = 0.0
    tot_tok_all = 0
    for s_name, t_losses in sorted(per_test_task_losses.items()):
        w_s = float(weights.get(s_name, 0.0))
        lt = float(np.mean(t_losses))
        ltok = per_test_tok_loss[s_name] / float(max(1, per_test_tok_cnt[s_name]))
        by_test_out[s_name] = {
            "tasks": len(t_losses),
            "scored_tokens": per_test_tok_cnt[s_name],
            "weight": w_s,
            "loss_tasks": round(lt, 5),
            "ppl_tasks": round(math.exp(min(20.0, lt)), 3),
            "loss_tokens": round(ltok, 5),
        }
        w_sum += w_s
        weighted_task_nll += w_s * lt
        tot_loss_all += per_test_tok_loss[s_name]
        tot_tok_all += per_test_tok_cnt[s_name]

    idx_nll = (weighted_task_nll / w_sum) if w_sum > 0 else 0.0
    tok_nll = (tot_loss_all / float(max(1, tot_tok_all))) if tot_tok_all > 0 else 0.0
    return {
        "n_docs_scored": len(selected_docs),
        "scored_tokens": tot_tok_all,
        "aa_index_weighted_nll": round(idx_nll, 5),
        "aa_index_weighted_ppl": round(math.exp(min(20.0, idx_nll)), 3),
        "token_nll": round(tok_nll, 5),
        "token_ppl": round(math.exp(min(20.0, tok_nll)), 4),
        "by_test": by_test_out,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def eval_aa_proxy_tasks_mlx(
    session: Any,
    engine: Any,
    tasks_jsonl: Path,
    bundle_root: Path,
    num_tasks: int = 50,
    max_new_tokens: int = 256,
    max_tool_turns: int = 3,
) -> dict[str, Any]:
    """Run held-out multi-turn AA proxy tasks (`grpo_v5_val_400.jsonl`) through live Mac MLX `PiSession` (`k=4`)."""
    sys.path.insert(0, str(bundle_root))
    from pi_harness import format as fmt_mod
    from soma_bptt.data.chatfmt import Turn

    all_tasks = [json.loads(ln) for ln in tasks_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tasks = stratified_pick_tasks(all_tasks, num_tasks)

    engine.sampler.temperature = 0.0
    engine.sampler.min_p = 0.0
    engine.sampler.repetition_penalty = 1.02

    pi_sess = getattr(session, "pi", session)
    passed = 0
    by_dom: dict[str, list[int]] = {}
    t0 = time.perf_counter()

    for task in tasks:
        dom = str(task.get("domain", "pi_tool"))
        use_ws = (
            dom in ("pi_tool", "grounded_search", "stirrup_tool")
            or (dom == "aa_omniscience" and str(task.get("abstention_mode", "")).startswith("tools_on"))
            or (dom == "python_algo" and bool(task.get("allow_bash_selftest", False)))
        )
        ws = _create_workspace(task.get("initial_files") or {}) if use_ws else None
        prompt_ids = [int(x) for x in task["prompt_ids"]]
        has_tape = bool(task.get("has_tape_flag", True))

        try:
            pi_sess.reset()
            pi_sess.tape = has_tape
            pi_sess.started = True
            pi_sess.open_turn = False
            if engine.router is not None and engine.k > 1:
                names, z = engine.router.scores(prompt_ids)
                top_exp_idx = np.argsort(z[1:])[::-1][: engine.k - 1] + 1
                chosen_idx = [0, *top_exp_idx.tolist()]
                members = [names[j] for j in chosen_idx]
                lw = np.asarray([z[j] for j in chosen_idx], dtype=np.float32)
                engine.set_members(members, lw)
            if getattr(engine, "takes_scored", False):
                engine.feed(prompt_ids, scored=[False] * len(prompt_ids))
            else:
                engine.feed(prompt_ids)

            assistant_turns: list[str] = []
            tool_calls_rec: list[dict[str, Any]] = []
            unclosed = False

            for _turn_i in range(max_tool_turns + 1):
                pieces: list[str] = []
                turn_calls: list[dict[str, Any]] = []
                for ev_kind, payload in pi_sess.answer(max_new=max_new_tokens):
                    if ev_kind == "text":
                        pieces.append(str(payload))
                    elif ev_kind == "call":
                        turn_calls.append(dict(payload))
                txt_turn = "".join(pieces)
                if txt_turn or not turn_calls:
                    assistant_turns.append(txt_turn)

                if not turn_calls:
                    break
                if any(c.get("unclosed") for c in turn_calls):
                    unclosed = True
                    for c in turn_calls:
                        tool_calls_rec.append({"raw": c.get("raw", ""), "ok": False, "valid": False, "name": "", "args": {}, "error": True, "output": ""})
                    break
                if not use_ws or ws is None or _turn_i >= max_tool_turns:
                    for c in turn_calls:
                        tool_calls_rec.append({"raw": c.get("raw", ""), "ok": bool(c.get("ok")), "valid": bool(c.get("ok")), "name": c.get("name", ""), "args": c.get("arguments") or {}, "error": False, "output": ""})
                    break

                tc0 = turn_calls[0]
                res_tc = _execute_pi_tool_call(str(tc0.get("raw", "")), ws, task, fmt_mod=fmt_mod)
                tool_calls_rec.append(res_tc)
                pi_sess.read([Turn("tool", str(res_tc.get("output", "")))])

            full_ids = [int(x) for x in getattr(engine, "tokens", prompt_ids)]
            gen_ids = full_ids[len(prompt_ids) :] if len(full_ids) >= len(prompt_ids) else []
            post_files = _snapshot_workspace(ws) if ws is not None else {}
            p_bit = _score_task_pure(
                task=task,
                gen_ids=gen_ids,
                assistant_turns=assistant_turns,
                tool_calls=tool_calls_rec,
                unclosed_tag=unclosed,
                ws=ws,
                post_files=post_files,
            )
            passed += p_bit
            by_dom.setdefault(dom, []).append(p_bit)
        finally:
            if ws is not None:
                shutil.rmtree(ws, ignore_errors=True)

    n_tot = max(1, len(tasks))
    return {
        "n_tasks": len(tasks),
        "pass_at_1_pct": round(100.0 * passed / n_tot, 2),
        "by_domain_pass_pct": {k: round(100.0 * sum(v) / max(1, len(v)), 2) for k, v in sorted(by_dom.items())},
        "by_domain_counts": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_dom.items())},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def run_single_seed_worker(args: argparse.Namespace) -> dict[str, Any]:
    bundle_root = Path(args.bundle_root)
    weights_root = bundle_root / "weights"
    tshirt_dir = weights_root / "tshirt_seeds_grpo_v10"
    eval_root = Path(args.eval_root)

    for k_env in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "WASABI_ACCESS_KEY", "WASABI_SECRET_KEY"):
        os.environ.pop(k_env, None)
    os.environ["MAMBANEST_OFFLINE"] = "1"
    os.environ["MAMBANEST_CACHE"] = str(weights_root)
    os.environ["MAMBANEST_SOURCE"] = str(weights_root)
    os.environ["MAMBANEST_PI_SOURCE"] = str(weights_root)
    os.environ["MAMBANEST_TSHIRT_SOURCE"] = str(tshirt_dir)
    os.environ["MAMBANEST_LIB"] = "pi-wholenest-v10"
    os.environ["TIKTOKEN_CACHE_DIR"] = str(bundle_root / "runtime" / "tiktoken_cache")
    if args.quant:
        os.environ["MAMBANEST_QUANT"] = args.quant
    else:
        os.environ.pop("MAMBANEST_QUANT", None)
    os.environ["MAMBANEST_SPEC_DRAFTER"] = args.drafter

    sys.path.insert(0, str(bundle_root))
    from pi_harness.runtime import mac

    sz = args.single_seed
    build_args = SimpleNamespace(
        lib="pi-wholenest-v10",
        manifest="wholenest_v10",
        source=str(weights_root),
        dtype="float16",
        preload_mb=None,
        k=args.k,
        k_explicit=True,
        weights="auto",
        temp=0.0,
        min_p=0.0,
        top_k=0,
        rep=1.0,
        seed=42,
        reroute="turn",
        reroute_explicit=True,
        reroute_every=None,
        seed_size=sz,
        seed_slot="forced",
        first_route="prompt",
        system="",
        max_tokens=160,
    )
    t_load0 = time.perf_counter()
    session, engine, library = mac.build(build_args, log=lambda *a, **kw: None)
    if hasattr(engine, "warmup_compile"):
        engine.warmup_compile(log=lambda *a, **kw: None)
    load_sec = time.perf_counter() - t_load0

    os.environ["MAMBANEST_SPEC_DECODE"] = "1"
    session.reset()
    _ = "".join(session.ask("Write a 2-line Python add(a, b) function.", max_new=32))

    spec_speeds: list[float] = []
    for p in SPEED_PROMPTS:
        session.reset()
        _ = "".join(session.ask(p, max_new=128))
        spec_speeds.append(float(session.last.get("decode_tok_s", 0.0)))

    os.environ["MAMBANEST_SPEC_DECODE"] = "0"
    nospec_speeds: list[float] = []
    for p in SPEED_PROMPTS[:1]:
        session.reset()
        _ = "".join(session.ask(p, max_new=96))
        nospec_speeds.append(float(session.last.get("decode_tok_s", 0.0)))

    os.environ["MAMBANEST_SPEC_DECODE"] = "1"
    rss_cur = current_rss_gb()
    rss_pk = peak_rss_gb()

    meta_p = tshirt_dir / sz / "meta.json"
    meta_doc = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}

    out: dict[str, Any] = {
        "seed_size": sz,
        "k": args.k,
        "quant": args.quant or "int6",
        "v10_post_trained": bool(meta_doc.get("v10_post_trained", False)),
        "checkpoint_label": meta_doc.get("label", sz),
        "n_experts_loaded": len(library.experts),
        "load_sec": round(load_sec, 2),
        "decode_tok_s_spec": round(float(np.mean(spec_speeds)), 1),
        "decode_tok_s_nospec": round(float(np.mean(nospec_speeds)), 1),
        "ram_rss_gb": round(rss_cur, 2),
        "ram_peak_gb": round(rss_pk, 2),
    }

    aa_dev_dir = eval_root / "AA-dev"
    if aa_dev_dir.is_dir() and args.aa_docs_per_test >= 0:
        out["aa_dev"] = score_aa_dev_index_ppl(engine, aa_dev_dir, docs_per_test=args.aa_docs_per_test)

    tasks_p = eval_root / "grpo_v5_val_400.jsonl"
    if tasks_p.is_file() and args.num_tasks > 0:
        out["aa_tasks"] = eval_aa_proxy_tasks_mlx(
            session=session,
            engine=engine,
            tasks_jsonl=tasks_p,
            bundle_root=bundle_root,
            num_tasks=args.num_tasks,
            max_new_tokens=args.max_new_tokens,
        )

    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle-root", default=str(DEFAULT_BUNDLE))
    ap.add_argument("--eval-root", default=str(DEFAULT_EVAL_ROOT))
    ap.add_argument("--seeds", default=",".join(ALL_10_SEEDS))
    ap.add_argument("--single-seed", default="", help="Internal single-seed child worker flag")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--quant", default="int4")
    ap.add_argument("--drafter", default="80m")
    ap.add_argument("--aa-docs-per-test", type=int, default=8, help="0 = full 436 AA-dev docs; -1 = skip AA-dev")
    ap.add_argument("--num-tasks", type=int, default=50, help="Number of stratified tasks from grpo_v5_val_400.jsonl (400 = all)")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.single_seed:
        res = run_single_seed_worker(args)
        print("SINGLE_SEED_JSON:" + json.dumps(res), flush=True)
        return 0

    seeds = [s.strip() for s in args.seeds.split(",") if s.strip()]
    all_results: list[dict[str, Any]] = []
    out_path = Path(args.out) if args.out else None

    for sz in seeds:
        t0 = time.perf_counter()
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--bundle-root", args.bundle_root,
            "--eval-root", args.eval_root,
            "--single-seed", sz,
            "--k", str(args.k),
            "--quant", args.quant,
            "--drafter", args.drafter,
            "--aa-docs-per-test", str(args.aa_docs_per_test),
            "--num-tasks", str(args.num_tasks),
            "--max-new-tokens", str(args.max_new_tokens),
        ]
        print(f"[sweep] Benchmarking seed_size={sz} (k={args.k}, quant={args.quant})...", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            print(f"[sweep] ERROR on seed_size={sz} (rc={proc.returncode}):\n{proc.stderr[-1200:]}", flush=True)
            continue
        parsed = None
        for ln in reversed((proc.stdout or "").splitlines()):
            if ln.startswith("SINGLE_SEED_JSON:"):
                parsed = json.loads(ln[len("SINGLE_SEED_JSON:"):])
                break
        if parsed is None:
            print(f"[sweep] Missing JSON output on seed_size={sz}:\n{proc.stdout[-800:]}", flush=True)
            continue
        parsed["wall_sec"] = round(time.perf_counter() - t0, 2)
        all_results.append(parsed)
        aa_ppl = (parsed.get("aa_dev") or {}).get("aa_index_weighted_ppl")
        task_pct = (parsed.get("aa_tasks") or {}).get("pass_at_1_pct")
        print(
            f"[sweep] {sz:5s} -> decode={parsed['decode_tok_s_spec']} tok/s (nospec={parsed['decode_tok_s_nospec']}), "
            f"RAM={parsed['ram_rss_gb']} GB (peak={parsed['ram_peak_gb']} GB), "
            f"AA_Index_PPL={aa_ppl}, AA_Task_Pass@1={task_pct}% ({parsed['wall_sec']}s)",
            flush=True,
        )
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps({"results": all_results}, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
