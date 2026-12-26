#!/usr/bin/env python3
"""Unified All-10-Seed (`80k..4b`) Mac MLX Benchmark Sweep for MambaNest `pi`.

Sweeps every `seed_size` tier (`80k, 400k, 800k, 4m, 8m, 40m, 80m, 400m, 800m, 4b`) with `k = 4`
routed `81M` experts (`Seed + Top-3 Routed Experts`), isolating each `seed_size` in a clean child
process so Unified/CPU RAM (`GB`) and Metal compile caches never bleed across sizes, and reports:
  1. Decode Speed (`tok/s`) on Apple Silicon MLX (`int4` speculative & `int6` lossless),
  2. Unified / CPU RAM (`GB`) (`ps -o rss=` current resident & `ru_maxrss` peak resident),
  3. AA Index Proxy Perplexity (`AA-dev` task-level index-weighted NLL & `exp(NLL)` Index PPL
     across `terminal-bench-4.0`, `terminal-bench-science`, and `aa-omniscience`),
  4. AA Index Proxy Task Completion `%` on held-out `grpo_v5_val_400.jsonl` (`pi_tool`, `self_grep`,
     `python_algo`, `grounded_search`, `tool_abstain_chat`) scored via `score_rollout_v10`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

ALL_10_SEEDS: tuple[str, ...] = ("80k", "400k", "800k", "4m", "8m", "40m", "80m", "400m", "800m", "4b")

DEFAULT_BUNDLE = Path("/Volumes/MambaNestLib/MambaNest-Mac-Prof-v10")
DEFAULT_EVAL_ROOT = Path("/Volumes/MambaNestLib/v10_eval_sets")
DEFAULT_MAMBANEST_REPO = Path("/Users/francois/soma-bptt/MambaNest")

TOKEN_ID_MASK = 0xFFFFFF
SEGMENT_ID = 200025
EOT_ID = 199999
SPECIAL_END = 200032

SPEED_PROMPTS: tuple[str, ...] = (
    "Write a Python function `merge_intervals(intervals)` that merges overlapping [start, end] pairs and include 3 assert tests.",
    "Explain how state space duality in Mamba-2 enables parallel training and linear-time autoregressive decoding in 4 concise bullet points.",
)


def current_rss_gb() -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
        return int(out) / (1024.0 * 1024.0)
    except Exception:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 3)


def peak_rss_gb() -> float:
    # ru_maxrss is bytes on macOS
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
            # Always keep more short aa-omniscience items since each is ~15 tokens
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
    mambanest_repo: Path,
    num_tasks: int = 80,
    max_new_tokens: int = 384,
    max_tool_turns: int = 3,
) -> dict[str, Any]:
    """Run held-out multi-turn AA proxy tasks (`grpo_v5_val_400.jsonl`) through live Mac MLX `PiSession` (`k=4`)."""
    sys.path.insert(0, str(mambanest_repo))
    from soma_bptt.data.chatfmt import Turn
    from soma_bptt.tape import tool as T
    from v10_wholenest.nest_grpo_v10 import (
        RolloutTraceV10,
        cleanup_workspace,
        create_rollout_workspace,
        execute_tool_call_v10,
        score_rollout_v10,
        snapshot_workspace,
    )

    all_tasks = [json.loads(ln) for ln in tasks_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tasks = stratified_pick_tasks(all_tasks, num_tasks)

    engine.sampler.temperature = 0.0
    engine.sampler.min_p = 0.0
    engine.sampler.repetition_penalty = 1.02

    I = T.ids()
    tok = session.tok
    passed = 0
    rewards: list[float] = []
    by_dom: dict[str, list[int]] = {}
    t0 = time.perf_counter()

    for task in tasks:
        dom = str(task.get("domain", "pi_tool"))
        use_ws = (
            dom in ("pi_tool", "grounded_search", "stirrup_tool")
            or (dom == "aa_omniscience" and str(task.get("abstention_mode", "")).startswith("tools_on"))
            or (dom == "python_algo" and bool(task.get("allow_bash_selftest", False)))
        )
        ws = create_rollout_workspace(task.get("initial_files") or {}) if use_ws else None
        prompt_ids = [int(x) for x in task["prompt_ids"]]
        has_tape = bool(task.get("has_tape_flag", True))

        try:
            session.reset()
            session.tape = has_tape
            session.started = True
            session.open_turn = False
            # Route k=4 panel on prompt_ids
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
            grep_calls_rec: list[dict[str, Any]] = []
            unclosed = False

            for _turn_i in range(max_tool_turns + 1):
                pieces: list[str] = []
                turn_calls: list[dict[str, Any]] = []
                for ev_kind, payload in session.answer(max_new=max_new_tokens):
                    if ev_kind == "text":
                        pieces.append(str(payload))
                    elif ev_kind == "call":
                        turn_calls.append(dict(payload))
                txt_turn = "".join(pieces)
                if txt_turn or not turn_calls:
                    assistant_turns.append(txt_turn)

                for _g_hit in range(int(session.last.get("greps", 0))):
                    grep_calls_rec.append({"body_ids": [1], "hit": int(session.last.get("grep_hits", 0)) > 0})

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

                # Execute tool call(s) in sandbox and feed tool result turn
                tc0 = turn_calls[0]
                res_tc = execute_tool_call_v10(str(tc0.get("raw", "")), ws, task)
                tool_calls_rec.append(res_tc)
                session.read([Turn("tool", str(res_tc.get("output", "")))])

            full_ids = [int(x) for x in getattr(engine, "tokens", prompt_ids)]
            act_len = max(0, len(full_ids) - len(prompt_ids))
            trace = RolloutTraceV10(
                full_ids=full_ids,
                action_mask=[0] * len(prompt_ids) + [1] * act_len,
                prompt_len=len(prompt_ids),
                assistant_turns=assistant_turns,
                tool_calls=tool_calls_rec,
                grep_calls=grep_calls_rec,
                routed_experts=list(getattr(engine, "members", ["seed"])),
                unclosed_tag=unclosed,
                ended_cleanly=(not unclosed),
                workspace_dir=str(ws) if ws is not None else None,
            )
            post_files = snapshot_workspace(ws) if ws is not None else {}
            rw, meta = score_rollout_v10(task, trace, post_files=post_files)
            p_bit = int(meta.get("pass", 0))
            passed += p_bit
            rewards.append(float(rw))
            by_dom.setdefault(dom, []).append(p_bit)
        finally:
            cleanup_workspace(ws)

    n_tot = max(1, len(tasks))
    return {
        "n_tasks": len(tasks),
        "pass_at_1_pct": round(100.0 * passed / n_tot, 2),
        "mean_reward": round(float(np.mean(rewards)) if rewards else 0.0, 4),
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

    # 1. Measure Decode Speed (spec=1 and spec=0) & Unified RAM (GB)
    os.environ["MAMBANEST_SPEC_DECODE"] = "1"
    # Warmup call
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

    # 2. Score AA-dev Index-Weighted PPL
    aa_dev_dir = eval_root / "AA-dev"
    if aa_dev_dir.is_dir() and args.aa_docs_per_test >= 0:
        out["aa_dev"] = score_aa_dev_index_ppl(engine, aa_dev_dir, docs_per_test=args.aa_docs_per_test)

    # 3. Score AA Proxy Multi-Turn Task Completion % (`grpo_v5_val_400.jsonl`)
    tasks_p = eval_root / "grpo_v5_val_400.jsonl"
    if tasks_p.is_file() and args.num_tasks > 0:
        out["aa_tasks"] = eval_aa_proxy_tasks_mlx(
            session=session,
            engine=engine,
            tasks_jsonl=tasks_p,
            mambanest_repo=Path(args.mambanest_repo),
            num_tasks=args.num_tasks,
            max_new_tokens=args.max_new_tokens,
        )

    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle-root", default=str(DEFAULT_BUNDLE))
    ap.add_argument("--eval-root", default=str(DEFAULT_EVAL_ROOT))
    ap.add_argument("--mambanest-repo", default=str(DEFAULT_MAMBANEST_REPO))
    ap.add_argument("--seeds", default=",".join(ALL_10_SEEDS))
    ap.add_argument("--single-seed", default="", help="Internal single-seed child worker flag")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--quant", default="int4")
    ap.add_argument("--drafter", default="80m")
    ap.add_argument("--aa-docs-per-test", type=int, default=16, help="0 = full 436 AA-dev docs; -1 = skip AA-dev")
    ap.add_argument("--num-tasks", type=int, default=50, help="Number of stratified tasks from grpo_v5_val_400.jsonl (400 = all)")
    ap.add_argument("--max-new-tokens", type=int, default=320)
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
            "--mambanest-repo", args.mambanest_repo,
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
