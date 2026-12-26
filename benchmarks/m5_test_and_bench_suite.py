#!/usr/bin/env python3
"""Self-contained M5 Laptop Benchmark, Mathematical Parity, and 16-Turn Harness QA Suite for MambaNest-Mac-Prof.

Drop this file into the root of `MambaNest-Mac-Prof` on the Apple M5 MacBook and run with the bundled venv:
  cd ~/Downloads/MambaNest-Mac-Prof
  MAMBANEST_OFFLINE=1 ./.venv-chat/bin/python m5_test_and_bench_suite.py --all --out m5_results.json

Modes:
  --snapshot-baseline FILE  Save golden baseline token sequences + per-token NLLs BEFORE editing any code.
  --verify-baseline FILE    Compare current engine against golden baseline (exact greedy match + NLL delta gate).
  --bench                   Run 5-profile decode benchmark, reroute recompile/leak audit, and T-shirt/k matrix.
  --drafter-ablation        Measure top-1 agreement + step latency of 4 candidate speculative drafters (8m, 40m, 80m, 80m+3x81M).
  --e2e                     Boot live localhost MambaNest HTTP server and run 16-turn functional regression gauntlet.
  --all                     Run --bench + --drafter-ablation + --e2e (and --verify-baseline if baseline file exists).
  --quick                   Fast smoke check (~35s) of all suites with shorter token budgets.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent
if (ROOT / "soma_bptt").is_dir() and (ROOT / "pi_harness").is_dir():
    BUNDLE_ROOT = ROOT
elif (ROOT.parent / "soma_bptt").is_dir() and (ROOT.parent / "pi_harness").is_dir():
    BUNDLE_ROOT = ROOT.parent
elif (Path("/Volumes/MambaNestLib/MambaNest-Mac-Prof-v10") / "soma_bptt").is_dir():
    BUNDLE_ROOT = Path("/Volumes/MambaNestLib/MambaNest-Mac-Prof-v10")
elif (Path("/Volumes/MambaNestLib/MambaNest-Mac-Prof") / "soma_bptt").is_dir():
    BUNDLE_ROOT = Path("/Volumes/MambaNestLib/MambaNest-Mac-Prof")
else:
    raise SystemExit(f"ERROR: Could not find soma_bptt/ under {ROOT} or {ROOT.parent}.")

sys.path.insert(0, str(BUNDLE_ROOT))
os.environ.setdefault("MAMBANEST_OFFLINE", "1")
os.environ.setdefault("MAMBANEST_HOME", str(BUNDLE_ROOT / "weights"))

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402


def _sysctl(key: str) -> str:
    if platform.system() != "Darwin":
        return ""
    try:
        p = subprocess.run(["/usr/sbin/sysctl", "-n", key], capture_output=True, text=True, timeout=4, check=False)
        return p.stdout.strip()
    except Exception:
        return ""


def collect_machine_info() -> dict[str, Any]:
    mem_bytes = int(_sysctl("hw.memsize") or "0")
    info: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bundle_root": str(BUNDLE_ROOT),
        "os": platform.platform(),
        "hw_model": _sysctl("hw.model"),
        "cpu_brand": _sysctl("machdep.cpu.brand_string"),
        "ram_gb": round(mem_bytes / (1024 ** 3), 2) if mem_bytes else 0.0,
        "mlx_version": getattr(mx, "__version__", "unknown"),
        "mlx_metal_gpu_arch_env": os.environ.get("MLX_METAL_GPU_ARCH", "<unset>"),
        "python_version": sys.version.split()[0],
    }
    device_info_fn = getattr(mx, "device_info", None) or getattr(mx.metal, "device_info", None)
    try:
        dev = device_info_fn() if callable(device_info_fn) else {}
        info["metal_device"] = {
            k: (int(v) if isinstance(v, (int, np.integer)) else str(v))
            for k, v in dev.items()
            if k in ("architecture", "device_name", "memory_size", "max_recommended_working_set_size")
        }
    except Exception:
        info["metal_device"] = {}
    return info


def get_metal_mem_mb() -> dict[str, float]:
    out = {"active_mb": 0.0, "peak_mb": 0.0, "cache_mb": 0.0}
    for fn_name, key in (
        ("get_active_memory", "active_mb"),
        ("get_peak_memory", "peak_mb"),
        ("get_cache_memory", "cache_mb"),
    ):
        fn = getattr(mx, fn_name, None) or getattr(mx.metal, fn_name, None)
        if callable(fn):
            try:
                out[key] = round(float(fn()) / (1024 ** 2), 2)
            except Exception:
                pass
    return out


def build_engine(seed_size: str = "800m", k: int = 4, temperature: float = 0.0):
    """Instantiate DualWidthSeedEngine via `pi_harness.runtime.mac.build` (identical to `./setup_and_run.sh`)."""
    from pi_harness.runtime import mac as pimac
    from soma_bptt.chat.session import ChatFormat
    from soma_bptt.data.tokenizer import get_tokenizer

    weights_dir = BUNDLE_ROOT / "weights"
    lib_name = "pi-wholenest-v10" if (weights_dir / "pi-wholenest-v10").is_dir() else "pi-memgpt-4096"
    tshirt_dir = weights_dir / ("tshirt_seeds_grpo_v10" if (weights_dir / "tshirt_seeds_grpo_v10").is_dir() else "tshirt_seeds_grpo_v7")
    os.environ.setdefault("MAMBANEST_TSHIRT_SOURCE", str(tshirt_dir))
    tok = get_tokenizer()
    fmt = ChatFormat(tok)

    prev_temp = os.environ.get("MAMBANEST_PI_TEMP")
    os.environ["MAMBANEST_PI_TEMP"] = str(temperature)
    os.environ.setdefault("MAMBANEST_PI_TOOLS", "read,bash,edit,write,web")
    try:
        args = argparse.Namespace(
            lib=lib_name,
            manifest=None,
            source=str(weights_dir),
            dtype="float16",
            k=int(k),
            k_explicit=True,
            reroute="turn",
            reroute_explicit=True,
            reroute_every=0,
            first_route="prompt",
            seed_slot="forced",
            weights="combiner",
            preload_mb=None,
            temp=float(temperature),
            min_p=0.08,
            top_k=0,
            rep=1.1,
            seed=42,
            system="",
            max_tokens=512,
            seed_size=seed_size,
        )
        _session, engine, _library = pimac.build(args, log=lambda _s: None)
    finally:
        if prev_temp is None:
            os.environ.pop("MAMBANEST_PI_TEMP", None)
        else:
            os.environ["MAMBANEST_PI_TEMP"] = prev_temp
    engine.sampler.temperature = float(temperature)
    engine.sampler.seed = 42
    return engine, tok, fmt


CANONICAL_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "p1_code_quicksort",
        "turns": [("user", "Write a clean Python function `merge_intervals(intervals)` with docstrings and 3 assert tests.")],
        "max_new": 128,
        "force_panel": None,
    },
    {
        "id": "p2_3head_recall_and_math_slots",
        "turns": [
            ("user", "My name is Francois and my project budget is 48200 dollars."),
            ("assistant", "Got it, Francois. I'll remember your project budget is $48,200."),
            ("user", "Explain step by step how to allocate that budget across 4 quarterly milestones."),
        ],
        "max_new": 128,
        "force_panel": ["seed", "pi81m-v2r11-liveweb-grounding", "pi81m-v2r11-human-chat-math", "pi81m-v2r11-memgpt-persona-recall"],
    },
    {
        "id": "p3_tool_call_math",
        "turns": [("user", "What is tanh(1.75) * 4321 to 6 decimal places?")],
        "max_new": 72,
        "force_panel": None,
    },
    {
        "id": "p4_post_tool_sparse_cache",
        "turns": [
            ("user", "What is tanh(1.2)?"),
            ("assistant", '<|tool_call|>{"name": "bash", "arguments": {"command": "python3 -c \\"import math; print(f\'{math.tanh(1.2):.8f}\')\\""}}<|end_tool_call|>'),
        ],
        "tool_result": "0.83365461",
        "max_new": 64,
        "use_mock_sparse_cache": True,
        "force_panel": None,
    },
    {
        "id": "p5_prose_explanation",
        "turns": [("user", "Explain why state-space models decode in O(1) memory per step compared to quadratic KV-cache attention.")],
        "max_new": 128,
        "force_panel": None,
    },
]


def _encode_episode(tok, fmt, case: dict[str, Any]) -> list[int]:
    ids = list(fmt.open())
    for role, text in case["turns"]:
        if role == "assistant" and "<|tool_call|>" in text:
            ids.append(tok.im_start)
            ids.extend(tok.encode("assistant\n"))
            pre, rest = text.split("<|tool_call|>", 1)
            body, _ = rest.split("<|end_tool_call|>", 1)
            if pre:
                ids.extend(tok.encode(pre))
            ids.append(200021)
            ids.extend(tok.encode(body))
            ids.append(200022)
            if "tool_result" in case:
                ids.extend(tok.encode("\n"))
                ids.append(200023)
                ids.extend(tok.encode(str(case["tool_result"]) + "\n"))
                ids.append(200024)
                ids.extend(tok.encode("\n"))
            else:
                ids.extend(fmt.close_turn())
        else:
            ids.extend(fmt.turn(role, text))
    if "tool_result" not in case:
        ids.extend(fmt.assistant_header())
    return ids


def _make_float_sparse_cache(tok, target_float: str = "0.83365461"):
    """Replicates server.py `_build_tape_induction_cache` decimal digit induction for benchmarking sparse_cache overhead."""
    asst_hdr = [200019] + tok.encode("assistant\n")

    def _cache_fn(tokens_seq):
        if not tokens_seq:
            return None, None, 0.0
        tail_txt = tok.decode([t for t in tokens_seq[-16:] if 0 <= t < 199998])
        m = re.search(r"(-?\d+\.\d*)$", tail_txt)
        if not m:
            return None, None, 0.0
        typed = m.group(1)
        if target_float.startswith(typed) and len(typed) < len(target_float):
            rem = target_float[len(typed) :]
            c_ids = tok.encode(rem)
            if c_ids:
                return np.asarray([c_ids[0]], dtype=np.int32), np.asarray([16.0], dtype=np.float32), 1.0
        return None, None, 0.0

    return _cache_fn


def run_prompt_generation(eng, tok, fmt, case: dict[str, Any], max_new_override: Optional[int] = None) -> dict[str, Any]:
    eng.reset()
    eng.sparse_cache = _make_float_sparse_cache(tok) if case.get("use_mock_sparse_cache") else None
    ids = _encode_episode(tok, fmt, case)
    t_feed0 = time.perf_counter()
    eng.feed(ids)
    if case.get("force_panel") and eng.k == len(case["force_panel"]):
        try:
            lw = np.array([0.0, -1.1, -1.5, -1.9], dtype=np.float32)[: eng.k]
            eng.set_members(case["force_panel"], lw)
        except Exception:
            pass
    elif eng.k > 1 and eng.router is not None:
        eng.reroute(turn_start=True)
    feed_s = time.perf_counter() - t_feed0

    max_new = int(max_new_override or case["max_new"])
    stop_ids = (tok.im_end, tok.eot, 200022)
    out_ids: list[int] = []
    ttft_s: Optional[float] = None
    t0 = time.perf_counter()
    t_after_first = t0
    for tid in eng.generate(max_new=max_new, stop=stop_ids, turn_start=False):
        now = time.perf_counter()
        if ttft_s is None:
            ttft_s = now - t0
            t_after_first = now
        out_ids.append(int(tid))
        if int(tid) in stop_ids:
            break
    total_s = time.perf_counter() - t0
    steady_tokens = max(0, len(out_ids) - 1)
    steady_s = max(1e-9, time.perf_counter() - t_after_first)
    steady_tok_s = steady_tokens / steady_s if steady_tokens > 0 else 0.0
    e2e_tok_s = len(out_ids) / max(1e-9, total_s)
    eng.sparse_cache = None

    vis_ids = [t for t in out_ids if 0 <= t < 199998]
    return {
        "id": case["id"],
        "members": list(eng.members),
        "n_tokens": len(out_ids),
        "feed_ms": round(feed_s * 1000.0, 2),
        "ttft_ms": round((ttft_s or 0.0) * 1000.0, 2),
        "steady_tok_s": round(steady_tok_s, 2),
        "steady_ms_per_tok": round(1000.0 / steady_tok_s, 2) if steady_tok_s > 0 else 0.0,
        "e2e_tok_s": round(e2e_tok_s, 2),
        "out_ids": out_ids,
        "text_preview": tok.decode(vis_ids)[:200],
    }


def snapshot_or_verify_baseline(mode: str, path: Path, quick: bool = False) -> dict[str, Any]:
    print(f"\n=== [{mode.upper()}] Golden Parity & Per-Token NLL Gate ({path}) ===")
    eng, tok, fmt = build_engine(seed_size="800m", k=4, temperature=0.0)
    max_cap = 48 if quick else None

    # Warmup compile once
    _ = run_prompt_generation(eng, tok, fmt, CANONICAL_PROMPTS[0], max_new_override=8)

    records: dict[str, Any] = {}
    for case in CANONICAL_PROMPTS:
        res = run_prompt_generation(eng, tok, fmt, case, max_new_override=max_cap)
        full_seq = _encode_episode(tok, fmt, case) + res["out_ids"]
        sc = eng.score(full_seq, chunk=128)
        records[case["id"]] = {
            "members": res["members"],
            "out_ids": res["out_ids"],
            "text_preview": res["text_preview"],
            "steady_tok_s": res["steady_tok_s"],
            "mean_mix_nll": round(float(np.mean(sc["mix"])), 6),
            "mean_seed_nll": round(float(np.mean(sc["seed"])), 6),
        }
        print(
            f"  {case['id']:<32} | {res['steady_tok_s']:>6.1f} tok/s | "
            f"mix_nll={records[case['id']]['mean_mix_nll']:.4f} | len={res['n_tokens']}"
        )

    if mode == "snapshot":
        payload = {"machine": collect_machine_info(), "records": records}
        path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Saved golden baseline snapshot -> {path}")
        return payload

    ref = json.loads(path.read_text())["records"]
    exact_matches = 0
    max_nll_diff = 0.0
    details: list[dict[str, Any]] = []
    for cid, cur in records.items():
        if cid not in ref:
            continue
        r = ref[cid]
        min_len = min(len(r["out_ids"]), len(cur["out_ids"]))
        first_mismatch = next((i for i in range(min_len) if r["out_ids"][i] != cur["out_ids"][i]), None)
        same_ids = (first_mismatch is None) and (len(r["out_ids"]) == len(cur["out_ids"]))
        if same_ids:
            exact_matches += 1
        nll_diff = abs(float(cur["mean_mix_nll"]) - float(r["mean_mix_nll"]))
        max_nll_diff = max(max_nll_diff, nll_diff)
        details.append(
            {
                "id": cid,
                "exact_greedy_match": same_ids,
                "first_mismatch_idx": first_mismatch,
                "baseline_tok_s": r["steady_tok_s"],
                "current_tok_s": cur["steady_tok_s"],
                "speedup_x": round(cur["steady_tok_s"] / max(1e-6, r["steady_tok_s"]), 3),
                "nll_abs_diff": round(nll_diff, 6),
            }
        )
        status = "EXACT" if same_ids else f"DIFF@{first_mismatch}"
        print(
            f"  [COMPARE] {cid:<30} | {status:<10} | {r['steady_tok_s']:>5.1f} -> {cur['steady_tok_s']:>5.1f} tok/s "
            f"({cur['steady_tok_s'] / max(1e-6, r['steady_tok_s']):.2f}x) | dNLL={nll_diff:.5f}"
        )

    passed_lossless = (exact_matches == len(details)) and (max_nll_diff <= 1e-3)
    passed_quant = max_nll_diff <= 0.03
    summary = {
        "exact_greedy_matches": f"{exact_matches}/{len(details)}",
        "max_nll_abs_diff": round(max_nll_diff, 6),
        "tier1_or_tier3_lossless_pass": passed_lossless,
        "tier2_quant_nll_gate_pass": passed_quant,
        "details": details,
    }
    print(f"Parity Summary: exact={exact_matches}/{len(details)}, max_dNLL={max_nll_diff:.6f}, lossless_pass={passed_lossless}")
    return summary


def run_benchmark_suite(quick: bool = False) -> dict[str, Any]:
    print("\n=== [SUITE A] 5-Profile Decode Throughput, Reroute Recompile Audit & Seed/k Matrix ===")
    eng, tok, fmt = build_engine(seed_size="800m", k=4, temperature=0.0)
    gen_len = 48 if quick else 128

    # Warmup compile
    _ = run_prompt_generation(eng, tok, fmt, CANONICAL_PROMPTS[0], max_new_override=12)

    profile_rows = []
    for case in CANONICAL_PROMPTS:
        runs = 1 if quick else 2
        best = None
        for _ in range(runs):
            r = run_prompt_generation(eng, tok, fmt, case, max_new_override=gen_len)
            if best is None or r["steady_tok_s"] > best["steady_tok_s"]:
                best = r
        assert best is not None
        profile_rows.append({k: v for k, v in best.items() if k != "out_ids"})
        print(
            f"  [800m k=4] {best['id']:<32} | steady={best['steady_tok_s']:>6.1f} tok/s "
            f"({best['steady_ms_per_tok']:>5.2f} ms/tok) | TTFT={best['ttft_ms']:>6.1f} ms | e2e={best['e2e_tok_s']:>6.1f} tok/s"
        )

    # Reroute Recompile Stall & Compiled-Graph Cache Leak Audit (Bottleneck #6)
    print("\n  -- Auditing Mid-Session Expert-Switch Recompile Stall & _dual_fns Growth --")
    all_body_ids = [m for m in getattr(eng.router, "body_ids", []) if m != "seed"]
    if len(all_body_ids) < 18:
        all_body_ids = [
            "pi81m-v2r11-liveweb-grounding",
            "pi81m-v2r11-human-chat-math",
            "pi81m-v2r11-memgpt-persona-recall",
            "pi81m-v2r11-python-algorithms",
            "pi81m-v2r11-workspace-refactor",
        ]
    eng.reset()
    eng.feed(_encode_episode(tok, fmt, CANONICAL_PROMPTS[0]))
    fns_before = len(getattr(eng, "_dual_fns", {}))
    mem_before = get_metal_mem_mb()
    switch_ttfts_ms: list[float] = []
    n_panels = 4 if quick else 6
    for p_idx in range(n_panels):
        start = (p_idx * 3) % max(1, len(all_body_ids) - 3)
        trio = all_body_ids[start : start + 3]
        if len(trio) < 3:
            break
        panel = ["seed", *trio]
        eng.set_members(panel, np.array([0.0, -1.0, -1.4, -1.8], dtype=np.float32))
        t_sw0 = time.perf_counter()
        gen_it = eng.generate(max_new=6, stop=(tok.im_end, tok.eot), turn_start=False)
        first_tok = next(gen_it)
        ttft_ms = (time.perf_counter() - t_sw0) * 1000.0
        for _ in gen_it:
            pass
        _ = first_tok
        switch_ttfts_ms.append(round(ttft_ms, 2))
    fns_after = len(getattr(eng, "_dual_fns", {}))
    mem_after = get_metal_mem_mb()
    reroute_audit = {
        "panels_tested": len(switch_ttfts_ms),
        "per_switch_ttft_ms": switch_ttfts_ms,
        "median_switch_ttft_ms": round(float(np.median(switch_ttfts_ms)), 2) if switch_ttfts_ms else 0.0,
        "dual_fns_before": fns_before,
        "dual_fns_after": fns_after,
        "dual_fns_growth": fns_after - fns_before,
        "metal_mem_before_mb": mem_before,
        "metal_mem_after_mb": mem_after,
    }
    print(
        f"  Reroute Audit: TTFTs={switch_ttfts_ms} ms | _dual_fns: {fns_before} -> {fns_after} "
        f"(+{fns_after - fns_before}) | peak_mem={mem_after['peak_mb']} MB"
    )

    # Window-Boundary Crossing Safety Check (critical for speculative decoding!)
    print("\n  -- Auditing Rolling Window Boundary Crossing (window=96, stride=48) --")
    orig_win, orig_stride = eng.window, eng.stride
    boundary_ok = True
    boundary_err = ""
    try:
        eng.window, eng.stride = 96, 48
        r_bnd = run_prompt_generation(eng, tok, fmt, CANONICAL_PROMPTS[0], max_new_override=72)
        boundary_ok = (r_bnd["n_tokens"] >= 16) and bool(r_bnd["text_preview"].strip())
    except Exception as ex:
        boundary_ok = False
        boundary_err = repr(ex)
    finally:
        eng.window, eng.stride = orig_win, orig_stride
    print(f"  Window-Boundary Crossing: {'PASS' if boundary_ok else 'FAIL ' + boundary_err}")

    # Seed-Size x k Matrix
    print("\n  -- T-Shirt Seed x Active Bodies (k) Speed Matrix --")
    matrix_configs = [("800m", 4), ("800m", 1), ("400m", 4), ("400m", 1), ("80m", 4), ("80m", 1)]
    if quick:
        matrix_configs = [("800m", 4), ("800m", 1), ("80m", 4)]
    matrix_rows = []
    for sz, k_val in matrix_configs:
        eng_m, tok_m, fmt_m = build_engine(seed_size=sz, k=k_val, temperature=0.0)
        _ = run_prompt_generation(eng_m, tok_m, fmt_m, CANONICAL_PROMPTS[0], max_new_override=8)
        rm = run_prompt_generation(eng_m, tok_m, fmt_m, CANONICAL_PROMPTS[0], max_new_override=40 if quick else 96)
        mem_m = get_metal_mem_mb()
        row = {
            "seed_size": sz,
            "k": k_val,
            "steady_tok_s": rm["steady_tok_s"],
            "ms_per_tok": rm["steady_ms_per_tok"],
            "ttft_ms": rm["ttft_ms"],
            "active_mem_mb": mem_m["active_mb"],
        }
        matrix_rows.append(row)
        print(f"  seed={sz:<5} k={k_val} | {rm['steady_tok_s']:>6.1f} tok/s ({rm['steady_ms_per_tok']:>5.2f} ms/tok) | mem={mem_m['active_mb']:.0f} MB")
        del eng_m

    return {
        "profiles_800m_k4": profile_rows,
        "reroute_recompile_audit": reroute_audit,
        "window_boundary_pass": boundary_ok,
        "window_boundary_error": boundary_err,
        "seed_k_matrix": matrix_rows,
    }


def run_drafter_ablation(quick: bool = False) -> dict[str, Any]:
    """Compare 4 candidate speculative drafters against the exact `800m + 3x81M (k=4)` target mixture:
      1. `8m, k=1`
      2. `40m, k=1`
      3. `80m, k=1` (1024-d, can share `self.head` for 0 MB extra head RAM!)
      4. `80m, k=4` (`80m + 3x81M` 1-head hidden mixture - ALREADY advances the 3 routed 81M experts during drafting!)
    """
    print("\n=== [SUITE B] Speculative Drafter Agreement & Theoretical Roofline Ablation ===")
    target_eng, tok, fmt = build_engine(seed_size="800m", k=4, temperature=0.0)
    gen_len = 36 if quick else 80
    cases = CANONICAL_PROMPTS[:3] if quick else CANONICAL_PROMPTS[:4]

    # Collect target greedy trajectories + verify step latency
    _ = run_prompt_generation(target_eng, tok, fmt, cases[0], max_new_override=8)
    target_trajs: dict[str, dict[str, Any]] = {}
    for c in cases:
        r = run_prompt_generation(target_eng, tok, fmt, c, max_new_override=gen_len)
        target_trajs[c["id"]] = {
            "prompt_ids": _encode_episode(tok, fmt, c),
            "target_ids": r["out_ids"],
            "members": r["members"],
            "target_ms_per_tok": r["steady_ms_per_tok"],
        }
    target_single_ms = float(np.mean([v["target_ms_per_tok"] for v in target_trajs.values()]))
    del target_eng

    drafters = [("8m", 1), ("40m", 1), ("80m", 1), ("80m", 4)]
    results = []
    for d_sz, d_k in drafters:
        d_eng, _, _ = build_engine(seed_size=d_sz, k=d_k, temperature=0.0)
        _ = run_prompt_generation(d_eng, tok, fmt, cases[0], max_new_override=8)
        r_spd = run_prompt_generation(d_eng, tok, fmt, cases[0], max_new_override=40 if quick else 96)
        draft_ms = r_spd["steady_ms_per_tok"]
        draft_tok_s = r_spd["steady_tok_s"]

        agree_hits = 0
        total_pos = 0
        per_case_acc: dict[str, float] = {}
        for cid, tinfo in target_trajs.items():
            d_eng.reset()
            p_ids = tinfo["prompt_ids"]
            t_ids = tinfo["target_ids"]
            if len(t_ids) < 2:
                continue
            d_eng.feed(p_ids)
            if d_k > 1 and len(tinfo["members"]) == d_k:
                try:
                    d_eng.set_members(tinfo["members"], np.array([0.0, -1.0, -1.4, -1.8], dtype=np.float32)[:d_k])
                except Exception:
                    pass
            # Teacher-forced top-1 agreement of drafter on the exact target greedy trajectory
            c_hits = 0
            for step_i, true_tok in enumerate(t_ids):
                pred_tok = int(d_eng._draw_first().item())
                if pred_tok == true_tok:
                    c_hits += 1
                if step_i + 1 < len(t_ids):
                    d_eng._consume(true_tok)
            per_case_acc[cid] = round(c_hits / len(t_ids), 4)
            agree_hits += c_hits
            total_pos += len(t_ids)

        alpha = agree_hits / max(1, total_pos)
        # Expected accepted tokens per round for gamma=5: (1 - alpha^(gamma+1)) / (1 - alpha)
        gamma = 5
        expected_tokens = (1.0 - (alpha ** (gamma + 1))) / max(1e-6, 1.0 - alpha) if alpha < 0.9999 else float(gamma + 1)
        # Note: for (80m, k=4), the 3x81M experts are already stepped during draft, so verify only needs 800m alone (~0.74x of full dual verify)
        verify_est_ms = target_single_ms * (0.95 if (d_sz == "80m" and d_k == 4) else 1.25)
        proj_tok_s = expected_tokens / ((gamma * draft_ms + verify_est_ms) / 1000.0)
        row = {
            "drafter": f"{d_sz}_k{d_k}",
            "draft_tok_s": draft_tok_s,
            "draft_ms_per_tok": draft_ms,
            "top1_agreement_alpha": round(alpha, 4),
            "per_case_agreement": per_case_acc,
            "expected_tokens_gamma5": round(expected_tokens, 2),
            "projected_spec_tok_s_gamma5": round(proj_tok_s, 1),
        }
        results.append(row)
        print(
            f"  Drafter {row['drafter']:<8} | speed={draft_tok_s:>6.1f} tok/s ({draft_ms:>4.2f} ms) | "
            f"alpha={alpha * 100:>5.1f}% | E[tok@g=5]={expected_tokens:>4.2f} | proj_spec~={proj_tok_s:>5.1f} tok/s"
        )
        del d_eng

    return {"target_single_ms_per_tok": round(target_single_ms, 2), "drafters": results}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(url: str, payload: Optional[dict] = None, timeout: float = 90.0) -> dict:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


PI_TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a bash command on macOS.",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file from the workspace.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for factual or live information.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        },
    },
]


def run_e2e_server_gauntlet(quick: bool = False) -> dict[str, Any]:
    """Boot the real MambaNest-Mac-Prof HTTP server and run 16 multi-turn functional regression checks."""
    print("\n=== [SUITE C] Live HTTP Server 16-Check Multi-Turn Harness Regression Gauntlet ===")
    port = _free_port()
    weights_dir = BUNDLE_ROOT / "weights"
    lib_name = "pi-wholenest-v10" if (weights_dir / "pi-wholenest-v10").is_dir() else "pi-memgpt-4096"
    tshirt_dir = weights_dir / ("tshirt_seeds_grpo_v10" if (weights_dir / "tshirt_seeds_grpo_v10").is_dir() else "tshirt_seeds_grpo_v7")
    log_file = Path(tempfile.gettempdir()) / f"m5_e2e_server_{port}.log"
    cmd = [
        sys.executable,
        "-m",
        "soma_bptt.chat",
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--lib",
        lib_name,
        "--source",
        str(weights_dir),
        "--seed-size",
        "800m",
        "--k",
        "4",
        "--reroute",
        "turn",
        "--weights",
        "combiner",
        "--temp",
        "0.06",
        "--min-p",
        "0.08",
        "--rep",
        "1.1",
    ]
    env = dict(
        os.environ,
        MAMBANEST_OFFLINE="1",
        MAMBANEST_HOME=str(weights_dir),
        MAMBANEST_CACHE=str(weights_dir),
        MAMBANEST_SOURCE=str(weights_dir),
        MAMBANEST_PI_SOURCE=str(weights_dir),
        MAMBANEST_TSHIRT_SOURCE=str(tshirt_dir),
        MAMBANEST_PI_TOOLS="read,bash,edit,write,web",
        MAMBANEST_PI_TEMP="0.06",
        MAMBANEST_PI_MIN_P="0.08",
        MAMBANEST_PI_REP="1.1",
        PYTHONPATH=str(BUNDLE_ROOT),
    )
    with open(log_file, "w") as lf:
        proc = subprocess.Popen(cmd, cwd=str(BUNDLE_ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)

    base_url = f"http://127.0.0.1:{port}"
    checks: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "pass": bool(ok), "detail": detail[:240]})
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name:<38} | {detail[:110]}")

    try:
        # Wait for server readiness
        ready = False
        for _ in range(90):
            if proc.poll() is not None:
                break
            try:
                st = _http_json(f"{base_url}/status", timeout=2.0)
                if st:
                    ready = True
                    break
            except Exception:
                time.sleep(0.5)
        if not ready:
            tail = log_file.read_text()[-1500:] if log_file.is_file() else ""
            raise RuntimeError(f"Server failed to start on {base_url}. Log tail:\n{tail}")

        def chat(messages: list[dict], tools: bool = True, max_tokens: int = 384) -> dict:
            body: dict[str, Any] = {"model": "mambanest", "messages": messages, "max_tokens": max_tokens, "stream": False}
            if tools:
                body["tools"] = PI_TOOLS_SCHEMA
            return _http_json(f"{base_url}/v1/chat/completions", body, timeout=90.0)

        # Session 1: Multi-turn persona, identity, recall, meta-tape search, math, float induction, strawberry, macOS cmd
        msgs: list[dict[str, Any]] = []

        def ask_turn(user_text: str, mock_tool_handler=None, max_tokens: int = 384) -> tuple[str, list[dict]]:
            msgs.append({"role": "user", "content": user_text})
            resp = chat(msgs, tools=True, max_tokens=max_tokens)
            msg = resp["choices"][0]["message"]
            tcalls = msg.get("tool_calls") or []
            msgs.append(msg)
            if tcalls and mock_tool_handler is not None:
                for tc in tcalls:
                    fn_name = tc["function"]["name"]
                    raw_args = tc["function"].get("arguments", "{}")
                    args_d = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    tout = mock_tool_handler(fn_name, args_d)
                    msgs.append({"role": "tool", "tool_call_id": tc.get("id", "call_1"), "name": fn_name, "content": tout})
                resp2 = chat(msgs, tools=True, max_tokens=max_tokens)
                msg2 = resp2["choices"][0]["message"]
                msgs.append(msg2)
                return (msg2.get("content") or ""), tcalls
            return (msg.get("content") or ""), tcalls

        def exec_py_or_mock(fn_name: str, args_d: dict) -> str:
            if fn_name == "bash":
                c_str = str(args_d.get("command", ""))
                if "python" in c_str and "-c" in c_str:
                    p = subprocess.run(c_str, shell=True, capture_output=True, text=True, timeout=5)
                    return (p.stdout or p.stderr).strip()
                return "/Users/francois/Movies/capture_raw.mov\t8589934592"
            if fn_name == "web_search":
                q = str(args_d.get("query", "")).lower()
                if "sydney sweeney" in q:
                    return (
                        "Results for: Sydney Sweeney biography birthplace (Current date: 2026-12-22)\n\n"
                        "1. Sydney Sweeney\n   https://en.wikipedia.org/wiki/Sydney_Sweeney\n"
                        "   [Age as of 2026-12-22: 29 years old; Born September 12, 1997 in Spokane, Washington, U.S.] "
                        "Sydney Bernice Sweeney (born September 12, 1997) is an American actress and film producer.\n\n"
                        "Verified biographical facts (as of 2026-12-22): Born September 12, 1997 in Spokane, Washington, U.S. (29 years old).\n"
                        "(Complete verified summary above - answer the user directly from this summary without calling web_fetch.)"
                    )
                if "bill of rights" in q:
                    return (
                        "Results for: US Bill of Rights (Current date: 2026-12-22)\n\n"
                        "1. United States Bill of Rights\n   https://en.wikipedia.org/wiki/United_States_Bill_of_Rights\n"
                        "   The United States Bill of Rights comprises the first ten amendments to the United States Constitution.\n"
                        "   [Complete section list for United States Bill of Rights - do NOT call web_fetch; list all items below directly:]\n"
                        "   1. First Amendment: Freedom of religion, speech, press, assembly, and petition.\n"
                        "   2. Second Amendment: Right to keep and bear arms.\n"
                        "   3. Third Amendment: Prohibits quartering of soldiers in private homes.\n"
                        "   4. Fourth Amendment: Guards against unreasonable searches and seizures.\n"
                        "   5. Fifth Amendment: Due process, double jeopardy, self-incrimination.\n"
                        "   6. Sixth Amendment: Rights to a speedy and public criminal trial.\n"
                        "   7. Seventh Amendment: Jury trials in federal civil cases.\n"
                        "   8. Eighth Amendment: Prohibits excessive bail, fines, and cruel and unusual punishment.\n"
                        "   9. Ninth Amendment: Unenumerated fundamental rights retained by the people.\n"
                        "   10. Tenth Amendment: Powers not delegated to the federal government are reserved to the states or the people.\n"
                        "(Complete verified summary above - answer the user directly from this summary without calling web_fetch.)"
                    )
            return "OK"

        # 1. Greeting
        ans1, tc1 = ask_turn("hi")
        record("01_greeting_no_tool", (not tc1) and len(ans1.strip()) >= 2, f"ans={ans1!r}")

        # 2. Assistant identity
        ans2, tc2 = ask_turn("whats your name")
        record("02_assistant_name_pi", ("pi" in ans2.lower() or "mambanest" in ans2.lower()) and not tc2, f"ans={ans2!r}")

        # 3. User sets name
        ans3, tc3 = ask_turn("i am francois")
        record("03_set_user_name", ("francois" in ans3.lower()) and not tc3, f"ans={ans3!r}")

        # 4. Immediate recall
        ans4, tc4 = ask_turn("what is my name")
        record("04_immediate_name_recall", ("francois" in ans4.lower()) and not tc4, f"ans={ans4!r}")

        # 5. Exact float bash + sparse_cache 8-digit continuation
        ans5, tc5 = ask_turn("what is tanh(1.2)", mock_tool_handler=exec_py_or_mock)
        record("05_tanh_8digit_float_copy", "0.833654" in ans5, f"tools={len(tc5)} ans={ans5!r}")

        # 6. Caret exponent normalization (`2^10` -> `1024`, NOT `2^2 = 2`)
        ans6, tc6 = ask_turn("what is 2^10", mock_tool_handler=exec_py_or_mock)
        record("06_caret_power_2_pow_10", "1024" in ans6.replace(",", ""), f"ans={ans6!r}")

        # 7. Multiplication tool call (`34*89` -> `3026`)
        ans7, tc7 = ask_turn("whats 34*89", mock_tool_handler=exec_py_or_mock)
        record("07_mult_34_89", "3026" in ans7.replace(",", ""), f"ans={ans7!r}")

        # 8. Python code generation (`sort_list`) with exec() verification
        ans8, tc8 = ask_turn("write me a function in python to sort a list of numbers", max_tokens=320)
        m_code = re.search(r"```(?:python)?\n([\s\S]*?)```", ans8)
        code_body = m_code.group(1) if m_code else ans8
        code_ok = ("def " in code_body) and (not tc8)
        if code_ok:
            try:
                ns: dict[str, Any] = {}
                exec(compile(code_body, "<m5_sort_check>", "exec"), ns)
                fns = [v for v in ns.values() if callable(v)]
                code_ok = bool(fns) and list(fns[0]([3, 1, 2])) == [1, 2, 3]
            except Exception:
                code_ok = False
        record("08_python_sort_function_exec", code_ok, f"ans_head={ans8[:90]!r}")

        # 9. Character counting (`strawberry` -> `3`, zero `grep strawberry` bash hallucination!)
        ans9, tc9 = ask_turn("how many r's in strawberry", mock_tool_handler=exec_py_or_mock)
        bad_grep = any("grep" in str(c) and "strawberry" in str(c) for c in tc9)
        record("09_strawberry_count_3", (not bad_grep) and bool(re.search(r"\b(?:3|three)\b", ans9.lower())), f"tc={tc9} ans={ans9!r}")

        # 10. Recall user name AFTER 5 intervening math/code turns
        ans10, tc10 = ask_turn("what is my name")
        record("10_long_range_name_recall", ("francois" in ans10.lower()) and not tc10, f"ans={ans10!r}")

        # 11. Negative meta-history tape query (`did i ask about sydney sweeney` BEFORE asking -> `No`)
        ans11, tc11 = ask_turn("did i ask about sydney sweeney")
        record("11_negative_tape_history_search", ("no" in ans11.lower() or "haven't" in ans11.lower() or "not" in ans11.lower()) and not tc11, f"ans={ans11!r}")

        # 12. Web search biography grounding (`Sydney Sweeney` -> `Spokane`)
        ans12, tc12 = ask_turn("who is sydney sweeney? where was she born?", mock_tool_handler=exec_py_or_mock)
        record("12_web_bio_sydney_sweeney", ("spokane" in ans12.lower()) and len(tc12) >= 1, f"ans={ans12!r}")

        # 13. Positive meta-history tape query (`did i ask about sydney sweeney` AFTER asking -> `Yes`)
        ans13, tc13 = ask_turn("did i ask about sydney sweeney")
        record("13_positive_tape_history_search", ("yes" in ans13.lower() or "sydney sweeney" in ans13.lower()) and not tc13, f"ans={ans13!r}")

        # 14. First few questions meta-tape recall
        ans14, tc14 = ask_turn("what are the first few questions i asked you")
        record("14_first_questions_tape_recall", ("name" in ans14.lower()) and not tc14, f"ans={ans14!r}")

        if not quick:
            # 15. Bill of Rights 10-amendment grounded enumeration (no loop/stutter)
            ans15, tc15 = ask_turn("please list all 10 amendments in the US Bill of Rights", mock_tool_handler=exec_py_or_mock, max_tokens=512)
            has_1_and_10 = ("first" in ans15.lower() or "1." in ans15) and ("tenth" in ans15.lower() or "10." in ans15)
            record("15_bill_of_rights_all_10", has_1_and_10, f"len={len(ans15)} head={ans15[:90]!r}")

            # 16. macOS largest file command (must NOT use GNU `find -printf`)
            ans16, tc16 = ask_turn("please find the largest file on this computer", mock_tool_handler=exec_py_or_mock)
            used_gnu_printf = any("-printf" in str(c) for c in tc16)
            record("16_macos_largest_file_no_gnu_printf", (not used_gnu_printf) and (len(tc16) >= 1 or "capture_raw.mov" in ans16), f"tc={tc16} ans={ans16[:80]!r}")

        # Footer format check (`tok/s` first!)
        st_final = _http_json(f"{base_url}/status", timeout=5.0)
        footer_line = str(st_final.get("line", ""))
        footer_ok = bool(re.search(r"MambaNest\s*·\s*\d+\s*tok/s", footer_line))
        record("17_footer_tok_s_first", footer_ok, f"line={footer_line!r}")

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    passed = sum(1 for c in checks if c["pass"])
    print(f"E2E Gauntlet Score: {passed}/{len(checks)} passed")
    return {"passed": passed, "total": len(checks), "all_passed": passed == len(checks), "checks": checks}


def main() -> None:
    ap = argparse.ArgumentParser(description="M5 Laptop Benchmark, Parity & 16-Turn Harness QA Suite")
    ap.add_argument("--snapshot-baseline", type=Path, default=None, help="Save pre-edit golden token IDs and NLLs to JSON")
    ap.add_argument("--verify-baseline", type=Path, default=None, help="Verify current code against saved golden baseline JSON")
    ap.add_argument("--bench", action="store_true", help="Run 5-profile decode benchmark, reroute audit & seed/k matrix")
    ap.add_argument("--drafter-ablation", action="store_true", help="Run 4-drafter top-1 agreement & speed ablation")
    ap.add_argument("--e2e", action="store_true", help="Run live HTTP server 16-check functional regression gauntlet")
    ap.add_argument("--all", action="store_true", help="Run --bench + --drafter-ablation + --e2e")
    ap.add_argument("--quick", action="store_true", help="Shorter token counts for a ~35s smoke run")
    ap.add_argument("--out", type=Path, default=Path("m5_benchmark_and_qa_report.json"), help="Output JSON report path")
    args = ap.parse_args()

    if not any([args.snapshot_baseline, args.verify_baseline, args.bench, args.drafter_ablation, args.e2e, args.all]):
        args.all = True

    report: dict[str, Any] = {"machine": collect_machine_info()}
    print("Machine:", json.dumps(report["machine"], indent=2))

    if args.snapshot_baseline:
        report["baseline_snapshot"] = snapshot_or_verify_baseline("snapshot", args.snapshot_baseline, quick=args.quick)
    if args.verify_baseline and args.verify_baseline.is_file():
        report["baseline_verification"] = snapshot_or_verify_baseline("verify", args.verify_baseline, quick=args.quick)
    if args.bench or args.all:
        report["bench"] = run_benchmark_suite(quick=args.quick)
    if args.drafter_ablation or args.all:
        report["drafter_ablation"] = run_drafter_ablation(quick=args.quick)
    if args.e2e or args.all:
        report["e2e"] = run_e2e_server_gauntlet(quick=args.quick)

    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote full structured JSON report -> {args.out.resolve()}")


if __name__ == "__main__":
    main()
