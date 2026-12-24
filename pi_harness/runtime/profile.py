"""What MambaNest costs the Mac while it runs: memory, CPU, GPU, energy, speed (docs/PI_HARNESS.md, part F; François, 2026-11-28).

    python -m pi_harness.runtime.profile --lib pi [--manifest v1] [--k 1,2,3,4] [--tokens 600] [--long 4500] [--json out.json]

One process per row (so that peak memory is that row's own), each: load the library, answer a fixed prompt with ``--tokens`` new
tokens (sampling as the library's manifest says), and for the long row read a prompt and write past 4,096 tokens.

    resident memory   ``ps -o rss`` of the process at the end, and its peak (``getrusage``)
    MLX memory        ``mx.get_active_memory`` / ``get_peak_memory`` (the GPU-side buffers; on Apple silicon they are in the same RAM)
    CPU percent       the process's CPU time over the wall time of the generation (100 = one core)
    GPU use           "Device Utilization %" of the GPU from ``ioreg`` (no sudo), sampled during the generation: the whole machine's GPU,
                      not only this process. ``powermetrics`` would give watts and needs sudo: not used.
    energy impact     the POWER column of ``top`` for the process (Apple's unitless "energy impact"), mean of the samples
    tokens per second, time to first token, disk used by the library's cache folder

``live()`` gives the cheap part (memory, CPU since the last call) for the server's ``/status``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import threading
import time

_last = {"t": None, "cpu": None}


def rss_mb(pid: int = 0) -> float:
    try:
        return int(subprocess.run(["ps", "-o", "rss=", "-p", str(pid or os.getpid())], capture_output=True, text=True, timeout=5).stdout.strip() or 0) / 1024
    except Exception:  # noqa: BLE001
        return 0.0


def live() -> dict:
    """Memory now and CPU percent since the last call (for /status)."""
    fp, fp_max = footprint_mb(os.getpid())
    out = {"footprint_mb": fp, "footprint_max_mb": fp_max, "rss_mb": round(rss_mb()), "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20) if sys.platform == "darwin" else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}
    try:
        import mlx.core as mx
        out["mlx_active_mb"], out["mlx_peak_mb"] = round(mx.get_active_memory() / (1 << 20)), round(mx.get_peak_memory() / (1 << 20))
    except Exception:  # noqa: BLE001
        pass
    t, c = time.time(), sum(os.times()[:2])
    if _last["t"] is not None and t > _last["t"]:
        out["cpu_percent"] = round(100 * (c - _last["cpu"]) / (t - _last["t"]))
    _last["t"], _last["cpu"] = t, c
    return out


def gpu_util() -> float:
    try:
        t = subprocess.run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], capture_output=True, text=True, timeout=5).stdout
        m = re.search(r'"Device Utilization %"\s*=\s*(\d+)', t)
        return float(m.group(1)) if m else -1.0
    except Exception:  # noqa: BLE001
        return -1.0


def energy(pid: int) -> float:
    try:
        t = subprocess.run(["top", "-l", "2", "-s", "1", "-stats", "pid,power", "-pid", str(pid)], capture_output=True, text=True, timeout=10).stdout
        v = [float(x.split()[1]) for x in t.splitlines() if x.split()[:1] == [str(pid)]]
        return v[-1] if v else -1.0
    except Exception:  # noqa: BLE001
        return -1.0


def one(a, k: int, tokens: int, long_prompt: int) -> dict:
    """This process: one row."""
    from argparse import Namespace
    from pi_harness.runtime import mac
    args = Namespace(lib=a.lib, manifest=a.manifest, source=a.source, dtype="float16", k=k, reroute="2048", weights="router", first_route="prompt", seed_slot="forced", temp=0.3, min_p=0.05, top_k=0, rep=1.1,
                     seed=0, system="", max_tokens=tokens)
    t0 = time.time()
    session, engine, library = mac.build(args, log=lambda s: None)
    load_s = time.time() - t0
    prompt = "Write a long, detailed explanation of how tides work, with every step of the reasoning."
    if long_prompt:
        prompt = ("Here are my notes.\n\n" + "The harbour office opens at seven. Boats are counted at noon and again at dusk. " * (long_prompt // 18)) + "\n\nNow write a long, detailed report about these notes."
    samples = {"gpu": [], "energy": []}
    stop = threading.Event()

    def sampler():
        while not stop.wait(1.0):
            samples["gpu"].append(gpu_util())
            samples["energy"].append(energy(os.getpid()))
    th = threading.Thread(target=sampler, daemon=True)
    c0, w0 = sum(os.times()[:2]), time.time()
    th.start()
    n = 0
    for _ in session.ask(prompt, max_new=tokens):
        n += 1
    stop.set()
    wall, cpu = time.time() - w0, sum(os.times()[:2]) - c0
    last = session.last
    lv = live()
    g = [x for x in samples["gpu"] if x >= 0]
    e = [x for x in samples["energy"] if x >= 0]
    cache = sum(f.stat().st_size for f in library.dir.rglob("*") if f.is_file()) / 1e9
    return {"bodies": len(engine.members), "k_asked": k, "long_prompt_tokens": long_prompt, "tokens": last.get("tokens"), "finish": last.get("finish"), "context_at_end": engine.pos, "tok_s": round(last.get("decode_tok_s", 0.0), 1),
            "ttft_s": round(last.get("ttft_s") or 0.0, 3), "load_s": round(load_s, 2), "rss_mb": lv["rss_mb"], "peak_rss_mb": lv["peak_rss_mb"], "mlx_active_mb": lv.get("mlx_active_mb"), "mlx_peak_mb": lv.get("mlx_peak_mb"),
            "cpu_percent": round(100 * cpu / max(wall, 1e-9)), "gpu_percent_machine": round(sum(g) / len(g)) if g else None, "energy_impact": round(sum(e) / len(e), 1) if e else None, "cache_gb": round(cache, 2),
            "greps": last.get("greps")}


PI_PROMPTS = ("Explain in detail how a hash map works, with a small example in Python.",
              "What port is set in config.json?",
              "How many lines are in notes.txt?")
PI_FILES = {"config.json": '{"name": "demo", "port": 8123}\n', "notes.txt": "alpha line\nbeta line\ngamma line\n",
            "app.py": "def add(a, b):\n    return a + b\n\nprint(add(2, 3))\n"}


def footprint_mb(pid: int) -> tuple:
    """(memory now, the most it ever was) in MB as Activity Monitor's "Memory" column counts it (``phys_footprint`` of
    ``proc_pid_rusage``, RUSAGE_INFO_V4; it includes the GPU buffers, which ``ps -o rss`` misses). No sudo for one's own process."""
    try:
        import ctypes
        buf = (ctypes.c_uint64 * 64)()
        if ctypes.CDLL("/usr/lib/libSystem.B.dylib").proc_pid_rusage(int(pid), 4, ctypes.byref(buf)) != 0:
            return (None, None)
        # the struct starts with a 16-byte uuid = two uint64; then phys_footprint is field 7 and lifetime_max_phys_footprint field 28
        return (round(buf[2 + 7] / (1 << 20)), round(buf[2 + 28] / (1 << 20)))
    except Exception:  # noqa: BLE001
        return (None, None)


def cputime_s(pid: int) -> float:
    """CPU seconds (user + system) of a process so far, from ``ps -o cputime`` ([[dd-]hh:]mm:ss.cc)."""
    try:
        t = subprocess.run(["ps", "-o", "cputime=", "-p", str(pid)], capture_output=True, text=True, timeout=5).stdout.strip()
        days, _, t = t.rpartition("-")
        s = 0.0
        for part in t.split(":"):
            s = s * 60 + float(part)
        return s + (int(days) * 86400 if days else 0)
    except Exception:  # noqa: BLE001
        return 0.0


def _get(url: str, timeout: float = 3.0):
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except Exception:  # noqa: BLE001
        return None


def via_pi(a, k: int, tools: str, prompts=PI_PROMPTS, warm: bool = True) -> dict:
    """One row measured the way François uses it: the pi server (``python -m soma_bptt.chat serve --lib pi``) and real pi in print mode,
    one fresh pi session per prompt, in a throwaway folder with three small files. The server and pi are sampled every second."""
    import shutil
    import tempfile
    from pathlib import Path

    from pi_harness.runtime import mac
    from soma_bptt.chat import pilaunch as P
    choice = mac.parse_tools(tools)
    names = choice["builtin"] + (["web_search", "web_fetch"] if choice["web"] else [])
    pi = P.find_pi()[0]
    if not pi:
        raise SystemExit("pi is not installed")
    work = Path(tempfile.mkdtemp(prefix="mn_profile_"))
    proj, log = work / "proj", work / "answers.jsonl"
    port = P.free_port()
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, MAMBANEST_PI_TOOLS=",".join(names) or "off", MAMBANEST_PI_LOG=str(log), MAMBANEST_URL=url, PI_OFFLINE="1")
    cmd = [sys.executable, "-m", "soma_bptt.chat", "serve", "--lib", a.lib, "--manifest", a.manifest, "--k", str(k), "--port", str(port)] + (["--source", a.source] if a.source else [])
    t0 = time.time()
    srv = subprocess.Popen(cmd, cwd=str(P.REPO), env=env, stdout=open(work / "server.log", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    peak = {"srv_rss": 0.0, "srv_fp": 0, "pi_fp": 0, "mlx_active": 0, "mlx_peak": 0}
    try:
        if not P.wait_ready(url, srv, timeout=600, say=lambda s: None):
            raise SystemExit("the server did not start: " + (work / "server.log").read_text()[-400:])
        load_s = time.time() - t0
        rss_loaded, fp_loaded = rss_mb(srv.pid), footprint_mb(srv.pid)[0]

        def run_all(measure: bool) -> float:
            busy = 0.0
            for p in prompts:
                if proj.exists():
                    shutil.rmtree(proj)
                proj.mkdir()
                for name, body in PI_FILES.items():
                    (proj / name).write_text(body)
                pc = P.pi_command(pi, P.SYSTEM_PROMPT, None, ["--no-session", "-p", p], tools=names, more_extensions=[mac.WEB_EXTENSION] if choice["web"] else [])
                t = time.time()
                proc = subprocess.Popen(pc, cwd=str(proj), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
                while proc.poll() is None:
                    if measure:
                        peak["srv_rss"] = max(peak["srv_rss"], rss_mb(srv.pid))
                        peak["srv_fp"] = max(peak["srv_fp"], footprint_mb(srv.pid)[0] or 0)
                        peak["pi_fp"] = max(peak["pi_fp"], footprint_mb(proc.pid)[0] or 0)
                        st = (_get(url + "/status") or {}).get("machine") or {}
                        peak["mlx_active"] = max(peak["mlx_active"], st.get("mlx_active_mb") or 0)
                        peak["mlx_peak"] = max(peak["mlx_peak"], st.get("mlx_peak_mb") or 0)
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass
                    if time.time() - t > 600:
                        proc.kill()
                busy += time.time() - t
            return busy
        if warm:                                                       # the first pass fetches the experts the router picks: not measured
            run_all(False)
        log.write_text("")
        c0 = cputime_s(srv.pid)
        wall = run_all(True)
        cpu = cputime_s(srv.pid) - c0
        st = _get(url + "/status") or {}
        m = st.get("machine") or {}
        fp_end, fp_max = footprint_mb(srv.pid)
    finally:
        P.stop_server(srv)
    rows = [json.loads(x) for x in log.read_text().splitlines() if x.strip()]
    shutil.rmtree(work, ignore_errors=True)
    tokens = sum(r["tokens"] for r in rows)
    dec_s = sum(r["tokens"] / r["tok_s"] for r in rows if r["tok_s"] > 0)
    srv_s = sum(r["seconds"] for r in rows)
    first = [r["ttft_request_s"] for r in rows if not r["continued"]]
    after = [r["ttft_request_s"] for r in rows if r["continued"]]
    med = lambda v: round(sorted(v)[len(v) // 2], 3) if v else None
    return {"k": k, "tools": mac.describe(choice), "answers": len(rows), "tool_calls": sum(len(r["calls"]) for r in rows), "tokens": tokens,
            "tok_s": round(tokens / dec_s, 1) if dec_s else None, "tok_s_long_answer": max((r["tok_s"] for r in rows if r["tokens"] >= 200), default=None),
            "ttft_new_session_s": med(first), "ttft_after_tool_s": med(after), "bodies": sorted({len(r["bodies"]) for r in rows}),
            "server_mem_mb_loaded": fp_loaded, "server_mem_mb_peak": max(peak["srv_fp"], fp_end or 0), "server_mem_mb_lifetime_max": fp_max,
            "server_rss_mb_loaded": round(rss_loaded), "server_rss_mb_peak": round(max(peak["srv_rss"], m.get("rss_mb", 0))), "server_rss_mb_peak_getrusage": m.get("peak_rss_mb"),
            "mlx_active_mb": max(peak["mlx_active"], m.get("mlx_active_mb") or 0), "mlx_peak_mb": max(peak["mlx_peak"], m.get("mlx_peak_mb") or 0),
            "pi_mem_mb_peak": peak["pi_fp"], "server_cpu_percent_busy": round(100 * cpu / srv_s) if srv_s else None,
            "server_cpu_percent_wall": round(100 * cpu / wall) if wall else None, "load_s": round(load_s, 1), "wall_s": round(wall, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pi", default="", help="measure through real pi instead: a comma list of k:tools, e.g. 1:off,1:on,4:off,4:on")
    ap.add_argument("--lib", default="pi")
    ap.add_argument("--manifest", default="v1")
    ap.add_argument("--source", default="")
    ap.add_argument("--k", default="1,2,3,4")
    ap.add_argument("--tokens", type=int, default=600)
    ap.add_argument("--long", type=int, default=4500, help="tokens of prompt for the long row (0 = no long row)")
    ap.add_argument("--json", default="")
    ap.add_argument("--row", default="", help="(internal) k:tokens:long of the one row this process measures")
    a = ap.parse_args(argv)
    if a.row:
        k, tokens, lp = (int(x) for x in a.row.split(":"))
        print("ROW " + json.dumps(one(a, k, tokens, lp)), flush=True)
        return 0
    if a.pi:
        rows = []
        for spec in a.pi.split(","):
            k, tools = spec.split(":")
            rows.append(via_pi(a, int(k), tools.replace("+", ",")))
            print(json.dumps(rows[-1]), flush=True)
        cols = ("k", "tools", "server_mem_mb_peak", "server_mem_mb_lifetime_max", "server_rss_mb_peak", "mlx_active_mb", "mlx_peak_mb", "pi_mem_mb_peak", "server_cpu_percent_busy", "tok_s", "tok_s_long_answer", "ttft_new_session_s", "ttft_after_tool_s", "answers", "tool_calls")
        print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
        for r in rows:
            print("| " + " | ".join(str(r.get(c)) for c in cols) + " |")
        if a.json:
            open(a.json, "w").write(json.dumps({"rows": rows, "prompts": PI_PROMPTS, "machine": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
                                                "ram_gb": int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip() or 0) >> 30,
                                                "when": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}, indent=1))
        return 0
    rows = []
    plan = [(int(k), a.tokens, 0) for k in a.k.split(",")] + ([(int(a.k.split(",")[-1]), 1200, a.long)] if a.long else [])
    for k, tokens, lp in plan:
        r = subprocess.run([sys.executable, "-m", "pi_harness.runtime.profile", "--lib", a.lib, "--manifest", a.manifest, "--row", f"{k}:{tokens}:{lp}"] + (["--source", a.source] if a.source else []),
                           capture_output=True, text=True, timeout=1800)
        row = next((json.loads(x[4:]) for x in r.stdout.splitlines() if x.startswith("ROW ")), None)
        if row is None:
            print(f"row k={k} failed: {r.stderr[-400:]}", flush=True)
            continue
        rows.append(row)
        print(json.dumps(row), flush=True)
    cols = ("bodies", "long_prompt_tokens", "tokens", "tok_s", "ttft_s", "rss_mb", "peak_rss_mb", "mlx_active_mb", "mlx_peak_mb", "cpu_percent", "gpu_percent_machine", "energy_impact", "cache_gb")
    print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r.get(c)) for c in cols) + " |")
    if a.json:
        open(a.json, "w").write(json.dumps({"rows": rows, "machine": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(), "when": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
