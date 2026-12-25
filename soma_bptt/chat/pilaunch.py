"""``./mambanest pi``: pi (the terminal coding agent of earendil-works) as the screen, MambaNest as the model.

One command does the whole thing:

  1. finds pi (``MAMBANEST_PI``, the PATH, or this repository's own copy in ``.pi-local/``); when there is none it says what
     it installs and installs the pinned, tested version into ``.pi-local/`` with ``npm install --ignore-scripts`` (no sudo,
     nothing global; ``--global-install`` is the user's choice). Without Node it says so and opens the built-in chat;
  2. starts the MambaNest server in the background on a free local port, with the settings given (``--k``, ``--reroute``, ...);
  3. opens pi's interactive screen on it, tools off, a one-line system prompt, the extension ``chat/pi/mambanest.ts`` loaded
     (the provider, the footer status, the commands /k /reroute /first /nest);
  4. stops the server when pi exits, however it exits.

Nothing is written to the user's pi configuration: the provider is registered by the extension, for this run only, and the
sessions of these runs are kept under the MambaNest cache. ``--save-entry`` is the one exception, on request: it merges a
``mambanest`` provider into ``<agent dir>/models.json`` (read first, a dated backup beside it, every other key kept).

Everything after ``--`` goes to pi as it is: ``./mambanest pi -- -p "a question"`` (print mode), ``-- --mode json -p "..."``.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional, Sequence

PI_PACKAGE = "@earendil-works/pi-coding-agent"
PI_VERSION = "1.6.1"                    # the version this was tested with (2026-11-27); a newer one is not installed unasked
REPO = Path(__file__).resolve().parents[2]
LOCAL_DIR = REPO / ".pi-local"         # git-ignored: this repository's own copy of pi
EXTENSION = Path(__file__).resolve().parent / "pi" / "mambanest.ts"
SYSTEM_PROMPT = (
    "You are MambaNest running in pi, a local recurrent Mamba-2 mixture-of-experts coding and research assistant "
    "(an 812M Mamba-2 seed combined with routed 81M experts, O(1) recurrent state with zero attention and zero KV cache, "
    "plus an indexed archival tape for 1M+ token recall). Be accurate, clear, and concise."
)
SERVE_FLAGS = ("lib", "manifest", "source", "dtype", "k", "reroute", "reroute_every", "weights", "first_route", "seed_slot", "seed_size", "temp", "min_p", "top_k", "rep", "seed", "max_tokens", "preload_mb")


# ── pi itself ──────────────────────────────────────────────────────────────────────────────────────
def local_pi(repo: Path = REPO) -> Path:
    return Path(repo) / ".pi-local" / "node_modules" / ".bin" / "pi"


def find_pi(repo: Path = REPO, env: Optional[dict] = None) -> tuple[Optional[str], str]:
    """(path, where): ``MAMBANEST_PI``, then the PATH, then this repository's copy. (None, "") when there is none."""
    env = os.environ if env is None else env
    given = env.get("MAMBANEST_PI", "")
    if given:
        return (given, "MAMBANEST_PI") if os.access(given, os.X_OK) else (None, "")
    on_path = shutil.which("pi", path=env.get("PATH"))
    if on_path:
        return on_path, "PATH"
    lp = local_pi(repo)
    if os.access(lp, os.X_OK):
        return str(lp), "this repository (.pi-local)"
    return None, ""


def pi_version(pi: str) -> str:
    try:
        out = subprocess.run([pi, "--version"], capture_output=True, text=True, timeout=30)
        return (out.stdout or out.stderr).strip().splitlines()[-1].strip()
    except Exception:  # noqa: BLE001
        return ""


def install_command(repo: Path = REPO, global_: bool = False, npm: str = "npm") -> list[str]:
    """The exact npm command: the pinned version, never an install script, never sudo."""
    spec = f"{PI_PACKAGE}@{PI_VERSION}"
    if global_:
        return [npm, "install", "-g", "--ignore-scripts", "--no-audit", "--no-fund", spec]
    return [npm, "install", "--prefix", str(Path(repo) / ".pi-local"), "--ignore-scripts", "--no-audit", "--no-fund", spec]


def ensure_pi(repo: Path = REPO, global_: bool = False, install: bool = True, say=print) -> Optional[str]:
    """A pi to run, installed when there is none and Node is there. None = no pi and none can be had."""
    pi, where = find_pi(repo)
    if pi:
        v = pi_version(pi)
        say(f"pi {v or '(version unknown)'} from {where}" + ("" if v in ("", PI_VERSION) else f" (tested with {PI_VERSION})"))
        return pi
    npm = shutil.which("npm")
    if not npm or not shutil.which("node"):
        say("pi needs Node.js and there is none on this machine (https://nodejs.org, or `brew install node`): opening the built-in chat instead.")
        return None
    if not install:
        say("pi is not installed and --no-install was given: opening the built-in chat instead.")
        return None
    cmd = install_command(repo, global_, npm)
    say(f"pi is not on this machine. Installing {PI_PACKAGE}@{PI_VERSION} (about 165 MB, no install scripts, no sudo) "
        + ("globally" if global_ else f"into {Path(repo) / '.pi-local'}, a folder git ignores") + ":")
    say("  " + " ".join(cmd))
    if not global_:
        (Path(repo) / ".pi-local").mkdir(exist_ok=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        say(f"the install failed ({(r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() else r.returncode}): opening the built-in chat instead.")
        return None
    pi, where = find_pi(repo)
    if not pi and not global_:
        pi = str(local_pi(repo)) if local_pi(repo).exists() else None
    say(f"installed pi {pi_version(pi) if pi else ''}".rstrip())
    return pi


# ── pi's configuration (only on request) ───────────────────────────────────────────────────────────
def provider_entry(url: str) -> dict:
    """The ``mambanest`` provider as pi's ``models.json`` spells it. The context window: see ``chat/pi/mambanest.ts``."""
    return {"baseUrl": url.rstrip("/") + "/v1", "api": "openai-completions", "apiKey": "local",
            "models": [{"id": "mambanest", "name": "MambaNest (local)", "reasoning": False, "input": ["text"], "contextWindow": 2097152, "maxTokens": 1024,
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}]}


def agent_dir(env: Optional[dict] = None) -> Path:
    env = os.environ if env is None else env
    return Path(env.get("PI_CODING_AGENT_DIR") or (Path.home() / ".pi" / "agent")).expanduser()


def merge_models_json(path: Path, url: str, now: Optional[float] = None) -> dict:
    """Add (or update) the ``mambanest`` provider in a pi ``models.json`` and touch nothing else.

    The file is read first. A file that is not a JSON object with an object under ``providers`` is left exactly as it is and
    a ``ValueError`` says why. When the file exists and would change, a copy is kept beside it first
    (``models.json.before-mambanest-<UTC time>``); nothing is ever deleted. The write is a rename of a finished file.
    Returns {"changed": bool, "backup": path or None, "path": path}."""
    path = Path(path)
    entry = provider_entry(url)
    existed = path.exists()
    data: dict = {}
    if existed:
        raw = path.read_text()
        if raw.strip():
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as ex:
                raise ValueError(f"{path} is not valid JSON ({ex.msg} at line {ex.lineno}): left as it is") from None
            if not isinstance(data, dict) or not isinstance(data.get("providers", {}), dict):
                raise ValueError(f"{path} does not have the shape of a pi models.json: left as it is")
    providers = data.setdefault("providers", {})
    if providers.get("mambanest") == entry:
        return {"changed": False, "backup": None, "path": str(path)}
    backup = None
    if existed:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now))
        backup = path.with_name(f"{path.name}.before-mambanest-{stamp}")
        n = 1
        while backup.exists():
            backup = path.with_name(f"{path.name}.before-mambanest-{stamp}-{n}")
            n += 1
        shutil.copy2(path, backup)
    providers["mambanest"] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)
    return {"changed": True, "backup": str(backup) if backup else None, "path": str(path)}


# ── the two commands ───────────────────────────────────────────────────────────────────────────────
def free_port(host: str = "127.0.0.1") -> int:
    with socket.socket() as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def server_command(a, port: int, python: str = sys.executable, parent: Optional[int] = None) -> list[str]:
    """``python -m soma_bptt.chat serve`` with the settings of this run; the server stops by itself when ``parent`` is gone."""
    cmd = [python, "-m", "soma_bptt.chat", "serve", "--host", "127.0.0.1", "--port", str(port)]
    is_pi_lib = str(getattr(a, "lib", "")) == "pi" or str(getattr(a, "lib", "")).startswith("pi-")
    for name in SERVE_FLAGS:
        if name == "k" and is_pi_lib and not getattr(a, "k_explicit", True):
            continue  # let the server use its measured machine/bundle policy
        if name == "reroute" and is_pi_lib and not getattr(a, "reroute_explicit", False):
            continue  # let the server use the bundle's cadence unless explicitly overridden
        v = getattr(a, name, None)
        if v is None or v == "":
            continue
        cmd += ["--" + name.replace("_", "-"), str(v)]
    if getattr(a, "system", ""):
        pass                                                           # the system prompt goes to pi: the server reads it from pi's messages
    if parent is not None:
        cmd += ["--exit-with", str(parent)]
    return cmd


def pi_command(pi: str, system: str = SYSTEM_PROMPT, session_dir: Optional[Path] = None, extra: Sequence[str] = (), extension: Path = EXTENSION,
               tools: Sequence[str] = (), more_extensions: Sequence[Path] = ()) -> list[str]:
    """pi on MambaNest: the extension loaded by path, every other extension, skill, template, context file and tool off.
    ``tools`` (a pi-harness library only): the names of the tools pi offers (its own read, bash, edit, write; web_search and web_fetch of
    the web extension in ``more_extensions``); pi then sends its own system prompt, which the pi server replaces by the short one."""
    cmd = [pi, "-e", str(extension)] + [x for e in more_extensions for x in ("-e", str(e))] + ["--provider", "mambanest", "--model", "mambanest", "--no-mcp", "--no-extensions", "--no-skills",
           "--no-prompt-templates", "--no-context-files"] + (["--tools", ",".join(tools)] if tools else ["--no-tools", "--system-prompt", system or SYSTEM_PROMPT])
    if session_dir is not None and "--no-session" not in extra and "--session-dir" not in extra:
        cmd += ["--session-dir", str(session_dir)]
    return cmd + list(extra)


def wait_ready(url: str, proc, timeout: float = 600.0, say=print) -> bool:
    """True once ``GET /health`` answers. False when the server process ended or the time ran out."""
    t0, told = time.time(), False
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                if json.loads(r.read().decode()).get("status") == "ok":
                    return True
        except (urllib.error.URLError, OSError, ValueError):
            pass
        if not told and time.time() - t0 > 4:
            told = True
            if os.environ.get("MAMBANEST_OFFLINE", "") not in ("", "0"):
                say("  (loading local MLX weights and warming Metal kernels...)")
            else:
                say("  (loading the weights; the first run also fetches the output layer and the seed, about 0.3 GB)")
        time.sleep(0.25)
    return False


def stop_server(proc, grace: float = 5.0) -> None:
    """End the server and everything it started. Safe to call twice."""
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)                            # it runs in its own session (see run)
    except (ProcessLookupError, PermissionError):
        proc.terminate()
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        proc.wait(timeout=grace)


def run(a, extra: Sequence[str] = (), say=print, popen=subprocess.Popen, call=subprocess.call) -> int:
    """The whole of ``./mambanest pi``. Returns pi's exit code, or -1 when there is no pi to run (the caller opens the chat)."""
    from . import fetch as F
    if getattr(a, "save_entry", False):
        res = merge_models_json(agent_dir() / "models.json", f"http://127.0.0.1:{a.port or 8080}")
        say((f"added the mambanest provider to {res['path']}" + (f" (the file as it was: {res['backup']})" if res["backup"] else "")) if res["changed"]
            else f"{res['path']} already has this mambanest provider: not touched")
        say(f"It points at http://127.0.0.1:{a.port or 8080}/v1: start the server yourself with ./mambanest serve --port {a.port or 8080}, then pi --provider mambanest --model mambanest --no-tools")
        return 0
    pi = ensure_pi(REPO, getattr(a, "global_install", False), not getattr(a, "no_install", False), say)
    if pi is None:
        return -1
    if any(x in extra for x in ("--version", "-v", "--help", "-h")):   # pi about itself: no server needed
        return int(call(pi_command(pi, extra=extra), env=dict(os.environ, MAMBANEST_URL="http://127.0.0.1:8080", PI_OFFLINE="1")))
    port = a.port or free_port()
    url = f"http://127.0.0.1:{port}"
    cache = F.default_cache()
    cache.mkdir(parents=True, exist_ok=True)
    log_path = cache / "pi-server.log"
    cand_bins: list[str] = []
    m_venv = os.environ.get("MAMBANEST_VENV", "")
    if m_venv and os.path.isdir(os.path.join(m_venv, "bin")):
        cand_bins.append(os.path.abspath(os.path.join(m_venv, "bin")))
    exe_bin = os.path.dirname(os.path.abspath(sys.executable))
    if exe_bin and os.path.isdir(exe_bin) and exe_bin not in cand_bins:
        cand_bins.append(exe_bin)
    cur_path = os.environ.get("PATH", "")
    path_parts = [p for p in cur_path.split(os.pathsep) if p]
    for bdir in reversed(cand_bins):
        if bdir in path_parts:
            path_parts.remove(bdir)
        path_parts.insert(0, bdir)
    env = dict(os.environ, MAMBANEST_URL=url, PATH=os.pathsep.join(path_parts))
    if not getattr(a, "online", False):
        env["PI_OFFLINE"] = "1"                                        # a local model needs no network: without this pi's first interactive run
                                                                       # downloads fd and ripgrep into its own folder and checks for updates
    tools, more = [], []
    if str(getattr(a, "lib", "")) == "pi" or str(getattr(a, "lib", "")).startswith("pi-"):       # the pi harness's library: the flag, else mambanest.toml, else its manifest
        from pi_harness.runtime import mac
        try:
            choice, where = mac.tools_choice(getattr(a, "tools", ""), mac.manifest_tools(a))
        except ValueError as ex:
            say(str(ex))
            return 2
        tools = choice["builtin"] + (["web_search", "web_fetch"] if choice["web"] else [])
        more = [mac.WEB_EXTENSION] if choice["web"] else []
        env["MAMBANEST_PI_TOOLS"] = ",".join(tools) or "off"
        say(f"tools: {mac.describe(choice)} (from {where}; change with --tools off | on | read,bash,edit,write,web or in mambanest.toml)."
            + (" The model can " + " and ".join(x for x in ("read and change files and run commands in this folder" if choice["builtin"] else "", "search the web and fetch pages" if choice["web"] else "") if x)
               + ". It is a small model: look at what it does." if tools else ""))
        if choice["builtin"]:
            say(f"pi works in {os.environ.get('MAMBANEST_CWD') or os.getcwd()}")
        say(mac.speed_note(int(getattr(a, "k", 4) or 4), str(getattr(a, "seed_size", "") or "")))
    elif getattr(a, "tools", "") not in ("", "off"):
        say("--tools needs the pi library: ./mambanest pi --lib pi --tools on. The research library was never trained to call tools; they stay off.")
    say(f"starting the MambaNest server on {url} ({a.k} bodies, re-route {a.reroute}; its log: {log_path})")
    with open(log_path, "w") as log:
        server = popen(server_command(a, port, parent=os.getpid()), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(REPO),
                       env=env, start_new_session=True)               # its own session: Ctrl-C in pi's terminal does not reach it
    old = {}
    try:
        if not wait_ready(url, server, say=say):
            tail = log_path.read_text().strip().splitlines()[-3:] if log_path.exists() else []
            say("the MambaNest server did not start" + (": " + " | ".join(tail) if tail else ""))
            return 1
        cmd = pi_command(pi, getattr(a, "system", "") or SYSTEM_PROMPT, cache / "pi-sessions", extra, tools=tools, more_extensions=more)
        interactive = not any(x in extra for x in ("-p", "--print", "--mode", "--list-models", "--help", "-h", "--version", "--export"))
        if interactive:
            say("opening pi. In pi: /seed_size 80k|400k|800k|4m|8m|40m|80m|400m|800m|4b, /k N, /reroute X, /reroute_every N, /route, /weights X, /temp X, /rep X, /tools on|off, /tape on|off, /nest (/status); Escape stops an answer; Ctrl-D leaves. " + ("Tools are on." if tools else "No tools are offered to the model."))
        def leave(signum, _frame):                                    # killed from outside: go through the finally below
            raise SystemExit(128 + signum)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):    # while pi has the terminal, this process only waits and cleans up
            try:
                old[sig] = signal.signal(sig, signal.SIG_IGN if sig == signal.SIGINT else leave)
            except (ValueError, OSError):
                pass
        where = os.environ.get("MAMBANEST_CWD", "") if tools else ""   # with tools on, pi works in the folder ./mambanest was started in
        return int(call(cmd, env=env, **({"cwd": where} if where and os.path.isdir(where) else {})))
    finally:
        stop_server(server)
        for sig, h in old.items():
            try:
                signal.signal(sig, h)
            except (ValueError, OSError):
                pass
        if not any(x in extra for x in ("-p", "--print", "--mode")):
            say("the MambaNest server is stopped.")
