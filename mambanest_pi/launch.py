"""``./mambanest``: pi (the terminal coding agent of earendil-works) as the screen, the local model behind it.

One command does the whole thing:

  1. finds pi (``MAMBANEST_PI``, the PATH, or this repository's own copy in ``.pi-local/``). When there is none it says what
     it installs and installs the pinned, tested version into ``.pi-local/`` with ``npm install --ignore-scripts`` (no sudo,
     nothing global; ``--global-install`` is the user's choice);
  2. downloads the weights that are missing (the output layer, the seed and the router), with a progress line;
  3. starts the model's server in the background on a free local port;
  4. opens pi on it with the chosen tools and two extensions loaded by path (``pi/mambanest.ts``: the provider and the
     footer status; ``pi/web.ts``: the web tools, when they are on);
  5. stops the server when pi exits, however it exits.

Nothing is written to the user's own pi configuration: pi gets a settings folder of its own under the cache
(``PI_CODING_AGENT_DIR``, unless that variable is already set), and the sessions of these runs are kept there too.

Everything after ``--`` goes to pi as it is: ``./mambanest -- -p "a question"`` (print mode), ``-- --mode json -p "..."``.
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

from . import settings
from .settings import REPO

PI_PACKAGE = "@earendil-works/pi-coding-agent"
PI_VERSION = "1.6.1"                    # the version this was tested with; a newer one is not installed unasked
NODE_MIN = (22, 19, 0)                  # what pi 1.6.1 asks for
SYSTEM_PROMPT = "You are a helpful assistant."
SERVE_FLAGS = ("source", "k", "reroute", "weights", "first_route", "temp", "min_p", "top_k", "rep", "seed", "max_tokens")
PRINT_FLAGS = ("-p", "--print", "--mode")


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
        out = subprocess.run([pi, "--version"], capture_output=True, text=True, timeout=60, env=dict(os.environ, PI_OFFLINE="1"))
        return (out.stdout or out.stderr).strip().splitlines()[-1].strip()
    except Exception:  # noqa: BLE001
        return ""


def node_version(node: str = "node") -> Optional[tuple]:
    try:
        out = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
        return tuple(int(x) for x in out.lstrip("v").split(".")[:3])
    except Exception:  # noqa: BLE001
        return None


def install_command(repo: Path = REPO, global_: bool = False, npm: str = "npm") -> list[str]:
    """The exact npm command: the pinned version, never an install script, never sudo."""
    spec = f"{PI_PACKAGE}@{PI_VERSION}"
    if global_:
        return [npm, "install", "-g", "--ignore-scripts", "--no-audit", "--no-fund", spec]
    return [npm, "install", "--prefix", str(Path(repo) / ".pi-local"), "--ignore-scripts", "--no-audit", "--no-fund", spec]


NO_NODE = ("pi needs Node.js {need} or newer and {found}. Install it (https://nodejs.org, or `brew install node`) and run ./mambanest again. "
           "Without Node, ./mambanest chat opens a plain chat in this terminal (no tools).")


def ensure_pi(repo: Path = REPO, global_: bool = False, install: bool = True, say=print, run=subprocess.run) -> Optional[str]:
    """A pi to run, installed when there is none and Node is there. None = no pi and none can be had (the reason was said)."""
    pi, where = find_pi(repo)
    need = ".".join(str(x) for x in NODE_MIN)
    if pi:
        v = pi_version(pi)
        if not v:
            nv = node_version() if shutil.which("node") else None
            say(f"pi was found at {pi} but it does not run. " + NO_NODE.format(need=need, found="there is none on the PATH" if nv is None else f"this machine has {'.'.join(map(str, nv))}"))
            return None
        say(f"pi {v} from {where}" + ("" if v == PI_VERSION else f" (this was tested with {PI_VERSION})"))
        return pi
    npm, node = shutil.which("npm"), shutil.which("node")
    if not npm or not node:
        say(NO_NODE.format(need=need, found="there is none on the PATH" if not node else "npm is missing"))
        return None
    nv = node_version(node)
    if nv is None or nv < NODE_MIN:
        say(NO_NODE.format(need=need, found=f"this machine has {'.'.join(map(str, nv)) if nv else 'a node that does not run'}"))
        return None
    if not install:
        say(f"pi is not installed and --no-install was given. Install it yourself: {' '.join(install_command(repo, False, 'npm'))}")
        return None
    cmd = install_command(repo, global_, npm)
    say(f"pi is not on this machine. Installing {PI_PACKAGE}@{PI_VERSION} (about 165 MB, no install scripts, no sudo) "
        + ("globally" if global_ else f"into {Path(repo) / '.pi-local'}, a folder git ignores") + ":")
    say("  " + " ".join(cmd))
    if not global_:
        (Path(repo) / ".pi-local").mkdir(exist_ok=True)
    r = run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        tail = (r.stderr or r.stdout or "").strip().splitlines()[-6:]
        say("the install of pi failed:\n  " + "\n  ".join(tail or [f"npm ended with code {r.returncode}"]))
        return None
    pi, where = find_pi(repo)
    if not pi:
        say("npm said the install worked, but no pi was found afterwards. With --global-install, npm's global bin folder must be on the PATH.")
        return None
    say(f"installed pi {pi_version(pi)}".rstrip())
    return pi


# ── the server and pi ──────────────────────────────────────────────────────────────────────────────
def free_port(host: str = "127.0.0.1") -> int:
    with socket.socket() as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def server_command(a, port: int, python: str = sys.executable, parent: Optional[int] = None) -> list[str]:
    """``python -m mambanest_pi serve`` with the settings of this run; the server stops by itself when ``parent`` is gone."""
    cmd = [python, "-m", "mambanest_pi", "serve", "--host", "127.0.0.1", "--port", str(port)]
    for name in SERVE_FLAGS:
        v = getattr(a, name, None)
        if v is None or v == "":
            continue
        cmd += ["--" + name.replace("_", "-"), str(v)]
    if parent is not None:
        cmd += ["--exit-with", str(parent)]
    return cmd


def pi_command(pi: str, system: str = SYSTEM_PROMPT, session_dir: Optional[Path] = None, extra: Sequence[str] = (), tools: Sequence[str] = (), web: bool = False) -> list[str]:
    """pi on the local model: our extensions loaded by path; every other extension, skill, template, context file and MCP server off.
    ``tools``: the names of the tools pi offers (its own read, bash, edit, write; web_search and web_fetch of the web extension).
    With tools, pi sends its own system prompt and the server replaces it by the short one the model was trained with."""
    cmd = [pi, "-e", str(settings.PROVIDER_EXTENSION)] + (["-e", str(settings.WEB_EXTENSION)] if web else [])
    cmd += ["--provider", "mambanest", "--model", "mambanest", "--no-mcp", "--no-extensions", "--no-skills", "--no-prompt-templates", "--no-context-files"]
    cmd += ["--tools", ",".join(tools)] if tools else ["--no-tools", "--system-prompt", system or SYSTEM_PROMPT]
    if session_dir is not None and "--no-session" not in extra and "--session-dir" not in extra:
        cmd += ["--session-dir", str(session_dir)]
    return cmd + list(extra)


def wait_ready(url: str, proc, timeout: float = 900.0, say=print) -> bool:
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
            say("  (loading the weights)")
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


def pi_env(base: dict, url: str, cache: Path, online: bool) -> dict:
    env = dict(base, MAMBANEST_URL=url)
    env.setdefault("PI_CODING_AGENT_DIR", str(cache / "pi-agent"))     # pi's settings folder for these runs: the user's own is not touched
    env.setdefault("PI_TELEMETRY", "0")
    if not online:
        env["PI_OFFLINE"] = "1"                                        # a local model needs no network: without this pi checks for updates
    return env                                                         # and downloads its helper programs (fd, ripgrep) on a first run


def run(a, extra: Sequence[str] = (), say=print, popen=subprocess.Popen, call=subprocess.call) -> int:
    """The whole of ``./mambanest``. Returns pi's exit code, or 3 when there is no pi to run."""
    from . import fetch as F
    from . import runtime
    cache = F.default_cache()
    if any(x in extra for x in ("--version", "-v", "--help", "-h")):   # pi about itself: no server needed
        pi = ensure_pi(REPO, getattr(a, "global_install", False), not getattr(a, "no_install", False), say)
        return 3 if pi is None else int(call(pi_command(pi, extra=extra), env=pi_env(os.environ, "http://127.0.0.1:8080", cache, False)))
    pi = ensure_pi(REPO, getattr(a, "global_install", False), not getattr(a, "no_install", False), say)
    if pi is None:
        return 3
    lib = runtime.library(a, log=say, out=sys.stderr)                  # the manifest: downloaded on the first start
    try:
        choice, where = settings.tools_choice(getattr(a, "tools", ""), runtime.release_tools(lib))
    except ValueError as ex:
        say(str(ex))
        return 2
    tools = choice["builtin"] + (["web_search", "web_fetch"] if choice["web"] else [])
    need = lib.missing_bytes(lib.base())
    if need:
        say(f"downloading the weights: {need / 1e6:.0f} MB from {lib.source.describe()} to {lib.dir} (once)")
        for what in lib.base():
            lib.path(what)
    port = a.port or free_port()
    url = f"http://127.0.0.1:{port}"
    log_path = cache / "server.log"
    env = pi_env(os.environ, url, cache, getattr(a, "online", False))
    env["MAMBANEST_TOOLS"] = "on" if tools else "off"
    where_pi = os.environ.get("MAMBANEST_CWD") or os.getcwd()
    say(f"tools: {settings.describe(choice)} (from {where}; change with --tools off | on | read,bash,edit,write,web or in mambanest.toml)."
        + (" The model can " + " and ".join(x for x in ("read and change files and run commands in this folder" if choice["builtin"] else "", "search the web and fetch pages" if choice["web"] else "") if x)
           + ". It is a small model: check what it does." if tools else ""))
    if choice["builtin"]:
        say(f"pi works in {where_pi}")
    say(settings.speed_note(int(a.k)) + (" Experts are downloaded when the router first picks them (about 60 MB each)." if int(a.k) > 1 and len(lib.cached()) < len(lib.order) else ""))
    say(f"starting the model's server on {url} (its log: {log_path})")
    with open(log_path, "w") as log:
        server = popen(server_command(a, port, parent=os.getpid()), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(REPO),
                       env=env, start_new_session=True)               # its own session: Ctrl-C in pi's terminal does not reach it
    old = {}
    try:
        if not wait_ready(url, server, say=say):
            tail = log_path.read_text().strip().splitlines()[-5:] if log_path.exists() else []
            say("the model's server did not start" + (":\n  " + "\n  ".join(tail) if tail else ""))
            return 1
        cmd = pi_command(pi, getattr(a, "system", "") or SYSTEM_PROMPT, cache / "pi-sessions", extra, tools=tools, web=choice["web"])
        interactive = not any(x in extra for x in PRINT_FLAGS + ("--list-models", "--export"))
        if interactive:
            say("opening pi. In pi: /k N, /reroute X, /first X, /nest (status); Escape stops an answer; Ctrl-D leaves. " + ("Tools are on." if tools else "No tools are offered to the model."))

        def leave(signum, _frame):                                    # killed from outside: go through the finally below
            raise SystemExit(128 + signum)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):    # while pi has the terminal, this process only waits and cleans up
            try:
                old[sig] = signal.signal(sig, signal.SIG_IGN if sig == signal.SIGINT else leave)
            except (ValueError, OSError):
                pass
        return int(call(cmd, env=env, **({"cwd": where_pi} if os.path.isdir(where_pi) else {})))
    finally:
        stop_server(server)
        for sig, h in old.items():
            try:
                signal.signal(sig, h)
            except (ValueError, OSError):
                pass
        if not any(x in extra for x in PRINT_FLAGS):
            say("the model's server is stopped.")
