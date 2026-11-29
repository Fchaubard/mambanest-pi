#!/usr/bin/env python3
"""The end-to-end test, as a stranger would meet the project: a fresh clone, an empty home folder, no pi, the real launcher.

    python3 scripts/user_test.py --staging release_staging [--md docs/USER_TEST.md] [--json results.json] [--keep]

What it sets up, all inside one new work folder:

  * a local file server (``scripts/range_server.py``) that serves the staged release under the path GitHub will use,
    ``/Fchaubard/mambanest-pi/releases/download/weights-v1/``, and answers 302 first, as GitHub does;
  * ``git clone`` of this repository (the committed state);
  * an empty HOME (so: an empty weights cache, no pi settings, no pip cache) and an empty TMPDIR;
  * a PATH with node, npm, a Python 3.10 to 3.14 and the system tools, and NO pi;
  * an environment built from nothing: only PATH, HOME, TMPDIR, LANG, TERM, USER, the npm folders (so that a global install
    would land in the work folder and be seen) and ``MAMBANEST_SOURCE`` pointing at the local server.

Then it runs the real ``./mambanest`` in scratch project folders. Requests go through pi's print mode with ``--mode json``,
so every tool call pi ran is in the output as an event. A case passes on what the files, the events and the logs show
(the file is what was asked, the command ran, the expert files were downloaded), never on what the model says it did.
Cases that depend on the model are run several times with different sampler seeds.

Standard library only. Needs: git, node (22.19 or newer) with npm, a Python 3.10 to 3.14, network for pip, npm, tiktoken's
vocabulary and the web case.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import platform
import pty
import re
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PREFIX = "/Fchaubard/mambanest-pi/releases/download/weights-v1"
SEEDS = (0, 1, 2)


def load_range_server():
    spec = importlib.util.spec_from_file_location("range_server", REPO / "scripts" / "range_server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sh(cmd, **kw) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, **kw).stdout.strip()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


class World:
    """The stranger's machine: the work folder, the clone, the environment, the file server."""

    def __init__(self, staging: Path, work: Path, throttle_mbps: float = 0.0) -> None:
        self.work, self.staging = work, staging
        self.home, self.tmp, self.bin = work / "home", work / "tmp", work / "bin"
        for d in (self.home, self.tmp, self.bin):
            d.mkdir(parents=True, exist_ok=True)
        self.clone = work / "mambanest-pi"
        rs = load_range_server()
        self.srv = rs.make_server(staging, PREFIX, 0, redirect=True, throttle=throttle_mbps * 1e6)
        self.seen = self.srv.RequestHandlerClass.seen
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.source = f"http://127.0.0.1:{self.srv.server_address[1]}{PREFIX}"
        self.tools = {}
        for name in ("node", "npm", "npx", "git"):
            real = shutil.which(name)
            if real is None and name != "npx":
                raise SystemExit(f"user_test: {name} is needed on the PATH of the tester")
            if real:
                (self.bin / name).symlink_to(real)
                self.tools[name] = real
        py = next((c for c in ("python3.12", "python3.13", "python3.11", "python3.14", "python3.10") if shutil.which(c)), None)
        if py is None:
            raise SystemExit("user_test: a python3.10 to python3.14 is needed on the PATH of the tester")
        (self.bin / py).symlink_to(shutil.which(py))
        self.python = py
        assert shutil.which("pi", path=f"{self.bin}:/usr/bin:/bin:/usr/sbin:/sbin") is None, "the stranger's PATH must have no pi"
        self.env = {"PATH": f"{self.bin}:/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(self.home), "TMPDIR": str(self.tmp), "LANG": "en_US.UTF-8", "TERM": "xterm-256color",
                    "USER": "stranger", "LOGNAME": "stranger", "SHELL": "/bin/bash", "NPM_CONFIG_PREFIX": str(work / "npm-global"), "NPM_CONFIG_CACHE": str(work / "npm-cache"),
                    "MAMBANEST_SOURCE": self.source}
        self.cache = self.home / ".cache" / "mambanest-pi"
        self.weights = self.cache / "weights-v1"

    def git_clone(self) -> str:
        subprocess.run(["git", "clone", "-q", str(REPO), str(self.clone)], check=True, env=self.env)
        return sh(["git", "-C", str(self.clone), "rev-parse", "--short", "HEAD"])

    def launcher(self) -> str:
        return str(self.clone / "mambanest")

    def run(self, args: list, cwd: Path, timeout: float = 600.0, env: dict = None) -> dict:
        """One run of the launcher. Returns the exit code, the two outputs, the seconds, the server's log and the assets asked for."""
        n0 = len(self.seen)
        t0 = time.time()
        try:
            r = subprocess.run([self.launcher()] + args, cwd=str(cwd), env=env or self.env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
            rc, out, err = r.returncode, r.stdout, r.stderr
        except subprocess.TimeoutExpired as ex:
            rc, out, err = -9, (ex.stdout or b"").decode("utf-8", "replace") if isinstance(ex.stdout, bytes) else (ex.stdout or ""), "TIMEOUT after %d s" % timeout
        sec = time.time() - t0
        log = (self.cache / "server.log").read_text() if (self.cache / "server.log").exists() else ""
        if env is not None and env.get("MAMBANEST_CACHE"):
            lp = Path(env["MAMBANEST_CACHE"]) / "server.log"
            log = lp.read_text() if lp.exists() else ""
        assets = [p.split("?")[0].rsplit("/", 1)[1] for m, p, _r in self.seen[n0:] if m == "GET" and p.startswith("/_files/")]
        return {"rc": rc, "out": out, "err": err, "seconds": sec, "server_log": log, "assets": assets}

    def clean(self, text: str) -> str:
        """No machine paths in a report."""
        for path, name in ((str(self.work.resolve()), "<work>"), (str(self.work), "<work>"), (str(REPO), "<repo>"), (str(Path.home()), "~")):
            text = text.replace(path, name)
        return text


# ── reading a run ──────────────────────────────────────────────────────────────────────────────────
def events(out: str) -> list:
    ev = []
    for line in out.splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict) and "type" in d:
            ev.append(d)
    return ev


def tool_runs(ev: list) -> list:
    """[(tool name, arguments, is error, result text)] of every tool pi ran, in order."""
    out = []
    for d in ev:
        if d["type"] == "tool_execution_end":
            start = next((s for s in ev if s["type"] == "tool_execution_start" and s.get("toolCallId") == d.get("toolCallId")), {})
            text = "".join(c.get("text", "") for c in (d.get("result") or {}).get("content", []) if isinstance(c, dict))
            out.append((d.get("toolName"), start.get("args") or {}, bool(d.get("isError")), text))
    return out


def final_text(ev: list) -> str:
    """The text of the assistant's last message."""
    for d in reversed(ev):
        if d["type"] == "message_end" and d.get("message", {}).get("role") == "assistant":
            return "".join(c.get("text", "") for c in d["message"].get("content", []) if c.get("type") == "text")
    return ""


def answers(server_log: str) -> list:
    """The server's own line per answer: {tokens, tok_s, bodies, calls}."""
    out = []
    for m in re.finditer(r"answer \d+: (\d+) tokens, ([\d.]+) tok/s, first after ([\d.]+) s, bodies (\S+), calls (.*?), tape lookups (\d+), ended by (\w+)", server_log):
        out.append({"tokens": int(m.group(1)), "tok_s": float(m.group(2)), "bodies": m.group(4).split(","), "calls": m.group(5), "greps": int(m.group(6))})
    return out


def speed(ans: list) -> str:
    v = [a["tok_s"] for a in ans if a["tokens"] >= 12]
    return f"{sum(v) / len(v):.0f}" if v else "-"


def said(run: dict, ev: list) -> str:
    calls = "; ".join(f"{n}({json.dumps(a, ensure_ascii=False)[:90]}){' ERROR' if e else ''}" for n, a, e, _t in tool_runs(ev)) or "no tool call"
    return f"calls: {calls}. Final answer: {final_text(ev).strip()[:220]!r}"


# ── the cases that depend on the model ─────────────────────────────────────────────────────────────
def case_list(d: Path):
    for name, text in (("app.py", "print('hello')\n"), ("notes.txt", "alpha\nbeta\n"), ("todo.md", "- write tests\n")):
        (d / name).write_text(text)
    names = ("app.py", "notes.txt", "todo.md")

    def check(run, ev):
        ls = [t for n, a, e, t in tool_runs(ev) if n == "bash" and re.search(r"\b(ls|find)\b", str(a.get("command", ""))) and not e]
        if not ls:
            return False, "no ls command was run"
        if not all(x in ls[-1] for x in names):
            return False, "the ls output does not hold the three files"
        miss = [x for x in names if x not in final_text(ev)]
        return (not miss), ("ls ran; the answer names the three files" if not miss else f"ls ran; the answer does not name {', '.join(miss)}")
    return "List the files in this folder.", check


def case_read(d: Path):
    (d / "settings.json").write_text('{\n  "name": "demo",\n  "port": 9137,\n  "debug": false\n}\n')
    (d / "README.md").write_text("# demo\n")

    def check(run, ev):
        got = [t for n, a, e, t in tool_runs(ev) if not e and "settings.json" in json.dumps(a) and "9137" in t]
        if not got:
            return False, "no tool call returned the content of settings.json"
        ok = "9137" in final_text(ev)
        return ok, "the file was read; the answer " + ("says 9137" if ok else "does not say 9137")
    return "What port is set in settings.json?", check


def case_append(d: Path):
    before = "- milk\n- eggs\n- bread\n"
    (d / "shopping.txt").write_text(before)

    def check(run, ev):
        now = (d / "shopping.txt").read_text() if (d / "shopping.txt").exists() else None
        if now is not None and now.rstrip("\n").split("\n") == ["- milk", "- eggs", "- bread", "- butter"]:
            return True, "shopping.txt is the three old lines and then '- butter'"
        return False, f"shopping.txt is now {now!r}"
    return 'Add the line "- butter" at the end of shopping.txt.', check


def case_edit(d: Path):
    (d / "settings.json").write_text('{\n  "name": "demo",\n  "port": 8080,\n  "debug": false\n}\n')

    def check(run, ev):
        try:
            now = json.loads((d / "settings.json").read_text())
        except (ValueError, OSError) as ex:
            return False, f"settings.json is not JSON any more ({ex})"
        ok = now == {"name": "demo", "port": 9001, "debug": False}
        return ok, "settings.json has port 9001 and nothing else changed" if ok else f"settings.json is now {json.dumps(now)}"
    return "In settings.json, change the port to 9001.", check


def case_shell(d: Path):
    (d / "data.csv").write_text("id,value\n" + "".join(f"{i},{i * i}\n" for i in range(36)))        # 37 lines

    def check(run, ev):
        ran = [t for n, a, e, t in tool_runs(ev) if n == "bash" and "wc" in str(a.get("command", "")) and not e]
        if not ran:
            return False, "no wc command was run"
        if "37" not in ran[-1]:
            return False, f"wc printed {ran[-1].strip()[:60]!r}, not 37"
        ok = "37" in final_text(ev)
        return ok, "wc ran and printed 37; the answer " + ("says 37" if ok else "does not say 37")
    return "Run the command wc -l data.csv and tell me the number of lines.", check


def case_web(d: Path):
    def check(run, ev):
        web = [(n, e, t) for n, a, e, t in tool_runs(ev) if n in ("web_search", "web_fetch")]
        good = [t for n, e, t in web if not e and len(t) > 80 and not t.startswith("No results")]
        if not web:
            return False, "no web tool was called"
        if not good:
            return False, "the web tools were called and returned nothing (network?): " + "; ".join(f"{n}: {t.strip()[:60]!r}" for n, _e, t in web[:2])
        ok = "herbert" in final_text(ev).lower()
        return ok, f"{len(good)} web call(s) returned text; the answer " + ("names Frank Herbert" if ok else "does not name Herbert")
    return "Search the web: who wrote the novel Dune?", check


MODEL_CASES = (("list files", case_list, "pi ran ls; its output and the answer hold the 3 file names"),
               ("read a file and answer", case_read, "a tool call returned settings.json; the answer says the port in it (9137)"),
               ("append a line to a file", case_append, "shopping.txt on the disk is the 3 old lines and then the new one"),
               ("change a value in a file", case_edit, "settings.json on the disk has the new port and nothing else changed"),
               ("run a shell command", case_shell, "pi ran wc -l; its output and the answer say 37"),
               ("web search", case_web, "a web tool returned text from the network; the answer names the author"))


def run_model_case(w: World, name: str, make, flags: list, seeds=SEEDS, timeout: float = 300.0) -> dict:
    rows = []
    for seed in seeds:
        d = w.work / "projects" / f"{name.replace(' ', '_')}_{seed}{''.join(flags).replace('-', '_')}"
        d.mkdir(parents=True)
        prompt, check = make(d)
        run = w.run(flags + ["--seed", str(seed), "--", "--mode", "json", "-p", prompt], d, timeout)
        ev = events(run["out"])
        ok, why = check(run, ev) if run["rc"] == 0 else (False, f"the launcher ended with code {run['rc']}: {run['err'].strip().splitlines()[-1] if run['err'].strip() else ''}")
        rows.append({"seed": seed, "ok": bool(ok), "why": why, "seconds": run["seconds"], "answers": answers(run["server_log"]), "what": said(run, ev), "assets": run["assets"], "err": run["err"]})
    return {"name": name, "prompt": prompt, "runs": rows, "passed": sum(r["ok"] for r in rows), "of": len(rows)}


# ── the interactive screen ─────────────────────────────────────────────────────────────────────────
def interactive(w: World, d: Path, wait_start: float = 25.0) -> dict:
    """pi's own screen in a pseudo-terminal: wait for it, type a request, read the screen, /nest, leave with Ctrl-D."""
    (d / "hello.txt").write_text("hello\n")
    (d / "world.txt").write_text("world\n")
    t0 = time.time()
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(d)
        os.execvpe(w.launcher(), ["mambanest"], w.env)
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 120, 0, 0))
    raw = b""

    def pump(seconds: float, until: bytes = b"") -> None:
        nonlocal raw
        t = time.time()
        while time.time() - t < seconds:
            r, _, _ = select.select([fd], [], [], 0.05)
            if not r:
                if until and until in raw:
                    return
                continue
            try:
                data = os.read(fd, 65536)
            except OSError:
                return
            if not data:
                return
            raw += data
            for q, a in ((b"\x1b[6n", b"\x1b[1;1R"), (b"\x1b[c", b"\x1b[?62;22c")):      # the two questions a terminal is asked
                if q in data:
                    os.write(fd, a)

    def text(b: bytes) -> str:
        return re.sub(r"\x1b\[[0-9;?<>=]*[A-Za-z]|\x1b\][^\x07\x1b]*(\x07|\x1b\\)|\x1b[()][A-Z0-9]|\x1b[=>]|[\x00-\x08\x0b-\x1f]", "", b.decode("utf-8", "replace"))
    pump(wait_start, until=b"MambaNest \xc2\xb7")
    pump(2)
    started = "MambaNest ·" in text(raw)
    a = len(raw)
    os.write(fd, b"List the files in this folder.")
    pump(0.5)
    os.write(fd, b"\r")
    pump(25, until=b"world.txt")
    pump(6)
    seen_files = all(x in text(raw[a:]) for x in ("hello.txt", "world.txt"))
    b = len(raw)
    os.write(fd, b"/nest\r")
    pump(4)
    nest = "last answer:" in text(raw[b:])
    os.write(fd, b"\x04")
    pump(10, until=b"server is stopped")
    stopped = "the model's server is stopped" in text(raw)
    code = None
    for _ in range(50):
        p, st = os.waitpid(pid, os.WNOHANG)
        if p:
            code = os.waitstatus_to_exitcode(st)
            break
        time.sleep(0.1)
    if code is None:
        os.kill(pid, 15)
    left = sh(["pgrep", "-f", f"{w.clone}/.venv/bin/python -m mambanest_pi serve"])
    checks = {"pi's screen came up with the MambaNest status line": started, "the answer on the screen names both files": seen_files, "/nest shows the last answer's numbers": nest,
              "Ctrl-D left pi and the launcher said the server is stopped": stopped and code == 0, "no server process was left": not left}
    return {"ok": all(checks.values()), "checks": checks, "seconds": time.time() - t0}


# ── GitHub's own file server ───────────────────────────────────────────────────────────────────────
PUBLIC_ASSET = ("https://github.com/BurntSushi/ripgrep/releases/download/14.1.1", "ripgrep-14.1.1-aarch64-apple-darwin.tar.gz")


def github_check(w: World) -> tuple:
    """The downloader against a real GitHub release asset (another project's public file, 1.8 MB, never run): the whole file,
    then the second half through a Range request. Shows that the redirect to GitHub's file server keeps the Range."""
    import urllib.request
    sys.path.insert(0, str(w.clone))
    from mambanest_pi import fetch as F
    F.USER_AGENT = "python-urllib"
    out = w.work / "github-check"
    out.mkdir()
    src = F.Source(PUBLIC_ASSET[0])
    try:
        with src.open(PUBLIC_ASSET[1] + ".sha256") as r:
            want = r.read().decode().split()[0]
        whole = F.fetch(src, PUBLIC_ASSET[1], out / "whole.bin", None, want)
        size = whole.stat().st_size
        (out / "resumed.bin.part").write_bytes(whole.read_bytes()[:size // 2])
        seen, real = [], urllib.request.urlopen

        def spy(req, timeout=None):
            r = real(req, timeout=timeout)
            seen.append((req.get_header("Range"), r.status, r.url.split("/")[2], r.headers.get("Content-Range")))
            return r
        urllib.request.urlopen = spy
        try:
            F.fetch(src, PUBLIC_ASSET[1], out / "resumed.bin", size, want)
        finally:
            urllib.request.urlopen = real
        rng, status, host, cr = seen[0]
        ok = len(seen) == 1 and status == 206 and rng == f"bytes={size // 2}-" and host != "github.com" and F.sha256_file(out / "resumed.bin") == want
        return ok, f"{size} bytes, published SHA-256 matches; the resumed half: request Range {rng}, answer {status} from {host}, Content-Range {cr}"
    except Exception as ex:  # noqa: BLE001
        return False, f"{type(ex).__name__}: {ex}"


# ── the report ─────────────────────────────────────────────────────────────────────────────────────
def machine() -> dict:
    return {"macos": sh(["sw_vers", "-productVersion"]), "chip": sh(["sysctl", "-n", "machdep.cpu.brand_string"]), "ram_gb": round(int(sh(["sysctl", "-n", "hw.memsize"]) or 0) / (1 << 30)),
            "arch": platform.machine()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--staging", default=str(REPO / "release_staging"))
    ap.add_argument("--work", default="", help="the work folder (default: a new one under the system's temp folder)")
    ap.add_argument("--md", default="", help="write the report here (Markdown)")
    ap.add_argument("--json", default="", help="write every detail here")
    ap.add_argument("--keep", action="store_true", help="do not delete the work folder afterwards")
    ap.add_argument("--only", default="", help="comma list of case names to run after the first start (default: all)")
    ap.add_argument("--no-web", action="store_true")
    a = ap.parse_args(argv)
    staging = Path(a.staging).resolve()
    if not (staging / "manifest.json").exists():
        raise SystemExit(f"user_test: {staging} has no manifest.json (run scripts/make_release.py first)")
    work = Path(a.work).resolve() if a.work else Path(tempfile.mkdtemp(prefix="mambanest-user-test-")).resolve()
    work.mkdir(parents=True, exist_ok=True)
    w = World(staging, work)
    man = json.loads((staging / "manifest.json").read_text())
    res = {"machine": machine(), "node": sh([w.tools["node"], "--version"]), "python": sh([shutil.which(w.python), "--version"]), "date_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "rows": [], "notes": []}
    rows = res["rows"]

    def row(case: str, checked: str, ok, seconds, detail: str = "", result: str = "") -> None:
        """``seconds`` None = the row reads the run of the row before it."""
        rows.append({"case": case, "checked": checked, "ok": bool(ok), "result": result or ("pass" if ok else "FAIL"), "seconds": None if seconds is None else round(seconds, 1), "detail": w.clean(detail)})
        print(f"[{rows[-1]['result']:>9}] {case}  ({'same run' if seconds is None else f'{seconds:.1f} s'})  {w.clean(detail)[:230]}", flush=True)

    t0 = time.time()
    res["commit"] = w.git_clone()
    row("fresh clone", "git clone of the repository into an empty folder", (w.clone / "mambanest").exists(), time.time() - t0, f"commit {res['commit']}")

    # ── errors a stranger may meet first ──
    proj = work / "projects" / "errors"
    proj.mkdir(parents=True)
    r = w.run(["--help"], proj, 600)
    venv_made = (w.clone / ".venv" / "bin" / "python").exists()
    row("--help (first run of the launcher)", "makes .venv, installs the 3 packages, prints the help", r["rc"] == 0 and "./mambanest --tools off" in r["out"] and venv_made, r["seconds"],
        "the first run made .venv and installed mlx, numpy and tiktoken" if venv_made else r["err"][-300:])
    res["venv_seconds"] = r["seconds"]
    bad = dict(w.env, MAMBANEST_SOURCE=w.source + "-nothing", MAMBANEST_CACHE=str(work / "cache-404"))
    r = w.run(["--", "-p", "hi"], proj, 600, env=bad)
    res["pi_install_seconds"] = r["seconds"]
    pi_local = w.clone / ".pi-local" / "node_modules" / ".bin" / "pi"
    glob = work / "npm-global"
    nothing_global = not glob.exists() or not any(glob.rglob("pi*"))
    row("pi is missing", "pi is installed into the clone's .pi-local with npm, no sudo, nothing global", pi_local.exists() and nothing_global and "sudo " not in r["err"].replace("no sudo", ""), r["seconds"],
        next((line.strip() for line in r["err"].splitlines() if "npm install" in line or line.strip().startswith("/")), "") + f" | .pi-local/node_modules/.bin/pi exists: {pi_local.exists()}; "
        f"npm's global folder untouched: {nothing_global}; ~/.pi made: {(w.home / '.pi').exists()}")
    row("weights address is wrong (404)", "a plain message and exit code 2, no traceback", r["rc"] == 2 and "404" in r["err"] and "Traceback" not in r["err"], None, r["err"].strip().splitlines()[-1] if r["err"].strip() else "")
    dead = dict(w.env, MAMBANEST_SOURCE="http://127.0.0.1:9/none", MAMBANEST_CACHE=str(work / "cache-nonet"))
    r = w.run(["--", "-p", "hi"], proj, 600, env=dead)
    row("no network for the weights", "a plain message and exit code 2, no traceback", r["rc"] == 2 and "cannot reach" in r["err"] and "Traceback" not in r["err"], r["seconds"], r["err"].strip().splitlines()[-1] if r["err"].strip() else "")

    nonode = dict(w.env, PATH=f"{work / 'bin-nonode'}:/usr/bin:/bin:/usr/sbin:/sbin", MAMBANEST_CACHE=str(work / "cache-nonode"), MAMBANEST_PI="")
    (work / "bin-nonode").mkdir()
    (work / "bin-nonode" / w.python).symlink_to(shutil.which(w.python))
    moved = w.clone / ".pi-local-aside"
    (w.clone / ".pi-local").rename(moved)                                 # as on a machine where pi was never installed
    r = w.run(["--", "-p", "hi"], proj, 120, env=nonode)
    moved.rename(w.clone / ".pi-local")
    row("no Node.js on the PATH", "a plain message that names Node and the plain chat, exit code 3, nothing installed", r["rc"] == 3 and "pi needs Node.js" in r["err"] and "./mambanest chat" in r["err"] and "Traceback" not in r["err"],
        r["seconds"], r["err"].strip().splitlines()[-1] if r["err"].strip() else "")
    nopy = dict(w.env, PATH="/usr/bin:/bin:/usr/sbin:/sbin", MAMBANEST_VENV=str(work / "venv-nopython"))
    r = w.run(["--help"], proj, 120, env=nopy)
    sys_py = sh(["/usr/bin/python3", "--version"]) or "none"
    if (work / "venv-nopython").exists():
        res["notes"].append(f"The system's own python3 ({sys_py}) is new enough, so the row 'no Python 3.10 to 3.14' could not show the message on this machine.")
    else:
        row("no Python 3.10 to 3.14 on the PATH", f"a plain message that says what to install, exit code 1 (the PATH held only the system's python3: {sys_py})",
            r["rc"] == 1 and "Python 3.10 to 3.14 is needed" in r["err"] and "brew install python" in r["err"], r["seconds"], " ".join(x.strip() for x in r["err"].strip().splitlines()[:2]))

    t1 = time.time()
    ok, detail = github_check(w)
    row("a real GitHub release asset (another project's public file)", "the downloader follows GitHub's redirect to its file server; a half-downloaded file is continued with a Range request (206); the published SHA-256 matches",
        ok, time.time() - t1, detail)

    # ── the first real start: default settings, 4 bodies ──
    d = work / "projects" / "first_start"
    d.mkdir(parents=True)
    prompt, check = case_list(d)
    before = len(w.seen)
    r = w.run(["--", "--mode", "json", "-p", prompt], d, 1500)
    ev = events(r["out"])
    ok, why = check(r, ev) if r["rc"] == 0 else (False, f"exit code {r['rc']}: {r['err'][-400:]}")
    base = [x for x in r["assets"] if not x.startswith("expert_")]
    experts = sorted(set(x for x in r["assets"] if x.startswith("expert_")))
    res["first_start"] = {"seconds": r["seconds"], "base_assets": base, "base_bytes": sum((staging / x).stat().st_size for x in set(base)), "experts": experts, "stderr": w.clean(r["err"])}
    row("first start (default: tools on, 4 bodies), list files", "downloads manifest, output layer, seed, router; opens pi; pi ran ls", ok and sorted(set(base)) == ["head_int8.safetensors", "manifest.json", "router_tfidf.npz", "seed_int6.safetensors"],
        r["seconds"], f"downloaded {', '.join(sorted(set(base)))} ({res['first_start']['base_bytes'] / 1e6:.0f} MB); {why}. {said(r, ev)}")
    ans = answers(r["server_log"])
    on_disk = sorted(p.name for p in w.weights.glob("expert_*.safetensors")) if w.weights.exists() else []
    by_file = {e["file"]: e for e in man["experts"]}
    sums_ok = all(sha256_file(w.weights / n) == by_file[n]["sha256"] for n in on_disk)
    four = [x for x in ans if len(x["bodies"]) == 4]
    row("default k = 4: experts on demand", "the server's log shows 4 bodies (the seed first); 3 expert files were asked for after the start and are on the disk with the manifest's SHA-256",
        bool(four) and all(x["bodies"][0] == "seed" for x in ans) and len(experts) >= 3 and len(on_disk) >= 3 and sums_ok and all(x in on_disk for x in experts), None,
        f"bodies {','.join(four[-1]['bodies']) if four else (ans[-1]['bodies'] if ans else 'none')}; asked the server for {', '.join(experts) or 'no expert'}; on the disk: {len(on_disk)} expert files, checksums {'match' if sums_ok else 'DO NOT match'}; "
        f"{speed(ans)} tok/s")
    res["speed_k4"] = speed(ans)

    only = [x.strip() for x in a.only.split(",") if x.strip()]
    for name, make, checked in MODEL_CASES:
        if (only and name not in only) or (a.no_web and name == "web search"):
            continue
        c = run_model_case(w, name, make, [])
        res.setdefault("cases", []).append(c)
        sec = sum(x["seconds"] for x in c["runs"]) / len(c["runs"])
        worst = next((x for x in c["runs"] if not x["ok"]), c["runs"][0])
        row(name, checked + f" ({len(c['runs'])} runs, sampler seeds {', '.join(str(s) for s in SEEDS)})", c["passed"] == c["of"], sec,
            f"{worst['why']}. {worst['what']}", result=f"{c['passed']} of {c['of']}" + ("" if c["passed"] == c["of"] else " FAIL" if c["passed"] == 0 else " (partly)"))

    # ── settings ──
    d = work / "projects" / "tools_off"
    d.mkdir(parents=True)
    prompt, _ = case_list(d)
    r = w.run(["--tools", "off", "--", "--mode", "json", "-p", prompt], d, 300)
    ev = events(r["out"])
    ans = answers(r["server_log"])
    row("--tools off", "pi ran no tool, the server got no tool call, an answer came", r["rc"] == 0 and not tool_runs(ev) and "tools: off" in r["err"] and bool(final_text(ev).strip()) and all(x["calls"] == "none" for x in ans) and bool(ans),
        r["seconds"], f"{len(tool_runs(ev))} tool runs; server log: {len(ans)} answer(s), calls {', '.join(x['calls'] for x in ans)}. {said(r, ev)}")
    r = w.run(["--tools", "read,telnet", "--", "-p", "hi"], d, 120)
    row("--tools with an unknown name", "a plain message and exit code 2", r["rc"] == 2 and "telnet" in r["err"] and "Traceback" not in r["err"], r["seconds"], r["err"].strip().splitlines()[-1] if r["err"].strip() else "")

    d = work / "projects" / "k1"
    d.mkdir(parents=True)
    prompt, check = case_list(d)
    r = w.run(["--k", "1", "--", "--mode", "json", "-p", prompt], d, 300)
    ev = events(r["out"])
    ans = answers(r["server_log"])
    ok, why = check(r, ev) if r["rc"] == 0 else (False, f"exit code {r['rc']}")
    row("--k 1", "the server's log shows the seed alone in every answer; no expert file was asked for; the request still works", r["rc"] == 0 and bool(ans) and all(x["bodies"] == ["seed"] for x in ans) and not [x for x in r["assets"] if x.startswith("expert_")] and ok,
        r["seconds"], f"bodies {','.join(ans[-1]['bodies']) if ans else 'none'}; expert files asked for: {len([x for x in r['assets'] if x.startswith('expert_')])}; {speed(ans)} tok/s; {why}")
    res["speed_k1"] = speed(ans)

    toml = w.clone / "mambanest.toml"
    toml.write_text('[pi]\ntools = "read"\n')
    d = work / "projects" / "toml"
    d.mkdir(parents=True)
    prompt, _ = case_read(d)
    r = w.run(["--", "--mode", "json", "-p", prompt], d, 300)
    ev = events(r["out"])
    toml.unlink()
    row("mambanest.toml: tools = \"read\"", "the start line names the file; only read was offered (no bash, edit, write or web run)", r["rc"] == 0 and "read (from mambanest.toml" in r["err"] and all(n == "read" for n, _a, _e, _t in tool_runs(ev)),
        r["seconds"], f"start line: {[x for x in r['err'].splitlines() if x.startswith('tools:')][0].split(';')[0] if 'tools:' in r['err'] else '(none)'}). {said(r, ev)}")

    # ── the other commands ──
    d = work / "projects" / "chat"
    d.mkdir(parents=True)
    r = w.run(["chat", "--once", "--prompt", "Say hello in one short sentence.", "--no-color"], d, 300)
    row("./mambanest chat (no pi)", "an answer and a status line with tokens per second", r["rc"] == 0 and "tok/s" in r["out"] and "●" in r["out"], r["seconds"], " ".join(r["out"].strip().splitlines()[-3:])[:260])

    d = work / "projects" / "interactive"
    d.mkdir(parents=True)
    it = interactive(w, d)
    row("pi's interactive screen", "in a pseudo-terminal: the screen comes up, a typed request is answered, /nest works, Ctrl-D leaves and stops the server", it["ok"], it["seconds"],
        "; ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in it["checks"].items()))

    n_before = len(list(w.weights.glob("expert_*.safetensors")))
    r = w.run(["clean"], work / "projects" / "chat", 120)
    left = sorted(p.name for p in w.weights.iterdir())
    row("./mambanest clean", "the downloaded experts are deleted; the seed, the output layer and the router stay", r["rc"] == 0 and left == ["head_int8.safetensors", "manifest.json", "router_tfidf.npz", "seed_int6.safetensors"], r["seconds"],
        f"{n_before} expert files before; now in the cache: {', '.join(left)}. {r['out'].strip()}")

    off = dict(w.env, MAMBANEST_OFFLINE="1", MAMBANEST_SOURCE="http://127.0.0.1:9/none")
    d = work / "projects" / "offline"
    d.mkdir(parents=True)
    prompt, check = case_list(d)
    r = w.run(["--", "--mode", "json", "-p", prompt], d, 300, env=off)
    ev = events(r["out"])
    ans = answers(r["server_log"])
    ok, why = check(r, ev) if r["rc"] == 0 else (False, f"exit code {r['rc']}: {r['err'][-200:]}")
    row("second start with MAMBANEST_OFFLINE=1 and no experts on the disk", "starts from the cache without any download; the seed answers alone", ok and bool(ans) and all(x["bodies"] == ["seed"] for x in ans) and not r["assets"], r["seconds"],
        f"bodies {','.join(ans[-1]['bodies']) if ans else 'none'}; files asked for: {len(r['assets'])}; {why}")

    nonet = dict(w.env, MAMBANEST_SOURCE="http://127.0.0.1:9/none")
    d = work / "projects" / "nonet"
    d.mkdir(parents=True)
    prompt, check = case_list(d)
    r = w.run(["--", "--mode", "json", "-p", prompt], d, 300, env=nonet)
    ev = events(r["out"])
    ans = answers(r["server_log"])
    ok, why = check(r, ev) if r["rc"] == 0 else (False, f"exit code {r['rc']}: {r['err'][-200:]}")
    row("second start with the network gone (no setting)", "the experts cannot be downloaded: the server says so once in its log and the seed answers alone, without a long wait",
        ok and bool(ans) and all(x["bodies"] == ["seed"] for x in ans) and "could not be downloaded" in r["server_log"] and r["seconds"] < 30, r["seconds"],
        f"bodies {','.join(ans[-1]['bodies']) if ans else 'none'}; {why}; server log: {next((x.strip()[:150] for x in r['server_log'].splitlines() if 'could not be' in x), '(no line)')}")

    # ── a first start over a slower line: the same downloads at 100 Mbit/s ──
    slow = World.__new__(World)
    slow.__dict__.update(w.__dict__)
    rs = load_range_server()
    slow.srv = rs.make_server(staging, PREFIX, 0, redirect=True, throttle=12.5e6)
    slow.seen = slow.srv.RequestHandlerClass.seen
    threading.Thread(target=slow.srv.serve_forever, daemon=True).start()
    slow_env = dict(w.env, MAMBANEST_SOURCE=f"http://127.0.0.1:{slow.srv.server_address[1]}{PREFIX}", MAMBANEST_CACHE=str(work / "cache-slow"))
    d = work / "projects" / "slow"
    d.mkdir(parents=True)
    prompt, check = case_list(d)
    r = slow.run(["--", "--mode", "json", "-p", prompt], d, 900, env=slow_env)
    ev = events(r["out"])
    ok, why = check(r, ev) if r["rc"] == 0 else (False, f"exit code {r['rc']}: {r['err'][-200:]}")
    n_exp = len(set(x for x in r["assets"] if x.startswith("expert_")))
    res["slow_start_seconds"] = r["seconds"]
    row("first start with the server held to 100 Mbit/s", "the same downloads through a line of 12.5 MB/s (empty cache; .venv and pi already there)", ok, r["seconds"],
        f"295 MB at the start and {n_exp} experts ({n_exp * 59.5:.0f} MB) during the first answer; {why}")
    slow.srv.shutdown()

    res["total_seconds"] = time.time() - t0
    res["sizes"] = {"venv_mb": round(sum(f.stat().st_size for f in (w.clone / ".venv").rglob("*") if f.is_file() and not f.is_symlink()) / 1e6),
                    "pi_local_mb": round(sum(f.stat().st_size for f in (w.clone / ".pi-local").rglob("*") if f.is_file() and not f.is_symlink()) / 1e6) if (w.clone / ".pi-local").exists() else 0,
                    "pi_home_made": (w.home / ".pi").exists(), "home_entries": sorted(p.name for p in w.home.iterdir())}
    w.srv.shutdown()
    if a.json:
        Path(a.json).write_text(w.clean(json.dumps(res, indent=1, ensure_ascii=False)) + "\n")
    if a.md:
        Path(a.md).write_text(w.clean(report(res)))
    failed = [r_ for r_ in rows if not r_["ok"]]
    print(f"\n{len(rows) - len(failed)} of {len(rows)} rows passed in {res['total_seconds'] / 60:.1f} minutes." + (" Failed: " + "; ".join(r_["case"] for r_ in failed) if failed else ""))
    if not a.keep:
        shutil.rmtree(work, ignore_errors=True)
    else:
        print(f"work folder kept: {work}")
    return 0


def report(res: dict) -> str:
    m, fs = res["machine"], res["first_start"]
    rows = res["rows"]
    failed = [r for r in rows if not r["ok"]]
    out = ["# User test: a new user's first run", "",
           f"Run on {res['date_utc']} UTC, commit `{res['commit']}`, by `scripts/user_test.py`. Machine: {m['chip']}, {m['ram_gb']} GB, macOS {m['macos']}; node {res['node']}, {res['python']}.", "",
           "## What was done", "",
           "- A local file server served the staged release under `/Fchaubard/mambanest-pi/releases/download/weights-v1/`. It answers 302 first and supports Range, as GitHub does.",
           "- `git clone` of the repository into an empty folder.",
           "- An empty HOME (so an empty weights cache, no pi settings, no pip cache) and an empty TMPDIR.",
           "- A PATH with node, npm, one Python and the system tools. No pi on it.",
           "- An environment built from nothing: PATH, HOME, TMPDIR, LANG, TERM, USER, the two npm folders and `MAMBANEST_SOURCE` (the local server). No other variable.",
           "- The real `./mambanest`, in scratch project folders. Requests went through pi's print mode with `--mode json`, so every tool call that pi ran is an event in the output.",
           "- A case passes on what the files, the events and the logs show. The model's own words are never the proof.",
           f"- Cases that depend on the model ran {len(SEEDS)} times, with sampler seeds {', '.join(str(s) for s in SEEDS)}. The result column says how many runs passed.", "",
           "## Result", "",
           f"{len(rows) - len(failed)} of {len(rows)} rows passed." + (" Not passed: " + "; ".join(f"{r['case']} ({r['result']})" for r in failed) + "." if failed else ""), "",
           "| Case | What is checked | Result | Time |", "|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['case']} | {r['checked']} | {r['result']} | " + ("(same run) |" if r["seconds"] is None else f"{r['seconds']:.1f} s |"))
    out += ["", "Time is the wall time of the whole command: the launcher, the server's start, the answer, and for a new cache the downloads. For a case with several runs it is the mean.", "",
            "For the cases that depend on the model, the detail below lists the tool calls that pi ran. It shows whether a failure comes from the calls the model wrote or from the launcher.", "",
            "## First start", "",
            "| Step | Measured |", "|---|---|",
            f"| `.venv` and the three packages (pip, from the network) | {res['venv_seconds']:.0f} s, {res['sizes']['venv_mb']} MB on the disk |",
            f"| pi 1.6.1 into `.pi-local` (npm, from the network) | {res['pi_install_seconds']:.0f} s, {res['sizes']['pi_local_mb']} MB on the disk |",
            f"| Weights at the start: {', '.join(sorted(set(fs['base_assets'])))} | {fs['base_bytes'] / 1e6:.1f} MB |",
            f"| Experts during the first answer | {len(fs['experts'])} files, {len(fs['experts']) * 59.5:.0f} MB |",
            f"| First start to the end of the first request, local server without a speed limit | {fs['seconds']:.1f} s |",
            f"| The same with the server held to 100 Mbit/s (12.5 MB/s) | {res['slow_start_seconds']:.1f} s |",
            f"| Speed while writing, 4 bodies / the seed alone | {res['speed_k4']} / {res['speed_k1']} tokens per second |", "",
            "The download times are from a local server. They say what the launcher does with a fast line and with a 100 Mbit/s line. They do not say how fast GitHub is.", "",
            "What the launcher printed on the first start (paths shortened):", "", "```", fs["stderr"].strip(), "```", "",
            "## Each row in detail", ""]
    for r in rows:
        out.append(f"- **{r['case']}** ({r['result']}): {r['detail']}")
    for c in res.get("cases", []):
        out += ["", f"### {c['name']}: {c['passed']} of {c['of']}", "", f"Request: `{c['prompt']}`", ""]
        for x in c["runs"]:
            bodies = x["answers"][-1]["bodies"] if x["answers"] else []
            out.append(f"- seed {x['seed']}: {'pass' if x['ok'] else 'FAIL'} in {x['seconds']:.1f} s ({len(bodies)} bodies, {speed(x['answers'])} tok/s). {x['why']}. {x['what']}")
    if res.get("notes"):
        out += ["", "## Notes", ""] + [f"- {n}" for n in res["notes"]]
    out += ["", "## After the test", "",
            f"- The test's home folder holds: {', '.join('`' + x + '`' for x in res['sizes']['home_entries']) or 'nothing'}. `~/.pi` was {'made' if res['sizes']['pi_home_made'] else 'not made'}: pi's settings for these runs are under the weights cache.",
            "- npm's global folder was not written to. pi is in the clone's `.pi-local` folder.", "",
            "## What this test does not cover", "",
            "- This project's own GitHub release. It was not public when this ran. The row with a real GitHub asset shows the redirect and the Range request against GitHub with another project's file; the weights themselves came from the local server.",
            "- Other Macs. This ran on one machine. Other chips, macOS 14 and 15, and Python 3.10, 3.11, 3.13 and 3.14 were not tried.",
            "- An Intel Mac, a terminal under Rosetta, and a macOS older than 14. The launcher has a message for each. They were read, not run.",
            "- Long sessions. Every request here is short.", ""]
    return "\n".join(out)


if __name__ == "__main__":
    raise SystemExit(main())
