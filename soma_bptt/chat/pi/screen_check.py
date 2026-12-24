"""Drive pi's interactive screen on MambaNest through a pseudo-terminal and write down what the screen shows.

    python soma_bptt/chat/pi/screen_check.py [--out screens.txt] [--cmd "./mambanest pi --first-route prompt"]

Needs ``pyte`` (a terminal emulator in Python: ``pip install pyte``), only for this check. It starts the command in a
pseudo-terminal of 120 x 40, waits for pi's screen, sends two prompts and reads the streamed answers, stops a long answer
with Escape, runs /nest, /k 2 and /reroute turn, presses Ctrl-C during an answer, leaves with Ctrl-D, and then checks that
no MambaNest server is left. The prompts are the ones below (my own). Exit code 0 = every step was seen on the screen.
"""
from __future__ import annotations

import argparse
import fcntl
import os
import pty
import re
import select
import shlex
import struct
import subprocess
import sys
import termios
import time

import pyte

COLS, ROWS = 120, 40


class Term:
    def __init__(self, cmd: list, cwd: str, env: dict) -> None:
        self.screen = pyte.Screen(COLS, ROWS)
        self.stream = pyte.ByteStream(self.screen)
        self.raw = b""
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            os.chdir(cwd)
            os.execvpe(cmd[0], cmd, env)
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, COLS, 0, 0))
        self.code = None

    def pump(self, seconds: float) -> None:
        t0 = time.time()
        while time.time() - t0 < seconds:
            r, _, _ = select.select([self.fd], [], [], 0.05)
            if not r:
                continue
            try:
                d = os.read(self.fd, 65536)
            except OSError:
                return
            if not d:
                return
            self.raw += d
            self.stream.feed(d)
            for q, a in ((b"\x1b[6n", b"\x1b[1;1R"), (b"\x1b[c", b"\x1b[?62;22c")):      # the two questions a terminal is asked
                if q in d:
                    os.write(self.fd, a)

    def text(self) -> str:
        return "\n".join(line.rstrip() for line in self.screen.display).rstrip()

    def wait(self, pattern: str, timeout: float, gone: str = "") -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout:
            self.pump(0.2)
            t = self.text()
            if re.search(pattern, t) and not (gone and re.search(gone, t)):
                return True
            if self.exited():
                return False
        return False

    def send(self, s: str, slow: float = 0.004) -> None:
        for ch in s:
            os.write(self.fd, ch.encode())
            time.sleep(slow)

    def exited(self) -> bool:
        if self.code is None:
            try:
                pid, status = os.waitpid(self.pid, os.WNOHANG)
            except ChildProcessError:
                self.code = -1
                return True
            if pid:
                self.code = os.waitstatus_to_exitcode(status)
        return self.code is not None


def servers() -> list:
    out = subprocess.run(["pgrep", "-fl", "soma_bptt.chat serve"], capture_output=True, text=True).stdout.strip()
    return [line for line in out.splitlines() if line]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", default="./mambanest pi --first-route prompt")
    ap.add_argument("--cwd", default=os.getcwd())
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    env = dict(os.environ, TERM="xterm-256color", COLUMNS=str(COLS), LINES=str(ROWS))
    log, ok = [], True
    before = servers()

    def note(title: str, t: Term, seen: bool) -> None:
        nonlocal ok
        ok = ok and seen
        log.append(f"===== {title}: {'seen' if seen else 'NOT SEEN'} =====\n{t.text()}\n")
        print(f"[{'ok' if seen else 'MISSING'}] {title}", flush=True)

    t = Term(shlex.split(a.cmd), a.cwd, env)
    note("pi's screen is up, the footer shows MambaNest", t, t.wait(r"MambaNest · \d bod", 240))
    foot = r"(\d+) tok/s"
    t.send("What is a good name for a small sailing boat?")
    t.pump(0.3)
    t.send("\r")
    seen = t.wait(foot, 120)
    note("prompt 1: a streamed answer, then tokens per second in the footer", t, seen)
    first = re.search(foot, t.text())
    long_prompt = "Write a very long story about a lighthouse keeper and the sea, with many chapters."
    t.send(long_prompt)
    t.pump(0.3)
    t.send("\r")
    streaming = t.wait(r"with many chapters\.\n\s*\n?\s*\S", 30)                # the first words of the answer are on the screen
    t.pump(0.7)
    t.send("\x1b")                                                          # Escape: pi's "interrupt"
    seen = t.wait(r"Operation aborted", 30)
    note("prompt 2: streaming seen, Escape stops the answer", t, seen and streaming)
    t.pump(1.5)                                                             # a key right after Escape would be read as one chord
    t.send("/nest", slow=0.08)
    t.pump(0.5)
    note("/nest is offered as a command while it is typed", t, t.wait(r"nest\s+.*MambaNest: the bodies in use", 10))
    t.send("\r")
    note("/nest shows the bodies, the router's calls and the speed", t, t.wait(r"this chat: \d+ tokens.*\n.*settings: k \d", 20))
    t.send("/k 2", slow=0.08)
    t.pump(0.5)
    t.send("\r")
    note("/k 2 changes the running server", t, t.wait(r"MambaNest · 2 bodies", 20))
    t.pump(0.5)
    t.send("/reroute turn", slow=0.08)
    t.pump(0.5)
    t.send("\r")                                                            # with pi's list of the six cadences open, the first Enter picks
    if not t.wait(r"re-route turn", 3):                                     # from the list and the second one runs the command
        t.send("\r")
    note("/reroute turn changes the running server", t, t.wait(r"re-route turn", 20))
    t.send("Give me one tip for sleeping well.\r")
    t.pump(0.8)
    t.send("\x03")                                                          # Ctrl-C during an answer: pi clears the editor, the answer goes on
    seen = t.wait(r"MambaNest · 2 bodies: seed [^\n]*tok/s", 120)
    note("prompt 3 with Ctrl-C pressed during the answer", t, seen)
    t.pump(1.5)
    t.send("\x04")                                                          # Ctrl-D on an empty editor: leave
    t0 = time.time()
    while not t.exited() and time.time() - t0 < 30:
        t.pump(0.2)
    if not t.exited():
        t.send("\x03\x03")
        t.pump(3.0)
    left = t.exited()
    time.sleep(1.0)
    after = [s for s in servers() if s not in before]
    print(f"[{'ok' if left else 'MISSING'}] pi left (exit code {t.code})")
    print(f"[{'ok' if not after else 'MISSING'}] no MambaNest server is left" + (f": {after}" if after else ""))
    ok = ok and left and not after
    tail = re.sub(rb"\x1b\[[0-9;?]*[a-zA-Z]", b"", t.raw[-600:]).decode("utf-8", "replace").replace("\r", "")
    log.append(f"===== after pi: exit code {t.code}, servers left: {len(after)} =====\n{tail.strip()}\n")
    if first:
        print(f"tokens per second in the footer after prompt 1: {first.group(1)}")
    if a.out:
        with open(a.out, "w") as f:
            f.write("\n".join(log))
    if not t.exited():
        os.kill(t.pid, 15)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
