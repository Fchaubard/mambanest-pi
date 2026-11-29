"""The plain terminal chat (``./mambanest chat``): no pi, no tools. Standard library only.

Type a message, read the answer as it is written. A line that starts with ``/`` is a command (``/help``). Ctrl-C stops an
answer; Ctrl-C or Ctrl-D on an empty line leaves. A line ending in ``\\`` continues on the next line.
"""
from __future__ import annotations

import sys
from pathlib import Path

from .runtime import MAX_K
from .server import CADENCES
from .settings import speed_note

HELP = """Commands
  /k N             bodies in the mixture: 4 = the seed and 3 experts (the default); 1 = the seed alone (faster)
  /reroute X       how often the router is asked again: once, turn (every reply), 8192, 4096, 2048, 1024 (tokens)
  /route           ask the router now                                    /first X   first choice: 256 (tokens) or prompt
  /temp X          temperature (0 = always the most likely token)        /minp X    keep tokens at least X times as likely as the best
  /topk N          keep the N most likely tokens (0 = off)               /rep X     repetition penalty (1 = off)
  /seed N          the sampler's seed                                    /max N     longest answer, in tokens
  /system TEXT     set the system prompt and start a new chat (no text = none)
  /new             a new chat                                            /status    what is loaded and how fast it ran
  /experts         the experts on this disk                              /save F    write this chat to the file F
  /help            this list                                             /quit      leave"""


class Style:
    def __init__(self, on: bool) -> None:
        self.on = on

    def __call__(self, code: str, s: str) -> str:
        return f"\033[{code}m{s}\033[0m" if self.on else s

    def dim(self, s): return self("2", s)
    def bold(self, s): return self("1", s)
    def accent(self, s): return self("38;5;71", s)
    def warn(self, s): return self("33", s)


def member_text(members, weights=None) -> str:
    if weights is None:
        return ", ".join(members)
    return ", ".join(f"{m} {w:.2f}" for m, w in zip(members, weights))


class Repl:
    def __init__(self, session, engine, library, out=sys.stdout, color=None) -> None:
        self.s, self.e, self.lib, self.out = session, engine, library, out
        self.c = Style(out.isatty() if color is None else color)
        self.events: list[dict] = []
        engine.on_event = self.events.append
        self.total_tokens, self.total_seconds = 0, 0.0

    def p(self, s: str = "", end: str = "\n") -> None:
        self.out.write(s + end)
        self.out.flush()

    def banner(self) -> None:
        e, c, man = self.e, self.c, self.lib.man
        self.p(c.accent("MambaNest") + c.dim(f"  plain chat  ·  {len(man['experts'])} experts, int{man['body_bits']} bodies, int{man['head_bits']} output layer"))
        self.p(c.dim(f"{speed_note(e.k)}  ·  {e.sampler.describe()}"))
        self.p(c.dim(f"weights in {self.lib.dir}"))
        self.p(c.dim("A small model: it writes fluent text and gets facts wrong. No tools in this chat (./mambanest opens pi with tools). /help for the commands.\n"))

    def status_line(self) -> str:
        last, e = self.s.last, self.e
        w = e.route_log[-1]["weights"] if e.route_log and e.route_log[-1]["members"] == e.members else None
        parts = [f"{last['decode_tok_s']:.0f} tok/s", f"{last['tokens']} tokens", f"first token {last['ttft_s']:.2f} s" if last.get("ttft_s") is not None else "no token",
                 f"bodies: {member_text(e.members, w)}"]
        if last.get("greps"):
            parts.append(f"tape: {last['greps']} lookup{'s' if last['greps'] != 1 else ''}, {last['grep_hits']} found")
        if last["finish"] != "stop":
            parts.append({"length": "stopped at the length limit", "loop": "stopped: it was repeating itself", "interrupt": "interrupted"}.get(last["finish"], last["finish"]))
        return " · ".join(parts)

    def show_events(self) -> None:
        for ev in self.events:
            if ev["event"] == "route" and ev.get("new"):
                self.p(self.c.dim(f"  [router at token {ev['pos']}: {member_text(ev['members'], ev['weights'])}; new {', '.join(ev['new'])}, "
                                  f"caught up on {ev['caught_up_tokens']:,} tokens in {ev['seconds']:.2f} s]"))
        self.events.clear()

    def reply(self, text: str) -> None:
        c = self.c
        self.events.clear()
        wrote = False
        try:
            for piece in self.s.ask(text):
                if not wrote:
                    self.show_events()
                    self.p(c.accent("● "), end="")
                    wrote = True
                    piece = piece.lstrip("\n")
                self.p(piece, end="")
        except KeyboardInterrupt:
            self.s.pi.open_turn = True
            self.p(c.dim("  [interrupted]"))
            return
        self.p()
        self.show_events()
        self.p(c.dim("  " + self.status_line()) + "\n")
        self.total_tokens += self.s.last["tokens"]
        self.total_seconds += self.s.last["tokens"] / max(self.s.last["decode_tok_s"], 1e-9) if self.s.last["tokens"] else 0.0

    def command(self, line: str) -> bool:
        """Run a slash command. Returns False when the chat should end."""
        import mlx.core as mx
        name, _, arg = line[1:].strip().partition(" ")
        arg = arg.strip()
        e, s, c = self.e, self.s, self.c
        try:
            if name in ("quit", "exit", "q"):
                return False
            elif name in ("help", "h", "?"):
                self.p(HELP)
            elif name == "k":
                k = int(arg)
                if not 1 <= k <= MAX_K:
                    raise ValueError(f"k is between 1 and {MAX_K}")
                if k > 1 and e.router is None:
                    raise ValueError("this release has no router: only the seed alone (k = 1)")
                e.k = k
                e.routed_at, e.routed_on = -1, 0                           # the next reply asks the router again
                if k == 1 and e.members != ["seed"]:
                    e.set_members(["seed"], [0.0])
                self.p(c.dim(f"  {speed_note(k)}"))
            elif name == "reroute":
                if arg not in CADENCES:
                    raise ValueError("one of " + ", ".join(CADENCES))
                e.cadence = arg if arg in ("once", "turn") else int(arg)
                self.p(c.dim(f"  re-route: {arg}"))
            elif name == "route":
                if e.k <= 1 or e.router is None or e.pos == 0:
                    raise ValueError("nothing to route (k = 1, or no text yet)")
                e.reroute(force=True)
                self.show_events()
                self.p(c.dim(f"  bodies: {member_text(e.members, e.route_log[-1]['weights'])}"))
            elif name == "first":
                if arg not in ("256", "prompt"):
                    raise ValueError("256 (the seed alone until 256 tokens exist) or prompt (choose on the first message)")
                e.route_first = "prompt" if arg == "prompt" else "window"
                self.p(c.dim(f"  first choice of experts: {'on the first message' if arg == 'prompt' else 'once 256 tokens exist'} (from the next new chat)"))
            elif name in ("temp", "minp", "topk", "rep", "seed"):
                sm = e.sampler
                if name == "temp":
                    sm.temperature = max(0.0, float(arg))
                elif name == "minp":
                    sm.min_p = min(1.0, max(0.0, float(arg)))
                elif name == "topk":
                    sm.top_k = max(0, int(arg))
                elif name == "rep":
                    sm.repetition_penalty = max(1.0, float(arg))
                else:
                    sm.seed = int(arg)
                    e.key = mx.random.key(sm.seed)
                self.p(c.dim(f"  sampling: {sm.describe()}, seed {sm.seed}"))
            elif name == "max":
                s.max_new = max(1, int(arg))
                self.p(c.dim(f"  longest answer: {s.max_new} tokens"))
            elif name == "system":
                s.system = arg
                s.reset()
                self.p(c.dim("  new chat" + (f" with the system prompt: {arg}" if arg else ", no system prompt")))
            elif name in ("new", "reset", "clear"):
                s.reset()
                self.p(c.dim("  new chat"))
            elif name == "status":
                st = e.stats
                self.p(c.dim(f"  bodies {e.k}; in the mixture now: {member_text(e.members)}"))
                self.p(c.dim(f"  re-route {e.cadence}; weights {e.weights}; {e.sampler.describe()}"))
                self.p(c.dim(f"  this chat: {e.pos:,} tokens, {len(e.route_log)} router calls"))
                self.p(c.dim(f"  speed: {e.tokens_per_second():.0f} tok/s over {st['decode_tokens']:,} written tokens"))
                self.p(c.dim(f"  memory: MLX {mx.get_active_memory() / 1e6:,.0f} MB active, {mx.get_peak_memory() / 1e6:,.0f} MB peak; {len(e.get_body.bodies)} bodies loaded"))
                self.p(c.dim(f"  disk: {len(self.lib.cached())} of {len(self.lib.order)} experts downloaded, {self.lib.cached_bytes() / 1e9:.2f} GB in {self.lib.dir}"))
            elif name == "experts":
                have = self.lib.cached()
                self.p(c.dim(f"  {len(have)} of {len(self.lib.order)} experts on this disk: {', '.join(have) if have else 'none yet (they are downloaded when the router first picks them)'}"))
            elif name == "save":
                if not arg:
                    raise ValueError("/save FILE")
                Path(arg).expanduser().write_text("\n\n".join(f"{r.upper()}: {t}" for r, t in s.turns) + "\n")
                self.p(c.dim(f"  wrote {arg}"))
            else:
                self.p(c.warn(f"  unknown command /{name} (/help)"))
        except (ValueError, IndexError) as ex:
            self.p(c.warn(f"  /{name}: {ex}"))
        except Exception as ex:  # noqa: BLE001  a download or a file error: say it, keep the chat
            self.p(c.warn(f"  /{name} failed: {ex}"))
        return True

    def run(self, first: str = "") -> int:
        try:
            import readline  # noqa: F401  line editing and history for input()
        except ImportError:
            pass
        self.banner()
        pending = first
        while True:
            if pending:
                line, pending = pending, ""
                self.p(self.c.bold("> ") + line)
            else:
                try:
                    line = input(self.c.bold("> ") if self.c.on else "> ")
                    while line.endswith("\\"):
                        line = line[:-1] + "\n" + input("  ")
                except (EOFError, KeyboardInterrupt):
                    self.p()
                    break
            line = line.strip()
            if not line:
                continue
            if line.startswith("/"):
                if not self.command(line):
                    break
                continue
            try:
                self.reply(line)
            except Exception as ex:  # noqa: BLE001
                self.p(self.c.warn(f"\n  error: {ex}"))
        if self.total_tokens:
            self.p(self.c.dim(f"{self.total_tokens:,} tokens written at {self.total_tokens / max(self.total_seconds, 1e-9):.0f} tok/s."))
        return 0
