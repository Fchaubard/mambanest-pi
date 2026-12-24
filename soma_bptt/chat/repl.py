"""The terminal chat. Standard library only (readline for line editing and history when it is there).

Type a message, read the answer as it is written. A line that starts with ``/`` is a command (``/help``). Ctrl-C stops an
answer; Ctrl-C or Ctrl-D on an empty line leaves. A line ending in ``\\`` continues on the next line.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

CADENCES = ("once", "turn", "8192", "4096", "2048", "1024", "512", "256")
# Tokens per second on the base M5. int6 (the release), 1 to 4 bodies: 2026-11-30, ON BATTERY (AC not measured), the fused step
# with the float16 state, the combiner (docs/agents/mlxspeed.md). 5 bodies and int4: the step of 2026-11-27 (docs/LOCAL_CHAT.md).
MEASURED = {6: {1: 366, 2: 279, 3: 239, 4: 208, 5: 164}, 4: {4: 208, 5: 188}}


def budget_k(body_bits: int) -> int:
    """The most bodies that hold 200 tokens per second on the base M5: 4 with int4 bodies and, since the fused step with the
    float16 state (2026-11-30), with the int6 bodies of the release (208 on battery); 3 with wider bodies."""
    return 4 if body_bits and body_bits <= 6 else 3


def speed_note(k: int, body_bits: int) -> str:
    tps = MEASURED.get(body_bits, {}).get(k)
    return f"measured on the base M5: {tps} tokens per second" if tps else "not measured at this setting"

HELP = """Commands
  /k N             bodies in the mixture: 4 = the seed and 3 experts (the default, 208 tokens a second on battery); 1 = the seed alone, 3 = 239; more is slower
  /seed_size X     pi T-shirt GRPO seed width: 80k, 400k, 800k, 4m, 8m, 40m, 80m, 400m, 800m (default), or 4b
  /reroute X       how often the router is asked again: once, turn (every reply), 8192, 4096, 2048, 1024, 512, 256 (tokens)
  /route           ask the router now                                    /first X   first choice: 256 (tokens) or prompt
  /weights X       combiner (the trained per-token weights, the default where the release has one), router (the router's scores) or equal
  /temp X          temperature (0 = always the most likely token)        /minp X    keep tokens at least X times as likely as the best
  /topk N          keep the N most likely tokens (0 = off)               /rep X     repetition penalty (1 = off)
  /seed N          the sampler's seed                                    /max N     longest answer, in tokens
  /system TEXT     set the system prompt and start a new chat (no text = none)
  /new             a new chat                                            /status    what is loaded and how fast it ran
  /experts         the experts on this disk                              /fetch all download every expert now
  /evict           delete the cached experts that are not in use         /save F    write this chat to the file F
  /help            this list                                             /quit      leave"""


class Style:
    def __init__(self, on: bool) -> None:
        self.on = on

    def __call__(self, code: str, s: str) -> str:
        return f"\033[{code}m{s}\033[0m" if self.on else s

    def dim(self, s): return self("2", s)
    def bold(self, s): return self("1", s)
    def accent(self, s): return self("38;5;173", s)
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
        self.bits = int(library.man.get("body_bits") or 0)
        self.budget = budget_k(self.bits)

    def p(self, s: str = "", end: str = "\n") -> None:
        self.out.write(s + end)
        self.out.flush()

    # ── what is shown ──────────────────────────────────────────────────────────────────────────────
    def banner(self) -> None:
        e, c = self.e, self.c
        man = self.lib.man
        self.p(c.accent("MambaNest") + c.dim(f"  local chat  ·  library {man['library']} ({len(man['experts'])} experts, int{man['body_bits']} bodies, int{man['head_bits']} output layer)"))
        self.p(c.dim(f"bodies {e.k} ({self.k_text()})  ·  re-route {e.cadence}  ·  {e.sampler.describe()}"))
        if e.k > 1:
            self.p(c.dim("the seed answers alone until 256 tokens exist, then the router chooses" if e.route_first == "window" else "the router chooses on the first message"))
        self.p(c.dim(f"weights from {self.lib.source.describe() if self.lib._source or not self.lib.have('seed') else 'the local cache'}; cache {self.lib.dir}"))
        self.p(c.dim("An 82M-weight base model per body: it writes fluent text and gets facts wrong. No tools. /help for the commands.\n"))

    def k_text(self) -> str:
        k = self.e.k
        if k == 1:
            return "the seed alone"
        if getattr(self.e, "seed_slot", "forced") == "forced":
            return f"the seed and the router's top {k - 1} of {len(self.lib.order)} experts" + ("" if k <= self.budget else f"; {speed_note(k, self.bits)}")
        return f"the router's top {k} of the seed and {len(self.lib.order)} experts" + ("" if k <= self.budget else ", under 200 tokens per second")

    def status_line(self) -> str:
        last, e = self.s.last, self.e
        w = e.route_log[-1]["weights"] if e.route_log and e.route_log[-1]["members"] == e.members else None
        cw = last.get("comb_weights")
        if cw and len(cw) == len(e.members):                       # the combiner's mean weights over this answer
            w = cw
        parts = [f"{last['decode_tok_s']:.0f} tok/s", f"{last['tokens']} tokens", f"first token {last['ttft_s']:.2f} s" if last.get("ttft_s") is not None else "no token",
                 f"bodies: {member_text(e.members, w)}"]
        if e.route_log:
            r = e.route_log[-1]
            parts.append(f"routed at token {r['pos']}" + (f" ({len(last['routes'])} this reply)" if len(last["routes"]) > 1 else ""))
        win = f"context {e.pos - e.win_start:,} of {e.window:,}" + (f", window from token {e.win_start:,}" if e.win_start else "")
        parts.append(win)
        if last["finish"] != "stop":
            parts.append({"length": "stopped at the length limit", "loop": "stopped: it was repeating itself", "stop_text": "stopped", "interrupt": "interrupted"}[last["finish"]])
        return " · ".join(parts)

    def show_events(self) -> None:
        for ev in self.events:
            if ev["event"] == "route" and ev.get("new"):
                self.p(self.c.dim(f"  [router at token {ev['pos']}, read {ev['read']}: {member_text(ev['members'], ev['weights'])}; "
                                  f"new {', '.join(ev['new'])}, caught up on {ev['caught_up_tokens']:,} tokens in {ev['seconds']:.2f} s]"))
        self.events.clear()

    # ── one reply ──────────────────────────────────────────────────────────────────────────────────
    def reply(self, text: str) -> None:
        c = self.c
        self.events.clear()
        wrote = False
        try:
            for piece in self.s.ask(text):
                if not wrote:
                    pre = [ev for ev in self.events if ev["event"] == "route" and ev.get("new")]
                    if pre:
                        self.show_events()
                    self.p(c.accent("● "), end="")
                    wrote = True
                    piece = piece.lstrip("\n")
                self.p(piece, end="")
        except KeyboardInterrupt:
            self.s.open_turn = True
            self.s.last = dict(self.s.last or {}, finish="interrupt", tokens=self.s.last.get("tokens", 0) if self.s.last else 0)
            self.p(c.dim("  [interrupted]"))
            return
        self.p()
        self.show_events()
        self.p(c.dim("  " + self.status_line()) + "\n")
        self.total_tokens += self.s.last["tokens"]
        self.total_seconds += self.s.last["tokens"] / max(self.s.last["decode_tok_s"], 1e-9) if self.s.last["tokens"] else 0.0

    # ── commands ───────────────────────────────────────────────────────────────────────────────────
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
                if not 1 <= k <= 16:
                    raise ValueError("k is between 1 and 16")
                if k > 1 and e.router is None:
                    raise ValueError("this release has no router: only the seed alone (k = 1)")
                e.k = k
                e.routed_at, e.routed_on = -1, 0                           # the next reply asks the router again
                if k == 1 and e.members != ["seed"]:
                    e.set_members(["seed"], [0.0])
                self.p(c.dim(f"  bodies: {k} ({self.k_text()})"))
                if k > self.budget:
                    self.p(c.warn(f"  warning: {k} bodies is past the budget of {self.budget} for 200 tokens per second ({speed_note(k, self.bits)})."))
            elif name in ("seed_size", "seed-size"):
                if not hasattr(e, "set_seed_size"):
                    raise ValueError("this library does not support live /seed_size switching")
                if not arg:
                    st_sz = e.seed_status() if hasattr(e, "seed_status") else {"seed_size": getattr(e, "seed_size", "80m")}
                    self.p(c.dim(f"  seed_size: {st_sz.get('seed_size')} ({st_sz.get('label', '')})"))
                else:
                    info = e.set_seed_size(arg)
                    self.p(c.dim(f"  seed_size: {info['seed_size']} ({info.get('label', '')}; seed_weight {info.get('seed_weight')})"))
            elif name == "reroute":
                if arg not in CADENCES:
                    raise ValueError("one of " + ", ".join(CADENCES))
                e.cadence = arg if arg in ("once", "turn") else int(arg)
                self.p(c.dim(f"  re-route: {arg}" + ("" if arg != "1024" else " (a re-route inside a window stride makes each new expert re-read up to 4,096 tokens)")))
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
            elif name == "weights":
                if arg not in ("router", "equal", "combiner"):
                    raise ValueError("combiner, router or equal")
                if arg == "combiner" and getattr(e, "combiner", None) is None:
                    raise ValueError("this release has no trained combiner")
                e.weights = arg
                e.routed_at, e.routed_on = -1, 0
                self.p(c.dim(f"  weights: {arg} (from the next reply)"))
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
                self.p(c.dim(f"  bodies {e.k} ({self.k_text()}); in the mixture now: {member_text(e.members)}"))
                self.p(c.dim(f"  re-route {e.cadence}; weights {e.weights}; {e.sampler.describe()}; activations {str(e.dt).split('.')[-1]}"))
                self.p(c.dim(f"  this chat: {e.pos:,} tokens, window from token {e.win_start:,}, {len(e.route_log)} router calls, {st['restarts']} window restarts"))
                self.p(c.dim(f"  speed: {e.tokens_per_second():.0f} tok/s over {st['decode_tokens']:,} decoded tokens; reading {st['prefill_tokens'] / max(st['prefill_seconds'], 1e-9):,.0f} body-tokens/s; "
                             f"catch-ups {st['catchup_seconds']:.1f} s in all"))
                self.p(c.dim(f"  memory: MLX {mx.get_active_memory() / 1e6:,.0f} MB active, {mx.get_peak_memory() / 1e6:,.0f} MB peak; {len(e.get_body.bodies)} bodies loaded"))
                self.p(c.dim(f"  disk: {len(self.lib.cached())} of {len(self.lib.order)} experts cached, {self.lib.cached_bytes() / 1e9:.2f} GB in {self.lib.dir}"))
            elif name == "experts":
                have = self.lib.cached()
                self.p(c.dim(f"  {len(have)} of {len(self.lib.order)} experts on this disk: {', '.join(have) if have else 'none yet (they are fetched when the router first picks them)'}"))
            elif name == "fetch":
                if arg != "all":
                    raise ValueError("/fetch all")
                fetch_all(self.lib, self.p)
            elif name == "evict":
                n = self.lib.evict(keep=tuple(e.members))
                self.p(c.dim(f"  freed {n / 1e6:.0f} MB"))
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

    # ── the loop ───────────────────────────────────────────────────────────────────────────────────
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


def fetch_all(library, p=print) -> None:
    """Every expert that fits: in the library's order (the biggest clusters first), never past the disk floor, nothing evicted."""
    from .fetch import free_gb
    t0 = time.time()
    todo = [v for v in library.order if not library.have(v)]
    need = sum(library.experts[v]["bytes"] for v in todo)
    room = (free_gb(library.dir) - library.min_free_gb) * 1e9
    if library.cache_gb:
        room = min(room, library.cache_gb * 1e9 - sum(library.experts[v]["bytes"] for v in library.cached()))
    p(f"  {len(todo)} experts to fetch, {need / 1e9:.2f} GB; room on this disk above the floor of {library.min_free_gb:g} GB free: {max(room, 0) / 1e9:.2f} GB")
    got = 0
    for i, v in enumerate(todo):
        if library.experts[v]["bytes"] > room:
            p(f"  stopped at {got} of {len(todo)}: no more room. The rest are fetched when the router picks them (the experts used longest ago make way).")
            break
        library.path(v, quiet=True)
        room -= library.experts[v]["bytes"]
        got += 1
        if got % 8 == 0 or i + 1 == len(todo):
            p(f"  {got} of {len(todo)} ({time.time() - t0:.0f} s)")
