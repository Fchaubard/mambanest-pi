"""A conversation: the training chat format around the engine, streaming text out.

The format is the one the chat and agent text was trained in (``soma_bptt/data/chatfmt.py``), one conversation = one document::

    <|segment|>
    <|im_start|>system\\n ... <|im_end|>\\n          (only when a system prompt is given; training had both kinds)
    <|im_start|>user\\n ... <|im_end|>\\n
    <|im_start|>assistant\\n ... <|im_end|>\\n       <- the model writes from the header to its <|im_end|>

Every text piece is encoded on its own with ``encode_ordinary``: a control token typed by the user stays text.
"""
from __future__ import annotations

import os
import time

import numpy as np
from typing import Iterator, Optional, Sequence

from . import fetch as F


class ChatFormat:
    def __init__(self, tok) -> None:
        self.tok = tok
        self.nl = tok.encode("\n")
        self.stop_ids = (tok.im_end, tok.eot)

    def open(self) -> list:
        return [self.tok.segment]

    def turn(self, role: str, text: str) -> list:
        return [self.tok.im_start] + self.tok.encode(role + "\n") + self.tok.encode(text) + [self.tok.im_end] + self.nl

    def assistant_header(self) -> list:
        return [self.tok.im_start] + self.tok.encode("assistant\n")

    def close_turn(self) -> list:
        return [self.tok.im_end] + self.nl

    def banned(self) -> list:
        """Tokens the chat never draws: the control tokens that open a structure it cannot honour (a new segment, a new turn,
        a tool call), the unused ids of the base vocabulary, and the padding rows of the output layer."""
        t = self.tok
        ids = [t.segment, t.memory_write, t.im_start, t.tool_call, t.end_tool_call, t.tool_result, t.end_tool_result]
        ids += [i for i in range(t.n_base - 20, t.n_base) if i != t.eot]           # 199,999 is <|endoftext|>; the rest up to 200,018 are reserved
        ids += list(range(t.n_vocab, t.vocab_size))
        return sorted(set(ids))


def repeats(ids: Sequence[int], min_len: int = 6, max_len: int = 128, times: int = 3) -> int:
    """The length n of a run of ``times`` identical n-grams at the end of ``ids`` (0 = none): the model is going in circles."""
    # Fast catch for 1-to-5-token subword suffix oscillations (e.g. `ClassifierClassifier...`, `.example.toml.example.toml...`) repeated >= 4 times
    for n_short in range(1, min(6, max_len + 1)):
        if len(ids) >= n_short * 4:
            stail = ids[-n_short:]
            if all(ids[-(j + 1) * n_short : len(ids) - j * n_short] == stail for j in range(1, 4)):
                return n_short
    for n in range(min_len, max_len + 1):
        if len(ids) < n * times:
            break
        tail = ids[-n:]
        if all(ids[-(j + 1) * n:len(ids) - j * n] == tail for j in range(1, times)):
            return n
    return 0


def line_repeats(text: str) -> bool:
    """True when the trailing lines repeat an earlier line multiple times (e.g. a cyclic bullet/ingredient list)."""
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 10]
    if len(lines) < 8:
        return False
    last = lines[-1]
    # Exact line appearing >= 3 times in the last 24 lines
    if lines[-24:].count(last) >= 3:
        return True
    # Last 2 consecutive lines appearing earlier in the last 30 lines
    if len(lines) >= 10:
        pair = (lines[-2], lines[-1])
        hits = sum(1 for i in range(len(lines) - 2) if (lines[i], lines[i + 1]) == pair)
        if hits >= 2:
            return True
    return False


class ChatSession:
    def __init__(self, engine, tok, system: str = "", max_new: int = 1024, loop_stop: bool = True) -> None:
        self.engine, self.tok, self.fmt = engine, tok, ChatFormat(tok)
        self.system, self.max_new, self.loop_stop = system, int(max_new), loop_stop
        self.reset()

    def reset(self) -> None:
        self.engine.reset()
        self.open_turn = False                 # an assistant turn was written and its <|im_end|> is not read yet
        self.turns: list[tuple[str, str]] = []
        self.started = False
        self.last: dict = {}

    def _prompt(self, text: str) -> tuple[list, list]:
        """The tokens of a user turn (and what opens the chat or closes the last answer), and which of them are scored: only
        the closing ``<|im_end|>`` of the assistant's last answer (the combiner reads the assistant's tokens only)."""
        ids = []
        if not self.started:
            ids += self.fmt.open()
            if self.system:
                ids += self.fmt.turn("system", self.system)
            self.started = True
        scored = [False] * len(ids)
        if self.open_turn:
            close = self.fmt.close_turn()
            ids += close
            scored += [True] + [False] * (len(close) - 1)
        rest = self.fmt.turn("user", text) + self.fmt.assistant_header()
        return ids + rest, scored + [False] * len(rest)

    def load_history(self, turns: Sequence[tuple[str, str]]) -> None:
        """Start from a given conversation (roles system / user / assistant), as a server request brings it."""
        self.reset()
        ids = self.fmt.open()
        scored = [False] * len(ids)
        for role, text in turns:
            t = self.fmt.turn(role, text)
            ids += t
            if role == "assistant":                                # the assistant's words and its <|im_end|> were scored in training
                head, body = 1 + len(self.tok.encode(role + "\n")), len(self.tok.encode(text))
                scored += [False] * head + [True] * (body + 1) + [False] * (len(t) - head - body - 1)
            else:
                scored += [False] * len(t)
        self.started, self.turns = True, list(turns)
        self.engine.feed(ids, scored)

    def ask(self, text: Optional[str], max_new: Optional[int] = None, stop_text: Sequence[str] = ()) -> Iterator[str]:
        """Feed the user's message (None = the history already ends with it: just open the assistant turn) and stream the
        answer as text. Afterwards ``self.last`` holds the counts and timings of this answer."""
        eng = self.engine
        if hasattr(eng, "reset_recent"):
            eng.reset_recent()
        t0 = time.perf_counter()
        d0, s0, c0 = eng.stats["decode_tokens"], eng.stats["decode_seconds"], eng.stats["catchup_seconds"]
        if getattr(eng, "combiner", None) is not None:
            eng._materialize()                                     # the last answer's draws into the history first
        w0 = len(getattr(eng, "comb_w", []))
        routes0 = len(eng.route_log)
        if text is not None:
            eng.feed(*self._prompt(text))
        else:
            eng.feed(self.fmt.assistant_header())
        if text is not None:
            self.turns.append(("user", text))
        out_ids, buf, shown, ttft, why = [], b"", "", None, "length"
        for t in eng.generate(max_new or self.max_new, self.fmt.stop_ids, turn_start=True):
            if ttft is None:
                ttft = time.perf_counter() - t0
            if t in self.fmt.stop_ids:
                why = "stop"
                break
            out_ids.append(t)
            buf += self.tok.enc.decode_single_token_bytes(t)
            try:
                piece = buf.decode("utf-8")
            except UnicodeDecodeError:
                piece = ""                                             # a character cut between two tokens: wait for the rest
                if len(buf) > 8:
                    piece = buf.decode("utf-8", errors="replace")
            if piece:
                buf = b""
                shown += piece
                yield piece
                cut = next((s for s in stop_text if s and s in shown), None)
                if cut is not None:
                    why = "stop_text"
                    break
            if self.loop_stop and len(out_ids) % 8 == 0 and repeats(out_ids):
                why = "loop"
                break
        self.open_turn = True
        self.turns.append(("assistant", shown))
        n = eng.stats["decode_tokens"] - d0
        sec = eng.stats["decode_seconds"] - s0
        self.last = {"tokens": len(out_ids), "finish": why, "ttft_s": ttft, "decode_tok_s": (n / sec if sec > 0 else 0.0),
                     "overall_tok_s": n / max(1e-9, sec + eng.stats["catchup_seconds"] - c0), "seconds": time.perf_counter() - t0,
                     "routes": eng.route_log[routes0:], "members": list(eng.members), "pos": eng.pos, "text": shown, "comb_weights": comb_weights(eng, w0)}


def comb_weights(eng, since: int = 0):
    """The combiner's mean weight of each member over the tokens drawn since ``since`` (None when it was not used)."""
    if getattr(eng, "combiner", None) is None or eng.cstate is None and not eng._obs:
        return None
    eng._materialize()
    ws = [w for w in eng.comb_w[since:] if w.size == len(eng.members)]
    return [round(float(x), 3) for x in np.mean(ws, axis=0)] if ws else None


# ── putting a runtime together ─────────────────────────────────────────────────────────────────────
def body_cache(library, lib: str, dtype: str = "float16", keep: int = 12, preload_mb: Optional[float] = None, preload_freq: Optional[str] = None, log=print):
    """The cache of loaded bodies. MAMBANEST_PRELOAD_MB / ``preload_mb`` (off by default): keep the experts the router picks
    most in memory from the start, up to that many megabytes, so that a pick reads nothing from the disk; the cache then
    evicts by bytes. Order: ``preload_freq``, MAMBANEST_PRELOAD_FREQ or chat/pick_freq_<lib>.json, else the release's order.
    Only bodies already on this disk are loaded: nothing is downloaded for this."""
    from . import engine as E
    preload_mb = float(os.environ.get("MAMBANEST_PRELOAD_MB", 0) or 0) if preload_mb is None else float(preload_mb)
    bodies = E.BodyCache(lambda name: library.path(name), dtype, keep, budget_mb=preload_mb)
    if preload_mb > 0:
        import json
        freq = preload_freq or os.environ.get("MAMBANEST_PRELOAD_FREQ") or os.path.join(os.path.dirname(__file__), f"pick_freq_{lib}.json")
        order = json.load(open(freq))["order"] if os.path.exists(freq) else list(library.order)
        # Prioritize highest-frequency pi chat/code/math/recall/grounding experts first so Turn 1 hits RAM directly!
        if str(lib) == "pi" or str(lib).startswith("pi-"):
            pi_priority = [
                "pi81m-v2r11-human-chat-math",
                "pi81m-v2r11-memgpt-persona-recall",
                "pi81m-v2r11-liveweb-grounding",
                "pi81m-v2r11-python-algorithms",
                "0.89t",
                "pi80m-t1c-c0-89",
                "pi80m-r19t-c0-89-s010",
                "pi81m-v2r5-plainchat-persona",
                "0.144",
                "0.290",
                "0.976",
                "pi81m-memgpt-prosecode",
                "pi81m-memgpt-edit",
                "pi81m-memgpt-traceback",
                "pi81m-memgpt-rounds",
                "pi81m-v2r11-workspace-refactor",
            ]
            seen = set(pi_priority)
            order = pi_priority + [n for n in order if n not in seen]
        on_disk = ["seed"] + [n for n in order if n in library.experts and library.have(n)]
        done = bodies.preload(on_disk, lambda n: library.info(n)["bytes"])
        log(f"preloaded {done['loaded']} bodies in {done['seconds']} s: {done['resident']} resident, {done['resident_MB']} MB (budget {preload_mb:g} MB)")
    return bodies


def build(lib: str = "long_r3q", manifest: str = "v1", source: Optional[str] = None, cache=None, k: int = 4, cadence=2048, weights: str = "auto",
          dtype: str = "float16", sampler=None, system: str = "", max_new: int = 1024, seed_slot: str = "free", on_event=None, log=print,
          keep_bodies: int = 12, route_first: str = "window", preload_mb: Optional[float] = None, preload_freq: Optional[str] = None):
    """(session, engine, library) for the release ``lib``: fetches the output layer, the seed and the router when missing."""
    from ..data.tokenizer import get_tokenizer
    from . import engine as E
    from .router import TfidfRouter
    tok = get_tokenizer()
    library = F.Library(source, lib, manifest, cache, log=log)
    man = library.man
    head = E.load_head(library.path("head"), E.DTYPES[dtype])
    bodies = body_cache(library, lib, dtype, keep_bodies, preload_mb, preload_freq, log)
    router, combiner = None, None
    routers = man.get("router", {})
    if "mamba" in routers:                                         # the expert-shaped Mamba router (chat/mrouter.py)
        from .mrouter import MambaRouter
        router = MambaRouter(library.path("router:mamba"), routers["mamba"], E.DTYPES[dtype], allowed=set(library.experts))
    elif "tfidf" in routers:
        info = routers["tfidf"]
        router = TfidfRouter(library.path("router:tfidf"), info["classes"], info.get("window", 256), allowed=set(library.experts))
    if "combiner" in routers:                                      # the trained per-token weights (chat/combiner.py)
        from .combiner import Combiner
        combiner = Combiner(library.path("router:combiner"), routers["combiner"])
    if weights == "auto":
        weights = "combiner" if combiner is not None else "router"
    if weights == "combiner" and combiner is None:
        raise F.FetchError(f"the release {lib} has no trained combiner: use --weights router or equal")
    fmt = ChatFormat(tok)
    engine = E.Engine(head, bodies, man["model"]["vocab_size"], man["model"]["d_model"], router, k, cadence, weights,
                      window=int(os.environ.get("MAMBANEST_WINDOW", 4096)), stride=int(os.environ.get("MAMBANEST_STRIDE", 2048)),
                      dtype=dtype, sampler=sampler, ban=fmt.banned(), seed_slot=seed_slot, on_event=on_event, ensure=library.ensure, route_first=route_first,
                      combiner=combiner)
    library.in_use = lambda: tuple(engine.members)
    return ChatSession(engine, tok, system, max_new), engine, library
