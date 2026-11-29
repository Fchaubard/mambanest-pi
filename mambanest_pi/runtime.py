"""Putting the runtime together from a release: the tokenizer, the output layer, the bodies, the router, the engine.

The release's manifest says how the model is run (its ``"pi"`` entry):

    {"tools": true, "tape": true, "window": 0, "sampler": {"temperature": 0.3, "repetition_penalty": 1.1}, "backoff": true}

``window`` 0 = the state is carried for the whole session. A sampler setting given on the command line wins over the manifest's.
"""
from __future__ import annotations

DEFAULT_K = 4          # the seed and the router's 3 experts; the seed is always one of the bodies
MAX_K = 4
SAMPLER_FALLBACK = {"temperature": 0.7, "min_p": 0.05, "top_k": 0, "repetition_penalty": 1.15}


def say(line: str) -> None:
    print(line, flush=True)                # flushed: the server's output is a log file that is read while it runs


def library(a, log=say, out=None):
    from . import fetch as F
    return F.Library(getattr(a, "source", "") or None, log=log, out=out)


def release_tools(lib):
    """The release's own default for the tools (true, false or a list)."""
    return lib.man.get("pi", {}).get("tools", False)


def build(a, tools: bool, log=say, lib=None):
    """(engine, tokenizer, library, the manifest's pi entry) for the parsed arguments ``a``. Downloads what is missing."""
    from . import engine as E
    from .router import TfidfRouter
    from .session import banned
    from .tokenizer import get_tokenizer
    tok = get_tokenizer()
    lib = lib or library(a, log)
    man = lib.man
    cfg = man.get("pi", {})
    dtype = "float16"
    head = E.load_head(lib.path("head"), E.DTYPES[dtype])
    bodies = E.BodyCache(lambda name: lib.path(name), dtype, 12)
    router = None
    if "tfidf" in man.get("router", {}):
        info = man["router"]["tfidf"]
        router = TfidfRouter(lib.path("router:tfidf"), info["classes"], info.get("window", 256), allowed=set(lib.experts))
    sm = {**SAMPLER_FALLBACK, **cfg.get("sampler", {})}
    given = {"temperature": getattr(a, "temp", None), "min_p": getattr(a, "min_p", None), "top_k": getattr(a, "top_k", None), "repetition_penalty": getattr(a, "rep", None)}
    sm.update({k: v for k, v in given.items() if v is not None})
    sampler = E.Sampler(float(sm["temperature"]), float(sm["min_p"]), int(sm["top_k"]), float(sm["repetition_penalty"]), int(getattr(a, "seed", 0) or 0))
    tape = bool(cfg.get("tape", True))
    window = int(cfg.get("window", 0)) or (1 << 40)
    k = int(a.k) if router is not None and lib.experts else 1
    cadence = a.reroute if a.reroute in ("once", "turn") else int(a.reroute)
    engine = E.Engine(head, bodies, man["model"]["vocab_size"], man["model"]["d_model"], router, k, cadence, a.weights, window=window, stride=int(cfg.get("stride", 2048)),
                      dtype=dtype, sampler=sampler, ban=banned(tok, tools, tape), seed_slot="forced", ensure=lib.ensure,
                      route_first="prompt" if a.first_route == "prompt" else "window")
    lib.in_use = lambda: tuple(engine.members)
    return engine, tok, lib, cfg


def session_kwargs(cfg: dict) -> dict:
    return {"tape": bool(cfg.get("tape", True)), "min_after": int(cfg.get("min_after", 0)), "backoff": bool(cfg.get("backoff", False))}
