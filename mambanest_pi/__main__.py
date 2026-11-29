"""MambaNest for pi: a small local language model with tool calling, on an Apple Silicon Mac.

  ./mambanest                      open pi on the local model, tools on (the first start downloads about 295 MB)
  ./mambanest --tools off          a chat in pi, no tools
  ./mambanest --k 1                the seed alone: faster (about 333 tokens per second against about 189 on a base M5)
  ./mambanest -- -p "a request"    pi's print mode: answer one request and leave (everything after -- goes to pi)
  ./mambanest chat                 a plain chat in this terminal, without pi and without tools
  ./mambanest serve                only the local OpenAI-compatible server (http://127.0.0.1:8080/v1)
  ./mambanest fetch [--all]        download the weights now (--all: every expert, about 7.6 GB more)
  ./mambanest clean                delete the downloaded experts (the seed, the output layer and the router stay)

Options (for the default command, chat and serve):
  --tools X          off, on, or a comma list of read, bash, edit, write, web. Default: on, or the tools entry of
                     mambanest.toml. With tools on the model runs commands and changes files in the folder you start in.
  --k N              bodies in the mixture, 1 to 4. Default 4: the seed and the 3 experts the router picks.
                     The seed is always one of them. 1 = the seed alone.
  --reroute X        how often the router is asked again: once, turn, 8192, 4096, 2048 (default), 1024 tokens
  --first-route X    when the experts are first chosen: 256 (once 256 tokens exist, the default) or prompt
  --temp X, --min-p X, --top-k N, --rep X, --seed N     sampling (default: the release's own: temperature 0.3, penalty 1.1)
  --max-tokens N     the longest answer (default 1024)
  --source X         where the weights come from: an https address or a folder (default: this project's GitHub release)

Only for the default command:
  --online           let pi use the network for itself (update check, its helper programs); off by default
  --no-install       when pi is missing, do not install it
  --global-install   when pi is missing, install it with npm -g, not into this repository's .pi-local folder
  --port N           the local server's port (default: a free one)

Environment:
  MAMBANEST_SOURCE   the same as --source               MAMBANEST_CACHE    where the weights are kept (~/.cache/mambanest-pi)
  MAMBANEST_OFFLINE  1 = download nothing               MAMBANEST_MIN_FREE_GB   disk that must stay free (default 2)
  MAMBANEST_PI       the pi program to use              MAMBANEST_PYTHON   the python3 the launcher makes .venv with
  MLX_METAL_GPU_ARCH the Metal kernel set of MLX (default applegpu_g16g, which works on every Apple Silicon Mac)
"""
from __future__ import annotations

import argparse
import os
import sys

from .runtime import DEFAULT_K, MAX_K

COMMANDS = ("pi", "chat", "serve", "fetch", "clean")


def _k(v: str) -> int:
    k = int(v)
    if not 1 <= k <= MAX_K:
        raise argparse.ArgumentTypeError(f"--k is between 1 and {MAX_K}")
    return k


def _run_args(p) -> None:
    p.add_argument("--source", default="", help="where the weights come from: an https address or a folder (default: MAMBANEST_SOURCE, else this project's GitHub release)")
    p.add_argument("--k", type=_k, default=DEFAULT_K, help="bodies in the mixture, 1 to 4; default 4 = the seed and the router's 3 experts; 1 = the seed alone")
    p.add_argument("--reroute", default="2048", choices=["once", "turn", "8192", "4096", "2048", "1024"], help="how often the router is asked again")
    p.add_argument("--weights", default="router", choices=["router", "equal"], help="how the bodies are weighted: by the router's scores (the default) or equally")
    p.add_argument("--first-route", dest="first_route", default="256", choices=["256", "prompt"],
                   help="the first choice of experts: once 256 tokens exist (the default; the seed alone before), or on the first message")
    p.add_argument("--temp", type=float, default=None, help="temperature (default: the release's, 0.3)")
    p.add_argument("--min-p", dest="min_p", type=float, default=None)
    p.add_argument("--top-k", dest="top_k", type=int, default=None)
    p.add_argument("--rep", type=float, default=None, help="repetition penalty, 1 = off (default: the release's, 1.1)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-tokens", dest="max_tokens", type=int, default=1024)
    p.add_argument("--tools", nargs="?", const="on", default="", help="off, on, or a comma list of read, bash, edit, write, web")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="mambanest", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, usage="./mambanest [command] [options] [-- pi's own arguments]")
    sub = ap.add_subparsers(dest="cmd", metavar="command")
    p = sub.add_parser("pi", help="open pi on the local model (the default command)")
    _run_args(p)
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--global-install", dest="global_install", action="store_true")
    p.add_argument("--no-install", dest="no_install", action="store_true")
    p.add_argument("--online", action="store_true")
    p = sub.add_parser("chat", help="a plain chat in this terminal, no pi, no tools")
    _run_args(p)
    p.add_argument("--system", default="")
    p.add_argument("--prompt", default="", help="a first message")
    p.add_argument("--once", action="store_true", help="answer --prompt and leave")
    p.add_argument("--no-color", dest="no_color", action="store_true")
    p = sub.add_parser("serve", help="only the local OpenAI-compatible server")
    _run_args(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--exit-with", dest="exit_with", type=int, default=0, help=argparse.SUPPRESS)
    p = sub.add_parser("fetch", help="download the weights now")
    p.add_argument("--source", default="")
    p.add_argument("--all", action="store_true", help="every expert too")
    p = sub.add_parser("clean", help="delete the downloaded experts")
    p.add_argument("--source", default="")
    return ap


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or (argv[0] not in COMMANDS and argv[0] not in ("-h", "--help", "help")):
        argv = ["pi"] + argv                                             # no command = pi
    if argv[0] == "help":
        argv = ["--help"]
    pi_extra: list = []
    if argv[0] == "pi" and "--" in argv:                                 # ./mambanest [our settings] -- [pi's own arguments]
        cut = argv.index("--")
        argv, pi_extra = argv[:cut], argv[cut + 1:]
    a, unknown = parser().parse_known_args(argv)
    if unknown:
        hint = f" pi's own arguments go after --, for example: ./mambanest -- {' '.join(unknown)}" if a.cmd == "pi" else ""
        print(f"mambanest: unknown argument {unknown[0]!r}.{hint} ./mambanest --help lists the options.", file=sys.stderr)
        return 2
    from . import fetch as F
    try:
        if a.cmd == "pi":
            from . import launch
            quiet = any(x in pi_extra for x in launch.PRINT_FLAGS)                   # pi's own output owns stdout there
            return launch.run(a, pi_extra, say=(lambda m: print(m, file=sys.stderr, flush=True)) if quiet else (lambda m: print(m, flush=True)))
        if a.cmd == "chat":
            from . import runtime, settings
            from .repl import Repl
            from .session import PiChat
            if a.tools not in ("", "off"):
                print("The plain chat runs no tools: they need pi (./mambanest). Going on without tools.", flush=True)
            engine, tok, lib, cfg = runtime.build(a, tools=False)
            session = PiChat(engine, tok, a.system, a.max_tokens, **runtime.session_kwargs(cfg))
            where = os.environ.get("MAMBANEST_CWD", "")
            if where and os.path.isdir(where):
                os.chdir(where)                                                      # /save writes where the user is
            repl = Repl(session, engine, lib, color=False if a.no_color else None)
            if a.once:
                repl.banner()
                repl.p("> " + a.prompt)
                repl.reply(a.prompt)
                return 0
            return repl.run(a.prompt)
        if a.cmd == "serve":
            from . import runtime, settings
            from .server import App, exit_with, serve
            from .session import PiSession
            lib = runtime.library(a)
            env_tools = os.environ.get("MAMBANEST_TOOLS")                            # set by the launcher: what was chosen for this run
            choice, _ = settings.tools_choice(env_tools if env_tools is not None and not a.tools else a.tools, runtime.release_tools(lib))
            tools = bool(choice["builtin"] or choice["web"])
            engine, tok, lib, cfg = runtime.build(a, tools=tools, lib=lib)
            app = App(PiSession(engine, tok, a.max_tokens, **runtime.session_kwargs(cfg)), engine, lib, tok=tok, tools=tools)
            app.say = lambda line: print(line, flush=True)
            try:
                srv = serve(app, a.host, a.port)
            except OSError as ex:
                print(f"mambanest: cannot listen on {a.host}:{a.port} ({ex.strerror or ex}). Choose another port with --port.", file=sys.stderr)
                return 2
            if a.exit_with:
                exit_with(a.exit_with, srv)
            print(f"MambaNest is listening on http://{a.host}:{a.port}/v1 (model id: mambanest; {engine.k} bodies, tools {'on' if tools else 'off'}). Ctrl-C stops it.", flush=True)
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                print()
            return 0
        if a.cmd == "fetch":
            lib = F.Library(a.source or None, out=sys.stderr)
            for what in lib.base():
                lib.path(what)
            if a.all:
                F.fetch_all(lib)
            print(f"{len(lib.cached())} of {len(lib.order)} experts downloaded; {lib.cached_bytes() / 1e9:.2f} GB in {lib.dir}")
            return 0
        if a.cmd == "clean":
            lib = F.Library(a.source or None)
            print(f"freed {lib.evict() / 1e6:.0f} MB in {lib.dir}")
            return 0
    except F.FetchError as ex:
        print(f"mambanest: {ex}", file=sys.stderr)
        return 2
    except ValueError as ex:
        print(f"mambanest: {ex}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
    parser().print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
