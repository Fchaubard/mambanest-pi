"""MambaNest on this Mac.

    python -m soma_bptt.chat                    chat in the terminal (the default)
    python -m soma_bptt.chat serve              a local OpenAI-compatible server (http://127.0.0.1:8080/v1) for pi or any client
    python -m soma_bptt.chat pi                 pi as the screen: installs pi if needed, starts the server, opens pi on it, stops the server after
    python -m soma_bptt.chat fetch [--all]      download the weights now (the seed and the output layer; every expert with --all)
    python -m soma_bptt.chat clean              delete the cached experts
    python -m soma_bptt.chat parity             per-token losses against the PyTorch reference
    python -m soma_bptt.chat bench              tokens per second in the chat loop

Settings shared by chat and serve: --k (bodies: default 4 = the seed and the router's 3 experts, François's rule; 1 = the seed alone),
--reroute (once, turn, 8192, 4096, 2048, 1024), --first-route (256 | prompt), --temp, --min-p, --top-k, --rep, --seed,
--weights (router | equal), --system, --max-tokens. MAMBANEST_OFFLINE=1 downloads nothing.
Where the weights come from: --source or MAMBANEST_SOURCE (s3://bucket/prefix with the Wasabi keys in the environment,
https://..., or a folder). Where they are kept: MAMBANEST_CACHE (default ~/.cache/mambanest).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("MLX_METAL_GPU_ARCH", "applegpu_g16g")     # mlx 0.32 on an M5 with macOS 26.0 needs the M4 kernel set; harmless elsewhere

DEFAULT_LIB = os.environ.get("MAMBANEST_LIB", "long_r3q")       # the post-trained library with the Mamba router and the trained combiner
DEFAULT_MANIFEST = os.environ.get("MAMBANEST_MANIFEST", "")    # "" = v1, or for the pi library its current release (pi_harness/runtime/mac.py PI_MANIFEST)


def _common(p) -> None:
    p.add_argument("--lib", default=DEFAULT_LIB, help="the release to run: long_r3q (the default) = the post-trained library with the Mamba router and the trained "
                                                    "combiner; base64h = the library as trained with the small tf-idf router")
    p.add_argument("--manifest", default=DEFAULT_MANIFEST)
    p.add_argument("--source", default="", help="where the weights are fetched from (default: MAMBANEST_SOURCE, else the private Wasabi bucket)")
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"], help="activation precision")
    p.add_argument("--preload-mb", dest="preload_mb", type=float, default=None, help="keep the most often picked experts in memory from the start, up to this many "
                   "megabytes (60 MB each; 3000 = about 50 experts); default MAMBANEST_PRELOAD_MB, else off")


# François, 2026-11-27: "four bodies always please. and always the seed as one." The chat's default is the seed and the router's
# three experts, whatever the tokens per second of the release (208 with int6 bodies on the base M5 on battery, since 2026-11-30).
DEFAULT_K = 4


class ExplicitReroute(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace.reroute_explicit = True


def _run_args(p) -> None:
    _common(p)
    from pi_harness.runtime.device_k import ExplicitK
    p.set_defaults(k_explicit=False, reroute_explicit=False)
    p.add_argument("--k", type=int, action=ExplicitK, default=DEFAULT_K, help="total bodies; pi defaults to the largest measured K at >=200 tok/s for this device/bundle, "
                                                          "or existing K=4 until calibrated; explicit --k overrides the table")
    p.add_argument("--reroute_every", "--reroute-every", dest="reroute_every", type=int, default=None, help="pi: periodic routing in tokens; default from bundle, otherwise 2048; explicit 0 disables")
    p.add_argument("--reroute", action=ExplicitReroute, default="2048", choices=["once", "turn", "8192", "4096", "2048", "1024", "512", "256"], help="how often the router is asked again")
    p.add_argument("--weights", default="auto", choices=["auto", "combiner", "router", "equal"],
                   help="auto (the default) = the trained combiner where the release has one, else the router's scores; router; equal")
    p.add_argument("--first-route", dest="first_route", default="256", choices=["256", "prompt"],
                   help="the first choice of experts: once 256 tokens exist (the measured convention; the seed alone before), or on the first prompt, however short")
    p.add_argument("--seed-slot", dest="seed_slot", default="forced", choices=["forced", "free"],
                   help="forced (the default): the seed is always one of the bodies and the router chooses the others; free = the seed is one candidate (docs/ROUTER.md 6.18)")
    p.add_argument("--seed-size", "--seed_size", dest="seed_size", default=os.environ.get("MAMBANEST_SEED_SIZE", "800m"),
                   type=lambda s: {"": "800m", "default": "800m", "72k": "80k", "373k": "400k", "780k": "800k", "3.9m": "4m", "8.5m": "8m", "41m": "40m", "81m": "80m", "448m": "400m", "812m": "800m", "4.1b": "4b", "4.08b": "4b"}.get(str(s).strip().lower(), str(s).strip().lower()),
                   choices=["80k", "400k", "800k", "4m", "8m", "40m", "80m", "400m", "800m", "4b"],
                   help="pi: T-shirt GRPO seed width across all 10 sizes (default 800m; 80m = 1-head HiddenEngine; 80k..40m/400m/800m/4b = 2-head heterogeneous seed + 81M experts)")
    p.add_argument("--temp", type=float, default=0.7)
    p.add_argument("--min-p", dest="min_p", type=float, default=0.05)
    p.add_argument("--top-k", dest="top_k", type=int, default=0)
    p.add_argument("--rep", type=float, default=1.15, help="repetition penalty (1 = off)")
    p.add_argument("--seed", type=int, default=None, help="the sampler's seed. Not given: 0 for the research library (as before); for --lib pi every session starts from a "
                                                       "fresh random seed. Given: every session starts from it (a test that must repeat)")
    p.add_argument("--system", default="")
    p.add_argument("--max-tokens", dest="max_tokens", type=int, default=1024)


def _build(a, log=print):
    if a.lib == "pi" or a.lib.startswith("pi-"):                     # the pi harness's own library (pi_harness/, docs: pi_harness/docs/PI_HARNESS.md);
        from pi_harness.runtime import mac                           # never the default: the research library is
        return mac.build(a, log)
    from . import engine as E
    from . import fetch as F
    from .repl import budget_k, speed_note
    from .session import build
    bits = int(F.Library(a.source or None, a.lib, a.manifest, log=log).man.get("body_bits") or 0)
    if a.k > budget_k(bits):                                          # said, not stopped: four bodies are the rule even where they are under 200
        log(f"note: {a.k} bodies, {speed_note(a.k, bits)}; {budget_k(bits)} bodies hold 200 with this release.")
    sampler = E.Sampler(a.temp, a.min_p, a.top_k, a.rep, a.seed or 0)
    cadence = a.reroute if a.reroute in ("once", "turn") else int(a.reroute)
    return build(a.lib, a.manifest, a.source or None, k=a.k, cadence=cadence, weights=a.weights, dtype=a.dtype, sampler=sampler, system=a.system,
                 max_new=a.max_tokens, seed_slot=a.seed_slot, log=log, route_first="prompt" if a.first_route == "prompt" else "window",
                 preload_mb=getattr(a, "preload_mb", None))


def _default_pi_lib() -> str:
    from pathlib import Path
    w = Path(__file__).resolve().parents[2] / "weights"
    if (w / "pi-wholenest-v10").is_dir():
        return "pi-wholenest-v10"
    return "pi-memgpt-4096"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mambanest", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("chat", help="chat in the terminal"); _run_args(p)
    p.add_argument("--prompt", default="", help="a first message")
    p.add_argument("--once", action="store_true", help="answer --prompt and leave")
    p.add_argument("--no-color", dest="no_color", action="store_true")
    p = sub.add_parser("serve", help="OpenAI-compatible server"); _run_args(p)
    p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8080)
    p.add_argument("--exit-with", dest="exit_with", type=int, default=0, help="stop when this process is gone (set by ./mambanest pi)")
    p = sub.add_parser("pi", help="chat in pi (installs pi if needed, runs the server for as long as pi is open); pi's own arguments go after --"); _run_args(p)
    p.set_defaults(lib=os.environ.get("MAMBANEST_LIB", _default_pi_lib()))
    p.add_argument("--port", type=int, default=0, help="the server's port (default: a free one)")
    p.add_argument("--global-install", dest="global_install", action="store_true", help="when pi is missing, install it with npm -g, not into this repository")
    p.add_argument("--no-install", dest="no_install", action="store_true", help="when pi is missing, do not install it")
    p.add_argument("--tools", nargs="?", const="on", default="", help="with --lib pi: which of pi's tools the model gets: off, on, or a comma list of read, bash, edit, write, web "
                                                                      "(web = web_search and web_fetch). Default: the tools entry of mambanest.toml, else the library's own default. "
                                                                      "With tools on the model runs commands and changes files on this machine")
    p.add_argument("--online", action="store_true", help="let pi use the network for itself (update check, its fd and ripgrep helpers); off by default")
    p.add_argument("--save-entry", dest="save_entry", action="store_true",
                   help="only add the mambanest provider to pi's own models.json (merged, with a backup) and leave: for running pi by hand")
    p = sub.add_parser("fetch", help="download weights"); _common(p)
    p.add_argument("--all", action="store_true")
    p = sub.add_parser("clean", help="delete cached experts"); _common(p)
    p = sub.add_parser("parity", help="losses against the PyTorch reference"); _common(p)
    p.add_argument("--label", default="v1"); p.add_argument("--dtypes", default="float32,float16"); p.add_argument("--float", type=int, default=0)
    p.add_argument("--float_experts", type=int, default=1); p.add_argument("--raw_source", default=""); p.add_argument("--fetch", type=int, default=1)
    p.add_argument("--step_tokens", type=int, default=256); p.add_argument("--json", default="")
    p = sub.add_parser("mixcheck", help="the Mamba router and the combiner against the PyTorch grid on a slice of dev segments"); _common(p)
    p.add_argument("--label", default="v1"); p.add_argument("--sets", default="GENERAL-dev,TARGET-dev"); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--json", default="")
    p = sub.add_parser("bench", help="speed in the chat loop"); _common(p)
    p.add_argument("--k", default="1,2,3,4"); p.add_argument("--cadence", default="2048"); p.add_argument("--weights", default="auto")
    p.add_argument("--tokens", type=int, default=512); p.add_argument("--rounds", type=int, default=3); p.add_argument("--long", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.7); p.add_argument("--min_p", type=float, default=0.05); p.add_argument("--top_k", type=int, default=0)
    p.add_argument("--repetition_penalty", type=float, default=1.15); p.add_argument("--json", default="")
    p = sub.add_parser("transcripts", help="the fixed chats, written as Markdown"); _common(p)
    p.add_argument("--runs", default="default:3,seed:1", help="comma list of tag:k[:sys][:prompt]"); p.add_argument("--out", required=True)
    p.add_argument("--cadence", default="2048"); p.add_argument("--weights", default="auto"); p.add_argument("--tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.7); p.add_argument("--min_p", type=float, default=0.05); p.add_argument("--top_k", type=int, default=0)
    p.add_argument("--repetition_penalty", type=float, default=1.15); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--system", default="You are a helpful assistant.")
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        argv = ["chat"] + argv                                           # no subcommand = chat
    pi_extra: list = []
    if argv[0] == "pi" and "--" in argv:                                 # ./mambanest pi [our settings] -- [pi's own arguments]
        cut = argv.index("--")
        argv, pi_extra = argv[:cut], argv[cut + 1:]
    a = ap.parse_args(argv)
    if a.cmd == "pi" and not any(x == "--lib" or x.startswith("--lib=") for x in argv) and not os.environ.get("MAMBANEST_LIB"):
        a.lib = os.environ.get("MAMBANEST_PI_LIB", _default_pi_lib())
    if not getattr(a, "manifest", "v1"):
        a.manifest = "v1"
        if str(getattr(a, "lib", "")) == "pi" or str(getattr(a, "lib", "")).startswith("pi-"):
            from pi_harness.runtime.mac import default_manifest_for_lib
            a.manifest = default_manifest_for_lib(a.lib)
    from . import fetch as F
    try:
        if a.cmd == "chat":
            from .repl import Repl
            session, engine, library = _build(a)
            repl = Repl(session, engine, library, color=False if a.no_color else None)
            if a.once:
                repl.banner()
                repl.p("> " + a.prompt)
                repl.reply(a.prompt)
                return 0
            return repl.run(a.prompt)
        if a.cmd == "serve":
            from .server import App, serve
            session, engine, library = _build(a)
            if getattr(session, "is_pi", False):                         # the pi library: pi's tool calls and the tape (pi_harness/runtime/server.py)
                from pi_harness.runtime import mac, server as pi_server
                ap = mac.app(session, engine, library)
                if hasattr(engine, "warmup_for_chat") and os.environ.get("MAMBANEST_WARMUP", "1") != "0":
                    worker = getattr(ap, "_mlx_exec", None)
                    if worker is not None and hasattr(worker, "run"):
                        worker.run(engine.warmup_for_chat, log=lambda m: print(m, flush=True))
                    else:
                        engine.warmup_for_chat(log=lambda m: print(m, flush=True))
                srv = pi_server.serve(ap, a.host, a.port)
            else:
                ap = App(session, engine, library)
                if hasattr(engine, "warmup_for_chat") and os.environ.get("MAMBANEST_WARMUP", "1") != "0":
                    worker = getattr(ap, "_mlx_exec", None)
                    if worker is not None and hasattr(worker, "run"):
                        worker.run(engine.warmup_for_chat, log=lambda m: print(m, flush=True))
                    else:
                        engine.warmup_for_chat(log=lambda m: print(m, flush=True))
                srv = serve(ap, a.host, a.port)
            if a.exit_with:
                from .server import exit_with
                exit_with(a.exit_with, srv)
            print(f"MambaNest is listening on http://{a.host}:{a.port}/v1 (model id: mambanest; {a.k} bodies, re-route {a.reroute}). Ctrl-C stops it.", flush=True)
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                print()
            return 0
        if a.cmd == "pi":
            from . import pilaunch
            quiet = any(x in pi_extra for x in ("-p", "--print", "--mode"))          # pi's own output owns stdout there
            rc = pilaunch.run(a, pi_extra, say=(lambda m: print(m, file=sys.stderr, flush=True)) if quiet else (lambda m: print(m, flush=True)))
            if rc != -1:
                return rc
            from .repl import Repl                                                   # no pi and none to be had: the built-in chat
            session, engine, library = _build(a)
            return Repl(session, engine, library).run("")
        if a.cmd == "fetch":
            from .repl import fetch_all
            src = a.source or None
            man_name = a.manifest
            is_pi_lib = (a.lib == "pi" or str(a.lib).startswith("pi-"))
            if not src and is_pi_lib:
                from pi_harness.runtime import mac
                src = mac.source("", lib=a.lib)
                man_name = man_name or mac.default_manifest_for_lib(a.lib)
            lib = F.Library(src, a.lib, man_name)
            for what in ["head", "seed"] + [f"router:{r}" for r in lib.man.get("router", {})]:
                lib.path(what)
            if is_pi_lib:
                from pi_harness.runtime.seed_upgrade_mlx import TShirtSeedStore, default_tshirt_source
                tstore = TShirtSeedStore(default_tshirt_source(src or ""))
                tstore.load_gate_mlx()
                seed_list = ("80k", "400k", "800k", "4m", "8m", "40m", "80m", "400m", "800m") if a.all else ("800m", "40m")
                for sz in seed_list:
                    tstore.ensure_files(sz)
            if a.all:
                fetch_all(lib)
            print(f"{len(lib.cached())} of {len(lib.order)} experts cached; {lib.cached_bytes() / 1e9:.2f} GB in {lib.dir}")
            return 0
        if a.cmd == "clean":
            src = a.source or None
            man_name = a.manifest
            if not src and (a.lib == "pi" or str(a.lib).startswith("pi-")):
                from pi_harness.runtime import mac
                src = mac.source("")
                man_name = man_name or mac.default_manifest_for_lib(a.lib)
            lib = F.Library(src, a.lib, man_name)
            print(f"freed {lib.evict() / 1e6:.0f} MB in {lib.dir}")
            return 0
        if a.cmd == "parity":
            from .checks import parity
            return parity(a)
        if a.cmd == "bench":
            from .checks import bench
            return bench(a)
        if a.cmd == "mixcheck":
            from .checks import mixcheck
            return mixcheck(a)
        if a.cmd == "transcripts":
            from .checks import transcripts
            return transcripts(a)
    except F.FetchError as ex:
        print(f"mambanest: {ex}", file=sys.stderr)
        return 2
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
