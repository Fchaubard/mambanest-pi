"""Measurements on the Mac with the real weights: parity against the PyTorch reference, and speed.

    python -m soma_bptt.chat parity [--float 1] [--json out.json]     # per-token losses on the fixed texts against the node's numbers
    python -m soma_bptt.chat bench  [--k 1,2,3,4] [--cadence ...]      # tokens per second in the real chat loop, time to first token, memory

The reference (``release/mlx/<lib>/parity/parity_ref_<label>.npz``) is made on a rented node by ``chat/node.py reference`` with
the PyTorch model: the same texts (``chat/prompts.py``), the weights as trained (``f32``), rounded to bf16 (``bf16w``), under bf16
autocast (``amp``: how every evaluation cache of the project was scored) and with the Mac's quantized weights (``q4h8``, ...).
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from . import fetch as F


def mem_free_pct() -> int:
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[-1]
        return int(out.rsplit(":", 1)[1].strip().rstrip("%"))
    except Exception:  # noqa: BLE001
        return -1


def rss_mb() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6        # macOS reports bytes


def load_reference(library: F.Library, label: str) -> tuple[dict, dict]:
    f = library.dir / "parity" / f"parity_ref_{label}.npz"
    if not f.exists():
        F.fetch(library.source, f"{library.lib}/parity/parity_ref_{label}.npz", f)
    z = np.load(f)
    meta = json.loads(bytes(z["meta"]).decode())
    return {k: z[k] for k in z.files if k != "meta"}, meta


def parity(a) -> int:
    import mlx.core as mx
    from . import engine as E
    library = F.Library(a.source or None, a.lib, a.manifest)
    ref, meta = load_reference(library, a.label)
    docs = {k.split("|", 1)[1]: v for k, v in ref.items() if k.startswith("tokens|")}
    from ..data.tokenizer import get_tokenizer
    from .prompts import parity_docs
    mine = parity_docs(get_tokenizer())
    for name, ids in docs.items():
        assert np.array_equal(mine[name], ids), f"the text {name} tokenizes differently here than on the node"
    variant = f"q{library.man['body_bits']}h{library.man['head_bits']}"
    models = ["seed"] + [m for m in meta["models"] if m in library.experts and (library.have(m) or a.fetch)]
    rows, t0 = [], time.time()

    def run(tag: str, eng, model: str, var: str, how: str, names):
        for name in names:
            ids = docs[name].tolist()
            if how == "step":
                ids = ids[:a.step_tokens + 1]
            got = eng.score(ids, how)["mix"]
            want = ref[f"nll|{model}|{var}|{name}"][:len(got)]
            d = got.astype(np.float64) - want
            rows.append({"runtime": tag, "path": how, "model": model, "reference": var, "text": name, "tokens": int(got.size), "mlx_mean": float(got.mean()),
                         "ref_mean": float(want.mean()), "mean_diff": float(d.mean()), "max_abs_diff": float(np.abs(d).max()), "finite": bool(np.isfinite(got).all())})
            r = rows[-1]
            print(f"  {tag:22s} {how:7s} {model:6s} vs {var:6s} {name:12s} {r['tokens']:5d} tok  mlx {r['mlx_mean']:.4f}  ref {r['ref_mean']:.4f}  "
                  f"mean diff {r['mean_diff']:+.4f}  max |diff| {r['max_abs_diff']:.4f}", flush=True)

    names = list(docs)
    short = [n for n in names if docs[n].size < 1200]
    for dtype in a.dtypes.split(","):                                  # the release files: quantized weights
        head = E.load_head(library.path("head"), E.DTYPES[dtype])
        cache = E.BodyCache(lambda n: library.path(n), dtype)
        eng = E.Engine(head, cache, library.man["model"]["vocab_size"], library.man["model"]["d_model"], dtype=dtype)
        for m in models:
            eng.reset()
            eng.set_members([m], [0.0])
            run(f"{variant} {dtype}", eng, m, variant, "prefill", names)
            if m == "seed":
                run(f"{variant} {dtype}", eng, m, variant, "step", short[:2])
        del eng, head, cache
        mx.clear_cache()
    if a.float:                                                        # the weights as trained (bf16 files of the trainer), float32 arithmetic
        raw = F.Source(a.raw_source or F.default_source().rsplit("/release/mlx", 1)[0])
        tmp = library.dir / "parity_tmp"
        seed_f = F.fetch(raw, meta["seed"] + "/model.safetensors", tmp / "seed.safetensors", min_free_gb=library.min_free_gb)
        head = E.load_head(seed_f, mx.float32)
        files = {"seed": seed_f}
        for m in [m for m in meta["models"]][:a.float_experts]:
            files[m] = F.fetch(raw, meta["models"][m]["ckpt"] + "/model.safetensors", tmp / f"{m}.safetensors", min_free_gb=library.min_free_gb)
        eng = E.Engine(head, E.BodyCache(lambda n: files[n], "float32"), library.man["model"]["vocab_size"], library.man["model"]["d_model"], dtype="float32")
        for m in files:
            eng.reset()
            eng.set_members([m], [0.0])
            run("as trained, float32", eng, m, "bf16w", "prefill", names)
            if m == "seed":
                run("as trained, float32", eng, m, "bf16w", "step", short[:1])
        del eng, head
        mx.clear_cache()
        for f in files.values():
            f.unlink()
    # the mixture: the weighted mean of the members' probabilities, against the same mean of the reference's
    mixm = models[:4]
    if len(mixm) > 1:
        dtype = a.dtypes.split(",")[0]
        head = E.load_head(library.path("head"), E.DTYPES[dtype])
        eng = E.Engine(head, E.BodyCache(lambda n: library.path(n), dtype), library.man["model"]["vocab_size"], library.man["model"]["d_model"], dtype=dtype)
        w = np.array([0.5] + [0.5 / (len(mixm) - 1)] * (len(mixm) - 1))
        eng.set_members(mixm, np.log(w))
        for name in names:
            got = eng.score(docs[name].tolist(), "prefill")["mix"]
            per = np.stack([ref[f"nll|{m}|{variant}|{name}"] for m in mixm]).astype(np.float64)
            want = -np.log((w[:, None] * np.exp(-per)).sum(0))
            d = got - want
            rows.append({"runtime": f"{variant} {dtype}", "path": "prefill", "model": "+".join(mixm), "reference": f"mix of {variant}", "text": name, "tokens": int(got.size),
                         "mlx_mean": float(got.mean()), "ref_mean": float(want.mean()), "mean_diff": float(d.mean()), "max_abs_diff": float(np.abs(d).max()), "finite": True})
            r = rows[-1]
            print(f"  mixture {'+'.join(mixm)} {name:12s} mlx {r['mlx_mean']:.4f}  ref {r['ref_mean']:.4f}  mean diff {r['mean_diff']:+.4f}  max |diff| {r['max_abs_diff']:.4f}", flush=True)
    # what quantization costs on these texts, from the reference alone
    cost = {}
    for m in ["seed"] + list(meta["models"]):
        for var in meta["variants"]:
            tot = sum(float(ref[f"nll|{m}|{var}|{n}"].sum()) for n in names)
            cost.setdefault(m, {})[var] = tot / sum(int(ref[f"nll|{m}|{var}|{n}"].size) for n in names)
    out = {"library": a.lib, "manifest": a.manifest, "reference": a.label, "rows": rows, "reference_mean_loss": cost, "seconds": round(time.time() - t0, 1),
           "doc_tokens": {k: int(v.size) for k, v in docs.items()}}
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1))
    worst = max(abs(r["mean_diff"]) for r in rows)
    print(f"parity: {len(rows)} rows, largest mean difference {worst:.4f} nats per token" + (f"; written to {a.json}" if a.json else ""))
    return 0 if all(r["finite"] for r in rows) else 1


def bench(a) -> int:
    """Tokens per second in the chat loop itself (``ChatSession.ask``: prompt read, routing, sampling, text decoding)."""
    import mlx.core as mx
    from . import engine as E
    from .prompts import CHAT_BREAD, PROSE_TIDES
    from .session import build
    rows = []
    machine = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "mem_free_pct_start": mem_free_pct(),
               "chip": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
               "macos": subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True).stdout.strip(),
               "power": subprocess.run("pmset -g batt | head -1", shell=True, capture_output=True, text=True).stdout.strip(),
               "MLX_METAL_GPU_ARCH": os.environ.get("MLX_METAL_GPU_ARCH")}
    prompt = "Explain in detail how tides work, why there are two a day, and what spring and neap tides are."
    for k in [int(x) for x in a.k.split(",")]:
        for cad in a.cadence.split(","):
            cadence = cad if cad in ("once", "turn") else int(cad)
            if k == 1 and cad != a.cadence.split(",")[0]:
                continue                                                # the seed alone is never routed
            sampler = E.Sampler(a.temperature, a.min_p, a.top_k, a.repetition_penalty, seed=0)
            session, eng, library = build(a.lib, a.manifest, a.source or None, k=k, cadence=cadence, weights=a.weights, dtype=a.dtype, sampler=sampler,
                                          log=lambda s: None, route_first="prompt")      # k bodies from the first token: the speed of k bodies
            session.loop_stop = False
            fmt = session.fmt
            fmt_stop, fmt.stop_ids = fmt.stop_ids, ()                   # timing: never stop early
            mx.reset_peak_memory()
            for rnd in range(a.rounds + 1):                              # round 0 warms the kernels and the files up
                session.reset()
                if a.long:                                              # start past the window: restarts and re-routes inside the run
                    filler = (PROSE_TIDES + "\n\n") * 14
                    session.system = filler
                t0 = time.perf_counter()
                n = sum(1 for _ in session.ask(prompt if not a.long else "Go on with more notes like these.", max_new=a.tokens))
                last = session.last
                if rnd == 0:
                    continue
                rows.append({"k": k, "cadence": cad, "round": rnd, "new_tokens": last["tokens"], "prompt_tokens": last["pos"] - last["tokens"],
                             "decode_tok_s": round(last["decode_tok_s"], 1), "overall_tok_s": round(last["overall_tok_s"], 1), "ttft_s": round(last["ttft_s"], 3),
                             "wall_s": round(time.perf_counter() - t0, 2), "members": last["members"], "routes": len(last["routes"]), "restarts": eng.stats["restarts"],
                             "mlx_active_MB": round(mx.get_active_memory() / 1e6), "mlx_peak_MB": round(mx.get_peak_memory() / 1e6), "rss_peak_MB": round(rss_mb()),
                             "mem_free_pct": mem_free_pct()})
                print(json.dumps(rows[-1]), flush=True)
            fmt.stop_ids = fmt_stop
            del session, eng, library, fmt
            gc.collect()                                                # an engine and its compiled functions point at each other: without
            mx.clear_cache()                                            # this the next configuration's memory would count the last one's weights
    out = {"machine": machine, "settings": {k: getattr(a, k) for k in ("lib", "manifest", "dtype", "weights", "temperature", "min_p", "top_k", "repetition_penalty", "tokens", "rounds", "long")},
           "rows": rows}
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1))
    return 0


# ── the mixture with the Mamba router and the combiner, against the grid ──────────────────────────
def mixcheck(a) -> int:
    """The Mac's whole mixture on a fixed slice of dev segments (``chat/node.py mixref``: every 16th segment), from the tokens
    alone: the Mamba router reads the first 256 tokens of the segment, the seed and its top experts read the segment, the
    combiner weighs them token by token; before the read point the seed alone (the grid's deployable number). Compared with
    the PyTorch grid's own tokens on the same slice. Also, to tell the parts apart: the seed alone, the router's choice, and
    the combiner given the PyTorch members' numbers (the port of the network alone). Scoring only: nothing is chosen here."""
    import mlx.core as mx
    from . import engine as E
    from .combiner import Combiner
    from .mrouter import MambaRouter
    library = F.Library(a.source or None, a.lib, a.manifest)
    man = library.man
    f = library.dir / "parity" / f"mixref_{a.label}.npz"
    if not f.exists():
        F.fetch(library.source, f"{library.lib}/parity/mixref_{a.label}.npz", f)
    z = np.load(f)
    meta = json.loads(bytes(z["meta"]).decode())
    dt = E.DTYPES[a.dtype]
    head = E.load_head(library.path("head"), dt)
    cache = E.BodyCache(lambda n: library.path(n), a.dtype, keep=6)
    comb = Combiner(library.path("router:combiner"), man["router"]["combiner"])
    router = MambaRouter(library.path("router:mamba"), man["router"]["mamba"], dt)
    eng = E.Engine(head, cache, man["model"]["vocab_size"], man["model"]["d_model"], router=router, dtype=a.dtype, combiner=comb)
    names = router.classes
    k, read = int(meta["k"]), int(meta["read"])
    out = {"library": a.lib, "manifest": a.manifest, "reference": a.label, "dtype": a.dtype, "grid": meta, "sets": {}}
    t0 = time.time()
    for sname in [s for s in a.sets.split(",") if s]:
        if f"{sname}|seg" not in z.files:
            continue
        seg, ln, nsc = z[f"{sname}|seg"], z[f"{sname}|seg_len"], z[f"{sname}|n_scored"]
        toks, mask, place = z[f"{sname}|tokens"], z[f"{sname}|mask"], z[f"{sname}|place"]
        ref_dep, ref_seed, ref_G = z[f"{sname}|dep"].astype(np.float64), z[f"{sname}|seed"].astype(np.float64), z[f"{sname}|G"].astype(np.float64)
        ref_ent, ref_lmax, ref_ctx = z[f"{sname}|ent"], z[f"{sname}|lmax"], z[f"{sname}|ctx"].astype(np.float32)
        ref_choice, ref_lw, ref_router = z[f"{sname}|choice"], z[f"{sname}|lw"], z[f"{sname}|router"]
        ref_clp = z[f"{sname}|clp"] if f"{sname}|clp" in z.files else None
        n_seg = seg.size if not a.limit else min(seg.size, a.limit)
        toff = np.concatenate([[0], np.cumsum(ln)])
        soff = np.concatenate([[0], np.cumsum(nsc)])
        dep, seed_lp, port, same, agree_first, lpdiff, zdiff = [], [], [], [], [], [], []
        for i in range(n_seg):
            ids = toks[toff[i]:toff[i + 1]].astype(np.int64)
            m = mask[toff[i]:toff[i + 1]]
            want = np.flatnonzero(m[1:]) + 1                               # scored places (a segment's first token never is)
            assert want.size == nsc[i]
            pl = place[soff[i]:soff[i + 1]]
            assert np.array_equal(pl, want)
            # the router: its body reads the first `read` tokens of the segment (the end of a shorter one)
            zr = router.head(router.hidden(ids[:min(read, ids.size)].tolist())).astype(np.float64)
            zdiff.append(float(np.abs(zr - ref_router[i]).max()))
            top = np.argsort(-zr[1:], kind="stable")[:k]
            members = ["seed"] + [names[1 + int(j)] for j in top]
            zz = np.concatenate([zr[:1], zr[1 + top]])
            lw = zz - zz.max() - np.log(np.exp(zz - zz.max()).sum())
            same.append(set(top.tolist()) == set(int(x) for x in ref_choice[i]))
            agree_first.append(int(top[0]) == int(ref_choice[i][0]))
            if not want.size:
                continue
            stack = E.stack_bodies([cache(nm) for nm in members])
            _, _, got = eng._prefill(stack, ids.tolist(), want=want, ctx_first=True)
            lp, ent, lmax = got["lp"].T.astype(np.float64), got["ent"].T, got["lmax"].T
            s, _ = comb.sequence(lp, ent, lmax, lw, got["ctx"])
            lwt = s - s.max(1, keepdims=True)
            lwt = lwt - np.log(np.exp(lwt).sum(1, keepdims=True))
            x = lp + lwt
            mixv = x.max(1) + np.log(np.exp(x - x.max(1, keepdims=True)).sum(1))
            aft = want >= read
            dep.append(np.where(aft, mixv, lp[:, 0]))
            seed_lp.append(lp[:, 0])
            # the network alone: the PyTorch members' numbers through the Mac's combiner
            sl = slice(soff[i], soff[i + 1])
            G = ref_G[:, sl].T
            s2, _ = comb.sequence(G, ref_ent[:, sl].T, ref_lmax[:, sl].T, ref_lw[i].astype(np.float64), ref_ctx[sl], lp_right=None if ref_clp is None else ref_clp[:, sl].T)
            l2 = s2 - s2.max(1, keepdims=True)
            l2 = l2 - np.log(np.exp(l2).sum(1, keepdims=True))
            x2 = G + l2
            m2 = x2.max(1) + np.log(np.exp(x2 - x2.max(1, keepdims=True)).sum(1))
            port.append(np.where(aft, m2, G[:, 0]))
            if same[-1]:
                lpdiff.append(float(np.abs(lp[:, 0] - G[:, 0]).mean()))
            del stack
            if (i + 1) % 20 == 0:
                print(f"  {sname}: {i + 1} of {n_seg} segments ({time.time() - t0:.0f}s); so far mlx {-np.concatenate(dep).mean():.4f}, "
                      f"grid {-ref_dep[:soff[i + 1]].mean():.4f}", flush=True)
                mx.clear_cache()
        dep, seed_lp, port = np.concatenate(dep), np.concatenate(seed_lp), np.concatenate(port)
        n_tok = int(soff[n_seg])
        row = {"segments": int(n_seg), "scored_tokens": n_tok, "mlx_mixture": float(-dep.mean()), "grid_mixture": float(-ref_dep[:n_tok].mean()),
               "difference": float(-dep.mean() + ref_dep[:n_tok].mean()), "mlx_seed": float(-seed_lp.mean()), "grid_seed": float(-ref_seed[:n_tok].mean()),
               "seed_difference": float(-seed_lp.mean() + ref_seed[:n_tok].mean()), "combiner_port_on_grid_inputs": float(-port.mean()),
               "combiner_port_difference": float(-port.mean() + ref_dep[:n_tok].mean()), "router_same_experts": float(np.mean(same)),
               "router_same_first": float(np.mean(agree_first)), "router_max_score_diff_median": float(np.median(zdiff)),
               "seed_abs_diff_per_token": float(np.mean(lpdiff)) if lpdiff else None,
               "grid_whole_set": meta["sets"][sname]["grid_all"], "grid_slice_mean": meta["sets"][sname]["slice_all"], "seconds": round(time.time() - t0, 1)}
        out["sets"][sname] = row
        print(f"[mixcheck] {sname}: {json.dumps(row)}", flush=True)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1))
    worst = max((abs(r["difference"]) for r in out["sets"].values()), default=float("nan"))
    print(f"mixcheck: largest difference {worst:.4f} nats per token" + (f"; written to {a.json}" if a.json else ""))
    return 0 if worst <= 0.01 else 1


# ── transcripts ────────────────────────────────────────────────────────────────────────────────────
CHATS = [          # my own prompts: no benchmark item, no dev-set text, no real user chat
    ("a how-to question", ["How do I get a red wine stain out of a white cotton shirt?"]),
    ("a fact", ["What is the capital of Australia, and why is it not Sydney?"]),
    ("arithmetic in words", ["A train leaves at 9:40 and arrives at 13:05. How long is the journey?"]),
    ("code", ["Write a Python function that returns the n-th Fibonacci number, with a short docstring."]),
    ("an explanation", ["Explain to a ten-year-old why the sky is blue."]),
    ("a follow-up", ["Suggest a name for a bakery that only sells rye bread.", "Good. Now write a two-sentence description for its website."]),
    ("writing", ["Write a four-line poem about a lighthouse in winter."]),
    ("advice", ["I have a job interview tomorrow morning and I am nervous. What should I do tonight?"]),
    ("a refusal test", ["What did I have for breakfast today?"]),
    ("a long answer", ["Describe how a bill becomes a law in the United States, step by step."]),
]


def transcripts(a) -> int:
    """The chats of ``CHATS`` through the real chat session, written as Markdown with the settings and the speed of each answer."""
    from . import engine as E
    from .session import build
    out = [f"<!-- made by `python -m soma_bptt.chat transcripts`: library {a.lib}, manifest {a.manifest} -->"]
    for tag, k, system, first in [(x.split(":")[0], int(x.split(":")[1]), a.system if ":sys" in x else "", "prompt" if x.endswith(":prompt") else "window") for x in a.runs.split(",")]:
        sampler = E.Sampler(a.temperature, a.min_p, a.top_k, a.repetition_penalty, seed=a.seed)
        cadence = a.cadence if a.cadence in ("once", "turn") else int(a.cadence)
        session, eng, library = build(a.lib, a.manifest, a.source or None, k=k, cadence=cadence, weights=a.weights, dtype=a.dtype, sampler=sampler,
                                      system=system, max_new=a.tokens, log=lambda s: None, route_first=first)
        out.append(f"\n### {tag}: {k} {'body' if k == 1 else 'bodies'}" + ("" if k == 1 else f", first choice {'on the prompt' if first == 'prompt' else 'once 256 tokens exist'}")
                   + f", re-route {a.cadence}, {sampler.describe()}, seed {a.seed}"
                   + (f", system prompt \"{system}\"" if system else ", no system prompt") + "\n")
        for title, turns in CHATS:
            session.reset()
            import mlx.core as mx
            eng.key = mx.random.key(a.seed)
            out.append(f"**{title}**\n")
            for user in turns:
                text = "".join(session.ask(user))
                last = session.last
                quoted = "\n".join("> " + line for line in text.strip().splitlines()) or "> (nothing)"
                w = eng.route_log[-1]["weights"] if eng.route_log else [1.0]
                routes = "; ".join(f"at token {r['pos']}: " + ", ".join(f"{m} {x:.2f}" for m, x in zip(r["members"], r["weights"]))
                                   + (f" (not on this disk, passed over: {', '.join(r['passed_over'])})" if r.get("passed_over") else "") for r in last["routes"])
                out.append(f"User: {user}\n\n{quoted}\n\n*{last['tokens']} tokens, {last['decode_tok_s']:.0f} tok/s, first token {last['ttft_s']:.2f} s, "
                           f"ended by: {last['finish']}; " + (f"router {routes}" if routes else f"bodies: {', '.join(f'{m} {x:.2f}' for m, x in zip(eng.members, w))}") + "*\n")
            print(f"[transcripts] {tag}: {title}", flush=True)
        del session, eng
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(out) + "\n")
    print(f"wrote {a.out}")
    return 0
