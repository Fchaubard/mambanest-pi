"""The node side of the local chat (PyTorch, on a rented GPU node; never on the Mac).

    python -m soma_bptt.chat.node convert   --lib base64h [--bits 4] [--head_bits 8] [--limit N]   # quantized files for the Mac
    python -m soma_bptt.chat.node manifest  --lib base64h --name v1                                 # the list of what convert wrote
    python -m soma_bptt.chat.node reference --lib base64h --positions 0,1,2,9                       # per-token losses on the fixed texts
    python -m soma_bptt.chat.node quantcost --lib base64h --sets TARGET-dev,GENERAL-dev ...         # what quantization costs
    python -m soma_bptt.chat.node router    --lib base64h --k 4                                     # the tf-idf router of the SOMA recipe

Everything is written under ``release/mlx/<lib>/`` on Wasabi, new keys only: a key that exists is never written again.

``--lib`` names a library: ``base64h`` = the experts as trained (their 64-hour snapshots) and the seed as trained;
``long_r3q`` = the post-trained copies (``SOMA_LIB=long_r3q`` must be set in the environment, see ``grow/libvar.py``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import quant as Q

RELEASE = "release/mlx"
SMALL = ("conv_w", "conv_b", "dt_bias", "A_log", "D", "gnorm", "norm")


def _s3():
    from ..infra.s3ckpt import S3Checkpoints
    return S3Checkpoints(os.environ["SOMA_S3_BUCKET"], os.environ.get("SOMA_S3_PREFIX", "mambanest"))


def _exists(s3, rel: str) -> bool:
    return s3.key(rel) in s3.list_keys(rel)


def sha256(path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ── the library ────────────────────────────────────────────────────────────────────────────────────
def library(s3, lib: str, mark: int = 0) -> dict:
    """{"seed": (run, step), "experts": [(position, vertex, run, step)]} of a library name."""
    from ..grow import libvar
    from ..grow.mamba_router import experts_at
    want = {"base64h": "", "long_r3q": "long_r3q"}[lib]
    if libvar.NAME != want:
        raise SystemExit(f"--lib {lib} needs SOMA_LIB={want!r} in the environment (it is {libvar.NAME!r})")
    mark = mark or (64 if lib == "base64h" else 66)
    ex = []
    for pos, v, cache in experts_at(mark, s3):
        name, step = cache.split("@")
        ex.append((int(pos), v, "leaf_" + name, int(step)))
    return {"seed": (libvar.V["seed_run"], int(libvar.V["seed_step"])), "experts": ex, "mark": mark}


def expert_ckpt(run: str, step: int) -> str:
    """Where an expert's weights are on Wasabi: the trainer's snapshot of the 64-hour mark, or a post-trained copy's checkpoint."""
    return f"{run}/snaps/step_{step}" if "_long_" not in run else f"{run}/step_{step}"


def pull_ckpt(s3, rel_dir: str, to: Path, want=("state.json", "model.safetensors")) -> Path:
    to.mkdir(parents=True, exist_ok=True)
    for f in want:
        if not (to / f).exists():
            s3.download_file(f"{rel_dir}/{f}", to / f)
    return to


def load_sd(path: Path) -> dict:
    """A checkpoint folder's weights as float32 numpy: ``master.pt`` when it is there (the seed), else the bf16 ``model.safetensors``."""
    import torch
    if (path / "master.pt").exists():
        sd = torch.load(path / "master.pt", map_location="cpu")
    else:
        from safetensors.torch import load_file
        sd = load_file(str(path / "model.safetensors"))
    return {k: v.float().numpy() for k, v in sd.items()}


def body_arrays(sd: dict, bits: int, clip=()) -> dict:
    """One body in the Mac's layout: every per-block tensor stacked on a leading layer axis. The two projections are
    quantized (``bits`` 4 or 8) or kept as float16 (``bits`` 0); the small tensors stay float32."""
    L = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    st = lambda name: np.stack([sd[f"blocks.{i}.{name}"] for i in range(L)]).astype(np.float32)   # noqa: E731
    out = {}
    for name, key in (("in_proj", "mixer.in_proj.weight"), ("out_proj", "mixer.out_proj.weight")):
        w = st(key)
        if bits:
            out[f"{name}.wq"], out[f"{name}.scales"], out[f"{name}.biases"] = Q.quantize(w, bits, clip=clip)
        else:
            out[f"{name}.w"] = w.astype(np.float16)
    out["conv_w"] = st("mixer.conv1d.weight")[:, :, 0, :]                       # (L, conv_dim, d_conv)
    out["conv_b"] = st("mixer.conv1d.bias")
    out["dt_bias"], out["A_log"], out["D"] = st("mixer.dt_bias"), st("mixer.A_log"), st("mixer.D")
    out["gnorm"], out["norm"] = st("mixer.norm.weight"), st("norm1.weight")
    out["norm_f"] = sd["norm_f.weight"].astype(np.float32)
    return out


def head_arrays(embed: np.ndarray, bits: int, rows: int = 16384) -> dict:
    """The tied output layer, quantized in row chunks (the float32 table is 820 MB)."""
    parts = [Q.quantize(embed[i:i + rows], bits) for i in range(0, embed.shape[0], rows)]
    return {"head.wq": np.concatenate([p[0] for p in parts]), "head.scales": np.concatenate([p[1] for p in parts]),
            "head.biases": np.concatenate([p[2] for p in parts])}


def _put(s3, arrays: dict, rel: str, work: Path, info: dict) -> dict:
    """Write one safetensors file and its sidecar ``<rel>.json`` (bytes, sha256, what it was made from). Never overwrites."""
    from safetensors.numpy import save_file
    if _exists(s3, rel + ".json"):
        return s3.read_json(rel + ".json")
    f = work / rel.replace("/", "__")
    save_file(arrays, str(f))
    side = dict(info, file=rel.split("/", 3)[-1], bytes=f.stat().st_size, sha256=sha256(f), tensors={k: [str(v.dtype), list(v.shape)] for k, v in arrays.items()})
    if not _exists(s3, rel):
        s3.upload_file(f, rel)
    s3.write_json(rel + ".json", side)                                       # the sidecar last: its presence means the file is whole
    f.unlink()
    return side


def cmd_convert(a) -> int:
    s3, work = _s3(), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    lib = library(s3, a.lib, a.mark)
    base = f"{RELEASE}/{a.lib}"
    clip = tuple(float(x) for x in a.clip.split(",") if x)
    tag = f"int{a.bits}" if a.bits else "f16"
    tag += "c" if clip else ""
    seed_run, seed_step = lib["seed"]
    t0 = time.time()
    sdir = pull_ckpt(s3, f"{seed_run}/step_{seed_step}", work / "seed", ("state.json", "master.pt"))
    sd = load_sd(sdir)
    cfg = json.loads((sdir / "state.json").read_text())["model"]
    if not _exists(s3, f"{base}/config.json"):
        s3.write_json(f"{base}/config.json", {"model": cfg, "seed": f"{seed_run}/step_{seed_step}", "mark": lib["mark"], "library": a.lib})
    side = _put(s3, head_arrays(sd["embed.weight"], a.head_bits), f"{base}/head_int{a.head_bits}.safetensors", work,
                {"kind": "head", "bits": a.head_bits, "source": f"{seed_run}/step_{seed_step}/master.pt"})
    print(f"[convert] head int{a.head_bits}: {side['bytes'] / 1e6:.1f} MB", flush=True)
    side = _put(s3, body_arrays(sd, a.bits, clip), f"{base}/body/seed_{tag}.safetensors", work,
                {"kind": "body", "id": "seed", "bits": a.bits, "clip": list(clip), "source": f"{seed_run}/step_{seed_step}/master.pt"})
    print(f"[convert] seed {tag}: {side['bytes'] / 1e6:.1f} MB", flush=True)
    del sd

    def one(e):
        pos, v, run, step = e
        rel = f"{base}/body/{v.replace('.', '-')}_{tag}.safetensors"
        if _exists(s3, rel + ".json"):
            return pos, v, 0.0, "there"
        t = time.time()
        d = pull_ckpt(s3, expert_ckpt(run, step), work / f"e{pos}")
        side = _put(s3, body_arrays(load_sd(d), a.bits, clip), rel, work,
                    {"kind": "body", "id": v, "position": pos, "bits": a.bits, "clip": list(clip), "source": f"{expert_ckpt(run, step)}/model.safetensors"})
        for f in d.iterdir():
            f.unlink()
        return pos, v, time.time() - t, f"{side['bytes'] / 1e6:.1f} MB"
    todo = lib["experts"][:a.limit] if a.limit else lib["experts"]
    with ThreadPoolExecutor(max_workers=a.threads) as ex:
        for pos, v, sec, what in ex.map(one, todo):
            print(f"[convert] expert {pos:3d} {v}: {what} ({sec:.0f}s)", flush=True)
    print(f"[convert] {len(todo)} experts and the seed under {base}/ in {time.time() - t0:.0f}s", flush=True)
    return 0


def cmd_manifest(a) -> int:
    """``release/mlx/<lib>/manifest_<name>.json``: every file the Mac may fetch, with its size and checksum."""
    s3 = _s3()
    lib = library(s3, a.lib, a.mark)
    base = f"{RELEASE}/{a.lib}"
    rel = f"{base}/manifest_{a.name}.json"
    if _exists(s3, rel):
        raise SystemExit(f"{rel} exists: pick another --name (nothing is overwritten)")
    tag = f"int{a.bits}" if a.bits else "f16"
    tag += a.tag_suffix
    cfg = s3.read_json(f"{base}/config.json")
    side = lambda r: {k: v for k, v in (s3.read_json(f"{base}/{r}.json") or {}).items() if k != "tensors"}   # noqa: E731
    man = {"format": 1, "library": a.lib, "name": a.name, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "model": cfg["model"], "mark_hours": lib["mark"], "group": Q.GROUP, "body_bits": a.bits, "head_bits": a.head_bits,
           "head": side(f"head_int{a.head_bits}.safetensors"), "seed": side(f"body/seed_{tag}.safetensors"), "experts": [], "router": {}}
    missing = []
    for pos, v, run, step in lib["experts"]:
        sd_ = side(f"body/{v.replace('.', '-')}_{tag}.safetensors")
        if not sd_:
            missing.append(v)
            continue
        man["experts"].append(dict(sd_, position=pos, vertex=v))
    for r in a.routers.split(","):
        if r:
            sd_ = s3.read_json(f"{base}/router/{r}.json")
            if not sd_:
                raise SystemExit(f"router {r} is not under {base}/router/")
            man["router"][sd_.get("kind", r)] = sd_
    if missing and not a.allow_missing:
        raise SystemExit(f"{len(missing)} experts are not converted: {missing[:8]}")
    s3.write_json(rel, man)
    print(f"[manifest] {rel}: head, seed, {len(man['experts'])} experts, routers {list(man['router'])}; "
          f"{(man['head']['bytes'] + man['seed']['bytes'] + sum(e['bytes'] for e in man['experts'])) / 1e9:.2f} GB in all", flush=True)
    return 0


# ── PyTorch models with the Mac's weights ──────────────────────────────────────────────────────────
def torch_model(seed_dir: Path, expert_dir=None, device="cuda", body_bits=0, head_bits: int = 0, embed_q: bool = False, bf16w: bool = False, clip=()):
    """The PyTorch model of the seed or of one expert over the seed, with the weights the Mac would hold:
    ``body_bits`` / ``head_bits``: the projections and the output layer replaced by their quantized values;
    ``embed_q``: the input embedding read from the quantized output table too (one table on the Mac);
    ``bf16w``: every weight rounded to bf16 first (what ``model.safetensors`` holds)."""
    import torch
    from ..model.config import SomaConfig
    from ..model.soma import SomaLM
    st = json.loads((seed_dir / "state.json").read_text())
    cfg = SomaConfig.from_dict(st["model"])
    model = SomaLM(cfg)
    sd = {k: torch.from_numpy(v) for k, v in load_sd(seed_dir).items()}
    if bf16w:
        sd = {k: v.to(torch.bfloat16).float() for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    if expert_dir is not None:
        body = {k: torch.from_numpy(v) for k, v in load_sd(Path(expert_dir)).items()}
        _, unexpected = model.load_state_dict(body, strict=False)
        assert not unexpected, unexpected
    with torch.no_grad():
        bi, bo = (body_bits, body_bits) if isinstance(body_bits, int) else body_bits
        for blk in model.blocks:
            for lin, bits in ((blk.mixer.in_proj, bi), (blk.mixer.out_proj, bo)):
                if bits:
                    lin.weight.copy_(torch.from_numpy(Q.roundtrip(lin.weight.numpy(), bits, clip=clip)))
        if head_bits:
            W = model.embed.weight.numpy()
            Wq = torch.from_numpy(np.concatenate([Q.roundtrip(W[i:i + 16384], head_bits) for i in range(0, W.shape[0], 16384)]))
            if embed_q:
                model.embed.weight.copy_(Wq)
            else:
                model._head_q = Wq.to(device)
                model.head_weight = lambda: model._head_q          # the output layer only; the input rows stay exact
    return model.to(device).eval(), cfg


CLIP = (0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6)


def parse_variant(name: str) -> dict:
    """``f32`` (as trained, float32 arithmetic), ``bf16w`` (weights rounded to bf16), ``amp`` (bf16 autocast, how the caches
    were scored), or ``q<in><out>[c]h<head>[e]``: bits of the two projections of every block (one digit = both; 0 = as
    trained), ``c`` = the clipping search, bits of the output layer, ``e`` = the input embedding stays exact (else it is read
    from the quantized output table). ``+amp`` after any name = bf16 autocast."""
    import re
    base, _, suf = name.partition("+")
    v = {"in": 0, "out": 0, "head": 0, "embed_q": False, "bf16w": base == "bf16w", "amp": base == "amp" or suf == "amp", "clip": ()}
    if base in ("f32", "bf16w", "amp"):
        return v
    m = re.fullmatch(r"q(\d)(\d?)(c?)h(\d)(e?)", base)
    if not m:
        raise ValueError(f"unknown variant {name!r}")
    v["in"] = int(m.group(1))
    v["out"] = int(m.group(2)) if m.group(2) else v["in"]
    v["clip"] = CLIP if m.group(3) else ()
    v["head"] = int(m.group(4))
    v["embed_q"] = bool(v["head"]) and not m.group(5)
    return v


def variant_model(name: str, seed_dir, expert_dir, device):
    v = parse_variant(name)
    m, cfg = torch_model(seed_dir, expert_dir, device, (v["in"], v["out"]), v["head"], v["embed_q"], v["bf16w"], v["clip"])
    return m, cfg, v["amp"]


def nll_of(model, ids: np.ndarray, device, amp: bool) -> np.ndarray:
    """Per-token loss of one document from a cold state: element t is the loss of predicting token t + 1."""
    import torch
    x_cpu = np.ascontiguousarray(ids[None, :-1].astype(np.int64))
    x, y = torch.from_numpy(x_cpu).to(device), torch.from_numpy(ids[None, 1:].astype(np.int64)).to(device)
    with torch.no_grad():
        if amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                nll = model.per_token_nll(model(x, tokens_cpu=x_cpu).hidden, y)
        else:
            nll = model.per_token_nll(model(x, tokens_cpu=x_cpu).hidden, y)
    return nll[0].float().cpu().numpy()


def cmd_reference(a) -> int:
    """Per-token losses of the fixed texts (``chat/prompts.py``) for the seed and a few experts, in every variant."""
    import torch
    from ..data.tokenizer import get_tokenizer
    from .prompts import parity_docs
    s3, work = _s3(), Path(a.work)
    lib = library(s3, a.lib, a.mark)
    seed_run, seed_step = lib["seed"]
    sdir = pull_ckpt(s3, f"{seed_run}/step_{seed_step}", work / "seed", ("state.json", "master.pt"))
    docs = parity_docs(get_tokenizer())
    from safetensors.torch import load_file
    s3.download_file(f"{seed_run}/step_{seed_step}/model.safetensors", work / "seed_model.safetensors")
    bf = load_file(str(work / "seed_model.safetensors"))
    ms = torch.load(sdir / "master.pt", map_location="cpu")
    same = all(torch.equal(bf[k].float(), ms[k].to(torch.bfloat16).float()) for k in ms)
    print(f"[reference] the seed's model.safetensors is master.pt rounded to bf16: {same} ({len(ms)} tensors, {len(bf)} in the file)", flush=True)
    del bf, ms
    by_pos = {e[0]: e for e in lib["experts"]}
    models = [("seed", None)] + [(by_pos[int(p)][1], by_pos[int(p)]) for p in a.positions.split(",") if p]
    out = {f"tokens|{k}": v for k, v in docs.items()}
    meta = {"library": a.lib, "seed": f"{seed_run}/step_{seed_step}", "variants": a.variants.split(","), "models": {}, "mean": {}}
    for mid, e in models:
        edir = None
        if e is not None:
            edir = pull_ckpt(s3, expert_ckpt(e[2], e[3]), work / f"e{e[0]}")
            meta["models"][mid] = {"position": e[0], "ckpt": expert_ckpt(e[2], e[3])}
        for var in a.variants.split(","):
            model, cfg, amp = variant_model(var, sdir, edir, "cuda")
            for name, ids in docs.items():
                nll = nll_of(model, ids, "cuda", amp)
                out[f"nll|{mid}|{var}|{name}"] = nll.astype(np.float32)
                meta["mean"][f"{mid}|{var}|{name}"] = float(nll.mean())
            print(f"[reference] {mid} {var}: " + ", ".join(f"{n} {meta['mean'][f'{mid}|{var}|{n}']:.4f}" for n in docs), flush=True)
            del model
            torch.cuda.empty_cache()
    meta["doc_tokens"] = {k: int(v.size) for k, v in docs.items()}
    out["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    f = work / f"parity_ref_{a.label}.npz"
    np.savez_compressed(f, **out)
    rel = f"{RELEASE}/{a.lib}/parity/parity_ref_{a.label}.npz"
    if _exists(s3, rel):
        raise SystemExit(f"{rel} exists: pick another --label")
    s3.upload_file(f, rel)
    print(f"[reference] {rel} ({f.stat().st_size / 1e6:.2f} MB)", flush=True)
    return 0


def cmd_quantcost(a) -> int:
    """The loss of a model on the dev sets (scoring only) with the Mac's quantized weights, against the weights as trained."""
    import torch
    from ..grow import evalcache as ec
    from ..grow.library import cut_segments
    s3, work = _s3(), Path(a.work)
    lib = library(s3, a.lib, a.mark)
    seed_run, seed_step = lib["seed"]
    sdir = pull_ckpt(s3, f"{seed_run}/step_{seed_step}", work / "seed", ("state.json", "master.pt"))
    by_pos = {e[0]: e for e in lib["experts"]}
    models = [("seed", None)] if a.seed else []
    models += [(by_pos[int(p)][1], by_pos[int(p)]) for p in a.positions.split(",") if p]
    rel = f"{RELEASE}/{a.lib}/eval/quantcost_{a.label}.json"
    if _exists(s3, rel):
        raise SystemExit(f"{rel} exists: pick another --label")
    sets = {}
    for name in a.sets.split(","):
        d = work / "target" / name
        d.mkdir(parents=True, exist_ok=True)
        for f in ("docs.bin", "mask.bin", "doc_index.json"):
            if not (d / f).exists():
                s3.download_file(f"target/{name}/{f}", d / f)
        sets[name] = ec.load_target(d)
    rows = []
    for mid, e in models:
        edir = pull_ckpt(s3, expert_ckpt(e[2], e[3]), work / f"e{e[0]}") if e is not None else None
        for var in a.variants.split(","):
            model, cfg, amp = variant_model(var, sdir, edir, "cuda")
            for name, tgt in sets.items():
                st, ln, _ = cut_segments(tgt["tokens"], tgt["doc_start"], tgt["doc_len"], int(cfg.segment_token), int(cfg.route_every))
                if a.every > 1:                                        # a fixed subsample of the segments (every n-th)
                    st, ln = st[::a.every], ln[::a.every]
                t0 = time.time()
                logp = ec.score_segments(model, tgt["tokens"], st, ln, "cuda", a.batch_tokens, bf16=amp)
                scored = np.asarray(tgt["mask"]) != 0
                scored[st] = False
                inseg = np.zeros(logp.size, dtype=bool)
                inseg[ec.ranges_index(st, ln)] = True
                scored &= inseg
                row = {"model": mid, "variant": var, "set": name, "loss": float(-logp[scored].astype(np.float64).mean()), "scored": int(scored.sum()),
                       "segments": int(st.size), "every": a.every, "seconds": round(time.time() - t0, 1)}
                rows.append(row)
                print(f"[quantcost] {json.dumps(row)}", flush=True)
            del model
            torch.cuda.empty_cache()
    s3.write_json(rel, {"library": a.lib, "rows": rows, "variants": {k: parse_variant(k) for k in a.variants.split(",")}})
    print(f"[quantcost] {rel}", flush=True)
    return 0


def roundtrip_torch(w, bits: int, group: int = Q.GROUP):
    """``quant.roundtrip`` on a torch tensor (any device): the same rule, the same rounding of the scales to float16."""
    import torch
    if not bits:
        return w
    n_bins = (1 << bits) - 1
    g = w.float().reshape(*w.shape[:-1], w.shape[-1] // group, group)
    wmin, wmax = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    mask = wmin.abs() > wmax.abs()
    scales = ((wmax - wmin) / n_bins).clamp_min(1e-7)
    scales = torch.where(mask, scales, -scales)
    edge = torch.where(mask, wmin, wmax)
    q0 = torch.round(edge / scales)
    scales = torch.where(q0 != 0, edge / torch.where(q0 != 0, q0, torch.ones_like(q0)), scales)
    biases = torch.where(q0 == 0, torch.zeros_like(edge), edge)
    scales, biases = scales.half().float(), biases.half().float()
    scales = torch.where(scales == 0, torch.full_like(scales, 1e-7), scales)
    q = torch.round((g - biases) / scales).clamp(0, n_bins)
    return (q * scales + biases).reshape(w.shape)


def cmd_mixcost(a) -> int:
    """What the chat's own mixture loses to quantization, on a fixed subsample of the dev sets (scoring only): the tf-idf
    router of the release reads the first 256 tokens of every segment, the ``kmax`` highest scores among the seed and the
    experts are the members (the SOMA rule), and the mixture is scored from the first token (the law's convention) with every
    member's weights as trained and in each quantized form. One model stays on the GPU; its weights are swapped."""
    import torch
    from ..grow import evalcache as ec
    from ..grow.library import cut_segments
    from .router import TfidfRouter
    s3, work = _s3(), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    lib = library(s3, a.lib, a.mark)
    rel = f"{RELEASE}/{a.lib}/eval/mixcost_{a.label}.json"
    if _exists(s3, rel):
        raise SystemExit(f"{rel} exists: pick another --label")
    seed_run, seed_step = lib["seed"]
    sdir = pull_ckpt(s3, f"{seed_run}/step_{seed_step}", work / "seed", ("state.json", "master.pt"))
    rside = s3.read_json(f"{RELEASE}/{a.lib}/router/{a.router}.json")
    s3.download_file(f"{RELEASE}/{a.lib}/router/{a.router}.npz", work / f"{a.router}.npz")
    router = TfidfRouter(work / f"{a.router}.npz", rside["classes"], rside["window"])
    by_v = {e[1]: e for e in lib["experts"]}
    variants = a.variants.split(",")
    vs = {v: parse_variant(v) for v in variants}
    dev = "cuda"
    model, cfg = torch_model(sdir, None, dev)
    seed_body = {k: v.clone() for k, v in model.state_dict().items() if k != "embed.weight"}
    W = model.embed.weight.data.clone()
    head_q = {}
    for v in vs.values():
        if v["head"] and v["head"] not in head_q:
            head_q[v["head"]] = torch.cat([roundtrip_torch(W[i:i + 16384], v["head"]) for i in range(0, W.shape[0], 16384)])
    # the segments and the router's choice
    sets, need = {}, {"seed": []}
    for name in a.sets.split(","):
        d = work / "target" / name
        d.mkdir(parents=True, exist_ok=True)
        for f in ("docs.bin", "mask.bin", "doc_index.json"):
            if not (d / f).exists():
                s3.download_file(f"target/{name}/{f}", d / f)
        tgt = ec.load_target(d)
        st, ln, _ = cut_segments(tgt["tokens"], tgt["doc_start"], tgt["doc_len"], int(cfg.segment_token), int(cfg.route_every))
        st, ln = st[::a.every], ln[::a.every]
        keep = ln >= 2
        st, ln = st[keep], ln[keep]
        members, scores = [], []
        for i in range(st.size):
            names, z = router.scores(np.asarray(tgt["tokens"][int(st[i]):int(st[i]) + min(int(ln[i]), a.route_read or router.window)]))
            top = np.argsort(-z, kind="stable")[:a.kmax]
            members.append([names[j] for j in top])
            scores.append(z[top].astype(np.float64))
            for m in set(members[-1]) | {"seed"}:
                need.setdefault(m, []).append((name, i))
        sets[name] = {"tgt": tgt, "st": st, "ln": ln, "members": members, "scores": scores, "lp": {}}
        print(f"[mixcost] {name}: {st.size} segments, {int(ln.sum()):,} tokens; the seed is among the top {a.kmax} on {np.mean(['seed' in m for m in members]):.3f}", flush=True)
    order = ["seed"] + sorted((m for m in need if m != "seed"), key=lambda v: by_v[v][0])
    print(f"[mixcost] {len(order) - 1} experts are chosen somewhere", flush=True)
    t0 = time.time()
    for n_done, m in enumerate(order):
        if m == "seed":
            model.load_state_dict(seed_body, strict=False)
        else:
            e = by_v[m]
            edir = pull_ckpt(s3, expert_ckpt(e[2], e[3]), work / f"e{e[0]}")
            from safetensors.torch import load_file
            body = {k: v.float() for k, v in load_file(str(edir / "model.safetensors")).items()}
            _, unexpected = model.load_state_dict(body, strict=False)
            assert not unexpected, unexpected
            for f in edir.iterdir():
                f.unlink()
        floats = [(blk.mixer.in_proj.weight.data.clone(), blk.mixer.out_proj.weight.data.clone()) for blk in model.blocks]
        for var in variants:
            v = vs[var]
            with torch.no_grad():
                for blk, (wi, wo) in zip(model.blocks, floats):
                    blk.mixer.in_proj.weight.copy_(roundtrip_torch(wi, v["in"]))
                    blk.mixer.out_proj.weight.copy_(roundtrip_torch(wo, v["out"]))
                model.embed.weight.copy_(head_q[v["head"]] if v["head"] else W)
            for name, S in sets.items():
                idx = np.asarray(sorted(i for nm, i in need[m] if nm == name), dtype=np.int64)
                if not idx.size:
                    continue
                logp = ec.score_segments(model, S["tgt"]["tokens"], S["st"][idx], S["ln"][idx], dev, a.batch_tokens, bf16=v["amp"])
                for i in idx:
                    S["lp"][(var, m, int(i))] = logp[int(S["st"][i]):int(S["st"][i]) + int(S["ln"][i])].copy()
        with torch.no_grad():
            for blk, (wi, wo) in zip(model.blocks, floats):
                blk.mixer.in_proj.weight.copy_(wi)
                blk.mixer.out_proj.weight.copy_(wo)
        if n_done % 16 == 0:
            print(f"[mixcost] {n_done + 1} of {len(order)} models ({time.time() - t0:.0f}s)", flush=True)
    rows = []
    for name, S in sets.items():
        mask = np.asarray(S["tgt"]["mask"])
        combos = [(v, v, v) for v in variants] + [(f"seed {x.split(':')[0]}, experts {x.split(':')[1]}", x.split(":")[0], x.split(":")[1]) for x in a.hybrids.split(",") if x]
        for var, v_seed, v_exp in combos:                              # a hybrid: the seed in one precision, the experts in another
            tot = {}
            n_scored = 0
            for i in range(S["st"].size):
                a0, n = int(S["st"][i]), int(S["ln"][i])
                sc = mask[a0:a0 + n] != 0
                sc[0] = False
                n_scored += int(sc.sum())
                lps = np.stack([S["lp"][(v_seed if m == "seed" else v_exp, m, i)].astype(np.float64) for m in S["members"][i]])       # (kmax, n)
                tot["seed"] = tot.get("seed", 0.0) - float(S["lp"][(v_seed, "seed", i)].astype(np.float64)[sc].sum())
                for k in range(1, a.kmax + 1):
                    for wname, z in (("router", S["scores"][i][:k]), ("equal", np.zeros(k))):
                        lw = z - z.max()
                        lw = lw - np.log(np.exp(lw).sum())
                        x = lps[:k] + lw[:, None]
                        mx_ = x.max(0)
                        mix = mx_ + np.log(np.exp(x - mx_).sum(0))
                        tot[f"top{k}_{wname}"] = tot.get(f"top{k}_{wname}", 0.0) - float(mix[sc].sum())
            row = {"set": name, "variant": var, "segments": int(S["st"].size), "scored": n_scored, **{k: v / max(n_scored, 1) for k, v in tot.items()}}
            rows.append(row)
            print(f"[mixcost] {json.dumps(row)}", flush=True)
    s3.write_json(rel, {"library": a.lib, "router": a.router, "every": a.every, "kmax": a.kmax, "convention": "law (the mixture from the first token)", "route_read": a.route_read or router.window,
                        "variants": {k: {kk: vv for kk, vv in v.items() if kk != "clip"} for k, v in vs.items()}, "rows": rows, "seconds": round(time.time() - t0, 1)})
    print(f"[mixcost] {rel}", flush=True)
    return 0


def cmd_router(a) -> int:
    """The small tf-idf router of the law, trained by the law's recipe with the SOMA member rule (the ``k`` highest scores among
    the seed and the experts together), kept as arrays the Mac reads without PyTorch: ``release/mlx/<lib>/router/<name>.npz``."""
    import torch
    from ..grow import libvar
    from ..grow.rung1_law import load_set, mixture_loss, topk_logw, train_router
    s3, work = _s3(), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    lib = library(s3, a.lib, a.mark)
    name = f"tfidf_{a.rule}_k{a.k}"
    rel = f"{RELEASE}/{a.lib}/router/{name}"
    if _exists(s3, rel + ".json"):
        raise SystemExit(f"{rel}.json exists")
    experts = [(v, f"{run[len('leaf_'):]}@{step}") for _, v, run, step in lib["experts"]]
    ip = work / "idf.pt"
    if not ip.exists():
        s3.download_file("grow/lib0/idf.pt", ip)
    obj = torch.load(ip, map_location="cpu")
    idf = obj["idf"] if isinstance(obj, dict) else obj

    def data(nm: str) -> dict:
        cd = work / "evalcache" / nm
        cd.mkdir(parents=True, exist_ok=True)

        def pull(c: str):
            if not (cd / f"{c}.npy").exists():
                try:
                    s3.download_file(f"evalcache/{nm}/{c}.npy", cd / f"{c}.npy")
                except Exception:  # noqa: BLE001
                    (cd / f"{c}.npy").unlink(missing_ok=True)
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(pull, [c for _, c in experts]))
        d = load_set(nm, experts, work, s3, "ctree7", idf, True, log=lambda s: print(s, flush=True))
        if d is None:
            raise SystemExit(f"{nm} is not scored for every expert")
        return d
    parts = [data(n) for n in a.train.split(",")]
    offs, base = [np.zeros(1, np.int64)], 0
    for p in parts:
        offs.append(p["off"][1:] + base)
        base += int(p["off"][-1])
    train = {"lp": np.concatenate([p["lp"] for p in parts], axis=1), "off": np.concatenate(offs), "X": np.concatenate([p["X"] for p in parts])}
    del parts
    dev = "cuda"
    net = train_router(torch.as_tensor(train["X"], device=dev), torch.as_tensor(train["lp"], device=dev), train["off"], a.k,
                       log=lambda s: print(s, flush=True), rule=a.rule)
    del train
    torch.cuda.empty_cache()
    res = {}
    for nm in a.eval.split(","):
        e = data(nm)
        lp = torch.as_tensor(e["lp"], device=dev)
        with torch.no_grad():
            z = net(torch.as_tensor(e["X"], device=dev))
        S = z.shape[0]
        seed_only = torch.full_like(z, float("-inf"))
        seed_only[:, 0] = 0.0
        row = {"seed": mixture_loss(lp, seed_only, e["off"])}
        for k in (1, 2, 3, 4, 5, 6, 8):
            row[f"top{k}_router_weights"] = mixture_loss(lp, topk_logw(z, k, rule=a.rule), e["off"])
            row[f"top{k}_equal"] = mixture_loss(lp, topk_logw(z, k, equal=True, rule=a.rule), e["off"])
        top = z.topk(a.k, dim=1).indices
        row["seed_chosen"] = float((top == 0).any(1).float().mean())
        row["segments"] = int(S)
        res[nm] = row
        print(f"[router] {nm}: {json.dumps(row)}", flush=True)
        del lp, e
        torch.cuda.empty_cache()
    sd = {k: v.detach().float().cpu().numpy() for k, v in net.state_dict().items()}
    f = work / f"{name}.npz"
    np.savez(f, idf=idf.float().numpy().astype(np.float32), w1=sd["0.weight"].astype(np.float16), b1=sd["0.bias"].astype(np.float32),
             w2=sd["2.weight"].astype(np.float32), b2=sd["2.bias"].astype(np.float32))
    side = {"kind": "tfidf", "file": f"router/{name}.npz", "bytes": f.stat().st_size, "sha256": sha256(f), "rule": a.rule, "k": a.k, "window": 256,
            "n_buckets": int(idf.numel()), "hidden": int(sd["0.bias"].shape[0]), "classes": ["seed"] + [v for v, _ in experts], "train": a.train,
            "dev_loss": res, "library": a.lib, "seed_cache": libvar.SEED_CACHE}
    s3.upload_file(f, rel + ".npz")
    s3.write_json(rel + ".json", side)
    print(f"[router] {rel}.npz ({side['bytes'] / 1e6:.1f} MB)", flush=True)
    return 0


# ── the Mamba router and the trained combiner, for the Mac ─────────────────────────────────────────
def _vertices(lib: dict) -> list:
    return [v for _, v, _, _ in sorted(lib["experts"], key=lambda e: e[0])]


def cmd_mrouter(a) -> int:
    """The Mamba router of ``grow.mamba_router`` (an expert-shaped body and a linear head at the read point) in the Mac's
    layout: ``release/mlx/<lib>/router/mamba_<name>_n<N>_int<bits>.safetensors``. The body is laid out like an expert's;
    ``head.w`` / ``head.b`` are the head of library size N only (the seed, then the first N experts in position order)."""
    import torch
    from ..grow.mamba_router import nested_slices
    s3, work = _s3(), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    lib = library(s3, a.lib, a.mark)
    base = f"{RELEASE}/{a.lib}"
    meta = s3.read_json(f"router/{a.name}/train.json")
    verts = _vertices(lib)
    assert [str(v) for v in meta["vertices"]] == verts, "the router's classes are not the library's experts in position order"
    assert meta["classes"] == "seed+experts"
    f = work / f"{a.name}.pt"
    if not f.exists():
        s3.download_file(f"router/{a.name}/router.pt", f)
    ck = torch.load(f, map_location="cpu")
    sd = {k: v.float().numpy() for k, v in ck["body"].items()}
    W, b = ck["head"]["weight"].float().numpy(), ck["head"]["bias"].float().numpy()
    nested = [int(x) for x in meta.get("nested") or []]
    N = a.n or (max(nested) if nested else len(verts))
    if nested:
        lo, hi = next((lo, hi) for n, lo, hi in nested_slices(nested) if n == N)
    else:
        lo, hi = 0, 1 + N
    arrays = body_arrays(sd, a.bits)
    arrays["head.w"], arrays["head.b"] = np.ascontiguousarray(W[lo:hi]).astype(np.float32), np.ascontiguousarray(b[lo:hi]).astype(np.float32)
    n_body = int(sum(v.size for k, v in sd.items()))
    rel = f"{base}/router/mamba_{a.name}_n{N}_int{a.bits}.safetensors"
    side = _put(s3, arrays, rel, work, {"kind": "mamba", "name": a.name, "bits": a.bits, "n": N, "read": a.read, "reads": meta["reads"], "nested": nested,
                                        "classes": ["seed"] + verts[:N], "body_weights": n_body, "head_weights": int(W[lo:hi].size + b[lo:hi].size),
                                        "head_weights_all_sizes": int(W.size + b.size), "source": f"router/{a.name}/router.pt", "library": a.lib})
    print(f"[mrouter] {rel}: {side['bytes'] / 1e6:.1f} MB; body {n_body / 1e6:.2f}M weights, head of N = {N} ({hi - lo} classes)", flush=True)
    return 0


def combiner_arrays(st: dict, mu, sd, mean, comp, scale) -> tuple[dict, dict]:
    """A combiner's ``state()`` (``grow.combiner2``), its feature statistics and the PCA of the context -> (the arrays of the
    Mac's file, the sidecar fields ``chat/combiner.py`` reads)."""
    from ..grow import combiner2 as c2
    from ..grow.combiner import RATES
    f = lambda x: np.asarray(x.float().numpy() if hasattr(x, "float") else x, dtype=np.float64)   # noqa: E731
    arrays = {f"net.{k}": f(v).astype(np.float32) for k, v in st["state"].items()}
    arrays.update({"stats.mu": f(mu).astype(np.float32), "stats.sd": f(sd).astype(np.float32), "pca.mean": f(mean).astype(np.float32),
                   "pca.P": np.ascontiguousarray((f(comp) / f(scale)[:, None]).T).astype(np.float32)})
    info = {"kind": "combiner", "spec": st["spec"], "net": st["kind"], "hidden": int(st["hidden"]), "cols": [int(c) for c in st["cols"]],
            "context": int(st.get("context") or 0), "rates": list(RATES), "clip_adv": c2.CLIP_ADV, "clip_last": c2.CLIP_LAST, "right_tol": 2e-3,
            "feature_clip": 30.0, "pca_clip": 8.0, "weights": int(sum(int(np.asarray(v.shape).prod()) for v in st["state"].values()))}
    return arrays, info


def cmd_combiner(a) -> int:
    """One trained combiner of a grid cell (``grow.combiner2``) and the seed's PCA context (``grow.hid_cache``) as arrays the Mac
    reads without PyTorch: ``release/mlx/<lib>/router/combiner_<grid>_n<N>_<net><hidden>.safetensors``."""
    import torch
    from ..grow import libvar
    from ..grow import combiner2 as c2
    from ..grow.combiner import RATES
    s3, work = _s3(), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    lib = library(s3, a.lib, a.mark)
    base = f"{RELEASE}/{a.lib}"
    f = work / f"combiner_{a.grid}_m{lib['mark']}_n{a.n}.pt"
    if not f.exists():
        s3.download_file(f"router/grid/{a.grid}/combiner_m{lib['mark']}_n{a.n}.pt", f)
    nets = torch.load(f, map_location="cpu", weights_only=False)["router"]
    st = nets["models"][a.spec]
    mu, sd = (t.float().numpy() for t in nets["stats"])
    cell = s3.read_json(f"router/grid/{a.grid}/m{lib['mark']}_n{a.n}.json") or {}
    hid_name = cell.get("hid") or libvar.V["hid"]
    hf = work / f"{hid_name}.npz"
    if not hf.exists():
        s3.download_file(f"hid/{hid_name}.npz", hf)
    with np.load(hf) as z:
        mean, comp, scale = z["mean"], z["components"], z["scale"]
    arrays, info = combiner_arrays(st, mu, sd, mean, comp, scale)
    rel = f"{base}/router/combiner_{a.grid}_n{a.n}_{st['kind']}{st['hidden']}.safetensors"
    rows = {s: {w: {k: r[k] for k in ("all", "after", "index") if k in r} for w, r in row["weights"].items() if w in ("seed", a.spec)} for s, row in (cell.get("sets") or {}).items()}
    side = _put(s3, arrays, rel, work, dict(info, hid=hid_name, grid=a.grid, n=a.n, k=cell.get("k"), read=cell.get("read"), router=cell.get("router"),
                                            held_out=(cell.get("held_out_all") or {}).get(a.spec), grid_dev=rows, library=a.lib,
                                            source=f"router/grid/{a.grid}/combiner_m{lib['mark']}_n{a.n}.pt"))
    print(f"[combiner] {rel}: {side['bytes'] / 1e6:.2f} MB, {a.spec}, {side['weights']:,} weights; grid dev: {json.dumps(rows)}", flush=True)
    return 0


def cmd_mixref(a) -> int:
    """The PyTorch reference for the Mac's mixture: the deployable number of one grid cell (``grow.router_grid``: the seed
    before the read point, then the seed and the router's top k mixed by the stored combiner), recomputed from the caches
    with the stored router scores and combiner, checked against the cell's own number, and kept token by token for a fixed
    slice of the segments (every ``--every``-th): ``release/mlx/<lib>/parity/mixref_<label>.npz``. Scoring only."""
    import torch
    from ..grow import combiner2 as c2
    from ..grow import router_grid as RG
    from ..grow.combiner import choose
    from ..grow.rung1_law import load_set
    s3, work = _s3(), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    lib = library(s3, a.lib, a.mark)
    mark = lib["mark"]
    rel = f"{RELEASE}/{a.lib}/parity/mixref_{a.label}.npz"
    if _exists(s3, rel):
        raise SystemExit(f"{rel} exists: pick another --label")
    cell = s3.read_json(f"router/grid/{a.grid}/m{mark}_n{a.n}.json")
    meta = s3.read_json(f"router/{cell['router']}/train.json")
    experts = list(zip(meta["vertices"], meta["caches"]))
    k, read = int(cell["k"]), int(cell["read"])
    dev = "cuda"
    f = work / f"combiner_{a.grid}_m{mark}_n{a.n}.pt"
    if not f.exists():
        s3.download_file(f"router/grid/{a.grid}/combiner_m{mark}_n{a.n}.pt", f)
    nets = torch.load(f, map_location="cpu", weights_only=False)["router"]
    stt = tuple(t.to(dev) for t in nets["stats"])
    cmb = c2.Combiner.from_state(nets["models"][a.spec], int(stt[0].numel()), dev)
    out, info = {}, {"grid": a.grid, "n": a.n, "k": k, "read": read, "spec": a.spec, "router": cell["router"], "every": a.every, "sets": {}}
    for name in a.sets.split(","):
        cd = work / "evalcache" / name
        cd.mkdir(parents=True, exist_ok=True)

        def pull(c: str, cd=cd, name=name):
            if not (cd / f"{c}.npy").exists():
                try:
                    s3.download_file(f"evalcache/{name}/{c}.npy", cd / f"{c}.npy")
                except Exception:  # noqa: BLE001
                    (cd / f"{c}.npy").unlink(missing_ok=True)
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(pull, [c for _, c in experts]))
        d = load_set(name, experts, work, s3, "ctree7", None, False, log=lambda s: print(s, flush=True))
        d["place"] = d["pos"] - np.repeat(d["seg_start"], np.diff(d["off"]))
        lf = work / f"logits_{cell['router']}_{name}.npz"
        if not lf.exists():
            s3.download_file(f"router/{cell['router']}/logits_{name}.npz", lf)
        with np.load(lf) as z:
            reads = [int(x) for x in z["reads"]]
            lg = (z[f"logits_n{a.n}"] if f"logits_n{a.n}" in z.files else z["logits"][..., :1 + a.n])[:, reads.index(read)].astype(np.float32)
            assert np.array_equal(z["seg_start"], d["seg_start"])
        choice, lw = choose(lg[:, None, :], 0, k, True)

        def hid(nm, dd, name=name):
            hf = work / "hid" / name / f"{cell['hid']}.npy"
            if not hf.exists():
                hf.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(f"hid/{name}/{cell['hid']}.npy", hf)
            return np.load(hf, mmap_mode="r")[dd["pos"]]
        conf_cache = {}

        def conf(nm, dd, ch):
            conf_cache["c"] = RG.gather_conf(nm, dd, ch, meta["caches"], work, s3)
            return conf_cache["c"]
        res = RG.run_cell({}, {name: d}, lambda nm, dd: (choice, lw), read, dev, (), 0, conf, lambda s: print(s, flush=True), hid, keep_tokens=True,
                          applied={a.spec: (cmb, stt)})
        row = res["sets"][name]["weights"]
        dep, seed_dep = res["tokens"][name][a.spec], res["tokens"][name]["seed"]
        grid_all = cell["sets"][name]["weights"][a.spec]["all"]
        off, n = d["off"], np.diff(d["off"])
        S = n.size
        sl = np.arange(0, S, a.every)
        sl = sl[d["seg_len"][sl] >= 2]
        tok = np.memmap(Path(d["dir"]) / "docs.bin", dtype=np.uint32, mode="r")
        mask = np.fromfile(Path(d["dir"]) / "mask.bin", dtype=np.uint8)
        sc = np.concatenate([np.arange(off[s], off[s + 1]) for s in sl])
        G = RG.gather_lp(d["lp"], choice, off)
        cf = conf_cache["c"]
        H = hid(name, d)
        tl = np.concatenate([np.arange(d["seg_start"][s], d["seg_start"][s] + d["seg_len"][s]) for s in sl])
        out.update({f"{name}|seg": sl.astype(np.int64), f"{name}|seg_start": d["seg_start"][sl], f"{name}|seg_len": d["seg_len"][sl],
                    f"{name}|tokens": np.asarray(tok[tl], dtype=np.uint32), f"{name}|mask": mask[tl], f"{name}|n_scored": n[sl].astype(np.int64),
                    f"{name}|place": d["place"][sc].astype(np.int32), f"{name}|dep": dep[sc].astype(np.float32), f"{name}|seed": seed_dep[sc].astype(np.float32),
                    f"{name}|G": G[:, sc].astype(np.float32), f"{name}|ent": cf["ent"][:, sc].astype(np.float32), f"{name}|clp": cf["lp"][:, sc].astype(np.float32), f"{name}|lmax": cf["lmax"][:, sc].astype(np.float32),
                    f"{name}|ctx": np.asarray(H[sc], dtype=np.float16), f"{name}|choice": choice[sl].astype(np.int32), f"{name}|lw": lw[sl].astype(np.float32),
                    f"{name}|router": lg[sl].astype(np.float32)})
        info["sets"][name] = {"recomputed_all": row[a.spec]["all"], "grid_all": grid_all, "recomputed_minus_grid": row[a.spec]["all"] - grid_all,
                              "seed_all": row["seed"]["all"], "segments": int(S), "slice_segments": int(sl.size), "slice_scored": int(sc.size),
                              "slice_all": float(-dep[sc].astype(np.float64).mean()), "slice_seed": float(-seed_dep[sc].astype(np.float64).mean()),
                              "slice_after": float(-dep[sc][d["place"][sc] >= read].astype(np.float64).mean())}
        print(f"[mixref] {name}: {json.dumps(info['sets'][name])}", flush=True)
        del d, res, G, cf, H
    out["meta"] = np.frombuffer(json.dumps(info).encode(), dtype=np.uint8)
    f = work / f"mixref_{a.label}.npz"
    np.savez_compressed(f, **out)
    s3.upload_file(f, rel)
    s3.write_json(rel.replace(".npz", ".json"), info)
    print(f"[mixref] {rel} ({f.stat().st_size / 1e6:.1f} MB)", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--lib", default="base64h")
        p.add_argument("--mark", type=int, default=0)
        p.add_argument("--work", default="/workspace/chat")
    p = sub.add_parser("convert"); common(p)
    p.add_argument("--bits", type=int, default=4); p.add_argument("--head_bits", type=int, default=8)
    p.add_argument("--clip", default="", help="comma list of range factors tried per group (empty = MLX's min/max rule)")
    p.add_argument("--limit", type=int, default=0); p.add_argument("--threads", type=int, default=6)
    p = sub.add_parser("manifest"); common(p)
    p.add_argument("--name", required=True); p.add_argument("--bits", type=int, default=4); p.add_argument("--head_bits", type=int, default=8)
    p.add_argument("--tag_suffix", default=""); p.add_argument("--routers", default="tfidf_free_k4"); p.add_argument("--allow_missing", type=int, default=0)
    p = sub.add_parser("reference"); common(p)
    p.add_argument("--positions", default="0,1,2,9"); p.add_argument("--variants", default="f32,bf16w,amp,q4h8,q4h8e,q8h8"); p.add_argument("--label", default="v1")
    p = sub.add_parser("quantcost"); common(p)
    p.add_argument("--positions", default="0,1"); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--variants", default="amp,q4h8+amp,q8h8+amp"); p.add_argument("--sets", default="TARGET-dev,GENERAL-dev")
    p.add_argument("--every", type=int, default=1); p.add_argument("--label", default="v1"); p.add_argument("--batch_tokens", type=int, default=1 << 16)
    p = sub.add_parser("mixcost"); common(p)
    p.add_argument("--variants", default="amp,q4h8+amp,q5h8+amp,q6h8+amp,q8h8+amp"); p.add_argument("--sets", default="TARGET-dev,GENERAL-dev")
    p.add_argument("--every", type=int, default=8); p.add_argument("--kmax", type=int, default=4); p.add_argument("--router", default="tfidf_free_k4")
    p.add_argument("--label", default="v1"); p.add_argument("--batch_tokens", type=int, default=1 << 16)
    p.add_argument("--hybrids", default="", help="comma list of <seed variant>:<experts variant>")
    p.add_argument("--route_read", type=int, default=0, help="the router reads only this many first tokens (0 = its window, 256): a chat's first choice reads a short prompt")
    p = sub.add_parser("router"); common(p)
    p.add_argument("--k", type=int, default=4); p.add_argument("--rule", default="free", choices=("free", "forced", "noseed"))
    p.add_argument("--train", default="ROUTER-general,ROUTER-chat"); p.add_argument("--eval", default="TARGET-dev,GENERAL-dev")
    p = sub.add_parser("mrouter"); common(p)
    p.add_argument("--name", default="rb-m66-nest-all"); p.add_argument("--n", type=int, default=128); p.add_argument("--bits", type=int, default=8)
    p.add_argument("--read", type=int, default=256)
    p = sub.add_parser("combiner"); common(p)
    p.add_argument("--grid", default="v3Lk3"); p.add_argument("--n", type=int, default=128); p.add_argument("--spec", default="rich+conf+hid:gru:192")
    p = sub.add_parser("mixref"); common(p)
    p.add_argument("--grid", default="v3Lk3"); p.add_argument("--n", type=int, default=128); p.add_argument("--spec", default="rich+conf+hid:gru:192")
    p.add_argument("--sets", default="GENERAL-dev,TARGET-dev"); p.add_argument("--every", type=int, default=16); p.add_argument("--label", default="v1")
    a = ap.parse_args(argv)
    return {"convert": cmd_convert, "manifest": cmd_manifest, "reference": cmd_reference, "quantcost": cmd_quantcost, "router": cmd_router, "mixcost": cmd_mixcost,
            "mrouter": cmd_mrouter, "combiner": cmd_combiner, "mixref": cmd_mixref}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
