"""Load a SOMA safetensors export in MLX and decode on the Mac (spec section 10, M0 check).

    python -m soma_bptt.mlx.soma_decode --export runs/<run>/export --prompt "..." --max_new 64 [--quant 4] [--head_bits 4] [--verify]
    python -m soma_bptt.mlx.soma_decode --export ... --quant 4 --head_bits {8,4} --eval_nll 8 --seq_len 1024 --data_dir data/shards --mix ...

Mirrors ``SomaLM.step`` exactly: Mamba-2 single-token recurrence (conv state + SSM state), expert
set chosen per segment by the router (decision at the boundary token and after ``route_window``
tokens; lazy switch in between), FFN output scaled by the gate probability, memory-bank ring with
writes resolved at ``mem_tick`` boundaries, reads in the read blocks, tied o200k head. Expert sets
are separate safetensors files, loaded lazily and kept in an LRU (the paging runtime's seed).
``--quant 4`` quantizes the body matrices (affine int4, group 64); the tied head follows ``--head_bits``
(int8 by default when the body is quantized, int4 = ablation A4, 0 = the export dtype). ``--eval_nll N``
scores N held-out windows of ``--seq_len`` tokens teacher-forced (feed ``w[t]``, score ``w[t+1]`` with the
float32 log-softmax), overall and per source, with the scoring-loop tok/s: the PPL-delta judge of A4.
``--verify`` compares the logits with the torch model on the prompt and, with ``--eval_nll``, the per-token
NLL of the first held-out window with the torch step decoder (same memory writes/reads over 1024 tokens).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import OrderedDict
from pathlib import Path

# mlx 0.32.4 on the M5 / macOS 26.0: the NAX GEMM kernels fail to compile; force the M4 kernel set (see bench/RESULTS.md)
os.environ.setdefault("MLX_METAL_GPU_ARCH", "applegpu_g16g")
import mlx.core as mx
import numpy as np


class Lin:
    """y = x @ W.T for a (out, in) weight; optionally affine-quantized."""

    def __init__(self, w: mx.array, bits: int = 0, group: int = 64):
        self.bits = bits if (bits and w.shape[1] % group == 0) else 0
        if self.bits:
            self.wq, self.scales, self.biases = mx.quantize(w, group_size=group, bits=self.bits)
            self.group = group
        else:
            self.w = w
        self.nbytes = (self.wq.nbytes + self.scales.nbytes + self.biases.nbytes) if self.bits else w.nbytes

    def __call__(self, x: mx.array) -> mx.array:
        if self.bits:
            return mx.quantized_matmul(x, self.wq, self.scales, self.biases, transpose=True, group_size=self.group, bits=self.bits)
        return x @ self.w.T


def softplus(x):
    return mx.logaddexp(x, 0.0)


class MLXSoma:
    def __init__(self, export_dir: str, quant_bits: int = 0, dtype=mx.float32, max_resident_sets: int = 4, head_bits: int | None = None):
        d = Path(export_dir)
        self.manifest = json.loads((d / "config.json").read_text())
        self.cfg = cfg = self.manifest["model"]
        self.dtype = dtype
        self.quant = quant_bits                                                   # body precision (0 = dtype, 4/8 = affine, group 64)
        self.head_bits = (8 if quant_bits else 0) if head_bits is None else head_bits   # A4: int8 head by default when the body is quantized
        w = {k: v.astype(dtype) for k, v in mx.load(str(d / self.manifest["trunk_file"])).items()}
        self.set_files = [d / f for f in self.manifest["set_files"]]
        self.sets: OrderedDict[int, dict] = OrderedDict()
        self.max_resident = max_resident_sets
        self.d, self.L, self.E = cfg["d_model"], cfg["n_blocks"], cfg["n_sets"]
        self.din, self.nh, self.hd, self.ds, self.dconv = cfg["d_model"] * cfg["expand"], (cfg["d_model"] * cfg["expand"]) // cfg["headdim"], cfg["headdim"], cfg["d_state"], cfg["d_conv"]
        self.conv_dim = self.din + 2 * self.ds
        self.eps = cfg["norm_eps"]
        self.read_blocks = list(cfg["mem_read_blocks"])
        self.mixer_kind = cfg["mixer"]
        self.embed = w["embed.weight"]                                   # (V, d) lookup copy
        self.head = Lin(w["embed.weight"], bits=self.head_bits)           # (V, d) output head; head.nbytes = bytes read per token
        self.norm_f = w["norm_f.weight"]
        self.blocks = []
        for i in range(self.L):
            p = f"blocks.{i}."
            b = {"norm1": w[p + "norm1.weight"], "norm2": w[p + "norm2.weight"]}
            if self.mixer_kind == "mamba2":
                b.update({"in_proj": Lin(w[p + "mixer.in_proj.weight"], quant_bits), "conv_w": w[p + "mixer.conv1d.weight"].squeeze(1),
                          "conv_b": w[p + "mixer.conv1d.bias"], "dt_bias": w[p + "mixer.dt_bias"], "A": -mx.exp(w[p + "mixer.A_log"]),
                          "D": w[p + "mixer.D"], "norm": w[p + "mixer.norm.weight"], "out_proj": Lin(w[p + "mixer.out_proj.weight"], quant_bits)})
            else:
                b.update({"w_ih": Lin(w[p + "mixer.w_ih"], quant_bits), "w_hh": Lin(w[p + "mixer.w_hh"], quant_bits),
                          "out_proj": Lin(w[p + "mixer.out_proj.weight"], quant_bits)})
            if (i + 1) in self.read_blocks:
                r = f"bank.readers.{i + 1}."
                b.update({"norm3": w[p + "norm3.weight"], "rq": Lin(w[r + "q.weight"], quant_bits), "rk": Lin(w[r + "k.weight"], quant_bits),
                          "rv": Lin(w[r + "v.weight"], quant_bits), "ro": Lin(w[r + "o.weight"], quant_bits),
                          "age_w": w[r + "age.weight"], "age_b": w[r + "age.bias"], "null_k": w[r + "null_k"], "null_v": w[r + "null_v"]})
            self.blocks.append(b)
        self.write_q = w["bank.write_q"]
        self.write_norm = w["bank.write_norm"]
        self.write_k = Lin(w["bank.write_k.weight"], quant_bits)
        self.write_v = Lin(w["bank.write_v.weight"], quant_bits)
        self.r_inp, self.r_ln, self.r_wih, self.r_whh, self.route_W = (w["router.inp.weight"], w["router.ln_g"], w["router.w_ih"], w["router.w_hh"], w["router.route_W"])
        self.rd = self.r_ln.shape[0]
        self.DM, self.H = cfg["mem_dim"], cfg["mem_heads"]
        self.S, self.Q = cfg["mem_slots"], cfg["mem_write_queries"]
        self.reset()

    # ── expert-set paging ──────────────────────────────────────────────────────────────
    def get_set(self, e: int) -> dict:
        if e in self.sets:
            self.sets.move_to_end(e)
            return self.sets[e]
        t0 = time.perf_counter()
        raw = mx.load(str(self.set_files[e]))
        s = {}
        for i in range(self.L):
            p = f"blocks.{i}.ffn."
            s[i] = {"gate": Lin(raw[p + "w_gate"].astype(self.dtype).T, self.quant), "up": Lin(raw[p + "w_up"].astype(self.dtype).T, self.quant),
                    "down": Lin(raw[p + "w_down"].astype(self.dtype).T, self.quant)}
        mx.eval([v for i in s for lin in s[i].values() for v in ([lin.wq, lin.scales, lin.biases] if lin.bits else [lin.w])])
        self.set_load_times.append(time.perf_counter() - t0)
        self.sets[e] = s
        while len(self.sets) > self.max_resident:
            self.sets.popitem(last=False)
        return s

    # ── state ──────────────────────────────────────────────────────────────────────────
    def reset(self):
        z = lambda *shape: mx.zeros(shape, dtype=self.dtype)
        self.pos = 0
        if self.mixer_kind == "mamba2":
            self.conv_state = [z(self.conv_dim, self.dconv - 1) for _ in range(self.L)]
            self.ssm_state = [z(self.nh, self.hd, self.ds) for _ in range(self.L)]
        else:
            self.lstm_h = [z(self.d) for _ in range(self.L)]
            self.lstm_c = [z(self.d) for _ in range(self.L)]
        self.r_h, self.r_c = z(self.rd), z(self.rd)
        self.cur_set, self.cur_scale, self.seg_start = 0, 1.0, 0
        self.slots = z(self.S, self.DM)
        self.written_at = mx.full((self.S,), -1, dtype=mx.int32)
        self.kv = {b: (z(self.S, self.DM), z(self.S, self.DM)) for b in self.read_blocks}
        self.ptr, self.last_write, self.n_writes = 0, 0, 0
        self.recent: list[mx.array] = []
        self.recent_pos: list[int] = []
        self.marker_pending = False
        self.switches = 0
        self.set_load_times: list[float] = []

    # ── pieces ─────────────────────────────────────────────────────────────────────────
    def mixer_step(self, i: int, x: mx.array) -> mx.array:
        b = self.blocks[i]
        if self.mixer_kind == "lstm":
            gates = b["w_ih"](x) + b["w_hh"](self.lstm_h[i])
            ig, fg, gg, og = mx.split(gates, 4)
            c = mx.sigmoid(fg) * self.lstm_c[i] + mx.sigmoid(ig) * mx.tanh(gg)
            h = mx.sigmoid(og) * mx.tanh(c)
            self.lstm_h[i], self.lstm_c[i] = h, c
            return b["out_proj"](h)
        zxbcdt = b["in_proj"](x)
        z, xBC, dt = mx.split(zxbcdt, [self.din, self.din + self.conv_dim])
        xt = mx.concatenate([self.conv_state[i], xBC[:, None]], axis=1)          # (conv_dim, d_conv)
        self.conv_state[i] = xt[:, 1:]
        xBC = (xt * b["conv_w"]).sum(-1) + b["conv_b"]
        xBC = xBC * mx.sigmoid(xBC)
        xs, Bm, Cm = mx.split(xBC, [self.din, self.din + self.ds])
        dt = softplus(dt + b["dt_bias"])                                            # (h,)
        dA = mx.exp(dt * b["A"])
        xs = xs.reshape(self.nh, self.hd)
        state = self.ssm_state[i] * dA[:, None, None] + dt[:, None, None] * xs[:, :, None] * Bm[None, None, :]
        self.ssm_state[i] = state
        y = (state * Cm[None, None, :]).sum(-1) + xs * b["D"][:, None]            # (h, p)
        y = y.reshape(self.din)
        y = y * (z * mx.sigmoid(z))
        y = mx.fast.rms_norm(y, b["norm"], self.eps)
        return b["out_proj"](y)

    def ffn_step(self, i: int, x: mx.array) -> mx.array:
        s = self.get_set(self.cur_set)[i]
        g = s["gate"](x)
        return s["down"]((g * mx.sigmoid(g)) * s["up"](x)) * self.cur_scale

    def mem_read(self, i: int, x: mx.array) -> mx.array:
        b = self.blocks[i]
        H, hd = self.H, self.DM // self.H
        q = b["rq"](x).reshape(H, hd)
        a = b["age_w"] @ x + b["age_b"]                                             # (H,)
        valid = self.written_at >= 0
        K, V = self.kv[i + 1]
        Kh = mx.concatenate([b["null_k"].reshape(1, H, hd), K.reshape(self.S, H, hd)], axis=0)   # (1+S, H, hd)
        Vh = mx.concatenate([b["null_v"].reshape(1, H, hd), V.reshape(self.S, H, hd)], axis=0)
        age = (self.pos - self.written_at).astype(mx.float32) / float(self.cfg["mem_write_every"])
        feat = mx.concatenate([mx.zeros((1,)), mx.log1p(mx.maximum(age, 0.0))]).astype(self.dtype)  # (1+S,)
        mask = mx.concatenate([mx.array([True]), valid])
        scores = (Kh * q[None]).sum(-1) / math.sqrt(hd) + a[None, :] * feat[:, None]       # (1+S, H)
        scores = mx.where(mask[:, None], scores, -mx.inf)
        attn = mx.softmax(scores.astype(mx.float32), axis=0).astype(self.dtype)
        out = (attn[:, :, None] * Vh).sum(0).reshape(self.DM)
        return b["ro"](out)

    def mem_write(self, p: int):
        h_recent = mx.stack(self.recent, axis=0)                                     # (Lr, d)
        h_recent = mx.fast.rms_norm(h_recent, self.write_norm, 1e-5)
        positions = mx.array(self.recent_pos)
        valid = positions >= self.last_write
        K = self.write_k(h_recent)
        Vv = self.write_v(h_recent)
        scores = (self.write_q @ K.T) / math.sqrt(self.DM)                            # (Q, Lr)
        scores = mx.where(valid[None, :], scores, -mx.inf)
        attn = mx.softmax(scores.astype(mx.float32), axis=-1).astype(self.dtype)
        new = attn @ Vv                                                               # (Q, DM)
        idx = (self.ptr + mx.arange(self.Q)) % self.S
        self.slots[idx] = new
        self.written_at[idx] = p
        for blk in self.read_blocks:
            b = self.blocks[blk - 1]
            K_, V_ = self.kv[blk]
            K_[idx] = b["rk"](new)
            V_[idx] = b["rv"](new)
        self.ptr = (self.ptr + self.Q) % self.S
        self.last_write = p
        self.n_writes += 1

    # ── one token ──────────────────────────────────────────────────────────────────────
    def step(self, token: int) -> mx.array:
        cfg = self.cfg
        pos = self.pos
        x = self.embed[token]
        # router
        hr = self.r_inp @ x
        zr = mx.fast.layer_norm(hr, None, None, 1e-5) * self.r_ln
        gates = self.r_wih @ zr + self.r_whh @ self.r_h
        ig, fg, gg, og = mx.split(gates, 4)
        self.r_c = mx.sigmoid(fg) * self.r_c + mx.sigmoid(ig) * mx.tanh(gg)
        self.r_h = mx.sigmoid(og) * mx.tanh(self.r_c)
        ctx = hr + self.r_h
        marker = token == cfg["segment_token"]
        boundary = marker or pos == 0 or (cfg["route_every"] > 0 and pos % cfg["route_every"] == 0)
        if boundary:
            self.seg_start = pos
        if boundary or (pos - self.seg_start == cfg["route_window"] - 1):
            probs = mx.softmax((self.route_W @ ctx).astype(mx.float32))
            new_set = int(mx.argmax(probs).item())
            if new_set != self.cur_set:
                self.switches += 1
            self.cur_set, self.cur_scale = new_set, float(probs[new_set].item())
        # trunk
        h = x
        for i in range(self.L):
            b = self.blocks[i]
            h = h + self.mixer_step(i, mx.fast.rms_norm(h, b["norm1"], self.eps))
            h = h + self.ffn_step(i, mx.fast.rms_norm(h, b["norm2"], self.eps))
            if (i + 1) in self.read_blocks:
                h = h + self.mem_read(i, mx.fast.rms_norm(h, b["norm3"], self.eps))
        self.recent.append(h)
        self.recent_pos.append(pos)
        if len(self.recent) > cfg["mem_write_every"]:
            self.recent.pop(0)
            self.recent_pos.pop(0)
        self.marker_pending = self.marker_pending or (marker and pos > 0) or token == cfg["memory_write_token"]
        p = pos + 1
        if p % cfg["mem_tick"] == 0:
            if (p - self.last_write >= cfg["mem_write_every"]) or self.marker_pending:
                self.mem_write(p)
            self.marker_pending = False
        self.pos = p
        logits = self.head(mx.fast.rms_norm(h, self.norm_f, self.eps))
        return logits

    def generate(self, prompt: list[int], max_new: int = 64) -> dict:
        self.reset()
        t0 = time.perf_counter()
        for t in prompt:
            logits = self.step(int(t))
        mx.eval(logits)
        t_prefill = time.perf_counter() - t0
        out = []
        lat = []
        nxt = int(mx.argmax(logits).item())
        t1 = time.perf_counter()
        for _ in range(max_new):
            out.append(nxt)
            ts = time.perf_counter()
            logits = self.step(nxt)
            nxt = int(mx.argmax(logits).item())
            lat.append(time.perf_counter() - ts)
        t_dec = time.perf_counter() - t1
        return {"ids": out, "prefill_tok_s": len(prompt) / t_prefill, "decode_tok_s": max_new / t_dec,
                "p50_ms": 1e3 * float(np.percentile(lat, 50)), "p99_ms": 1e3 * float(np.percentile(lat, 99)),
                "switches": self.switches, "mem_writes": self.n_writes, "set_loads": len(self.set_load_times),
                "set_load_ms": [round(1e3 * t, 1) for t in self.set_load_times]}

    def eval_nll(self, loader, n_seqs: int, sync: int = 16) -> dict:
        """Teacher-forced held-out NLL (nats/token): ``loader`` yields windows of seq_len + 1 tokens, one
        source per window; feed w[t] through step(), score w[t+1] with the float32 log-softmax. Fresh state
        per window. Per-token NLLs are materialized every ``sync`` steps (keeps the lazy graph small)."""
        tot, n_tok, t_loop = 0.0, 0, 0.0
        by_src: dict[str, list] = {}
        seqs, windows, nlls = [], [], []
        for _ in range(n_seqs):
            w, names = loader.next_batch()
            w, name = w[0], names[0]
            self.reset()
            t0 = time.perf_counter()
            nll = []
            for t in range(len(w) - 1):
                lg = self.step(int(w[t])).astype(mx.float32)
                nll.append(mx.logsumexp(lg) - lg[int(w[t + 1])])
                if len(nll) % sync == 0:
                    mx.eval(nll[-sync:])
            nll = np.array(mx.stack(nll), dtype=np.float64)
            t_loop += time.perf_counter() - t0
            tot, n_tok = tot + float(nll.sum()), n_tok + nll.size
            by_src.setdefault(name, [0.0, 0])
            by_src[name][0] += float(nll.sum())
            by_src[name][1] += nll.size
            seqs.append([name, round(float(nll.mean()), 4), self.switches, self.n_writes])
            windows.append(w)
            nlls.append(nll)
        return {"eval_nll": tot / n_tok, "eval_nll_by_source": {k: v[0] / v[1] for k, v in by_src.items()},
                "eval_tokens": n_tok, "eval_tok_s": n_tok / t_loop, "eval_seqs": n_seqs, "eval_seq_len": len(windows[0]) - 1,
                "eval_per_seq": seqs, "_windows": windows, "_nll": nlls}        # (source, nll, switches, writes) per window


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--prompt", default="The quick brown fox jumps over the lazy dog. In Python, a list comprehension")
    ap.add_argument("--max_new", type=int, default=64)
    ap.add_argument("--quant", type=int, default=0, help="body precision: 0 = none; 4 = int4 body (group 64); the head follows --head_bits")
    ap.add_argument("--head_bits", type=int, default=None, choices=[0, 4, 8], help="tied head precision (A4); default int8 when --quant, else 0")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--verify", action="store_true", help="compare prompt logits (and the first --eval_nll window) with the torch model")
    ap.add_argument("--eval_nll", type=int, default=0, help="score N held-out windows of --seq_len tokens (teacher-forced NLL)")
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--data_dir", default="", help="shard root with one directory per source (for --eval_nll)")
    ap.add_argument("--mix", default="fineweb_edu:0.7,fineweb2:0.2,code:0.1")
    ap.add_argument("--seed", type=int, default=0, help="held-out loader seed (same seed = same windows across settings)")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    if args.eval_nll and not args.data_dir:
        ap.error("--eval_nll needs --data_dir")
    from ..data.tokenizer import get_tokenizer
    tok = get_tokenizer()
    dtype = {"float32": mx.float32, "bfloat16": mx.bfloat16, "float16": mx.float16}[args.dtype]
    model = MLXSoma(args.export, args.quant, dtype, head_bits=args.head_bits)
    prompt = [tok.segment] + tok.encode(args.prompt)
    res = {"export": args.export, "quant": args.quant, "body_bits": model.quant, "head_bits": model.head.bits, "head_bytes": model.head.nbytes,
           "dtype": args.dtype, "prompt_tokens": len(prompt), "max_new": args.max_new,
           "params_trunk": model.manifest["n_params_trunk"], "params_per_set": model.manifest["n_params_per_set"]}
    # warm-up (kernel compilation) then the measured run
    model.generate(prompt[:8], max_new=4)
    g = model.generate(prompt, args.max_new)
    res.update({k: v for k, v in g.items() if k != "ids"})
    res["text"] = tok.decode(g["ids"])
    print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items() if k != "text"}, indent=1))
    print("decoded:", repr(res["text"][:300]))
    ev = None
    if args.eval_nll:
        from ..data.packing import MixedLoader
        from ..train.train import parse_mix
        loader = MixedLoader(parse_mix(args.mix, args.data_dir), args.seq_len, 1, "holdout", seed=args.seed)
        ev = model.eval_nll(loader, args.eval_nll)
        res.update({k: v for k, v in ev.items() if not k.startswith("_")})
        print(f"held-out NLL over {ev['eval_tokens']} tokens ({args.eval_nll} x {args.seq_len}): {ev['eval_nll']:.4f} nats/token; "
              f"by source {{{', '.join(f'{k}: {v:.4f}' for k, v in ev['eval_nll_by_source'].items())}}}; {ev['eval_tok_s']:.1f} tok/s")
    if args.verify:
        import torch
        from ..model.export import load_export
        tm = load_export(args.export).eval()
        model.reset()
        mlx_logits, torch_logits = [], []
        dec = tm.init_decode(1, "cpu")
        with torch.no_grad():
            for t in prompt:
                mlx_logits.append(np.array(model.step(int(t)).astype(mx.float32)))
                torch_logits.append(tm.step(torch.tensor([t]), dec)[0].numpy())
        diff = max(float(np.abs(a - b).max()) for a, b in zip(mlx_logits, torch_logits))
        agree = sum(int(a.argmax() == b.argmax()) for a, b in zip(mlx_logits, torch_logits))
        res["verify_max_abs_logit_diff"] = diff
        res["verify_argmax_agreement"] = f"{agree}/{len(prompt)}"
        print(f"verify vs torch: max |dlogit| = {diff:.2e}, argmax agreement {agree}/{len(prompt)}, "
              f"torch switches={dec['switches']} mlx switches={model.switches}, writes torch={int(dec['ring'].n_writes[0])} mlx={model.n_writes}")
        if ev is not None:   # first held-out window through the torch step decoder (per-token NLL) + the training forward on every window
            w0, dec = ev["_windows"][0], tm.init_decode(1, "cpu")
            with torch.no_grad():
                lg = [tm.step(torch.tensor([int(t)]), dec)[0].float() for t in w0[:-1]]
                nll0 = np.array([float(torch.logsumexp(l, -1) - l[int(y)]) for l, y in zip(lg, w0[1:])])
                fwd = [tm.per_token_nll(tm(torch.tensor(w[None, :-1])).hidden, torch.tensor(w[None, 1:]))[0].numpy() for w in ev["_windows"]]
            res["verify_eval_step_max_abs_nll_diff"] = float(np.abs(nll0 - ev["_nll"][0]).max())
            res["verify_eval_nll_torch_step_w0"] = float(nll0.mean())
            res["verify_eval_nll_torch_forward"] = float(np.concatenate(fwd).mean())
            print(f"verify eval: window 0 torch step NLL {nll0.mean():.4f} vs mlx {ev['_nll'][0].mean():.4f} (max |dNLL| "
                  f"{res['verify_eval_step_max_abs_nll_diff']:.2e}, torch writes={int(dec['ring'].n_writes[0])}); "
                  f"torch training-forward NLL on the {len(fwd)} windows {res['verify_eval_nll_torch_forward']:.4f}")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
