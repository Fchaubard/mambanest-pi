"""MambaNest on the Mac: the seed and the routed experts as k stacked Mamba-2 bodies in MLX, one output pass, probabilities mixed.

    tokens -> one embedding row (from the quantized output table) -> k bodies side by side (11 Mamba-2 blocks each, their
    weights stacked on a leading axis, one batched GEMV per projection) -> k final hidden states -> ONE pass over the output
    layer with k rows -> k next-token distributions -> their weighted mean -> the sampler.

Two ways through the same weights, both exact against the PyTorch model (``soma_bptt/tests/test_localchat.py`` on toy shapes,
``python -m soma_bptt.chat parity`` on the real ones):

  * ``advance``: one token, the recurrent state carried (decode);
  * ``prefill``: many tokens at once with the Metal scan kernels of ``soma_bptt/mlx/prefill.py`` (a prompt, a catch-up).

The rules past the training window (François, 2026-11-26): a sliding window of 4,096 tokens that restarts every 2,048 as a
periodic catch-up (the state is rebuilt from empty by a prefill of the last 2,048 tokens), and re-routing on a cadence. A
newly chosen expert is caught up on the current window from the window's start, like every other body.
"""
from __future__ import annotations

import math
import os
import time
from collections import OrderedDict
from typing import Callable, Iterator, Optional, Sequence

os.environ.setdefault("MLX_METAL_GPU_ARCH", "applegpu_g16g")     # this Mac's macOS needs the M4 kernel set (see bench/RESULTS.md)
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from ..mlx import prefill as fp  # noqa: E402

F32 = mx.float32
DTYPES = {"float16": mx.float16, "bfloat16": mx.bfloat16, "float32": mx.float32}
EPS = 1e-5
GROUP = 64


# ── weights ────────────────────────────────────────────────────────────────────────────────────────
def _lin(raw: dict, name: str, dt):
    """A projection of a body file as ``(bits, arrays...)``: quantized ``(wq, scales, biases)`` or dense ``(w,)``."""
    if f"{name}.wq" in raw:
        wq = raw[f"{name}.wq"]
        bits = 32 * wq.shape[-1] // (raw[f"{name}.scales"].shape[-1] * GROUP)
        return bits, (wq, raw[f"{name}.scales"].astype(dt), raw[f"{name}.biases"].astype(dt))
    return 0, (raw[f"{name}.w"].astype(dt),)


def load_body(path, dt=mx.float16) -> dict:
    """One body (the seed's or an expert's), every tensor with a leading layer axis. Reads the release layout
    (``chat/node.py:body_arrays``) and the trainer's own ``model.safetensors`` (bf16, PyTorch names).
    When ``MAMBANEST_QUANT=int4`` is set, loads side-by-side ``body_int4.safetensors`` if present or
    requantizes body projections to int4 (group_size=64) in memory without ever modifying int6 files on disk."""
    from pathlib import Path as _Path
    q_mode = os.environ.get("MAMBANEST_QUANT", "").strip().lower()
    p_obj = _Path(str(path))
    if q_mode == "int4" and p_obj.name.endswith("_int6.safetensors"):
        alt_p = p_obj.with_name(p_obj.name.replace("_int6.safetensors", "_int4.safetensors"))
        if alt_p.is_file():
            path = str(alt_p)
    raw = mx.load(str(path))
    if "blocks.0.mixer.in_proj.weight" in raw:                     # the trainer's file: restack it in the release layout
        L = 1 + max(int(k.split(".")[1]) for k in raw if k.startswith("blocks."))
        st = lambda n: mx.stack([raw[f"blocks.{i}.{n}"].astype(F32) for i in range(L)])   # noqa: E731
        raw = {"in_proj.w": st("mixer.in_proj.weight"), "out_proj.w": st("mixer.out_proj.weight"), "conv_w": st("mixer.conv1d.weight")[:, :, 0, :],
               "conv_b": st("mixer.conv1d.bias"), "dt_bias": st("mixer.dt_bias"), "A_log": st("mixer.A_log"), "D": st("mixer.D"),
               "gnorm": st("mixer.norm.weight"), "norm": st("norm1.weight"), "norm_f": raw["norm_f.weight"].astype(F32)}
    bits, inp = _lin(raw, "in_proj", dt)
    _, outp = _lin(raw, "out_proj", dt)
    if q_mode in ("int4", "int4_h8", "int4_6", "int4_5", "int4_4") and bits > 4:
        def _to_int4(lin_t, obits):
            w = mx.dequantize(lin_t[0], lin_t[1], lin_t[2], group_size=GROUP, bits=obits).astype(dt)
            wq4, sc4, bi4 = mx.quantize(w, group_size=GROUP, bits=4)
            return (wq4, sc4.astype(dt), bi4.astype(dt))
        inp = _to_int4(inp, bits)
        outp = _to_int4(outp, bits)
        bits = 4
    b = {"bits": bits, "in_proj": inp, "out_proj": outp, "conv_w": raw["conv_w"].astype(dt), "conv_b": raw["conv_b"].astype(dt),
         "dt_bias": raw["dt_bias"].astype(F32), "A": -mx.exp(raw["A_log"].astype(F32)), "D": raw["D"].astype(F32),
         "gnorm": raw["gnorm"].astype(dt), "norm": raw["norm"].astype(dt), "norm_f": raw["norm_f"].astype(dt)}
    mx.eval([v for v in b.values() if isinstance(v, mx.array)] + list(inp) + list(outp))
    del raw
    if q_mode in ("int4", "int4_h8", "int4_6", "int4_5", "int4_4"):
        mx.clear_cache()
    return b


def load_head(path, dt=mx.float16) -> dict:
    """The tied output layer: ``{"bits", "arrays"}`` from a release file (quantized) or from the seed's ``model.safetensors``.
    When ``MAMBANEST_QUANT=int4`` (or ``int4_6``) is set, quantizes rows 0..200018 to int6 (group_size=64) while preserving
    exact fp16 special rows 200019..200031 (53 KB) so <|tool_call|> and <|grep|> calibration is untouched; ``int4_h8`` keeps
    the release int8 head untouched while quantizing bodies to int4."""
    from pathlib import Path as _Path
    q_mode = os.environ.get("MAMBANEST_QUANT", "").strip().lower()
    p_obj = _Path(str(path))
    if q_mode in ("int4", "int4_6") and p_obj.name.endswith("_int8.safetensors"):
        alt_p = p_obj.with_name(p_obj.name.replace("_int8.safetensors", "_int6.safetensors"))
        if alt_p.is_file():
            path = str(alt_p)
    raw = mx.load(str(path))
    if "head.wq" in raw:
        bits, arr = _lin(raw, "head", dt)
    else:
        bits, arr = 0, (raw["embed.weight"].astype(dt),)
    special_fp16 = raw["special_rows_fp16"].astype(dt) if "special_rows_fp16" in raw else None
    if q_mode in ("int4", "int4_6", "int4_5", "int4_4") and bits > 4:
        target_h_bits = 4 if q_mode == "int4_4" else (5 if q_mode == "int4_5" else 6)
        if bits > target_h_bits:
            w = mx.dequantize(arr[0], arr[1], arr[2], group_size=GROUP, bits=bits).astype(dt)
            if int(w.shape[0]) >= 200032:
                special_fp16 = w[200019:200032].astype(dt)
            wq_h, sc_h, bi_h = mx.quantize(w, group_size=GROUP, bits=target_h_bits)
            bits, arr = target_h_bits, (wq_h, sc_h.astype(dt), bi_h.astype(dt))
    del raw
    if special_fp16 is not None:
        mx.eval(*arr, special_fp16)
        if q_mode in ("int4", "int4_6", "int4_5", "int4_4"):
            mx.clear_cache()
        return {"bits": bits, "arrays": arr, "special_fp16": special_fp16}
    mx.eval(*arr)
    if q_mode in ("int4", "int4_5", "int4_4"):
        mx.clear_cache()
    return {"bits": bits, "arrays": arr}


BODY_KEYS = ("conv_w", "conv_b", "dt_bias", "A", "D", "gnorm", "norm")


def stack_bodies(bodies: Sequence[dict]) -> dict:
    """k bodies as one stack: a flat list of arrays (what the compiled step takes) and its description."""
    L = bodies[0]["conv_w"].shape[0]
    bits = bodies[0]["bits"]
    assert all(b["bits"] == bits for b in bodies), "the bodies of one stack must have the same precision"
    n_lin = len(bodies[0]["in_proj"])
    flat = []
    for l in range(L):
        for name in ("in_proj", "out_proj"):
            flat += [mx.stack([b[name][j][l] for b in bodies]) for j in range(n_lin)]
        flat += [mx.stack([b[key][l] for b in bodies]) for key in BODY_KEYS]
    flat.append(mx.stack([b["norm_f"] for b in bodies]))
    mx.eval(*flat)
    return {"k": len(bodies), "L": L, "bits": bits, "n_lin": n_lin, "flat": flat, "per_layer": 2 * n_lin + len(BODY_KEYS)}


def layers_of(flat: Sequence[mx.array], L: int, bits: int, n_lin: int) -> tuple[list, mx.array]:
    """The flat weight list as the layer dictionaries ``soma_bptt/mlx/prefill.py`` reads, and the final norm ``(k, d)``."""
    per = 2 * n_lin + len(BODY_KEYS)
    out = []
    for l in range(L):
        a = flat[l * per:(l + 1) * per]
        lin = lambda xs: ("q", xs[0], xs[1], xs[2], bits) if bits else ("d", xs[0])   # noqa: E731
        lay = {"kind": "mamba2", "in_proj": lin(a[:n_lin]), "out_proj": lin(a[n_lin:2 * n_lin])}
        lay.update(dict(zip(BODY_KEYS, a[2 * n_lin:])))
        out.append(lay)
    return out, flat[L * per]


# ── arithmetic ─────────────────────────────────────────────────────────────────────────────────────
def _rms(x, w):
    if x.shape[0] == 1 and w.ndim == 2:
        return mx.fast.rms_norm(x, w[0], EPS)
    if w.ndim == 1:
        return mx.fast.rms_norm(x, w, EPS)
    return mx.fast.rms_norm(x, None, EPS) * w


def _apply(lin, x):
    """x (k, T, in) -> (k, T, out) through a stacked projection (k, out, in)."""
    if lin[0] == "q":
        return mx.quantized_matmul(x, lin[1], lin[2], lin[3], transpose=True, group_size=GROUP, bits=lin[4])
    return x @ mx.swapaxes(lin[1], -1, -2)


# The state update of one decode step as ONE pass over the state. Written with MLX ops (``state = ssm * dA + dt x B``, then
# ``y = sum(state * C)``) the 11.7 MB of state per body are read, written and read again: 2.2 ms per token for four bodies on
# the base M5. This kernel does the update and the read-out together, one thread per row of 128 state values: 1.26 ms.
_SSM_STEP_SRC = """
    uint e = thread_position_in_grid.x;
    int H = S_shape[1];
    int HD = S_shape[2];
    int DSn = S_shape[3];
    uint kh = e / HD;
    uint b = kh / H;
    float a = dA[kh];
    float d = dtx[e];
    float4 acc = float4(0.0f);
    size_t base = (size_t)e * DSn;
    size_t bc = (size_t)b * DSn;
    for (int n = 0; n < DSn; n += 4) {
        float4 sv = float4(S[base + n], S[base + n + 1], S[base + n + 2], S[base + n + 3]);
        float4 bv = float4(Bm[bc + n], Bm[bc + n + 1], Bm[bc + n + 2], Bm[bc + n + 3]);
        float4 cv = float4(Cm[bc + n], Cm[bc + n + 1], Cm[bc + n + 2], Cm[bc + n + 3]);
        float4 s = a * sv + d * bv;
        Sout[base + n] = s.x; Sout[base + n + 1] = s.y; Sout[base + n + 2] = s.z; Sout[base + n + 3] = s.w;
        acc += s * cv;
    }
    Y[e] = acc.x + acc.y + acc.z + acc.w;
"""
FUSED_SSM = os.environ.get("MAMBANEST_FUSED_SSM", "1") != "0"
_ssm_kernel = None


def ssm_step(ssm, dA, dtx, Bm, Cm):
    """ssm (k, h, hd, ds), dA (k, h), dtx (k, h, hd) = dt * x, Bm / Cm (k, ds), all float32 ->
    (new state = ssm * dA + dtx B, y (k, h, hd) = sum over the state axis of new state * C)."""
    global _ssm_kernel
    k, h, hd, ds = ssm.shape
    if not FUSED_SSM or ds % 4:
        state = ssm * dA[:, :, None, None] + dtx[:, :, :, None] * Bm[:, None, None, :]
        return state, (state * Cm[:, None, None, :]).sum(-1)
    if _ssm_kernel is None:
        _ssm_kernel = mx.fast.metal_kernel(name="mambanest_ssm_step", input_names=["S", "dA", "dtx", "Bm", "Cm"], output_names=["Sout", "Y"], source=_SSM_STEP_SRC)
    n = k * h * hd
    out = _ssm_kernel(inputs=[ssm, dA, dtx, Bm, Cm], grid=(n, 1, 1), threadgroup=(32 if n % 32 == 0 else 1, 1, 1),
                      output_shapes=[(k, h, hd, ds), (k, h, hd)], output_dtypes=[F32, F32])
    return out[0], out[1]


def body_step(layers, norm_f, x, states):
    """One token through k bodies. x (k, d); states: per layer (conv (k, C, d_conv - 1), ssm (k, h, hd, ds) float32).
    Returns the final-normed hidden states (k, d) and the new states. The recurrence of ``Mamba2Mixer.step``."""
    h, new = x, []
    k = x.shape[0]
    for lay, (conv, ssm) in zip(layers, states):
        din = lay["gnorm"].shape[-1]
        nh = lay["A"].shape[-1]
        hd = din // nh
        cdim = lay["conv_w"].shape[1]
        ds = (cdim - din) // 2
        zxbcdt = _apply(lay["in_proj"], _rms(h, lay["norm"])[:, None])[:, 0]
        z, xBC, dtr = mx.split(zxbcdt, [din, din + cdim], axis=-1)
        xt = mx.concatenate([conv, xBC[:, :, None]], axis=2)                      # (k, C, d_conv)
        new_conv = xt[:, :, 1:]
        xBC = (xt * lay["conv_w"]).sum(-1) + lay["conv_b"]
        xBC = xBC * mx.sigmoid(xBC)
        xs, Bm, Cm = mx.split(xBC, [din, din + ds], axis=-1)
        dtv = mx.logaddexp(dtr.astype(F32) + lay["dt_bias"], 0.0)                 # (k, h)
        dA = mx.exp(dtv * lay["A"])
        xs = xs.reshape(k, nh, hd).astype(F32)
        state, y = ssm_step(ssm, dA, dtv[:, :, None] * xs, Bm.astype(F32), Cm.astype(F32))
        y = y + xs * lay["D"][:, :, None]
        y = y.reshape(k, din).astype(x.dtype) * (z * mx.sigmoid(z))
        y = _rms(y, lay["gnorm"])
        h = h + _apply(lay["out_proj"], y[:, None])[:, 0]
        new.append((new_conv, state))
    return _rms(h, norm_f), new


# ── the fused step (agent mlxspeed, 2026-11-30) ─────────────────────────────────────────────────────
# Read in cartesia-ai/edge (cartesia-metal, Apache 2.0) and re-written here with ``mx.fast.metal_kernel``; no code copied:
#   * one kernel for the causal convolution of a step: taps + bias + SiLU + the shift of its state (``conv_step``);
#   * the D skip, the SiLU(z) gate and the step size (softplus, decay) inside the state kernel (``ssm_gate_step``);
#   * the state in half precision (``state_dtype="float16"``): half the bytes of the state pass. Changes the numbers.
# Tried and removed (commit before this one, docs/agents/mlxspeed.md): a deferred fold that reads the state every token
# and writes it every m tokens. The extra small kernels cost what the saved write gained.
_CONV_STEP_SRC = """
    uint e = thread_position_in_grid.x;
    int C = W_shape[1];
    int KS = W_shape[2];
    int ZW = Z_shape[1];
    uint b = e / C;
    uint c = e % C;
    float x = float(Z[(size_t)b * ZW + dims[0] + c]);
    size_t sb = (size_t)e * (KS - 1);
    size_t wb = (size_t)e * KS;
    float acc = float(Bc[e]);
    for (int i = 0; i < KS - 1; ++i) {
        float s = float(St[sb + i]);
        acc += float(W[wb + i]) * s;
        if (i > 0) { Sn[sb + i - 1] = St[sb + i]; }
    }
    acc += float(W[wb + KS - 1]) * x;
    Sn[sb + KS - 2] = Z[(size_t)b * ZW + dims[0] + c];
    X[e] = acc / (1.0f + exp(-acc));
"""
_SSM_HEAD_SRC = """
    uint e = thread_position_in_grid.x;
    int H = S_shape[1];
    int HD = S_shape[2];
    int DSn = S_shape[3];
    int C = X_shape[1];
    int ZW = Z_shape[1];
    int DIN = H * HD;
    uint b = e / DIN;
    uint r = e % DIN;
    uint kh = b * H + r / HD;
    float x = X[(size_t)b * C + r];
    float v = float(Z[(size_t)b * ZW + DIN + C + r / HD]) + dtb[kh];
    float dt = v > 20.0f ? v : (v < -15.0f ? exp(v) : log(1.0f + exp(v)));
    float a = exp(dt * A[kh]);
    float d = dt * x;
    size_t base = (size_t)e * DSn;
    size_t bb = (size_t)b * C + DIN;
    size_t bc = bb + DSn;
    float4 acc = float4(0.0f);
"""
_SSM_TAIL_SRC = """
    y += x * D[kh];
    float z = float(Z[(size_t)b * ZW + r]);
    Y[e] = y * z / (1.0f + exp(-z));
"""
_SSM_GATE_SRC = _SSM_HEAD_SRC + """
    for (int n = 0; n < DSn; n += 4) {
        float4 sv = float4(S[base + n], S[base + n + 1], S[base + n + 2], S[base + n + 3]);
        float4 bv = float4(X[bb + n], X[bb + n + 1], X[bb + n + 2], X[bb + n + 3]);
        float4 cv = float4(X[bc + n], X[bc + n + 1], X[bc + n + 2], X[bc + n + 3]);
        float4 s = a * sv + d * bv;
        Sout[base + n] = s.x; Sout[base + n + 1] = s.y; Sout[base + n + 2] = s.z; Sout[base + n + 3] = s.w;
        acc += s * cv;
    }
    float y = acc.x + acc.y + acc.z + acc.w;
""" + _SSM_TAIL_SRC
_kernels: dict = {}


def _kernel(name: str, inputs: list, outputs: list, source: str):
    if name not in _kernels:
        _kernels[name] = mx.fast.metal_kernel(name=name, input_names=inputs, output_names=outputs, source=source)
    return _kernels[name]


def _tg(n: int) -> tuple:
    return (32 if n % 32 == 0 else 1, 1, 1)


def conv_step(Z, conv, W, Bc, din: int):
    """The causal convolution of one step. Z (k, din + C + h) the in-projection's output (its columns din .. din + C are the
    convolution's input), conv (k, C, d_conv - 1) the last inputs, W (k, C, d_conv), Bc (k, C) ->
    (SiLU(conv) (k, C) float32, the new conv state)."""
    k, C, ks = W.shape
    out = _kernel("mambanest_conv_step", ["Z", "St", "W", "Bc", "dims"], ["X", "Sn"], _CONV_STEP_SRC)(
        inputs=[Z, conv, W, Bc, mx.array([din], dtype=mx.int32)], grid=(k * C, 1, 1), threadgroup=_tg(k * C),
        output_shapes=[(k, C), (k, C, ks - 1)], output_dtypes=[F32, conv.dtype])
    return out[0], out[1]


def ssm_gate_step(ssm, X, Z, dt_bias, A, D, dtype):
    """One step of the state with everything around it: ssm (k, h, hd, ds), X (k, C) = [x | B | C] after the convolution,
    Z (k, din + C + h) = [z | . | dt], dt_bias / A / D (k, h) -> (new state, (y + D x) * SiLU(z) (k, din) in ``dtype``)."""
    k, h, hd, ds = ssm.shape
    n = k * h * hd
    out = _kernel("mambanest_ssm_gate", ["S", "X", "Z", "dtb", "A", "D"], ["Sout", "Y"], _SSM_GATE_SRC)(
        inputs=[ssm, X, Z, dt_bias, A, D], grid=(n, 1, 1), threadgroup=_tg(n), output_shapes=[(k, h, hd, ds), (k, h * hd)], output_dtypes=[ssm.dtype, dtype])
    return out[0], out[1]


def body_step_fused(layers, norm_f, x, states):
    """``body_step`` with the fused kernels: the same recurrence, three kernels less per layer and no half-precision
    rounding between the convolution and the state."""
    h, new = x, []
    for lay, (conv, ssm) in zip(layers, states):
        din = lay["gnorm"].shape[-1]
        Z = _apply(lay["in_proj"], _rms(h, lay["norm"])[:, None])[:, 0]
        X, new_conv = conv_step(Z, conv, lay["conv_w"], lay["conv_b"], din)
        state, y = ssm_gate_step(ssm, X, Z, lay["dt_bias"], lay["A"], lay["D"], x.dtype)
        h = h + _apply(lay["out_proj"], _rms(y, lay["gnorm"])[:, None])[:, 0]
        new.append((new_conv, state))
    return _rms(h, norm_f), new


def _rms_seq(x, w):
    """RMSNorm over sequence x (k, M, d) with per-body weight w (k, d)."""
    if x.shape[0] == 1 and w.ndim == 2:
        return mx.fast.rms_norm(x, w[0], EPS)
    if w.ndim == 1:
        return mx.fast.rms_norm(x, w, EPS)
    return mx.fast.rms_norm(x, None, EPS) * w[:, None, :]


def body_verify_m(layers, norm_f, x_seq, states):
    """Exact decode-layout batched verifier over M tokens (x_seq shape (k, M, d)).
    Streams each layer's in_proj / out_proj weights ONCE for all M tokens, steps conv_step + ssm_gate_step
    sequentially in exact float16 decode layout (100% bit-identical to M calls of body_step_fused),
    and returns `(h_out (k, M, d), states_by_offset[0..M-1])` for O(1) speculative rejection rollback."""
    h = x_seq
    M = int(x_seq.shape[1])
    L = len(layers)
    layer_states = []
    for lay, (conv, ssm) in zip(layers, states):
        din = lay["gnorm"].shape[-1]
        Z_seq = _apply(lay["in_proj"], _rms_seq(h, lay["norm"]))
        ys = []
        per_m = []
        c_cur, s_cur = conv, ssm
        for m in range(M):
            Zm = Z_seq[:, m, :]
            Xm, c_cur = conv_step(Zm, c_cur, lay["conv_w"], lay["conv_b"], din)
            s_cur, ym = ssm_gate_step(s_cur, Xm, Zm, lay["dt_bias"], lay["A"], lay["D"], h.dtype)
            ys.append(ym)
            per_m.append((c_cur, s_cur))
        Y_seq = mx.stack(ys, axis=1)
        h = h + _apply(lay["out_proj"], _rms_seq(Y_seq, lay["gnorm"]))
        layer_states.append(per_m)
    h_out = _rms_seq(h, norm_f)
    states_by_offset = [[layer_states[l][m] for l in range(L)] for m in range(M)]
    return h_out, states_by_offset


def body_verify_tree5(layers, norm_f, x_seq, states):
    """Exact decode-layout batched 2-branch tree verifier over M=5 tokens `[t0, d1_a, d2_a, d3_a, d1_b]`.
    Streams each layer's in_proj / out_proj weights ONCE for all 5 tokens (M=5 sits right on M5's flat bandwidth knee!),
    steps m=0..3 along main branch `[t0, d1_a, d2_a, d3_a]` and steps m=4 (`d1_b`, drafter's #2 token) branching directly
    from `(c0, s0)` (the exact state after `t0`). 100% bit-exact lossless rollback on both branches."""
    h = x_seq
    L = len(layers)
    layer_states = []
    for lay, (conv, ssm) in zip(layers, states):
        din = lay["gnorm"].shape[-1]
        Z_seq = _apply(lay["in_proj"], _rms_seq(h, lay["norm"]))
        Z0 = Z_seq[:, 0, :]
        X0, c0 = conv_step(Z0, conv, lay["conv_w"], lay["conv_b"], din)
        s0, y0 = ssm_gate_step(ssm, X0, Z0, lay["dt_bias"], lay["A"], lay["D"], h.dtype)
        ys = [y0]
        per_m = [(c0, s0)]
        c_cur, s_cur = c0, s0
        for m in (1, 2, 3):
            Zm = Z_seq[:, m, :]
            Xm, c_cur = conv_step(Zm, c_cur, lay["conv_w"], lay["conv_b"], din)
            s_cur, ym = ssm_gate_step(s_cur, Xm, Zm, lay["dt_bias"], lay["A"], lay["D"], h.dtype)
            ys.append(ym)
            per_m.append((c_cur, s_cur))
        Z4 = Z_seq[:, 4, :]
        X4, c4 = conv_step(Z4, c0, lay["conv_w"], lay["conv_b"], din)
        s4, y4 = ssm_gate_step(s0, X4, Z4, lay["dt_bias"], lay["A"], lay["D"], h.dtype)
        ys.append(y4)
        per_m.append((c4, s4))
        Y_seq = mx.stack(ys, axis=1)
        h = h + _apply(lay["out_proj"], _rms_seq(Y_seq, lay["gnorm"]))
        layer_states.append(per_m)
    states_by_m = [[layer_states[l][m] for l in range(L)] for m in range(5)]
    return _rms_seq(h, norm_f), states_by_m


def body_forward(layers, norm_f, x, pstates, chunk: int = 512, last_only: bool = False):
    """Many tokens through k bodies with the scan kernels. x (k, T, d); ``pstates``: per layer [conv (k, d_conv - 1, C),
    ssm (k, h, hd, ds)] in the prefill layout, updated in place. Returns the final-normed hidden states of every position
    (k, T, d), or of the last one (k, d) with ``last_only``."""
    h = x
    for lay, st in zip(layers, pstates):
        h = h + fp.mamba2_prefill(fp.rms_norm(h, lay["norm"], EPS), lay, st, chunk, EPS)
    if last_only:
        return fp.rms_norm(h[:, -1:], norm_f, EPS)[:, 0]
    return fp.rms_norm(h, norm_f, EPS)


class Sampler:
    """How the next token is drawn from the mixture. ``temperature`` 0 = the most likely token."""

    def __init__(self, temperature: float = 0.7, min_p: float = 0.05, top_k: int = 0, repetition_penalty: float = 1.15, seed: int = 0,
                 call_greedy: bool = False, call_tokens: Sequence[int] = (), frequency_penalty: float = 0.25, presence_penalty: float = 0.15) -> None:
        self.temperature, self.min_p, self.top_k, self.repetition_penalty, self.seed = float(temperature), float(min_p), int(top_k), float(repetition_penalty), int(seed)
        self.frequency_penalty, self.presence_penalty = float(frequency_penalty), float(presence_penalty)
        # ``call_greedy`` (the pi library; docs/agents/macparity.md): inside a tool call, between the two ``call_tokens``, the most
        # likely token is taken (after the repetition penalty); the text around the call is sampled as before. Off by default.
        self.call_greedy, self.call_tokens = bool(call_greedy) and len(call_tokens) == 2, tuple(int(t) for t in call_tokens)

    def new_seed(self) -> int:
        """The seed of a new session: ``seed`` >= 0 as it is; negative = a fresh one from the system (the pi library's default since
        2026-11-30: with one fixed seed a request that failed failed again on every retry, docs/agents/macparity.md section 3)."""
        self.seed_used = self.seed if self.seed >= 0 else int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF
        return self.seed_used

    def describe(self) -> str:
        if self.temperature <= 0:
            return f"greedy, repetition penalty {self.repetition_penalty:g}"
        return (f"temperature {self.temperature:g}, min-p {self.min_p:g}" + (f", top-k {self.top_k}" if self.top_k else "")
                + f", repetition penalty {self.repetition_penalty:g}") + (", greedy inside tool calls" if self.call_greedy else "")


RECENT = 256           # the tokens the repetition penalty looks back on (256 covers multi-bullet ingredient/recipe lists!)
WINDOW_RULE_MAX = 4096 # the longest a float16 state is carried by default (the training window; measured in docs/agents/mlxspeed.md)


class Engine:
    """The decode state of one conversation and everything that moves it. Token ids in, token ids out."""

    def __init__(self, head: dict, get_body: Callable[[str], dict], vocab: int, d_model: int, router=None, k: int = 4, cadence=2048,
                 weights: str = "router", window: int = 4096, stride: int = 2048, dtype: str = "float16", sampler: Optional[Sampler] = None,
                 ban: Sequence[int] = (), route_window: int = 256, seed_slot: str = "free", cache_mb: int = 256,
                 on_event: Optional[Callable[[dict], None]] = None, prefill_tokens: int = 1024, ensure: Optional[Callable[[str], bool]] = None, route_first: str = "window",
                 combiner=None, fused: Optional[bool] = None, state_dtype: Optional[str] = None, reroute_every: int = 0) -> None:
        # the fused step (see ``body_step_fused``): MAMBANEST_FUSED=0 is the step as it was; MAMBANEST_STATE=float16 keeps the
        # state in half precision (changes the numbers: docs/agents/mlxspeed.md)
        self.fused = (os.environ.get("MAMBANEST_FUSED", "1") != "0") if fused is None else bool(fused)
        # The state's precision (François, 2026-11-30). float16 where the window rule is active: the state is then rebuilt from
        # float32 (``_restart``) before it has been carried past WINDOW_RULE_MAX tokens, the length up to which float16 was
        # measured to leave the loss alone (docs/agents/mlxspeed.md). float32 wherever a state is carried further: a longer or
        # absent window (the pi libraries' "window": 0), and ``score``. ``state_dtype`` or MAMBANEST_STATE=float32|float16 override.
        self.state_choice = state_dtype or os.environ.get("MAMBANEST_STATE") or ""
        self.sdt = DTYPES[self.state_choice or ("float16" if self.fused and int(window) <= WINDOW_RULE_MAX else "float32")]
        self.head, self.get_body, self.V, self.d = head, get_body, int(vocab), int(d_model)
        self.reroute_every = int(reroute_every)
        if self.reroute_every < 0:
            raise ValueError("reroute_every must be nonnegative")
        self.router, self.k, self.cadence, self.weights = router, int(k), cadence, weights
        self.combiner = combiner                                   # chat/combiner.py: the trained per-token weights (weights "combiner")
        if weights == "auto":                                      # the combiner where there is one, else the router's own scores
            self.weights = "combiner" if combiner is not None else "router"
        if hasattr(router, "attach"):
            router.attach(self)
        self.window, self.stride, self.route_window, self.seed_slot = int(window), int(stride), int(route_window), seed_slot
        self.dt = DTYPES[dtype]
        self.sampler = sampler or Sampler()
        self.on_event = on_event or (lambda e: None)
        self.prefill_tokens = int(prefill_tokens)
        self.ensure = ensure or (lambda name: True)                # is this body on the disk (fetching it if it can be)?
        assert route_first in ("window", "prompt")
        self.route_first = route_first                             # the first choice: once the router's window (256 tokens) exists, or on the prompt
        self._ban = None
        self._grep_banned_cache: Optional[bool] = None
        banv = np.zeros(self.V, dtype=np.float32)
        banv[list(ban)] = -np.inf
        self.ban = mx.array(banv)
        self.pad_id = int(ban[0]) if len(ban) else 0                # fills the repetition window: a token that is never drawn
        mx.set_cache_limit(int(cache_mb) << 20)
        self._fns: dict = {}
        self.stats = {"decode_tokens": 0, "decode_seconds": 0.0, "prefill_tokens": 0, "prefill_seconds": 0.0, "routes": 0, "restarts": 0, "catchup_seconds": 0.0}
        self.reset()

    @property
    def ban(self):
        return self._ban

    @ban.setter
    def ban(self, value) -> None:
        self._ban = value
        self._grep_banned_cache = None

    def grep_banned(self) -> bool:
        if self._grep_banned_cache is None:
            b = self._ban
            if b is None or int(b.shape[0]) <= 200028:
                self._grep_banned_cache = False
            else:
                self._grep_banned_cache = not bool(math.isfinite(float(b[200028].item())))
        return self._grep_banned_cache

    # ── state ──────────────────────────────────────────────────────────────────────────────────────
    def reset(self) -> None:
        self.tokens: list[int] = []
        self.members: list[str] = ["seed"]
        self.logw = mx.zeros((1,), dtype=F32)
        self.stack = stack_bodies([self.get_body("seed")])
        if self._dims()[4] % 4:                                    # the fused kernels read the state four values at a time
            self.fused = False
        if not self.fused:                                         # a half-precision state needs the fused step
            assert self.state_choice != "float16", "MAMBANEST_STATE=float16 needs the fused step (MAMBANEST_FUSED=1, a state size divisible by 4)"
            self.sdt = F32
        self.states = self._zero_states(1)
        self.h = None                                              # (k, d): the hidden states after the last token read
        self.win_start = 0
        self.routed_at, self.routed_on = -1, 0                     # where the last routing happened, and how many tokens it read
        self.key = mx.random.key(self.sampler.new_seed())
        self.reset_recent()
        self.route_log: list[dict] = []
        # the combiner: which positions are scored (the assistant's tokens), what each member said about them, the seed's context
        self.scored: set[int] = set()
        self._obs: list[tuple] = []                                # (position, drawn token, members, [lp, ent, lmax] (3, M), context, log-weights): not yet checked

    def reset_recent(self) -> None:
        """Clear the prose repetition-penalty window at the start of a new user turn."""
        self.recent = mx.full((RECENT,), self.pad_id, dtype=mx.int32)
        if self.sampler.call_greedy:
            self.recent = mx.concatenate([mx.zeros((1,), dtype=mx.int32), self.recent])
        self.hist: dict[str, dict[int, tuple]] = {}
        self.ctxh: dict[int, np.ndarray] = {}
        self.cstate = None
        self.lw = None                                             # the router's log-weights of the members, normalised (the combiner's prior)
        self.comb_w: list[np.ndarray] = []                         # the combiner's weights of the tokens drawn so far (checked ones)

    @property
    def pos(self) -> int:
        return len(self.tokens)

    def _dims(self):
        lay, _ = layers_of(self.stack["flat"], self.stack["L"], self.stack["bits"], self.stack["n_lin"])
        din, nh, cdim, dconv = lay[0]["gnorm"].shape[-1], lay[0]["A"].shape[-1], lay[0]["conv_w"].shape[1], lay[0]["conv_w"].shape[2]
        return din, nh, cdim, dconv, (cdim - din) // 2

    def _zero_states(self, k: int, sdt=None) -> list:
        din, nh, cdim, dconv, ds = self._dims()
        st = [(mx.zeros((k, cdim, dconv - 1), dtype=self.dt), mx.zeros((k, nh, din // nh, ds), dtype=sdt or self.sdt)) for _ in range(self.stack["L"])]
        mx.eval(st)
        return st

    # ── pieces ─────────────────────────────────────────────────────────────────────────────────────
    def embed(self, ids: mx.array) -> mx.array:
        """Token ids (...,) -> embedding rows (..., d) in the activation dtype: rows of the output table (tied weights)."""
        arr, bits = self.head["arrays"], self.head["bits"]
        if bits:
            flat = ids.reshape(-1)
            rows = mx.dequantize(arr[0][flat], arr[1][flat], arr[2][flat], group_size=GROUP, bits=bits).astype(self.dt)
            return rows.reshape(*ids.shape, self.d)
        return arr[0][ids].astype(self.dt)

    def logits(self, h: mx.array) -> mx.array:
        """(n, d) final hidden states -> (n, V) float32 logits: one pass over the output layer."""
        arr, bits = self.head["arrays"], self.head["bits"]
        if bits:
            lg = mx.quantized_matmul(h, arr[0], arr[1], arr[2], transpose=True, group_size=GROUP, bits=bits).astype(F32)
        else:
            lg = (h @ arr[0].T).astype(F32)
        sp = self.head.get("special_fp16")
        if sp is not None:
            lg_sp = (h @ sp.T).astype(F32)
            sp_idx = mx.arange(200019, 200032, dtype=mx.int32)
            lg = lg.at[..., sp_idx].add(lg_sp - lg[..., 200019:200032])
        return lg

    def _mix(self, h, logw):
        """k hidden states -> the mixture's log-probabilities (V,) and each body's (k, V)."""
        lg = self.logits(h)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        lw = logw - mx.logsumexp(logw)
        return mx.logsumexp(lp + lw[:, None], axis=0), lp

    def _pick(self, lm, key, recent, ban_vec=None):
        """The sampler, inside the graph: (mixture log-probabilities, random key, recent tokens) -> (token, key, recent)."""
        s = self.sampler
        lm = lm + (self.ban if ban_vec is None else ban_vec)
        flag = None
        greedy_call_tok = None
        if s.call_greedy:                                         # ``recent`` then carries one more number in front: 1 inside a tool call
            flag, recent = recent[0], recent[1:]
            raw_call_lp = lm[s.call_tokens[0]]
        if s.repetition_penalty != 1.0:
            lm[recent] = lm[recent] * s.repetition_penalty        # log-probabilities are negative: times 1.15 = less likely
        fp_pen = float(getattr(s, "frequency_penalty", 0.0) or 0.0)
        pp_pen = float(getattr(s, "presence_penalty", 0.0) or 0.0)
        if fp_pen > 0.0 or pp_pen > 0.0:
            valid_rec = (recent != self.pad_id).astype(F32)
            counts = mx.zeros_like(lm).at[recent].add(valid_rec)
            lm = lm - fp_pen * counts - pp_pen * (counts > 0).astype(F32)
        # Immediate compiled 1/2/3-token BPE stutter suppression (`ClassifierClassifier...`, `.example.toml.example.toml...`).
        # Note: multiplicative penalty on log(p) near 0 (`p ~ 0.995`) is ~0 nats, so additive suppression on consecutive repeats is essential.
        pad_mx = mx.array(self.pad_id, dtype=mx.int32)
        r1, r2, r3, r4, r5 = recent[-1], recent[-2], recent[-3], recent[-4], recent[-5]
        r6, r7, r8 = recent[-6], recent[-7], recent[-8]
        rep1_hi = mx.where(r3 == r4, mx.array(1e9, dtype=F32), mx.array(64.0, dtype=F32))
        rep1_pen = mx.where((r1 != pad_mx) & (r1 == r2), mx.where(r2 == r3, rep1_hi, mx.array(6.5, dtype=F32)), mx.array(0.0, dtype=F32))
        lm = lm.at[r1].add(-rep1_pen)
        rep2_pen = mx.where((r2 != pad_mx) & (r1 != pad_mx) & (r3 == r1) & (r2 != r1), mx.where(r4 == r2, mx.array(64.0, dtype=F32), mx.array(5.5, dtype=F32)), mx.array(0.0, dtype=F32))
        lm = lm.at[r2].add(-rep2_pen)
        rep3_pen = mx.where((r3 != pad_mx) & (r4 == r1) & (r5 == r2) & (r3 != r1) & (r6 == r3) & (r7 == r4) & (r8 == r5), mx.array(12.0, dtype=F32), mx.array(0.0, dtype=F32))
        lm = lm.at[r3].add(-rep3_pen)
        if s.call_greedy:
            greedy_call_tok = mx.argmax(lm).astype(mx.int32)
        if s.temperature <= 0:
            tok = mx.argmax(lm)
        else:
            keep = lm >= (lm.max() + math.log(s.min_p)) if s.min_p > 0 else None
            if s.top_k:
                thr = mx.topk(lm, s.top_k).min()
                keep = (lm >= thr) if keep is None else (keep & (lm >= thr))
            lq = lm / s.temperature
            if keep is not None:
                lq = mx.where(keep, lq, -mx.inf)
            ks = mx.random.split(key)
            key, sub = ks[0], ks[1]
            u = mx.random.uniform(low=1e-9, high=1.0, shape=lm.shape, key=sub)
            tok = mx.argmax(lq - mx.log(-mx.log(u)))
        tok = tok.astype(mx.int32)
        if flag is not None:
            open_call_greedy = (flag == 0) & (greedy_call_tok == s.call_tokens[0]) & (raw_call_lp > mx.array(-0.693147, dtype=F32))
            tok = mx.where((flag > 0) | open_call_greedy, greedy_call_tok, tok)
            in_call_tok = (flag > 0) | (tok == s.call_tokens[0]) | (tok == s.call_tokens[1])
            rec_tok = mx.where(in_call_tok, mx.array(self.pad_id, dtype=mx.int32), tok)
            flag = mx.where(tok == s.call_tokens[0], 1, mx.where(tok == s.call_tokens[1], 0, flag)).astype(mx.int32)
            return tok, key, mx.concatenate([flag[None], recent[1:], rec_tok[None]])
        return tok, key, mx.concatenate([recent[1:], tok[None]])

    def _update_recent(self, tok, flag, recent_body):
        s = self.sampler
        if flag is not None:
            in_call_tok = (flag > 0) | (tok == s.call_tokens[0]) | (tok == s.call_tokens[1])
            rec_tok = mx.where(in_call_tok, mx.array(self.pad_id, dtype=mx.int32), tok)
            new_flag = mx.where(tok == s.call_tokens[0], 1, mx.where(tok == s.call_tokens[1], 0, flag)).astype(mx.int32)
            return mx.concatenate([new_flag[None], recent_body[1:], rec_tok[None]])
        return mx.concatenate([recent_body[1:], tok[None]])

    def _verify_pick(self, lm, cand_tok, key, recent, p_draft=None, ban_vec=None):
        """Exact Leviathan et al. speculative verification against `_pick`'s target distribution.
        Supports both deterministic greedy drafters (`p_draft=None`) and stochastic drafters (`p_draft=(V,)`).
        Returns `(accepted: bool, resampled_tok: int32, key_acc, recent_acc, key_rej, recent_rej)`."""
        s = self.sampler
        lm = lm + (self.ban if ban_vec is None else ban_vec)
        flag = None
        raw_call_lp = None
        if s.call_greedy:
            flag, recent_body = recent[0], recent[1:]
            raw_call_lp = lm[s.call_tokens[0]]
        else:
            recent_body = recent
        if s.repetition_penalty != 1.0:
            lm[recent_body] = lm[recent_body] * s.repetition_penalty
        fp_pen = float(getattr(s, "frequency_penalty", 0.0) or 0.0)
        pp_pen = float(getattr(s, "presence_penalty", 0.0) or 0.0)
        if fp_pen > 0.0 or pp_pen > 0.0:
            valid_rec = (recent_body != self.pad_id).astype(F32)
            counts = mx.zeros_like(lm).at[recent_body].add(valid_rec)
            lm = lm - fp_pen * counts - pp_pen * (counts > 0).astype(F32)
        pad_mx = mx.array(self.pad_id, dtype=mx.int32)
        r1, r2, r3, r4, r5 = recent_body[-1], recent_body[-2], recent_body[-3], recent_body[-4], recent_body[-5]
        r6, r7, r8 = recent_body[-6], recent_body[-7], recent_body[-8]
        rep1_hi = mx.where(r3 == r4, mx.array(1e9, dtype=F32), mx.array(64.0, dtype=F32))
        rep1_pen = mx.where((r1 != pad_mx) & (r1 == r2), mx.where(r2 == r3, rep1_hi, mx.array(6.5, dtype=F32)), mx.array(0.0, dtype=F32))
        lm = lm.at[r1].add(-rep1_pen)
        rep2_pen = mx.where((r2 != pad_mx) & (r1 != pad_mx) & (r3 == r1) & (r2 != r1), mx.where(r4 == r2, mx.array(64.0, dtype=F32), mx.array(5.5, dtype=F32)), mx.array(0.0, dtype=F32))
        lm = lm.at[r2].add(-rep2_pen)
        rep3_pen = mx.where((r3 != pad_mx) & (r4 == r1) & (r5 == r2) & (r3 != r1) & (r6 == r3) & (r7 == r4) & (r8 == r5), mx.array(12.0, dtype=F32), mx.array(0.0, dtype=F32))
        lm = lm.at[r3].add(-rep3_pen)

        greedy_tok = mx.argmax(lm).astype(mx.int32)
        if s.temperature <= 0:
            accepted = cand_tok == greedy_tok
            rec_acc = self._update_recent(cand_tok, flag, recent_body)
            rec_rej = self._update_recent(greedy_tok, flag, recent_body)
            return accepted, greedy_tok, key, rec_acc, key, rec_rej

        keep = lm >= (lm.max() + math.log(s.min_p)) if s.min_p > 0 else None
        if s.top_k:
            thr = mx.topk(lm, s.top_k).min()
            keep = (lm >= thr) if keep is None else (keep & (lm >= thr))
        lq = lm / s.temperature
        if keep is not None:
            lq = mx.where(keep, lq, -mx.inf)
        lse_lq = mx.logsumexp(lq, axis=-1)
        ks = mx.random.split(key, 3)
        key_next, sub_u, sub_g = ks[0], ks[1], ks[2]
        u = mx.random.uniform(shape=(), key=sub_u)
        u_g = mx.random.uniform(low=1e-9, high=1.0, shape=lm.shape, key=sub_g)
        if p_draft is not None:
            p_target = mx.exp(lq - lse_lq)
            p_cand = p_target[cand_tok]
            q_cand = p_draft[cand_tok]
            acc_stoch = (u * q_cand) < p_cand
            resid = mx.maximum(p_target - p_draft, mx.array(0.0, dtype=F32))
            resid_safe = mx.where(mx.sum(resid) > mx.array(1e-12, dtype=F32), resid, p_target)
            lq_rej = mx.where(resid_safe > mx.array(0.0, dtype=F32), mx.log(mx.maximum(resid_safe, mx.array(1e-30, dtype=F32))), -mx.inf)
            rej_stoch = mx.argmax(lq_rej - mx.log(-mx.log(u_g))).astype(mx.int32)
        else:
            p_cand = mx.exp(lq[cand_tok] - lse_lq)
            acc_stoch = u < p_cand
            lq_rej = lq.at[cand_tok].add(mx.array(-mx.inf, dtype=F32))
            rej_stoch = mx.argmax(lq_rej - mx.log(-mx.log(u_g))).astype(mx.int32)
            rej_stoch = mx.where(p_cand >= mx.array(0.999999, dtype=F32), cand_tok, rej_stoch)

        if flag is not None:
            open_call_greedy = (flag == 0) & (greedy_tok == s.call_tokens[0]) & (raw_call_lp > mx.array(-0.693147, dtype=F32))
            force_greedy = (flag > 0) | open_call_greedy
            accepted = mx.where(force_greedy, cand_tok == greedy_tok, acc_stoch)
            rej_tok = mx.where(force_greedy, greedy_tok, rej_stoch)
        else:
            accepted = acc_stoch
            rej_tok = rej_stoch

        rec_acc = self._update_recent(cand_tok, flag, recent_body)
        rec_rej = self._update_recent(rej_tok, flag, recent_body)
        return accepted, rej_tok, key_next, rec_acc, key_next, rec_rej

    def _stats(self, rows: mx.array, targets: np.ndarray, chunk: int = 256) -> tuple:
        """rows (k, s, d) final hidden states, targets (s,) the tokens they predict -> (lp, ent, lmax) each (k, s) float32 numpy:
        each body's log-probability of the true token, the entropy of its prediction and its top log-probability."""
        k, s = rows.shape[0], rows.shape[1]
        out = [np.zeros((k, s), np.float32) for _ in range(3)]
        tg = mx.array(np.asarray(targets, dtype=np.int32))
        for j in range(k):
            for a in range(0, s, chunk):
                lg = self.logits(rows[j, a:a + chunk])
                lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
                res = (mx.take_along_axis(lp, tg[a:a + chunk, None], axis=-1)[:, 0], -(mx.exp(lp) * lp).sum(-1), lp.max(-1))
                mx.eval(*res)
                for o, r in zip(out, res):
                    o[j, a:a + chunk] = np.array(r)
        return tuple(out)

    def _comb_on(self) -> bool:
        return self.combiner is not None and self.weights == "combiner" and len(self.members) > 1 and self.members[0] == "seed"

    def _fn(self, name: str):
        """The compiled functions of the current shape (k bodies, their precision, the sampler's settings)."""
        s, st = self.sampler, self.stack
        sig = (name, st["k"], st["L"], st["bits"], st["n_lin"], s.temperature, s.min_p, s.top_k, s.repetition_penalty,
               getattr(s, "frequency_penalty", 0.0), getattr(s, "presence_penalty", 0.0), id(self.combiner), self.fused, s.call_greedy, id(self.ban))
        if sig in self._fns:
            return self._fns[sig]
        L, bits, n_lin, k = st["L"], st["bits"], st["n_lin"], st["k"]
        nw = len(st["flat"])

        def advance(tok, *a):
            layers, norm_f = layers_of(a[:nw], L, bits, n_lin)
            flat = a[nw:]
            x = mx.broadcast_to(self.embed(tok)[None], (k, self.d))
            if self.fused:
                h, new = body_step_fused(layers, norm_f, x, [(flat[2 * i], flat[2 * i + 1]) for i in range(L)])
            else:
                h, new = body_step(layers, norm_f, x, [(flat[2 * i], flat[2 * i + 1]) for i in range(L)])
            return (h, *[t for pair in new for t in pair])

        def first(h, logw, key, recent):
            lm, _ = self._mix(h, logw)
            return self._pick(lm, key, recent)

        def step(tok, logw, key, recent, *a):
            out = advance(tok, *a)
            tok2, key2, recent2 = first(out[0], logw, key, recent)
            return (tok2, key2, recent2, *out)

        def score(tok, target, logw, *a):
            out = advance(tok, *a)
            lm, lp = self._mix(out[0], logw)
            return (lm[target], lp[:, target], *out)

        comb = self.combiner

        def cfirst(h, key, recent, *cs):
            """The combiner's draw: each body's distribution, the members' features and scores, the mixture, the token, and
            the combiner's state after it. Returns (token, key, recent, *state (5), [lp, ent, lmax] (3, k), context, log-weights)."""
            lg = self.logits(h)
            lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
            ent, lmax = -(mx.exp(lp) * lp).sum(-1), lp.max(-1)
            sc, gh2, c = comb.mx_scores(list(cs), ent, lmax, h[0])
            logw = sc - mx.logsumexp(sc)
            lm = mx.logsumexp(lp + logw[:, None], axis=0)
            tok, key2, recent2 = self._pick(lm, key, recent)
            lp_tok = mx.take(lp, tok, axis=1)
            cs2 = comb.mx_observe(list(cs), gh2, lp_tok, lmax)
            return (tok, key2, recent2, *cs2, mx.stack([lp_tok, ent, lmax]), c, logw)

        def cstep(tok, key, recent, *a):
            out = advance(tok, *a[5:])
            return (*cfirst(out[0], key, recent, *a[:5]), *out)

        fn = mx.compile({"advance": advance, "first": first, "step": step, "score": score, "cfirst": cfirst, "cstep": cstep}[name])
        self._fns[sig] = fn
        return fn

    def _flat_states(self) -> list:
        return [t for pair in self.states for t in pair]

    def _set_flat(self, flat) -> None:
        self.states = [(flat[2 * i], flat[2 * i + 1]) for i in range(self.stack["L"])]

    def _prefill(self, stack: dict, ids: Sequence[int], states: Optional[list] = None, want=None, ctx_first: bool = False, rows_of=None):
        """``ids`` through the k bodies of ``stack`` from ``states`` (None = empty). Returns (last hidden (k, d), states).
        ``want``: indices i (1 <= i < len(ids)) of tokens whose prediction is wanted (from the hidden state at i - 1): then a
        third value {"lp", "ent", "lmax": (len(rows_of), n) numpy for the bodies ``rows_of`` (default all), "ctx": (n, dims)
        the combiner's context from body 0 with ``ctx_first``}. Each wanted body costs a pass over the output layer per token."""
        k = stack["k"]
        layers, norm_f = layers_of(stack["flat"], stack["L"], stack["bits"], stack["n_lin"])
        if states is None:
            din, nh, cdim, dconv, ds = self._dims()
            pst = [[mx.zeros((k, dconv - 1, cdim), dtype=self.dt), mx.zeros((k, nh, din // nh, ds), dtype=F32)] for _ in range(stack["L"])]
        else:
            pst = [[mx.swapaxes(c, 1, 2), s.astype(F32)] for c, s in states]
        t0 = time.perf_counter()
        h = None
        pred = None if want is None else np.asarray(want, dtype=np.int64) - 1
        parts = []
        for i in range(0, len(ids), self.prefill_tokens):
            part = mx.array(np.asarray(ids[i:i + self.prefill_tokens], dtype=np.int32))
            x = mx.broadcast_to(self.embed(part)[None], (k, part.shape[0], self.d))
            sel = None if pred is None else pred[(pred >= i) & (pred < i + part.shape[0])] - i
            if sel is None or not sel.size:
                h = body_forward(layers, norm_f, x, pst, last_only=True)
                mx.eval(h, pst)
                continue
            hs = body_forward(layers, norm_f, x, pst)
            h = hs[:, -1]
            mx.eval(h, pst)
            si = mx.array(sel.astype(np.int32))
            rows = hs[:, si] if rows_of is None else hs[mx.array(np.asarray(rows_of, dtype=np.int32))][:, si]
            st = self._stats(rows, np.asarray(ids, dtype=np.int64)[sel + i + 1])
            c = self.combiner.context(np.array(hs[0, si].astype(F32))) if (ctx_first and self.combiner is not None) else None
            parts.append((st, c))
            del hs, rows
        self.stats["prefill_tokens"] += len(ids) * k
        self.stats["prefill_seconds"] += time.perf_counter() - t0
        out_states = [(mx.swapaxes(c, 1, 2), s.astype(self.sdt)) for c, s in pst]
        if self.sdt != F32:
            mx.eval(out_states)
        if want is None:
            return h, out_states
        n, kw = len(pred), (k if rows_of is None else len(rows_of))
        got = {"lp": np.concatenate([p[0][0] for p in parts], axis=1) if parts else np.zeros((kw, 0), np.float32),
               "ent": np.concatenate([p[0][1] for p in parts], axis=1) if parts else np.zeros((kw, 0), np.float32),
               "lmax": np.concatenate([p[0][2] for p in parts], axis=1) if parts else np.zeros((kw, 0), np.float32),
               "ctx": np.concatenate([p[1] for p in parts]) if parts and parts[0][1] is not None else None}
        assert got["lp"].shape[1] == n, (got["lp"].shape, n)
        return h, out_states, got

    # ── the combiner's memory ──────────────────────────────────────────────────────────────────────
    def _record(self, pos: int, tok, obs, ctx, logw) -> None:
        self._obs.append((pos, tok, tuple(self.members), obs, ctx, logw))

    def _materialize(self) -> bool:
        """Move the recorded draws into the history. A draw whose token is in the text at its position is kept (and the
        position is scored); one whose position holds another token is dropped; one past the text waits. Returns True when a
        draw was dropped or is still waiting: then the combiner's running state holds a token the text does not."""
        keep, bad = [], False
        for rec in self._obs:
            pos, tok, members, obs, ctx, logw = rec
            if pos >= len(self.tokens):
                keep.append(rec)
                bad = True
                continue
            if int(tok.item()) != self.tokens[pos]:
                bad = True
                continue
            o = np.array(obs)
            for j, m in enumerate(members):
                self.hist.setdefault(m, {})[pos] = (float(o[0, j]), float(o[1, j]), float(o[2, j]))
            if ctx.size:
                self.ctxh[pos] = np.array(ctx)
            self.comb_w.append(np.exp(np.array(logw)))
            self.scored.add(pos)
        self._obs = keep
        return bad

    def _need(self) -> list[int]:
        """The scored positions the combiner reads in the current window (each predicted from the state of the position before)."""
        return sorted(p for p in self.scored if self.win_start < p < self.pos)

    def _missing(self, names: Sequence[str], need: Sequence[int]) -> list[str]:
        out = [m for m in names if any(p not in self.hist.get(m, {}) for p in need)]
        if "seed" in names and "seed" not in out and self.combiner is not None and self.combiner.ctx_dims and any(p not in self.ctxh for p in need):
            out.append("seed")
        return out

    def _put_hist(self, names: Sequence[str], need: Sequence[int], got: dict) -> None:
        for j, m in enumerate(names):
            hm = self.hist.setdefault(m, {})
            for i, p in enumerate(need):
                hm[p] = (float(got["lp"][j, i]), float(got["ent"][j, i]), float(got["lmax"][j, i]))
        if got.get("ctx") is not None:                             # the seed's context (body 0 of the read, the seed)
            for i, p in enumerate(need):
                self.ctxh[p] = got["ctx"][i]

    def _history(self, names: Sequence[str]) -> None:
        """What ``names`` say about the scored tokens of the window, read now from the window's start."""
        need = self._need()
        names = sorted(names, key=lambda m: m != "seed")
        if not need or not names:
            return
        ctx = self.tokens[self.win_start:]
        _, _, got = self._prefill(stack_bodies([self.get_body(m) for m in names]), ctx, want=[p - self.win_start for p in need], ctx_first=names[0] == "seed")
        self._put_hist(names, need, got)

    def _comb_rebuild(self) -> None:
        """The combiner's state at the current position: its features and its recurrent state run over the scored tokens of the
        window, from what each member said about them (as the grid ran it over a segment from the segment's start)."""
        if not self._comb_on():
            self.cstate = None
            return
        t0 = time.perf_counter()
        self._materialize()
        self._obs = []
        need = self._need()
        lack = self._missing(self.members, need)
        if lack:
            self._history(lack)
        for d in list(self.hist.values()) + [self.ctxh]:                 # forget what is before the window
            for p in [p for p in d if p <= self.win_start]:
                del d[p]
        M = len(self.members)
        lp, ent, lmax = (np.zeros((len(need), M)) for _ in range(3))
        for j, m in enumerate(self.members):
            hm = self.hist[m] if need else {}
            for i, p in enumerate(need):
                lp[i, j], ent[i, j], lmax[i, j] = hm[p]
        ctx = np.stack([self.ctxh[p] for p in need]) if need and self.combiner.ctx_dims else np.zeros((len(need), self.combiner.ctx_dims), np.float32)
        lw = self.lw if self.lw is not None and len(self.lw) == M else np.full(M, -math.log(M))
        _, st = self.combiner.sequence(lp, ent, lmax, lw, ctx)
        self.cstate = self.combiner.mx_state(st)
        mx.eval(self.cstate)
        self.stats["combiner_rebuild_seconds"] = self.stats.get("combiner_rebuild_seconds", 0.0) + time.perf_counter() - t0
        self.stats["combiner_rebuilds"] = self.stats.get("combiner_rebuilds", 0) + 1

    def _comb_check(self) -> None:
        """Before a draw: the combiner's state must match the text (a drawn token that was not kept, a turn read since)."""
        if not self._comb_on():
            self.cstate = None
            return
        if self.cstate is None or self._materialize():
            self._comb_rebuild()

    # ── the window and the routing ─────────────────────────────────────────────────────────────────
    def window_start(self, pos: int) -> int:
        """Where the state of position ``pos`` started from empty: 0 inside the first window, then the last restart minus one stride."""
        if pos < self.window:
            return 0
        return ((pos - self.window) // self.stride) * self.stride + self.window - self.stride

    def route_due(self, pos: int, turn_start: bool = False) -> bool:
        if self.k <= 1 or self.router is None or pos == 0:
            return False
        if self.reroute_every:
            from pi_harness.runtime.routing import routing_due
            return routing_due(pos, self.routed_at, self.cadence, self.reroute_every, turn_start)
        if self.routed_at < 0:                                     # the first choice. "window" is the measured convention (the seed
            return (turn_start and self.route_first == "prompt") or pos >= self.route_window   # alone until 256 tokens exist)
        if self.routed_on < self.route_window and pos >= self.route_window and self.cadence != "once":
            return True                                            # the first choice read less than the router's window: choose again
        if self.cadence == "once":
            return False
        if self.cadence == "turn":
            return turn_start and pos > self.routed_at
        return pos // int(self.cadence) > self.routed_at // int(self.cadence)

    def _boundary(self, pos: int) -> bool:
        """Does something other than a plain decode step have to happen before the token at index ``pos`` is drawn?"""
        if pos >= self.window and (pos - self.window) % self.stride == 0:
            return True
        return self.route_due(pos) if self.reroute_every else pos % 256 == 0 and self.route_due(pos)

    def choose(self, pos: int) -> tuple[list[str], np.ndarray, dict]:
        """The router's members for the text before ``pos`` and their log-weights."""
        if getattr(self.router, "reads_window", False):            # the Mamba router reads the window from its start, as it read a segment
            read = self.tokens[self.win_start:pos]
        else:
            read = self.tokens[max(0, pos - self.route_window):pos]
        names, scores = self.router.scores(read)
        order = np.argsort(-scores, kind="stable")
        if self.seed_slot == "forced":
            order = [0] + [int(i) for i in order if i != 0]
        pick, passed = [], []
        missing_to_fetch = []
        have_fn = getattr(self, "have_body", None)
        for i in order:                                            # scan up to k missing bodies so we can fetch them in parallel!
            if len(pick) + len(missing_to_fetch) >= self.k or not np.isfinite(scores[int(i)]):
                break
            nm = names[int(i)]
            if nm == "seed" or nm in self.members or (callable(have_fn) and have_fn(nm)):
                pick.append(int(i))
            else:
                missing_to_fetch.append(int(i))
        if missing_to_fetch:
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(missing_to_fetch)) as pool:
                ok_map = dict(zip(missing_to_fetch, pool.map(lambda idx: self.ensure(names[idx]), missing_to_fetch)))
            # Re-walk in exact score order so any fallback if a body fails preserves ranking
            pick, passed = [], []
            for i in order:
                if len(pick) >= self.k or not np.isfinite(scores[int(i)]):
                    break
                nm = names[int(i)]
                ok = True if (nm == "seed" or nm in self.members or (callable(have_fn) and have_fn(nm))) else (
                    ok_map[int(i)] if int(i) in ok_map else self.ensure(nm)
                )
                if ok:
                    pick.append(int(i))
                else:
                    passed.append(nm)
        members = [names[i] for i in pick]
        z = scores[pick].astype(np.float64)
        logw = z - z.max() if self.weights in ("router", "combiner") else np.zeros(len(pick))
        w = np.exp(logw - np.log(np.exp(logw).sum()))
        return members, logw.astype(np.float32), {"pos": pos, "read": len(read), "members": members, "weights": [round(float(x), 3) for x in w], "passed_over": passed}

    def _set_lw(self, logw) -> None:
        z = np.asarray(logw, dtype=np.float64)
        self.lw = (z - z.max() - np.log(np.exp(z - z.max()).sum())).astype(np.float32)

    def set_members(self, members: Sequence[str], logw, info: Optional[dict] = None, rebuild_all: bool = False) -> None:
        """Change the bodies in the mixture. A body that stays keeps its state; a new one reads the current window from
        the window's start (``rebuild_all``: every body does, as at a window restart)."""
        t0 = time.perf_counter()
        old = {m: i for i, m in enumerate(self.members)}
        new_stack = stack_bodies([self.get_body(m) for m in members])
        ctx = self.tokens[self.win_start:]
        fresh = [m for m in members if m not in old or rebuild_all]
        rows_h, rows_st = {}, {}
        comb = self.combiner is not None and self.weights == "combiner" and len(members) > 1 and members[0] == "seed"
        if comb:
            self._materialize()
        need = self._need() if comb else []
        if fresh and ctx:
            sub = stack_bodies([self.get_body(m) for m in fresh]) if len(fresh) < len(members) else new_stack
            lack = self._missing(fresh, need) if need else []
            if lack:                                               # the new bodies' view of the scored tokens, from the same read
                h, st, got = self._prefill(sub, ctx, want=[p - self.win_start for p in need], ctx_first=fresh[0] == "seed" and "seed" in lack,
                                           rows_of=[fresh.index(m) for m in lack])
                self._put_hist(lack, need, got)
            else:
                h, st = self._prefill(sub, ctx)
            for j, m in enumerate(fresh):
                rows_h[m], rows_st[m] = h[j], [(c[j], s[j]) for c, s in st]
        zero = None
        hs, sts = [], []
        for m in members:
            if m in rows_h:
                hs.append(rows_h[m]); sts.append(rows_st[m])
            elif m in old and not rebuild_all:
                i = old[m]
                hs.append(self.h[i] if self.h is not None else None); sts.append([(c[i], s[i]) for c, s in self.states])
            else:                                                  # no text yet: an empty state
                if zero is None:
                    zero = self._zero_states(1)
                hs.append(None); sts.append([(c[0], s[0]) for c, s in zero])
        self.stack, self.members = new_stack, list(members)
        self.states = [(mx.stack([st[l][0] for st in sts]), mx.stack([st[l][1] for st in sts])) for l in range(new_stack["L"])]
        self.h = mx.stack(hs) if all(x is not None for x in hs) else None
        self.logw = mx.array(np.asarray(logw, dtype=np.float32))
        self._set_lw(logw)
        mx.eval(self.states, self.logw, *([self.h] if self.h is not None else []))
        self._comb_rebuild()
        dt = time.perf_counter() - t0
        self.stats["catchup_seconds"] += dt
        if info is not None:
            info = dict(info, new=[m for m in fresh if m not in old], seconds=round(dt, 3), caught_up_tokens=len(ctx) if fresh else 0)
            self.route_log.append(info)
            self.on_event(dict(info, event="route"))

    def reroute(self, turn_start: bool = False, force: bool = False) -> bool:
        """Ask the router when it is due. Returns True when it was asked."""
        if not (force or self.route_due(self.pos, turn_start)) or self.router is None or self.k <= 1:
            return False
        members, logw, info = self.choose(self.pos)
        self.routed_at, self.routed_on = self.pos, info["read"]
        self.stats["routes"] += 1
        if members == self.members:
            self.logw = mx.array(logw)
            self._set_lw(logw)
            self._comb_rebuild()                                   # the prior changed: the combiner reads the window again
            info = dict(info, new=[], seconds=0.0, caught_up_tokens=0)
            self.route_log.append(info)
            self.on_event(dict(info, event="route"))
        else:
            self.set_members(members, logw, info)
        return True

    def _restart(self) -> None:
        """The periodic catch-up: every body's state rebuilt from empty over the last stride of tokens."""
        t0 = time.perf_counter()
        self.win_start = self.window_start(self.pos)
        need, lack = [], []
        if self._comb_on():
            self._materialize()
            need = self._need()
            lack = self._missing(self.members, need)
        if lack:                                                   # a member without a view of some scored token: read it in the same pass
            self.h, self.states, got = self._prefill(self.stack, self.tokens[self.win_start:], want=[p - self.win_start for p in need],
                                                     ctx_first=self.members[0] == "seed" and "seed" in lack, rows_of=[self.members.index(m) for m in lack])
            self._put_hist(lack, need, got)
        else:
            self.h, self.states = self._prefill(self.stack, self.tokens[self.win_start:])
        self._comb_rebuild()
        self.stats["restarts"] += 1
        dt = time.perf_counter() - t0
        self.stats["catchup_seconds"] += dt
        self.on_event({"event": "restart", "pos": self.pos, "window_start": self.win_start, "seconds": round(dt, 3)})

    def _at_boundary(self, turn_start: bool = False) -> None:
        """What is due at the current position, in order: the window restart, then the router."""
        if self.window_start(self.pos) != self.win_start:
            if self.route_due(self.pos, turn_start):               # both at once: choose first, then every body reads the new window
                members, logw, info = self.choose(self.pos)
                self.routed_at, self.routed_on = self.pos, info["read"]
                self.stats["routes"] += 1
                self.win_start = self.window_start(self.pos)
                self.set_members(members, logw, info, rebuild_all=True)
                self.stats["restarts"] += 1
                self.on_event({"event": "restart", "pos": self.pos, "window_start": self.win_start, "seconds": self.route_log[-1]["seconds"]})
            else:
                self._restart()
        else:
            self.reroute(turn_start)

    # ── reading and writing ────────────────────────────────────────────────────────────────────────
    def feed(self, ids: Sequence[int], scored: Optional[Sequence[bool]] = None) -> None:
        """Read tokens (a prompt, a turn). The state after them is the same as if they had been decoded one by one.
        ``scored``: which of them are the assistant's (the combiner reads those only; see chat/combiner.py)."""
        ids = [int(i) for i in ids]
        if not ids:
            return
        if scored is not None:
            self.scored.update(len(self.tokens) + i for i, s in enumerate(scored) if s)
        self.tokens.extend(ids)
        if self.window_start(self.pos) != self.win_start:          # the span crossed a restart: only the last one matters
            self._at_boundary()
        else:
            self.h, self.states = self._prefill(self.stack, ids, self.states)

    def generate(self, max_new: int = 512, stop: Sequence[int] = (), turn_start: bool = True) -> Iterator[int]:
        """Draw tokens one by one. A stop token is yielded and not read: the caller feeds it with what follows.
        Step t + 1 is queued before token t is read (the mlx-lm pattern), except across a window restart or a re-route."""
        assert self.h is not None, "feed a prompt first"
        stop = set(int(s) for s in stop)
        if self.route_due(self.pos, turn_start):
            self.reroute(turn_start)
        tok = self._draw_first()
        n = 0
        t_last = time.perf_counter()
        while n < max_new:
            if self._boundary(self.pos + 1):                        # the token must be known before the state can be rebuilt
                t = int(tok.item())
                n += 1
                self._count(t_last); t_last = time.perf_counter()
                yield t
                if t in stop or n >= max_new:
                    if t not in stop:
                        self._consume(t)
                    return
                self._consume(t)
                t_last = time.perf_counter()                        # the catch-up is timed apart (stats["catchup_seconds"])
                tok = self._draw_first()
                continue
            comb = self.cstate is not None
            if comb:                                                # the combiner's weights, token by token
                nxt = self._fn("cstep")(tok, self.key, self.recent, *self.cstate, *self.stack["flat"], *self._flat_states())
            else:
                nxt = self._fn("step")(tok, self.logw, self.key, self.recent, *self.stack["flat"], *self._flat_states())
            mx.async_eval(*nxt)
            t = int(tok.item())
            n += 1
            self._count(t_last); t_last = time.perf_counter()
            if t in stop:
                yield t
                return
            self.tokens.append(t)                                    # read before it is shown: a caller that stops listening
            self.scored.add(len(self.tokens) - 1)                    # leaves the state after the last shown token
            if comb:
                tok, self.key, self.recent, self.cstate = nxt[0], nxt[1], nxt[2], list(nxt[3:8])
                self._record(self.pos, tok, nxt[8], nxt[9], nxt[10])
                self.h = nxt[11]
                self._set_flat(nxt[12:])
            else:
                tok, self.key, self.recent, self.h = nxt[0], nxt[1], nxt[2], nxt[3]
                self._set_flat(nxt[4:])
            yield t
        # the budget ran out: ``tok`` was drawn and not shown; the state stands after the last shown token

    def _draw_first(self):
        """A token drawn from the hidden states of the last token read (after a prompt, a restart or a re-route)."""
        self._comb_check()
        if self.sampler.call_greedy:                               # is the text read so far inside a tool call? (a drawn token that was never read may have moved the mark)
            inside, (a, b) = 0, self.sampler.call_tokens
            for t in reversed(self.tokens[-4096:]):
                if t == b:
                    break
                if t == a:
                    inside = 1
                    break
            self.recent = mx.concatenate([mx.array([inside], dtype=mx.int32), self.recent[1:]])
        if self.cstate is not None:
            out = self._fn("cfirst")(self.h, self.key, self.recent, *self.cstate)
            tok, self.key, self.recent, self.cstate = out[0], out[1], out[2], list(out[3:8])
            self._record(self.pos, tok, out[8], out[9], out[10])
            mx.async_eval(tok, self.key, self.recent, *self.cstate, out[8], out[9], out[10])
            return tok
        tok, self.key, self.recent = self._fn("first")(self.h, self.logw, self.key, self.recent)
        mx.async_eval(tok, self.key, self.recent)
        return tok

    def _count(self, t_last: float) -> None:
        self.stats["decode_tokens"] += 1
        self.stats["decode_seconds"] += time.perf_counter() - t_last

    def _consume(self, t: int) -> None:
        """Read one token outside the pipelined loop and do what is due after it."""
        self.tokens.append(t)
        self.scored.add(len(self.tokens) - 1)
        if self.window_start(self.pos) != self.win_start:
            self._at_boundary()
        else:
            out = self._fn("advance")(mx.array(t, dtype=mx.int32), *self.stack["flat"], *self._flat_states())
            self.h = out[0]
            self._set_flat(out[1:])
            mx.eval(self.h, self.states)
            self.reroute()

    # ── scoring (parity and tests) ─────────────────────────────────────────────────────────────────
    def score(self, ids: Sequence[int], how: str = "prefill", chunk: int = 128) -> dict:
        """Per-token losses of a document read from an empty state with the current members and weights, the window rule
        off: ``{"mix": (T - 1,), "members": (k, T - 1)}`` (element t = the loss of token t + 1). ``how``: "prefill" (the
        scan kernels) or "step" (the decode recurrence)."""
        ids = [int(i) for i in ids]
        k = self.stack["k"]
        mix, per = [], []
        if how == "step":
            fn = self._fn("score")
            flat = [t for pair in self._zero_states(k, F32) for t in pair]   # the state is carried over the whole document: float32
            for t in range(len(ids) - 1):
                out = fn(mx.array(ids[t], dtype=mx.int32), mx.array(ids[t + 1], dtype=mx.int32), self.logw, *self.stack["flat"], *flat)
                mx.eval(*out)
                mix.append(-out[0]); per.append(-out[1])
                flat = list(out[3:])
            return {"mix": np.array(mx.stack(mix)), "members": np.array(mx.stack(per, axis=1))}
        layers, norm_f = layers_of(self.stack["flat"], self.stack["L"], self.stack["bits"], self.stack["n_lin"])
        din, nh, cdim, dconv, ds = self._dims()
        pst = [[mx.zeros((k, dconv - 1, cdim), dtype=self.dt), mx.zeros((k, nh, din // nh, ds), dtype=F32)] for _ in range(self.stack["L"])]
        lw = self.logw - mx.logsumexp(self.logw)
        for i in range(0, len(ids) - 1, chunk):
            part = ids[i:i + chunk + 1]
            x_ids, y = mx.array(np.asarray(part[:-1], dtype=np.int32)), mx.array(np.asarray(part[1:], dtype=np.int32))
            x = mx.broadcast_to(self.embed(x_ids)[None], (k, x_ids.shape[0], self.d))
            h = body_forward(layers, norm_f, x, pst)                                 # (k, T, d)
            lps = []
            for j in range(k):                                                       # one body at a time: (T, V) float32 is large
                lg = self.logits(h[j])
                lps.append(mx.take_along_axis(lg - mx.logsumexp(lg, axis=-1, keepdims=True), y[:, None], axis=-1)[:, 0])
                mx.eval(lps[-1])
            lp = mx.stack(lps)                                                       # (k, T)
            mix.append(-mx.logsumexp(lp + lw[:, None], axis=0)); per.append(-lp)
            mx.eval(mix[-1], per[-1], pst)
        return {"mix": np.array(mx.concatenate(mix)), "members": np.array(mx.concatenate(per, axis=1))}

    def tokens_per_second(self) -> float:
        s = self.stats
        return s["decode_tokens"] / s["decode_seconds"] if s["decode_seconds"] > 0 else 0.0


def body_bytes(b: dict) -> int:
    return sum(a.nbytes for v in b.values() for a in (v if isinstance(v, tuple) else (v,)) if isinstance(a, mx.array))


class BodyCache:
    """Loaded bodies, the most recently used kept in memory (60 MB each at int6, 41 MB at int4): at most ``keep`` of them, or,
    with ``budget_mb``, as many as fit in that many megabytes (the experts the router picks most can then be loaded at the
    start with ``preload``: a pick of a resident expert reads nothing from the disk). A resident body that is not among the
    current members is not touched by a decode step."""

    def __init__(self, path_of: Callable[[str], str], dtype: str = "float16", keep: int = 12, budget_mb: float = 0.0) -> None:
        self.path_of, self.dt, self.keep = path_of, DTYPES[dtype], int(keep)
        self.budget = int(float(budget_mb) * 1e6)
        self.bodies: OrderedDict[str, dict] = OrderedDict()
        self.sizes: dict[str, int] = {}
        self.loads: list[tuple[str, float]] = []

    def resident_bytes(self) -> int:
        return sum(self.sizes.values())

    def _trim(self) -> None:
        while len(self.bodies) > 1 and (self.resident_bytes() > self.budget if self.budget else len(self.bodies) > self.keep):
            name, _ = self.bodies.popitem(last=False)
            del self.sizes[name]

    def __call__(self, name: str) -> dict:
        if name in self.bodies:
            self.bodies.move_to_end(name)
            return self.bodies[name]
        t0 = time.perf_counter()
        b = load_body(self.path_of(name), self.dt)
        self.loads.append((name, time.perf_counter() - t0))
        self.bodies[name] = b
        self.sizes[name] = body_bytes(b)
        self._trim()
        return b

    def preload(self, names: Sequence[str], size_of: Callable[[str], int]) -> dict:
        """Load ``names`` (most likely first) until the budget is full; the most likely end up the most recently used.
        ``size_of``: the bytes a body will take (its file's size is close). Returns what was done."""
        t0 = time.perf_counter()
        take, total = [], self.resident_bytes()
        for n in names:
            if n in self.bodies:
                continue
            sz = int(size_of(n))
            if total + sz > self.budget:
                break
            take.append(n)
            total += sz
        for n in reversed(take):
            self(n)
        return {"loaded": len(take), "resident": len(self.bodies), "resident_MB": round(self.resident_bytes() / 1e6), "seconds": round(time.perf_counter() - t0, 2)}
