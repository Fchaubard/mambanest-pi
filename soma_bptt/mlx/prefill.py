"""Fast prefill of SOMA assembly bodies in MLX (spec v1.0): k bodies batched on the leading axis, a prompt chunk of T tokens.

Three pieces, each exact against the reference path (``soma_bptt/tests/test_mlx_prefill.py``):

* ``ssd_prefill``: the Mamba-2 selective scan as three Metal kernels (``mx.fast.metal_kernel``) instead of mlx-lm's chunked SSD
  (``ssm_attn`` materialises (b, h, chunk, chunk) surrogate-attention tensors and runs a Python loop of ~20 ops per chunk).
  Pass 1 scans every chunk of ``chunk`` tokens from a zero state (parallel over bodies × heads × chunks, the (hd, ds) state of
  one head in the registers of 256 threads, fp32) and writes the chunk's local end state; pass 2 is the inter-chunk recurrence
  (one thread per state element, a loop over the chunks); pass 3 rescans every chunk from its exact initial state and writes y.
  No (chunk, chunk) tensor is ever built; the only scratch is 2 × (b, nchunks, h, hd, ds) fp32.
* ``swa_prefill``: the sliding-window attention block (``soma_bptt/model/swa.py`` semantics: ring of the last W keys oldest first,
  unwritten slots invisible, learned sink key with a zero value) as block-sparse attention: each block of ``block`` queries
  attends to the sink + the W keys before the block + the block itself (blocks of 512), through one fused ``mx.fast.scaled_dot_product_attention``
  with a (block, 1 + W + block) boolean mask. Work is O(T · (W + block)); no (T, T) or (T, W + T) mask is built.
* ``body_prefill``: the whole body (RMSNorm → mixer → residual) for a chunk, returning only the last position's hidden state per body
  (logits are needed for the last token only) and the carried states, so the bench and ``assembly_decode.py`` can ingest a prompt
  chunk by chunk with bounded memory.

The depthwise causal conv, the dt softplus, the gate and the norms are ``mx.compile``d elementwise chains.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache

os.environ.setdefault("MLX_METAL_GPU_ARCH", "applegpu_g16g")   # M5 NAX GEMM kernels do not compile under mlx 0.32 (bench/mac_bench.py)
import mlx.core as mx  # noqa: E402

__all__ = ["ssd_prefill", "swa_prefill", "mamba2_prefill", "gdn_prefill", "body_prefill", "causal_conv_silu", "rms_norm"]


# ── small compiled elementwise pieces ──────────────────────────────────────────────────────────────
@lru_cache(maxsize=None)
def _ones(d, dtype):
    return mx.ones((d,), dtype=dtype)


def rms_norm(x, w, eps):
    """RMSNorm with a per-body weight w (k, d) over x (k, T, d): the bench/decoder arithmetic (normalise in fp32, cast to x.dtype,
    then scale by w) through the fused kernel (``mx.fast.rms_norm`` takes a 1-D weight, so the per-body scale is a second op)."""
    return mx.fast.rms_norm(x, _ones(x.shape[-1], x.dtype), eps) * w[:, None, :]


@mx.compile
def _conv_taps4(x0, x1, x2, x3, w, b):
    acc = b[:, None, :] + x0 * w[:, None, :, 0] + x1 * w[:, None, :, 1] + x2 * w[:, None, :, 2] + x3 * w[:, None, :, 3]
    return acc * mx.sigmoid(acc)


def causal_conv_silu(xBC, conv_state, w, b):
    """Depthwise causal conv (taps dconv) + SiLU over xBC (k, T, C) with the carried state (k, dconv-1, C) (oldest first).
    w (k, C, dconv), b (k, C). Returns (y (k, T, C), new state (k, dconv-1, C))."""
    k, T, C = xBC.shape
    dconv = w.shape[-1]
    xt = mx.concatenate([conv_state, xBC], axis=1)                                   # (k, dconv-1+T, C)
    new_state = xt[:, -(dconv - 1):]
    if dconv == 4:
        y = _conv_taps4(xt[:, 0:T], xt[:, 1:T + 1], xt[:, 2:T + 2], xt[:, 3:T + 3], w, b)
    else:
        acc = b[:, None, :]
        for j in range(dconv):
            acc = acc + xt[:, j:j + T] * w[:, None, :, j]
        y = acc * mx.sigmoid(acc)
    return y, new_state


@mx.compile
def _softplus_dt(dtr, dt_bias):
    return mx.logaddexp(dtr.astype(mx.float32) + dt_bias[:, None, :], 0.0)


@mx.compile
def _gate(y, z):
    return y * (z * mx.sigmoid(z))


# ── the Mamba-2 scan kernels ───────────────────────────────────────────────────────────────────────
_SCAN_SRC = """
    // one threadgroup = one (body, head, chunk); 4 threads per group of R hd rows, NPT ds entries each; state in registers
    constexpr int NPT = DS / 4;
    constexpr int NV = NPT / 4;
    const uint tid = thread_position_in_threadgroup.x;
    const int c = threadgroup_position_in_grid.y;
    const int bh = threadgroup_position_in_grid.z;
    const int H = X_shape[2];
    const int L = X_shape[1];
    const int G = Bm_shape[2];
    const int nchunks = (L + CH - 1) / CH;
    const int b = bh / H, h = bh % H, g = h / (H / G);
    const int d0 = (tid / 4) * R, j = tid % 4;
    const int t0 = c * CH;
    const int t1 = min(t0 + CH, L);
    auto xp = X + ((size_t)b * L * H + h) * HD + d0;                      // auto: tiny inputs arrive in the constant space
    const size_t xs = (size_t)H * HD;
    auto Bp = Bm + ((size_t)b * L * G + g) * DS + j * NPT;
    auto Cp = Cm + ((size_t)b * L * G + g) * DS + j * NPT;
    const size_t bcs = (size_t)G * DS;
    auto dtp = DT + (size_t)b * L * H + h;
    const size_t soff = ((((size_t)b * nchunks + c) * H + h) * HD + d0) * DS + j * NPT;
    const float A = Aarr[b * H + h];
    const float Dh = Darr[b * H + h];
    float4 s[R][NV];
    for (int r = 0; r < R; ++r) {
        for (int i = 0; i < NV; ++i) {
            s[r][i] = @INIT@;
        }
    }
    for (int t = t0; t < t1; ++t) {
        const float dt = dtp[(size_t)t * H];
        const float dA = precise::exp(A * dt);
        float xv[R], dtx[R], acc[R];
        for (int r = 0; r < R; ++r) {
            xv[r] = (float)xp[(size_t)t * xs + r];
            dtx[r] = dt * xv[r];
            acc[r] = 0.0f;
        }
        auto Bt = Bp + (size_t)t * bcs;
        auto Ct = Cp + (size_t)t * bcs;
        for (int i = 0; i < NV; ++i) {
            const float4 bv = VEC ? ((const device float4*)Bt)[i] : float4(Bt[4 * i], Bt[4 * i + 1], Bt[4 * i + 2], Bt[4 * i + 3]);
@LOADC@            for (int r = 0; r < R; ++r) {
                s[r][i] = dA * s[r][i] + dtx[r] * bv;
@ACC@            }
        }
@WRITE_Y@    }
@WRITE_S@"""

_OUT_LOADC = "            const float4 cv = VEC ? ((const device float4*)Ct)[i] : float4(Ct[4 * i], Ct[4 * i + 1], Ct[4 * i + 2], Ct[4 * i + 3]);\n"
_OUT_ACC = "                acc[r] += dot(s[r][i], cv);\n"
_OUT_Y = """        for (int r = 0; r < R; ++r) {
            acc[r] += simd_shuffle_xor(acc[r], 1);
            acc[r] += simd_shuffle_xor(acc[r], 2);
        }
        if (j == 0) {
            for (int r = 0; r < R; ++r) { Y[((size_t)b * L + t) * xs + (size_t)h * HD + d0 + r] = (T)(acc[r] + Dh * xv[r]); }
        }
"""
_LOCAL_S = """    for (int r = 0; r < R; ++r) {
        for (int i = 0; i < NV; ++i) { ((device float4*)(Sout + soff + r * DS))[i] = s[r][i]; }
    }
"""


def _scan_source(out: bool) -> str:
    """Pass 3 (out=True): start from Sinit, write Y. Pass 1 (out=False): start from zero, write the chunk's end state Sout."""
    src = _SCAN_SRC.replace("@INIT@", "((const device float4*)(Sinit + soff + r * DS))[i]" if out else "float4(0.0f)")
    src = src.replace("@LOADC@", _OUT_LOADC if out else "").replace("@ACC@", _OUT_ACC if out else "")
    return src.replace("@WRITE_Y@", _OUT_Y if out else "").replace("@WRITE_S@", "" if out else _LOCAL_S)


_CHAIN_SRC = """
    // one thread per state element (b, h, hd, ds): the inter-chunk recurrence over the chunks
    const uint n = thread_position_in_grid.x;
    const uint d = thread_position_in_grid.y;
    const uint bh = thread_position_in_grid.z;
    const int H = Decay_shape[2];
    const int nchunks = Decay_shape[1];
    const int b = bh / H, h = bh % H;
    const size_t e = ((size_t)bh * HD + d) * DS + n;
    float run = Sin[e];
    for (int c = 0; c < nchunks; ++c) {
        const size_t idx = ((((size_t)b * nchunks + c) * H + h) * HD + d) * DS + n;
        Sinit[idx] = run;
        run = Decay[((size_t)b * nchunks + c) * H + h] * run + Sloc[idx];
    }
    Sout[e] = run;
"""


@lru_cache(maxsize=None)
def _scan_kernel(out: bool):
    names = ["X", "DT", "Bm", "Cm", "Aarr", "Darr"] + (["Sinit"] if out else [])
    return mx.fast.metal_kernel(name="soma_ssd_scan_out" if out else "soma_ssd_scan_local", input_names=names,
                                output_names=["Y"] if out else ["Sout"], source=_scan_source(out))


@lru_cache(maxsize=None)
def _chain_kernel():
    return mx.fast.metal_kernel(name="soma_ssd_chain", input_names=["Sloc", "Decay", "Sin"], output_names=["Sinit", "Sout"],
                                source=_CHAIN_SRC)


def ssd_prefill(x, dt, A, B, C, D, state, chunk: int = 512, rows: int = 1):
    """Mamba-2 selective scan over a chunk of L tokens for b bodies (SSD semantics, exact fp32 recurrence).

    x (b, L, h, hd) bf16/f16/f32 (post-conv, post-SiLU), dt (b, L, h) f32 >= 0 (post-softplus), A (b, h) f32 < 0,
    B, C (b, L, g, ds) (g divides h), D (b, h) f32, state (b, h, hd, ds) f32. Returns (y (b, L, h, hd) in x.dtype, state_out f32).
    """
    b, L, h, hd = x.shape
    g, ds = B.shape[2], B.shape[3]
    assert hd % rows == 0 and ds % 16 == 0 and h % g == 0 and L >= 1
    nch = (L + chunk - 1) // chunk
    x = mx.contiguous(x)                                                                  # one copy shared by both scan passes
    Bf = B.astype(mx.float32)
    Cf = C.astype(mx.float32)
    dt = dt.astype(mx.float32)
    vec = Bf.size >= 1024 and Cf.size >= 1024                                            # float4 loads need the device address space
    tmpl = [("T", x.dtype), ("CH", chunk), ("HD", hd), ("DS", ds), ("R", rows), ("VEC", vec)]
    grid, tg = (4 * hd // rows, nch, b * h), (4 * hd // rows, 1, 1)
    sloc = _scan_kernel(False)(inputs=[x, dt, Bf, Cf, A, D], template=tmpl, grid=grid,
                               threadgroup=tg, output_shapes=[(b, nch, h, hd, ds)], output_dtypes=[mx.float32])[0]
    dtA = dt * A.astype(mx.float32)[:, None, :]                                           # (b, L, h)
    pad = nch * chunk - L
    if pad:
        dtA = mx.concatenate([dtA, mx.zeros((b, pad, h), dtype=mx.float32)], axis=1)
    decay = mx.exp(dtA.reshape(b, nch, chunk, h).sum(2))                                 # (b, nch, h)
    sinit, sout = _chain_kernel()(inputs=[sloc, decay, state.astype(mx.float32)], template=[("HD", hd), ("DS", ds)],
                                  grid=(ds, hd, b * h), threadgroup=(ds, 1, 1), output_shapes=[(b, nch, h, hd, ds), (b, h, hd, ds)],
                                  output_dtypes=[mx.float32, mx.float32])
    y = _scan_kernel(True)(inputs=[x, dt, Bf, Cf, A, D, sinit], template=tmpl, grid=grid,
                           threadgroup=tg, output_shapes=[(b, L, h, hd)], output_dtypes=[x.dtype])[0]
    return y, sout


# ── linear layers (quantized or dense, batched over the leading body axis) ─────────────────────────
DEQUANT_MIN_ROWS = 2048


def apply(lin, x):
    """x (k, T, in) @ W^T for W (k, out, in) dense or affine-quantized (group 64). For a long chunk the quantized weight is
    dequantized once and multiplied with the plain GEMM: bit-identical to ``mx.quantized_matmul`` at these sizes (it dequantizes
    internally) and ~8% faster on the M5's M4-kernel path."""
    if lin[0] == "q":
        if x.shape[-2] >= DEQUANT_MIN_ROWS:
            w = mx.dequantize(lin[1], lin[2], lin[3], group_size=64, bits=lin[4])
            return x @ mx.swapaxes(w, -1, -2)
        return mx.quantized_matmul(x, lin[1], lin[2], lin[3], transpose=True, group_size=64, bits=lin[4])
    return x @ mx.swapaxes(lin[1], -1, -2)


# ── the Mamba-2 block ──────────────────────────────────────────────────────────────────────────────
def mamba2_prefill(x, p, st, chunk: int = 512, eps: float = 1e-5):
    """x (k, T, d) normalised input -> mixer output (k, T, d); st = [conv (k, dconv-1, conv_dim), ssm (k, h, hd, ds) f32], updated in place.

    p: in_proj, out_proj (qlin tuples with a leading body axis), conv_w (k, conv_dim, dconv), conv_b (k, conv_dim),
    A (k, h) f32 negative, dt_bias (k, h) f32, D (k, h) f32, gnorm (k, din)."""
    k, T, d = x.shape
    din = p["gnorm"].shape[-1]
    h = p["A"].shape[-1]
    hd = din // h
    conv_dim = p["conv_w"].shape[1]
    ds = (conv_dim - din) // 2
    zxbcdt = apply(p["in_proj"], x)                                                       # (k, T, 2din + 2ds + h)
    z, xBC, dtr = mx.split(zxbcdt, [din, din + conv_dim], axis=-1)
    xBC, st[0] = causal_conv_silu(xBC, st[0], p["conv_w"], p["conv_b"])
    xs, Bm, Cm = mx.split(xBC, [din, din + ds], axis=-1)
    dt = _softplus_dt(dtr, p["dt_bias"])                                                   # (k, T, h) f32
    y, st[1] = ssd_prefill(xs.reshape(k, T, h, hd), dt, p["A"], Bm.reshape(k, T, 1, ds), Cm.reshape(k, T, 1, ds), p["D"], st[1], chunk)
    y = rms_norm(_gate(y.reshape(k, T, din), z), p["gnorm"], eps)
    return apply(p["out_proj"], y)


# ── the sliding-window attention block ─────────────────────────────────────────────────────────────
def swa_attend(q, k_new, v_new, ring_k, ring_v, n_valid: int, sink_k=None, block: int = 512, scale: float | None = None):
    """Block-sparse sliding-window attention with a sink (``model/swa.py`` semantics) over a chunk of T new tokens.

    q (k, T, nq, hd), k_new/v_new (k, T, nkv, hd), ring_k/ring_v (k, W, nkv, hd) the last W keys oldest first, of which the last
    ``n_valid`` slots were written (the rest are invisible), sink_k (k, nkv, hd) the always-visible sink key with a zero value
    (None = no sink). Query i (0-based in the chunk) sees ring slot j iff j > i and j >= W - n_valid, chunk key t iff t <= i < t + W.
    Returns (out (k, T, nq, hd), ring_k', ring_v') with the ring holding the last W positions."""
    kb, T, nq, hd = q.shape
    nkv, W = k_new.shape[2], ring_k.shape[1]
    scale = 1.0 / math.sqrt(hd) if scale is None else scale
    Kall = mx.concatenate([ring_k, k_new], axis=1)                                         # (k, W+T, nkv, hd)
    Vall = mx.concatenate([ring_v, v_new], axis=1)
    Kt = Kall.transpose(0, 2, 1, 3)                                                        # (k, nkv, W+T, hd)
    Vt = Vall.transpose(0, 2, 1, 3)
    qt = q.transpose(0, 2, 1, 3)                                                           # (k, nq, T, hd)
    if sink_k is not None:
        sk = sink_k.reshape(kb, nkv, 1, hd).astype(Kt.dtype)
        sv = mx.zeros((kb, nkv, 1, hd), dtype=Vt.dtype)
    outs = []
    for s in range(0, T, block):
        e = min(s + block, T)
        Bq = e - s
        Kb, Vb = Kt[:, :, s:W + e], Vt[:, :, s:W + e]                                     # concatenated indices s .. W+e-1
        i = mx.arange(Bq)[:, None]
        j = mx.arange(W + Bq)[None, :]
        vis = (j > i) & (j <= i + W) & (j + s >= W - n_valid)                              # (Bq, W+Bq)
        if sink_k is not None:
            Kb = mx.concatenate([sk, Kb], axis=2)
            Vb = mx.concatenate([sv, Vb], axis=2)
            vis = mx.concatenate([mx.ones((Bq, 1), dtype=mx.bool_), vis], axis=1)
        outs.append(mx.fast.scaled_dot_product_attention(qt[:, :, s:e], Kb, Vb, scale=scale, mask=vis))
    out = (outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)).transpose(0, 2, 1, 3)   # (k, T, nq, hd)
    return out, Kall[:, -W:], Vall[:, -W:]


def swa_prefill(x, p, st, pos0: int, block: int = 512):
    """x (k, T, d) normalised input -> mixer output (k, T, d). st = [ring_k, ring_v] (k, W, nkv, hd) or, in the decoder's layout,
    ring_k (k, W, nkv, hd+1) with the visibility channel (hd: 0 written, -1e4 unwritten); updated in place.
    p: q, k, v, o (qlin tuples), optional sink_k (k, nkv, hd), nkv, hd. pos0 = tokens seen before this chunk (ring validity)."""
    kb, T, d = x.shape
    nkv, hd = p["nkv"], p["hd"]
    nq = d // hd
    ring_k, ring_v = st
    W = ring_k.shape[1]
    with_vis = ring_k.shape[-1] == hd + 1
    if with_vis:
        n_valid = int(mx.sum(ring_k[0, :, 0, hd] > -1.0).item()) if pos0 < 0 else min(pos0, W)
        ring_k = ring_k[..., :hd]
    else:
        n_valid = min(pos0, W)
    q = apply(p["q"], x).reshape(kb, T, nq, hd)
    kk = apply(p["k"], x).reshape(kb, T, nkv, hd)
    vv = apply(p["v"], x).reshape(kb, T, nkv, hd)
    out, rk, rv = swa_attend(q, kk, vv, ring_k, ring_v, n_valid, p.get("sink_k"), block)
    if with_vis:
        vis = mx.full((kb, W, nkv, 1), -1e4, dtype=rk.dtype)
        nv = min(n_valid + T, W)
        if nv:
            vis[:, W - nv:] = 0.0
        rk = mx.concatenate([rk, vis], axis=-1)
    st[0], st[1] = rk, rv
    return apply(p["o"], out.reshape(kb, T, nq * hd))


# ── the Gated DeltaNet block ───────────────────────────────────────────────────────────────────────
@mx.compile
def _gdn_gates(ab, A_log, dt_bias):
    """ab (k, T, 2H) -> (alpha (k, T, H) in (0, 1), beta (k, T, H)) in fp32, the model/gdn.py gates."""
    H = A_log.shape[-1]
    abf = ab.astype(mx.float32)
    a_raw, b_raw = abf[..., :H], abf[..., H:]
    alpha = mx.exp(-mx.exp(A_log)[:, None, :] * mx.logaddexp(a_raw + dt_bias[:, None, :], 0.0))
    return alpha, mx.sigmoid(b_raw)


@mx.compile
def _l2(x):
    xf = x.astype(mx.float32)
    return xf * mx.rsqrt((xf * xf).sum(-1, keepdims=True) + 1e-6)


def gdn_prefill(x, p, st, eps: float = 1e-5):
    """x (k, T, d) normalised input -> mixer output (k, T, d); st = [conv (k, dconv-1, 3d), S (k, H, dk, dv) f32] updated in place.
    The recurrence (model/gdn.py: S = alpha (S - beta k (k^T S)) + beta k v^T, o = S^T q, q/k L2-normalised) runs in mlx-lm's
    fused ``gated_delta_kernel`` (one threadgroup per body × head, the state in registers, sequential over the chunk); its state
    layout is (k, H, dv, dk), the transpose of the decoder's. p: qkv, ab, g, o (qlin tuples), conv_w (k, 3d, dconv), conv_b (k, 3d),
    A_log (k, H), dt_bias (k, H), gnorm (k, d)."""
    from mlx_lm.models.gated_delta import gated_delta_kernel, gated_delta_ops

    k, T, d = x.shape
    H = p["A_log"].shape[-1]
    hd = d // H
    recur = gated_delta_kernel if hd >= 32 and hd % 32 == 0 else gated_delta_ops           # mlx-lm's own dispatch rule
    qkv, st[0] = causal_conv_silu(apply(p["qkv"], x), st[0], p["conv_w"], p["conv_b"])      # (k, T, 3d)
    q, kk, v = mx.split(qkv, [d, 2 * d], axis=-1)
    q = _l2(q.reshape(k, T, H, hd))
    kk = _l2(kk.reshape(k, T, H, hd))
    v = v.reshape(k, T, H, hd).astype(mx.float32)
    alpha, beta = _gdn_gates(apply(p["ab"], x), p["A_log"], p["dt_bias"])
    o, S = recur(q, kk, v, alpha, beta, mx.contiguous(mx.swapaxes(st[1].astype(mx.float32), 2, 3)))
    st[1] = mx.swapaxes(S, 2, 3)
    g = apply(p["g"], x)
    o = rms_norm(o.reshape(k, T, d), p["gnorm"].astype(mx.float32), eps).astype(x.dtype)   # gated RMSNorm in fp32, then the cast
    return apply(p["o"], _gate(o, g))


# ── a whole body over a chunk ──────────────────────────────────────────────────────────────────────
def body_prefill(layers, states, x, pos0: int, norm_f, eps: float = 1e-5, chunk: int = 512, block: int = 512):
    """layers: list of dicts with "kind" ("mamba2" | "swa"), "norm" (k, d) and the mixer params of ``mamba2_prefill`` /
    ``swa_prefill``; states: the per-layer state lists (updated in place); x (k, T, d) embedded tokens; pos0 tokens seen before.
    Returns the final-normed hidden state of the LAST position per body, (k, d)."""
    h = x
    for lay, st in zip(layers, states):
        hn = rms_norm(h, lay["norm"], eps)
        if lay["kind"] == "mamba2":
            h = h + mamba2_prefill(hn, lay, st, chunk, eps)
        elif lay["kind"] == "swa":
            h = h + swa_prefill(hn, lay, st, pos0, block)
        elif lay["kind"] == "gdn":
            h = h + gdn_prefill(hn, lay, st, eps)
        else:
            raise ValueError(f"prefill has no {lay['kind']} path")
    return rms_norm(h[:, -1:], norm_f, eps)[:, 0]
