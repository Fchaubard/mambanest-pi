"""Reading many tokens at once: k Mamba-2 bodies side by side on the leading axis, a chunk of T tokens.

``ssd_prefill`` is the Mamba-2 selective scan as three Metal kernels (``mx.fast.metal_kernel``). Pass 1 scans every chunk
of ``chunk`` tokens from a zero state (parallel over bodies, heads and chunks; float32) and writes the chunk's local end
state. Pass 2 is the recurrence between chunks (one thread per state element, a loop over the chunks). Pass 3 scans every
chunk again from its exact start state and writes the output. No (chunk, chunk) tensor is built.

``mamba2_prefill`` is one whole Mamba-2 mixer over a chunk: projection, causal convolution, scan, gate, norm, projection.
The result is the same as feeding the tokens one by one through ``engine.body_step``.
"""
from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

# ── small compiled elementwise pieces ──────────────────────────────────────────────────────────────
@lru_cache(maxsize=None)
def _ones(d, dtype):
    return mx.ones((d,), dtype=dtype)


def rms_norm(x, w, eps):
    """RMSNorm with a per-body weight w (k, d) over x (k, T, d): the decoder's arithmetic (normalise in fp32, cast to x.dtype,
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
    return mx.fast.metal_kernel(name="mambanest_scan_out" if out else "mambanest_scan_local", input_names=names,
                                output_names=["Y"] if out else ["Sout"], source=_scan_source(out))


@lru_cache(maxsize=None)
def _chain_kernel():
    return mx.fast.metal_kernel(name="mambanest_scan_chain", input_names=["Sloc", "Decay", "Sin"], output_names=["Sinit", "Sout"],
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
    internally) and a little faster."""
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
