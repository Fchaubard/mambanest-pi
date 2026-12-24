import Foundation
import Metal
import Accelerate

/// Compiled Metal compute pipeline + zero-copy state & body executor for Mamba-2 (`d_state=128, headdim=64, d_conv=4`).
/// Compiles shaders directly via `device.makeLibrary(source:)` at startup so zero offline `MetalToolchain` download is required.
final class MambaMetalContext {
    let device: MTLDevice
    let queue: MTLCommandQueue

    let embedInt8PSO: MTLComputePipelineState
    let rmsNormPSO: MTLComputePipelineState
    let qmvInt4PSO: MTLComputePipelineState
    let qmvInt8LogitsPSO: MTLComputePipelineState
    let convSiluPSO: MTLComputePipelineState
    let ssmGatePSO: MTLComputePipelineState
    let logSoftmaxStatsPSO: MTLComputePipelineState
    let logAddExpMixPSO: MTLComputePipelineState

    init() throws {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            throw NSError(domain: "MambaMetal", code: 1, userInfo: [NSLocalizedDescriptionKey: "Metal GPU device unavailable"])
        }
        guard let q = dev.makeCommandQueue() else {
            throw NSError(domain: "MambaMetal", code: 2, userInfo: [NSLocalizedDescriptionKey: "Cannot create Metal command queue"])
        }
        self.device = dev
        self.queue = q

        let opts = MTLCompileOptions()
        if #available(iOS 18.0, *) {
            opts.mathMode = .fast
        }
        let lib = try dev.makeLibrary(source: Self.shaderSource, options: opts)

        func pso(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw NSError(domain: "MambaMetal", code: 3, userInfo: [NSLocalizedDescriptionKey: "Missing shader function \(name)"])
            }
            return try dev.makeComputePipelineState(function: fn)
        }

        self.embedInt8PSO = try pso("embed_int8_kernel")
        self.rmsNormPSO = try pso("rms_norm_kernel")
        self.qmvInt4PSO = try pso("qmv_int4_simd_kernel")
        self.qmvInt8LogitsPSO = try pso("qmv_int8_logits_kernel")
        self.convSiluPSO = try pso("mamba2_conv_silu_kernel")
        self.ssmGatePSO = try pso("mamba2_ssm_gate_kernel")
        self.logSoftmaxStatsPSO = try pso("log_softmax_stats_kernel")
        self.logAddExpMixPSO = try pso("logaddexp_mix_kernel")
    }

    func encodeLogSoftmaxStats(
        encoder: MTLComputeCommandEncoder,
        logitsBuf: MTLBuffer,
        lpOutBuf: MTLBuffer,
        statsOutBuf: MTLBuffer,
        vocabSize: Int
    ) {
        var vU = UInt32(vocabSize)
        encoder.setComputePipelineState(logSoftmaxStatsPSO)
        encoder.setBuffer(logitsBuf, offset: 0, index: 0)
        encoder.setBuffer(lpOutBuf, offset: 0, index: 1)
        encoder.setBuffer(statsOutBuf, offset: 0, index: 2)
        encoder.setBytes(&vU, length: 4, index: 3)
        let tg = MTLSize(width: 256, height: 1, depth: 1)
        let oneGroup = MTLSize(width: 1, height: 1, depth: 1)
        encoder.dispatchThreadgroups(oneGroup, threadsPerThreadgroup: tg)
    }

    func encodeLogAddExpMix(
        encoder: MTLComputeCommandEncoder,
        lpSeedBuf: MTLBuffer,
        lpExpBuf: MTLBuffer,
        lmOutBuf: MTLBuffer,
        lwSeed: Float,
        lwExp: Float,
        vocabSize: Int
    ) {
        struct MixParams { var lw_seed: Float; var lw_exp: Float; var vocab_size: UInt32 }
        var p = MixParams(lw_seed: lwSeed, lw_exp: lwExp, vocab_size: UInt32(vocabSize))
        encoder.setComputePipelineState(logAddExpMixPSO)
        encoder.setBuffer(lpSeedBuf, offset: 0, index: 0)
        encoder.setBuffer(lpExpBuf, offset: 0, index: 1)
        encoder.setBuffer(lmOutBuf, offset: 0, index: 2)
        encoder.setBytes(&p, length: MemoryLayout<MixParams>.size, index: 3)
        let tg = MTLSize(width: 256, height: 1, depth: 1)
        let groups = MTLSize(width: (vocabSize + 255) / 256, height: 1, depth: 1)
        encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: tg)
    }

    static let shaderSource = #"""
    #include <metal_stdlib>
    using namespace metal;

    struct EmbedParams {
        uint tok_id;
        uint d_model;
        uint use_sp80;
    };

    kernel void embed_int8_kernel(
        device const uint* wq          [[buffer(0)]],
        device const half* scales      [[buffer(1)]],
        device const half* biases      [[buffer(2)]],
        device const half* sp80        [[buffer(3)]],
        device float* out              [[buffer(4)]],
        constant EmbedParams& p        [[buffer(5)]],
        uint gid                       [[thread_position_in_grid]]
    ) {
        if (gid >= p.d_model) return;
        uint tok = p.tok_id;
        if (p.use_sp80 != 0 && tok >= 200019u && tok < 200032u) {
            uint r = tok - 200019u;
            out[gid] = float(sp80[(size_t)r * p.d_model + gid]);
            return;
        }
        uint words_per_row = p.d_model >> 2;
        uint groups_per_row = p.d_model >> 6;
        uint word_idx = gid >> 2;
        uint byte_shift = (gid & 3u) << 3;
        uint grp = gid >> 6;
        uint word = wq[(size_t)tok * words_per_row + word_idx];
        uint q = (word >> byte_shift) & 0xFFu;
        float sc = float(scales[(size_t)tok * groups_per_row + grp]);
        float bi = float(biases[(size_t)tok * groups_per_row + grp]);
        out[gid] = float(q) * sc + bi;
    }

    kernel void rms_norm_kernel(
        device const float* x          [[buffer(0)]],
        device const float* w          [[buffer(1)]],
        device float* out              [[buffer(2)]],
        constant uint& dim             [[buffer(3)]],
        uint tid                       [[thread_index_in_threadgroup]],
        uint lane                      [[thread_index_in_simdgroup]],
        uint sg_id                     [[simdgroup_index_in_threadgroup]]
    ) {
        threadgroup float shared_sum[8];
        float sq = 0.0f;
        for (uint i = tid; i < dim; i += 256u) {
            float v = x[i];
            sq += v * v;
        }
        float sg_sum = simd_sum(sq);
        if (lane == 0u) {
            shared_sum[sg_id] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        if (sg_id == 0u) {
            float v = (lane < 8u) ? shared_sum[lane] : 0.0f;
            total = simd_sum(v);
            if (lane == 0u) {
                shared_sum[0] = rsqrt(total / float(dim) + 1e-5f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = shared_sum[0];
        for (uint i = tid; i < dim; i += 256u) {
            out[i] = x[i] * inv_rms * w[i];
        }
    }

    struct QMV4Params {
        uint out_dim;
        uint in_dim;
        uint add_residual;
    };

    // 4 simdgroups (128 threads) per threadgroup -> 4 output rows per threadgroup
    kernel void qmv_int4_simd_kernel(
        device const uint* wq          [[buffer(0)]],
        device const half* scales      [[buffer(1)]],
        device const half* biases      [[buffer(2)]],
        device const float* x          [[buffer(3)]],
        device const float* res        [[buffer(4)]],
        device float* out              [[buffer(5)]],
        constant QMV4Params& p         [[buffer(6)]],
        uint3 tgid                     [[threadgroup_position_in_grid]],
        uint sg_id                     [[simdgroup_index_in_threadgroup]],
        uint lane                      [[thread_index_in_simdgroup]]
    ) {
        uint row = tgid.x * 4u + sg_id;
        if (row >= p.out_dim) return;

        uint words_per_row = p.in_dim >> 3;
        uint num_groups = p.in_dim >> 6;
        device const uint* w_row = wq + (size_t)row * words_per_row;
        device const half* s_row = scales + (size_t)row * num_groups;
        device const half* b_row = biases + (size_t)row * num_groups;

        float acc = 0.0f;
        for (uint g = lane; g < num_groups; g += 32u) {
            float sc = float(s_row[g]);
            float bi = float(b_row[g]);
            uint w_base = g << 3;
            uint x_base = g << 6;
            float q_sum = 0.0f;
            float x_sum = 0.0f;
            for (uint u = 0u; u < 8u; ++u) {
                uint word = w_row[w_base + u];
                uint xb = x_base + (u << 3);
                float4 x0 = float4(x[xb + 0u], x[xb + 1u], x[xb + 2u], x[xb + 3u]);
                float4 x1 = float4(x[xb + 4u], x[xb + 5u], x[xb + 6u], x[xb + 7u]);
                float4 q0 = float4(word & 0xFu, (word >> 4) & 0xFu, (word >> 8) & 0xFu, (word >> 12) & 0xFu);
                float4 q1 = float4((word >> 16) & 0xFu, (word >> 20) & 0xFu, (word >> 24) & 0xFu, (word >> 28) & 0xFu);
                q_sum += dot(q0, x0) + dot(q1, x1);
                x_sum += (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            }
            acc += sc * q_sum + bi * x_sum;
        }
        float total = simd_sum(acc);
        if (lane == 0u) {
            out[row] = (p.add_residual != 0u) ? (total + res[row]) : total;
        }
    }

    struct QMV8Params {
        uint vocab_size;
        uint d_model;
        uint use_sp80;
    };

    // 8 simdgroups (256 threads) per threadgroup -> 8 vocabulary rows per threadgroup
    kernel void qmv_int8_logits_kernel(
        device const uint* wq          [[buffer(0)]],
        device const half* scales      [[buffer(1)]],
        device const half* biases      [[buffer(2)]],
        device const half* sp80        [[buffer(3)]],
        device const float* x          [[buffer(4)]],
        device float* logits           [[buffer(5)]],
        constant QMV8Params& p         [[buffer(6)]],
        uint3 tgid                     [[threadgroup_position_in_grid]],
        uint sg_id                     [[simdgroup_index_in_threadgroup]],
        uint lane                      [[thread_index_in_simdgroup]]
    ) {
        uint row = tgid.x * 8u + sg_id;
        if (row >= p.vocab_size) return;

        if (p.use_sp80 != 0u && row >= 200019u && row < 200032u) {
            uint r = row - 200019u;
            device const half* sp_row = sp80 + (size_t)r * p.d_model;
            float s_acc = 0.0f;
            for (uint i = lane; i < p.d_model; i += 32u) {
                s_acc += float(sp_row[i]) * x[i];
            }
            float s_tot = simd_sum(s_acc);
            if (lane == 0u) logits[row] = s_tot;
            return;
        }

        uint words_per_row = p.d_model >> 2;
        uint num_groups = p.d_model >> 6;
        device const uint* w_row = wq + (size_t)row * words_per_row;
        device const half* s_row = scales + (size_t)row * num_groups;
        device const half* b_row = biases + (size_t)row * num_groups;

        float acc = 0.0f;
        for (uint g = lane; g < num_groups; g += 32u) {
            float sc = float(s_row[g]);
            float bi = float(b_row[g]);
            uint w_base = g << 4;
            uint x_base = g << 6;
            float q_sum = 0.0f;
            float x_sum = 0.0f;
            for (uint u = 0u; u < 16u; ++u) {
                uint word = w_row[w_base + u];
                uint xb = x_base + (u << 2);
                float4 xv = float4(x[xb + 0u], x[xb + 1u], x[xb + 2u], x[xb + 3u]);
                float4 qv = float4(word & 0xFFu, (word >> 8) & 0xFFu, (word >> 16) & 0xFFu, (word >> 24) & 0xFFu);
                q_sum += dot(qv, xv);
                x_sum += xv.x + xv.y + xv.z + xv.w;
            }
            acc += sc * q_sum + bi * x_sum;
        }
        float total = simd_sum(acc);
        if (lane == 0u) {
            logits[row] = total;
        }
    }

    struct ConvParams {
        uint d_inner;
        uint c_dim;
    };

    kernel void mamba2_conv_silu_kernel(
        device const float* Z          [[buffer(0)]],
        device float* conv_state       [[buffer(1)]],
        device const float* conv_w     [[buffer(2)]],
        device const float* conv_b     [[buffer(3)]],
        device float* X_out            [[buffer(4)]],
        constant ConvParams& p         [[buffer(5)]],
        uint c                         [[thread_position_in_grid]]
    ) {
        if (c >= p.c_dim) return;
        float x_new = Z[p.d_inner + c];
        size_t sb = (size_t)c * 3u;
        size_t wb = (size_t)c * 4u;
        float s0 = conv_state[sb + 0u];
        float s1 = conv_state[sb + 1u];
        float s2 = conv_state[sb + 2u];
        float acc = conv_b[c] + conv_w[wb + 0u] * s0 + conv_w[wb + 1u] * s1 + conv_w[wb + 2u] * s2 + conv_w[wb + 3u] * x_new;
        conv_state[sb + 0u] = s1;
        conv_state[sb + 1u] = s2;
        conv_state[sb + 2u] = x_new;
        X_out[c] = acc / (1.0f + exp(-acc));
    }

    struct SSMParams {
        uint d_inner;
        uint c_dim;
        uint headdim;
        uint d_state;
    };

    kernel void mamba2_ssm_gate_kernel(
        device half* S                 [[buffer(0)]],
        device const float* X          [[buffer(1)]],
        device const float* Z          [[buffer(2)]],
        device const float* dt_bias    [[buffer(3)]],
        device const float* A          [[buffer(4)]],
        device const float* D          [[buffer(5)]],
        device float* Y_out            [[buffer(6)]],
        constant SSMParams& p          [[buffer(7)]],
        uint r                         [[thread_position_in_grid]]
    ) {
        if (r >= p.d_inner) return;
        uint h = r / p.headdim;
        float x = X[r];
        float v = Z[p.d_inner + p.c_dim + h] + dt_bias[h];
        float dt = (v > 20.0f) ? v : ((v < -15.0f) ? exp(v) : log(1.0f + exp(v)));
        float a = exp(dt * A[h]);
        float d = dt * x;

        size_t s_base = (size_t)r * p.d_state;
        uint b_off = p.d_inner;
        uint c_off = p.d_inner + p.d_state;
        float4 acc = float4(0.0f);

        for (uint n = 0u; n < p.d_state; n += 4u) {
            half4 sh = *reinterpret_cast<device const half4*>(S + s_base + n);
            float4 sv = float4(sh);
            float4 bv = float4(X[b_off + n], X[b_off + n + 1u], X[b_off + n + 2u], X[b_off + n + 3u]);
            float4 cv = float4(X[c_off + n], X[c_off + n + 1u], X[c_off + n + 2u], X[c_off + n + 3u]);
            float4 s_new = a * sv + d * bv;
            *reinterpret_cast<device half4*>(S + s_base + n) = half4(s_new);
            acc += s_new * cv;
        }
        float y = (acc.x + acc.y + acc.z + acc.w) + x * D[h];
        float z = Z[r];
        Y_out[r] = y * z / (1.0f + exp(-z));
    }

    kernel void log_softmax_stats_kernel(
        device const float* logits     [[buffer(0)]],
        device float* lp_out           [[buffer(1)]],
        device float* stats_out        [[buffer(2)]],
        constant uint& vocab_size      [[buffer(3)]],
        uint tid                       [[thread_index_in_threadgroup]],
        uint lane                      [[thread_index_in_simdgroup]],
        uint sg_id                     [[simdgroup_index_in_threadgroup]]
    ) {
        threadgroup float shared_f[8];
        threadgroup float tg_m1[256];
        threadgroup uint tg_i1[256];
        threadgroup float tg_m2[256];
        threadgroup float sg_m1[8];
        threadgroup uint sg_i1[8];
        threadgroup float sg_m2[8];

        float loc_gmax = -1e30f;
        float loc_m1 = -1e30f;
        uint loc_i1 = 0u;
        float loc_m2 = -1e30f;
        for (uint i = tid; i < vocab_size; i += 256u) {
            float v = logits[i];
            if (v > loc_gmax) loc_gmax = v;
            if (i < 200032u) {
                if (v > loc_m1) {
                    loc_m2 = loc_m1;
                    loc_m1 = v;
                    loc_i1 = i;
                } else if (v > loc_m2) {
                    loc_m2 = v;
                }
            }
        }
        tg_m1[tid] = loc_m1;
        tg_i1[tid] = loc_i1;
        tg_m2[tid] = loc_m2;
        float sg_gm = simd_max(loc_gmax);
        if (lane == 0u) shared_f[sg_id] = sg_gm;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane == 0u) {
            float bm1 = -1e30f;
            uint bi1 = 0u;
            float bm2 = -1e30f;
            uint base = sg_id * 32u;
            for (uint k = 0u; k < 32u; ++k) {
                float cand1 = tg_m1[base + k];
                uint ci1 = tg_i1[base + k];
                float cand2 = tg_m2[base + k];
                if (cand1 > bm1) {
                    bm2 = max(bm1, cand2);
                    bm1 = cand1;
                    bi1 = ci1;
                } else {
                    bm2 = max(bm2, cand1);
                }
            }
            sg_m1[sg_id] = bm1;
            sg_i1[sg_id] = bi1;
            sg_m2[sg_id] = bm2;
        }
        if (sg_id == 0u) {
            float v = (lane < 8u) ? shared_f[lane] : -1e30f;
            float gm = simd_max(v);
            if (lane == 0u) shared_f[0] = gm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gmax = shared_f[0];

        float loc_sum = 0.0f;
        for (uint i = tid; i < vocab_size; i += 256u) {
            loc_sum += exp(logits[i] - gmax);
        }
        float sg_s = simd_sum(loc_sum);
        if (lane == 0u) shared_f[sg_id] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float v = (lane < 8u) ? shared_f[lane] : 0.0f;
            float tot = simd_sum(v);
            if (lane == 0u) shared_f[0] = gmax + log(max(tot, 1e-20f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float lse = shared_f[0];

        float loc_ent = 0.0f;
        for (uint i = tid; i < vocab_size; i += 256u) {
            float lp = logits[i] - lse;
            lp_out[i] = lp;
            if (i < 200032u && lp > -30.0f) {
                loc_ent -= exp(lp) * lp;
            }
        }
        float sg_e = simd_sum(loc_ent);
        if (lane == 0u) shared_f[sg_id] = sg_e;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float v = (lane < 8u) ? shared_f[lane] : 0.0f;
            float tot_ent = simd_sum(v);
            if (lane == 0u) {
                float bm1 = -1e30f;
                uint bi1 = 0u;
                float bm2 = -1e30f;
                for (uint s = 0u; s < 8u; ++s) {
                    float cand1 = sg_m1[s];
                    uint ci1 = sg_i1[s];
                    float cand2 = sg_m2[s];
                    if (cand1 > bm1) {
                        bm2 = max(bm1, cand2);
                        bm1 = cand1;
                        bi1 = ci1;
                    } else {
                        bm2 = max(bm2, cand1);
                    }
                }
                stats_out[0] = tot_ent;
                stats_out[1] = bm1 - lse;
                stats_out[2] = bm2 - lse;
                stats_out[3] = float(bi1);
                stats_out[4] = logits[200021u] - lse;
                stats_out[5] = logits[200028u] - lse;
            }
        }
    }

    struct MixParams {
        float lw_seed;
        float lw_exp;
        uint vocab_size;
    };

    kernel void logaddexp_mix_kernel(
        device const float* lp_seed    [[buffer(0)]],
        device const float* lp_exp     [[buffer(1)]],
        device float* lm_out           [[buffer(2)]],
        constant MixParams& p          [[buffer(3)]],
        uint gid                       [[thread_position_in_grid]]
    ) {
        if (gid >= p.vocab_size) return;
        // GRPO v7 seeds (`800m`, `400m`, `40m`, `8m`) have calibrated special rows `200019..200031` (`wire_cut = 200032`).
        if (gid < 200032u) {
            float a = p.lw_seed + lp_seed[gid];
            float b = p.lw_exp + lp_exp[gid];
            float m = max(a, b);
            lm_out[gid] = m + log(exp(a - m) + exp(b - m));
        } else {
            lm_out[gid] = -1e9f;
        }
    }
    """#
}

/// Zero-copy GPU wrapper around one `.mbn` tied `int8` embedding / LM head (`200,064 x d_model`).
final class MambaHeadGPU {
    let file: MBNFile
    let vocabSize: Int
    let dModel: Int
    let hasSpecial80m: Bool

    let wqOffset: Int
    let scalesOffset: Int
    let biasesOffset: Int
    let sp80Offset: Int

    init(url: URL, ctx: MambaMetalContext) throws {
        let f = try MBNFile(url: url, device: ctx.device)
        self.file = f
        let wq = try f.tensor("head.wq")
        let sc = try f.tensor("head.scales")
        let bi = try f.tensor("head.biases")
        self.vocabSize = wq.shape[0]
        self.dModel = wq.shape[1] * 4
        self.wqOffset = wq.offset
        self.scalesOffset = sc.offset
        self.biasesOffset = bi.offset
        if let sp = f.header.tensors["special_80m_fp16"] {
            self.hasSpecial80m = true
            self.sp80Offset = sp.offset
        } else {
            self.hasSpecial80m = false
            self.sp80Offset = 0
        }
    }

    func encodeEmbed(encoder: MTLComputeCommandEncoder, ctx: MambaMetalContext, tokenID: Int32, useSpecial80m: Bool, outBuf: MTLBuffer) {
        struct EmbedParams { var tok_id: UInt32; var d_model: UInt32; var use_sp80: UInt32 }
        var p = EmbedParams(tok_id: UInt32(max(0, tokenID)), d_model: UInt32(dModel), use_sp80: (useSpecial80m && hasSpecial80m) ? 1 : 0)
        let buf = file.metalBuffer
        encoder.setComputePipelineState(ctx.embedInt8PSO)
        encoder.setBuffer(buf, offset: wqOffset, index: 0)
        encoder.setBuffer(buf, offset: scalesOffset, index: 1)
        encoder.setBuffer(buf, offset: biasesOffset, index: 2)
        encoder.setBuffer(buf, offset: sp80Offset, index: 3)
        encoder.setBuffer(outBuf, offset: 0, index: 4)
        encoder.setBytes(&p, length: MemoryLayout<EmbedParams>.size, index: 5)
        let tg = MTLSize(width: 256, height: 1, depth: 1)
        let groups = MTLSize(width: (dModel + 255) / 256, height: 1, depth: 1)
        encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: tg)
    }

    func encodeLogits(encoder: MTLComputeCommandEncoder, ctx: MambaMetalContext, hiddenBuf: MTLBuffer, useSpecial80m: Bool, logitsBuf: MTLBuffer) {
        struct QMV8Params { var vocab_size: UInt32; var d_model: UInt32; var use_sp80: UInt32 }
        var p = QMV8Params(vocab_size: UInt32(vocabSize), d_model: UInt32(dModel), use_sp80: (useSpecial80m && hasSpecial80m) ? 1 : 0)
        let buf = file.metalBuffer
        encoder.setComputePipelineState(ctx.qmvInt8LogitsPSO)
        encoder.setBuffer(buf, offset: wqOffset, index: 0)
        encoder.setBuffer(buf, offset: scalesOffset, index: 1)
        encoder.setBuffer(buf, offset: biasesOffset, index: 2)
        encoder.setBuffer(buf, offset: sp80Offset, index: 3)
        encoder.setBuffer(hiddenBuf, offset: 0, index: 4)
        encoder.setBuffer(logitsBuf, offset: 0, index: 5)
        encoder.setBytes(&p, length: MemoryLayout<QMV8Params>.size, index: 6)
        let tg = MTLSize(width: 256, height: 1, depth: 1)
        let groups = MTLSize(width: (vocabSize + 7) / 8, height: 1, depth: 1)
        encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: tg)
    }
}

/// Zero-copy GPU weights + O(1) recurrent `conv_state` (`float32`) & `ssm_state` (`float16`) for one Mamba-2 body.
final class MambaBodyGPU {
    let name: String
    let file: MBNFile
    let nLayers: Int
    let dModel: Int
    let dInner: Int
    let cDim: Int
    let dConv: Int
    let nHeads: Int
    let headDim: Int
    let dState: Int
    let zw: Int

    // Base offsets & per-layer strides inside `file.metalBuffer`
    private let inWqBase: Int, inWqStride: Int
    private let inScBase: Int, inScStride: Int
    private let inBiBase: Int, inBiStride: Int
    private let outWqBase: Int, outWqStride: Int
    private let outScBase: Int, outScStride: Int
    private let outBiBase: Int, outBiStride: Int
    private let convWBase: Int, convWStride: Int
    private let convBBase: Int, convBStride: Int
    private let dtBiasBase: Int, dtBiasStride: Int
    private let aBase: Int, aStride: Int
    private let dBase: Int, dStride: Int
    private let normBase: Int, normStride: Int
    private let gnormBase: Int, gnormStride: Int
    private let normFOffset: Int

    // Recurrent state & scratch workspace buffers
    let convStateBuf: MTLBuffer
    let ssmStateBuf: MTLBuffer
    private let convLayerStride: Int
    private let ssmLayerStride: Int

    let hBuf: MTLBuffer
    let hNormBuf: MTLBuffer
    private let zBuf: MTLBuffer
    private let xConvBuf: MTLBuffer
    private let yBuf: MTLBuffer
    private let yNormBuf: MTLBuffer

    init(name: String, url: URL, ctx: MambaMetalContext) throws {
        self.name = name
        let f = try MBNFile(url: url, device: ctx.device)
        self.file = f

        let convWT = try f.tensor("conv_w")
        let gnormT = try f.tensor("gnorm")
        let normFT = try f.tensor("norm_f")
        let aT = try f.tensor("A")
        let inWqT = try f.tensor("in_proj.wq")

        let L = convWT.shape[0]
        let dM = normFT.shape[0]
        let dIn = gnormT.shape[1]
        let cD = convWT.shape[1]
        let dC = convWT.shape[2]
        let nH = aT.shape[1]
        let dS = (cD - dIn) / 2
        let zwDim = inWqT.shape[1]

        self.nLayers = L
        self.dModel = dM
        self.dInner = dIn
        self.cDim = cD
        self.dConv = dC
        self.nHeads = nH
        self.headDim = dIn / nH
        self.dState = dS
        self.zw = zwDim

        func baseAndStride(_ tName: String) throws -> (Int, Int) {
            let t = try f.tensor(tName)
            return (t.offset, t.nbytes / L)
        }
        (inWqBase, inWqStride) = try baseAndStride("in_proj.wq")
        (inScBase, inScStride) = try baseAndStride("in_proj.scales")
        (inBiBase, inBiStride) = try baseAndStride("in_proj.biases")
        (outWqBase, outWqStride) = try baseAndStride("out_proj.wq")
        (outScBase, outScStride) = try baseAndStride("out_proj.scales")
        (outBiBase, outBiStride) = try baseAndStride("out_proj.biases")
        (convWBase, convWStride) = try baseAndStride("conv_w")
        (convBBase, convBStride) = try baseAndStride("conv_b")
        (dtBiasBase, dtBiasStride) = try baseAndStride("dt_bias")
        (aBase, aStride) = try baseAndStride("A")
        (dBase, dStride) = try baseAndStride("D")
        (normBase, normStride) = try baseAndStride("norm")
        (gnormBase, gnormStride) = try baseAndStride("gnorm")
        self.normFOffset = normFT.offset

        // Align per-layer state slices to 256 bytes for direct Metal buffer offset binding
        let cSlice = ((cD * (dC - 1) * MemoryLayout<Float>.size + 255) / 256) * 256
        let sSlice = ((dIn * dS * MemoryLayout<UInt16>.size + 255) / 256) * 256
        self.convLayerStride = cSlice
        self.ssmLayerStride = sSlice

        let dev = ctx.device
        self.convStateBuf = dev.makeBuffer(length: L * cSlice, options: .storageModeShared)!
        self.ssmStateBuf = dev.makeBuffer(length: L * sSlice, options: .storageModeShared)!
        self.hBuf = dev.makeBuffer(length: dM * 4, options: .storageModeShared)!
        self.hNormBuf = dev.makeBuffer(length: dM * 4, options: .storageModeShared)!
        self.zBuf = dev.makeBuffer(length: zwDim * 4, options: .storageModeShared)!
        self.xConvBuf = dev.makeBuffer(length: cD * 4, options: .storageModeShared)!
        self.yBuf = dev.makeBuffer(length: dIn * 4, options: .storageModeShared)!
        self.yNormBuf = dev.makeBuffer(length: dIn * 4, options: .storageModeShared)!
        resetState()
    }

    func resetState() {
        memset(convStateBuf.contents(), 0, convStateBuf.length)
        memset(ssmStateBuf.contents(), 0, ssmStateBuf.length)
    }

    /// Encodes one full Mamba-2 forward token step (`embed -> L blocks -> norm_f -> hNormBuf`) into `encoder`.
    func encodeStep(encoder: MTLComputeCommandEncoder, ctx: MambaMetalContext, head: MambaHeadGPU, tokenID: Int32, useSpecial80m: Bool) {
        head.encodeEmbed(encoder: encoder, ctx: ctx, tokenID: tokenID, useSpecial80m: useSpecial80m, outBuf: hBuf)

        let wBuf = file.metalBuffer
        var dModelU = UInt32(dModel)
        var dInnerU = UInt32(dInner)

        struct QMV4Params { var out_dim: UInt32; var in_dim: UInt32; var add_residual: UInt32 }
        var inProjP = QMV4Params(out_dim: UInt32(zw), in_dim: UInt32(dModel), add_residual: 0)
        var outProjP = QMV4Params(out_dim: UInt32(dModel), in_dim: UInt32(dInner), add_residual: 1)

        struct ConvParams { var d_inner: UInt32; var c_dim: UInt32 }
        var convP = ConvParams(d_inner: UInt32(dInner), c_dim: UInt32(cDim))

        struct SSMParams { var d_inner: UInt32; var c_dim: UInt32; var headdim: UInt32; var d_state: UInt32 }
        var ssmP = SSMParams(d_inner: UInt32(dInner), c_dim: UInt32(cDim), headdim: UInt32(headDim), d_state: UInt32(dState))

        let tg256 = MTLSize(width: 256, height: 1, depth: 1)
        let tg128 = MTLSize(width: 128, height: 1, depth: 1)
        let oneGroup = MTLSize(width: 1, height: 1, depth: 1)
        let inProjGroups = MTLSize(width: (zw + 3) / 4, height: 1, depth: 1)
        let outProjGroups = MTLSize(width: (dModel + 3) / 4, height: 1, depth: 1)
        let convGroups = MTLSize(width: (cDim + 255) / 256, height: 1, depth: 1)
        let ssmGroups = MTLSize(width: (dInner + 255) / 256, height: 1, depth: 1)

        for l in 0..<nLayers {
            // 1. RMSNorm(h, lay.norm) -> hNormBuf
            encoder.setComputePipelineState(ctx.rmsNormPSO)
            encoder.setBuffer(hBuf, offset: 0, index: 0)
            encoder.setBuffer(wBuf, offset: normBase + l * normStride, index: 1)
            encoder.setBuffer(hNormBuf, offset: 0, index: 2)
            encoder.setBytes(&dModelU, length: 4, index: 3)
            encoder.dispatchThreadgroups(oneGroup, threadsPerThreadgroup: tg256)

            // 2. in_proj QMV4(hNormBuf) -> zBuf
            encoder.setComputePipelineState(ctx.qmvInt4PSO)
            encoder.setBuffer(wBuf, offset: inWqBase + l * inWqStride, index: 0)
            encoder.setBuffer(wBuf, offset: inScBase + l * inScStride, index: 1)
            encoder.setBuffer(wBuf, offset: inBiBase + l * inBiStride, index: 2)
            encoder.setBuffer(hNormBuf, offset: 0, index: 3)
            encoder.setBuffer(hBuf, offset: 0, index: 4)
            encoder.setBuffer(zBuf, offset: 0, index: 5)
            encoder.setBytes(&inProjP, length: 12, index: 6)
            encoder.dispatchThreadgroups(inProjGroups, threadsPerThreadgroup: tg128)

            // 3. Causal Conv1d + SiLU + in-place conv state shift -> xConvBuf
            encoder.setComputePipelineState(ctx.convSiluPSO)
            encoder.setBuffer(zBuf, offset: 0, index: 0)
            encoder.setBuffer(convStateBuf, offset: l * convLayerStride, index: 1)
            encoder.setBuffer(wBuf, offset: convWBase + l * convWStride, index: 2)
            encoder.setBuffer(wBuf, offset: convBBase + l * convBStride, index: 3)
            encoder.setBuffer(xConvBuf, offset: 0, index: 4)
            encoder.setBytes(&convP, length: 8, index: 5)
            encoder.dispatchThreadgroups(convGroups, threadsPerThreadgroup: tg256)

            // 4. Selective SSM state update (float16 state) + D skip + SiLU(z) gate -> yBuf
            encoder.setComputePipelineState(ctx.ssmGatePSO)
            encoder.setBuffer(ssmStateBuf, offset: l * ssmLayerStride, index: 0)
            encoder.setBuffer(xConvBuf, offset: 0, index: 1)
            encoder.setBuffer(zBuf, offset: 0, index: 2)
            encoder.setBuffer(wBuf, offset: dtBiasBase + l * dtBiasStride, index: 3)
            encoder.setBuffer(wBuf, offset: aBase + l * aStride, index: 4)
            encoder.setBuffer(wBuf, offset: dBase + l * dStride, index: 5)
            encoder.setBuffer(yBuf, offset: 0, index: 6)
            encoder.setBytes(&ssmP, length: 16, index: 7)
            encoder.dispatchThreadgroups(ssmGroups, threadsPerThreadgroup: tg256)

            // 5. RMSNorm(yBuf, lay.gnorm) -> yNormBuf
            encoder.setComputePipelineState(ctx.rmsNormPSO)
            encoder.setBuffer(yBuf, offset: 0, index: 0)
            encoder.setBuffer(wBuf, offset: gnormBase + l * gnormStride, index: 1)
            encoder.setBuffer(yNormBuf, offset: 0, index: 2)
            encoder.setBytes(&dInnerU, length: 4, index: 3)
            encoder.dispatchThreadgroups(oneGroup, threadsPerThreadgroup: tg256)

            // 6. out_proj QMV4(yNormBuf) + residual hBuf -> hBuf
            encoder.setComputePipelineState(ctx.qmvInt4PSO)
            encoder.setBuffer(wBuf, offset: outWqBase + l * outWqStride, index: 0)
            encoder.setBuffer(wBuf, offset: outScBase + l * outScStride, index: 1)
            encoder.setBuffer(wBuf, offset: outBiBase + l * outBiStride, index: 2)
            encoder.setBuffer(yNormBuf, offset: 0, index: 3)
            encoder.setBuffer(hBuf, offset: 0, index: 4)
            encoder.setBuffer(hBuf, offset: 0, index: 5)
            encoder.setBytes(&outProjP, length: 12, index: 6)
            encoder.dispatchThreadgroups(outProjGroups, threadsPerThreadgroup: tg128)
        }

        // Final norm_f(hBuf) -> hNormBuf
        encoder.setComputePipelineState(ctx.rmsNormPSO)
        encoder.setBuffer(hBuf, offset: 0, index: 0)
        encoder.setBuffer(wBuf, offset: normFOffset, index: 1)
        encoder.setBuffer(hNormBuf, offset: 0, index: 2)
        encoder.setBytes(&dModelU, length: 4, index: 3)
        encoder.dispatchThreadgroups(oneGroup, threadsPerThreadgroup: tg256)
    }

    func copyFinalHidden() -> [Float] {
        let ptr = hNormBuf.contents().assumingMemoryBound(to: Float.self)
        return Array(UnsafeBufferPointer(start: ptr, count: dModel))
    }
}
