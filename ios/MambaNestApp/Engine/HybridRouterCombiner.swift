import Foundation
import Accelerate

/// Native Swift + Accelerate (`vDSP`) implementation of:
///   1. `HybridMambaCentroidRouter` (81M Mamba-2 router + 16,384-d TF-IDF centroids + `pi` domain boosts)
///   2. `HiddenCombiner` (`Aligned-Set-MLP-64` hidden-space expert panel combiner)
///   3. `DualWidthGateMLP64` (`12 -> 64 (SiLU) -> 64 (SiLU) -> 1` per-token seed-vs-expert mixture gate)
final class HybridRouterCombiner {
    let expertIDs: [String]          // length N_exp (8)
    let classes: [String]            // ["seed"] + expertIDs (9)
    let betaTfidf: Float
    let nAnchors: Int

    private let routerBody: MambaBodyGPU
    private let routerAuxFile: MBNFile
    private let routerHeadW: [Float] // (1 + N_exp) * 1024
    private let routerHeadB: [Float] // (1 + N_exp)
    private let idf16k: [Float]      // 16384

    // Combiner & DualWidthGate weights
    private let cgFile: MBNFile
    private let alignScale: [Float]  // N_exp * 1024
    private let alignBias: [Float]   // N_exp * 1024
    private let combInW: [Float]     // 64 * 1024
    private let combInB: [Float]     // 64
    private let combQW: [Float]      // 64 * 64
    private let combQB: [Float]      // 64
    private let combKW: [Float]      // 64 * 64
    private let combKB: [Float]      // 64
    private let combHW: [Float]      // 64 * 128
    private let combHB: [Float]      // 64
    private let combGeomW: [Float]   // 64 * 5
    private let combGeomB: [Float]   // 64
    private let combOutW: [Float]    // 64
    private let combOutB: Float
    private let priorEta: Float

    private let gateFc1W: [Float]    // 64 * 12
    private let gateFc1B: [Float]    // 64
    private let gateFc2W: [Float]    // 64 * 64
    private let gateFc2B: [Float]    // 64
    private let gateFc3W: [Float]    // 64
    private let gateFc3B: Float

    var mappedBytes: Int {
        routerBody.file.metalBuffer.length + routerAuxFile.metalBuffer.length + cgFile.metalBuffer.length
    }

    init(
        expertIDs: [String],
        routerBodyURL: URL,
        routerAuxURL: URL,
        combinerGateURL: URL,
        ctx: MambaMetalContext
    ) throws {
        self.expertIDs = expertIDs
        self.classes = ["seed"] + expertIDs
        self.routerBody = try MambaBodyGPU(name: "router_81m", url: routerBodyURL, ctx: ctx)
        let rAux = try MBNFile(url: routerAuxURL, device: ctx.device)
        self.routerAuxFile = rAux
        self.betaTfidf = Float((rAux.metaDict["beta_tfidf"] as? Double) ?? 1.25)
        self.nAnchors = (rAux.metaDict["n_anchors"] as? Int) ?? 256
        self.routerHeadW = try rAux.floatArray("head.w")
        self.routerHeadB = try rAux.floatArray("head.b")
        self.idf16k = try rAux.floatArray("idf")

        let cg = try MBNFile(url: combinerGateURL, device: ctx.device)
        self.cgFile = cg
        self.alignScale = try cg.floatArray("align.scale")
        self.alignBias = try cg.floatArray("align.bias")
        self.combInW = try cg.floatArray("comb.in_proj.weight")
        self.combInB = try cg.floatArray("comb.in_proj.bias")
        self.combQW = try cg.floatArray("comb.q_proj.weight")
        self.combQB = try cg.floatArray("comb.q_proj.bias")
        self.combKW = try cg.floatArray("comb.k_proj.weight")
        self.combKB = try cg.floatArray("comb.k_proj.bias")
        self.combHW = try cg.floatArray("comb.h_proj.weight")
        self.combHB = try cg.floatArray("comb.h_proj.bias")
        self.combGeomW = try cg.floatArray("comb.geom_proj.weight")
        self.combGeomB = try cg.floatArray("comb.geom_proj.bias")
        self.combOutW = try cg.floatArray("comb.out_proj.weight")
        self.combOutB = (try cg.floatArray("comb.out_proj.bias")).first ?? 0.0
        self.priorEta = (try cg.floatArray("comb.prior_eta")).first ?? 1.0

        self.gateFc1W = try cg.floatArray("gate.fc1.weight")
        self.gateFc1B = try cg.floatArray("gate.fc1.bias")
        self.gateFc2W = try cg.floatArray("gate.fc2.weight")
        self.gateFc2B = try cg.floatArray("gate.fc2.bias")
        self.gateFc3W = try cg.floatArray("gate.fc3.weight")
        self.gateFc3B = (try cg.floatArray("gate.fc3.bias")).first ?? 0.0
    }

    // MARK: - Dense Linear Helper (Accelerate)
    @inline(__always)
    private static func matvec(_ W: [Float], rows: Int, cols: Int, x: [Float], bias: [Float]) -> [Float] {
        var out = bias
        W.withUnsafeBufferPointer { wPtr in
            x.withUnsafeBufferPointer { xPtr in
                for r in 0..<rows {
                    var dotVal: Float = 0
                    vDSP_dotpr(wPtr.baseAddress! + r * cols, 1, xPtr.baseAddress!, 1, &dotVal, vDSP_Length(cols))
                    out[r] += dotVal
                }
            }
        }
        return out
    }

    @inline(__always)
    private static func silu(_ v: [Float]) -> [Float] {
        v.map { x in x / (1.0 + exp(-x)) }
    }

    // MARK: - Hybrid Router (`81M` Mamba + `16,384`-d TF-IDF Centroids + Domain Rules)
    func route(
        contextTokens: [Int32],
        latestUserText: String,
        hasToolResult: Bool,
        hasWebResult: Bool,
        k: Int,
        head81m: MambaHeadGPU,
        ctx: MambaMetalContext
    ) -> (members: [String], logWeights: [Float], displayWeights: [Float]) {
        guard k > 1, !expertIDs.isEmpty else {
            return (["seed"], [0.0], [1.0])
        }

        // 1. Run 11-block 81M Mamba router over tail of contextTokens (up to last 256 tokens)
        routerBody.resetState()
        let slice = Array(contextTokens.suffix(256))
        if !slice.isEmpty {
            let chunk = 32
            var i = 0
            while i < slice.count {
                let end = min(slice.count, i + chunk)
                autoreleasepool {
                    if let cmd = ctx.queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() {
                        for j in i..<end {
                            let tk = slice[j] >= 200_027 ? 198 : slice[j]
                            routerBody.encodeStep(encoder: enc, ctx: ctx, head: head81m, tokenID: tk, useSpecial80m: false)
                        }
                        enc.endEncoding()
                        cmd.commit()
                        cmd.waitUntilCompleted()
                    }
                }
                i = end
            }
        }
        let hRouter = routerBody.copyFinalHidden()
        var scores = Self.matvec(routerHeadW, rows: classes.count, cols: 1024, x: hRouter, bias: routerHeadB)

        // 2. 16,384-bucket sparse TF-IDF centroid cosine
        var bucketCounts: [Int: Int] = [:]
        for tk in slice where tk >= 0 && tk < 199_999 {
            let prod = (UInt64(UInt32(bitPattern: tk)) &* 0x9E3779B1) & 0xFFFFFFFF
            let bkt = Int(prod >> 18)
            bucketCounts[bkt, default: 0] += 1
        }
        if !bucketCounts.isEmpty,
           let (ancPtr, ancShape) = try? routerAuxFile.float16Ptr("anchor_centroids"),
           let (expPtr, expShape) = try? routerAuxFile.float16Ptr("expert_centroids") {
            var qPairs: [(Int, Float)] = []
            var normSq: Float = 0
            for (bkt, cnt) in bucketCounts {
                let w = (1.0 + log(Float(cnt))) * idf16k[bkt]
                qPairs.append((bkt, w))
                normSq += w * w
            }
            if normSq > 1e-12 {
                let invNorm = 1.0 / sqrt(normSq)
                for idx in 0..<qPairs.count { qPairs[idx].1 *= invNorm }

                var anchorTop: Float = -1e9
                let nA = ancShape[0]
                for a in 0..<nA {
                    let rowBase = a * 16384
                    var c: Float = 0
                    for (bkt, qw) in qPairs {
                        c += Float(Float16(bitPattern: ancPtr[rowBase + bkt])) * qw
                    }
                    if c > anchorTop { anchorTop = c }
                }

                let nE = expShape[0]
                for e in 0..<nE {
                    let rowBase = e * 16384
                    var c: Float = 0
                    for (bkt, qw) in qPairs {
                        c += Float(Float16(bitPattern: expPtr[rowBase + bkt])) * qw
                    }
                    scores[1 + e] += betaTfidf * (c - anchorTop)
                }
            }
        }

        // 3. Domain routing invariants from `router_2048_mlx.py`
        let uLow = latestUserText.lowercased()
        let topExpScore = scores.dropFirst().max() ?? 0.0

        func idxOf(_ id: String) -> Int? {
            if let eIdx = expertIDs.firstIndex(of: id) { return 1 + eIdx }
            return nil
        }

        if hasToolResult, let hc = idxOf("pi81m-v2r11-human-chat-math") {
            scores[hc] = -1e9
        }
        if hasToolResult && !hasWebResult, let lw = idxOf("pi81m-v2r11-liveweb-grounding") {
            scores[lw] = -1e9
        }
        if hasWebResult || uLow.range(of: #"\b(?:weather|weatehr|forecast|stock|shares?|trading|price|who\s+is|when\s+was|wikipedia|news)\b"#, options: .regularExpression) != nil {
            if let lw = idxOf("pi81m-v2r11-liveweb-grounding") {
                scores[lw] = max(scores[lw], topExpScore + 2.2)
            }
        }
        let isMemQuery = uLow.range(of: #"\b(?:remember|my\s+name|who\s+am\s+i|earlier|told\s+you|first\s+message)\b"#, options: .regularExpression) != nil
        if isMemQuery {
            if let mr = idxOf("pi81m-v2r11-memgpt-persona-recall") {
                scores[mr] = max(scores[mr], topExpScore + 2.4)
            }
        } else if let mr = idxOf("pi81m-v2r11-memgpt-persona-recall") {
            // Never let `memgpt-persona-recall` take rank #1 (`top_exp`) on non-memory turns
            let bestOther = (1..<scores.count).filter { $0 != mr }.map { scores[$0] }.max() ?? 0.0
            if scores[mr] >= bestOther {
                scores[mr] = bestOther - 0.10
            }
        }

        let hasLocalFileCue = uLow.range(of: #"\b[\w.-]+\.(?:py|swift|js|ts|md|json|txt|sh)\b|\b(?:workspace|file|files|folder|directory|read|edit|write|bash)\b"#, options: .regularExpression) != nil
        if hasLocalFileCue {
            if let ws = idxOf("pi81m-v2r11-workspace-refactor") {
                scores[ws] = max(scores[ws], topExpScore + 2.3)
            }
        } else if let ws = idxOf("pi81m-v2r11-workspace-refactor") {
            scores[ws] = -1e9
        }
        if uLow.range(of: #"\b(?:python|swift|algorithm|sort|quicksort|function|class|binary\s+search|code)\b"#, options: .regularExpression) != nil {
            if let pa = idxOf("pi81m-v2r11-python-algorithms") {
                scores[pa] = max(scores[pa], topExpScore + 2.0)
            }
        }

        // Pick top `k - 1` experts
        let nPick = min(k - 1, expertIDs.count)
        let ranked = (0..<expertIDs.count)
            .map { e in (expertIDs[e], scores[1 + e]) }
            .sorted { $0.1 > $1.1 }
        let chosen = ranked.prefix(nPick)

        var members = ["seed"]
        var logw = [scores[0]]
        for (eid, sc) in chosen {
            members.append(eid)
            logw.append(sc)
        }

        // Normalized softmax weights for UI display
        let maxL = logw.max() ?? 0
        let exps = logw.map { exp($0 - maxL) }
        let sumE = max(exps.reduce(0, +), 1e-9)
        let probs = exps.map { $0 / sumE }
        return (members, logw, probs)
    }

    // MARK: - HiddenCombiner (`Aligned-Set-MLP-64`)
    /// Fuses `k_exp` `81M` expert hidden states `(k_exp, 1024)` into a single aligned `1024`-d vector in the `81M` head frame.
    func fuseExperts(
        expertHiddens: [[Float]],
        expertNames: [String],
        expertLogWeights: [Float],
        mode: String
    ) -> (hMix: [Float], weights: [Float]) {
        let kExp = expertHiddens.count
        precondition(kExp >= 1)

        // 1. Diagonal affine alignment into shared 81M head frame (`h * exp(align.a) + align.c`)
        var za = [[Float]](repeating: [Float](repeating: 0, count: 1024), count: kExp)
        for s in 0..<kExp {
            let h = expertHiddens[s]
            if let eIdx = expertIDs.firstIndex(of: expertNames[s]) {
                let base = eIdx * 1024
                for d in 0..<1024 {
                    za[s][d] = h[d] * alignScale[base + d] + alignBias[base + d]
                }
            } else {
                za[s] = h
            }
        }

        if kExp == 1 {
            return (za[0], [1.0])
        }

        if mode == "equal" {
            let w = 1.0 / Float(kExp)
            var mix = [Float](repeating: 0, count: 1024)
            for s in 0..<kExp {
                for d in 0..<1024 { mix[d] += w * za[s][d] }
            }
            return (mix, [Float](repeating: w, count: kExp))
        }

        let maxLw = expertLogWeights.max() ?? 0
        let expLw = expertLogWeights.map { exp($0 - maxLw) }
        let sumLw = max(expLw.reduce(0, +), 1e-9)
        let lse = maxLw + log(sumLw)
        let lw = expertLogWeights.map { $0 - lse }

        if mode == "router" {
            let rw = expLw.map { $0 / sumLw }
            var mix = [Float](repeating: 0, count: 1024)
            for s in 0..<kExp {
                for d in 0..<1024 { mix[d] += rw[s] * za[s][d] }
            }
            return (mix, rw)
        }

        // `Aligned-Set-MLP-64` (`fuse_experts_only_mx` exact math)
        var pMat = [[Float]]()
        pMat.reserveCapacity(kExp)
        for s in 0..<kExp {
            let scaled = za[s].map { $0 * (1.0 / 32.0) }
            pMat.append(Self.silu(Self.matvec(combInW, rows: 64, cols: 1024, x: scaled, bias: combInB)))
        }

        var ctx = [Float](repeating: 0, count: 64)
        for s in 0..<kExp {
            for j in 0..<64 { ctx[j] += pMat[s][j] / Float(kExp) }
        }
        let qVec = Self.matvec(combQW, rows: 64, cols: 64, x: ctx, bias: combQB)

        // Geometric features (`rms/8, cos_anchor, cos_panel, is_seed=0, lw`)
        var uMat = [[Float]](repeating: [Float](repeating: 0, count: 1024), count: kExp)
        var rmsArr = [Float](repeating: 0, count: kExp)
        var uMean = [Float](repeating: 0, count: 1024)
        for s in 0..<kExp {
            var sumSq: Float = 0
            vDSP_svesq(za[s], 1, &sumSq, vDSP_Length(1024))
            rmsArr[s] = sqrt(sumSq / 1024.0 + 1e-6) * 0.125
            let inv = 1.0 / sqrt(sumSq + 1e-6)
            for d in 0..<1024 {
                let uv = za[s][d] * inv
                uMat[s][d] = uv
                uMean[d] += uv / Float(kExp)
            }
        }
        var uMeanSq: Float = 0
        vDSP_svesq(uMean, 1, &uMeanSq, vDSP_Length(1024))
        let uAncInv = 1.0 / sqrt(uMeanSq + 1e-6)
        let uAnchor = uMean.map { $0 * uAncInv }

        var rawScores = [Float](repeating: 0, count: kExp)
        let invSqrtW: Float = 1.0 / 8.0 // 1 / sqrt(64)
        for s in 0..<kExp {
            let kVec = Self.matvec(combKW, rows: 64, cols: 64, x: pMat[s], bias: combKB)
            var qk: Float = 0
            vDSP_dotpr(qVec, 1, kVec, 1, &qk, 64)
            qk *= invSqrtW

            var cat = [Float](repeating: 0, count: 128)
            for j in 0..<64 {
                cat[j] = pMat[s][j]
                cat[64 + j] = pMat[s][j] - ctx[j]
            }
            var hs0 = Self.matvec(combHW, rows: 64, cols: 128, x: cat, bias: combHB)

            var cosAnc: Float = 0
            var cosPan: Float = 0
            vDSP_dotpr(uMat[s], 1, uAnchor, 1, &cosAnc, 1024)
            vDSP_dotpr(uMat[s], 1, uMean, 1, &cosPan, 1024)
            let gFeat: [Float] = [rmsArr[s], cosAnc, cosPan, 0.0, lw[s]]
            let gProj = Self.matvec(combGeomW, rows: 64, cols: 5, x: gFeat, bias: combGeomB)
            for j in 0..<64 { hs0[j] += gProj[j] }

            let hs = Self.silu(hs0)
            var outDot: Float = 0
            vDSP_dotpr(combOutW, 1, hs, 1, &outDot, 64)
            let delta = outDot + combOutB + qk
            rawScores[s] = delta + priorEta * lw[s]
        }

        let maxS = rawScores.max() ?? 0
        let expS = rawScores.map { exp($0 - maxS) }
        let sumS = max(expS.reduce(0, +), 1e-9)
        let b = expS.map { $0 / sumS }

        var hMix = [Float](repeating: 0, count: 1024)
        for s in 0..<kExp {
            let bw = b[s]
            for d in 0..<1024 { hMix[d] += bw * za[s][d] }
        }
        return (hMix, b)
    }

    // MARK: - DualWidthGateMLP64 (`12 -> 64 -> 64 -> 1`) from 6-element GPU pre-reduced stats (`0` CPU 200k loops!)
    /// `seedStats` / `expStats`: `[entropy, top1_lp, top2_lp, float(top1_idx), lp_200021, lp_200028]`
    func predictSeedWeightFromStats(
        seedStats: UnsafePointer<Float>,
        expStats: UnsafePointer<Float>,
        seedSize: String,
        defaultSeedWeight: Float,
        afterToolResult: Bool
    ) -> Float {
        let hsRaw = seedStats[0]
        let heRaw = expStats[0]
        let maxS1 = seedStats[1]
        let maxS2 = seedStats[2]
        let idxS1 = Int(seedStats[3])
        let maxE1 = expStats[1]
        let maxE2 = expStats[2]
        let idxE1 = Int(expStats[3])

        let hs = min(max(hsRaw, 0.0), 12.0)
        let he = min(max(heRaw, 0.0), 12.0)
        let t1s = min(max(maxS1, -12.0), 0.0)
        let t1e = min(max(maxE1, -12.0), 0.0)
        let ms = min(max(maxS1 - maxS2, 0.0), 12.0)
        let me = min(max(maxE1 - maxE2, 0.0), 12.0)
        let agree: Float = (idxS1 == idxE1) ? 1.0 : 0.0
        let lpt = min(max(expStats[4], -12.0), 0.0) * (1.0 / 6.0)
        let lpg = min(max(expStats[5], -12.0), 0.0) * (1.0 / 6.0)

        let pClipped = min(max(defaultSeedWeight, 0.05), 0.95)
        let logitPrior = log(pClipped / (1.0 - pClipped))

        let x: [Float] = [
            logitPrior,
            hs * 0.25,
            he * 0.25,
            (he - hs) * 0.5,
            t1s * 0.25,
            t1e * 0.25,
            (t1s - t1e) * 0.5,
            ms * 0.25,
            me * 0.25,
            agree,
            lpt,
            lpg,
        ]

        let h1 = Self.silu(Self.matvec(gateFc1W, rows: 64, cols: 12, x: x, bias: gateFc1B))
        let h2 = Self.silu(Self.matvec(gateFc2W, rows: 64, cols: 64, x: h1, bias: gateFc2B))
        var dot3: Float = 0
        vDSP_dotpr(gateFc3W, 1, h2, 1, &dot3, 64)
        let rawW = 1.0 / (1.0 + exp(-(logitPrior + dot3 + gateFc3B)))

        let floorW: Float
        let confFloorW: Float
        switch seedSize {
        case "800m":
            floorW = afterToolResult ? 0.84 : 0.72
            confFloorW = 0.86
        case "400m":
            floorW = afterToolResult ? 0.72 : 0.58
            confFloorW = 0.75
        case "80m":
            floorW = 0.50
            confFloorW = 0.58
        case "40m":
            floorW = 0.18
            confFloorW = 0.25
        default:
            floorW = 0.08
            confFloorW = 0.12
        }
        let effFloor = (hs < he) ? max(floorW, confFloorW) : floorW
        return min(max(rawW, effFloor), 0.96)
    }
}
