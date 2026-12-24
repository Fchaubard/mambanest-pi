import Foundation
import Metal
import Accelerate
import Darwin
import os

/// Live runtime settings matching `pi` harness slash commands (`/seed_size`, `/k`, `/reroute`, `/weights`, `/tools`, `/tape`, `/temp`, `/minp`, `/topk`, `/rep`, `/max`).
struct NestSettings: Codable, Equatable {
    var seedSize: String = "800m"
    var k: Int = 4
    var rerouteCadence: String = "turn"   // "turn", "once", "2048", "1024"
    var weightsMode: String = "combiner"  // "combiner", "router", "equal"
    var toolsEnabled: Bool = true
    var tapeEnabled: Bool = true
    var temperature: Float = 0.06
    var minP: Float = 0.08
    var topK: Int = 0
    var repetitionPenalty: Float = 1.10
    var maxTokens: Int = 512
}

/// Telemetry snapshot mirroring `pi` harness `/status` and `/nest` footer line.
struct NestTelemetry: Equatable {
    var tokPerSec: Double = 0.0
    var ttftSec: Double = 0.0
    var lastTokens: Int = 0
    var finishReason: String = "ready"
    var seedSize: String = "800m"
    var k: Int = 4
    var activeBodies: [(name: String, weight: Float)] = [("seed(800m)", 1.0)]
    var ramMB: Int = 0
    var weightsMB: Int = 0
    var heapMB: Int = 0
    var availHeadroomMB: Int = 0
    var tapeLookupsLast: Int = 0
    var tapeHitsLast: Int = 0
    var tapeLookupsTotal: Int = 0
    var tapeHitsTotal: Int = 0
    var tokensInChat: Int = 0
    var routerCalls: Int = 0
    var gpuName: String = "Apple Metal GPU"

    static func == (lhs: NestTelemetry, rhs: NestTelemetry) -> Bool {
        lhs.tokPerSec == rhs.tokPerSec &&
        lhs.lastTokens == rhs.lastTokens &&
        lhs.seedSize == rhs.seedSize &&
        lhs.k == rhs.k &&
        lhs.ramMB == rhs.ramMB &&
        lhs.tokensInChat == rhs.tokensInChat &&
        lhs.routerCalls == rhs.routerCalls
    }

    var ramShortString: String {
        if ramMB >= 1000 {
            return String(format: "%.2f GB", Double(ramMB) / 1024.0)
        }
        return "\(ramMB) MB"
    }

    var footerLine: String {
        let speedStr = lastTokens > 0 ? "\(Int(round(tokPerSec))) tok/s" : "ready"
        let mixStr: String
        if k <= 1 || activeBodies.count <= 1 {
            mixStr = "\(seedSize) (k=1)"
        } else {
            mixStr = "\(seedSize)+\(activeBodies.count - 1) (k=\(activeBodies.count))"
        }
        let ctxStr = tokensInChat >= 1000 ? String(format: "%.1fk ctx", Double(tokensInChat) / 1000.0) : "\(tokensInChat) tok"
        return "\(speedStr) · \(ramShortString) RAM · \(mixStr) · \(ctxStr)"
    }
}

enum StreamEvent {
    case textDelta(String)
    case toolCall(name: String, argumentsJSON: String, raw: String)
    case grepLookup(query: String, hadHit: Bool)
    case telemetry(NestTelemetry)
}

/// Complete On-Device MambaNest Dual-Width Mixture + Router + Combiner + MemGPT Tape Inference Session.
final class MambaSessionEngine: @unchecked Sendable {
    let modelsDir: URL
    let manifest: PackManifest
    let metal: MambaMetalContext
    let tokenizer: SomaTokenizer
    let tape: MemGPTTape
    let routerCombiner: HybridRouterCombiner

    private let shared81mHead: MambaHeadGPU
    private var activeSeedSize: String = ""
    private var seedBody: MambaBodyGPU!
    private var seedHead: MambaHeadGPU!
    private var expertBodiesCache: [String: MambaBodyGPU] = [:]

    private let seedLogitsBuf: MTLBuffer
    private let expLogitsBuf: MTLBuffer
    private let lpSeedBuf: MTLBuffer
    private let lpExpBuf: MTLBuffer
    private let lmMixBuf: MTLBuffer
    private let seedStatsBuf: MTLBuffer
    private let expStatsBuf: MTLBuffer
    private let fusedExpHiddenBuf: MTLBuffer

    // Active working context state
    private var pendingAdvanceTok: Int32? = nil
    private(set) var sessionTokens: [Int32] = []
    private(set) var activeMembers: [String] = ["seed"]
    private var activeLogWeights: [Float] = [0.0]
    private var activeDisplayWeights: [Float] = [1.0]
    private var recentTokens: [Int32] = []
    private var generatedTurnTokens: [Int32] = []
    private var inToolCallGreedy: Bool = false

    private(set) var telemetry = NestTelemetry()

    init(modelsDir: URL) throws {
        self.modelsDir = modelsDir
        let manData = try Data(contentsOf: modelsDir.appendingPathComponent("pack_manifest.json"))
        let man = try JSONDecoder().decode(PackManifest.self, from: manData)
        self.manifest = man

        let ctx = try MambaMetalContext()
        self.metal = ctx
        self.tokenizer = try SomaTokenizer(tiktokenURL: modelsDir.appendingPathComponent(man.tokenizer_file))
        self.tape = MemGPTTape(tokenizer: self.tokenizer)

        self.shared81mHead = try MambaHeadGPU(url: modelsDir.appendingPathComponent(man.shared_81m_head_file), ctx: ctx)
        self.routerCombiner = try HybridRouterCombiner(
            expertIDs: man.experts.map(\.id),
            routerBodyURL: modelsDir.appendingPathComponent(man.router_body_file),
            routerAuxURL: modelsDir.appendingPathComponent(man.router_aux_file),
            combinerGateURL: modelsDir.appendingPathComponent(man.combiner_gate_file),
            ctx: ctx
        )

        let vBytes = SomaTokenizer.vocabSize * MemoryLayout<Float>.size
        self.seedLogitsBuf = ctx.device.makeBuffer(length: vBytes, options: .storageModeShared)!
        self.expLogitsBuf = ctx.device.makeBuffer(length: vBytes, options: .storageModeShared)!
        self.lpSeedBuf = ctx.device.makeBuffer(length: vBytes, options: .storageModeShared)!
        self.lpExpBuf = ctx.device.makeBuffer(length: vBytes, options: .storageModeShared)!
        self.lmMixBuf = ctx.device.makeBuffer(length: vBytes, options: .storageModeShared)!
        self.seedStatsBuf = ctx.device.makeBuffer(length: 8 * MemoryLayout<Float>.size, options: .storageModeShared)!
        self.expStatsBuf = ctx.device.makeBuffer(length: 8 * MemoryLayout<Float>.size, options: .storageModeShared)!
        self.fusedExpHiddenBuf = ctx.device.makeBuffer(length: 1024 * MemoryLayout<Float>.size, options: .storageModeShared)!

        self.telemetry.gpuName = ctx.device.name
        try setSeedSize(man.default_seed)
        // Preload the 4 most common 81M routed experts before the user types so first-turn TTFT is instant
        for preID in [
            "pi81m-v2r11-human-chat-math",
            "pi81m-v2r11-liveweb-grounding",
            "pi81m-v2r11-python-algorithms",
            "pi81m-v2r11-memgpt-persona-recall",
        ] {
            _ = try? expertBody(for: preID)
        }
        updateMemoryTelemetry()
    }

    // MARK: - Live `/seed_size` Hot-Swap & Expert Cache
    func setSeedSize(_ target: String) throws {
        flushPendingAdvanceNow()
        let sz = manifest.seeds[target] != nil ? target : manifest.default_seed
        guard sz != activeSeedSize, let entry = manifest.seeds[sz] else { return }

        // Release old seed mmap pages before mapping new seed to keep iPhone peak memory low
        seedBody = nil
        seedHead = nil

        let bURL = modelsDir.appendingPathComponent(entry.body_file)
        self.seedBody = try MambaBodyGPU(name: "seed_\(sz)", url: bURL, ctx: metal)
        if entry.shares_81m_head {
            self.seedHead = shared81mHead
        } else {
            let hURL = modelsDir.appendingPathComponent(entry.head_file)
            self.seedHead = try MambaHeadGPU(url: hURL, ctx: metal)
        }
        self.activeSeedSize = sz
        self.telemetry.seedSize = sz

        // Replay current working episode tokens if mid-conversation
        if !sessionTokens.isEmpty {
            let replay = sessionTokens
            sessionTokens.removeAll()
            seedBody.resetState()
            for (_, eb) in expertBodiesCache { eb.resetState() }
            feedTokens(replay)
        }
        updateMemoryTelemetry()
    }

    private func expertBody(for id: String) throws -> MambaBodyGPU {
        if let cached = expertBodiesCache[id] { return cached }
        guard let entry = manifest.experts.first(where: { $0.id == id }) else {
            throw NSError(domain: "MambaSession", code: 10, userInfo: [NSLocalizedDescriptionKey: "Unknown expert \(id)"])
        }
        // Strictly bound cached 81M bodies to 4 (3 active + 1 hot spare) so unified RAM never grows across domain switches
        evictInactiveExperts(keepingMax: 3)
        let body = try MambaBodyGPU(name: id, url: modelsDir.appendingPathComponent(entry.file), ctx: metal)
        expertBodiesCache[id] = body
        return body
    }

    private func evictInactiveExperts(keepingMax maxCount: Int = 4) {
        guard expertBodiesCache.count > maxCount else { return }
        let activeSet = Set(activeMembers.dropFirst())
        for key in Array(expertBodiesCache.keys) where !activeSet.contains(key) {
            expertBodiesCache.removeValue(forKey: key)
            if expertBodiesCache.count <= maxCount {
                break
            }
        }
    }

    func resetWorkingState(clearArchival: Bool = false) {
        pendingAdvanceTok = nil
        sessionTokens.removeAll()
        recentTokens.removeAll()
        generatedTurnTokens.removeAll()
        inToolCallGreedy = false
        seedBody?.resetState()
        for (_, b) in expertBodiesCache { b.resetState() }
        if clearArchival {
            tape.clear()
            telemetry.tapeLookupsTotal = 0
            telemetry.tapeHitsTotal = 0
            telemetry.routerCalls = 0
        }
        telemetry.tokensInChat = tape.archivalTokens.count
        updateMemoryTelemetry()
    }

    // MARK: - Formatting Chat Turns in Exact SOMA Training Wire Format
    func encodeTurn(role: String, content: String, toolCalls: [String] = []) -> [Int32] {
        var ids: [Int32] = [SomaTokenizer.imStart]
        ids.append(contentsOf: tokenizer.encode("\(role)\n"))
        if role == "tool" {
            ids.append(SomaTokenizer.toolResult)
            ids.append(contentsOf: tokenizer.encode(content))
            ids.append(SomaTokenizer.endToolResult)
            ids.append(SomaTokenizer.imEnd)
            ids.append(contentsOf: tokenizer.newlineTokens)
        } else {
            if !content.isEmpty {
                ids.append(contentsOf: tokenizer.encode(content))
            }
            for tc in toolCalls {
                ids.append(SomaTokenizer.toolCall)
                ids.append(contentsOf: tokenizer.encode(tc))
                ids.append(SomaTokenizer.endToolCall)
            }
            ids.append(SomaTokenizer.imEnd)
            ids.append(contentsOf: tokenizer.newlineTokens)
        }
        return ids
    }

    private func flushPendingAdvance(into enc: MTLComputeCommandEncoder) {
        guard let tok = pendingAdvanceTok else { return }
        pendingAdvanceTok = nil
        let useSp80 = (activeSeedSize == "80m")
        let seedTok = tok >= 200_032 ? 198 : tok
        let activeExps: [MambaBodyGPU] = activeMembers.dropFirst().compactMap { try? expertBody(for: $0) }
        seedBody.encodeStep(encoder: enc, ctx: metal, head: seedHead, tokenID: seedTok, useSpecial80m: useSp80)
        for eb in activeExps {
            eb.encodeStep(encoder: enc, ctx: metal, head: shared81mHead, tokenID: tok, useSpecial80m: false)
        }
        sessionTokens.append(tok)
    }

    private func flushPendingAdvanceNow() {
        guard pendingAdvanceTok != nil else { return }
        autoreleasepool {
            if let cmd = metal.queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() {
                flushPendingAdvance(into: enc)
                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
            }
        }
    }

    /// Batched Metal prefill (encodes up to 16 token steps per `MTLCommandBuffer` without computing 200k head logits!).
    func feedTokens(_ ids: [Int32]) {
        if ids.isEmpty {
            flushPendingAdvanceNow()
            return
        }
        let useSp80 = (activeSeedSize == "80m")
        let activeExps: [MambaBodyGPU] = activeMembers.dropFirst().compactMap { try? expertBody(for: $0) }

        let batchSize = 16
        var idx = 0
        while idx < ids.count {
            let end = min(ids.count, idx + batchSize)
            autoreleasepool {
                if let cmd = metal.queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() {
                    if idx == 0 {
                        flushPendingAdvance(into: enc)
                    }
                    for j in idx..<end {
                        let rawTok = ids[j]
                        let seedTok = rawTok >= 200_032 ? 198 : rawTok
                        seedBody.encodeStep(encoder: enc, ctx: metal, head: seedHead, tokenID: seedTok, useSpecial80m: useSp80)
                        for eb in activeExps {
                            eb.encodeStep(encoder: enc, ctx: metal, head: shared81mHead, tokenID: rawTok, useSpecial80m: false)
                        }
                    }
                    enc.endEncoding()
                    cmd.commit()
                    cmd.waitUntilCompleted()
                }
            }
            idx = end
        }
        sessionTokens.append(contentsOf: ids)
        telemetry.tokensInChat = tape.archivalTokens.count + sessionTokens.count
    }

    // MARK: - Routing Active Mixture Panel
    func reroute(latestUserText: String, hasToolResult: Bool, hasWebResult: Bool, settings: NestSettings) {
        flushPendingAdvanceNow()
        let effK = max(1, min(settings.k, 1 + manifest.experts.count))
        if effK == 1 {
            activeMembers = ["seed"]
            activeLogWeights = [0.0]
            activeDisplayWeights = [1.0]
            telemetry.k = 1
            telemetry.activeBodies = [("seed(\(activeSeedSize))", 1.0)]
            updateMemoryTelemetry()
            return
        }

        let prevExps = Set(activeMembers.dropFirst())
        let (members, logw, disp) = routerCombiner.route(
            contextTokens: sessionTokens,
            latestUserText: latestUserText,
            hasToolResult: hasToolResult,
            hasWebResult: hasWebResult,
            k: effK,
            head81m: shared81mHead,
            ctx: metal
        )
        activeMembers = members
        activeLogWeights = logw
        activeDisplayWeights = disp
        telemetry.routerCalls += 1
        telemetry.k = effK

        // Catch up any newly routed expert on the active working episode tokens
        let newExps = members.dropFirst().filter { !prevExps.contains($0) }
        if !newExps.isEmpty && !sessionTokens.isEmpty {
            let newBodies = newExps.compactMap { try? expertBody(for: $0) }
            for nb in newBodies { nb.resetState() }
            let batchSize = 16
            var idx = 0
            while idx < sessionTokens.count {
                let end = min(sessionTokens.count, idx + batchSize)
                autoreleasepool {
                    if let cmd = metal.queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() {
                        for j in idx..<end {
                            let rawTok = sessionTokens[j]
                            for nb in newBodies {
                                nb.encodeStep(encoder: enc, ctx: metal, head: shared81mHead, tokenID: rawTok, useSpecial80m: false)
                            }
                        }
                        enc.endEncoding()
                        cmd.commit()
                        cmd.waitUntilCompleted()
                    }
                }
                idx = end
            }
        }
        evictInactiveExperts(keepingMax: 4)

        let seedDefW = manifest.seeds[activeSeedSize]?.default_seed_weight ?? 0.68
        let remW = max(0.0, 1.0 - seedDefW)
        let expSum = max(disp.dropFirst().reduce(0, +), 1e-6)
        var uiBodies: [(String, Float)] = [("seed(\(activeSeedSize))", seedDefW)]
        for (i, m) in members.dropFirst().enumerated() {
            uiBodies.append((m, remW * (disp[i + 1] / expSum)))
        }
        telemetry.activeBodies = uiBodies
        updateMemoryTelemetry()
    }

    // MARK: - Single Mixture Log-Prob & Sampler Step
    private func computeNextToken(
        settings: NestSettings,
        banTools: Bool,
        banGrep: Bool,
        afterToolResult: Bool
    ) -> Int32 {
        let V = SomaTokenizer.vocabSize
        let useSp80 = (activeSeedSize == "80m")
        let activeExps: [MambaBodyGPU] = (settings.k > 1) ? activeMembers.dropFirst().compactMap { try? expertBody(for: $0) } : []

        // 1. Fuse deferred body step (seed + active 81M experts) + seed head logits + GPU log_softmax & stats in ONE command buffer!
        autoreleasepool {
            if let cmd = metal.queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() {
                flushPendingAdvance(into: enc)
                seedHead.encodeLogits(encoder: enc, ctx: metal, hiddenBuf: seedBody.hNormBuf, useSpecial80m: useSp80, logitsBuf: seedLogitsBuf)
                metal.encodeLogSoftmaxStats(
                    encoder: enc,
                    logitsBuf: seedLogitsBuf,
                    lpOutBuf: activeExps.isEmpty ? lmMixBuf : lpSeedBuf,
                    statsOutBuf: seedStatsBuf,
                    vocabSize: V
                )
                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
            }
        }

        if !activeExps.isEmpty {
            // 2. Fuse `k - 1` 81M expert hidden vectors via `Aligned-Set-MLP-64` and run ONE 81M head QMV + GPU log_softmax & stats
            let expHiddens = activeExps.map { $0.copyFinalHidden() }
            let expNames = Array(activeMembers.dropFirst())
            let expLogW = Array(activeLogWeights.dropFirst())
            let (hExpMix, _) = routerCombiner.fuseExperts(
                expertHiddens: expHiddens,
                expertNames: expNames,
                expertLogWeights: expLogW,
                mode: settings.weightsMode
            )
            memcpy(fusedExpHiddenBuf.contents(), hExpMix, 1024 * MemoryLayout<Float>.size)

            autoreleasepool {
                if let cmd = metal.queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() {
                    shared81mHead.encodeLogits(encoder: enc, ctx: metal, hiddenBuf: fusedExpHiddenBuf, useSpecial80m: false, logitsBuf: expLogitsBuf)
                    metal.encodeLogSoftmaxStats(
                        encoder: enc,
                        logitsBuf: expLogitsBuf,
                        lpOutBuf: lpExpBuf,
                        statsOutBuf: expStatsBuf,
                        vocabSize: V
                    )
                    enc.endEncoding()
                    cmd.commit()
                    cmd.waitUntilCompleted()
                }
            }

            // 3. DualWidthGateMLP64 per-token dynamic seed weight `w_seed` from 6 pre-reduced GPU stats floats
            let defW = manifest.seeds[activeSeedSize]?.default_seed_weight ?? 0.82
            let seedStatsPtr = seedStatsBuf.contents().assumingMemoryBound(to: Float.self)
            let expStatsPtr = expStatsBuf.contents().assumingMemoryBound(to: Float.self)
            var wSeed = routerCombiner.predictSeedWeightFromStats(
                seedStats: seedStatsPtr,
                expStats: expStatsPtr,
                seedSize: activeSeedSize,
                defaultSeedWeight: defW,
                afterToolResult: afterToolResult
            )
            // Match `seed_upgrade_mlx.py:1448`: inside `<|tool_call|>`, elevate `800m` seed weight to 0.95 (or 0.85)
            // so the 800m seed writes clean JSON tool arguments without 81M subword corruption!
            if inToolCallGreedy {
                let topIsLiveweb = (activeMembers.count > 1 && activeMembers[1] == "pi81m-v2r11-liveweb-grounding")
                let callFloor: Float = (activeSeedSize == "800m") ? (topIsLiveweb ? 0.95 : 0.85) : 0.72
                wSeed = max(wSeed, callFloor)
            }
            let lwS = log(max(wSeed, 1e-6))
            let lwE = log(max(1.0 - wSeed, 1e-6))

            autoreleasepool {
                if let cmd = metal.queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() {
                    metal.encodeLogAddExpMix(
                        encoder: enc,
                        lpSeedBuf: lpSeedBuf,
                        lpExpBuf: lpExpBuf,
                        lmOutBuf: lmMixBuf,
                        lwSeed: lwS,
                        lwExp: lwE,
                        vocabSize: V
                    )
                    enc.endEncoding()
                    cmd.commit()
                    cmd.waitUntilCompleted()
                }
            }

            // Match `seed_upgrade_mlx.py:1490`: veto `<|tool_call|>` (`200021`) when the big seed strongly opposes calling a tool
            if !inToolCallGreedy && (activeSeedSize == "800m" || activeSeedSize == "400m") {
                let seedLpTool = seedStatsPtr[4]
                let seedEntropy = seedStatsPtr[0]
                let expLpTool = expStatsPtr[4]
                let topIsLiveweb = (activeMembers.count > 1 && activeMembers[1] == "pi81m-v2r11-liveweb-grounding") && !afterToolResult
                let topToolGrounded = topIsLiveweb && expLpTool > -0.80 && (seedLpTool >= -4.8 || seedEntropy > 1.30)
                if seedLpTool < -3.0 && !topToolGrounded {
                    lmMixBuf.contents().assumingMemoryBound(to: Float.self)[Int(SomaTokenizer.toolCall)] = -12.0
                }
            }
        }

        let lmPtr = lmMixBuf.contents().assumingMemoryBound(to: Float.self)

        // 4. Apply SOMA control bans (`banned()` from `pi_harness/runtime/session.py`) directly on unified-memory `lmMixBuf`
        let alwaysBanned = [
            Int(SomaTokenizer.segment),
            Int(SomaTokenizer.memoryWrite),
            Int(SomaTokenizer.imStart),
            Int(SomaTokenizer.toolResult),
            Int(SomaTokenizer.endToolResult),
            200_027, // <|tape_on|>
            200_030, // <|grep_result|>
            200_031, // <|end_grep_result|>
        ]
        for b in alwaysBanned { lmPtr[b] = -1e9 }
        for b in 200_000..<200_019 { lmPtr[b] = -1e9 }
        for b in 200_032..<V { lmPtr[b] = -1e9 }

        if !settings.toolsEnabled || banTools {
            lmPtr[Int(SomaTokenizer.toolCall)] = -1e9
            lmPtr[Int(SomaTokenizer.endToolCall)] = -1e9
        }
        if !settings.tapeEnabled || banGrep {
            lmPtr[Int(SomaTokenizer.grepCall)] = -1e9
            lmPtr[Int(SomaTokenizer.endGrepCall)] = -1e9
        }

        // 5. Apply repetition penalty + hardened 1/2/3-token consecutive BPE stutter suppression
        if !inToolCallGreedy {
            if settings.repetitionPenalty > 1.0 {
                let rep = settings.repetitionPenalty
                for tk in Set(recentTokens.suffix(256)) where tk >= 0 && Int(tk) < V {
                    let idx = Int(tk)
                    lmPtr[idx] *= rep // log-probs are negative: * 1.10 reduces probability
                }
            }
            let nRec = recentTokens.count
            if nRec >= 2 {
                let r1 = recentTokens[nRec - 1]
                let r2 = recentTokens[nRec - 2]
                if r1 == r2 {
                    let r3Match = (nRec >= 3 && recentTokens[nRec - 3] == r1)
                    let r4Match = (nRec >= 4 && recentTokens[nRec - 4] == r1)
                    let pen: Float = r3Match ? (r4Match ? 1e9 : 64.0) : 6.5
                    lmPtr[Int(r1)] -= pen
                }
                if nRec >= 3 {
                    let r3 = recentTokens[nRec - 3]
                    if r3 == r1 && r2 != r1 {
                        let r4Match = (nRec >= 4 && recentTokens[nRec - 4] == r2)
                        lmPtr[Int(r2)] -= (r4Match ? 64.0 : 5.5)
                    }
                }
            }
            // N-gram anti-loop guard across current assistant response (prevents stanza / list-item / multi-token phrase loops!)
            let nGen = generatedTurnTokens.count
            if nGen >= 10 {
                let g1 = generatedTurnTokens[nGen - 5]
                let g2 = generatedTurnTokens[nGen - 4]
                let g3 = generatedTurnTokens[nGen - 3]
                let g4 = generatedTurnTokens[nGen - 2]
                let g5 = generatedTurnTokens[nGen - 1]
                for p in 0..<(nGen - 5) {
                    if generatedTurnTokens[p] == g1 &&
                       generatedTurnTokens[p + 1] == g2 &&
                       generatedTurnTokens[p + 2] == g3 &&
                       generatedTurnTokens[p + 3] == g4 &&
                       generatedTurnTokens[p + 4] == g5 {
                        let nxt = Int(generatedTurnTokens[p + 5])
                        if nxt >= 0 && nxt < 200_000 {
                            lmPtr[nxt] -= 18.0
                        }
                    }
                }
                var hits3: [Int: Int] = [:]
                let start3 = max(0, nGen - 72)
                for p in start3..<(nGen - 3) {
                    if generatedTurnTokens[p] == g3 &&
                       generatedTurnTokens[p + 1] == g4 &&
                       generatedTurnTokens[p + 2] == g5 {
                        let nxt3 = Int(generatedTurnTokens[p + 3])
                        if nxt3 >= 0 && nxt3 < 200_000 {
                            hits3[nxt3, default: 0] += 1
                        }
                    }
                }
                for (nxt3, cnt) in hits3 where cnt >= 2 {
                    lmPtr[nxt3] -= 14.0
                }
            }
        }

        // 6. Sample next token (`call_greedy` inside `<|tool_call|> ... <|end_tool_call|>`)
        var argmaxVal: Float = -1e9
        var argmaxIdx: vDSP_Length = 0
        vDSP_maxvi(lmPtr, 1, &argmaxVal, &argmaxIdx, vDSP_Length(200_032))
        let greedyTok = Int32(argmaxIdx)

        if greedyTok == SomaTokenizer.toolCall && lmPtr[Int(SomaTokenizer.toolCall)] > -0.693147 {
            inToolCallGreedy = true
            return greedyTok
        }

        let chosenTok: Int32
        if settings.temperature <= 0.001 || inToolCallGreedy {
            chosenTok = greedyTok
        } else {
            let minPThr = settings.minP > 0 ? (argmaxVal + log(settings.minP)) : -1e9
            var candidates: [(Int32, Float)] = []
            candidates.reserveCapacity(64)
            for i in 0..<200_032 {
                let v = lmPtr[i]
                if v >= minPThr && v > -30.0 {
                    candidates.append((Int32(i), v))
                }
            }
            if settings.topK > 0 && candidates.count > settings.topK {
                candidates.sort { $0.1 > $1.1 }
                candidates.removeSubrange(settings.topK..<candidates.count)
            }
            if candidates.count <= 1 {
                chosenTok = greedyTok
            } else {
                let invT = 1.0 / max(settings.temperature, 1e-4)
                let maxC = candidates.map(\.1).max() ?? argmaxVal
                var weights: [Float] = []
                weights.reserveCapacity(candidates.count)
                var totalW: Float = 0
                for (_, lp) in candidates {
                    let w = exp((lp - maxC) * invT)
                    weights.append(w)
                    totalW += w
                }
                let draw = Float.random(in: 0..<max(totalW, 1e-12))
                var acc: Float = 0
                var picked = candidates[0].0
                for (idx, w) in weights.enumerated() {
                    acc += w
                    if draw <= acc {
                        picked = candidates[idx].0
                        break
                    }
                }
                chosenTok = picked
            }
        }

        if chosenTok == SomaTokenizer.toolCall {
            inToolCallGreedy = true
        } else if chosenTok == SomaTokenizer.endToolCall {
            inToolCallGreedy = false
        } else if !inToolCallGreedy {
            recentTokens.append(chosenTok)
            if recentTokens.count > 300 {
                recentTokens.removeFirst(recentTokens.count - 256)
            }
        }
        return chosenTok
    }

    private func advanceOneToken(_ tok: Int32) {
        flushPendingAdvanceNow()
        pendingAdvanceTok = tok
    }

    // MARK: - Full Streaming Assistant Turn (`answer()`)
    func streamAssistantAnswer(
        settings: NestSettings,
        banTools: Bool = false,
        banGrep: Bool = false,
        afterToolResult: Bool = false,
        isCancelled: () -> Bool,
        onEvent: (StreamEvent) -> Void
    ) {
        recentTokens.removeAll()
        generatedTurnTokens.removeAll()
        inToolCallGreedy = false

        // Append assistant header: `<|im_start|>assistant\n`
        // Match `soma_bptt/tape/tool.py` (`FLAG_EVERY = 640`): only emit `<|tape_on|>` when archival tape exists or context >= 640 tokens!
        var header = [SomaTokenizer.imStart] + tokenizer.encode("assistant\n")
        if settings.tapeEnabled && !banGrep && (tape.archivalTokens.count > 4 || sessionTokens.count >= 640) {
            header.append(SomaTokenizer.tapeOn)
        }
        let tStart = CFAbsoluteTimeGetCurrent()
        feedTokens(header)

        let streamDec = SomaTokenizer.StreamDecoder(tokenizer: tokenizer)
        var nGenerated = 0
        var decodeStart: CFAbsoluteTime? = nil
        var ttft: Double = 0.0
        var finish = "length"

        var callBuf: [Int32]? = nil
        var grepBuf: [Int32]? = nil
        var grepsThisTurn = 0
        var hitsThisTurn = 0
        let maxGreps = 3

        let maxNew = max(32, settings.maxTokens)
        while nGenerated < maxNew {
            if isCancelled() {
                finish = "cancelled"
                break
            }
            let now = CFAbsoluteTimeGetCurrent()
            if decodeStart == nil {
                decodeStart = now
            }

            let tok = computeNextToken(
                settings: settings,
                banTools: banTools,
                banGrep: banGrep || (grepsThisTurn >= maxGreps),
                afterToolResult: afterToolResult
            )
            if nGenerated == 0 {
                ttft = CFAbsoluteTimeGetCurrent() - tStart
            }

            if tok == SomaTokenizer.imEnd || tok == SomaTokenizer.eot {
                advanceOneToken(tok)
                if !tokenizer.newlineTokens.isEmpty {
                    feedTokens(tokenizer.newlineTokens)
                }
                finish = "stop"
                break
            }

            // Handle invisible MemGPT `<|grep|> ... <|end_grep|>` self-grep tape lookup
            if tok == SomaTokenizer.grepCall && grepBuf == nil && callBuf == nil {
                advanceOneToken(tok)
                grepBuf = []
                continue
            }
            if var gb = grepBuf {
                if tok == SomaTokenizer.endGrepCall || gb.count >= MemGPTTape.maxCall {
                    flushPendingAdvanceNow()
                    let (resToks, hadHit) = tape.executeGrep(activeTokens: sessionTokens, callBody: gb)
                    let qPreview = tokenizer.decode(Array(gb.dropFirst(min(2, gb.count))))
                    feedTokens([SomaTokenizer.endGrepCall] + resToks)
                    grepsThisTurn += 1
                    if hadHit { hitsThisTurn += 1 }
                    grepBuf = nil
                    onEvent(.grepLookup(query: qPreview, hadHit: hadHit))
                    continue
                } else {
                    gb.append(tok)
                    grepBuf = gb
                    advanceOneToken(tok)
                    continue
                }
            }

            // Handle `<|tool_call|> {"name": ..., "arguments": ...} <|end_tool_call|>`
            if tok == SomaTokenizer.toolCall && callBuf == nil {
                advanceOneToken(tok)
                callBuf = []
                nGenerated += 1
                continue
            }
            if var cb = callBuf {
                advanceOneToken(tok)
                nGenerated += 1
                if tok == SomaTokenizer.endToolCall {
                    let rawJSON = tokenizer.decode(cb).trimmingCharacters(in: .whitespacesAndNewlines)
                    callBuf = nil
                    if let (tName, tArgs) = Self.parseCanonicalToolCall(rawJSON) {
                        onEvent(.toolCall(name: tName, argumentsJSON: tArgs, raw: rawJSON))
                        finish = "tool_calls"
                        // Close assistant turn cleanly before tool turn is appended
                        feedTokens([SomaTokenizer.imEnd] + tokenizer.newlineTokens)
                        break
                    }
                } else {
                    cb.append(tok)
                    callBuf = cb
                }
                continue
            }

            // Ordinary assistant text token
            advanceOneToken(tok)
            generatedTurnTokens.append(tok)
            nGenerated += 1
            let piece = streamDec.push(tok)
            if !piece.isEmpty {
                onEvent(.textDelta(piece))
            }
        }

        flushPendingAdvanceNow()
        let tail = streamDec.flush()
        if !tail.isEmpty {
            onEvent(.textDelta(tail))
        }

        let elapsedDecode = max(CFAbsoluteTimeGetCurrent() - (decodeStart ?? tStart), 1e-4)
        telemetry.lastTokens = nGenerated
        telemetry.tokPerSec = nGenerated > 0 ? (Double(nGenerated) / elapsedDecode) : 0.0
        telemetry.ttftSec = ttft
        telemetry.finishReason = finish
        telemetry.tapeLookupsLast = grepsThisTurn
        telemetry.tapeHitsLast = hitsThisTurn
        telemetry.tapeLookupsTotal += grepsThisTurn
        telemetry.tapeHitsTotal += hitsThisTurn
        telemetry.tokensInChat = tape.archivalTokens.count + sessionTokens.count
        updateMemoryTelemetry()
        onEvent(.telemetry(telemetry))
    }

    static func parseCanonicalToolCall(_ raw: String) -> (name: String, argsJSON: String)? {
        guard let data = raw.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let name = obj["name"] as? String, !name.isEmpty else {
            return nil
        }
        let argsVal = obj["arguments"] ?? obj["parameters"] ?? [:]
        if let s = argsVal as? String {
            return (name, s)
        }
        if let d = try? JSONSerialization.data(withJSONObject: argsVal, options: [.sortedKeys]),
           let s = String(data: d, encoding: .utf8) {
            return (name, s)
        }
        return (name, "{}")
    }

    private func updateMemoryTelemetry() {
        var wBytes: Int = 0
        if let sb = seedBody {
            wBytes += sb.file.metalBuffer.length
        }
        if let sh = seedHead {
            wBytes += sh.file.metalBuffer.length
        }
        if seedHead !== shared81mHead {
            wBytes += shared81mHead.file.metalBuffer.length
        }
        for (_, eb) in expertBodiesCache {
            wBytes += eb.file.metalBuffer.length
        }
        wBytes += routerCombiner.mappedBytes

        let wMB = wBytes / (1024 * 1024)
        let (anonMB, physMB) = Self.currentMemoryBreakdownMB()
        telemetry.weightsMB = wMB
        telemetry.heapMB = anonMB
        // Do NOT add phys_footprint on top of wMB: phys_footprint includes Metal-wired .mbn pages as they fault in,
        // which previously double-counted .mbn weights and made reported RAM climb every turn.
        telemetry.ramMB = max(physMB, wMB + anonMB)
        telemetry.availHeadroomMB = Self.availableMemoryMB()
    }

    static func availableMemoryMB() -> Int {
        let avail = os_proc_available_memory()
        return Int(avail / (1024 * 1024))
    }

    static func currentMemoryBreakdownMB() -> (anonymousMB: Int, physFootprintMB: Int) {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size) / 4
        let kr: kern_return_t = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        if kr == KERN_SUCCESS {
            let anon = Int((UInt64(info.internal) + UInt64(info.compressed)) / (1024 * 1024))
            let phys = Int(info.phys_footprint / (1024 * 1024))
            return (anon, phys)
        }
        return (0, 0)
    }

    static func currentFootprintMB() -> Int {
        currentMemoryBreakdownMB().physFootprintMB
    }
}
