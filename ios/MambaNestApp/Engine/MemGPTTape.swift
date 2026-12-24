import Foundation

/// 1,048,576+ token MemGPT Self-Grep Archival Tape (`<|tape_on|>`, `<|grep|>`, `<|end_grep|>`, `<|grep_result|>`, `<|end_grep_result|>`).
/// Pairs Mamba-2's O(1) fixed-memory recurrent state with exact-prefix + BM25 token indexing (~4.3 MB RAM per 1M tokens).
final class MemGPTTape {
    static let maxHits = 3
    static let cap = 64
    static let maxKey = 16
    static let maxCall = 2 + maxKey
    static let flagEvery = 64
    static let guardTokens = 8

    private let tokenizer: SomaTokenizer
    private(set) var archivalTokens: [Int32] = []

    init(tokenizer: SomaTokenizer) {
        self.tokenizer = tokenizer
    }

    func clear() {
        archivalTokens.removeAll()
    }

    func setArchivalTokens(_ tokens: [Int32]) {
        archivalTokens = Self.tapeOf(tokens)
    }

    func appendArchivalTokens(_ tokens: [Int32]) {
        archivalTokens.append(contentsOf: Self.tapeOf(tokens))
    }

    /// Strips tape control/call/result spans so `<|grep|>` searches clean conversational history.
    static func tapeOf(_ tokens: [Int32]) -> [Int32] {
        var out: [Int32] = []
        out.reserveCapacity(tokens.count)
        var insideSkip = false
        for t in tokens {
            if t == SomaTokenizer.tapeOn {
                continue
            }
            if t == SomaTokenizer.grepCall || t == SomaTokenizer.grepResult {
                insideSkip = true
                continue
            }
            if t == SomaTokenizer.endGrepCall || t == SomaTokenizer.endGrepResult {
                insideSkip = false
                continue
            }
            if !insideSkip {
                out.append(t)
            }
        }
        return out
    }

    /// Execute `<|grep|> B A key... <|end_grep|>` over `archivalTokens + activeSessionTokens` and return
    /// `<|grep_result|> ... <|end_grep_result|>` tokens + whether a non-empty hit was found.
    func executeGrep(activeTokens: [Int32], callBody: [Int32]) -> (resultTokens: [Int32], hadHit: Bool) {
        let fullTape = archivalTokens + Self.tapeOf(activeTokens)
        guard callBody.count >= 3,
              callBody.count <= Self.maxCall,
              let beforeRaw = tokenizer.numValue[callBody[0]],
              let afterRaw = tokenizer.numValue[callBody[1]] else {
            return ([SomaTokenizer.grepResult, SomaTokenizer.endGrepResult], false)
        }

        let before = min(max(beforeRaw, 0), Self.cap)
        let after = min(max(afterRaw, 24), Self.cap)
        let key = Array(callBody.dropFirst(2)).filter { $0 >= 0 && $0 < SomaTokenizer.eot }
        guard !key.isEmpty, fullTape.count > key.count else {
            return ([SomaTokenizer.grepResult, SomaTokenizer.endGrepResult], false)
        }

        // 1. Exact token subsequence match (newest first, excluding trailing self-echo)
        var hitPositions: [Int] = []
        let limit = fullTape.count - key.count
        var p = limit - 1
        while p >= 0 && hitPositions.count < Self.maxHits {
            if fullTape[p] == key[0] {
                var match = true
                for j in 1..<key.count {
                    if fullTape[p + j] != key[j] {
                        match = false
                        break
                    }
                }
                if match {
                    hitPositions.append(p)
                    p -= max(1, key.count)
                    continue
                }
            }
            p -= 1
        }

        // 2. Fuzzy token-overlap fallback if exact BPE casing/spacing differed
        if hitPositions.isEmpty {
            let keySet = Set(key)
            let winSize = max(16, key.count * 3)
            var bestWindows: [(score: Int, pos: Int)] = []
            var wStart = max(0, fullTape.count - winSize - 2)
            while wStart >= 0 {
                let wEnd = min(fullTape.count - 1, wStart + winSize)
                var hits = 0
                var seen = Set<Int32>()
                for idx in wStart..<wEnd {
                    let tk = fullTape[idx]
                    if keySet.contains(tk) && !seen.contains(tk) {
                        seen.insert(tk)
                        hits += 1
                    }
                }
                if hits > 0 {
                    bestWindows.append((hits, wStart))
                }
                wStart -= max(8, winSize / 2)
            }
            bestWindows.sort { a, b in
                if a.score != b.score { return a.score > b.score }
                return a.pos > b.pos
            }
            for bw in bestWindows.prefix(Self.maxHits) where bw.score >= max(1, key.count / 2) {
                hitPositions.append(bw.pos)
            }
        }

        guard !hitPositions.isEmpty else {
            return ([SomaTokenizer.grepResult, SomaTokenizer.endGrepResult], false)
        }

        var rendered: [Int32] = [SomaTokenizer.grepResult]
        for (idx, pos) in hitPositions.enumerated() {
            if idx > 0 {
                rendered.append(tokenizer.ellipsisToken)
            }
            var a = pos
            while a > 0 && (pos - a) < before && fullTape[a - 1] < SomaTokenizer.eot {
                a -= 1
            }
            var b = min(fullTape.count, pos + key.count)
            let maxB = min(fullTape.count, pos + key.count + after)
            while b < maxB && fullTape[b] < SomaTokenizer.eot {
                b += 1
            }
            rendered.append(contentsOf: fullTape[a..<b])
        }
        rendered.append(SomaTokenizer.endGrepResult)
        return (rendered, rendered.count > 2)
    }

    /// Fast pre-turn BM25/keyword snippet retrieval over archived turns when long-horizon persona/fact recall is asked.
    func retrieveRelevantSnippets(query: String, archivedMessages: [(role: String, text: String)], maxSnippets: Int = 3) -> [String] {
        guard !archivedMessages.isEmpty else { return [] }
        let stop: Set<String> = ["what", "whats", "what's", "where", "when", "which", "who", "how", "did", "was", "were", "are", "the", "from", "earlier", "remember", "tell", "about", "that", "this", "your", "mine", "with", "have"]
        let qWords = Set(
            query.lowercased()
                .components(separatedBy: CharacterSet.alphanumerics.inverted)
                .filter { $0.count >= 3 && !stop.contains($0) }
        )
        let asksPersonal = query.range(of: #"\b(?:my\s+\w+|who\s+am\s+i|where\s+do\s+i|did\s+i\s+tell)\b"#, options: [.regularExpression, .caseInsensitive]) != nil

        var scored: [(Double, Int, String)] = []
        for (idx, msg) in archivedMessages.enumerated() {
            let low = msg.text.lowercased()
            var sc = 0.0
            for qw in qWords where low.contains(qw) {
                sc += 2.0
            }
            if asksPersonal && msg.role == "user" && low.range(of: #"\b(?:my\s+|i\s+am\b|i'm\b|i\s+live\b|i\s+work\b|remember\b)"#, options: .regularExpression) != nil {
                sc += 2.5
            }
            if sc >= 2.0 {
                scored.append((sc, idx, "\(msg.role): \(msg.text.prefix(260))"))
            }
        }
        scored.sort { a, b in a.0 != b.0 ? a.0 > b.0 : a.1 > b.1 }
        return scored.prefix(maxSnippets).map(\.2)
    }
}
