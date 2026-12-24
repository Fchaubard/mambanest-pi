import Foundation

/// Exact native Swift implementation of SOMA's `o200k_soma` BPE tokenizer (`o200k_base` + SOMA & MemGPT tape control tokens).
/// Matches Python `soma_bptt.data.tokenizer.SomaTokenizer` token-for-token (`vocab_size = 200,064`).
final class SomaTokenizer: @unchecked Sendable {
    static let eot: Int32 = 199_999
    static let endOfPrompt: Int32 = 200_018
    static let imStart: Int32 = 200_019
    static let imEnd: Int32 = 200_020
    static let toolCall: Int32 = 200_021
    static let endToolCall: Int32 = 200_022
    static let toolResult: Int32 = 200_023
    static let endToolResult: Int32 = 200_024
    static let segment: Int32 = 200_025
    static let memoryWrite: Int32 = 200_026

    // MemGPT Self-Grep Tape special tokens (soma_bptt/tape/tool.py)
    static let tapeOn: Int32 = 200_027
    static let grepCall: Int32 = 200_028
    static let endGrepCall: Int32 = 200_029
    static let grepResult: Int32 = 200_030
    static let endGrepResult: Int32 = 200_031

    static let nBase: Int32 = 200_019
    static let nVocab: Int32 = 200_027
    static let vocabSize: Int = 200_064

    private let encoder: [Data: Int32]
    private let decoder: [Int32: Data]
    private let regex: NSRegularExpression

    // Precomputed single-token IDs for tape numbers "0".."64" and ellipsis "…"
    private(set) var numToken: [Int: Int32] = [:]
    private(set) var numValue: [Int32: Int] = [:]
    private(set) var ellipsisToken: Int32 = 0
    private(set) var newlineTokens: [Int32] = []

    init(tiktokenURL: URL) throws {
        let pattern = #"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
        self.regex = try NSRegularExpression(pattern: pattern, options: [])

        let rawBytes = try Data(contentsOf: tiktokenURL, options: .mappedIfSafe)
        var enc = [Data: Int32]()
        enc.reserveCapacity(200_100)
        var dec = [Int32: Data]()
        dec.reserveCapacity(200_100)

        rawBytes.withUnsafeBytes { (buf: UnsafeRawBufferPointer) in
            guard let base = buf.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            let total = buf.count
            var i = 0
            while i < total {
                var spaceIdx = i
                while spaceIdx < total && base[spaceIdx] != 0x20 { spaceIdx += 1 }
                if spaceIdx >= total { break }
                var lineEnd = spaceIdx + 1
                var rankVal: Int32 = 0
                while lineEnd < total && base[lineEnd] != 0x0A && base[lineEnd] != 0x0D {
                    let c = base[lineEnd]
                    if c >= 0x30 && c <= 0x39 {
                        rankVal = rankVal * 10 + Int32(c - 0x30)
                    }
                    lineEnd += 1
                }
                let b64Data = Data(bytes: base.advanced(by: i), count: spaceIdx - i)
                if let tokBytes = Data(base64Encoded: b64Data) {
                    enc[tokBytes] = rankVal
                    dec[rankVal] = tokBytes
                }
                i = lineEnd + 1
                while i < total && (base[i] == 0x0A || base[i] == 0x0D) { i += 1 }
            }
        }

        self.encoder = enc
        self.decoder = dec

        self.newlineTokens = self.encode("\n")
        self.ellipsisToken = self.encode("…").first ?? 1131
        for n in 0...64 {
            if let tid = self.encode(String(n)).first {
                self.numToken[n] = tid
                self.numValue[tid] = n
            }
        }
    }

    /// Encodes ordinary text into BPE token IDs without parsing special tokens from user strings.
    func encode(_ text: String) -> [Int32] {
        guard !text.isEmpty else { return [] }
        let ns = text as NSString
        let matches = regex.matches(in: text, options: [], range: NSRange(location: 0, length: ns.length))
        var out: [Int32] = []
        out.reserveCapacity(max(8, text.utf8.count / 3))

        for m in matches {
            let piece = ns.substring(with: m.range)
            let pieceData = Data(piece.utf8)
            if let exact = encoder[pieceData] {
                out.append(exact)
            } else {
                out.append(contentsOf: bpeMerge(pieceData))
            }
        }
        return out
    }

    private func bpeMerge(_ piece: Data) -> [Int32] {
        let n = piece.count
        if n == 0 { return [] }
        if n == 1, let r = encoder[piece] { return [r] }

        // Represent parts as half-open byte intervals [start, end)
        var starts = Array(0...n) // length n + 1
        while starts.count > 2 {
            var bestRank = Int32.max
            var bestIdx = -1
            for i in 0..<(starts.count - 2) {
                let sub = piece.subdata(in: starts[i]..<starts[i + 2])
                if let r = encoder[sub], r < bestRank {
                    bestRank = r
                    bestIdx = i
                }
            }
            if bestIdx < 0 { break }
            starts.remove(at: bestIdx + 1)
        }

        var ids: [Int32] = []
        ids.reserveCapacity(starts.count - 1)
        for i in 0..<(starts.count - 1) {
            let sub = piece.subdata(in: starts[i]..<starts[i + 1])
            if let r = encoder[sub] {
                ids.append(r)
            }
        }
        return ids
    }

    func tokenBytes(_ id: Int32) -> Data {
        if let d = decoder[id] { return d }
        return Data()
    }

    func decode(_ ids: [Int32]) -> String {
        var bytes = Data()
        bytes.reserveCapacity(ids.count * 4)
        for id in ids {
            if let d = decoder[id] {
                bytes.append(d)
            }
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    /// Streaming single-token UTF-8 incremental decoder (handles multi-token emoji / UTF-8 codepoints cleanly).
    final class StreamDecoder {
        private let tokenizer: SomaTokenizer
        private var pending = Data()

        init(tokenizer: SomaTokenizer) {
            self.tokenizer = tokenizer
        }

        func push(_ id: Int32) -> String {
            let b = tokenizer.tokenBytes(id)
            guard !b.isEmpty else { return "" }
            pending.append(b)
            if let valid = String(data: pending, encoding: .utf8) {
                pending.removeAll(keepingCapacity: true)
                return valid
            }
            // Check if trailing 1..3 bytes form an incomplete UTF-8 lead sequence
            for trim in 1...min(3, pending.count) {
                let headCount = pending.count - trim
                if headCount > 0, let prefixStr = String(data: pending.prefix(headCount), encoding: .utf8) {
                    pending = Data(pending.suffix(trim))
                    return prefixStr
                }
            }
            if pending.count > 8 {
                let fallback = String(decoding: pending, as: UTF8.self)
                pending.removeAll(keepingCapacity: true)
                return fallback
            }
            return ""
        }

        func flush() -> String {
            guard !pending.isEmpty else { return "" }
            let s = String(decoding: pending, as: UTF8.self)
            pending.removeAll()
            return s
        }
    }
}
