import Foundation

/// Persisted conversation & message models supporting ChatGPT-style history, pinning, search, branching edits,
/// collapsible `pi` tool call cards, MemGPT `<|grep|>` badges, and per-turn telemetry.
struct ToolStepRecord: Identifiable, Codable, Equatable {
    var id: UUID = UUID()
    var name: String
    var argumentsJSON: String
    var output: String = ""
    var durationMs: Int = 0
    var isRunning: Bool = true
    var isError: Bool = false

    var summaryTitle: String {
        let args = (try? JSONSerialization.jsonObject(with: Data(argumentsJSON.utf8)) as? [String: Any]) ?? [:]
        switch name {
        case "web_search":
            let q = (args["query"] as? String) ?? argumentsJSON
            return isRunning ? "Searching web for \"\(q)\"…" : "Searched web: \"\(q)\""
        case "web_fetch":
            let u = (args["url"] as? String) ?? argumentsJSON
            return isRunning ? "Reading \(u)…" : "Fetched \(u)"
        case "bash":
            let c = (args["command"] as? String) ?? argumentsJSON
            return isRunning ? "Running \(c.prefix(42))…" : "Ran command: \(c.prefix(42))"
        case "read":
            let p = (args["path"] as? String) ?? ""
            return isRunning ? "Reading \(p)…" : "Read file \(p)"
        case "write":
            let p = (args["path"] as? String) ?? ""
            return isRunning ? "Writing \(p)…" : "Wrote file \(p)"
        case "edit":
            let p = (args["path"] as? String) ?? ""
            return isRunning ? "Editing \(p)…" : "Edited file \(p)"
        case "grep":
            return "MemGPT Tape Grep: \"\(argumentsJSON)\""
        default:
            return "\(name)"
        }
    }
}

struct MessageTelemetryBadge: Codable, Equatable {
    var tokPerSec: Double
    var ttftSec: Double
    var tokens: Int
    var seedSize: String
    var k: Int
    var topExpert: String
    var tapeHits: Int
    var tapeLookups: Int
    var ramMB: Int? = nil

    var summary: String {
        let expPart = k > 1 && !topExpert.isEmpty ? " + \(k - 1) exp (\(topExpert))" : " (k=1)"
        let ramPart: String
        if let r = ramMB, r > 0 {
            ramPart = r >= 1000 ? String(format: " · %.2f GB RAM", Double(r) / 1024.0) : " · \(r) MB RAM"
        } else {
            ramPart = ""
        }
        let tapePart = tapeLookups > 0 ? " · tape \(tapeHits)/\(tapeLookups)" : ""
        return "\(Int(round(tokPerSec))) tok/s · \(String(format: "%.2fs", ttftSec)) TTFT\(ramPart) · \(seedSize)\(expPart)\(tapePart)"
    }
}

struct ChatMessage: Identifiable, Codable, Equatable {
    enum Role: String, Codable {
        case user
        case assistant
    }

    var id: UUID = UUID()
    var role: Role
    var text: String
    var createdAt: Date = Date()
    var toolSteps: [ToolStepRecord] = []
    var attachedFileName: String? = nil
    var telemetry: MessageTelemetryBadge? = nil
    var isStreaming: Bool = false
}

struct ConversationSession: Identifiable, Codable, Equatable {
    var id: UUID = UUID()
    var title: String
    var isPinned: Bool = false
    var createdAt: Date = Date()
    var updatedAt: Date = Date()
    var messages: [ChatMessage] = []

    var previewText: String {
        if let last = messages.last(where: { !$0.text.isEmpty }) {
            return String(last.text.replacingOccurrences(of: "\n", with: " ").prefix(80))
        }
        return "New conversation"
    }
}

/// Slash command catalog mirroring `pi` harness (`soma_bptt/chat/pi/mambanest.ts`).
struct SlashCommandSpec: Identifiable {
    let command: String
    let usage: String
    let detail: String
    var id: String { command }

    static let all: [SlashCommandSpec] = [
        .init(command: "/seed_size", usage: "/seed_size 800m|400m|80m|40m|8m", detail: "Live hot-swap T-shirt GRPO seed width"),
        .init(command: "/k", usage: "/k 1..4", detail: "Total active Mamba-2 bodies (1 = seed alone, 4 = seed + 3 experts)"),
        .init(command: "/tools", usage: "/tools on|off", detail: "Toggle on-device web, math & workspace tools"),
        .init(command: "/tape", usage: "/tape on|off", detail: "Toggle 1M-token MemGPT self-grep archival tape"),
        .init(command: "/route", usage: "/route", detail: "Force Hybrid Mamba+TFIDF router to re-pick experts now"),
        .init(command: "/weights", usage: "/weights combiner|router|equal", detail: "Set Aligned-Set-MLP-64 mixture mode"),
        .init(command: "/temp", usage: "/temp 0.06", detail: "Set sampling temperature (0 = greedy)"),
        .init(command: "/rep", usage: "/rep 1.10", detail: "Set repetition penalty (>= 1.0)"),
        .init(command: "/max", usage: "/max 512", detail: "Set max generated tokens per turn"),
        .init(command: "/status", usage: "/status", detail: "Inspect active routed experts, weights, speed & RAM (/nest)"),
        .init(command: "/new", usage: "/new", detail: "Start a fresh chat conversation"),
        .init(command: "/clear", usage: "/clear", detail: "Clear current conversation messages & recurrent state"),
    ]
}
