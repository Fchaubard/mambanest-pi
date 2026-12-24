import Foundation
import SwiftUI
import AVFoundation

@MainActor
final class ChatViewModel: ObservableObject {
    @Published var conversations: [ConversationSession] = []
    @Published var currentConversationID: UUID
    @Published var composerText: String = ""
    @Published var attachedFileName: String? = nil
    @Published var attachedFileContent: String? = nil

    @Published var settings = NestSettings()
    @Published var telemetry = NestTelemetry()
    @Published var isEngineLoading: Bool = true
    @Published var downloadProgress: ModelDownloadProgress? = nil
    @Published var engineLoadError: String? = nil
    @Published var isGenerating: Bool = false
    @Published var toastMessage: String? = nil
    @Published var speakingMessageID: UUID? = nil

    @Published var showSidebar: Bool = false
    @Published var showNestControlSheet: Bool = false
    @Published var showWorkspaceSheet: Bool = false
    @Published var sidebarSearchText: String = ""

    let tools = PiToolsExecutor()
    private var engine: MambaSessionEngine? = nil
    private let engineQueue = DispatchQueue(label: "com.mambanest.metal.inference", qos: .userInitiated)
    private let cancelLock = NSLock()
    private var cancelFlag: Bool = false

    private let speechSynthesizer = AVSpeechSynthesizer()
    private let storeURL: URL

    init() {
        let appSup = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        let dir = appSup.appendingPathComponent("MambaNest", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        self.storeURL = dir.appendingPathComponent("conversations_v1.json")

        if let data = try? Data(contentsOf: storeURL),
           let saved = try? JSONDecoder().decode([ConversationSession].self, from: data),
           !saved.isEmpty {
            self.conversations = saved
            self.currentConversationID = saved[0].id
        } else {
            let initial = ConversationSession(title: "New Chat")
            self.conversations = [initial]
            self.currentConversationID = initial.id
        }

        bootEngine()
    }

    var currentConversationIndex: Int? {
        conversations.firstIndex(where: { $0.id == currentConversationID })
    }

    var currentConversation: ConversationSession {
        if let idx = currentConversationIndex {
            return conversations[idx]
        }
        return conversations.first ?? ConversationSession(title: "New Chat")
    }

    var matchingSlashCommands: [SlashCommandSpec] {
        let trimmed = composerText.trimmingCharacters(in: .whitespaces)
        guard trimmed.hasPrefix("/"), !trimmed.contains("\n") else { return [] }
        let cmdToken = trimmed.components(separatedBy: " ").first?.lowercased() ?? ""
        if cmdToken == "/" { return SlashCommandSpec.all }
        return SlashCommandSpec.all.filter { $0.command.hasPrefix(cmdToken) }
    }

    var availableSeedEntries: [PackManifest.SeedEntry] {
        guard let man = engine?.manifest else { return [] }
        let order = ["800m", "400m", "80m", "40m", "8m"]
        return order.compactMap { man.seeds[$0] }
    }

    // MARK: - Boot On-Device Metal Engine (Bundled or OTA GitHub Release Fetch)
    func retryBootEngine() {
        bootEngine()
    }

    private func bootEngine() {
        isEngineLoading = true
        engineLoadError = nil
        downloadProgress = nil

        Task.detached(priority: .userInitiated) { [weak self] in
            guard let self else { return }
            do {
                let modelsURL = try await MambaModelDownloader.resolveOrDownloadModels { prog in
                    Task { @MainActor [weak self] in
                        self?.downloadProgress = prog
                    }
                }
                await MainActor.run {
                    self.downloadProgress = nil
                }
                self.engineQueue.async { [weak self] in
                    guard let self else { return }
                    do {
                        let eng = try MambaSessionEngine(modelsDir: modelsURL)
                        let snap = eng.telemetry
                        Task { @MainActor in
                            self.engine = eng
                            self.telemetry = snap
                            self.isEngineLoading = false
                            let args = ProcessInfo.processInfo.arguments
                            if let sIdx = args.firstIndex(of: "--open-sheet"), sIdx + 1 < args.count {
                                switch args[sIdx + 1] {
                                case "nest": self.showNestControlSheet = true
                                case "sidebar": self.showSidebar = true
                                case "workspace": self.showWorkspaceSheet = true
                                default: break
                                }
                            }
                            if let idx = args.firstIndex(of: "--autotest"), idx + 1 < args.count {
                                if !self.currentConversation.messages.isEmpty {
                                    self.createNewConversation()
                                }
                                let autoPrompt = args[idx + 1]
                                self.composerText = autoPrompt
                                self.sendCurrentInput()
                            } else if let mIdx = args.firstIndex(of: "--autotest-multi"), mIdx + 1 < args.count,
                                      let arrData = args[mIdx + 1].data(using: .utf8),
                                      let prompts = try? JSONDecoder().decode([String].self, from: arrData),
                                      !prompts.isEmpty {
                                if !self.currentConversation.messages.isEmpty {
                                    self.createNewConversation()
                                }
                                Task { @MainActor in
                                    for p in prompts {
                                        while self.isGenerating || self.isEngineLoading {
                                            try? await Task.sleep(nanoseconds: 150_000_000)
                                        }
                                        self.composerText = p
                                        self.sendCurrentInput()
                                        try? await Task.sleep(nanoseconds: 250_000_000)
                                    }
                                }
                            }
                        }
                    } catch {
                        let msg = error.localizedDescription
                        Task { @MainActor in
                            self.engineLoadError = msg
                            self.isEngineLoading = false
                        }
                    }
                }
            } catch {
                let msg = error.localizedDescription
                await MainActor.run {
                    self.downloadProgress = nil
                    self.engineLoadError = msg
                    self.isEngineLoading = false
                }
            }
        }
    }

    // MARK: - Conversation Management (ChatGPT Drawer)
    func createNewConversation() {
        if isGenerating { cancelGeneration() }
        // Reuse current if already empty
        if currentConversation.messages.isEmpty {
            showSidebar = false
            return
        }
        let session = ConversationSession(title: "New Chat")
        conversations.insert(session, at: 0)
        currentConversationID = session.id
        showSidebar = false
        resetEngineState(clearArchival: true)
        saveConversations()
    }

    func selectConversation(_ id: UUID) {
        if isGenerating { cancelGeneration() }
        currentConversationID = id
        showSidebar = false
        resetEngineState(clearArchival: true)
    }

    func deleteConversation(_ id: UUID) {
        conversations.removeAll { $0.id == id }
        if conversations.isEmpty {
            let fresh = ConversationSession(title: "New Chat")
            conversations = [fresh]
            currentConversationID = fresh.id
        } else if currentConversationID == id {
            currentConversationID = conversations[0].id
        }
        saveConversations()
    }

    func togglePinConversation(_ id: UUID) {
        guard let idx = conversations.firstIndex(where: { $0.id == id }) else { return }
        conversations[idx].isPinned.toggle()
        saveConversations()
    }

    func renameConversation(_ id: UUID, newTitle: String) {
        let clean = newTitle.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty, let idx = conversations.firstIndex(where: { $0.id == id }) else { return }
        conversations[idx].title = clean
        saveConversations()
    }

    func exportConversationMarkdown(_ session: ConversationSession) -> String {
        var lines = ["# \(session.title)", ""]
        for m in session.messages {
            let hdr = m.role == .user ? "## You" : "## MambaNest (`pi`)"
            lines.append(hdr)
            for ts in m.toolSteps {
                lines.append("> Tool `\(ts.name)`: `\(ts.argumentsJSON)` (\(ts.durationMs) ms)")
            }
            lines.append(m.text)
            if let b = m.telemetry {
                lines.append("*\(b.summary)*")
            }
            lines.append("")
        }
        return lines.joined(separator: "\n")
    }

    private func resetEngineState(clearArchival: Bool) {
        guard let eng = engine else { return }
        engineQueue.async {
            eng.resetWorkingState(clearArchival: clearArchival)
            let snap = eng.telemetry
            Task { @MainActor in
                self.telemetry = snap
            }
        }
    }

    private func saveConversations() {
        if let data = try? JSONEncoder().encode(conversations) {
            try? data.write(to: storeURL, options: .atomic)
        }
    }

    // MARK: - Slash Commands (`/seed_size`, `/k`, `/tools`, `/tape`, `/route`, `/status`, ...)
    private func handleSlashCommand(_ raw: String) -> Bool {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("/") else { return false }
        let parts = trimmed.split(separator: " ", maxSplits: 1).map(String.init)
        let cmd = parts[0].lowercased()
        let arg = (parts.count > 1 ? parts[1] : "").trimmingCharacters(in: .whitespacesAndNewlines)

        switch cmd {
        case "/seed_size", "/seed":
            let valid = ["800m", "400m", "80m", "40m", "8m"]
            guard valid.contains(arg.lowercased()) else {
                showToast("Usage: /seed_size 800m | 400m | 80m | 40m | 8m (current: \(settings.seedSize))")
                return true
            }
            applySeedSize(arg.lowercased())
            return true
        case "/k":
            guard let kv = Int(arg), (1...5).contains(kv) else {
                showToast("Usage: /k 1..5 (current: k=\(settings.k))")
                return true
            }
            settings.k = kv
            triggerManualReroute()
            showToast("Active mixture set to k=\(kv) bodies")
            return true
        case "/tools":
            if arg.lowercased() == "on" || arg.lowercased() == "off" {
                settings.toolsEnabled = (arg.lowercased() == "on")
            } else {
                settings.toolsEnabled.toggle()
            }
            showToast("pi Tools: \(settings.toolsEnabled ? "ON (6)" : "OFF")")
            return true
        case "/tape":
            if arg.lowercased() == "on" || arg.lowercased() == "off" {
                settings.tapeEnabled = (arg.lowercased() == "on")
            } else {
                settings.tapeEnabled.toggle()
            }
            showToast("1M Self-Grep Tape: \(settings.tapeEnabled ? "ON" : "OFF")")
            return true
        case "/weights":
            let valid = ["combiner", "router", "equal"]
            guard valid.contains(arg.lowercased()) else {
                showToast("Usage: /weights combiner | router | equal")
                return true
            }
            settings.weightsMode = arg.lowercased()
            showToast("Mixture weights: \(settings.weightsMode)")
            return true
        case "/temp":
            guard let v = Float(arg), v >= 0, v <= 2.0 else {
                showToast("Current temperature: \(settings.temperature)")
                return true
            }
            settings.temperature = v
            showToast("Temperature set to \(v)")
            return true
        case "/rep":
            guard let v = Float(arg), v >= 1.0, v <= 2.0 else {
                showToast("Current repetition penalty: \(settings.repetitionPenalty)")
                return true
            }
            settings.repetitionPenalty = v
            showToast("Repetition penalty set to \(v)")
            return true
        case "/max":
            guard let v = Int(arg), v >= 32, v <= 2048 else {
                showToast("Current max tokens: \(settings.maxTokens)")
                return true
            }
            settings.maxTokens = v
            showToast("Max tokens set to \(v)")
            return true
        case "/route":
            triggerManualReroute()
            return true
        case "/status", "/nest":
            showNestControlSheet = true
            return true
        case "/new":
            createNewConversation()
            return true
        case "/clear":
            if let idx = currentConversationIndex {
                conversations[idx].messages.removeAll()
                saveConversations()
            }
            resetEngineState(clearArchival: true)
            showToast("Cleared conversation & recurrent state")
            return true
        default:
            return false
        }
    }

    func applySeedSize(_ newSize: String) {
        guard let eng = engine else { return }
        settings.seedSize = newSize
        isEngineLoading = true
        showToast("Switching on-device Metal seed to \(newSize)…")
        let curSettings = settings
        let lastU = currentConversation.messages.last(where: { $0.role == .user })?.text ?? ""
        let dir = eng.modelsDir
        let man = eng.manifest

        Task.detached(priority: .userInitiated) { [weak self] in
            guard let self else { return }
            do {
                try await MambaModelDownloader.ensureSeedPresent(
                    seedSize: newSize,
                    modelsDir: dir,
                    manifest: man
                ) { prog in
                    Task { @MainActor [weak self] in
                        self?.downloadProgress = prog
                    }
                }
                await MainActor.run {
                    self.downloadProgress = nil
                }
                self.engineQueue.async { [weak self] in
                    guard let self else { return }
                    do {
                        try eng.setSeedSize(newSize)
                        eng.reroute(latestUserText: lastU, hasToolResult: false, hasWebResult: false, settings: curSettings)
                        let snap = eng.telemetry
                        Task { @MainActor in
                            self.telemetry = snap
                            self.isEngineLoading = false
                            self.showToast("Active seed: \(newSize) (\(snap.ramMB) MB RAM)")
                        }
                    } catch {
                        let err = error.localizedDescription
                        Task { @MainActor in
                            self.isEngineLoading = false
                            self.showToast("Seed switch error: \(err)")
                        }
                    }
                }
            } catch {
                let err = error.localizedDescription
                await MainActor.run {
                    self.downloadProgress = nil
                    self.isEngineLoading = false
                    self.showToast("Seed download error: \(err)")
                }
            }
        }
    }

    func triggerManualReroute() {
        guard let eng = engine else { return }
        let curSettings = settings
        let lastU = currentConversation.messages.last(where: { $0.role == .user })?.text ?? ""
        engineQueue.async {
            eng.reroute(latestUserText: lastU, hasToolResult: false, hasWebResult: false, settings: curSettings)
            let snap = eng.telemetry
            Task { @MainActor in
                self.telemetry = snap
                let names = snap.activeBodies.map { "\($0.name) \(String(format: "%.2f", $0.weight))" }.joined(separator: ", ")
                self.showToast("Routed: \(names)")
            }
        }
    }

    // MARK: - Send, Edit, Regenerate & Cancel
    func sendCurrentInput() {
        let raw = composerText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !raw.isEmpty, !isGenerating, !isEngineLoading else { return }

        composerText = ""
        if handleSlashCommand(raw) {
            return
        }

        var fullUserPrompt = raw
        let attName = attachedFileName
        if let fName = attachedFileName, let fBody = attachedFileContent {
            fullUserPrompt = "[Attached file: \(fName)]\n```\n\(fBody.prefix(4000))\n```\n\n\(raw)"
        }
        attachedFileName = nil
        attachedFileContent = nil

        guard let cIdx = currentConversationIndex else { return }
        if conversations[cIdx].messages.isEmpty {
            conversations[cIdx].title = Self.autoTitle(from: raw)
        }
        let userMsg = ChatMessage(role: .user, text: fullUserPrompt, attachedFileName: attName)
        conversations[cIdx].messages.append(userMsg)
        conversations[cIdx].updatedAt = Date()
        saveConversations()

        startAssistantTurn(forConversationID: conversations[cIdx].id, userPrompt: raw)
    }

    func regenerateLastResponse() {
        guard !isGenerating, let cIdx = currentConversationIndex else { return }
        if conversations[cIdx].messages.last?.role == .assistant {
            conversations[cIdx].messages.removeLast()
        }
        guard let lastUser = conversations[cIdx].messages.last(where: { $0.role == .user }) else { return }
        saveConversations()
        startAssistantTurn(forConversationID: conversations[cIdx].id, userPrompt: lastUser.text)
    }

    func editUserMessage(id: UUID, newText: String) {
        let clean = newText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty, !isGenerating, let cIdx = currentConversationIndex else { return }
        guard let mIdx = conversations[cIdx].messages.firstIndex(where: { $0.id == id }) else { return }
        conversations[cIdx].messages.removeSubrange(mIdx..<conversations[cIdx].messages.count)
        let edited = ChatMessage(role: .user, text: clean)
        conversations[cIdx].messages.append(edited)
        conversations[cIdx].updatedAt = Date()
        saveConversations()
        startAssistantTurn(forConversationID: conversations[cIdx].id, userPrompt: clean)
    }

    func cancelGeneration() {
        cancelLock.lock()
        cancelFlag = true
        cancelLock.unlock()
    }

    private func isCancelledNow() -> Bool {
        cancelLock.lock()
        let v = cancelFlag
        cancelLock.unlock()
        return v
    }

    // MARK: - Core Agentic `pi` Inference & Tool Execution Loop
    private func startAssistantTurn(forConversationID convID: UUID, userPrompt: String) {
        guard let eng = engine, let cIdx = conversations.firstIndex(where: { $0.id == convID }) else { return }

        cancelLock.lock()
        cancelFlag = false
        cancelLock.unlock()
        isGenerating = true

        let asstMsg = ChatMessage(role: .assistant, text: "", isStreaming: true)
        let asstID = asstMsg.id
        conversations[cIdx].messages.append(asstMsg)

        let historySnapshot = Array(conversations[cIdx].messages.dropLast())
        let curSettings = settings
        let toolsExec = self.tools

        // Pre-classify deterministic / live-web / creative guardrails (matching hardened `server.py`!)
        let uLow = userPrompt.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let isPureCreative = uLow.range(
            of: #"^(?:(?:no|please|hey|ok)[,!\s]+)*(?:you\s+)?(?:write|compose|draft|tell|give)\s+(?:me\s+)?(?:a|an|another|some)\s+(?:short\s+|funny\s+|original\s+)*(?:poem|haiku|sonnet|limerick|short\s+story|joke)\b"#,
            options: .regularExpression
        ) != nil && !uLow.contains("file") && !uLow.contains("save")

        let isPureInlineCode = uLow.range(
            of: #"^(?:please\s+)?(?:write|implement|code|show)\s+(?:me\s+)?(?:some\s+|a\s+|an\s+)?(?:simple\s+|clean\s+|short\s+)*(?:(?:python|swift|javascript|typescript|rust)\s+)?(?:code|function|class|snippet|example)\b"#,
            options: .regularExpression
        ) != nil && uLow.range(of: #"\b(?:file|save|workspace|read|edit|welcome\.py)\b|\.[a-z]{1,5}\b"#, options: .regularExpression) == nil

        let deterministicPyCmd = curSettings.toolsEnabled ? Self.detectDeterministicMathOrCountCommand(userPrompt) : nil
        let forcedWebQuery = (curSettings.toolsEnabled && !isPureCreative && !isPureInlineCode && deterministicPyCmd == nil)
            ? Self.detectLiveWebSearchQuery(userPrompt, priorMessages: historySnapshot)
            : nil

        // Identity & open-ended vague code grounding (matches `server.py`)
        let isSimpleIdentityQ = uLow.range(
            of: #"^\s*(?:(?:hey|hi|ok|so|wait|and)[,\s]+)*(?:who\s+(?:are\s+you|is\s+this)|who['’]?s\s+this|what\s+(?:are\s+you|model\s+are\s+you|version\s+(?:of\s+\w+\s+)?are\s+you)|what(?:['’]?s|\s+is)\s+your\s+name|(?:i\s+mean\s+)?(?:like\s+)?are\s+you\s+(?:gpt|chatgpt|claude|llama|mamba)[\w\-.\s?]*)\s*[?.!]*$"#,
            options: .regularExpression
        ) != nil
        let isPoemAboutSelf = isPureCreative && uLow.range(of: #"\babout\s+(?:yourself|you|mambanest)\b"#, options: .regularExpression) != nil
        let isBareWriteSomeCode = uLow.range(
            of: #"^\s*(?:please\s+)?(?:write|show|give)\s+(?:me\s+)?some\s+(?:(?:python|swift|clean|simple|short)\s+)?code\s*[.!?]*$"#,
            options: .regularExpression
        ) != nil
        let effectiveUserPrompt: String
        if isSimpleIdentityQ {
            effectiveUserPrompt = "Context: You are MambaNest, an on-device local Mamba-2 mixture-of-experts AI assistant running on Apple Metal (not ChatGPT or GPT-3/4).\n\nReply warmly and concisely in first person starting with \"I'm MambaNest\": \(userPrompt)"
        } else if isPoemAboutSelf {
            effectiveUserPrompt = "Write an original short poem in first person about MambaNest — a fast, local recurrent Mamba-2 mixture-of-experts AI running directly on Apple Silicon Metal."
        } else if isBareWriteSomeCode {
            effectiveUserPrompt = "Write a clean, runnable, self-contained Python function (for example, binary search on a sorted list) inline in a ```python code block with a brief explanation and sample assertions."
        } else {
            effectiveUserPrompt = userPrompt
        }

        Task.detached(priority: .userInitiated) { [weak self] in
            guard let self else { return }

            // 1. Optional upfront deterministic tool call (live web search or exact Python math/char count)
            var preToolOutput: (name: String, argsJSON: String, resultText: String)? = nil

            if let pyCmd = deterministicPyCmd {
                let argsJSON = #"{"command": \#(Self.jsonStringLiteral(pyCmd))}"#
                let stepID = UUID()
                await MainActor.run {
                    self.appendToolStep(convID: convID, msgID: asstID, record: ToolStepRecord(id: stepID, name: "bash", argumentsJSON: argsJSON, isRunning: true))
                }
                let t0 = CFAbsoluteTimeGetCurrent()
                let (out, isErr) = await toolsExec.execute(name: "bash", argumentsJSON: argsJSON)
                let ms = Int((CFAbsoluteTimeGetCurrent() - t0) * 1000)
                await MainActor.run {
                    self.finishToolStep(convID: convID, msgID: asstID, stepID: stepID, output: out, durationMs: ms, isError: isErr)
                }
                preToolOutput = ("bash", argsJSON, "Exact computed value: \(out)")
            } else if let wq = forcedWebQuery {
                let argsJSON = #"{"query": \#(Self.jsonStringLiteral(wq))}"#
                let stepID = UUID()
                await MainActor.run {
                    self.appendToolStep(convID: convID, msgID: asstID, record: ToolStepRecord(id: stepID, name: "web_search", argumentsJSON: argsJSON, isRunning: true))
                }
                let t0 = CFAbsoluteTimeGetCurrent()
                let (out, isErr) = await toolsExec.execute(name: "web_search", argumentsJSON: argsJSON)
                let ms = Int((CFAbsoluteTimeGetCurrent() - t0) * 1000)
                await MainActor.run {
                    self.finishToolStep(convID: convID, msgID: asstID, stepID: stepID, output: out, durationMs: ms, isError: isErr)
                }
                preToolOutput = ("web_search", argsJSON, out)
            }

            // 2. Prepare working episode & MemGPT archival tape on Metal queue, then run up to 3 agentic tool rounds
            var pendingModelToolCall: (name: String, argsJSON: String, raw: String)? = nil
            var round = 0
            let maxRounds = 3
            var accumulatedToolTurns: [(callJSON: String, resultText: String)] = []
            if let pre = preToolOutput {
                let canon = #"{"name": "\#(pre.name)", "arguments": \#(pre.argsJSON)}"#
                accumulatedToolTurns.append((canon, pre.resultText))
            }

            while round < maxRounds {
                if await MainActor.run(body: { self.isCancelledNow() }) { break }

                pendingModelToolCall = nil
                let isPostTool = !accumulatedToolTurns.isEmpty
                let hasWeb = accumulatedToolTurns.contains { $0.callJSON.contains("web_search") || $0.callJSON.contains("web_fetch") }
                // Always ban further tool calls on the final round (`round >= maxRounds - 1`) so an answer bubble is NEVER left empty!
                let banToolsNow = (round >= maxRounds - 1) || isPureCreative || isPureInlineCode || isSimpleIdentityQ || (hasWeb && (accumulatedToolTurns.last?.resultText.contains("Complete verified") ?? false)) || (deterministicPyCmd != nil)
                let banGrepNow = isPureCreative || isPureInlineCode || isSimpleIdentityQ || isPostTool

                await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
                    self.engineQueue.async {
                        // Segment older messages into 1M archival tape and active episode into working Mamba-2 SSM state.
                        // Never reset the active episode when the prompt contains a back-referencing pronoun ("about him", "parallelize it", etc.)!
                        let hasBackrefPronoun = uLow.range(
                            of: #"\b(?:it|its|that|this|those|these|them|he|she|him|her|his|their|shorter|longer|again|more|instead|above|previous|earlier|another)\b"#,
                            options: .regularExpression
                        ) != nil
                        let startCleanEpisode = !hasBackrefPronoun && (isPureCreative || isPureInlineCode || isSimpleIdentityQ || deterministicPyCmd != nil || forcedWebQuery != nil)
                        eng.resetWorkingState(clearArchival: false)
                        var archToks: [Int32] = [SomaTokenizer.segment]
                        let activeWindowCount = startCleanEpisode ? min(historySnapshot.count, 1) : min(historySnapshot.count, 4)
                        let archivedMsgs = historySnapshot.dropLast(activeWindowCount)
                        let activeMsgs = historySnapshot.suffix(activeWindowCount)

                        for m in archivedMsgs {
                            archToks.append(contentsOf: eng.encodeTurn(role: m.role.rawValue, content: m.text))
                        }
                        eng.tape.setArchivalTokens(archToks)

                        let wantsWorkspaceTools = curSettings.toolsEnabled && (
                            deterministicPyCmd != nil ||
                            userPrompt.contains("[Attached file:") ||
                            uLow.range(
                                of: #"\b[\w.-]+\.(?:py|swift|js|ts|md|json|txt|sh|csv|yml|yaml|html|css)\b|\b(?:workspace|file|files|folder|directory|ls|cat|grep|wc|pwd|mkdir|bash|terminal|shell|python3|read|write|edit|save)\b"#,
                                options: .regularExpression
                            ) != nil
                        )

                        var workingToks: [Int32] = [SomaTokenizer.segment]
                        let sysTxt: String
                        if !curSettings.toolsEnabled {
                            sysTxt = "You are MambaNest, a helpful, accurate, and concise assistant."
                        } else if wantsWorkspaceTools {
                            sysTxt = PiToolsExecutor.systemPromptWithTools
                        } else {
                            sysTxt = PiToolsExecutor.systemPromptWebOnly
                        }
                        workingToks.append(contentsOf: eng.encodeTurn(role: "system", content: sysTxt))

                        // Pre-inject archival MemGPT recall facts if user asks about earlier conversation facts
                        let archivedPairs = archivedMsgs.map { ($0.role.rawValue, $0.text) }
                        let recalled = (curSettings.tapeEnabled && !archivedPairs.isEmpty)
                            ? eng.tape.retrieveRelevantSnippets(query: userPrompt, archivedMessages: archivedPairs)
                            : []

                        for (idx, m) in activeMsgs.enumerated() {
                            if idx == activeMsgs.count - 1 && m.role == .user {
                                if !recalled.isEmpty {
                                    let facts = recalled.map { "- \($0)" }.joined(separator: "\n")
                                    let grounded = "Facts from earlier in this conversation:\n\(facts)\n\n\(effectiveUserPrompt)"
                                    workingToks.append(contentsOf: eng.encodeTurn(role: "user", content: grounded))
                                } else {
                                    workingToks.append(contentsOf: eng.encodeTurn(role: "user", content: effectiveUserPrompt))
                                }
                            } else {
                                workingToks.append(contentsOf: eng.encodeTurn(role: m.role.rawValue, content: m.text))
                            }
                        }

                        for tt in accumulatedToolTurns {
                            workingToks.append(contentsOf: eng.encodeTurn(role: "assistant", content: "", toolCalls: [tt.callJSON]))
                            workingToks.append(contentsOf: eng.encodeTurn(role: "tool", content: tt.resultText))
                        }

                        // Route active experts & prefill working episode
                        eng.feedTokens(workingToks)
                        if curSettings.rerouteCadence == "turn" || eng.telemetry.routerCalls == 0 {
                            eng.reroute(
                                latestUserText: userPrompt,
                                hasToolResult: isPostTool,
                                hasWebResult: hasWeb,
                                settings: curSettings
                            )
                        }

                        eng.streamAssistantAnswer(
                            settings: curSettings,
                            banTools: banToolsNow,
                            banGrep: banGrepNow,
                            afterToolResult: isPostTool,
                            isCancelled: { [weak self] in
                                guard let self else { return true }
                                self.cancelLock.lock()
                                let c = self.cancelFlag
                                self.cancelLock.unlock()
                                return c
                            },
                            onEvent: { ev in
                                switch ev {
                                case .textDelta(let piece):
                                    Task { @MainActor in
                                        self.appendAssistantDelta(convID: convID, msgID: asstID, delta: piece)
                                    }
                                case .grepLookup(let qStr, let hit):
                                    let rec = ToolStepRecord(name: "grep", argumentsJSON: qStr, output: hit ? "Matched archival tape" : "No archival match", durationMs: 1, isRunning: false, isError: false)
                                    Task { @MainActor in
                                        self.appendToolStep(convID: convID, msgID: asstID, record: rec)
                                    }
                                case .toolCall(let name, let argsJSON, let raw):
                                    pendingModelToolCall = (name, argsJSON, raw)
                                case .telemetry(let snap):
                                    Task { @MainActor in
                                        self.telemetry = snap
                                        self.attachBadge(convID: convID, msgID: asstID, snap: snap)
                                    }
                                }
                            }
                        )
                        cont.resume()
                    }
                }

                // Execute model-emitted tool call if one was requested
                if var tc = pendingModelToolCall {
                    let isLocalFsTool = ["bash", "read", "write", "edit"].contains(tc.name)
                    let hasLocalIntent = deterministicPyCmd != nil ||
                        userPrompt.contains("[Attached file:") ||
                        uLow.range(of: #"\b[\w.-]+\.(?:py|swift|js|ts|md|json|txt|sh|csv|yml|yaml|html|css)\b|\b(?:workspace|file|files|folder|directory|ls|cat|grep|wc|pwd|mkdir|bash|terminal|shell|python3|read|write|edit|save)\b"#, options: .regularExpression) != nil
                    // If the coding-agent prior misfired a local file/shell tool on a general factual question, redirect cleanly to `web_search`!
                    if isLocalFsTool && !hasLocalIntent {
                        let cleanArgs = #"{"query": \#(Self.jsonStringLiteral(userPrompt))}"#
                        tc = (name: "web_search", argsJSON: cleanArgs, raw: #"{"name": "web_search", "arguments": \#(cleanArgs)}"#)
                    } else if tc.name == "web_search" {
                        // Repair BPE quote-boundary subword drops in `web_search` queries (e.g. `" goofy"` token 191723 -> `"goy"` after `"query": "`)
                        let (repairedArgs, repairedCanon) = Self.repairWebQueryAgainstPrompt(argsJSON: tc.argsJSON, rawCall: tc.raw, userPrompt: userPrompt)
                        tc.argsJSON = repairedArgs
                        tc.raw = repairedCanon
                    }
                    // Prevent duplicate identical tool calls in the same turn
                    if accumulatedToolTurns.contains(where: { $0.callJSON == tc.raw }) {
                        break
                    }
                    let stepID = UUID()
                    await MainActor.run {
                        self.appendToolStep(convID: convID, msgID: asstID, record: ToolStepRecord(id: stepID, name: tc.name, argumentsJSON: tc.argsJSON, isRunning: true))
                    }
                    let t0 = CFAbsoluteTimeGetCurrent()
                    let (out, isErr) = await toolsExec.execute(name: tc.name, argumentsJSON: tc.argsJSON)
                    let ms = Int((CFAbsoluteTimeGetCurrent() - t0) * 1000)
                    await MainActor.run {
                        self.finishToolStep(convID: convID, msgID: asstID, stepID: stepID, output: out, durationMs: ms, isError: isErr)
                    }
                    accumulatedToolTurns.append((tc.raw, out))
                    round += 1
                } else {
                    break
                }
            }

            await MainActor.run {
                self.finalizeAssistantMessage(convID: convID, msgID: asstID)
                self.isGenerating = false
                self.saveConversations()
            }
        }
    }

    // MARK: - Intent Helpers for Instant Tool Grounding
    nonisolated private static func detectDeterministicMathOrCountCommand(_ prompt: String) -> String? {
        let s = prompt
            .replacingOccurrences(of: "’", with: "'")
            .replacingOccurrences(of: "‘", with: "'")
            .replacingOccurrences(of: "“", with: "\"")
            .replacingOccurrences(of: "”", with: "\"")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let low = s.lowercased()

        // 1a. Pasted / inline body of text character counting: `count the number of "m"s in this body of text.... <BODY>`
        if let rxBody = try? NSRegularExpression(
            pattern: #"^\s*(?:please\s+)?(?:count\s+(?:the\s+(?:number|amount)\s+of\s+|how\s+many\s+)?|how\s+many\s+(?:times\s+does\s+(?:the\s+letter\s+)?)?)['"`]?([a-zA-Z])['"`]?(?:'?s|s)?\s+(?:appear\s+|occur\s+|are\s+(?:there\s+)?)?(?:in|on|inside|within)\s+(?:this|the\s+following)\s+(?:body\s+of\s+)?(?:text|passage|paragraph|report|document|string|excerpt|message)\s*(?:[:.\-—]+|\.{2,}|\n)\s*([\s\S]{4,})$"#,
            options: .caseInsensitive
        ), let mb = rxBody.firstMatch(in: s, range: NSRange(location: 0, length: (s as NSString).length)) {
            let letter = (s as NSString).substring(with: mb.range(at: 1)).lowercased()
            let body = (s as NSString).substring(with: mb.range(at: 2))
            let bodyLit = jsonStringLiteral(body)
            return "python3 -c \"print((\(bodyLit)).lower().count('\(letter)'))\""
        }

        // 1b. Single-word character counting (`in` OR `on`!): "how many r's are there on strawberry"
        if !s.contains("\n"),
           let rx = try? NSRegularExpression(
               pattern: #"\b(?:how\s+many|count\s+(?:the\s+(?:number\s+of\s+)?|how\s+many\s+)?)\s*['"`]?([a-z])['"`]?(?:'?s)?\s+(?:appear\s+|occur\s+|are\s+(?:there\s+)?|is\s+there\s+)?(?:in|on|inside|within|of)\s+(?:the\s+(?:word|string|name)\s+)?['"`]?([a-z]{2,48})['"`]?\s*[?.!]*$"#,
               options: .caseInsensitive
           ),
           let m = rx.firstMatch(in: s, range: NSRange(location: 0, length: (s as NSString).length)) {
            let letter = (s as NSString).substring(with: m.range(at: 1)).lowercased()
            let word = (s as NSString).substring(with: m.range(at: 2)).lowercased()
            return "python3 -c \"print('\(word)'.count('\(letter)'))\""
        }

        // 2. Explicit scientific function call anywhere in a short conversational prompt (e.g. "Not to much.. what's the sqrt(2)")
        if s.count <= 140,
           let rxFn = try? NSRegularExpression(pattern: #"\b((?:math\.)?(?:tanh|sinh|cosh|sqrt|sin|cos|tan|log|exp)\s*\([\d.+\-*/\s*(?:math\.)?pi]+\))"#, options: .caseInsensitive),
           let mf = rxFn.firstMatch(in: s, range: NSRange(location: 0, length: (s as NSString).length)) {
            var fnExpr = (s as NSString).substring(with: mf.range(at: 1))
            for fn in ["tanh", "sinh", "cosh", "sqrt", "sin", "cos", "tan", "log", "exp"] {
                fnExpr = fnExpr.replacingOccurrences(of: #"\b(?<!math\.)\#(fn)\s*\("#, with: "math.\(fn)(", options: [.regularExpression, .caseInsensitive])
            }
            fnExpr = fnExpr.replacingOccurrences(of: #"\b(?<!math\.)pi\b"#, with: "math.pi", options: [.regularExpression, .caseInsensitive])
            if let jsVal = PiToolsExecutor.evalPythonSnippetInJS(fnExpr) {
                if Double(jsVal) != nil && !jsVal.contains(".") {
                    return "python3 -c \"import math; print(int(\(fnExpr)))\""
                }
                return "python3 -c \"import math; print(f'{\(fnExpr):.8f}')\""
            }
        }

        // 3. Pure arithmetic / caret power `2^10`
        if low.range(of: #"\b\d+\s*(?:\^|\*\*)\s*\d+\b"#, options: .regularExpression) != nil ||
           low.range(of: #"(?:what(?:'?s|\s+is)|compute|calculate|evaluate)\s+[\d().\s+\-*/^]+[?.!]*$"#, options: .regularExpression) != nil {
            var expr = s.replacingOccurrences(of: #"^(?i).*?(?:what(?:'?s|\s+is)|compute|calculate|evaluate)\s+"#, with: "", options: .regularExpression)
                .replacingOccurrences(of: #"(?i)\s+to\s+\d+\s+decimal\s+places.*$"#, with: "", options: .regularExpression)
                .trimmingCharacters(in: CharacterSet(charactersIn: " ?.!,"))
            expr = expr.replacingOccurrences(of: "^", with: "**")
            if PiToolsExecutor.evalPythonSnippetInJS(expr) != nil {
                return "python3 -c \"import math; print(\(expr))\""
            }
        }
        return nil
    }

    nonisolated private static func detectLiveWebSearchQuery(_ prompt: String, priorMessages: [ChatMessage]) -> String? {
        let norm = prompt
            .replacingOccurrences(of: "’", with: "'")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let low = norm.lowercased()
        let lowStripped = low.trimmingCharacters(in: CharacterSet(charactersIn: " ?.!,"))

        // Explicit retry / "Look it up." / "search online" / "using your web tool"
        if ["look it up", "look that up", "search online", "check online", "google it", "use web_search"].contains(lowStripped) {
            if let prevU = priorMessages.last(where: { $0.role == .user })?.text {
                return prevU
            }
        }
        if low.range(of: #"\b(?:look\s+up\b|(?:search|find|check)\s+online|using\s+(?:your\s+)?(?:web_search|web\s+tool|search\s+tool|internet))\b"#, options: .regularExpression) != nil {
            return norm
        }

        // Weather
        if low.range(of: #"\b(weath[ea]r|weatehr|wheather|wether|weathr|forecast|forcast|temperature|temprature)\b"#, options: .regularExpression) != nil {
            return norm
        }

        // Stocks & Broad Stock Market ("What's the stock market at today.. how did it do?", "goog stock price")
        if low.range(of: #"\b(stock\s+market|how\s+(?:did|is)\s+the\s+market\s+(?:do|doing)|s&p\s*500|dow\s+jones|stock\s+price|share\s+price|trading\s+at|stock\s+quote|market\s+cap)\b|\b(?:why|how\s+come)\b.*\b(?:stocks?|shares?)\b|\b(?:stocks?|shares?)\b.*\b(?:increasing|decreasing|rising|falling|jumping|dropping|up|down|trading)\b"#, options: .regularExpression) != nil {
            return norm
        }

        // Local places / coffee shops / cafes / restaurants in a city
        if low.range(of: #"\b(?:recommend|suggest|find(?:\s+me)?|best|good|top|where\s+(?:can\s+i|to))\b"#, options: .regularExpression) != nil &&
           low.range(of: #"\b(?:coffee(?:\s+shops?)?|cafes?|cafés?|restaurants?|pizz(?:a|erias?)|sushi|ramen|tacos?|bars?|hotels?|baker(?:y|ies)|bookstores?)\b"#, options: .regularExpression) != nil &&
           low.range(of: #"\b(?:in|near|around|at)\s+[a-z]{2,}"#, options: .regularExpression) != nil {
            return norm
        }

        // Chronological / structured factual lists ("list the US presidents in order", "what are the bill of rights")
        if low.range(of: #"\b(?:bill\s+of\s+rights|(?:u\.?s\.?|united\s+states|american)\s+presidents?\b.*\b(?:order|list)|list\s+(?:all\s+)?(?:the\s+)?(?:u\.?s\.?|united\s+states|american)\s+presidents?)\b"#, options: .regularExpression) != nil {
            return norm
        }

        // Elliptical follow-up ("what about anthropic")
        if let prevU = priorMessages.last(where: { $0.role == .user })?.text {
            let pLow = prevU.lowercased()
            if low.hasPrefix("what about ") || low.hasPrefix("how about ") {
                let subj = norm.replacingOccurrences(of: #"^(?i)\s*(?:and\s+)?(?:what|how)\s+about\s+"#, with: "", options: .regularExpression).trimmingCharacters(in: CharacterSet(charactersIn: " ?.!"))
                if pLow.contains("stock") || pLow.contains("trading") || pLow.contains("price") || pLow.contains("market") {
                    return "current stock price of \(subj)"
                }
                if pLow.contains("weather") || pLow.contains("temperature") {
                    return "current weather in \(subj)"
                }
            }
        }

        if low.range(of: #"^\s*(?:who\s+is|who\s+was)\s+[a-z]{2,}"#, options: .regularExpression) != nil &&
           !low.contains("who are you") && !low.contains("who is this") {
            return norm
        }
        return nil
    }

    /// Repairs BPE quote-boundary subword drops in model-emitted `web_search` queries by aligning unknown tokens
    /// against close edit-distance words (`<= 2` edits, same first & last character) actually present in `userPrompt`.
    nonisolated private static func repairWebQueryAgainstPrompt(argsJSON: String, rawCall: String, userPrompt: String) -> (String, String) {
        guard let data = argsJSON.data(using: .utf8),
              var obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let q = obj["query"] as? String, !q.isEmpty else {
            return (argsJSON, rawCall)
        }
        let promptWords = userPrompt
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { $0.count >= 3 }
        let promptLowerSet = Set(promptWords.map { $0.lowercased() })
        let qLowerSet = Set(q.components(separatedBy: CharacterSet.alphanumerics.inverted).map { $0.lowercased() })

        func editDist(_ a: [Character], _ b: [Character]) -> Int {
            var dp = Array(0...b.count)
            for (i, ca) in a.enumerated() {
                var prev = dp[0]
                dp[0] = i + 1
                for (j, cb) in b.enumerated() {
                    let temp = dp[j + 1]
                    dp[j + 1] = (ca == cb) ? prev : 1 + min(prev, dp[j], dp[j + 1])
                    prev = temp
                }
            }
            return dp[b.count]
        }

        let tokens = q.split(separator: " ").map(String.init)
        var changed = false
        let repairedTokens = tokens.map { tok -> String in
            let clean = tok.trimmingCharacters(in: .punctuationCharacters)
            let low = clean.lowercased()
            guard low.count >= 3, !promptLowerSet.contains(low) else { return tok }
            let aChars = Array(low)
            var bestMatch: String? = nil
            var bestDist = 3
            for pw in promptWords {
                let pwLow = pw.lowercased()
                if qLowerSet.contains(pwLow) || pwLow.count < 4 { continue }
                let bChars = Array(pwLow)
                guard aChars.first == bChars.first && aChars.last == bChars.last && abs(aChars.count - bChars.count) <= 2 else { continue }
                let d = editDist(aChars, bChars)
                if d <= 2 && d < bestDist {
                    bestDist = d
                    bestMatch = pw
                }
            }
            if let rep = bestMatch {
                changed = true
                return tok.replacingOccurrences(of: clean, with: rep)
            }
            return tok
        }
        guard changed else { return (argsJSON, rawCall) }
        let newQ = repairedTokens.joined(separator: " ")
        obj["query"] = newQ
        if let newArgsData = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]),
           let newArgsStr = String(data: newArgsData, encoding: .utf8) {
            return (newArgsStr, #"{"name": "web_search", "arguments": \#(newArgsStr)}"#)
        }
        return (argsJSON, rawCall)
    }

    nonisolated private static func jsonStringLiteral(_ s: String) -> String {
        if let d = try? JSONSerialization.data(withJSONObject: [s]),
           let arrStr = String(data: d, encoding: .utf8),
           arrStr.count >= 2 {
            return String(arrStr.dropFirst().dropLast())
        }
        return "\"\(s)\""
    }

    // MARK: - Streaming Message Mutation Helpers
    private func appendAssistantDelta(convID: UUID, msgID: UUID, delta: String) {
        guard let cIdx = conversations.firstIndex(where: { $0.id == convID }),
              let mIdx = conversations[cIdx].messages.firstIndex(where: { $0.id == msgID }) else { return }
        conversations[cIdx].messages[mIdx].text += delta
    }

    private func appendToolStep(convID: UUID, msgID: UUID, record: ToolStepRecord) {
        guard let cIdx = conversations.firstIndex(where: { $0.id == convID }),
              let mIdx = conversations[cIdx].messages.firstIndex(where: { $0.id == msgID }) else { return }
        conversations[cIdx].messages[mIdx].toolSteps.append(record)
    }

    private func finishToolStep(convID: UUID, msgID: UUID, stepID: UUID, output: String, durationMs: Int, isError: Bool) {
        guard let cIdx = conversations.firstIndex(where: { $0.id == convID }),
              let mIdx = conversations[cIdx].messages.firstIndex(where: { $0.id == msgID }),
              let sIdx = conversations[cIdx].messages[mIdx].toolSteps.firstIndex(where: { $0.id == stepID }) else { return }
        conversations[cIdx].messages[mIdx].toolSteps[sIdx].output = output
        conversations[cIdx].messages[mIdx].toolSteps[sIdx].durationMs = durationMs
        conversations[cIdx].messages[mIdx].toolSteps[sIdx].isError = isError
        conversations[cIdx].messages[mIdx].toolSteps[sIdx].isRunning = false
    }

    private func attachBadge(convID: UUID, msgID: UUID, snap: NestTelemetry) {
        guard let cIdx = conversations.firstIndex(where: { $0.id == convID }),
              let mIdx = conversations[cIdx].messages.firstIndex(where: { $0.id == msgID }) else { return }
        let topExp = snap.activeBodies.dropFirst().first?.name.replacingOccurrences(of: "pi81m-v2r11-", with: "").replacingOccurrences(of: "pi81m-", with: "") ?? ""
        conversations[cIdx].messages[mIdx].telemetry = MessageTelemetryBadge(
            tokPerSec: snap.tokPerSec,
            ttftSec: snap.ttftSec,
            tokens: snap.lastTokens,
            seedSize: snap.seedSize,
            k: snap.k,
            topExpert: topExp,
            tapeHits: snap.tapeHitsLast,
            tapeLookups: snap.tapeLookupsLast,
            ramMB: snap.ramMB
        )
    }

    private func finalizeAssistantMessage(convID: UUID, msgID: UUID) {
        guard let cIdx = conversations.firstIndex(where: { $0.id == convID }),
              let mIdx = conversations[cIdx].messages.firstIndex(where: { $0.id == msgID }) else { return }
        conversations[cIdx].messages[mIdx].isStreaming = false
        conversations[cIdx].updatedAt = Date()
        let outTxt = conversations[cIdx].messages[mIdx].text
        let badge = conversations[cIdx].messages[mIdx].telemetry?.summary ?? ""
        if ProcessInfo.processInfo.arguments.contains("--autotest") {
            let logLine = "[AUTOTEST_DONE] \(badge) | REPLY: \(outTxt)\n"
            if let doc = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
                try? logLine.write(to: doc.appendingPathComponent("autotest_result.txt"), atomically: true, encoding: .utf8)
            }
            print(logLine)
        }
    }

    // MARK: - Text-to-Speech Read Aloud & Toast
    func toggleSpeak(_ message: ChatMessage) {
        if speechSynthesizer.isSpeaking {
            speechSynthesizer.stopSpeaking(at: .immediate)
            if speakingMessageID == message.id {
                speakingMessageID = nil
                return
            }
        }
        let clean = message.text.replacingOccurrences(of: "```", with: " ")
        let utterance = AVSpeechUtterance(string: clean)
        utterance.voice = AVSpeechSynthesisVoice(language: "en-US")
        utterance.rate = 0.51
        speakingMessageID = message.id
        speechSynthesizer.speak(utterance)
    }

    func showToast(_ text: String) {
        withAnimation(.spring(response: 0.28, dampingFraction: 0.85)) {
            toastMessage = text
        }
        Task { @MainActor in
            try? await Task.sleep(nanoseconds: 2_600_000_000)
            if self.toastMessage == text {
                withAnimation { self.toastMessage = nil }
            }
        }
    }

    private static func autoTitle(from prompt: String) -> String {
        let words = prompt
            .replacingOccurrences(of: "\n", with: " ")
            .split(separator: " ")
            .prefix(6)
            .joined(separator: " ")
        return words.isEmpty ? "New Chat" : (words.count > 38 ? String(words.prefix(38)) + "…" : words)
    }
}
