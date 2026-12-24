import SwiftUI
import UIKit

/// Main ChatGPT-style iOS interface fused with MambaNest `pi` harness UX:
///   - Left slide-out conversation history drawer (Search, Pinned, Today, Rename/Pin/Export/Delete, Metal RAM badge)
///   - Top header with Model & Mixture selector pill (`MambaNest 800m · k=4 ⌄`) and New Chat button
///   - Streaming message timeline with welcome starter chips & smart scroll-to-bottom pill
///   - Persistent `pi` telemetry strip + `/` slash-command autocomplete + expanding ChatGPT composer
struct ChatRootView: View {
    @ObservedObject var vm: ChatViewModel
    @FocusState private var composerFocused: Bool

    @State private var renameTargetID: UUID? = nil
    @State private var renameDraft: String = ""
    @State private var showRenameAlert = false
    @State private var localDraft: String = ""
    @State private var lastStreamScrollAt: CFAbsoluteTime = 0

    private let starterPrompts: [(icon: String, title: String, subtitle: String, prompt: String)] = [
        ("chart.line.uptrend.xyaxis", "Anthropic & Google stocks", "Live Yahoo quote & catalysts", "why is anthropic stock increasing so much?"),
        ("cloud.snow", "Live weather", "Open-Meteo forecast", "whats the weather in anchorage alaska"),
        ("chevron.left.forwardslash.chevron.right", "Write Python code", "Clean inline implementation", "write me a function in python to sort a list of numbers"),
        ("function", "Exact 8-digit math", "On-device sandbox evaluation", "what is tanh(1.2)"),
        ("sparkles", "Write an original poem", "Zero-tool pure neural generation", "write me a poem"),
        ("folder", "Inspect Workspace", "Read welcome.py on device", "read welcome.py and explain what fib(10) computes"),
    ]

    var body: some View {
        ZStack(alignment: .leading) {
            mainChatPane
                .disabled(vm.showSidebar)

            if vm.showSidebar {
                Color.black.opacity(0.35)
                    .ignoresSafeArea()
                    .onTapGesture {
                        withAnimation(.spring(response: 0.28, dampingFraction: 0.86)) {
                            vm.showSidebar = false
                        }
                    }

                sidebarDrawer
                    .frame(width: 305)
                    .transition(.move(edge: .leading))
            }

            if let toast = vm.toastMessage {
                VStack {
                    Text(toast)
                        .font(.footnote.weight(.medium))
                        .foregroundStyle(Color(.systemBackground))
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                        .background(Color.primary.opacity(0.9))
                        .clipShape(Capsule())
                        .shadow(radius: 6)
                        .padding(.top, 56)
                    Spacer()
                }
                .frame(maxWidth: .infinity)
                .transition(.move(edge: .top).combined(with: .opacity))
            }
        }
        .sheet(isPresented: $vm.showNestControlSheet) {
            NestControlSheet(vm: vm)
        }
        .sheet(isPresented: $vm.showWorkspaceSheet) {
            WorkspaceSheet(vm: vm)
        }
        .alert("Rename Chat", isPresented: $showRenameAlert) {
            TextField("Conversation title", text: $renameDraft)
            Button("Cancel", role: .cancel) {}
            Button("Save") {
                if let id = renameTargetID {
                    vm.renameConversation(id, newTitle: renameDraft)
                }
            }
        }
    }

    // MARK: - Main Chat Pane
    private var mainChatPane: some View {
        VStack(spacing: 0) {
            topNavigationBar
            Divider().opacity(0.35)

            if let prog = vm.downloadProgress {
                VStack(spacing: 16) {
                    Spacer()
                    MambaSnakeLogoView(size: 56)
                    Text("Downloading On-Device Metal Weights")
                        .font(.headline)
                    Text("Core 800m Mamba-2 Seed + 8 Routed 81M Experts (GitHub Release \(MambaModelDownloader.releaseTag))")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal, 32)
                    ProgressView(value: prog.fraction)
                        .tint(Color(red: 0.12, green: 0.78, blue: 0.56))
                        .padding(.horizontal, 40)
                    Text(String(format: "%.0f / %.0f MB · %@ (%d/%d)", prog.completedMB, prog.totalMB, prog.currentFile, prog.fileIndex, prog.totalFiles))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                    Spacer()
                }
            } else if let err = vm.engineLoadError {
                VStack(spacing: 14) {
                    Spacer()
                    Image(systemName: "exclamationmark.triangle.fill")
                        .font(.largeTitle)
                        .foregroundStyle(.orange)
                    Text("Model Setup Required")
                        .font(.headline)
                    Text(err)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal, 32)
                    Button {
                        vm.retryBootEngine()
                    } label: {
                        Label("Retry Weight Download", systemImage: "arrow.clockwise")
                            .font(.subheadline.weight(.semibold))
                            .padding(.horizontal, 18)
                            .padding(.vertical, 10)
                            .background(Color(red: 0.12, green: 0.78, blue: 0.56))
                            .foregroundStyle(.white)
                            .clipShape(Capsule())
                    }
                    .padding(.top, 4)
                    Spacer()
                }
            } else {
                messagesTimeline
            }

            bottomComposerSection
        }
        .background(Color(.systemBackground))
    }

    // MARK: - Top ChatGPT Header Bar
    private var topNavigationBar: some View {
        HStack {
            Button {
                composerFocused = false
                withAnimation(.spring(response: 0.28, dampingFraction: 0.86)) {
                    vm.showSidebar.toggle()
                }
            } label: {
                Image(systemName: "line.3.horizontal")
                    .font(.system(size: 19, weight: .medium))
                    .foregroundStyle(.primary)
                    .frame(width: 38, height: 38)
            }
            .buttonStyle(.plain)

            Spacer()

            Button {
                vm.showNestControlSheet = true
            } label: {
                HStack(spacing: 5) {
                    MambaSnakeLogoView(size: 19)
                    Text("MambaNest \(vm.settings.seedSize)")
                        .font(.system(size: 14, weight: .semibold))
                        .lineLimit(1)
                    Text("k=\(vm.settings.k)")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                    if !vm.isEngineLoading && vm.telemetry.ramMB > 0 {
                        Text("· \(vm.telemetry.ramShortString)")
                            .font(.system(size: 11, weight: .semibold, design: .monospaced))
                            .foregroundStyle(.green)
                            .lineLimit(1)
                    }
                    Image(systemName: "chevron.down")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(.secondary)
                }
                .fixedSize(horizontal: true, vertical: false)
                .padding(.horizontal, 11)
                .padding(.vertical, 6)
                .background(Color(.secondarySystemBackground))
                .clipShape(Capsule())
            }
            .buttonStyle(.plain)

            Spacer()

            Button {
                UIImpactFeedbackGenerator(style: .light).impactOccurred()
                vm.createNewConversation()
            } label: {
                Image(systemName: "square.and.pencil")
                    .font(.system(size: 18, weight: .medium))
                    .foregroundStyle(.primary)
                    .frame(width: 38, height: 38)
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
    }

    // MARK: - Messages Timeline & Welcome Starter Cards
    private var messagesTimeline: some View {
        ScrollViewReader { proxy in
            ScrollView {
                if vm.currentConversation.messages.isEmpty {
                    emptyWelcomeView
                } else {
                    // Use standard VStack (not LazyVStack) to eliminate iOS 26 SwiftUI `LazySubviewPlacements` layout cycles
                    // when the bottom multi-line composer dynamically expands/contracts height.
                    VStack(spacing: 8) {
                        ForEach(vm.currentConversation.messages) { msg in
                            let isLastAsst = (msg.id == vm.currentConversation.messages.last(where: { $0.role == .assistant })?.id)
                            MessageRowView(
                                message: msg,
                                isLastAssistant: isLastAsst,
                                isSpeaking: vm.speakingMessageID == msg.id,
                                onRegenerate: { vm.regenerateLastResponse() },
                                onEditUser: { newTxt in vm.editUserMessage(id: msg.id, newText: newTxt) },
                                onSpeak: { vm.toggleSpeak(msg) },
                                onSaveCodeToWorkspace: { fname, body in
                                    let target = vm.tools.workspaceURL.appendingPathComponent(fname)
                                    try? body.write(to: target, atomically: true, encoding: .utf8)
                                    vm.showToast("Saved \(fname) to Workspace")
                                },
                                onToast: { vm.showToast($0) }
                            )
                            .id(msg.id)
                        }
                        Color.clear
                            .frame(height: 12)
                            .id("BOTTOM_ANCHOR")
                    }
                    .padding(.top, 10)
                }
            }
            .scrollDismissesKeyboard(.interactively)
            .onChange(of: vm.currentConversation.messages.last?.text) { _, _ in
                let now = CFAbsoluteTimeGetCurrent()
                if now - lastStreamScrollAt >= 0.085 {
                    lastStreamScrollAt = now
                    proxy.scrollTo("BOTTOM_ANCHOR", anchor: .bottom)
                }
            }
            .onChange(of: vm.isGenerating) { _, generating in
                if !generating {
                    proxy.scrollTo("BOTTOM_ANCHOR", anchor: .bottom)
                }
            }
            .onChange(of: vm.currentConversation.messages.count) { _, _ in
                withAnimation(.easeOut(duration: 0.16)) {
                    proxy.scrollTo("BOTTOM_ANCHOR", anchor: .bottom)
                }
            }
        }
    }

    private var emptyWelcomeView: some View {
        VStack(spacing: 22) {
            Spacer(minLength: 36)

            MambaSnakeLogoView(size: 68)

            VStack(spacing: 6) {
                Text("MambaNest On-Device")
                    .font(.title3.weight(.bold))
                Text(vm.isEngineLoading
                     ? "Mapping Metal weights into unified memory…"
                     : "100% local Metal Mamba-2 (\(vm.settings.seedSize) + \(max(0, vm.settings.k - 1)) routed 81M experts · \(vm.telemetry.ramShortString) RAM)")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 28)
            }

            LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 10) {
                ForEach(Array(starterPrompts.enumerated()), id: \.offset) { _, card in
                    Button {
                        vm.composerText = card.prompt
                        vm.sendCurrentInput()
                    } label: {
                        VStack(alignment: .leading, spacing: 5) {
                            Image(systemName: card.icon)
                                .font(.subheadline.weight(.semibold))
                                .foregroundStyle(.blue)
                            Text(card.title)
                                .font(.footnote.weight(.semibold))
                                .foregroundStyle(.primary)
                                .lineLimit(1)
                            Text(card.subtitle)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(12)
                        .background(Color(.secondarySystemBackground))
                        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                    }
                    .buttonStyle(.plain)
                    .disabled(vm.isEngineLoading)
                }
            }
            .padding(.horizontal, 16)

            Spacer(minLength: 24)
        }
    }

    // MARK: - Persistent `pi` Telemetry Footer + Slash Popup + ChatGPT Composer
    private var bottomComposerSection: some View {
        VStack(spacing: 6) {
            // Slash command autocomplete popup (mirrors `pi` TUI `/seed_size`, `/k`, `/tools`, `/tape`, ...)
            if !vm.matchingSlashCommands.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(vm.matchingSlashCommands) { spec in
                            Button {
                                if spec.command == "/route" || spec.command == "/status" || spec.command == "/new" || spec.command == "/clear" {
                                    localDraft = ""
                                    vm.composerText = spec.command
                                    vm.sendCurrentInput()
                                } else {
                                    localDraft = spec.command + " "
                                    vm.composerText = localDraft
                                }
                            } label: {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(spec.usage)
                                        .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                                        .foregroundStyle(.primary)
                                    Text(spec.detail)
                                        .font(.caption2)
                                        .foregroundStyle(.secondary)
                                        .lineLimit(1)
                                }
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(Color(.secondarySystemBackground))
                                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(.horizontal, 14)
                }
            }

            // Attached file chip
            if let att = vm.attachedFileName {
                HStack(spacing: 6) {
                    Image(systemName: "doc.text.fill")
                        .font(.caption)
                    Text(att)
                        .font(.caption.weight(.medium))
                    Button {
                        vm.attachedFileName = nil
                        vm.attachedFileContent = nil
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                }
                .padding(.horizontal, 16)
            }

            // Persistent `pi` Status Line (tap to inspect full `/nest` router panel)
            Button {
                vm.showNestControlSheet = true
            } label: {
                HStack(spacing: 6) {
                    Text(vm.isEngineLoading ? "MambaNest · loading Metal weights…" : vm.telemetry.footerLine)
                        .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                    Spacer(minLength: 0)
                    Text(vm.settings.toolsEnabled ? "tools on" : "tools off")
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .foregroundStyle(vm.settings.toolsEnabled ? .green : .secondary)
                }
                .padding(.horizontal, 16)
            }
            .buttonStyle(.plain)

            // ChatGPT Expanding Pill Composer
            HStack(alignment: .bottom, spacing: 8) {
                Button {
                    composerFocused = false
                    vm.showWorkspaceSheet = true
                } label: {
                    Image(systemName: "plus")
                        .font(.system(size: 17, weight: .semibold))
                        .foregroundStyle(.primary)
                        .frame(width: 34, height: 34)
                        .background(Color(.secondarySystemBackground))
                        .clipShape(Circle())
                }

                HStack(alignment: .bottom, spacing: 6) {
                    TextField("Message MambaNest (or type / for pi commands)", text: $localDraft, axis: .vertical)
                        .lineLimit(1...6)
                        .focused($composerFocused)
                        .font(.body)
                        .padding(.vertical, 8)
                        .padding(.leading, 12)
                        .onChange(of: localDraft) { _, newVal in
                            // Only publish to ViewModel when typing a `/` slash command so normal multi-line typing doesn't invalidate the whole chat view
                            if newVal.hasPrefix("/") || vm.composerText.hasPrefix("/") {
                                vm.composerText = newVal
                            }
                        }
                        .onSubmit {
                            if !localDraft.contains("\n") {
                                submitDraft()
                            }
                        }

                    if vm.isGenerating {
                        Button {
                            UIImpactFeedbackGenerator(style: .medium).impactOccurred()
                            vm.cancelGeneration()
                        } label: {
                            Image(systemName: "stop.fill")
                                .font(.system(size: 13, weight: .bold))
                                .foregroundStyle(Color(.systemBackground))
                                .frame(width: 30, height: 30)
                                .background(Color.primary)
                                .clipShape(Circle())
                        }
                        .padding(4)
                    } else {
                        let canSend = !localDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && !vm.isEngineLoading
                        Button {
                            UIImpactFeedbackGenerator(style: .light).impactOccurred()
                            submitDraft()
                        } label: {
                            Image(systemName: "arrow.up")
                                .font(.system(size: 14, weight: .bold))
                                .foregroundStyle(Color(.systemBackground))
                                .frame(width: 30, height: 30)
                                .background(canSend ? Color.primary : Color.secondary.opacity(0.35))
                                .clipShape(Circle())
                        }
                        .disabled(!canSend)
                        .padding(4)
                    }
                }
                .background(Color(.secondarySystemBackground))
                .clipShape(RoundedRectangle(cornerRadius: 22, style: .continuous))
            }
            .padding(.horizontal, 12)
            .padding(.bottom, 8)
        }
        .padding(.top, 6)
        .background(Color(.systemBackground))
    }

    private func submitDraft() {
        let text = localDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !vm.isGenerating, !vm.isEngineLoading else { return }
        localDraft = ""
        vm.composerText = text
        vm.sendCurrentInput()
    }

    // MARK: - Left Slide-Out ChatGPT Conversation Drawer
    private var sidebarDrawer: some View {
        let filtered = vm.conversations.filter { sess in
            let q = vm.sidebarSearchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if q.isEmpty { return true }
            return sess.title.lowercased().contains(q) || sess.messages.contains { $0.text.lowercased().contains(q) }
        }
        let pinned = filtered.filter(\.isPinned)
        let unpinned = filtered.filter { !$0.isPinned }

        return VStack(alignment: .leading, spacing: 0) {
            // Search & New Chat row
            HStack(spacing: 8) {
                HStack(spacing: 6) {
                    Image(systemName: "magnifyingglass")
                        .foregroundStyle(.secondary)
                        .font(.subheadline)
                    TextField("Search chats", text: $vm.sidebarSearchText)
                        .font(.subheadline)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 8)
                .background(Color(.secondarySystemBackground))
                .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))

                Button {
                    vm.createNewConversation()
                } label: {
                    Image(systemName: "square.and.pencil")
                        .font(.system(size: 17, weight: .medium))
                        .frame(width: 34, height: 34)
                }
                .foregroundStyle(.primary)
            }
            .padding(.horizontal, 14)
            .padding(.top, 12)
            .padding(.bottom, 10)

            List {
                if !pinned.isEmpty {
                    Section("Pinned") {
                        ForEach(pinned) { sess in
                            sidebarRow(sess)
                        }
                    }
                }
                Section("Conversations") {
                    ForEach(unpinned) { sess in
                        sidebarRow(sess)
                    }
                }
            }
            .listStyle(.plain)

            Divider()

            // Bottom Hardware & Workspace Card
            VStack(alignment: .leading, spacing: 6) {
                Button {
                    vm.showSidebar = false
                    vm.showWorkspaceSheet = true
                } label: {
                    HStack {
                        Image(systemName: "folder.fill")
                            .foregroundStyle(.blue)
                        Text("On-Device pi Workspace")
                            .font(.subheadline.weight(.medium))
                        Spacer()
                        Image(systemName: "chevron.right")
                            .font(.caption)
                            .foregroundStyle(.tertiary)
                    }
                }
                .foregroundStyle(.primary)
                .padding(.bottom, 4)

                HStack(spacing: 6) {
                    Image(systemName: "memorychip")
                        .font(.caption)
                        .foregroundStyle(.green)
                    Text("\(vm.telemetry.gpuName) · \(vm.telemetry.ramShortString) RAM")
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }
            .padding(14)
            .background(Color(.secondarySystemBackground).opacity(0.6))
        }
        .background(Color(.systemBackground))
    }

    private func sidebarRow(_ sess: ConversationSession) -> some View {
        let isSelected = (sess.id == vm.currentConversationID)
        return Button {
            vm.selectConversation(sess.id)
        } label: {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(sess.title)
                        .font(.subheadline.weight(isSelected ? .semibold : .regular))
                        .foregroundStyle(.primary)
                        .lineLimit(1)
                    Text(sess.previewText)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                Spacer()
                if sess.isPinned {
                    Image(systemName: "pin.fill")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            }
            .padding(.vertical, 4)
            .contentShape(Rectangle())
        }
        .listRowBackground(isSelected ? Color(.secondarySystemBackground) : Color.clear)
        .contextMenu {
            Button {
                vm.togglePinConversation(sess.id)
            } label: {
                Label(sess.isPinned ? "Unpin" : "Pin", systemImage: sess.isPinned ? "pin.slash" : "pin")
            }
            Button {
                renameTargetID = sess.id
                renameDraft = sess.title
                showRenameAlert = true
            } label: {
                Label("Rename", systemImage: "pencil")
            }
            ShareLink(item: vm.exportConversationMarkdown(sess)) {
                Label("Export Markdown", systemImage: "square.and.arrow.up")
            }
            Button(role: .destructive) {
                vm.deleteConversation(sess.id)
            } label: {
                Label("Delete", systemImage: "trash")
            }
        }
        .swipeActions(edge: .trailing) {
            Button(role: .destructive) {
                vm.deleteConversation(sess.id)
            } label: {
                Label("Delete", systemImage: "trash")
            }
        }
    }
}
