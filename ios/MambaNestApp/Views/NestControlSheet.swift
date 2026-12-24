import SwiftUI

/// Live `pi` Harness Control & Telemetry Inspector (`/nest`, `/status`, `/seed_size`, `/k`, `/tools`, `/tape`, `/weights`, `/temp`, `/rep`).
struct NestControlSheet: View {
    @ObservedObject var vm: ChatViewModel
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                // 1. Live Metal & Unified RAM Status Card
                Section("On-Device Metal & Unified RAM") {
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            MambaSnakeLogoView(size: 24)
                            Text(vm.telemetry.gpuName)
                                .font(.subheadline.weight(.semibold))
                            Spacer()
                            Text("\(vm.telemetry.ramShortString) RAM")
                                .font(.system(.caption, design: .monospaced).weight(.semibold))
                                .padding(.horizontal, 9)
                                .padding(.vertical, 4)
                                .background(Color.green.opacity(0.16))
                                .foregroundStyle(.green)
                                .clipShape(Capsule())
                        }
                        Text(vm.telemetry.footerLine)
                            .font(.system(size: 11.5, design: .monospaced))
                            .foregroundStyle(.secondary)

                        Divider()

                        HStack {
                            Text("Active Metal Weights (mmap)")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Spacer()
                            Text("\(vm.telemetry.weightsMB) MB")
                                .font(.system(.caption, design: .monospaced))
                        }
                        HStack {
                            Text("SSM Recurrent State & App Heap")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Spacer()
                            Text("\(vm.telemetry.heapMB) MB")
                                .font(.system(.caption, design: .monospaced))
                        }
                        if vm.telemetry.availHeadroomMB > 0 {
                            HStack {
                                Text("iOS Available Headroom")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                Spacer()
                                Text(String(format: "%.2f GB free", Double(vm.telemetry.availHeadroomMB) / 1024.0))
                                    .font(.system(.caption, design: .monospaced))
                                    .foregroundStyle(.secondary)
                            }
                        }
                    }
                    .padding(.vertical, 4)
                }

                // 2. Active Routed Bodies & Weights (`/nest`)
                Section {
                    ForEach(Array(vm.telemetry.activeBodies.enumerated()), id: \.offset) { idx, item in
                        VStack(alignment: .leading, spacing: 5) {
                            HStack {
                                Text(idx == 0 ? "Seed · \(item.name)" : "Expert #\(idx) · \(item.name)")
                                    .font(.system(size: 13, weight: idx == 0 ? .semibold : .regular, design: .monospaced))
                                Spacer()
                                Text(String(format: "%.0f%%", item.weight * 100))
                                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                                    .foregroundStyle(.secondary)
                            }
                            GeometryReader { geo in
                                ZStack(alignment: .leading) {
                                    Capsule().fill(Color(.systemFill)).frame(height: 6)
                                    Capsule()
                                        .fill(idx == 0 ? Color.blue : Color.teal)
                                        .frame(width: max(6, geo.size.width * CGFloat(min(max(item.weight, 0), 1))), height: 6)
                                }
                            }
                            .frame(height: 6)
                        }
                        .padding(.vertical, 2)
                    }

                    Button {
                        vm.triggerManualReroute()
                    } label: {
                        Label("Re-Route Active Experts Now (/route)", systemImage: "arrow.triangle.branch")
                            .font(.subheadline.weight(.medium))
                    }
                } header: {
                    Text("Active Mixture Panel (\(vm.telemetry.routerCalls) Router Calls)")
                }

                // 3. Live T-Shirt GRPO Seed Hot-Swap (`/seed_size`)
                Section("T-Shirt GRPO Seed Size (/seed_size)") {
                    ForEach(vm.availableSeedEntries) { entry in
                        Button {
                            vm.applySeedSize(entry.seed_size)
                        } label: {
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    HStack(spacing: 6) {
                                        Text(entry.seed_size.uppercased())
                                            .font(.subheadline.weight(.bold))
                                            .foregroundStyle(.primary)
                                        Text("d=\(entry.d_model) · \(entry.n_layers) blocks")
                                            .font(.caption)
                                            .foregroundStyle(.secondary)
                                    }
                                    Text(String(format: "%.0f MB on-device mmap", entry.total_mb))
                                        .font(.caption2)
                                        .foregroundStyle(.secondary)
                                }
                                Spacer()
                                if vm.settings.seedSize == entry.seed_size {
                                    Image(systemName: "checkmark.circle.fill")
                                        .foregroundStyle(.blue)
                                }
                            }
                        }
                    }
                }

                // 4. Mixture `k`, Combiner Mode, Tools & 1M MemGPT Tape
                Section("pi Harness Controls") {
                    Stepper("Active Bodies (/k): \(vm.settings.k)", value: $vm.settings.k, in: 1...5) { _ in
                        vm.triggerManualReroute()
                    }

                    Picker("Weights (/weights)", selection: $vm.settings.weightsMode) {
                        Text("Aligned-Set-MLP").tag("combiner")
                        Text("Router Prior").tag("router")
                        Text("Equal").tag("equal")
                    }

                    Toggle("Agent Tools (/tools — Web, Math, Files)", isOn: $vm.settings.toolsEnabled)
                    Toggle("1M MemGPT Self-Grep Tape (/tape)", isOn: $vm.settings.tapeEnabled)
                }

                // 5. Sampler Settings (`/temp`, `/rep`, `/max`)
                Section("Sampler") {
                    VStack(alignment: .leading) {
                        HStack {
                            Text("Temperature (/temp)")
                            Spacer()
                            Text(String(format: "%.2f", vm.settings.temperature))
                                .font(.system(.caption, design: .monospaced))
                                .foregroundStyle(.secondary)
                        }
                        Slider(value: $vm.settings.temperature, in: 0.0...1.2, step: 0.02)
                    }
                    VStack(alignment: .leading) {
                        HStack {
                            Text("Repetition Penalty (/rep)")
                            Spacer()
                            Text(String(format: "%.2f", vm.settings.repetitionPenalty))
                                .font(.system(.caption, design: .monospaced))
                                .foregroundStyle(.secondary)
                        }
                        Slider(value: $vm.settings.repetitionPenalty, in: 1.0...1.4, step: 0.02)
                    }
                    Stepper("Max Tokens (/max): \(vm.settings.maxTokens)", value: $vm.settings.maxTokens, in: 64...1536, step: 64)
                }
            }
            .navigationTitle("MambaNest Engine")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                        .fontWeight(.semibold)
                }
            }
        }
    }
}

/// On-Device `pi` Workspace File Browser + File/Clipboard Attachment Sheet.
struct WorkspaceSheet: View {
    @ObservedObject var vm: ChatViewModel
    @Environment(\.dismiss) private var dismiss

    @State private var files: [URL] = []
    @State private var selectedFile: URL? = nil
    @State private var editorText: String = ""
    @State private var newFileName: String = ""
    @State private var showNewFileAlert = false
    @State private var showFileImporter = false

    var body: some View {
        NavigationStack {
            List {
                Section("Attach to Next Prompt") {
                    Button {
                        showFileImporter = true
                    } label: {
                        Label("Import File from iOS Files…", systemImage: "folder")
                    }

                    Button {
                        if let clip = UIPasteboard.general.string, !clip.isEmpty {
                            vm.attachedFileName = "Clipboard.txt"
                            vm.attachedFileContent = clip
                            vm.showToast("Attached clipboard (\(clip.count) chars)")
                            dismiss()
                        } else {
                            vm.showToast("Clipboard is empty")
                        }
                    } label: {
                        Label("Attach Clipboard Text", systemImage: "doc.on.clipboard")
                    }
                }

                Section {
                    if files.isEmpty {
                        Text("No files in Workspace yet.")
                            .foregroundStyle(.secondary)
                    }
                    ForEach(files, id: \.path) { url in
                        HStack {
                            Button {
                                selectedFile = url
                                editorText = (try? String(contentsOf: url, encoding: .utf8)) ?? ""
                            } label: {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(url.lastPathComponent)
                                        .font(.system(.subheadline, design: .monospaced).weight(.medium))
                                        .foregroundStyle(.primary)
                                    let sz = (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
                                    Text("\(sz) bytes")
                                        .font(.caption2)
                                        .foregroundStyle(.secondary)
                                }
                            }
                            Spacer()
                            Button("Attach") {
                                if let body = try? String(contentsOf: url, encoding: .utf8) {
                                    vm.attachedFileName = url.lastPathComponent
                                    vm.attachedFileContent = body
                                    dismiss()
                                }
                            }
                            .font(.caption.weight(.semibold))
                            .buttonStyle(.bordered)
                        }
                    }
                    .onDelete { idxSet in
                        for i in idxSet {
                            try? FileManager.default.removeItem(at: files[i])
                        }
                        reloadFiles()
                    }
                } header: {
                    HStack {
                        Text("On-Device pi Workspace (./Workspace)")
                        Spacer()
                        Button {
                            newFileName = ""
                            showNewFileAlert = true
                        } label: {
                            Label("New", systemImage: "plus")
                                .font(.caption.weight(.semibold))
                        }
                    }
                }
            }
            .navigationTitle("Workspace & Files")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                }
            }
            .onAppear(perform: reloadFiles)
            .alert("New Workspace File", isPresented: $showNewFileAlert) {
                TextField("notes.py", text: $newFileName)
                Button("Cancel", role: .cancel) {}
                Button("Create") {
                    let clean = newFileName.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !clean.isEmpty else { return }
                    let target = vm.tools.workspaceURL.appendingPathComponent(clean)
                    try? "# \(clean)\n".write(to: target, atomically: true, encoding: .utf8)
                    reloadFiles()
                }
            }
            .sheet(item: $selectedFile) { fileURL in
                NavigationStack {
                    TextEditor(text: $editorText)
                        .font(.system(size: 13, design: .monospaced))
                        .padding(8)
                        .navigationTitle(fileURL.lastPathComponent)
                        .navigationBarTitleDisplayMode(.inline)
                        .toolbar {
                            ToolbarItem(placement: .topBarLeading) {
                                Button("Close") { selectedFile = nil }
                            }
                            ToolbarItem(placement: .topBarTrailing) {
                                Button("Save") {
                                    try? editorText.write(to: fileURL, atomically: true, encoding: .utf8)
                                    selectedFile = nil
                                    reloadFiles()
                                    vm.showToast("Saved \(fileURL.lastPathComponent)")
                                }
                                .fontWeight(.semibold)
                            }
                        }
                }
            }
            .fileImporter(isPresented: $showFileImporter, allowedContentTypes: [.plainText, .sourceCode, .json, .data]) { result in
                if case .success(let url) = result {
                    let accessed = url.startAccessingSecurityScopedResource()
                    defer { if accessed { url.stopAccessingSecurityScopedResource() } }
                    if let txt = try? String(contentsOf: url, encoding: .utf8) {
                        vm.attachedFileName = url.lastPathComponent
                        vm.attachedFileContent = txt
                        dismiss()
                    }
                }
            }
        }
    }

    private func reloadFiles() {
        let items = (try? FileManager.default.contentsOfDirectory(at: vm.tools.workspaceURL, includingPropertiesForKeys: [.fileSizeKey])) ?? []
        files = items.sorted { $0.lastPathComponent < $1.lastPathComponent }
    }
}

extension URL: @retroactive Identifiable {
    public var id: String { path }
}
