import SwiftUI
import UIKit

/// Crisp vector Mamba Snake emblem (dark emerald circular badge + S-coiled raised mamba silhouette, diamond hood, alert eye & forked tongue).
struct MambaSnakeLogoView: View {
    var size: CGFloat = 28

    var body: some View {
        ZStack {
            Circle()
                .fill(
                    LinearGradient(
                        colors: [
                            Color(red: 0.06, green: 0.16, blue: 0.13),
                            Color(red: 0.03, green: 0.09, blue: 0.08),
                        ],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                )
                .overlay(
                    Circle()
                        .stroke(Color(red: 0.18, green: 0.84, blue: 0.58).opacity(0.38), lineWidth: max(1, size * 0.038))
                )

            Canvas { ctx, sz in
                let w = sz.width
                let h = sz.height

                let emeraldGrad = GraphicsContext.Shading.linearGradient(
                    Gradient(colors: [
                        Color(red: 0.36, green: 0.96, blue: 0.68),
                        Color(red: 0.10, green: 0.78, blue: 0.52),
                    ]),
                    startPoint: CGPoint(x: w * 0.25, y: h * 0.18),
                    endPoint: CGPoint(x: w * 0.78, y: h * 0.84)
                )

                // Lower tapering tail section
                var tail = Path()
                tail.move(to: CGPoint(x: w * 0.24, y: h * 0.77))
                tail.addCurve(
                    to: CGPoint(x: w * 0.68, y: h * 0.71),
                    control1: CGPoint(x: w * 0.38, y: h * 0.86),
                    control2: CGPoint(x: w * 0.66, y: h * 0.83)
                )
                ctx.stroke(
                    tail,
                    with: emeraldGrad,
                    style: StrokeStyle(lineWidth: w * 0.075, lineCap: .round, lineJoin: .round)
                )

                // Main S-coiled mamba torso rising into neck
                var bodyPath = Path()
                bodyPath.move(to: CGPoint(x: w * 0.68, y: h * 0.71))
                bodyPath.addCurve(
                    to: CGPoint(x: w * 0.35, y: h * 0.50),
                    control1: CGPoint(x: w * 0.70, y: h * 0.58),
                    control2: CGPoint(x: w * 0.33, y: h * 0.62)
                )
                bodyPath.addCurve(
                    to: CGPoint(x: w * 0.54, y: h * 0.27),
                    control1: CGPoint(x: w * 0.37, y: h * 0.38),
                    control2: CGPoint(x: w * 0.45, y: h * 0.32)
                )
                ctx.stroke(
                    bodyPath,
                    with: emeraldGrad,
                    style: StrokeStyle(lineWidth: w * 0.105, lineCap: .round, lineJoin: .round)
                )

                // Subtle flared mamba hood + sleek diamond head pointing upper-right
                var head = Path()
                head.move(to: CGPoint(x: w * 0.45, y: h * 0.31))
                head.addQuadCurve(
                    to: CGPoint(x: w * 0.69, y: h * 0.23),
                    control: CGPoint(x: w * 0.52, y: h * 0.18)
                )
                head.addQuadCurve(
                    to: CGPoint(x: w * 0.55, y: h * 0.35),
                    control: CGPoint(x: w * 0.65, y: h * 0.34)
                )
                head.closeSubpath()
                ctx.fill(head, with: emeraldGrad)

                // Delicate forked tongue
                var tongue = Path()
                tongue.move(to: CGPoint(x: w * 0.68, y: h * 0.235))
                tongue.addLine(to: CGPoint(x: w * 0.76, y: h * 0.215))
                tongue.move(to: CGPoint(x: w * 0.76, y: h * 0.215))
                tongue.addLine(to: CGPoint(x: w * 0.80, y: h * 0.185))
                tongue.move(to: CGPoint(x: w * 0.76, y: h * 0.215))
                tongue.addLine(to: CGPoint(x: w * 0.805, y: h * 0.238))
                ctx.stroke(
                    tongue,
                    with: .color(Color(red: 0.48, green: 1.0, blue: 0.78)),
                    style: StrokeStyle(lineWidth: max(0.9, w * 0.026), lineCap: .round)
                )

                // Crisp dark slit eye on the head
                let eyeR = max(0.9, w * 0.026)
                let eyeRect = CGRect(x: w * 0.585 - eyeR, y: h * 0.245 - eyeR, width: eyeR * 2, height: eyeR * 2)
                ctx.fill(Path(ellipseIn: eyeRect), with: .color(Color(red: 0.03, green: 0.09, blue: 0.08)))
            }
        }
        .frame(width: size, height: size)
    }
}

/// Renders a single User or Assistant message with ChatGPT iOS styling:
///   - User bubble: right-aligned rounded pill with Copy & Edit-and-Resend actions
///   - Assistant turn: Mamba snake avatar, collapsible Tool Execution & MemGPT `<|grep|>` cards,
///     rich Markdown blocks + native LaTeX/Unicode Math Equation cards + Fenced Code Block cards,
///     per-turn `tok/s · TTFT · RAM · routed expert` badge, and action bar.
struct MessageRowView: View {
    let message: ChatMessage
    let isLastAssistant: Bool
    let isSpeaking: Bool
    let onRegenerate: () -> Void
    let onEditUser: (String) -> Void
    let onSpeak: () -> Void
    let onSaveCodeToWorkspace: (String, String) -> Void
    let onToast: (String) -> Void

    @State private var isEditing = false
    @State private var editDraft = ""

    var body: some View {
        if message.role == .user {
            userRow
        } else {
            assistantRow
        }
    }

    // MARK: - User Bubble
    private var userRow: some View {
        VStack(alignment: .trailing, spacing: 6) {
            if isEditing {
                VStack(alignment: .trailing, spacing: 8) {
                    TextField("Edit message", text: $editDraft, axis: .vertical)
                        .lineLimit(1...8)
                        .padding(12)
                        .background(Color(.secondarySystemBackground))
                        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))

                    HStack(spacing: 10) {
                        Button("Cancel") { isEditing = false }
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                        Button("Send") {
                            isEditing = false
                            onEditUser(editDraft)
                        }
                        .font(.subheadline.weight(.semibold))
                        .padding(.horizontal, 14)
                        .padding(.vertical, 6)
                        .background(Color.primary)
                        .foregroundStyle(Color(.systemBackground))
                        .clipShape(Capsule())
                    }
                }
                .padding(.leading, 36)
            } else {
                HStack {
                    Spacer(minLength: 48)
                    VStack(alignment: .trailing, spacing: 4) {
                        if let file = message.attachedFileName {
                            HStack(spacing: 5) {
                                Image(systemName: "doc.text.fill")
                                    .font(.caption)
                                Text(file)
                                    .font(.caption.weight(.medium))
                            }
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(Color(.tertiarySystemFill))
                            .clipShape(Capsule())
                        }
                        Text(displayUserText)
                            .font(.body)
                            .foregroundStyle(.primary)
                            .padding(.horizontal, 15)
                            .padding(.vertical, 10)
                            .background(Color(.secondarySystemBackground))
                            .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))
                            .contextMenu {
                                Button {
                                    UIPasteboard.general.string = displayUserText
                                    onToast("Copied message")
                                } label: {
                                    Label("Copy", systemImage: "doc.on.doc")
                                }
                                Button {
                                    editDraft = displayUserText
                                    isEditing = true
                                } label: {
                                    Label("Edit Message", systemImage: "pencil")
                                }
                            }
                    }
                }
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 4)
    }

    private var displayUserText: String {
        if message.attachedFileName != nil,
           let range = message.text.range(of: "```\n\n") {
            return String(message.text[range.upperBound...])
        }
        return message.text
    }

    // MARK: - Assistant Turn
    private var assistantRow: some View {
        HStack(alignment: .top, spacing: 11) {
            MambaSnakeLogoView(size: 28)
                .padding(.top, 2)

            VStack(alignment: .leading, spacing: 10) {
                // Collapsible Tool Execution & MemGPT Tape Grep Cards
                if !message.toolSteps.isEmpty {
                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(message.toolSteps) { step in
                            ToolStepCardView(step: step)
                        }
                    }
                }

                // Streaming indicator or Rich Markdown + Math Equations + Fenced Code Blocks
                if message.text.isEmpty && message.isStreaming {
                    HStack(spacing: 6) {
                        ProgressView()
                            .controlSize(.small)
                        Text("Thinking on Metal GPU…")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }
                    .padding(.vertical, 4)
                } else {
                    ForEach(Array(Self.parseSegments(message.text).enumerated()), id: \.offset) { _, seg in
                        switch seg {
                        case .markdownBlocks(let blocks):
                            RichMarkdownBlocksView(blocks: blocks)
                        case .mathBlock(let rendered, let raw):
                            MathEquationCardView(rendered: rendered, rawLatex: raw, onToast: onToast)
                        case .code(let lang, let body):
                            CodeBlockCardView(
                                language: lang.isEmpty ? "code" : lang,
                                code: body,
                                onCopy: {
                                    UIPasteboard.general.string = body
                                    UIImpactFeedbackGenerator(style: .light).impactOccurred()
                                    onToast("Copied \(lang.isEmpty ? "code" : lang) snippet")
                                },
                                onSave: {
                                    let ext = Self.extForLanguage(lang)
                                    let fname = "snippet_\(Int(Date().timeIntervalSince1970) % 10000).\(ext)"
                                    onSaveCodeToWorkspace(fname, body)
                                }
                            )
                        }
                    }
                }

                // Per-turn Telemetry Badge (with RAM!) + ChatGPT Action Row
                if !message.isStreaming {
                    if let badge = message.telemetry {
                        Text(badge.summary)
                            .font(.system(size: 11, weight: .medium, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }

                    HStack(spacing: 16) {
                        Button {
                            UIPasteboard.general.string = message.text
                            UIImpactFeedbackGenerator(style: .light).impactOccurred()
                            onToast("Copied response")
                        } label: {
                            Image(systemName: "doc.on.doc")
                                .font(.system(size: 13.5))
                        }

                        Button(action: onSpeak) {
                            Image(systemName: isSpeaking ? "speaker.wave.3.fill" : "speaker.wave.2")
                                .font(.system(size: 13.5))
                        }

                        if isLastAssistant {
                            Button(action: onRegenerate) {
                                Image(systemName: "arrow.clockwise")
                                    .font(.system(size: 13.5))
                            }
                        }

                        ShareLink(item: message.text) {
                            Image(systemName: "square.and.arrow.up")
                                .font(.system(size: 13.5))
                        }
                    }
                    .foregroundStyle(.secondary)
                    .padding(.top, 2)
                }
            }
            Spacer(minLength: 8)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 6)
    }

    // MARK: - Rich Segment & Markdown/LaTeX Parser
    enum Segment {
        case markdownBlocks([MarkdownBlock])
        case mathBlock(rendered: String, raw: String)
        case code(lang: String, body: String)
    }

    enum MarkdownBlock {
        case heading(level: Int, text: String)
        case bullet(text: String)
        case numbered(num: String, text: String)
        case quote(text: String)
        case divider
        case paragraph(text: String)
    }

    static func parseSegments(_ raw: String) -> [Segment] {
        var out: [Segment] = []
        let fenceParts = raw.components(separatedBy: "```")
        for (idx, part) in fenceParts.enumerated() {
            if idx % 2 == 1 {
                var lines = part.components(separatedBy: "\n")
                let firstLine = lines.first?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                let lang: String
                if firstLine.count <= 18 && !firstLine.contains(" ") {
                    lang = firstLine
                    lines.removeFirst()
                } else {
                    lang = ""
                }
                let codeBody = lines.joined(separator: "\n").trimmingCharacters(in: CharacterSet(charactersIn: "\n"))
                out.append(.code(lang: lang, body: codeBody))
            } else if !part.isEmpty {
                out.append(contentsOf: parseProseAndMath(part))
            }
        }
        return out
    }

    /// Splits display LaTeX blocks (`\[ ... \]` and `$$ ... $$`) out of prose BEFORE Markdown parsing so `\[` is never eaten as `[`!
    private static func parseProseAndMath(_ text: String) -> [Segment] {
        let pattern = #"\\\[([\s\S]*?)\\\]|\$\$([\s\S]*?)\$\$"#
        guard let rx = try? NSRegularExpression(pattern: pattern) else {
            let blocks = parseMarkdownBlocks(text)
            return blocks.isEmpty ? [] : [.markdownBlocks(blocks)]
        }

        let ns = text as NSString
        let matches = rx.matches(in: text, range: NSRange(location: 0, length: ns.length))
        if matches.isEmpty {
            let blocks = parseMarkdownBlocks(text)
            return blocks.isEmpty ? [] : [.markdownBlocks(blocks)]
        }

        var segs: [Segment] = []
        var cursor = 0
        for m in matches {
            if m.range.location > cursor {
                let pre = ns.substring(with: NSRange(location: cursor, length: m.range.location - cursor))
                let blocks = parseMarkdownBlocks(pre)
                if !blocks.isEmpty { segs.append(.markdownBlocks(blocks)) }
            }
            let r1 = m.range(at: 1)
            let r2 = m.range(at: 2)
            let rawMath = r1.location != NSNotFound ? ns.substring(with: r1) : (r2.location != NSNotFound ? ns.substring(with: r2) : "")
            let cleanRendered = LaTeXMathFormatter.format(rawMath)
            if !cleanRendered.isEmpty {
                segs.append(.mathBlock(rendered: cleanRendered, raw: rawMath.trimmingCharacters(in: .whitespacesAndNewlines)))
            }
            cursor = m.range.location + m.range.length
        }
        if cursor < ns.length {
            let tail = ns.substring(from: cursor)
            let blocks = parseMarkdownBlocks(tail)
            if !blocks.isEmpty { segs.append(.markdownBlocks(blocks)) }
        }
        return segs
    }

    private static func parseMarkdownBlocks(_ raw: String) -> [MarkdownBlock] {
        let normalized = raw.replacingOccurrences(of: "\r\n", with: "\n")
        let lines = normalized.components(separatedBy: "\n")
        var blocks: [MarkdownBlock] = []
        var paraBuf: [String] = []

        func flushPara() {
            guard !paraBuf.isEmpty else { return }
            let joined = paraBuf.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
            if !joined.isEmpty {
                blocks.append(.paragraph(text: joined))
            }
            paraBuf.removeAll()
        }

        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty {
                flushPara()
                continue
            }
            // Standalone bracketed LaTeX line fallback if model emitted `[\n\sqrt{...}\n]` without backslashes on `[`
            if (trimmed == "[" || trimmed == "]") && normalized.contains("\\") {
                flushPara()
                continue
            }
            if trimmed == "---" || trimmed == "***" || trimmed == "___" {
                flushPara()
                blocks.append(.divider)
                continue
            }
            if trimmed.hasPrefix("### ") {
                flushPara()
                blocks.append(.heading(level: 3, text: String(trimmed.dropFirst(4))))
                continue
            }
            if trimmed.hasPrefix("## ") {
                flushPara()
                blocks.append(.heading(level: 2, text: String(trimmed.dropFirst(3))))
                continue
            }
            if trimmed.hasPrefix("# ") {
                flushPara()
                blocks.append(.heading(level: 1, text: String(trimmed.dropFirst(2))))
                continue
            }
            if trimmed.hasPrefix("> ") {
                flushPara()
                blocks.append(.quote(text: String(trimmed.dropFirst(2))))
                continue
            }
            if trimmed.hasPrefix("- ") || trimmed.hasPrefix("* ") || trimmed.hasPrefix("• ") {
                flushPara()
                let idx2 = trimmed.index(trimmed.startIndex, offsetBy: 2)
                blocks.append(.bullet(text: String(trimmed[idx2...])))
                continue
            }
            if let dotRange = trimmed.range(of: #"^\d{1,3}\.\s+"#, options: .regularExpression) {
                flushPara()
                let prefixNum = trimmed[..<dotRange.upperBound].trimmingCharacters(in: .whitespaces)
                let rest = String(trimmed[dotRange.upperBound...])
                blocks.append(.numbered(num: prefixNum, text: rest))
                continue
            }
            paraBuf.append(line)
        }
        flushPara()
        return blocks
    }

    /// Converts inline LaTeX `\(...\)`, non-currency `$...$`, and stray LaTeX math tokens (`\sqrt{2}`, `\approx`) before inline Markdown parsing.
    static func inlineMarkdown(_ text: String) -> AttributedString {
        let mathCleaned = LaTeXMathFormatter.replaceInlineMath(in: text)
        if let attr = try? AttributedString(markdown: mathCleaned, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)) {
            return attr
        }
        return AttributedString(mathCleaned)
    }

    static func extForLanguage(_ lang: String) -> String {
        switch lang.lowercased() {
        case "python", "py": return "py"
        case "swift": return "swift"
        case "javascript", "js": return "js"
        case "typescript", "ts": return "ts"
        case "bash", "sh", "shell": return "sh"
        case "json": return "json"
        default: return "txt"
        }
    }
}

/// Renders structured block-level Markdown (headings, hanging-indent bullet & numbered lists, blockquotes, dividers, paragraphs).
struct RichMarkdownBlocksView: View {
    let blocks: [MessageRowView.MarkdownBlock]

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            ForEach(Array(blocks.enumerated()), id: \.offset) { _, block in
                switch block {
                case .heading(let level, let txt):
                    Text(MessageRowView.inlineMarkdown(txt))
                        .font(level == 1 ? .title3.bold() : (level == 2 ? .headline.bold() : .subheadline.bold()))
                        .foregroundStyle(.primary)
                        .padding(.top, level <= 2 ? 4 : 2)
                case .bullet(let txt):
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text("•")
                            .font(.body.weight(.semibold))
                            .foregroundStyle(.secondary)
                        Text(MessageRowView.inlineMarkdown(txt))
                            .font(.body)
                            .lineSpacing(2.5)
                            .textSelection(.enabled)
                    }
                case .numbered(let num, let txt):
                    HStack(alignment: .firstTextBaseline, spacing: 7) {
                        Text(num)
                            .font(.system(.subheadline, design: .monospaced).weight(.semibold))
                            .foregroundStyle(.secondary)
                            .frame(minWidth: 22, alignment: .trailing)
                        Text(MessageRowView.inlineMarkdown(txt))
                            .font(.body)
                            .lineSpacing(2.5)
                            .textSelection(.enabled)
                    }
                case .quote(let txt):
                    HStack(spacing: 10) {
                        Capsule()
                            .fill(Color.secondary.opacity(0.45))
                            .frame(width: 3)
                        Text(MessageRowView.inlineMarkdown(txt))
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                            .textSelection(.enabled)
                    }
                    .padding(.vertical, 2)
                case .divider:
                    Divider().padding(.vertical, 4)
                case .paragraph(let txt):
                    Text(MessageRowView.inlineMarkdown(txt))
                        .font(.body)
                        .lineSpacing(3)
                        .textSelection(.enabled)
                }
            }
        }
    }
}

/// Centered ChatGPT-style Display Math Equation Card (`\[ ... \]` / `$$ ... $$`).
struct MathEquationCardView: View {
    let rendered: String
    let rawLatex: String
    let onToast: (String) -> Void

    var body: some View {
        HStack {
            Spacer(minLength: 8)
            Text(rendered)
                .font(.system(size: 18, weight: .medium, design: .serif))
                .foregroundStyle(.primary)
                .multilineTextAlignment(.center)
                .textSelection(.enabled)
                .padding(.horizontal, 16)
                .padding(.vertical, 11)
            Spacer(minLength: 8)
        }
        .background(Color(.secondarySystemBackground).opacity(0.8))
        .clipShape(RoundedRectangle(cornerRadius: 13, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 13, style: .continuous)
                .stroke(Color.primary.opacity(0.08), lineWidth: 1)
        )
        .contextMenu {
            Button {
                UIPasteboard.general.string = rendered
                onToast("Copied equation")
            } label: {
                Label("Copy Equation", systemImage: "doc.on.doc")
            }
            Button {
                UIPasteboard.general.string = rawLatex
                onToast("Copied LaTeX source")
            } label: {
                Label("Copy LaTeX", systemImage: "function")
            }
        }
    }
}

/// Native Swift LaTeX-to-Unicode Math Formatter (handles `\sqrt`, `\frac`, `^{...}`, `_{...}`, Greek symbols, relations & spacing).
enum LaTeXMathFormatter {
    private static let supMap: [Character: Character] = [
        "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹",
        "+": "⁺", "-": "⁻", "=": "⁼", "(": "⁽", ")": "⁾", "n": "ⁿ", "i": "ⁱ", "x": "ˣ", "y": "ʸ",
    ]
    private static let subMap: [Character: Character] = [
        "0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄", "5": "₅", "6": "₆", "7": "₇", "8": "₈", "9": "₉",
        "+": "₊", "-": "₋", "=": "₌", "(": "₍", ")": "₎",
        "a": "ₐ", "e": "ₑ", "h": "ₕ", "i": "ᵢ", "j": "ⱼ", "k": "ₖ", "l": "ₗ", "m": "ₘ", "n": "ₙ",
        "o": "ₒ", "p": "ₚ", "r": "ᵣ", "s": "ₛ", "t": "ₜ", "u": "ᵤ", "v": "ᵥ", "x": "ₓ",
    ]

    private static let symbolReplacements: [(String, String)] = [
        ("\\approx", " ≈ "), ("\\neq", " ≠ "), ("\\ne", " ≠ "), ("\\leq", " ≤ "), ("\\le", " ≤ "),
        ("\\geq", " ≥ "), ("\\ge", " ≥ "), ("\\equiv", " ≡ "), ("\\sim", " ∼ "), ("\\propto", " ∝ "),
        ("\\times", " × "), ("\\cdot", " · "), ("\\div", " ÷ "), ("\\pm", " ± "), ("\\mp", " ∓ "),
        ("\\infty", "∞"), ("\\partial", "∂"), ("\\nabla", "∇"), ("\\sum", "∑"), ("\\prod", "∏"), ("\\int", "∫"),
        ("\\rightarrow", " → "), ("\\to", " → "), ("\\Rightarrow", " ⇒ "), ("\\leftarrow", " ← "),
        ("\\leftrightarrow", " ↔ "), ("\\iff", " ⟺ "),
        ("\\in", " ∈ "), ("\\notin", " ∉ "), ("\\subset", " ⊂ "), ("\\subseteq", " ⊆ "),
        ("\\cup", " ∪ "), ("\\cap", " ∩ "), ("\\forall", "∀"), ("\\exists", "∃"),
        ("\\pi", "π"), ("\\alpha", "α"), ("\\beta", "β"), ("\\gamma", "γ"), ("\\delta", "δ"),
        ("\\varepsilon", "ε"), ("\\epsilon", "ε"), ("\\zeta", "ζ"), ("\\eta", "η"), ("\\theta", "θ"),
        ("\\lambda", "λ"), ("\\mu", "μ"), ("\\nu", "ν"), ("\\xi", "ξ"), ("\\rho", "ρ"),
        ("\\sigma", "σ"), ("\\tau", "τ"), ("\\varphi", "φ"), ("\\phi", "φ"), ("\\chi", "χ"),
        ("\\psi", "ψ"), ("\\omega", "ω"),
        ("\\Delta", "Δ"), ("\\Gamma", "Γ"), ("\\Lambda", "Λ"), ("\\Omega", "Ω"),
        ("\\Phi", "Φ"), ("\\Pi", "Π"), ("\\Sigma", "Σ"), ("\\Theta", "Θ"),
        ("\\tanh", "tanh"), ("\\sinh", "sinh"), ("\\cosh", "cosh"),
        ("\\sin", "sin"), ("\\cos", "cos"), ("\\tan", "tan"),
        ("\\ln", "ln"), ("\\log", "log"), ("\\exp", "exp"), ("\\lim", "lim"), ("\\max", "max"), ("\\min", "min"),
        ("\\left", ""), ("\\right", ""), ("\\,", " "), ("\\;", " "), ("\\:", " "), ("\\quad", "  "), ("\\qquad", "   "), ("\\!", ""),
    ]

    static func replaceInlineMath(in text: String) -> String {
        var s = text
        // 1. `\(...\)` inline LaTeX
        if let rxParen = try? NSRegularExpression(pattern: #"\\\(([\s\S]*?)\\\)"#) {
            let matches = rxParen.matches(in: s, range: NSRange(location: 0, length: (s as NSString).length)).reversed()
            for m in matches {
                let inner = (s as NSString).substring(with: m.range(at: 1))
                s = (s as NSString).replacingCharacters(in: m.range, with: format(inner))
            }
        }
        // 2. Non-currency `$...$` (skip `$152.91` prices; convert when expression contains `\`, `^`, `_`, `=`, or math letters)
        if let rxDollar = try? NSRegularExpression(pattern: #"(?<![\\$])\$([^\$\n]{1,120}?)\$(?!\d)"#) {
            let matches = rxDollar.matches(in: s, range: NSRange(location: 0, length: (s as NSString).length)).reversed()
            for m in matches {
                let inner = (s as NSString).substring(with: m.range(at: 1))
                let looksLikeCurrency = inner.range(of: #"^\s*\d"#, options: .regularExpression) != nil && !inner.contains("\\") && !inner.contains("^") && !inner.contains("=")
                if !looksLikeCurrency && (inner.contains("\\") || inner.contains("^") || inner.contains("_") || inner.contains("=") || inner.count <= 12) {
                    s = (s as NSString).replacingCharacters(in: m.range, with: format(inner))
                }
            }
        }
        // 3. Stray bare LaTeX math macros if emitted without delimiters (e.g. `\sqrt{2}\approx 1.414`)
        if s.contains("\\sqrt") || s.contains("\\frac") || s.contains("\\approx") || s.contains("\\times") || s.contains("\\pi") {
            s = formatCommandsOnly(s)
        }
        return s
    }

    static func format(_ raw: String) -> String {
        var s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        s = formatCommandsOnly(s)
        // Clean excess whitespace around relations while preserving clean equation spacing
        s = s.replacingOccurrences(of: #"\s*([≈≠≤≥=])\s*"#, with: " $1 ", options: .regularExpression)
        s = s.replacingOccurrences(of: #"[ \t]{2,}"#, with: " ", options: .regularExpression)
        s = s.replacingOccurrences(of: #"\s+([.,;)])"#, with: "$1", options: .regularExpression)
        return s.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func formatCommandsOnly(_ input: String) -> String {
        var s = input
        // Unwrap `\text{...}`, `\mathrm{...}`, `\mathbf{...}`, `\mathit{...}`
        if let rxTxt = try? NSRegularExpression(pattern: #"\\(?:text|mathrm|mathbf|mathit|operatorname)\{([^{}]*)\}"#) {
            for _ in 0..<3 {
                let ns = s as NSString
                let ms = rxTxt.matches(in: s, range: NSRange(location: 0, length: ns.length)).reversed()
                if ms.isEmpty { break }
                for m in ms {
                    s = (s as NSString).replacingCharacters(in: m.range, with: (s as NSString).substring(with: m.range(at: 1)))
                }
            }
        }
        // `\sqrt[n]{x}` and `\sqrt{x}`
        if let rxNth = try? NSRegularExpression(pattern: #"\\sqrt\[([^\]]+)\]\{([^{}]+)\}"#) {
            for _ in 0..<3 {
                let ns = s as NSString
                let ms = rxNth.matches(in: s, range: NSRange(location: 0, length: ns.length)).reversed()
                if ms.isEmpty { break }
                for m in ms {
                    let deg = toSuperscript((s as NSString).substring(with: m.range(at: 1)))
                    let body = format((s as NSString).substring(with: m.range(at: 2)))
                    let wrapped = body.count <= 3 ? "\(deg)√\(body)" : "\(deg)√(\(body))"
                    s = (s as NSString).replacingCharacters(in: m.range, with: wrapped)
                }
            }
        }
        if let rxSqrt = try? NSRegularExpression(pattern: #"\\sqrt\{([^{}]+)\}"#) {
            for _ in 0..<4 {
                let ns = s as NSString
                let ms = rxSqrt.matches(in: s, range: NSRange(location: 0, length: ns.length)).reversed()
                if ms.isEmpty { break }
                for m in ms {
                    let body = format((s as NSString).substring(with: m.range(at: 1)))
                    let simple = body.range(of: #"^[A-Za-z0-9π]+$"#, options: .regularExpression) != nil
                    let rep = simple ? "√\(body)" : "√(\(body))"
                    s = (s as NSString).replacingCharacters(in: m.range, with: rep)
                }
            }
        }
        // `\frac{a}{b}`, `\dfrac{a}{b}`, `\tfrac{a}{b}`
        if let rxFrac = try? NSRegularExpression(pattern: #"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}"#) {
            for _ in 0..<4 {
                let ns = s as NSString
                let ms = rxFrac.matches(in: s, range: NSRange(location: 0, length: ns.length)).reversed()
                if ms.isEmpty { break }
                for m in ms {
                    let num = format((s as NSString).substring(with: m.range(at: 1)))
                    let den = format((s as NSString).substring(with: m.range(at: 2)))
                    let nWrap = num.contains(" ") || num.contains("+") || num.contains("-") ? "(\(num))" : num
                    let dWrap = den.contains(" ") || den.contains("+") || den.contains("-") ? "(\(den))" : den
                    s = (s as NSString).replacingCharacters(in: m.range, with: "\(nWrap)/\(dWrap)")
                }
            }
        }
        // Superscripts `^{...}` and `^x`
        if let rxSup = try? NSRegularExpression(pattern: #"\^\{([^{}]+)\}|\^([0-9a-zA-Z])"#) {
            let ms = rxSup.matches(in: s, range: NSRange(location: 0, length: (s as NSString).length)).reversed()
            for m in ms {
                let r1 = m.range(at: 1)
                let expStr = r1.location != NSNotFound ? (s as NSString).substring(with: r1) : (s as NSString).substring(with: m.range(at: 2))
                s = (s as NSString).replacingCharacters(in: m.range, with: toSuperscript(expStr))
            }
        }
        // Subscripts `_{...}` and `_x`
        if let rxSub = try? NSRegularExpression(pattern: #"_\{([^{}]+)\}|_([0-9a-zA-Z])"#) {
            let ms = rxSub.matches(in: s, range: NSRange(location: 0, length: (s as NSString).length)).reversed()
            for m in ms {
                let r1 = m.range(at: 1)
                let subStr = r1.location != NSNotFound ? (s as NSString).substring(with: r1) : (s as NSString).substring(with: m.range(at: 2))
                s = (s as NSString).replacingCharacters(in: m.range, with: toSubscript(subStr))
            }
        }
        // Sort longest LaTeX command names first so `\varepsilon` replaces before `\epsilon`, `\neq` before `\ne`, etc.
        for (cmd, uni) in symbolReplacements {
            s = s.replacingOccurrences(of: cmd + "(?![a-zA-Z])", with: uni, options: .regularExpression)
        }
        return s
    }

    private static func toSuperscript(_ str: String) -> String {
        var mapped = ""
        for ch in str {
            if let sup = supMap[ch] {
                mapped.append(sup)
            } else {
                return "^(\(str))"
            }
        }
        return mapped
    }

    private static func toSubscript(_ str: String) -> String {
        var mapped = ""
        for ch in str {
            if let sub = subMap[ch] {
                mapped.append(sub)
            } else {
                return "_(\(str))"
            }
        }
        return mapped
    }
}

/// Expandable `pi` Tool Call / MemGPT `<|grep|>` Pill Card.
struct ToolStepCardView: View {
    let step: ToolStepRecord
    @State private var isExpanded = false

    private var iconName: String {
        switch step.name {
        case "web_search": return "globe"
        case "web_fetch": return "safari"
        case "bash": return "terminal"
        case "read": return "doc.text.magnifyingglass"
        case "write", "edit": return "square.and.pencil"
        case "grep": return "waveform.path.ecg.rectangle"
        default: return "wrench.and.screwdriver"
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Button {
                withAnimation(.easeInOut(duration: 0.18)) {
                    isExpanded.toggle()
                }
            } label: {
                HStack(spacing: 8) {
                    if step.isRunning {
                        ProgressView()
                            .controlSize(.mini)
                    } else {
                        Image(systemName: iconName)
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(step.isError ? .red : .secondary)
                    }
                    Text(step.summaryTitle)
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.primary)
                        .lineLimit(1)

                    Spacer(minLength: 4)

                    if !step.isRunning && step.durationMs > 0 {
                        Text("\(step.durationMs)ms")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    Image(systemName: isExpanded ? "chevron.up" : "chevron.down")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(.tertiary)
                }
                .padding(.horizontal, 11)
                .padding(.vertical, 7)
                .background(Color(.secondarySystemBackground))
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            }
            .buttonStyle(.plain)

            if isExpanded {
                VStack(alignment: .leading, spacing: 6) {
                    Text("ARGS: \(step.argumentsJSON)")
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(.secondary)
                    if !step.output.isEmpty {
                        Divider()
                        Text(String(step.output.prefix(900)))
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(.primary)
                            .textSelection(.enabled)
                    }
                }
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color(.tertiarySystemBackground))
                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(Color.primary.opacity(0.08), lineWidth: 1)
                )
            }
        }
    }
}

/// ChatGPT-style Fenced Code Card with language header, Copy button, and Save-to-Workspace button.
struct CodeBlockCardView: View {
    let language: String
    let code: String
    let onCopy: () -> Void
    let onSave: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(language)
                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                    .foregroundStyle(.secondary)
                Spacer()
                Button(action: onSave) {
                    Label("Save", systemImage: "folder.badge.plus")
                        .font(.caption)
                }
                .foregroundStyle(.secondary)
                .padding(.trailing, 10)

                Button(action: onCopy) {
                    Label("Copy", systemImage: "doc.on.doc")
                        .font(.caption.weight(.medium))
                }
                .foregroundStyle(.primary)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(Color(.tertiarySystemFill))

            ScrollView(.horizontal, showsIndicators: false) {
                Text(code)
                    .font(.system(size: 13, design: .monospaced))
                    .foregroundStyle(.primary)
                    .textSelection(.enabled)
                    .padding(12)
            }
        }
        .background(Color(.secondarySystemBackground))
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .stroke(Color.primary.opacity(0.08), lineWidth: 1)
        )
    }
}
