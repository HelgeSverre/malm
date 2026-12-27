import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct ChatView: View {
    @Bindable var store: MalmStore
    @AppStorage("malm.reasoningEffort") private var reasoningEffortRaw = ReasoningEffort.off.rawValue
    @AppStorage("malm.systemPrompt") private var systemPrompt = ""
    @AppStorage("malm.showMetricsAlways") private var showMetricsAlways = false

    @State private var draft = ""
    @State private var pendingImages: [AttachedImage] = []
    @State private var showSystemPromptBar = false
    @State private var isDropTargeted = false
    @State private var keyMonitor: Any?

    private var reasoningEffort: ReasoningEffort {
        ReasoningEffort(rawValue: reasoningEffortRaw) ?? .off
    }

    private var canSend: Bool {
        !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !pendingImages.isEmpty
    }

    var body: some View {
        VStack(spacing: 0) {
            toolbar
            if showSystemPromptBar {
                Divider()
                systemPromptEditor
            }
            Divider()
            messageList
            if let err = store.lastError {
                Text(err)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 6)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(.red.opacity(0.08))
            }
            Divider()
            composerArea
        }
        .frame(minWidth: 660, minHeight: 500)
        .overlay {
            if isDropTargeted {
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 2, dash: [7, 5]))
                    .background(Color.accentColor.opacity(0.06), in: RoundedRectangle(cornerRadius: 12))
                    .overlay {
                        Label("Drop images to attach", systemImage: "photo.badge.plus")
                            .font(.headline)
                            .padding(.horizontal, 14)
                            .padding(.vertical, 8)
                            .background(.regularMaterial, in: Capsule())
                    }
                    .padding(8)
                    .allowsHitTesting(false)
            }
        }
        .onDrop(of: [.fileURL, .image], isTargeted: $isDropTargeted) { providers in
            handleDrop(providers: providers)
        }
        .onAppear {
            store.setChatVisible(true)
            installPasteMonitor()
        }
        .onDisappear {
            store.setChatVisible(false)
            removePasteMonitor()
        }
    }

    // MARK: - Top Toolbar

    private var toolbar: some View {
        HStack(spacing: 10) {
            Circle()
                .fill(store.isConnected ? (store.isGenerating ? Color.orange : Color.green) : Color.gray)
                .frame(width: 8, height: 8)
            Text(store.stats?.model ?? "qwen4-35b-a3b")
                .font(.subheadline.weight(.semibold))
            if let s = store.stats, store.isConnected {
                Text("· \(s.gpuName)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            } else {
                Text("· engine offline")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Spacer()

            // Reasoning Effort segmented pill
            HStack(spacing: 5) {
                Image(systemName: "brain")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Picker("Thinking", selection: $reasoningEffortRaw) {
                    ForEach(ReasoningEffort.allCases) { effort in
                        Text(effort.label).tag(effort.rawValue)
                    }
                }
                .labelsHidden()
                .pickerStyle(.segmented)
                .controlSize(.small)
                .frame(width: 204)
                .help("Qwen4 reasoning effort")
            }

            // Collapsible system prompt toggle
            Button {
                withAnimation(.easeOut(duration: 0.15)) {
                    showSystemPromptBar.toggle()
                }
            } label: {
                ZStack(alignment: .topTrailing) {
                    Image(systemName: "text.alignleft")
                        .font(.system(size: 12))
                    if !systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        Circle()
                            .fill(Color.accentColor)
                            .frame(width: 5, height: 5)
                            .offset(x: 2, y: -2)
                    }
                }
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .tint(showSystemPromptBar ? .accentColor : nil)
            .help("System prompt")

            // Quiet Metrics visibility toggle (hover-only vs always muted)
            Button {
                showMetricsAlways.toggle()
            } label: {
                Image(systemName: "gauge.with.dots.needle.33percent")
                    .font(.system(size: 12))
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .tint(showMetricsAlways ? .accentColor : nil)
            .help(showMetricsAlways ? "Showing per-message metrics always (click for hover-only)" : "Show per-message metrics always")

            if !store.isConnected {
                Button("Start Engine") {
                    store.toggleDaemon()
                }
                .controlSize(.small)
            }

            Button("Clear") {
                store.clearChat()
            }
            .controlSize(.small)
            .disabled(store.messages.isEmpty)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
    }

    private var systemPromptEditor: some View {
        HStack(spacing: 8) {
            Text("System")
                .font(.caption.weight(.medium))
                .foregroundStyle(.secondary)
            TextField("Optional system instructions sent with each request…", text: $systemPrompt)
                .textFieldStyle(.plain)
                .font(.callout)
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
                .background(MalmTheme.soft, in: RoundedRectangle(cornerRadius: MalmTheme.radiusChip))
            if !systemPrompt.isEmpty {
                Button {
                    systemPrompt = ""
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
                .help("Clear system prompt")
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(MalmTheme.ground.opacity(0.6))
    }

    // MARK: - Message List

    private var messageList: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 16) {
                    if store.messages.isEmpty {
                        emptyState
                    } else {
                        ForEach(Array(store.messages.enumerated()), id: \.element.id) { idx, msg in
                            let isLast = idx == store.messages.count - 1
                            MessageRowView(
                                message: msg,
                                isStreaming: isLast && store.isGenerating && msg.role == "assistant",
                                showMetricsAlways: showMetricsAlways
                            )
                            .id(msg.id)
                        }
                    }
                    Color.clear.frame(height: 1).id("bottom-anchor")
                }
                .padding(16)
            }
            .onChange(of: store.messages.last?.content) { _, _ in
                proxy.scrollTo("bottom-anchor", anchor: .bottom)
            }
            .onChange(of: store.messages.last?.reasoning) { _, _ in
                proxy.scrollTo("bottom-anchor", anchor: .bottom)
            }
            .onChange(of: store.messages.count) { _, _ in
                proxy.scrollTo("bottom-anchor", anchor: .bottom)
            }
        }
    }

    private var emptyState: some View {
        VStack(spacing: 8) {
            Image(systemName: "flame")
                .font(.system(size: 30))
                .foregroundStyle(.secondary)
            Text("Malm — Qwen4-35B-A3B on M2 Max")
                .font(.headline)
            Text("Streaming directly over http://127.0.0.1:7420/v1")
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)
            Text("Drop or paste (⌘V) images · Adjust Thinking effort in the toolbar")
                .font(.caption2)
                .foregroundStyle(.tertiary)
                .padding(.top, 2)
        }
        .frame(maxWidth: .infinity)
        .padding(.top, 96)
    }

    // MARK: - Composer & Attachments

    private var composerArea: some View {
        VStack(alignment: .leading, spacing: 8) {
            if !pendingImages.isEmpty {
                attachmentStrip
            }

            HStack(alignment: .bottom, spacing: 8) {
                Button {
                    pickImages()
                } label: {
                    Image(systemName: "paperclip")
                        .font(.system(size: 15, weight: .medium))
                        .foregroundStyle(.secondary)
                        .frame(width: 28, height: 28)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help("Attach image (or drag & drop / ⌘V paste)")

                TextField("Message Qwen4-35B-A3B…", text: $draft, axis: .vertical)
                    .textFieldStyle(.plain)
                    .lineLimit(1...6)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 8)
                    .background(MalmTheme.soft, in: RoundedRectangle(cornerRadius: MalmTheme.radiusCard))
                    .overlay(
                        RoundedRectangle(cornerRadius: MalmTheme.radiusCard)
                            .strokeBorder(MalmTheme.border, lineWidth: 1)
                    )
                    .onSubmit {
                        submit()
                    }

                if store.isGenerating {
                    Button {
                        store.cancelGeneration()
                    } label: {
                        Image(systemName: "stop.circle.fill")
                            .font(.title2)
                    }
                    .buttonStyle(.plain)
                    .foregroundStyle(.red)
                    .help("Stop generating")
                } else {
                    Button {
                        submit()
                    } label: {
                        Image(systemName: "arrow.up.circle.fill")
                            .font(.title2)
                    }
                    .buttonStyle(.plain)
                    .foregroundStyle(canSend ? Color.accentColor : .secondary)
                    .disabled(!canSend)
                    .help("Send message")
                }
            }
        }
        .padding(12)
    }

    private var attachmentStrip: some View {
        VStack(alignment: .leading, spacing: 6) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(pendingImages) { img in
                        ZStack(alignment: .topTrailing) {
                            if let nsImg = NSImage(data: img.data) {
                                Image(nsImage: nsImg)
                                    .resizable()
                                    .aspectRatio(contentMode: .fill)
                                    .frame(width: 54, height: 54)
                                    .clipShape(RoundedRectangle(cornerRadius: 7))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 7)
                                            .strokeBorder(MalmTheme.borderStrong, lineWidth: 1)
                                    )
                            }
                            Button {
                                pendingImages.removeAll { $0.id == img.id }
                            } label: {
                                Image(systemName: "xmark.circle.fill")
                                    .font(.system(size: 14))
                                    .foregroundStyle(.white, Color.black.opacity(0.75))
                            }
                            .buttonStyle(.plain)
                            .offset(x: 4, y: -4)
                            .help("Remove \(img.filename)")
                        }
                        .padding(.top, 4)
                        .padding(.trailing, 4)
                    }
                }
            }

            if store.stats?.visionReady == false {
                HStack(spacing: 5) {
                    Image(systemName: "info.circle")
                        .font(.caption2)
                    Text("Vision encoder (mmproj) not yet wired — images are sent in the request payload and ready once M6 vision lands.")
                        .font(.caption2)
                }
                .foregroundStyle(.secondary)
            }
        }
    }

    private func submit() {
        guard canSend, !store.isGenerating else { return }
        let text = draft
        let imgs = pendingImages
        draft = ""
        pendingImages = []
        store.send(
            prompt: text,
            images: imgs,
            reasoningEffort: reasoningEffort,
            systemPrompt: systemPrompt
        )
    }

    // MARK: - Image Picking, Drag & Drop, and Clipboard Paste

    private func pickImages() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.allowedContentTypes = [.png, .jpeg, .webP, .heic, .tiff, .gif, .image]
        panel.prompt = "Attach"
        if panel.runModal() == .OK {
            for url in panel.urls {
                if let attached = AttachedImage.from(url: url) {
                    pendingImages.append(attached)
                }
            }
        }
    }

    private func handleDrop(providers: [NSItemProvider]) -> Bool {
        var accepted = false
        for provider in providers {
            if provider.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
                accepted = true
                provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                    let url: URL?
                    if let data = item as? Data {
                        url = URL(dataRepresentation: data, relativeTo: nil)
                    } else {
                        url = item as? URL
                    }
                    guard let url, let attached = AttachedImage.from(url: url) else { return }
                    Task { @MainActor in
                        pendingImages.append(attached)
                    }
                }
            } else if provider.hasItemConformingToTypeIdentifier(UTType.image.identifier) {
                accepted = true
                provider.loadDataRepresentation(forTypeIdentifier: UTType.image.identifier) { data, _ in
                    guard let data, let nsImg = NSImage(data: data),
                          let attached = AttachedImage.from(nsImage: nsImg, filename: "dropped-image.png")
                    else { return }
                    Task { @MainActor in
                        pendingImages.append(attached)
                    }
                }
            }
        }
        return accepted
    }

    private func installPasteMonitor() {
        removePasteMonitor()
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
            let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
            guard flags == .command, event.charactersIgnoringModifiers?.lowercased() == "v" else {
                return event
            }
            if attachImageFromPasteboard() {
                return nil
            }
            return event
        }
    }

    private func removePasteMonitor() {
        if let monitor = keyMonitor {
            NSEvent.removeMonitor(monitor)
            keyMonitor = nil
        }
    }

    private func attachImageFromPasteboard() -> Bool {
        let pb = NSPasteboard.general
        // If the pasteboard has an image file URL (e.g., copied from Finder), attach it
        if let urls = pb.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL] {
            let attached = urls.compactMap { AttachedImage.from(url: $0) }
            if !attached.isEmpty {
                pendingImages.append(contentsOf: attached)
                return true
            }
        }
        // If the pasteboard contains image data (e.g., screenshot / Copy Image) without plain text, attach it
        let hasPlainText = pb.string(forType: .string)?.isEmpty == false
        if !hasPlainText, let nsImg = NSImage(pasteboard: pb),
           let attached = AttachedImage.from(nsImage: nsImg, filename: "pasted-image.png")
        {
            pendingImages.append(attached)
            return true
        }
        return false
    }
}

// MARK: - Message Row

private struct MessageRowView: View {
    let message: ChatMessageItem
    let isStreaming: Bool
    let showMetricsAlways: Bool

    @State private var isHovering = false
    @State private var copiedMessage = false

    private var isUser: Bool { message.role == "user" }

    var body: some View {
        if isUser {
            userRow
        } else {
            assistantRow
        }
    }

    private var userRow: some View {
        VStack(alignment: .trailing, spacing: 6) {
            Text("You")
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.secondary)

            VStack(alignment: .trailing, spacing: 8) {
                if !message.images.isEmpty {
                    HStack(spacing: 8) {
                        ForEach(message.images) { img in
                            if let nsImg = NSImage(data: img.data) {
                                Image(nsImage: nsImg)
                                    .resizable()
                                    .aspectRatio(contentMode: .fill)
                                    .frame(maxWidth: 180, maxHeight: 140)
                                    .clipShape(RoundedRectangle(cornerRadius: 8))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 8)
                                            .strokeBorder(MalmTheme.borderStrong, lineWidth: 1)
                                    )
                            }
                        }
                    }
                }
                if !message.content.isEmpty {
                    Text(message.content)
                        .font(MalmTheme.sans(13.5))
                        .lineSpacing(3)
                        .textSelection(.enabled)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                        .background(
                            Color.accentColor.opacity(0.16),
                            in: RoundedRectangle(cornerRadius: MalmTheme.radiusCard, style: .continuous)
                        )
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .trailing)
    }

    private var assistantRow: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Malm")
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.secondary)

            if message.isThinking || !message.reasoning.isEmpty {
                ThinkingDisclosureCard(
                    reasoning: message.reasoning,
                    isThinking: message.isThinking,
                    thinkingSeconds: message.thinkingSeconds
                )
            }

            if !message.content.isEmpty {
                MarkdownMessageView(text: message.content, streaming: isStreaming && !message.isThinking)
            } else if !message.isThinking && isStreaming {
                HStack(spacing: 6) {
                    ThinkingSpinner()
                    Text("Generating…")
                        .font(MalmTheme.sans(12.5))
                        .foregroundStyle(MalmTheme.muted)
                }
            }

            // Muted hover-or-toggle per-message stats + Copy button
            HStack(spacing: 10) {
                if let statsLine = formattedStats {
                    Text(statsLine)
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(MalmTheme.muted)
                }
                if isHovering && !message.content.isEmpty && !isStreaming {
                    Button {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(message.content, forType: .string)
                        copiedMessage = true
                        Task {
                            try? await Task.sleep(for: .seconds(1.5))
                            copiedMessage = false
                        }
                    } label: {
                        Label(copiedMessage ? "Copied" : "Copy", systemImage: copiedMessage ? "checkmark" : "doc.on.doc")
                            .font(.caption2)
                            .foregroundStyle(copiedMessage ? .green : MalmTheme.muted)
                    }
                    .buttonStyle(.plain)
                }
                Spacer(minLength: 0)
            }
            .frame(minHeight: 15)
            .opacity((isHovering || showMetricsAlways) && !isStreaming ? 1 : 0)
            .animation(.easeOut(duration: 0.14), value: isHovering)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: MalmTheme.radiusCard, style: .continuous)
                .fill(isHovering ? MalmTheme.soft.opacity(0.55) : Color.clear)
        )
        .onHover { isHovering = $0 }
    }

    private var formattedStats: String? {
        guard let tps = message.tokPerSec, let count = message.tokenCount else { return nil }
        var parts: [String] = [String(format: "%.1f t/s", tps)]
        if let ttft = message.ttftMs {
            parts.append(String(format: "TTFT %.0f ms", ttft))
        }
        parts.append("\(count) tok")
        return parts.joined(separator: " · ")
    }
}

// MARK: - Collapsible Chain-of-Thought Card

private struct ThinkingDisclosureCard: View {
    let reasoning: String
    let isThinking: Bool
    let thinkingSeconds: Double?

    @State private var isExpanded = false
    @State private var userToggled = false
    @State private var isHovering = false

    private var headerTitle: String {
        if isThinking {
            if let s = thinkingSeconds {
                return String(format: "Thinking… (%.1fs)", s)
            }
            return "Thinking…"
        }
        if let s = thinkingSeconds {
            return String(format: "Thought for %.1fs", s)
        }
        return "Thought"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button {
                userToggled = true
                withAnimation(.easeOut(duration: 0.15)) {
                    isExpanded.toggle()
                }
            } label: {
                HStack(spacing: 7) {
                    if isThinking {
                        ThinkingSpinner()
                    } else {
                        Image(systemName: "sparkles")
                            .font(.system(size: 10.5))
                            .foregroundStyle(MalmTheme.muted)
                    }
                    Text(headerTitle)
                        .font(MalmTheme.sans(12, .medium).monospacedDigit())
                        .foregroundStyle(MalmTheme.text2)
                    Spacer(minLength: 8)
                    Image(systemName: "chevron.right")
                        .font(.system(size: 9.5, weight: .semibold))
                        .foregroundStyle(MalmTheme.muted)
                        .rotationEffect(.degrees(isExpanded ? 90 : 0))
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(isHovering ? MalmTheme.raised : MalmTheme.soft)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .onHover { isHovering = $0 }

            if isExpanded && !reasoning.isEmpty {
                Rectangle().fill(MalmTheme.border).frame(height: 1)
                Text(reasoning.trimmingCharacters(in: .whitespacesAndNewlines))
                    .font(MalmTheme.sans(12.5))
                    .foregroundStyle(MalmTheme.text2)
                    .lineSpacing(3)
                    .textSelection(.enabled)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 9)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(MalmTheme.ground.opacity(0.65))
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: MalmTheme.radiusRow, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: MalmTheme.radiusRow, style: .continuous)
                .strokeBorder(MalmTheme.border, lineWidth: 1)
        )
        .onChange(of: isThinking) { _, active in
            if !active && !userToggled {
                withAnimation(.easeOut(duration: 0.15)) {
                    isExpanded = false
                }
            }
        }
    }
}

private struct ThinkingSpinner: View {
    @State private var spinning = false

    var body: some View {
        Circle()
            .trim(from: 0, to: 0.7)
            .stroke(Color.accentColor, style: StrokeStyle(lineWidth: 1.8, lineCap: .round))
            .frame(width: 10, height: 10)
            .rotationEffect(.degrees(spinning ? 360 : 0))
            .onAppear {
                withAnimation(.linear(duration: 0.9).repeatForever(autoreverses: false)) {
                    spinning = true
                }
            }
    }
}
