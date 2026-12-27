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
    @FocusState private var composerFocused: Bool

    private var reasoningEffort: ReasoningEffort {
        ReasoningEffort(rawValue: reasoningEffortRaw) ?? .off
    }

    private var canSend: Bool {
        !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !pendingImages.isEmpty
    }

    private var hasSystemPrompt: Bool {
        !systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var body: some View {
        VStack(spacing: 0) {
            headerBar
            Rectangle().fill(MalmTheme.border).frame(height: 1)

            if showSystemPromptBar {
                systemPromptEditor
                Rectangle().fill(MalmTheme.border).frame(height: 1)
            }

            messageList

            if let err = store.lastError {
                errorBanner(err)
            }

            composerSection
        }
        .background(MalmTheme.surface)
        .ignoresSafeArea(.container, edges: .top)
        .frame(minWidth: 680, minHeight: 500)
        .overlay {
            if isDropTargeted {
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 2, dash: [7, 5]))
                    .background(Color.accentColor.opacity(0.06), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                    .overlay {
                        Label("Drop images to attach", systemImage: "photo.badge.plus")
                            .font(MalmTheme.sans(13.5, .semibold))
                            .foregroundStyle(MalmTheme.text)
                            .padding(.horizontal, 14)
                            .padding(.vertical, 8)
                            .background(.regularMaterial, in: Capsule())
                            .overlay(Capsule().strokeBorder(MalmTheme.borderStrong, lineWidth: 1))
                    }
                    .padding(10)
                    .allowsHitTesting(false)
            }
        }
        .onDrop(of: [.fileURL, .image], isTargeted: $isDropTargeted) { providers in
            handleDrop(providers: providers)
        }
        .onAppear {
            store.setChatVisible(true)
            installPasteMonitor()
            composerFocused = true
        }
        .onDisappear {
            store.setChatVisible(false)
            removePasteMonitor()
        }
    }

    // MARK: - Unified Header Bar

    private var headerBar: some View {
        HStack(spacing: 10) {
            HStack(spacing: 8) {
                Circle()
                    .fill(statusDotColor)
                    .frame(width: 7, height: 7)

                Text(store.stats?.model ?? "qwen4-35b-a3b")
                    .font(MalmTheme.sans(13, .semibold))
                    .foregroundStyle(MalmTheme.text)
                    .lineLimit(1)

                if let s = store.stats, store.isConnected {
                    Text(shortGPUName(s.gpuName))
                        .font(MalmTheme.mono(10.5))
                        .foregroundStyle(MalmTheme.muted)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(MalmTheme.soft, in: RoundedRectangle(cornerRadius: 4, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 4, style: .continuous)
                                .strokeBorder(MalmTheme.border, lineWidth: 1)
                        )
                } else {
                    Text("offline")
                        .font(MalmTheme.mono(10.5))
                        .foregroundStyle(MalmTheme.muted)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(MalmTheme.soft, in: RoundedRectangle(cornerRadius: 4, style: .continuous))
                }

                if store.isGenerating, let tps = store.stats?.decodeTokS, tps > 0 {
                    Text(String(format: "%.1f t/s", tps))
                        .font(MalmTheme.mono(10.5, .medium))
                        .foregroundStyle(MalmTheme.text2)
                }
            }

            Spacer(minLength: 12)

            HStack(spacing: 5) {
                if !store.isConnected {
                    HeaderButton(
                        title: "Start Engine",
                        isActive: false
                    ) {
                        store.toggleDaemon()
                    }
                }

                HeaderButton(
                    title: "System",
                    isActive: showSystemPromptBar,
                    showIndicatorDot: hasSystemPrompt
                ) {
                    withAnimation(.easeOut(duration: 0.15)) {
                        showSystemPromptBar.toggle()
                    }
                }

                HeaderButton(
                    title: "Metrics",
                    isActive: showMetricsAlways
                ) {
                    showMetricsAlways.toggle()
                }

                HeaderButton(
                    title: "Clear",
                    isActive: false,
                    disabled: store.messages.isEmpty
                ) {
                    store.clearChat()
                    composerFocused = true
                }
                .keyboardShortcut("k", modifiers: .command)
            }
        }
        .padding(.leading, 78)
        .padding(.trailing, 12)
        .frame(height: 38)
        .background(MalmTheme.surface)
    }

    private var statusDotColor: Color {
        if !store.isConnected { return MalmTheme.muted }
        if store.isGenerating { return MalmTheme.warn }
        return MalmTheme.online
    }

    private func shortGPUName(_ raw: String) -> String {
        raw.replacingOccurrences(of: "Apple ", with: "")
    }

    // MARK: - Multi-line System Prompt Drawer

    private var systemPromptEditor: some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack(spacing: 8) {
                Text("System Prompt")
                    .font(MalmTheme.sans(11.5, .semibold))
                    .foregroundStyle(MalmTheme.text2)

                Spacer()

                if !systemPrompt.isEmpty {
                    Button("Clear") {
                        systemPrompt = ""
                    }
                    .buttonStyle(.plain)
                    .font(MalmTheme.sans(11))
                    .foregroundStyle(MalmTheme.muted)
                }

                Button("Done") {
                    withAnimation(.easeOut(duration: 0.15)) {
                        showSystemPromptBar = false
                    }
                    composerFocused = true
                }
                .buttonStyle(.plain)
                .font(MalmTheme.sans(11, .medium))
                .foregroundStyle(MalmTheme.text)
            }

            ZStack(alignment: .topLeading) {
                TextEditor(text: $systemPrompt)
                    .font(MalmTheme.sans(12.5))
                    .foregroundStyle(MalmTheme.text)
                    .scrollContentBackground(.hidden)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 6)
                    .frame(minHeight: 74, maxHeight: 150)

                if systemPrompt.isEmpty {
                    Text("Optional system instructions sent with each request…")
                        .font(MalmTheme.sans(12.5))
                        .foregroundStyle(MalmTheme.muted)
                        .padding(.horizontal, 11)
                        .padding(.vertical, 8)
                        .allowsHitTesting(false)
                }
            }
            .background(MalmTheme.ground, in: RoundedRectangle(cornerRadius: MalmTheme.radiusRow, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: MalmTheme.radiusRow, style: .continuous)
                    .strokeBorder(MalmTheme.borderStrong, lineWidth: 1)
            )
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(MalmTheme.soft.opacity(0.7))
    }

    private func errorBanner(_ message: String) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.system(size: 11.5))
                .foregroundStyle(MalmTheme.err)
            Text(message)
                .font(MalmTheme.sans(12))
                .foregroundStyle(MalmTheme.text)
                .lineLimit(2)
            Spacer()
            Button("Dismiss") {
                store.lastError = nil
            }
            .buttonStyle(.plain)
            .font(MalmTheme.sans(11))
            .foregroundStyle(MalmTheme.muted)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(MalmTheme.removedBackground, in: RoundedRectangle(cornerRadius: MalmTheme.radiusRow, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: MalmTheme.radiusRow, style: .continuous)
                .strokeBorder(MalmTheme.err.opacity(0.35), lineWidth: 1)
        )
        .frame(maxWidth: MalmTheme.chatMaxWidth)
        .padding(.horizontal, 20)
        .padding(.bottom, 8)
    }

    // MARK: - Message List

    private var messageList: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 22) {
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
                    Color.clear.frame(height: 8).id("bottom-anchor")
                }
                .frame(maxWidth: MalmTheme.chatMaxWidth)
                .padding(.horizontal, 24)
                .padding(.top, 20)
                .padding(.bottom, 12)
                .frame(maxWidth: .infinity)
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
        VStack(spacing: 6) {
            Text(store.stats?.model ?? "qwen4-35b-a3b")
                .font(MalmTheme.mono(13, .medium))
                .foregroundStyle(MalmTheme.text2)
            Text(verbatim: "\(store.stats?.gpuName ?? "Apple M2 Max") · http://127.0.0.1:7420/v1")
                .font(MalmTheme.mono(11))
                .foregroundStyle(MalmTheme.muted)
        }
        .frame(maxWidth: .infinity)
        .padding(.top, 140)
    }

    // MARK: - Composer Card

    private var composerSection: some View {
        VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 0) {
                if !pendingImages.isEmpty {
                    attachmentStrip
                        .padding(.horizontal, 12)
                        .padding(.top, 10)
                        .padding(.bottom, 4)
                }

                TextField("Message…", text: $draft, axis: .vertical)
                    .textFieldStyle(.plain)
                    .font(MalmTheme.sans(13.5))
                    .foregroundStyle(MalmTheme.text)
                    .lineLimit(1...8)
                    .focused($composerFocused)
                    .padding(.horizontal, 14)
                    .padding(.top, 11)
                    .padding(.bottom, 7)
                    .onSubmit {
                        submit()
                    }

                HStack(spacing: 8) {
                    ComposerActionButton(title: "Attach", systemImage: "paperclip") {
                        pickImages()
                    }

                    ReasoningEffortControl(selection: $reasoningEffortRaw)

                    Spacer(minLength: 8)

                    if store.isGenerating {
                        Button {
                            store.cancelGeneration()
                        } label: {
                            HStack(spacing: 5) {
                                Image(systemName: "stop.fill")
                                    .font(.system(size: 9.5, weight: .bold))
                                Text("Stop")
                                    .font(MalmTheme.sans(11.5, .medium))
                            }
                            .foregroundStyle(.white)
                            .padding(.horizontal, 10)
                            .frame(height: 26)
                            .background(MalmTheme.err, in: RoundedRectangle(cornerRadius: MalmTheme.radiusChip, style: .continuous))
                        }
                        .buttonStyle(.plain)
                        .focusEffectDisabled()
                    } else {
                        Button {
                            submit()
                        } label: {
                            HStack(spacing: 4) {
                                Text("Send")
                                    .font(MalmTheme.sans(11.5, .medium))
                                Image(systemName: "arrow.up")
                                    .font(.system(size: 10.5, weight: .semibold))
                            }
                            .foregroundStyle(canSend ? MalmTheme.ground : MalmTheme.muted)
                            .padding(.horizontal, 10)
                            .frame(height: 26)
                            .background(
                                canSend ? MalmTheme.text : MalmTheme.raised,
                                in: RoundedRectangle(cornerRadius: MalmTheme.radiusChip, style: .continuous)
                            )
                        }
                        .buttonStyle(.plain)
                        .focusEffectDisabled()
                        .disabled(!canSend)
                    }
                }
                .padding(.horizontal, 10)
                .padding(.bottom, 9)
                .padding(.top, 2)
            }
            .background(
                RoundedRectangle(cornerRadius: MalmTheme.radiusComposer, style: .continuous)
                    .fill(MalmTheme.soft)
            )
            .overlay(
                RoundedRectangle(cornerRadius: MalmTheme.radiusComposer, style: .continuous)
                    .strokeBorder(
                        composerFocused ? MalmTheme.text2.opacity(0.45) : MalmTheme.borderStrong,
                        lineWidth: 1
                    )
            )
            .animation(.easeOut(duration: 0.14), value: composerFocused)
            .frame(maxWidth: MalmTheme.chatMaxWidth)
        }
        .frame(maxWidth: .infinity)
        .padding(.horizontal, 20)
        .padding(.top, 4)
        .padding(.bottom, 16)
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
                                    .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 8, style: .continuous)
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
                .foregroundStyle(MalmTheme.muted)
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
        if let urls = pb.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL] {
            let attached = urls.compactMap { AttachedImage.from(url: $0) }
            if !attached.isEmpty {
                pendingImages.append(contentsOf: attached)
                return true
            }
        }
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

// MARK: - Header & Composer Controls

private struct HeaderButton: View {
    let title: String
    let isActive: Bool
    var showIndicatorDot: Bool = false
    var disabled: Bool = false
    let action: () -> Void

    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 5) {
                if showIndicatorDot {
                    Circle()
                        .fill(MalmTheme.online)
                        .frame(width: 5, height: 5)
                }
                Text(title)
                    .font(MalmTheme.sans(11.5, isActive ? .semibold : .medium))
            }
            .foregroundStyle(isActive ? MalmTheme.text : (hovering ? MalmTheme.text : MalmTheme.text2))
            .padding(.horizontal, 9)
            .frame(height: 24)
            .background(
                RoundedRectangle(cornerRadius: MalmTheme.radiusChip, style: .continuous)
                    .fill(isActive ? MalmTheme.raised : (hovering ? MalmTheme.soft : Color.clear))
            )
            .overlay(
                RoundedRectangle(cornerRadius: MalmTheme.radiusChip, style: .continuous)
                    .strokeBorder(isActive ? MalmTheme.borderStrong : (hovering ? MalmTheme.border : Color.clear), lineWidth: 1)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .disabled(disabled)
        .opacity(disabled ? 0.38 : 1)
        .onHover { hovering = $0 }
    }
}

private struct ComposerActionButton: View {
    let title: String
    let systemImage: String
    let action: () -> Void

    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 5) {
                Image(systemName: systemImage)
                    .font(.system(size: 11.5, weight: .medium))
                Text(title)
                    .font(MalmTheme.sans(11.5, .medium))
            }
            .foregroundStyle(hovering ? MalmTheme.text : MalmTheme.text2)
            .padding(.horizontal, 9)
            .frame(height: 26)
            .background(
                RoundedRectangle(cornerRadius: MalmTheme.radiusChip, style: .continuous)
                    .fill(hovering ? MalmTheme.raised : MalmTheme.ground.opacity(0.65))
            )
            .overlay(
                RoundedRectangle(cornerRadius: MalmTheme.radiusChip, style: .continuous)
                    .strokeBorder(hovering ? MalmTheme.borderStrong : MalmTheme.border, lineWidth: 1)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .onHover { hovering = $0 }
    }
}

private struct ReasoningEffortControl: View {
    @Binding var selection: String

    private var current: ReasoningEffort {
        ReasoningEffort(rawValue: selection) ?? .off
    }

    var body: some View {
        HStack(spacing: 2) {
            Text("Thinking")
                .font(MalmTheme.sans(11, .medium))
                .foregroundStyle(MalmTheme.muted)
                .padding(.leading, 8)
                .padding(.trailing, 4)

            ForEach(ReasoningEffort.allCases) { effort in
                let active = effort == current
                Button {
                    withAnimation(.easeOut(duration: 0.12)) {
                        selection = effort.rawValue
                    }
                } label: {
                    Text(effort.label)
                        .font(MalmTheme.sans(11, active ? .semibold : .regular))
                        .foregroundStyle(active ? MalmTheme.text : MalmTheme.muted)
                        .padding(.horizontal, 7)
                        .frame(height: 20)
                        .background(
                            RoundedRectangle(cornerRadius: 4, style: .continuous)
                                .fill(active ? MalmTheme.raised : Color.clear)
                        )
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .focusEffectDisabled()
            }
        }
        .padding(.trailing, 3)
        .frame(height: 26)
        .background(
            RoundedRectangle(cornerRadius: MalmTheme.radiusChip, style: .continuous)
                .fill(MalmTheme.ground.opacity(0.65))
        )
        .overlay(
            RoundedRectangle(cornerRadius: MalmTheme.radiusChip, style: .continuous)
                .strokeBorder(MalmTheme.border, lineWidth: 1)
        )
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
        HStack {
            Spacer(minLength: 80)
            VStack(alignment: .trailing, spacing: 8) {
                if !message.images.isEmpty {
                    HStack(spacing: 8) {
                        ForEach(message.images) { img in
                            if let nsImg = NSImage(data: img.data) {
                                Image(nsImage: nsImg)
                                    .resizable()
                                    .aspectRatio(contentMode: .fill)
                                    .frame(maxWidth: 180, maxHeight: 140)
                                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                                            .strokeBorder(MalmTheme.borderStrong, lineWidth: 1)
                                    )
                            }
                        }
                    }
                }
                if !message.content.isEmpty {
                    Text(message.content)
                        .font(MalmTheme.sans(13.5))
                        .foregroundStyle(MalmTheme.text)
                        .lineSpacing(3.5)
                        .textSelection(.enabled)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 9)
                        .background(
                            MalmTheme.raised,
                            in: RoundedRectangle(cornerRadius: 12, style: .continuous)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .strokeBorder(MalmTheme.borderStrong.opacity(0.8), lineWidth: 1)
                        )
                }
            }
        }
    }

    private var assistantRow: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Text("Assistant")
                    .font(MalmTheme.sans(11.5, .semibold))
                    .foregroundStyle(MalmTheme.muted)
                if isStreaming {
                    Text(message.isThinking ? "thinking…" : "streaming…")
                        .font(MalmTheme.mono(10.5))
                        .foregroundStyle(MalmTheme.muted)
                }
                Spacer(minLength: 0)
            }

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
                HStack(spacing: 7) {
                    ThinkingSpinner()
                    Text("Prefilling…")
                        .font(MalmTheme.sans(12.5))
                        .foregroundStyle(MalmTheme.muted)
                }
                .padding(.vertical, 2)
            }

            HStack(spacing: 10) {
                if let statsLine = formattedStats {
                    Text(statsLine)
                        .font(MalmTheme.mono(10.5))
                        .foregroundStyle(MalmTheme.muted)
                }

                if !message.content.isEmpty && !isStreaming {
                    Button {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(message.content, forType: .string)
                        copiedMessage = true
                        Task {
                            try? await Task.sleep(for: .seconds(1.5))
                            copiedMessage = false
                        }
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: copiedMessage ? "checkmark" : "doc.on.doc")
                                .font(.system(size: 10))
                            Text(copiedMessage ? "Copied" : "Copy")
                                .font(MalmTheme.sans(11))
                        }
                        .foregroundStyle(copiedMessage ? MalmTheme.online : MalmTheme.text2)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(MalmTheme.soft, in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 5, style: .continuous)
                                .strokeBorder(MalmTheme.border, lineWidth: 1)
                        )
                    }
                    .buttonStyle(.plain)
                    .opacity(isHovering || copiedMessage ? 1 : 0)
                }

                Spacer(minLength: 0)
            }
            .frame(minHeight: 20)
            .opacity((isHovering || showMetricsAlways || copiedMessage) && !isStreaming ? 1 : 0)
            .animation(.easeOut(duration: 0.14), value: isHovering)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .contentShape(Rectangle())
        .onHover { isHovering = $0 }
    }

    private var formattedStats: String? {
        guard let tps = message.tokPerSec, let count = message.tokenCount else { return nil }
        var parts: [String] = [String(format: "%.1f t/s", tps)]
        if let ttft = message.ttftMs {
            parts.append("TTFT \(MalmTheme.formatLatencyMs(ttft))")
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
                .padding(.horizontal, 11)
                .padding(.vertical, 8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(isHovering ? MalmTheme.raised : MalmTheme.soft)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .focusEffectDisabled()
            .onHover { isHovering = $0 }

            if isExpanded && !reasoning.isEmpty {
                Rectangle().fill(MalmTheme.border).frame(height: 1)
                Text(reasoning.trimmingCharacters(in: .whitespacesAndNewlines))
                    .font(MalmTheme.sans(12.5))
                    .foregroundStyle(MalmTheme.text2)
                    .lineSpacing(3.5)
                    .textSelection(.enabled)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(MalmTheme.ground)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: MalmTheme.radiusRow, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: MalmTheme.radiusRow, style: .continuous)
                .strokeBorder(MalmTheme.borderStrong, lineWidth: 1)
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
            .stroke(MalmTheme.text2, style: StrokeStyle(lineWidth: 1.8, lineCap: .round))
            .frame(width: 10, height: 10)
            .rotationEffect(.degrees(spinning ? 360 : 0))
            .onAppear {
                withAnimation(.linear(duration: 0.9).repeatForever(autoreverses: false)) {
                    spinning = true
                }
            }
    }
}
