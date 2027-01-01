import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct ChatView: View {
    @Bindable var store: MalmStore
    let isNarrow: Bool

    @State private var draft: String = ""
    @State private var attachedFiles: [AttachedTextFile] = []
    @State private var attachmentWarning: String = ""
    @State private var showHistoryMenu: Bool = false
    @State private var isDragOver: Bool = false
    @State private var isComposerFocused: Bool = false
    @State private var composerHeight: CGFloat = 46
    @State private var isPinnedToBottom: Bool = true
    @State private var showJumpPill: Bool = false
    @State private var isUserScrolling: Bool = false
    @State private var suppressAutoUnpinUntil: ContinuousClock.Instant? = nil

    private var draftTotalEstimate: Int {
        store.conversationBaseTokens + store.estimateDraftTokens(draft: draft, files: attachedFiles)
    }

    private var isOverContext: Bool {
        draftTotalEstimate >= store.contextLimit
    }

    private var hasDraftContent: Bool {
        !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !attachedFiles.isEmpty
    }

    private var canSend: Bool {
        hasDraftContent
            && store.engineMode.isUp
            && !store.isGenerating
            && !isOverContext
    }

    private var placeholderText: String {
        switch store.engineMode {
        case .ready, .answering:
            return "Message malm…"
        case .loading:
            return "Send when the model has loaded"
        case .stopped, .failed:
            return "Start the engine to send a message"
        }
    }

    var body: some View {
        let sidePad: CGFloat = isNarrow ? 15 : 23

        HStack(spacing: 0) {
            // Left main chat column
            VStack(spacing: 0) {
                chatSubheader
                    .padding(.horizontal, sidePad)

                // ScrollView spans full width so scrollbar hugs the right column divider cleanly
                messageLog(sidePad: sidePad)

                composerBox
                    .padding(.horizontal, sidePad)

                composerHintBar
                    .padding(.horizontal, sidePad)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(MalmTheme.background)

            Rectangle()
                .fill(MalmTheme.line)
                .frame(width: 1)

            // Right inspector column
            ChatRightColumn(store: store, isNarrow: isNarrow)
        }
    }

    // MARK: - Chat Subheader (48 pt high)

    private var chatSubheader: some View {
        HStack(spacing: 8) {
            Button {
                showHistoryMenu.toggle()
            } label: {
                MalmIcon(kind: .history, size: 15)
                    .foregroundStyle(MalmTheme.textMuted)
                    .padding(4)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .focusEffectDisabled()
            .help("Chat history")
            .popover(isPresented: $showHistoryMenu, arrowEdge: .bottom) {
                ChatHistoryDropdown(store: store, isPresented: $showHistoryMenu)
                    .preferredColorScheme(.dark)
            }

            Text(store.chatTitle)
                .font(MalmTheme.sans(12, .semibold))
                .tracking(-0.1)
                .foregroundStyle(MalmTheme.text)
                .lineLimit(1)

            if store.engineMode.isUp && store.activeModelVariant == .hereticV3 {
                Text("Heretic v3")
                    .font(MalmTheme.sans(10, .semibold))
                    .foregroundStyle(MalmTheme.accentText)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(
                        RoundedRectangle(cornerRadius: 4, style: .continuous)
                            .fill(MalmTheme.amberBadgeBg)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 4, style: .continuous)
                            .strokeBorder(MalmTheme.amberBadgeBorder, lineWidth: 1)
                    )
                    .help("Running uncensored OS-Software Heretic v3 weights")
            }

            Spacer()

            NewChatButton {
                showHistoryMenu = false
                isPinnedToBottom = true
                showJumpPill = false
                store.startNewChat()
                draft = ""
                attachedFiles = []
                attachmentWarning = ""
                composerHeight = 46
            }
        }
        .frame(height: 48)
        .overlay(alignment: .bottom) {
            Rectangle().fill(MalmTheme.chatHeadLine).frame(height: 1)
        }
    }

    // MARK: - Scrollable Message Log (macOS 15 native sticky auto-scroll)

    private func scrollToBottomUnanimated(_ proxy: ScrollViewProxy) {
        var transaction = Transaction()
        transaction.disablesAnimations = true
        withTransaction(transaction) {
            proxy.scrollTo("chat-bottom", anchor: .bottom)
        }
    }

    private func messageLog(sidePad: CGFloat) -> some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    if store.turns.isEmpty {
                        Text("Send a message to test the engine.")
                            .font(MalmTheme.sans(13))
                            .foregroundStyle(MalmTheme.textMuted)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    } else {
                        ForEach(store.turns) { turn in
                            let isLive = store.isGenerating && store.activeTurnID == turn.id
                            ChatTurnView(
                                turn: turn,
                                isLive: isLive,
                                streamingPhase: isLive ? store.streamingPhase : nil,
                                liveElapsedSeconds: (isLive && turn.totalOutputTokens == 0) ? store.liveElapsedSeconds : 0,
                                onCopy: {
                                    store.copyText(turn.content, toast: "Reply copied")
                                }
                            )
                            .equatable()
                            .id(turn.id)
                        }
                    }
                    Color.clear.frame(height: 8).id("chat-bottom")
                }
                .frame(maxWidth: MalmTheme.chatMaxWidth, alignment: .leading)
                .padding(.horizontal, sidePad)
                .padding(.top, 20)
                .padding(.bottom, 8)
                .frame(maxWidth: .infinity)
            }
            .onScrollPhaseChange { _, newPhase in
                isUserScrolling = (newPhase == .interacting || newPhase == .tracking)
            }
            .onScrollGeometryChange(for: ChatScrollMetrics.self) { geo in
                ChatScrollMetrics(
                    offsetY: geo.contentOffset.y,
                    contentHeight: geo.contentSize.height,
                    containerHeight: geo.containerSize.height,
                    topInset: geo.contentInsets.top,
                    bottomInset: geo.contentInsets.bottom
                )
            } action: { old, new in
                let suppressed = suppressAutoUnpinUntil.map { ContinuousClock.now < $0 } ?? false
                if suppressed {
                    if new.distanceFromBottom <= 12 {
                        suppressAutoUnpinUntil = nil
                    }
                    if showJumpPill {
                        showJumpPill = false
                    }
                    return
                }

                let contentGrew = new.contentHeight > old.contentHeight + 0.5
                let contentShrank = new.contentHeight < old.contentHeight - 0.5
                let containerResized = abs(new.containerHeight - old.containerHeight) > 0.5
                let movedUp = new.offsetY < old.offsetY - 0.5

                if isPinnedToBottom {
                    // Immediately disengage sticky auto-scroll as soon as the user scrolls upward
                    let userScrolledUp = movedUp && !contentShrank && !containerResized && new.distanceFromBottom > 12
                    let driftedFarWithoutGrowth = !contentGrew && !contentShrank && !containerResized && new.distanceFromBottom > 28
                    if userScrolledUp || driftedFarWithoutGrowth {
                        isPinnedToBottom = false
                    } else if contentGrew && !isUserScrolling && new.distanceFromBottom > 1 {
                        // Content grew while pinned to bottom: snap cleanly without animated rubber-band fighting
                        scrollToBottomUnanimated(proxy)
                    }
                } else if new.distanceFromBottom <= 12 {
                    // Re-engage sticky auto-scroll when the user returns to the bottom edge
                    isPinnedToBottom = true
                }

                // Only mutate @State when pill visibility actually changes to avoid per-frame body invalidations
                let nextShow = !isPinnedToBottom && new.isScrollable && new.distanceFromBottom > 24
                if showJumpPill != nextShow {
                    showJumpPill = nextShow
                }
            }
            .onChange(of: store.turns.count) { oldCount, newCount in
                if newCount > oldCount && isPinnedToBottom {
                    scrollToBottomUnanimated(proxy)
                }
            }
            .onChange(of: store.activeChatID) { _, _ in
                isPinnedToBottom = true
                showJumpPill = false
                suppressAutoUnpinUntil = ContinuousClock.now + .milliseconds(180)
                scrollToBottomUnanimated(proxy)
            }
            .overlay(alignment: .bottom) {
                VStack(spacing: 0) {
                    if showJumpPill {
                        ScrollToBottomPill(isStreaming: store.isGenerating) {
                            isPinnedToBottom = true
                            showJumpPill = false
                            suppressAutoUnpinUntil = ContinuousClock.now + .milliseconds(160)
                            scrollToBottomUnanimated(proxy)
                        }
                        .padding(.bottom, 10)
                        .transition(.opacity.combined(with: .move(edge: .bottom)))
                    }
                }
                .animation(MalmTheme.animFast, value: showJumpPill)
            }
        }
    }

    // MARK: - Composer Box (fixed at bottom, maxWidth 760)

    private var composerBox: some View {
        let borderColor: Color = isDragOver
            ? MalmTheme.accent
            : (isComposerFocused ? MalmTheme.composerFocusBorder : MalmTheme.composerBorder)

        return VStack(alignment: .leading, spacing: 0) {
            if !attachedFiles.isEmpty {
                FlowLayout(spacing: 7) {
                    ForEach(attachedFiles) { file in
                        AttachmentChip(file: file) {
                            attachedFiles.removeAll { $0.id == file.id }
                            attachmentWarning = ""
                        }
                    }
                }
                .padding(.bottom, 8)
            }

            ComposerTextView(
                text: $draft,
                placeholder: placeholderText,
                isFocused: $isComposerFocused,
                measuredHeight: $composerHeight,
                onSubmit: { submit() },
                onPasteImage: { data, name, ext in
                    ingestImageData(data, filename: name, ext: ext)
                }
            )
            .frame(height: min(max(composerHeight, 46), 260))
            .padding(.bottom, 6)

            HStack(spacing: 8) {
                ComposerControlButton(title: "Attach", icon: .attach) {
                    pickFiles()
                }

                Spacer(minLength: 8)

                Text("Thinking")
                    .font(MalmTheme.sans(11))
                    .foregroundStyle(MalmTheme.textMuted)

                ThinkingEffortSegment(selection: $store.reasoningEffort)

                if store.isGenerating {
                    Button {
                        store.cancelGeneration()
                    } label: {
                        HStack(spacing: 6) {
                            Text("Stop")
                                .font(MalmTheme.sans(12, .semibold))
                            MalmIcon(kind: .stop, size: 10)
                        }
                        .foregroundStyle(MalmTheme.accentInk)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 6.5)
                        .background(
                            RoundedRectangle(cornerRadius: MalmTheme.radiusControl, style: .continuous)
                                .fill(MalmTheme.accent)
                        )
                    }
                    .buttonStyle(.plain)
                    .focusEffectDisabled()
                } else {
                    SendActionButton(enabled: canSend) {
                        submit()
                    }
                }
            }
        }
        .padding(.horizontal, 12)
        .padding(.top, 10)
        .padding(.bottom, 10)
        .frame(maxWidth: MalmTheme.chatMaxWidth)
        .background(
            RoundedRectangle(cornerRadius: MalmTheme.radiusComposer, style: .continuous)
                .fill(MalmTheme.composer)
        )
        .overlay(
            RoundedRectangle(cornerRadius: MalmTheme.radiusComposer, style: .continuous)
                .strokeBorder(borderColor, lineWidth: 1)
                .animation(MalmTheme.animFast, value: borderColor)
        )
        .onDrop(of: [.fileURL, .image], isTargeted: $isDragOver) { providers in
            handleDrop(providers: providers)
        }
        .padding(.top, 4)
        .frame(maxWidth: .infinity)
    }

    // MARK: - Composer Hint Bar

    private var composerHintBar: some View {
        HStack(spacing: 8) {
            if !attachmentWarning.isEmpty {
                Text(attachmentWarning)
                    .foregroundStyle(MalmTheme.failedText)
                    .lineLimit(2)
            } else if hasDraftContent {
                HStack(spacing: 0) {
                    Text("~\(MalmTheme.formatInt(draftTotalEstimate)) tokens · ")
                        .foregroundStyle(MalmTheme.textFaint)
                    if isOverContext {
                        Text("over \(MalmTheme.formatInt(store.contextLimit)) context. Remove a file or start a new chat.")
                            .foregroundStyle(MalmTheme.failedText)
                    } else if let waitSec = store.estimateWaitSeconds(draft: draft, files: attachedFiles) {
                        let waitLabel = waitSec < 0.1
                            ? "<0.1 s to first token"
                            : String(format: "%.1f s to first token", waitSec)
                        Text(waitLabel)
                            .foregroundStyle(MalmTheme.accentSoft)
                    } else {
                        Text("– s to first token")
                            .foregroundStyle(MalmTheme.accentSoft)
                    }
                }
                .monospacedDigit()
            }

            Spacer(minLength: 8)

            Text("⇧ Return for a new line")
                .foregroundStyle(MalmTheme.textFaint)
        }
        .font(MalmTheme.sans(10.5))
        .padding(.top, 7)
        .padding(.bottom, 10)
        .padding(.horizontal, 2)
        .frame(maxWidth: MalmTheme.chatMaxWidth)
        .frame(maxWidth: .infinity)
    }

    // MARK: - Actions & File Handling

    private func submit() {
        guard canSend else { return }
        let q = draft
        let files = attachedFiles
        draft = ""
        attachedFiles = []
        attachmentWarning = ""
        composerHeight = 46
        isPinnedToBottom = true
        showJumpPill = false
        suppressAutoUnpinUntil = ContinuousClock.now + .milliseconds(180)
        store.send(prompt: q, files: files)
    }

    private func pickFiles() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.prompt = "Attach"
        if panel.runModal() == .OK {
            ingestFileURLs(panel.urls)
        }
    }

    private func handleDrop(providers: [NSItemProvider]) -> Bool {
        var handled = false
        for provider in providers {
            if provider.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
                handled = true
                provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                    let url: URL?
                    if let data = item as? Data {
                        url = URL(dataRepresentation: data, relativeTo: nil)
                    } else {
                        url = item as? URL
                    }
                    guard let url else { return }
                    Task { @MainActor in
                        ingestFileURLs([url])
                    }
                }
            } else if provider.hasItemConformingToTypeIdentifier(UTType.image.identifier) {
                handled = true
                let suggested = provider.suggestedName ?? "dropped-image"
                provider.loadDataRepresentation(forTypeIdentifier: UTType.image.identifier) { data, _ in
                    guard let data else { return }
                    Task { @MainActor in
                        ingestImageData(data, filename: suggested, ext: "")
                    }
                }
            }
        }
        return handled
    }

    private func ingestImageData(_ data: Data, filename: String, ext: String) {
        let visionReady = store.isVisionReady
        switch TextFileLoader.loadImageData(data, filename: filename, fileExtension: ext, visionReady: visionReady) {
        case .accepted(let file):
            attachedFiles.append(file)
            attachmentWarning = ""
        case .rejected(let reason):
            attachmentWarning = reason
        }
    }

    private func ingestFileURLs(_ urls: [URL]) {
        var warnings: [String] = []
        let visionReady = store.isVisionReady
        for url in urls {
            switch TextFileLoader.load(url: url, visionReady: visionReady) {
            case .accepted(let file):
                attachedFiles.append(file)
            case .rejected(let reason):
                warnings.append(reason)
            }
        }
        attachmentWarning = warnings.joined(separator: " ")
    }
}

// MARK: - Sticky Auto-Scroll Geometry & Floating Pill

private struct ChatScrollMetrics: Equatable {
    let offsetY: CGFloat
    let contentHeight: CGFloat
    let containerHeight: CGFloat
    let topInset: CGFloat
    let bottomInset: CGFloat

    var maxOffsetY: CGFloat {
        max(-topInset, contentHeight + bottomInset - containerHeight)
    }

    var distanceFromBottom: CGFloat {
        max(0, maxOffsetY - offsetY)
    }

    var isScrollable: Bool {
        contentHeight + topInset + bottomInset > containerHeight + 1
    }
}

private struct ScrollToBottomPill: View {
    let isStreaming: Bool
    let action: () -> Void

    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                if isStreaming {
                    StatusDot(kind: .busy, size: 5)
                }
                Text(isStreaming ? "Jump to latest" : "Scroll to bottom")
                    .font(MalmTheme.sans(11, .medium))
                MalmIcon(kind: .down, size: 10)
            }
            .foregroundStyle(hovering ? Color.white : (isStreaming ? MalmTheme.tooltipText : MalmTheme.textControl))
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .background(
                Capsule(style: .continuous)
                    .fill(hovering ? MalmTheme.toastBg : MalmTheme.menu.opacity(0.95))
            )
            .overlay(
                Capsule(style: .continuous)
                    .strokeBorder(
                        isStreaming ? MalmTheme.tooltipBorder : MalmTheme.composerBorder,
                        lineWidth: 1
                    )
            )
            .shadow(color: .black.opacity(0.45), radius: 10, y: 4)
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .onHover { hovering = $0 }
        .help("Scroll to bottom and re-enable auto-scroll")
    }
}

// MARK: - Chat Turn Row

private struct ChatTurnView: View, Equatable {
    let turn: ChatTurn
    let isLive: Bool
    let streamingPhase: StreamingPhase?
    let liveElapsedSeconds: Double
    let onCopy: () -> Void

    nonisolated static func == (lhs: ChatTurnView, rhs: ChatTurnView) -> Bool {
        lhs.turn == rhs.turn
            && lhs.isLive == rhs.isLive
            && lhs.streamingPhase == rhs.streamingPhase
            && lhs.liveElapsedSeconds == rhs.liveElapsedSeconds
    }

    // Thinking messages are shown by default and parsed as full Markdown
    @State private var thoughtExpanded = true

    private var hasAnyTokens: Bool {
        turn.totalOutputTokens > 0
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // User bubble (right-aligned, asymmetric 10/10/3/10 radius)
            HStack {
                Spacer(minLength: 80)
                VStack(alignment: .leading, spacing: 6) {
                    let imageFiles = turn.attachedFiles.filter(\.isImage)
                    let textFiles = turn.attachedFiles.filter { !$0.isImage }

                    if !imageFiles.isEmpty {
                        HStack(spacing: 8) {
                            ForEach(imageFiles) { file in
                                if let nsImg = file.nsImage {
                                    Image(nsImage: nsImg)
                                        .resizable()
                                        .scaledToFit()
                                        .frame(maxWidth: 240, maxHeight: 180)
                                        .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                                        .overlay(
                                            RoundedRectangle(cornerRadius: 7, style: .continuous)
                                                .strokeBorder(MalmTheme.attachmentBorder, lineWidth: 1)
                                        )
                                } else {
                                    HStack(spacing: 6) {
                                        MalmIcon(kind: .file, size: 12)
                                        Text(file.filename)
                                            .font(MalmTheme.sans(11))
                                    }
                                    .foregroundStyle(MalmTheme.userBubbleFileText)
                                }
                            }
                        }
                    }

                    if !turn.userPrompt.isEmpty {
                        Text(turn.userPrompt)
                            .font(MalmTheme.sans(13))
                            .lineSpacing(4)
                            .foregroundStyle(MalmTheme.userBubbleText)
                            .textSelection(.enabled)
                    }

                    ForEach(textFiles) { file in
                        HStack(spacing: 6) {
                            MalmIcon(kind: .file, size: 12)
                            Text(file.filename)
                                .font(MalmTheme.sans(11))
                        }
                        .foregroundStyle(MalmTheme.userBubbleFileText)
                    }
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 9)
                .background(
                    UnevenRoundedRectangle(
                        topLeadingRadius: 10,
                        bottomLeadingRadius: 10,
                        bottomTrailingRadius: 3,
                        topTrailingRadius: 10,
                        style: .continuous
                    )
                    .fill(MalmTheme.userBubbleBg)
                )
                .overlay(
                    UnevenRoundedRectangle(
                        topLeadingRadius: 10,
                        bottomLeadingRadius: 10,
                        bottomTrailingRadius: 3,
                        topTrailingRadius: 10,
                        style: .continuous
                    )
                    .strokeBorder(MalmTheme.userBubbleBorder, lineWidth: 1)
                )
            }
            .padding(.bottom, 18)

            // Assistant reply
            VStack(alignment: .leading, spacing: 0) {
                HStack(spacing: 7) {
                    MalmIcon(kind: .mark, size: 15)
                        .foregroundStyle(MalmTheme.accent)
                    Text("malm")
                        .font(MalmTheme.sans(12, .semibold))
                        .foregroundStyle(MalmTheme.textBright)
                }
                .padding(.bottom, 8)

                // Thinking block: always parsed as Markdown, shown by default, collapsible
                if !turn.reasoning.isEmpty {
                    let isStreamingThought = isLive && streamingPhase == .thinking
                    let thinkSec = turn.thinkingSeconds ?? (turn.decodeTokS.map { Double(turn.thinkingTokens) / max($0, 1) } ?? 0)
                    let headerLabel = isStreamingThought
                        ? "Thinking · \(MalmTheme.formatInt(turn.thinkingTokens)) tokens"
                        : String(format: "Thought for %.2f s · %@ tokens", thinkSec, MalmTheme.formatInt(turn.thinkingTokens))

                    VStack(alignment: .leading, spacing: 0) {
                        Button {
                            withAnimation(MalmTheme.animFast) {
                                thoughtExpanded.toggle()
                            }
                        } label: {
                            HStack(spacing: 6) {
                                Text(thoughtExpanded ? "▾" : "▸")
                                    .font(MalmTheme.sans(10))
                                    .frame(width: 10, alignment: .leading)
                                Text(headerLabel)
                                    .font(MalmTheme.sans(11.5, isStreamingThought ? .medium : .regular))
                                    .monospacedDigit()
                                Spacer(minLength: 0)
                            }
                            .foregroundStyle(isStreamingThought ? MalmTheme.accent : MalmTheme.textMuted)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 8)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .focusEffectDisabled()

                        if thoughtExpanded {
                            Rectangle()
                                .fill(MalmTheme.line)
                                .frame(height: 1)

                            MarkdownMessageView(
                                text: turn.reasoning,
                                streaming: isStreamingThought,
                                baseFontSize: 12,
                                muted: true
                            )
                            .padding(.horizontal, 12)
                            .padding(.vertical, 10)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .fill(MalmTheme.thinkingCardBg)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .strokeBorder(MalmTheme.line, lineWidth: 1)
                    )
                    .padding(.bottom, turn.content.isEmpty ? 0 : 12)
                }

                // Reply text (rich markdown)
                if !turn.content.isEmpty {
                    MarkdownMessageView(text: turn.content, streaming: isLive && streamingPhase == .writingReply)
                }

                // Quiet muted amber truncation note when reply stopped at max_tokens
                if !isLive && turn.errorMessage == nil && !turn.wasStopped && (turn.finishReason == "length" || turn.hitReplyLimit) {
                    let limitTok = turn.requestedMaxTokens ?? (turn.totalOutputTokens > 0 ? turn.totalOutputTokens : nil)
                    let limitLabel = limitTok.map {
                        "Stopped at reply limit (\(MalmTheme.formatInt($0)) tokens)"
                    } ?? "Stopped at reply limit"

                    Text(limitLabel)
                        .font(MalmTheme.sans(11, .medium))
                        .monospacedDigit()
                        .foregroundStyle(MalmTheme.accentText)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 5)
                        .background(
                            RoundedRectangle(cornerRadius: 5, style: .continuous)
                                .fill(MalmTheme.amberBannerBg)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 5, style: .continuous)
                                .strokeBorder(MalmTheme.amberBannerBorder, lineWidth: 1)
                        )
                        .padding(.top, 10)
                }

                // Footer stats line (10.5 pt mono, fixed minimum height prevents end-of-stream pop when Copy appears)
                HStack(spacing: 12) {
                    if isLive {
                        if hasAnyTokens {
                            if let tps = turn.decodeTokS, tps > 0 {
                                Text(String(format: "%.1f tok/s", tps))
                                    .foregroundStyle(MalmTheme.accentSoft)
                            }
                            Text("\(MalmTheme.formatInt(turn.totalOutputTokens)) \(turn.totalOutputTokens == 1 ? "token" : "tokens") so far")
                                .foregroundStyle(MalmTheme.textFaint)
                        } else {
                            Text(String(format: "Reading %@ tokens · %.1f s", MalmTheme.formatInt(turn.promptTokens), liveElapsedSeconds))
                                .foregroundStyle(MalmTheme.accentSoft)
                        }
                    } else {
                        if let err = turn.errorMessage {
                            Text(err)
                                .foregroundStyle(MalmTheme.failedText)
                        } else if turn.wasStopped {
                            Text("Stopped")
                                .foregroundStyle(MalmTheme.accentAction)
                        }

                        if let tps = turn.decodeTokS, tps > 0 {
                            Text(String(format: "%.1f tok/s", tps))
                                .foregroundStyle(MalmTheme.accentSoft)
                        }
                        if let ttft = turn.ttftSeconds {
                            Text(String(format: "%.2f s first token", ttft))
                                .foregroundStyle(MalmTheme.textFaint)
                        }
                        if turn.totalOutputTokens > 0 {
                            Text("\(MalmTheme.formatInt(turn.totalOutputTokens)) output")
                                .foregroundStyle(MalmTheme.textFaint)
                        }
                        if turn.promptTokens > 0 {
                            Text("\(MalmTheme.formatInt(turn.promptTokens)) prompt")
                                .foregroundStyle(MalmTheme.textFaint)
                        }

                        if !turn.content.isEmpty {
                            CopyIconButton(action: onCopy)
                        }
                    }
                }
                .font(MalmTheme.mono(10.5))
                .monospacedDigit()
                .frame(minHeight: 18, alignment: .leading)
                .padding(.top, 10)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.bottom, 22)
        }
    }
}

private struct CopyIconButton: View {
    let action: () -> Void
    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            MalmIcon(kind: .copy, size: 12)
                .foregroundStyle(hovering ? MalmTheme.text : MalmTheme.textFaint)
                .padding(2)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .onHover { hovering = $0 }
        .help("Copy reply")
    }
}

// MARK: - Chat Right Column (245 pt / 215 pt narrow)

private struct ChatRightColumn: View {
    @Bindable var store: MalmStore
    let isNarrow: Bool

    private var activeTurn: ChatTurn? {
        store.turns.last
    }

    private var isLive: Bool {
        store.isGenerating
    }

    var body: some View {
        let pad: CGFloat = isNarrow ? 13 : 18
        let colW: CGFloat = isNarrow ? 228 : 264

        ScrollView {
            VStack(alignment: .leading, spacing: 0) {
                replyStatsBlock
                sectionDivider
                contextBlock
                sectionDivider
                generationBlock
                sectionDivider
                systemPromptBlock
            }
            .padding(.horizontal, pad)
        }
        .frame(width: colW)
        .background(MalmTheme.column)
    }

    private var sectionDivider: some View {
        Rectangle().fill(MalmTheme.line).frame(height: 1)
    }

    private var replyStatsBlock: some View {
        let t = activeTurn
        let hasTokens = (t?.totalOutputTokens ?? 0) > 0
        let speedStr: String = {
            if let tps = t?.decodeTokS, tps > 0, (!isLive || hasTokens) {
                return String(format: "%.1f", tps)
            }
            return "—"
        }()

        let firstTokStr: String = {
            if isLive && !hasTokens {
                return String(format: "%.1f s", store.liveElapsedSeconds)
            }
            if let ttft = t?.ttftSeconds {
                return String(format: "%.2f s", ttft)
            }
            return "—"
        }()

        let thinkTokStr: String = {
            guard let t, (!isLive || hasTokens) else { return "—" }
            if t.totalOutputTokens == 0 && t.decodeTokS == nil { return "—" }
            return MalmTheme.formatInt(t.thinkingTokens)
        }()

        let replyTokStr: String = {
            guard let t, (!isLive || hasTokens) else { return "—" }
            if t.totalOutputTokens == 0 && t.decodeTokS == nil { return "—" }
            return MalmTheme.formatInt(t.replyTokens)
        }()

        let draftsStr: String = {
            guard let t else { return "—" }
            if isLive {
                if !hasTokens { return "—" }
                return "Pending"
            }
            if t.wasStopped || t.errorMessage != nil { return "—" }
            if let rate = t.mtpAcceptRate {
                return String(format: "%.0f%%", rate * 100.0)
            }
            return "—"
        }()

        let sparkValues = store.recentDecodeSpeeds
        let sparkPeak = sparkValues.max() ?? 0
        let sparkMax = sparkPeak > 100.0 ? ceil(sparkPeak / 20.0) * 20.0 : 100.0

        return VStack(alignment: .leading, spacing: 0) {
            Text(isLive ? "THIS REPLY" : "LAST REPLY")
                .font(MalmTheme.sans(10, .semibold))
                .tracking(1)
                .foregroundStyle(MalmTheme.textKicker)
                .padding(.bottom, 12)

            HStack(alignment: .firstTextBaseline, spacing: 5) {
                Text(speedStr)
                    .font(.system(size: isNarrow ? 25 : 27, weight: .semibold))
                    .tracking(-1)
                    .monospacedDigit()
                    .foregroundStyle(MalmTheme.text)
                Text("tok/s")
                    .font(MalmTheme.mono(11))
                    .foregroundStyle(MalmTheme.textMuted)
            }

            SmallDotBarChart(
                values: sparkValues,
                maxValue: sparkMax,
                viewBoxHeight: 36,
                gridLineCount: 3
            )
            .frame(height: 36)
            .padding(.top, 11)
            .padding(.bottom, 13)

            VStack(spacing: 10) {
                RightPairRow(label: "First token", value: firstTokStr)
                RightPairRow(label: "Thinking tokens", value: thinkTokStr)
                RightPairRow(label: "Reply tokens", value: replyTokStr)
                RightPairRow(label: "Drafts accepted", value: draftsStr)

                if let t, !isLive, t.errorMessage == nil {
                    if let cached = t.cachedTokens, cached > 0 {
                        let src = MalmTheme.shortCacheSource(t.cacheSource) ?? "RAM"
                        let cachedLabel = isNarrow
                            ? "\(MalmTheme.formatCompactTokens(cached)) (\(src))"
                            : "\(MalmTheme.formatCompactTokens(cached)) reused (\(src))"
                        RightPairRow(label: "Cached prompt", value: cachedLabel, compactScale: true)
                    } else if t.cacheSource == "cold" {
                        RightPairRow(label: "Cached prompt", value: "None (cold)", valueColor: MalmTheme.textFaint, compactScale: true)
                    }

                    if let stepGain = t.tokensPerStep, stepGain > 0 {
                        RightPairRow(
                            label: "Step gain",
                            value: String(format: "%.1f× / step", stepGain),
                            compactScale: true
                        )
                    }
                }
            }
        }
        .padding(.vertical, 16)
    }

    private var contextBlock: some View {
        let used = store.chatContextUsedTokens
        let pct = Double(used) / Double(store.contextLimit) * 100.0
        let remaining = max(0, store.contextLimit - used)

        return VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text("CONTEXT")
                    .font(MalmTheme.sans(10, .semibold))
                    .tracking(1)
                    .foregroundStyle(MalmTheme.textKicker)
                Spacer()
                Text(String(format: "%.1f%%", pct))
                    .font(MalmTheme.mono(10))
                    .monospacedDigit()
                    .foregroundStyle(MalmTheme.textKicker)
            }
            .padding(.bottom, 12)

            RightPairRow(
                label: "Tokens used",
                value: "\(MalmTheme.formatInt(used)) / \(MalmTheme.formatInt(store.contextLimit))",
                compactScale: true
            )

            MeterBar(fraction: Double(used) / Double(store.contextLimit), height: 5)
                .padding(.vertical, 9)

            Text("\(MalmTheme.formatInt(remaining)) remaining")
                .font(MalmTheme.sans(10.5))
                .monospacedDigit()
                .foregroundStyle(MalmTheme.textFaint)
        }
        .padding(.vertical, 16)
    }

    private var generationBlock: some View {
        let showRaise = (store.reasoningEffort == .high || store.reasoningEffort == .xhigh) && store.replyLimit < 2048
        let dropWidth: CGFloat = isNarrow ? 102 : 114

        return VStack(alignment: .leading, spacing: 0) {
            Text("GENERATION")
                .font(MalmTheme.sans(10, .semibold))
                .tracking(1)
                .foregroundStyle(MalmTheme.textKicker)
                .padding(.bottom, 12)

            VStack(spacing: 10) {
                HStack {
                    Text("Reply limit")
                        .font(MalmTheme.sans(11.5))
                        .foregroundStyle(MalmTheme.textPairLabel)
                    Spacer(minLength: 6)
                    MalmDropdown(
                        selection: $store.replyLimit,
                        options: [
                            .init(value: 256, label: "256 tokens"),
                            .init(value: 512, label: "512 tokens"),
                            .init(value: 1024, label: "1 024 tokens"),
                            .init(value: 2048, label: "2 048 tokens"),
                            .init(value: 4096, label: "4 096 tokens"),
                            .init(value: 8192, label: "8 192 tokens"),
                        ],
                        width: dropWidth
                    )
                }

                HStack {
                    Text("Temperature")
                        .font(MalmTheme.sans(11.5))
                        .foregroundStyle(MalmTheme.textPairLabel)
                    Spacer(minLength: 6)
                    MalmDropdown(
                        selection: $store.temperature,
                        options: [
                            .init(value: 0.0, label: "0.0"),
                            .init(value: 0.3, label: "0.3"),
                            .init(value: 0.7, label: "0.7"),
                            .init(value: 1.0, label: "1.0"),
                        ],
                        width: dropWidth
                    )
                }

                HStack {
                    Text("Top P")
                        .font(MalmTheme.sans(11.5))
                        .foregroundStyle(MalmTheme.textPairLabel)
                    Spacer(minLength: 6)
                    MalmDropdown(
                        selection: $store.topP,
                        options: [
                            .init(value: 0.9, label: "0.9"),
                            .init(value: 0.95, label: "0.95"),
                            .init(value: 1.0, label: "1.0"),
                        ],
                        width: dropWidth
                    )
                }
                .opacity(store.temperature == 0.0 ? 0.55 : 1.0)
                .help(store.temperature == 0.0 ? "Greedy decoding (Temperature 0.0) ignores Top P" : "Nucleus sampling cutoff")
            }

            if showRaise {
                Button("Thinking uses reply budget · Raise to 2 048") {
                    store.replyLimit = 2048
                }
                .buttonStyle(.plain)
                .focusEffectDisabled()
                .font(MalmTheme.sans(10.5))
                .foregroundStyle(MalmTheme.accentAction)
                .padding(.top, 11)
            }
        }
        .padding(.vertical, 16)
    }

    private var systemPromptBlock: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text("SYSTEM PROMPT")
                .font(MalmTheme.sans(10, .semibold))
                .tracking(1)
                .foregroundStyle(MalmTheme.textKicker)
                .padding(.bottom, 11)

            ZStack(alignment: .topLeading) {
                TextEditor(text: $store.systemPrompt)
                    .font(MalmTheme.sans(11.5))
                    .foregroundStyle(MalmTheme.text)
                    .lineSpacing(3)
                    .scrollContentBackground(.hidden)
                    .padding(6)
                    .frame(minHeight: 76, maxHeight: 140)

                if store.systemPrompt.isEmpty {
                    Text("Optional instructions…")
                        .font(MalmTheme.sans(11.5))
                        .foregroundStyle(MalmTheme.textPlaceholder)
                        .padding(.horizontal, 11) // Matches TextEditor 6 pt + internal 5 pt textContainer inset
                        .padding(.vertical, 6)
                        .allowsHitTesting(false)
                }
            }
            .background(
                RoundedRectangle(cornerRadius: MalmTheme.radiusDropdown, style: .continuous)
                    .fill(MalmTheme.control)
            )
            .overlay(
                RoundedRectangle(cornerRadius: MalmTheme.radiusDropdown, style: .continuous)
                    .strokeBorder(MalmTheme.dropdownBorder, lineWidth: 1)
            )
        }
        .padding(.vertical, 16)
    }
}

// MARK: - Chat Controls & Popovers

private struct ChatHistoryDropdown: View {
    @Bindable var store: MalmStore
    @Binding var isPresented: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("RECENT CHATS")
                .font(MalmTheme.sans(10, .semibold))
                .tracking(1)
                .foregroundStyle(MalmTheme.textKicker)
                .padding(.horizontal, 9)
                .padding(.top, 7)
                .padding(.bottom, 4)

            if store.savedChats.isEmpty {
                Text("No saved chats yet")
                    .font(MalmTheme.sans(11))
                    .foregroundStyle(MalmTheme.textFaint)
                    .padding(.horizontal, 9)
                    .padding(.vertical, 6)
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 2) {
                        ForEach(store.savedChats) { session in
                            HistoryRowButton(
                                title: session.title,
                                isActive: session.id == store.activeChatID
                            ) {
                                store.selectChat(session)
                                isPresented = false
                            }
                        }
                    }
                }
                .frame(maxHeight: 240)
            }

            Rectangle()
                .fill(MalmTheme.menuDivider)
                .frame(height: 1)
                .padding(.horizontal, 5)
                .padding(.vertical, 4)

            HistoryRowButton(title: "Start a new chat", icon: .plus, isActive: false) {
                store.startNewChat()
                isPresented = false
            }
        }
        .padding(6)
        .frame(width: 230)
        .background(MalmTheme.historyMenu)
    }
}

private struct HistoryRowButton: View {
    let title: String
    var icon: MalmIconKind? = nil
    let isActive: Bool
    let action: () -> Void
    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 7) {
                if let icon {
                    MalmIcon(kind: icon, size: 11)
                        .foregroundStyle(MalmTheme.textMuted)
                }
                Text(title)
                    .font(MalmTheme.sans(12, isActive ? .medium : .regular))
                    .foregroundStyle(isActive ? MalmTheme.accentText : MalmTheme.text)
                    .lineLimit(1)
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 9)
            .padding(.vertical, 8)
            .background(
                RoundedRectangle(cornerRadius: 4, style: .continuous)
                    .fill(hovering ? Color.white.opacity(0.05) : Color.clear)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .pointingHandCursor()
        .onHover { hovering = $0 }
    }
}

private struct NewChatButton: View {
    let action: () -> Void
    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                MalmIcon(kind: .plus, size: 11)
                Text("New chat")
                    .font(MalmTheme.sans(11))
            }
            .foregroundStyle(hovering ? Color.white : MalmTheme.textControl)
            .padding(.horizontal, 9)
            .padding(.vertical, 6)
            .background(
                RoundedRectangle(cornerRadius: MalmTheme.radiusControl, style: .continuous)
                    .fill(hovering ? MalmTheme.controlHover : MalmTheme.controlSubtle)
            )
            .overlay(
                RoundedRectangle(cornerRadius: MalmTheme.radiusControl, style: .continuous)
                    .strokeBorder(MalmTheme.popoverControlBorder, lineWidth: 1)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .pointingHandCursor()
        .onHover { hovering = $0 }
    }
}

private struct AttachmentChip: View {
    let file: AttachedTextFile
    let onRemove: () -> Void
    @State private var hoveringRemove = false

    var body: some View {
        HStack(spacing: 9) {
            if file.isImage, let nsImg = file.nsImage {
                Image(nsImage: nsImg)
                    .resizable()
                    .scaledToFill()
                    .frame(width: 28, height: 28)
                    .clipShape(RoundedRectangle(cornerRadius: 4, style: .continuous))
            } else {
                MalmIcon(kind: .file, size: 16)
                    .foregroundStyle(MalmTheme.accent)
            }

            VStack(alignment: .leading, spacing: 2) {
                Text(file.filename)
                    .font(MalmTheme.sans(11))
                    .foregroundStyle(MalmTheme.textControl)
                    .lineLimit(1)
                if file.isImage, let w = file.imageWidth, let h = file.imageHeight {
                    Text("\(w)×\(h) · ~\(MalmTheme.formatInt(file.estimatedTokens)) tok")
                        .font(MalmTheme.mono(10))
                        .monospacedDigit()
                        .foregroundStyle(MalmTheme.textMuted)
                } else {
                    Text("~\(MalmTheme.formatInt(file.estimatedTokens)) tokens")
                        .font(MalmTheme.mono(10))
                        .monospacedDigit()
                        .foregroundStyle(MalmTheme.textMuted)
                }
            }

            Button(action: onRemove) {
                MalmIcon(kind: .x, size: 12)
                    .foregroundStyle(hoveringRemove ? MalmTheme.text : MalmTheme.textMuted)
                    .padding(2)
            }
            .buttonStyle(.plain)
            .focusEffectDisabled()
            .pointingHandCursor()
            .onHover { hoveringRemove = $0 }
            .help("Remove \(file.filename)")
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 6)
        .background(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .fill(MalmTheme.attachmentBg)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .strokeBorder(MalmTheme.attachmentBorder, lineWidth: 1)
        )
    }
}

private struct ComposerControlButton: View {
    let title: String
    let icon: MalmIconKind
    let action: () -> Void
    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                MalmIcon(kind: icon, size: 13)
                Text(title)
                    .font(MalmTheme.sans(11))
            }
            .foregroundStyle(hovering ? Color.white : MalmTheme.textControl)
            .padding(.horizontal, 9)
            .padding(.vertical, 6)
            .background(
                RoundedRectangle(cornerRadius: MalmTheme.radiusControl, style: .continuous)
                    .fill(hovering ? MalmTheme.popoverControlHover : MalmTheme.popoverControl)
            )
            .overlay(
                RoundedRectangle(cornerRadius: MalmTheme.radiusControl, style: .continuous)
                    .strokeBorder(MalmTheme.popoverControlBorder, lineWidth: 1)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .pointingHandCursor()
        .onHover { hovering = $0 }
    }
}

private struct ThinkingEffortSegment: View {
    @Binding var selection: ReasoningEffort

    var body: some View {
        HStack(spacing: 2) {
            ForEach(ReasoningEffort.allCases) { effort in
                let active = selection == effort
                Button {
                    withAnimation(MalmTheme.animFast) {
                        selection = effort
                    }
                } label: {
                    Text(effort.label)
                        .font(MalmTheme.sans(10.5, active ? .medium : .regular))
                        .foregroundStyle(active ? MalmTheme.thinkingSelectedText : MalmTheme.textMuted)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(
                            RoundedRectangle(cornerRadius: 4, style: .continuous)
                                .fill(active ? MalmTheme.thinkingSelectedBg : Color.clear)
                        )
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .focusEffectDisabled()
                .pointingHandCursor()
            }
        }
        .padding(2)
        .background(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .fill(MalmTheme.chatSegmentTrack)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .strokeBorder(MalmTheme.segmentBorder, lineWidth: 1)
        )
    }
}

private struct SendActionButton: View {
    let enabled: Bool
    let action: () -> Void
    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                Text("Send")
                    .font(MalmTheme.sans(12, .semibold))
                MalmIcon(kind: .up, size: 11)
            }
            .foregroundStyle(enabled ? MalmTheme.accentInk : MalmTheme.stopped)
            .padding(.horizontal, 14)
            .padding(.vertical, 6.5)
            .background(
                RoundedRectangle(cornerRadius: MalmTheme.radiusControl, style: .continuous)
                    .fill(
                        enabled
                            ? (hovering ? MalmTheme.accentHover : MalmTheme.accent)
                            : MalmTheme.controlDisabled
                    )
            )
            .overlay(
                RoundedRectangle(cornerRadius: MalmTheme.radiusControl, style: .continuous)
                    .strokeBorder(enabled ? Color.clear : MalmTheme.controlDisabledBorder, lineWidth: 1)
            )
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .disabled(!enabled)
        .pointingHandCursor(enabled)
        .onHover { hovering = $0 }
    }
}

// MARK: - Auto-Growing Return-to-Send NSTextView

private struct ComposerTextView: NSViewRepresentable {
    @Binding var text: String
    let placeholder: String
    @Binding var isFocused: Bool
    @Binding var measuredHeight: CGFloat
    let onSubmit: () -> Void
    let onPasteImage: (Data, String, String) -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(self)
    }

    func makeNSView(context: Context) -> NSScrollView {
        let scrollView = NSScrollView()
        scrollView.hasVerticalScroller = true
        scrollView.hasHorizontalScroller = false
        scrollView.autohidesScrollers = true
        scrollView.drawsBackground = false
        scrollView.borderType = .noBorder

        let textView = SubmittingNSTextView()
        textView.delegate = context.coordinator
        textView.onSubmit = { context.coordinator.parent.onSubmit() }
        textView.onPasteImage = { data, name, ext in
            context.coordinator.parent.onPasteImage(data, name, ext)
        }
        textView.onFocusChange = { focused in
            DispatchQueue.main.async {
                context.coordinator.parent.isFocused = focused
            }
        }
        textView.drawsBackground = false
        textView.isRichText = false
        textView.allowsUndo = true
        textView.isAutomaticQuoteSubstitutionEnabled = false
        textView.isAutomaticDashSubstitutionEnabled = false
        textView.font = NSFont.systemFont(ofSize: 12.5)
        textView.textColor = NSColor(srgbRed: 0xDE / 255.0, green: 0xDB / 255.0, blue: 0xD8 / 255.0, alpha: 1)
        textView.insertionPointColor = NSColor(srgbRed: 1.0, green: 0x8B / 255.0, blue: 0x43 / 255.0, alpha: 1)
        textView.textContainerInset = NSSize(width: 0, height: 4)
        textView.textContainer?.lineFragmentPadding = 0
        textView.textContainer?.widthTracksTextView = true
        textView.isVerticallyResizable = true
        textView.isHorizontallyResizable = false
        textView.autoresizingMask = [.width]

        let para = NSMutableParagraphStyle()
        para.lineSpacing = 4
        textView.defaultParagraphStyle = para
        textView.typingAttributes = [
            .font: NSFont.systemFont(ofSize: 12.5),
            .foregroundColor: textView.textColor!,
            .paragraphStyle: para,
        ]
        textView.placeholderText = placeholder

        scrollView.documentView = textView
        return scrollView
    }

    func updateNSView(_ scrollView: NSScrollView, context: Context) {
        context.coordinator.parent = self
        guard let textView = scrollView.documentView as? SubmittingNSTextView else { return }
        textView.onSubmit = onSubmit
        textView.onPasteImage = onPasteImage
        if textView.placeholderText != placeholder {
            textView.placeholderText = placeholder
            textView.needsDisplay = true
        }
        if textView.string != text {
            textView.string = text
            textView.needsDisplay = true
            context.coordinator.recalculateHeight(textView)
        }
    }

    @MainActor
    final class Coordinator: NSObject, NSTextViewDelegate {
        var parent: ComposerTextView

        init(_ parent: ComposerTextView) {
            self.parent = parent
        }

        func textDidChange(_ notification: Notification) {
            guard let tv = notification.object as? SubmittingNSTextView else { return }
            parent.text = tv.string
            tv.needsDisplay = true
            recalculateHeight(tv)
        }

        func recalculateHeight(_ tv: NSTextView) {
            guard let lm = tv.layoutManager, let tc = tv.textContainer else { return }
            lm.ensureLayout(for: tc)
            let used = lm.usedRect(for: tc).height + tv.textContainerInset.height * 2 + 8
            let clamped = min(max(used, 46), 260)
            if abs(parent.measuredHeight - clamped) > 1 {
                Task { @MainActor [weak self] in
                    self?.parent.measuredHeight = clamped
                }
            }
        }
    }
}

private final class SubmittingNSTextView: NSTextView {
    var onSubmit: (() -> Void)?
    var onFocusChange: ((Bool) -> Void)?
    var onPasteImage: ((Data, String, String) -> Void)?
    var placeholderText: String = ""

    override func paste(_ sender: Any?) {
        let pb = NSPasteboard.general
        if let onPasteImage {
            if let png = pb.data(forType: .png) {
                onPasteImage(png, "pasted-image.png", "png")
                return
            }
            if let tiff = pb.data(forType: .tiff) {
                onPasteImage(tiff, "pasted-image.png", "tiff")
                return
            }
            if let urls = pb.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL],
               let first = urls.first
            {
                let ext = first.pathExtension.lowercased()
                let isImg = (try? first.resourceValues(forKeys: [.contentTypeKey]).contentType)?.conforms(to: .image) ?? false
                if isImg, case .success(let data) = TextFileLoader.readRegularFileData(url: first, maxBytes: TextFileLoader.maxImageBytes) {
                    onPasteImage(data, first.lastPathComponent, ext)
                    return
                }
            }
        }
        super.paste(sender)
    }

    override func becomeFirstResponder() -> Bool {
        let ok = super.becomeFirstResponder()
        if ok { onFocusChange?(true) }
        return ok
    }

    override func resignFirstResponder() -> Bool {
        let ok = super.resignFirstResponder()
        if ok { onFocusChange?(false) }
        return ok
    }

    override func keyDown(with event: NSEvent) {
        let isReturn = event.keyCode == 36 || event.keyCode == 76
        if isReturn && !hasMarkedText() {
            let mods = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
            if !mods.contains(.shift) {
                onSubmit?()
                return
            }
        }
        super.keyDown(with: event)
    }

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        if string.isEmpty && !placeholderText.isEmpty {
            let attrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.systemFont(ofSize: 12.5),
                .foregroundColor: NSColor(srgbRed: 0x6D / 255.0, green: 0x69 / 255.0, blue: 0x66 / 255.0, alpha: 1),
            ]
            let pt = NSPoint(x: textContainerInset.width, y: textContainerInset.height)
            (placeholderText as NSString).draw(at: pt, withAttributes: attrs)
        }
    }
}

// MARK: - Wrapping FlowLayout for Attachment Chips

private struct FlowLayout: Layout {
    var spacing: CGFloat = 7

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxW = proposal.width ?? .infinity
        var x: CGFloat = 0
        var y: CGFloat = 0
        var rowH: CGFloat = 0

        for sub in subviews {
            let size = sub.sizeThatFits(.unspecified)
            if x > 0 && x + size.width > maxW {
                x = 0
                y += rowH + spacing
                rowH = 0
            }
            x += size.width + spacing
            rowH = max(rowH, size.height)
        }
        return CGSize(width: min(maxW, x), height: y + rowH)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var x = bounds.minX
        var y = bounds.minY
        var rowH: CGFloat = 0

        for sub in subviews {
            let size = sub.sizeThatFits(.unspecified)
            if x > bounds.minX && x + size.width > bounds.maxX {
                x = bounds.minX
                y += rowH + spacing
                rowH = 0
            }
            sub.place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(size))
            x += size.width + spacing
            rowH = max(rowH, size.height)
        }
    }
}
