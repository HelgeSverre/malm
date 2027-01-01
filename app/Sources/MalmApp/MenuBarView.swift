import AppKit
import SwiftUI

struct MenuBarView: View {
    @Bindable var store: MalmStore
    @Environment(\.openWindow) private var openWindow
    @Environment(\.dismiss) private var dismiss
    @State private var copiedURL = false

    private var latestRequest: RequestRecord? {
        store.requests.last
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            popoverHeader

            if store.engineMode.isUp {
                runningBody
            } else {
                stoppedBody
            }

            popoverSeparator

            VStack(spacing: 1) {
                PopoverCommandRow(title: "Open Monitor", icon: .monitor, shortcut: "⌘1") {
                    openMainWindow(tab: .monitor)
                }
                PopoverCommandRow(title: "Open Chat", icon: .chat, shortcut: "⌘2") {
                    openMainWindow(tab: .chat)
                }
                PopoverCommandRow(
                    title: copiedURL ? "API URL copied" : "Copy API URL",
                    icon: .copy,
                    shortcut: "⌘⇧C"
                ) {
                    store.copyAPIURL()
                    copiedURL = true
                    Task {
                        try? await Task.sleep(for: .seconds(1.2))
                        copiedURL = false
                    }
                }
            }
            .padding(5)

            popoverSeparator

            VStack(spacing: 1) {
                PopoverCommandRow(title: "Quit malm", icon: .power, shortcut: "⌘Q") {
                    store.shutdownOwnedDaemon()
                    NSApp.terminate(nil)
                }
            }
            .padding(5)
        }
        .frame(width: 285)
        .background(MalmTheme.chrome)
        .preferredColorScheme(.dark)
        .onAppear {
            store.setPopoverVisible(true)
            store.refreshInstalledModelVariants()
        }
        .onDisappear {
            store.setPopoverVisible(false)
        }
    }

    // MARK: - Header

    private var popoverHeader: some View {
        let title: String
        let subtitle: String
        switch store.engineMode {
        case .answering:
            title = store.activeSlotsCount >= 2 ? "Answering (\(store.activeSlotsCount) slots)" : "Answering"
            subtitle = String(format: "%.1f s elapsed", store.answeringElapsedSeconds)
        case .ready:
            if store.isBusy {
                title = store.activeSlotsCount >= 2 ? "Answering (\(store.activeSlotsCount) slots)" : "Answering"
                subtitle = String(format: "%.1f s elapsed", store.answeringElapsedSeconds)
            } else {
                title = "Ready"
                subtitle = store.modelName
            }
        case .loading:
            title = "Loading model"
            subtitle = String(format: "%.1f s elapsed", store.loadingElapsedSeconds)
        case .stopped:
            title = "Stopped"
            subtitle = "Model unloaded"
        case .failed:
            title = "Engine did not start"
            subtitle = "Model unloaded"
        }

        return HStack(spacing: 8) {
            HStack(spacing: 9) {
                StatusDot(kind: store.footerDotKind, size: 7)
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 6) {
                        Text(title)
                            .font(MalmTheme.sans(12, .semibold))
                            .foregroundStyle(MalmTheme.text)
                            .lineLimit(1)
                        if store.engineMode.isUp && store.activeModelVariant == .hereticV3 {
                            Text("Heretic v3")
                                .font(MalmTheme.sans(9.5, .semibold))
                                .foregroundStyle(MalmTheme.accentText)
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1.5)
                                .background(
                                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                                        .fill(MalmTheme.amberBadgeBg)
                                )
                                .overlay(
                                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                                        .strokeBorder(MalmTheme.amberBadgeBorder, lineWidth: 1)
                                )
                        }
                    }
                    Text(subtitle)
                        .font(MalmTheme.mono(10.5))
                        .monospacedDigit()
                        .foregroundStyle(MalmTheme.textMuted)
                        .lineLimit(1)
                }
            }

            Spacer(minLength: 8)

            if store.engineMode.isUp {
                PopoverPowerButton(
                    title: store.isRestartingEngine ? "Restarting" : (store.isManagingDaemon ? "Stop engine" : "External"),
                    icon: .stop,
                    primary: false,
                    disabled: !store.isManagingDaemon || store.isRestartingEngine
                ) {
                    store.stopEngine()
                }
            } else {
                PopoverPowerButton(
                    title: store.isRestartingEngine ? "Restarting" : (store.engineMode.isLoading ? "Starting" : "Start engine"),
                    icon: .play,
                    primary: true,
                    disabled: store.engineMode.isLoading || store.isRestartingEngine
                ) {
                    store.startEngine()
                }
            }
        }
        .padding(.horizontal, 13)
        .padding(.top, 13)
        .padding(.bottom, 12)
    }

    // MARK: - Running Body (Ready / Answering)

    private var runningBody: some View {
        let lastDecode: Double? = {
            if let r = latestRequest {
                return r.decodeTokS > 0 ? r.decodeTokS : nil
            }
            if let s = store.stats, s.decodeTokS > 0 { return s.decodeTokS }
            return nil
        }()
        let lastTTFT: Double? = {
            if let r = latestRequest {
                return r.ttftSeconds > 0 ? r.ttftSeconds : nil
            }
            if let s = store.stats, s.ttftMs > 0 { return s.ttftMs / 1000.0 }
            return nil
        }()
        let lastPrefill: Double? = {
            if let r = latestRequest {
                return r.prefillTokS > 0 ? r.prefillTokS : nil
            }
            if let s = store.stats, s.prefillTokS > 0 { return s.prefillTokS }
            return nil
        }()
        let acceptStr: String = {
            if let r = latestRequest {
                guard let pct = r.acceptPercent else { return "—" }
                if r.tokensPerStep > 0 {
                    return String(format: "%.0f%% · %.1f×", pct, r.tokensPerStep)
                }
                return String(format: "%.0f%%", pct)
            }
            if let s = store.stats, s.totalRequests > 0 {
                if let tps = s.tokensPerStep, tps > 0 {
                    return String(format: "%.0f%% · %.1f×", s.mtpAcceptRate * 100.0, tps)
                }
                return String(format: "%.0f%%", s.mtpAcceptRate * 100.0)
            }
            return "—"
        }()

        let speeds = store.recentDecodeSpeeds
        let peak = speeds.max() ?? 0
        let scaleMax = peak > 100 ? ceil(peak / 20.0) * 20.0 : 100.0

        let wsGiB = Double(store.workingSetMib) / 1024.0
        let memText: String = {
            if let a = store.allocatedMib {
                return String(format: "%.1f / %.1f GiB", Double(a) / 1024.0, wsGiB)
            }
            return String(format: "– / %.1f GiB", wsGiB)
        }()
        let memFrac: Double = {
            guard let a = store.allocatedMib, store.workingSetMib > 0 else { return 0 }
            return Double(a) / Double(store.workingSetMib)
        }()

        return VStack(alignment: .leading, spacing: 0) {
            if let act = store.liveActiveRequest {
                liveActivityCard(
                    act: act,
                    queued: store.queuedRequestsCount,
                    activeSlots: store.activeSlotsCount,
                    aggregateDecodeTokS: store.aggregateDecodeTokS
                )
                .padding(.bottom, 12)
            }

            HStack(alignment: .firstTextBaseline) {
                HStack(alignment: .firstTextBaseline, spacing: 4) {
                    Text(lastDecode.map { String(format: "%.1f", $0) } ?? "—")
                        .font(.system(size: 29, weight: .semibold))
                        .tracking(-1.2)
                        .monospacedDigit()
                        .foregroundStyle(MalmTheme.text)
                    Text("tok/s")
                        .font(MalmTheme.mono(11))
                        .foregroundStyle(MalmTheme.textMuted)
                }
                Spacer()
                Text("Last decode")
                    .font(MalmTheme.sans(10.5))
                    .foregroundStyle(MalmTheme.textFaint)
            }

            SmallDotBarChart(
                values: speeds,
                maxValue: scaleMax,
                viewBoxHeight: 63,
                gridLineCount: 5
            )
            .frame(height: 64)
            .padding(.top, 9)
            .padding(.bottom, 6)

            HStack {
                Text("Last 24 requests")
                Spacer()
                Text("0–\(Int(scaleMax)) tok/s")
                    .monospacedDigit()
            }
            .font(MalmTheme.mono(10))
            .foregroundStyle(MalmTheme.textAxis)

            VStack(spacing: 9) {
                PopoverPairRow(
                    label: "First token",
                    value: lastTTFT.map { String(format: "%.2f s", $0) } ?? "—"
                )
                PopoverPairRow(
                    label: "Prefill",
                    value: lastPrefill.map { String(format: "%.1f tok/s", $0) } ?? "—"
                )
                PopoverPairRow(label: "Drafts accepted", value: acceptStr)
                PopoverPairRow(label: "Drafter", value: store.drafterLabel)
                popoverContextRow
                PopoverPairRow(label: "Metal memory", value: memText)
            }
            .padding(.top, 14)

            MeterBar(fraction: memFrac, height: 4, gradient: true, popGradient: true)
                .padding(.top, 9)

            HStack(spacing: 6) {
                Text("API reasoning")
                    .font(MalmTheme.sans(11))
                    .foregroundStyle(MalmTheme.textPairLabel)
                    .lineLimit(1)
                Spacer(minLength: 6)
                PopoverReasoningSegment(
                    selection: store.activeServerDefaultReasoningEffort
                ) { effort in
                    store.updateServerDefaultReasoningEffort(effort)
                }
            }
            .padding(.top, 11)

            popoverModelVariantSection
                .padding(.top, 9)
        }
        .padding(.horizontal, 13)
        .padding(.bottom, 12)
    }

    @ViewBuilder
    private var popoverModelVariantSection: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 6) {
                Text("Model")
                    .font(MalmTheme.sans(11))
                    .foregroundStyle(MalmTheme.textPairLabel)
                    .lineLimit(1)
                Spacer(minLength: 6)
                PopoverModelVariantSegment(
                    selection: store.configuredModelVariant,
                    disabled: !store.canSwitchModelVariant
                ) { variant in
                    store.selectModelVariant(variant)
                }
            }
            .help(
                store.isConnected && !store.isManagingDaemon
                    ? "External engine running — restart with --variant heretic-v3"
                    : "Switch between Stock Qwen4 and uncensored Heretic v3 (~210 MB APFS delta)"
            )

            if store.isFetchingModelVariant {
                VStack(alignment: .leading, spacing: 4) {
                    Text(store.modelVariantFetchStatus ?? "Downloading Heretic v3…")
                        .font(MalmTheme.mono(10))
                        .foregroundStyle(MalmTheme.accentSoft)
                        .lineLimit(1)
                    if let frac = store.modelVariantFetchProgress {
                        MeterBar(fraction: frac, height: 3)
                    }
                }
            } else if store.needsRestartForModelVariant {
                HStack(spacing: 6) {
                    Text("Switch ready after reply")
                        .font(MalmTheme.sans(10))
                        .foregroundStyle(MalmTheme.accentSoft)
                    Spacer(minLength: 4)
                    Button("Restart") {
                        store.restartEngine()
                    }
                    .buttonStyle(.plain)
                    .focusEffectDisabled()
                    .font(MalmTheme.mono(10, .medium))
                    .foregroundStyle(MalmTheme.accentText)
                    .disabled(store.isRestartingEngine || store.engineMode.isLoading)
                    .pointingHandCursor(!(store.isRestartingEngine || store.engineMode.isLoading))
                }
            }
        }
    }

    @ViewBuilder
    private var popoverContextRow: some View {
        if store.needsRestartForContextCap {
            HStack(spacing: 6) {
                Text("Context")
                    .font(MalmTheme.sans(11))
                    .foregroundStyle(MalmTheme.textPairLabel)
                Spacer(minLength: 6)
                Button {
                    store.restartEngine()
                } label: {
                    Text("\(MalmStore.formatContextCapLabel(store.configuredCtx)) · restart")
                        .font(MalmTheme.mono(11))
                        .monospacedDigit()
                        .foregroundStyle(MalmTheme.accentText)
                        .lineLimit(1)
                }
                .buttonStyle(.plain)
                .focusEffectDisabled()
                .disabled(store.isRestartingEngine || store.engineMode.isLoading)
                .pointingHandCursor(!(store.isRestartingEngine || store.engineMode.isLoading))
                .help("Restart engine to apply \(MalmStore.formatContextCapLabel(store.configuredCtx)) context cap")
            }
        } else {
            PopoverPairRow(
                label: "Context",
                value: MalmStore.formatContextCapLabel(store.contextLimit)
            )
        }
    }

    private func liveActivityCard(
        act: EngineActiveRequest,
        queued: Int,
        activeSlots: Int,
        aggregateDecodeTokS: Double
    ) -> some View {
        let headline: String = {
            if activeSlots >= 2 {
                if aggregateDecodeTokS > 0 {
                    return String(format: "%d slots · %.0f tok/s", activeSlots, aggregateDecodeTokS)
                }
                return "\(activeSlots) active slots"
            }
            switch act.stage {
            case "waking":
                return "Waking GPU…"
            case "vision":
                return "Encoding vision…"
            case "prefill":
                if act.promptTokens > 0 {
                    return "Prefilling \(MalmTheme.formatCompactTokens(Int(act.promptTokens)))…"
                }
                return "Prefilling…"
            case "decoding":
                if act.liveDecodeTokS > 0 {
                    return String(format: "Decoding · %.0f tok/s", act.liveDecodeTokS)
                }
                return "Decoding…"
            default:
                return "Answering…"
            }
        }()

        var details: [String] = []
        if act.stage == "decoding" && act.outputTokens > 0 {
            details.append("\(MalmTheme.formatUInt64(act.outputTokens)) tok")
        }
        if act.cachedTokens > 0 {
            let src = MalmTheme.shortCacheSource(act.cacheSource) ?? "RAM"
            details.append("\(MalmTheme.formatCompactTokens(Int(act.cachedTokens))) \(src)")
        } else if act.promptTokens > 0 && act.stage != "prefill" {
            details.append("\(MalmTheme.formatCompactTokens(Int(act.promptTokens))) prompt")
        }
        if let drafter = MalmTheme.shortDrafterLabel(act.drafter) {
            details.append(drafter)
        }
        let detailLine = details.joined(separator: " · ")

        return VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 6) {
                Text(headline)
                    .font(MalmTheme.mono(11, .medium))
                    .monospacedDigit()
                    .foregroundStyle(MalmTheme.selectedRowText)
                    .lineLimit(1)
                Spacer(minLength: 6)
                if queued > 0 {
                    Text("\(queued) queued")
                        .font(MalmTheme.mono(10, .medium))
                        .monospacedDigit()
                        .foregroundStyle(MalmTheme.accentText)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 2)
                        .background(
                            RoundedRectangle(cornerRadius: 4, style: .continuous)
                                .fill(MalmTheme.amberBadgeBg)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 4, style: .continuous)
                                .strokeBorder(MalmTheme.amberBadgeBorder, lineWidth: 1)
                        )
                } else {
                    Text(activeSlots >= 2 ? "\(activeSlots)× LIVE" : "LIVE")
                        .font(MalmTheme.sans(9, .semibold))
                        .tracking(0.8)
                        .foregroundStyle(MalmTheme.accentText)
                }
            }

            if !detailLine.isEmpty {
                Text(detailLine)
                    .font(MalmTheme.mono(10))
                    .monospacedDigit()
                    .foregroundStyle(MalmTheme.textMuted)
                    .lineLimit(1)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .background(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .fill(MalmTheme.livePillBg)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .strokeBorder(MalmTheme.livePillBorder, lineWidth: 1)
        )
    }

    // MARK: - Stopped / Loading / Failed Body

    private var stoppedBody: some View {
        let modelSubline: String = {
            if let a = store.stats?.allocatedMib, a > 0 {
                return String(format: "%.1f GiB · Metal", Double(a) / 1024.0)
            }
            return "Metal"
        }()

        let noteText: String? = {
            switch store.engineMode {
            case .failed(let msg):
                return msg
            case .loading:
                if let sec = store.lastColdStartSeconds {
                    return String(format: "Last cold start took %.1f s.", sec)
                }
                return "Loading weights into unified memory…"
            default:
                if let sec = store.lastColdStartSeconds {
                    return String(format: "Last cold start took %.1f s.", sec)
                }
                return nil
            }
        }()

        let noteColor: Color = {
            if case .failed = store.engineMode { return MalmTheme.failedText }
            return MalmTheme.textPairLabel
        }()

        return VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 8) {
                    MalmIcon(kind: .mark, size: 15)
                        .foregroundStyle(MalmTheme.text)
                    Text(store.modelName)
                        .font(MalmTheme.sans(12, .medium))
                        .foregroundStyle(MalmTheme.text)
                        .lineLimit(1)
                }
                Text(modelSubline)
                    .font(MalmTheme.mono(10.5))
                    .foregroundStyle(MalmTheme.textMuted)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(10)
            .background(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(MalmTheme.popoverChip)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .strokeBorder(MalmTheme.popoverChipBorder, lineWidth: 1)
            )

            if let noteText {
                Text(noteText)
                    .font(MalmTheme.sans(11))
                    .lineSpacing(3)
                    .foregroundStyle(noteColor)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.top, 8)
            }

            if !store.engineMode.isLoading {
                popoverModelVariantSection
                    .padding(.top, 10)
            }
        }
        .padding(.horizontal, 13)
        .padding(.top, 4)
        .padding(.bottom, 13)
    }

    private var popoverSeparator: some View {
        Rectangle()
            .fill(MalmTheme.popoverSep)
            .frame(height: 1)
            .padding(.horizontal, 11)
    }

    // MARK: - Window Helpers

    private func dismissPopover() {
        dismiss()
        for win in NSApp.windows where win.isVisible && win.title != "Malm" && win is NSPanel {
            if win is NSOpenPanel || win is NSSavePanel { continue }
            let cls = NSStringFromClass(type(of: win))
            if cls.contains("MenuBarExtra") || cls.contains("Popover") {
                win.orderOut(nil)
            }
        }
    }

    private func openMainWindow(tab: AppTab) {
        store.selectedTab = tab
        dismissPopover()
        openWindow(id: "main")
        NSApp.activate(ignoringOtherApps: true)
    }
}

// MARK: - Popover Subcomponents

private struct PopoverPairRow: View {
    let label: String
    let value: String

    var body: some View {
        HStack(spacing: 6) {
            Text(label)
                .font(MalmTheme.sans(11))
                .foregroundStyle(MalmTheme.textPairLabel)
            Spacer(minLength: 6)
            Text(value)
                .font(MalmTheme.mono(11))
                .monospacedDigit()
                .foregroundStyle(MalmTheme.textPopoverValue)
        }
    }
}

private struct PopoverReasoningSegment: View {
    let selection: ReasoningEffort
    let onSelect: (ReasoningEffort) -> Void

    var body: some View {
        HStack(spacing: 2) {
            ForEach(ReasoningEffort.allCases) { effort in
                let active = selection == effort
                Button {
                    onSelect(effort)
                } label: {
                    Text(effort.label)
                        .font(MalmTheme.sans(10, active ? .medium : .regular))
                        .foregroundStyle(active ? MalmTheme.thinkingSelectedText : MalmTheme.textMuted)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 3)
                        .background(
                            RoundedRectangle(cornerRadius: 3.5, style: .continuous)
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
            RoundedRectangle(cornerRadius: 5, style: .continuous)
                .fill(MalmTheme.popoverChip)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 5, style: .continuous)
                .strokeBorder(MalmTheme.popoverChipBorder, lineWidth: 1)
        )
    }
}

private struct PopoverModelVariantSegment: View {
    let selection: ModelVariant
    let disabled: Bool
    let onSelect: (ModelVariant) -> Void

    var body: some View {
        HStack(spacing: 2) {
            ForEach(ModelVariant.allCases) { variant in
                let active = selection == variant
                Button {
                    onSelect(variant)
                } label: {
                    Text(variant == .hereticV3 ? "Heretic" : "Stock")
                        .font(MalmTheme.sans(10, active ? .medium : .regular))
                        .foregroundStyle(
                            active
                                ? (variant == .hereticV3 ? MalmTheme.accentText : MalmTheme.thinkingSelectedText)
                                : MalmTheme.textMuted
                        )
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(
                            RoundedRectangle(cornerRadius: 3.5, style: .continuous)
                                .fill(
                                    active
                                        ? (variant == .hereticV3 ? MalmTheme.amberBadgeBg : MalmTheme.thinkingSelectedBg)
                                        : Color.clear
                                )
                        )
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .focusEffectDisabled()
                .disabled(disabled)
                .pointingHandCursor(!disabled)
            }
        }
        .padding(2)
        .background(
            RoundedRectangle(cornerRadius: 5, style: .continuous)
                .fill(MalmTheme.popoverChip)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 5, style: .continuous)
                .strokeBorder(MalmTheme.popoverChipBorder, lineWidth: 1)
        )
        .opacity(disabled ? 0.45 : 1)
    }
}

private struct PopoverPowerButton: View {
    let title: String
    let icon: MalmIconKind
    let primary: Bool
    let disabled: Bool
    let action: () -> Void
    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                MalmIcon(kind: icon, size: 9.5)
                Text(title)
                    .font(MalmTheme.sans(11, primary ? .semibold : .medium))
            }
            .foregroundStyle(primary ? MalmTheme.accentInk : MalmTheme.textControl)
            .padding(.horizontal, 9)
            .padding(.vertical, 5.5)
            .background(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .fill(
                        primary
                            ? (hovering && !disabled ? MalmTheme.accentHover : MalmTheme.accent)
                            : (hovering && !disabled ? MalmTheme.popoverControlHover : MalmTheme.popoverControl)
                    )
            )
            .overlay(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .strokeBorder(
                        primary ? MalmTheme.accentHover : MalmTheme.popoverControlBorder,
                        lineWidth: 1
                    )
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .disabled(disabled)
        .opacity(disabled ? 0.45 : 1)
        .pointingHandCursor(!disabled)
        .onHover { hovering = $0 }
    }
}

private struct PopoverCommandRow: View {
    let title: String
    let icon: MalmIconKind
    let shortcut: String
    let action: () -> Void

    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 9) {
                MalmIcon(kind: icon, size: 14)
                    .foregroundStyle(hovering ? Color.white : MalmTheme.textLabel)
                Text(title)
                    .font(MalmTheme.sans(11.5))
                    .foregroundStyle(hovering ? Color.white : MalmTheme.textControl)
                Spacer(minLength: 8)
                Text(shortcut)
                    .font(MalmTheme.sans(11))
                    .foregroundStyle(hovering ? Color.white : MalmTheme.textFaint)
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 7)
            .background(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .fill(hovering ? MalmTheme.popoverHoverBg : Color.clear)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .pointingHandCursor()
        .onHover { hovering = $0 }
    }
}
