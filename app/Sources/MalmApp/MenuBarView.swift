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
            }
            .padding(5)

            popoverSeparator

            VStack(spacing: 1) {
                PopoverCommandRow(
                    title: copiedURL ? "API URL copied" : "Copy API URL",
                    icon: .copy,
                    shortcut: "⌘⇧C"
                ) {
                    store.copyAPIURL()
                    copiedURL = true
                    Task {
                        try? await Task.sleep(for: .seconds(1.5))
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
            title = "Answering"
            subtitle = String(format: "%.1f s elapsed", store.answeringElapsedSeconds)
        case .ready:
            if store.isGenerating {
                title = "Answering"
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
                VStack(alignment: .leading, spacing: 4) {
                    Text(title)
                        .font(MalmTheme.sans(12, .semibold))
                        .foregroundStyle(MalmTheme.text)
                        .lineLimit(1)
                    Text(subtitle)
                        .font(MalmTheme.mono(10))
                        .monospacedDigit()
                        .foregroundStyle(Color(hex: 0x888582))
                        .lineLimit(1)
                }
            }

            Spacer(minLength: 8)

            if store.engineMode.isUp {
                PopoverPowerButton(
                    title: store.isManagingDaemon ? "Stop engine" : "External",
                    icon: .stop,
                    primary: false,
                    disabled: !store.isManagingDaemon
                ) {
                    store.stopEngine()
                }
            } else {
                PopoverPowerButton(
                    title: store.engineMode.isLoading ? "Starting" : "Start engine",
                    icon: .play,
                    primary: true,
                    disabled: store.engineMode.isLoading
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
            if let r = latestRequest, r.decodeTokS > 0 { return r.decodeTokS }
            if let s = store.stats, s.decodeTokS > 0 { return s.decodeTokS }
            return nil
        }()
        let lastTTFT: Double? = {
            if let r = latestRequest, r.ttftSeconds > 0 { return r.ttftSeconds }
            if let s = store.stats, s.ttftMs > 0 { return s.ttftMs / 1000.0 }
            return nil
        }()
        let lastPrefill: Double? = {
            if let r = latestRequest, r.prefillTokS > 0 { return r.prefillTokS }
            if let s = store.stats, s.prefillTokS > 0 { return s.prefillTokS }
            return nil
        }()
        let acceptStr: String = {
            if let r = latestRequest {
                return r.acceptPercent.map { String(format: "%.0f%%", $0) } ?? "Off"
            }
            if let s = store.stats, s.totalRequests > 0 {
                return String(format: "%.0f%%", s.mtpAcceptRate * 100.0)
            }
            return "–"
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
            HStack(alignment: .firstTextBaseline) {
                HStack(alignment: .firstTextBaseline, spacing: 4) {
                    Text(lastDecode.map { String(format: "%.1f", $0) } ?? "–")
                        .font(.system(size: 29, weight: .semibold))
                        .tracking(-1.2)
                        .monospacedDigit()
                        .foregroundStyle(MalmTheme.text)
                    Text("tok/s")
                        .font(MalmTheme.mono(11))
                        .foregroundStyle(Color(hex: 0x999590))
                }
                Spacer()
                Text("Last decode")
                    .font(MalmTheme.sans(10))
                    .foregroundStyle(Color(hex: 0x777471))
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
            }
            .font(MalmTheme.mono(9))
            .foregroundStyle(Color(hex: 0x797572))

            VStack(spacing: 9) {
                PopoverPairRow(
                    label: "First token",
                    value: lastTTFT.map { String(format: "%.2f s", $0) } ?? "–"
                )
                PopoverPairRow(
                    label: "Prefill",
                    value: lastPrefill.map { String(format: "%.1f tok/s", $0) } ?? "–"
                )
                PopoverPairRow(label: "Drafts accepted", value: acceptStr)
                PopoverPairRow(label: "Metal memory", value: memText)
            }
            .padding(.top, 15)

            MeterBar(fraction: memFrac, height: 4, gradient: true, popGradient: true)
                .padding(.top, 9)
        }
        .padding(.horizontal, 13)
        .padding(.bottom, 12)
    }

    // MARK: - Stopped / Loading / Failed Body

    private var stoppedBody: some View {
        let modelSubline: String = {
            if let a = store.stats?.allocatedMib, a > 0 {
                return String(format: "%.1f GiB · Metal", Double(a) / 1024.0)
            }
            return "Metal"
        }()

        let coldStartSuffix: String = {
            guard let sec = store.lastColdStartSeconds else { return "" }
            return String(format: " Last cold start took %.1f seconds.", sec)
        }()

        let noteText: String
        let noteColor: Color
        switch store.engineMode {
        case .failed(let msg):
            noteText = msg
            noteColor = MalmTheme.failedText
        case .loading:
            noteText = "Loading the model into memory.\(coldStartSuffix)"
            noteColor = Color(hex: 0x96928E)
        default:
            noteText = "Starting loads the model into memory.\(coldStartSuffix)"
            noteColor = Color(hex: 0x96928E)
        }

        return VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    MalmIcon(kind: .mark, size: 15)
                        .foregroundStyle(MalmTheme.text)
                    Text(store.modelName)
                        .font(MalmTheme.sans(12, .medium))
                        .foregroundStyle(Color(hex: 0xE2DFDB))
                        .lineLimit(1)
                }
                Text(modelSubline)
                    .font(MalmTheme.mono(10))
                    .foregroundStyle(Color(hex: 0x888582))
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

            Text(noteText)
                .font(MalmTheme.sans(11))
                .lineSpacing(3.5)
                .foregroundStyle(noteColor)
                .fixedSize(horizontal: false, vertical: true)
                .padding(.top, 8)
        }
        .padding(.horizontal, 13)
        .padding(.top, 4)
        .padding(.bottom, 14)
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
            win.orderOut(nil)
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
                .foregroundStyle(Color(hex: 0x96928E))
            Spacer(minLength: 6)
            Text(value)
                .font(MalmTheme.mono(11))
                .monospacedDigit()
                .foregroundStyle(MalmTheme.textPopoverValue)
        }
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
                MalmIcon(kind: icon, size: 9)
                Text(title)
                    .font(MalmTheme.sans(10, primary ? .semibold : .regular))
            }
            .foregroundStyle(primary ? Color(hex: 0x241005) : Color(hex: 0xD7D4D0))
            .padding(.horizontal, 8)
            .padding(.vertical, 5)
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
                        primary ? Color(hex: 0xFF974F) : MalmTheme.popoverControlBorder,
                        lineWidth: 1
                    )
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .disabled(disabled)
        .opacity(disabled ? 0.45 : 1)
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
                    .foregroundStyle(hovering ? Color.white : Color(hex: 0x96938F))
                Text(title)
                    .font(MalmTheme.sans(11.5))
                    .foregroundStyle(hovering ? Color.white : Color(hex: 0xD9D6D2))
                Spacer(minLength: 8)
                Text(shortcut)
                    .font(MalmTheme.sans(11))
                    .foregroundStyle(hovering ? Color.white : Color(hex: 0x777471))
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
        .onHover { hovering = $0 }
    }
}
