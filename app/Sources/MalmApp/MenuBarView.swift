import AppKit
import SwiftUI

/// Compact menubar popover modeled on Space Left & Memory Left's native MenuRow layout.
struct MenuBarView: View {
    @Bindable var store: MalmStore
    @Environment(\.openWindow) private var openWindow
    @Environment(\.openSettings) private var openSettings
    @Environment(\.dismiss) private var dismiss
    @State private var copiedURL = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            header
                .padding(.horizontal, 14)
                .padding(.top, 12)
                .padding(.bottom, 10)

            Divider()

            metricsGrid
                .padding(.horizontal, 14)
                .padding(.vertical, 10)

            if let err = store.lastError {
                Text(err)
                    .font(.system(size: 11))
                    .foregroundStyle(.red)
                    .lineLimit(2)
                    .padding(.horizontal, 14)
                    .padding(.bottom, 8)
            }

            Divider()

            VStack(spacing: 0) {
                MenuBarRow(title: "Open Chat") {
                    openChatWindow()
                }

                MenuBarRow(
                    title: engineActionTitle,
                    trailing: store.isConnected && !store.isManagingDaemon ? "External" : nil,
                    disabled: store.isConnected && !store.isManagingDaemon
                ) {
                    store.toggleDaemon()
                }

                MenuBarRow(
                    title: "Copy API URL",
                    trailing: copiedURL ? "Copied" : "127.0.0.1:7420",
                    trailingMonospaced: !copiedURL
                ) {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString("http://127.0.0.1:7420/v1", forType: .string)
                    copiedURL = true
                    Task {
                        try? await Task.sleep(for: .seconds(1.5))
                        copiedURL = false
                    }
                }

                MenuBarRow(title: "Settings…", trailing: "⌘,") {
                    openSettingsWindow()
                }
                .keyboardShortcut(",")
            }
            .padding(.vertical, 4)

            Divider()

            VStack(spacing: 0) {
                MenuBarRow(title: "Quit", trailing: "⌘Q") {
                    store.shutdownOwnedDaemon()
                    NSApp.terminate(nil)
                }
                .keyboardShortcut("q")
            }
            .padding(.vertical, 4)
        }
        .frame(width: 268)
        .onAppear {
            store.setPopoverVisible(true)
        }
        .onDisappear {
            store.setPopoverVisible(false)
        }
    }

    private var header: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(statusColor)
                .frame(width: 8, height: 8)
            VStack(alignment: .leading, spacing: 1) {
                Text("Malm")
                    .font(.system(size: 13, weight: .semibold))
                Text(store.stats?.model ?? "qwen4-35b-a3b")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            Spacer(minLength: 8)
            Text(store.isConnected ? (store.stats?.backend ?? "ready") : "offline")
                .font(.system(size: 10.5, design: .monospaced))
                .foregroundStyle(.secondary)
        }
    }

    private var metricsGrid: some View {
        let s = store.stats
        return Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 8) {
            GridRow {
                metricCell("Decode", value: s.map { String(format: "%.1f t/s", $0.decodeTokS) } ?? "—")
                metricCell("TTFT", value: s.map { $0.ttftMs > 0 ? MalmTheme.formatLatencyMs($0.ttftMs) : "—" } ?? "—")
            }
            GridRow {
                metricCell("Working Set", value: s.map { MalmTheme.formatGiB(mib: $0.workingSetMib) } ?? "—")
                metricCell("Engram Hit", value: s.map { String(format: "%.0f%%", $0.engramHitRate * 100.0) } ?? "—")
            }
        }
    }

    private func metricCell(_ title: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(value)
                .font(.system(size: 13, weight: .semibold))
                .monospacedDigit()
                .lineLimit(1)
            Text(title)
                .font(.system(size: 10.5))
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var engineActionTitle: String {
        if store.isManagingDaemon { return "Stop Engine" }
        if store.isConnected { return "Engine Running" }
        return "Start Engine"
    }

    private func dismissPopover() {
        dismiss()
        for win in NSApp.windows where win.isVisible && win.title != "Malm" && win is NSPanel {
            win.orderOut(nil)
        }
    }

    private func openChatWindow() {
        dismissPopover()
        openWindow(id: "chat")
        NSApp.activate(ignoringOtherApps: true)
    }

    private func openSettingsWindow() {
        dismissPopover()
        NSApp.activate(ignoringOtherApps: true)
        openSettings()
    }

    private var statusColor: Color {
        if !store.isConnected { return .gray }
        if store.isGenerating || store.stats?.status == "generating" { return .orange }
        return .green
    }
}

private struct MenuBarRow: View {
    let title: String
    var trailing: String? = nil
    var trailingMonospaced: Bool = false
    var disabled: Bool = false
    let action: () -> Void

    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                Text(title)
                    .lineLimit(1)
                Spacer(minLength: 8)
                if let trailing {
                    Text(trailing)
                        .font(trailingMonospaced ? .system(size: 11, design: .monospaced) : .system(size: 12))
                        .foregroundStyle(hovering && !disabled ? Color.white.opacity(0.85) : Color.secondary)
                        .lineLimit(1)
                }
            }
            .font(.system(size: 13))
            .padding(.horizontal, 10)
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity)
            .background(
                RoundedRectangle(cornerRadius: 4)
                    .fill(hovering && !disabled ? Color.accentColor : Color.clear)
            )
            .foregroundStyle(disabled ? Color.secondary : (hovering ? Color.white : Color.primary))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .disabled(disabled)
        .onHover { hovering = $0 }
        .padding(.horizontal, 5)
    }
}
