import AppKit
import SwiftUI

struct MenuBarView: View {
    @Bindable var store: MalmStore
    @Environment(\.openWindow) private var openWindow
    @Environment(\.dismiss) private var dismiss
    @State private var copiedURL = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            Divider()
            statsGrid
            if let err = store.lastError {
                Text(err)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .lineLimit(2)
            }
            Divider()
            actions
        }
        .padding(14)
        .frame(width: 300)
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
                .frame(width: 9, height: 9)
            VStack(alignment: .leading, spacing: 1) {
                Text("Malm")
                    .font(.headline)
                Text(store.stats?.model ?? "qwen4-35b-a3b")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            if let s = store.stats, store.isConnected {
                Text(s.backend)
                    .font(.caption2.monospaced())
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(.quaternary, in: Capsule())
            } else {
                Text("offline")
                    .font(.caption2.monospaced())
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var statsGrid: some View {
        let s = store.stats
        return Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 8) {
            GridRow {
                metricCell("Decode", value: s.map { String(format: "%.1f t/s", $0.decodeTokS) } ?? "—")
                metricCell("TTFT", value: s.map { String(format: "%.1f ms", $0.ttftMs) } ?? "—")
            }
            GridRow {
                metricCell("GPU", value: s?.gpuName ?? "Apple M2 Max")
                metricCell("Working Set", value: s.map { String(format: "%.1f GiB", Double($0.workingSetMib) / 1024.0) } ?? "—")
            }
            GridRow {
                metricCell("Engram Hit", value: s.map { String(format: "%.0f%%", $0.engramHitRate * 100.0) } ?? "—")
                metricCell("MTP Accept", value: s.map { String(format: "%.2fx", $0.mtpAcceptRate) } ?? "—")
            }
            GridRow {
                metricCell("Requests", value: s.map { "\($0.totalRequests)" } ?? "0")
                metricCell("Tokens", value: s.map { "\($0.totalTokens)" } ?? "0")
            }
        }
    }

    private func metricCell(_ title: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.callout.monospacedDigit().weight(.medium))
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var engineButtonTitle: String {
        if store.isManagingDaemon { return "Stop Engine" }
        if store.isConnected { return "External Engine" }
        return "Start Engine"
    }

    private var engineButtonIcon: String {
        if store.isManagingDaemon { return "stop.fill" }
        if store.isConnected { return "server.rack" }
        return "play.fill"
    }

    private var actions: some View {
        VStack(spacing: 6) {
            Button {
                openChatWindow()
            } label: {
                Label("Open Chat", systemImage: "bubble.left.and.bubble.right")
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .buttonStyle(.borderedProminent)

            HStack(spacing: 8) {
                Button {
                    store.toggleDaemon()
                } label: {
                    Label(engineButtonTitle, systemImage: engineButtonIcon)
                        .frame(maxWidth: .infinity)
                }
                .disabled(store.isConnected && !store.isManagingDaemon)

                Button {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString("http://127.0.0.1:7420/v1", forType: .string)
                    copiedURL = true
                    Task {
                        try? await Task.sleep(for: .seconds(1.5))
                        copiedURL = false
                    }
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: copiedURL ? "checkmark" : "doc.on.doc")
                        if copiedURL {
                            Text("Copied")
                                .font(.caption)
                        }
                    }
                    .foregroundStyle(copiedURL ? .green : .primary)
                }
                .help("Copy OpenAI API Base URL (http://127.0.0.1:7420/v1)")
            }

            HStack {
                Text("127.0.0.1:7420/v1")
                    .font(.caption2.monospaced())
                    .foregroundStyle(.secondary)
                Spacer()
                Button("Quit") {
                    store.shutdownOwnedDaemon()
                    NSApp.terminate(nil)
                }
                .buttonStyle(.plain)
                .font(.caption)
                .foregroundStyle(.secondary)
            }
            .padding(.top, 2)
        }
    }

    private func openChatWindow() {
        dismiss()
        for win in NSApp.windows where win.isVisible && win.title != "Malm" && win is NSPanel {
            win.orderOut(nil)
        }
        openWindow(id: "chat")
        NSApp.activate(ignoringOtherApps: true)
    }

    private var statusColor: Color {
        if !store.isConnected { return .gray }
        if store.isGenerating || store.stats?.status == "generating" { return .orange }
        return .green
    }
}
