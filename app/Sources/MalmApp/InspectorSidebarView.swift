import AppKit
import SwiftUI

/// Collapsible right-hand inspector showing live Metal engine, memory, cache, and session stats beside chat.
struct InspectorSidebarView: View {
    @Bindable var store: MalmStore
    @AppStorage("malm.systemPrompt") private var systemPrompt = ""
    @AppStorage("malm.settingsSection") private var selectedSettingsSection = SettingsSection.prompt.rawValue
    @Environment(\.openSettings) private var openSettings

    @State private var copiedURL = false

    private var stats: EngineStats? { store.stats }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                throughputSection
                memorySection
                sessionSection
                engineSection
                systemPromptSection
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 14)
        }
        .frame(width: MalmTheme.inspectorWidth)
        .background(MalmTheme.page)
    }

    // MARK: - Throughput

    private var throughputSection: some View {
        InspectorSection(title: "Throughput") {
            VStack(alignment: .leading, spacing: 10) {
                LazyVGrid(columns: [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10)], alignment: .leading, spacing: 10) {
                    StatTile(
                        label: "Decode",
                        value: stats.map { String(format: "%.1f t/s", $0.decodeTokS) } ?? "—"
                    )
                    StatTile(
                        label: "Prefill",
                        value: stats.map { $0.prefillTokS > 0 ? String(format: "%.1f t/s", $0.prefillTokS) : "—" } ?? "—"
                    )
                    StatTile(
                        label: "TTFT",
                        value: stats.map { $0.ttftMs > 0 ? MalmTheme.formatLatencyMs($0.ttftMs) : "—" } ?? "—"
                    )
                    StatTile(
                        label: "MTP Accept",
                        value: stats.map { String(format: "%.2fx", $0.mtpAcceptRate) } ?? "—"
                    )
                }

                if store.decodeHistory.count >= 2 {
                    ThroughputSparkline(samples: store.decodeHistory)
                        .frame(height: 28)
                        .padding(.top, 2)
                }
            }
        }
    }

    // MARK: - Memory & Cache

    private var memorySection: some View {
        InspectorSection(title: "Memory & Cache") {
            VStack(alignment: .leading, spacing: 11) {
                VStack(alignment: .leading, spacing: 5) {
                    HStack {
                        Text("Working Set")
                            .font(MalmTheme.sans(11))
                            .foregroundStyle(MalmTheme.muted)
                        Spacer()
                        if let s = stats {
                            Text("\(MalmTheme.formatGiB(mib: s.workingSetMib)) / \(MalmTheme.formatGiB(mib: store.hostMemoryMib))")
                                .font(MalmTheme.mono(11, .medium))
                                .foregroundStyle(MalmTheme.text)
                        } else {
                            Text("—")
                                .font(MalmTheme.mono(11))
                                .foregroundStyle(MalmTheme.muted)
                        }
                    }

                    ProgressBar(
                        fraction: stats.map {
                            Double($0.workingSetMib) / Double(max(store.hostMemoryMib, 1))
                        } ?? 0
                    )
                }

                VStack(alignment: .leading, spacing: 5) {
                    HStack {
                        Text("Engram Hit Rate")
                            .font(MalmTheme.sans(11))
                            .foregroundStyle(MalmTheme.muted)
                        Spacer()
                        Text(stats.map { String(format: "%.0f%%", $0.engramHitRate * 100.0) } ?? "—")
                            .font(MalmTheme.mono(11, .medium))
                            .foregroundStyle(MalmTheme.text)
                    }

                    ProgressBar(fraction: stats?.engramHitRate ?? 0)
                }

                KeyValueRow(
                    label: "Max Metal Buffer",
                    value: stats.map { MalmTheme.formatGiB(mib: $0.maxBufferMib) } ?? "—"
                )
            }
        }
    }

    // MARK: - Session & Lifetime Counters

    private var sessionSection: some View {
        InspectorSection(title: "Session") {
            VStack(spacing: 6) {
                KeyValueRow(label: "Chat Turns", value: "\(store.sessionTurns)")
                KeyValueRow(label: "Session Tokens", value: "\(store.sessionOutputTokens)")
                KeyValueRow(
                    label: "Avg Decode",
                    value: store.sessionAvgTokS.map { String(format: "%.1f t/s", $0) } ?? "—"
                )
                KeyValueRow(
                    label: "Avg TTFT",
                    value: store.sessionAvgTtftMs.map { MalmTheme.formatLatencyMs($0) } ?? "—"
                )
                Rectangle().fill(MalmTheme.rule).frame(height: 1).padding(.vertical, 2)
                KeyValueRow(label: "Engine Requests", value: stats.map { "\($0.totalRequests)" } ?? "0")
                KeyValueRow(label: "Engine Tokens", value: stats.map { "\($0.totalTokens)" } ?? "0")
            }
        }
    }

    // MARK: - Engine

    private var engineSection: some View {
        InspectorSection(title: "Engine") {
            VStack(spacing: 6) {
                KeyValueRow(
                    label: "Status",
                    value: store.isConnected ? (stats?.status ?? "ready") : "offline",
                    valueColor: store.isConnected ? MalmTheme.online : MalmTheme.muted
                )
                KeyValueRow(label: "Backend", value: stats?.backend ?? "—")
                KeyValueRow(label: "GPU", value: stats?.gpuName ?? "Apple M2 Max")
                KeyValueRow(
                    label: "Vision",
                    value: stats?.visionReady == true ? "ready" : "not wired",
                    valueColor: stats?.visionReady == true ? MalmTheme.online : MalmTheme.muted
                )

                Rectangle().fill(MalmTheme.rule).frame(height: 1).padding(.vertical, 2)

                HStack(spacing: 6) {
                    Text(verbatim: "127.0.0.1:7420/v1")
                        .font(MalmTheme.mono(10.5))
                        .foregroundStyle(MalmTheme.muted)
                        .lineLimit(1)
                    Spacer()
                    Button(copiedURL ? "Copied" : "Copy") {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString("http://127.0.0.1:7420/v1", forType: .string)
                        copiedURL = true
                        Task {
                            try? await Task.sleep(for: .seconds(1.5))
                            copiedURL = false
                        }
                    }
                    .buttonStyle(.plain)
                    .font(MalmTheme.sans(11, .medium))
                    .foregroundStyle(copiedURL ? MalmTheme.online : MalmTheme.text2)
                }

                Button {
                    store.toggleDaemon()
                } label: {
                    Text(engineButtonTitle)
                        .font(MalmTheme.sans(11.5, .medium))
                        .foregroundStyle(store.isConnected && !store.isManagingDaemon ? MalmTheme.muted : MalmTheme.text)
                        .frame(maxWidth: .infinity)
                        .frame(height: 26)
                        .background(MalmTheme.raised, in: RoundedRectangle(cornerRadius: MalmTheme.radiusChip, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: MalmTheme.radiusChip, style: .continuous)
                                .strokeBorder(MalmTheme.border, lineWidth: 1)
                        )
                }
                .buttonStyle(.plain)
                .focusEffectDisabled()
                .disabled(store.isConnected && !store.isManagingDaemon)
                .padding(.top, 4)
            }
        }
    }

    // MARK: - System Prompt Summary

    private var systemPromptSection: some View {
        InspectorSection(
            title: "System Prompt",
            actionTitle: "Edit…"
        ) {
            selectedSettingsSection = SettingsSection.prompt.rawValue
            NSApp.activate(ignoringOtherApps: true)
            openSettings()
        } content: {
            let trimmed = systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty {
                Text("None configured.")
                    .font(MalmTheme.sans(11.5))
                    .foregroundStyle(MalmTheme.muted)
            } else {
                Text(trimmed)
                    .font(MalmTheme.sans(11.5))
                    .foregroundStyle(MalmTheme.text2)
                    .lineLimit(4)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    private var engineButtonTitle: String {
        if store.isManagingDaemon { return "Stop Engine" }
        if store.isConnected { return "External Engine" }
        return "Start Engine"
    }
}

// MARK: - Inspector Subcomponents

private struct InspectorSection<Content: View>: View {
    let title: String
    var actionTitle: String? = nil
    var action: (() -> Void)? = nil
    @ViewBuilder let content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack {
                Text(title)
                    .font(MalmTheme.sans(11, .semibold))
                    .foregroundStyle(MalmTheme.muted)
                Spacer()
                if let actionTitle, let action {
                    Button(actionTitle, action: action)
                        .buttonStyle(.plain)
                        .font(MalmTheme.sans(11, .medium))
                        .foregroundStyle(MalmTheme.text2)
                }
            }
            .padding(.horizontal, 2)

            VStack(alignment: .leading, spacing: 0) {
                content
            }
            .padding(11)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(MalmTheme.card, in: RoundedRectangle(cornerRadius: MalmTheme.radiusRow, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: MalmTheme.radiusRow, style: .continuous)
                    .strokeBorder(MalmTheme.border, lineWidth: 1)
            )
        }
    }
}

private struct StatTile: View {
    let label: String
    let value: String

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(MalmTheme.sans(10.5))
                .foregroundStyle(MalmTheme.muted)
            Text(value)
                .font(MalmTheme.mono(12.5, .medium))
                .foregroundStyle(MalmTheme.text)
                .lineLimit(1)
        }
    }
}

private struct KeyValueRow: View {
    let label: String
    let value: String
    var valueColor: Color = MalmTheme.text

    var body: some View {
        HStack(spacing: 8) {
            Text(label)
                .font(MalmTheme.sans(11))
                .foregroundStyle(MalmTheme.muted)
                .lineLimit(1)
            Spacer(minLength: 8)
            Text(value)
                .font(MalmTheme.mono(11))
                .foregroundStyle(valueColor)
                .lineLimit(1)
                .truncationMode(.middle)
        }
    }
}

private struct ProgressBar: View {
    let fraction: Double

    private var clamped: Double {
        min(max(fraction, 0), 1)
    }

    var body: some View {
        GeometryReader { geo in
            ZStack(alignment: .leading) {
                Capsule()
                    .fill(MalmTheme.raised)
                Capsule()
                    .fill(MalmTheme.text2)
                    .frame(width: max(0, geo.size.width * clamped))
            }
        }
        .frame(height: 4)
    }
}

private struct ThroughputSparkline: View {
    let samples: [Double]

    var body: some View {
        GeometryReader { geo in
            let maxVal = max(samples.max() ?? 1, 1)
            let minVal = min(samples.min() ?? 0, maxVal * 0.6)
            let span = max(maxVal - minVal, 1)

            Path { path in
                for (i, val) in samples.enumerated() {
                    let x = samples.count > 1
                        ? CGFloat(i) / CGFloat(samples.count - 1) * geo.size.width
                        : geo.size.width
                    let y = geo.size.height - CGFloat((val - minVal) / span) * (geo.size.height - 4) - 2
                    if i == 0 {
                        path.move(to: CGPoint(x: x, y: y))
                    } else {
                        path.addLine(to: CGPoint(x: x, y: y))
                    }
                }
            }
            .stroke(MalmTheme.text2, style: StrokeStyle(lineWidth: 1.4, lineCap: .round, lineJoin: .round))
        }
    }
}
