import AppKit
import SwiftUI

enum SettingsSection: String, CaseIterable, Identifiable {
    case prompt
    case inference
    case engine
    case appearance

    var id: String { rawValue }

    var title: String {
        switch self {
        case .prompt: "Prompt"
        case .inference: "Inference"
        case .engine: "Engine"
        case .appearance: "Appearance"
        }
    }

    var systemImage: String {
        switch self {
        case .prompt: "text.alignleft"
        case .inference: "slider.horizontal.3"
        case .engine: "cpu"
        case .appearance: "circle.lefthalf.filled"
        }
    }
}

/// Two-column settings window modeled on ../helge-browser's SettingsPage, SettingsNavigation, Card, and SettingsRow.
struct SettingsView: View {
    @Bindable var store: MalmStore
    @AppStorage("malm.settingsSection") private var selectedSectionRaw = SettingsSection.prompt.rawValue
    @AppStorage("malm.systemPrompt") private var systemPrompt = ""
    @AppStorage("malm.reasoningEffort") private var reasoningEffortRaw = ReasoningEffort.off.rawValue
    @AppStorage("malm.showMetricsAlways") private var showMetricsAlways = false
    @AppStorage("malm.showInspector") private var showInspector = true
    @AppStorage("malm.colorMode") private var colorModeRaw = ColorMode.system.rawValue

    @State private var copiedEndpoint = false

    private var selectedSection: SettingsSection {
        SettingsSection(rawValue: selectedSectionRaw) ?? .prompt
    }

    var body: some View {
        HStack(spacing: 0) {
            navigationColumn
            Rectangle().fill(MalmTheme.border).frame(width: 1)
            contentColumn
        }
        .background(MalmTheme.page)
        .frame(width: 760, height: 520)
    }

    // MARK: - Left Navigation (SettingsNavigation)

    private var navigationColumn: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text("Settings")
                .font(MalmTheme.sans(14, .semibold))
                .foregroundStyle(MalmTheme.text)
                .padding(.horizontal, 12)
                .padding(.bottom, 12)

            VStack(spacing: 3) {
                ForEach(SettingsSection.allCases) { section in
                    SettingsNavItem(
                        title: section.title,
                        systemImage: section.systemImage,
                        selected: section == selectedSection
                    ) {
                        selectedSectionRaw = section.rawValue
                    }
                }
            }

            Spacer(minLength: 0)
        }
        .padding(.horizontal, 16)
        .padding(.top, 24)
        .padding(.bottom, 16)
        .frame(width: 196, alignment: .leading)
        .background(MalmTheme.page)
    }

    // MARK: - Right Content Column (SettingsColumn)

    private var contentColumn: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 26) {
                Text(selectedSection.title)
                    .font(MalmTheme.sans(22, .semibold))
                    .foregroundStyle(MalmTheme.text)

                switch selectedSection {
                case .prompt:
                    promptContent
                case .inference:
                    inferenceContent
                case .engine:
                    engineContent
                case .appearance:
                    appearanceContent
                }
            }
            .frame(maxWidth: 520, alignment: .leading)
            .padding(.horizontal, 32)
            .padding(.top, 24)
            .padding(.bottom, 32)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .background(MalmTheme.page)
    }

    // MARK: - Prompt Section

    private var promptContent: some View {
        VStack(alignment: .leading, spacing: 24) {
            SettingsGroup(title: "System Prompt") {
                VStack(alignment: .leading, spacing: 10) {
                    HStack(alignment: .firstTextBaseline) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Instructions")
                                .font(MalmTheme.sans(13, .semibold))
                                .foregroundStyle(MalmTheme.text)
                            Text("Prepended as the system message on every chat request.")
                                .font(MalmTheme.sans(11.5))
                                .foregroundStyle(MalmTheme.text2)
                        }
                        Spacer()
                        if !systemPrompt.isEmpty {
                            Button("Clear") {
                                systemPrompt = ""
                            }
                            .buttonStyle(.plain)
                            .font(MalmTheme.sans(11.5, .medium))
                            .foregroundStyle(MalmTheme.muted)
                        }
                    }

                    ZStack(alignment: .topLeading) {
                        TextEditor(text: $systemPrompt)
                            .font(MalmTheme.sans(12.5))
                            .foregroundStyle(MalmTheme.text)
                            .scrollContentBackground(.hidden)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 6)
                            .frame(minHeight: 150, maxHeight: 220)

                        if systemPrompt.isEmpty {
                            Text("Enter system instructions…")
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
                            .strokeBorder(MalmTheme.border, lineWidth: 1)
                    )

                    HStack {
                        let chars = systemPrompt.count
                        let approxTok = (chars + 3) / 4
                        Text(chars == 0 ? "Empty" : "\(chars) chars · ~\(approxTok) tok")
                            .font(MalmTheme.mono(10.5))
                            .foregroundStyle(MalmTheme.muted)
                        Spacer()
                    }
                }
                .padding(16)
            }

            SettingsGroup(title: "Reasoning") {
                SettingsRowView(
                    title: "Thinking effort",
                    help: "Controls Qwen4 chain-of-thought budget sent in the chat template."
                ) {
                    Picker("Thinking effort", selection: $reasoningEffortRaw) {
                        ForEach(ReasoningEffort.allCases) { effort in
                            Text(effort.label).tag(effort.rawValue)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(width: 210)
                }
            }
        }
    }

    // MARK: - Inference Section

    private var inferenceContent: some View {
        VStack(alignment: .leading, spacing: 24) {
            SettingsGroup(title: "Chat Display") {
                SettingsRowView(
                    title: "Always show message metrics",
                    help: "When off, decode speed, TTFT, and token counts appear on hover."
                ) {
                    Toggle("Always show message metrics", isOn: $showMetricsAlways)
                        .labelsHidden()
                        .toggleStyle(.switch)
                }

                SettingsRowDivider()

                SettingsRowView(
                    title: "Show stats sidebar",
                    help: "Keep live throughput, memory residency, and session counters beside chat."
                ) {
                    Toggle("Show stats sidebar", isOn: $showInspector)
                        .labelsHidden()
                        .toggleStyle(.switch)
                }
            }

            SettingsGroup(title: "Model Capabilities") {
                SettingsRowView(
                    title: "Vision encoder (mmproj)",
                    help: "Multimodal image inputs are accepted in payloads and become active once mmproj is wired."
                ) {
                    Text(store.stats?.visionReady == true ? "Ready" : "Not loaded")
                        .font(MalmTheme.mono(11.5))
                        .foregroundStyle(store.stats?.visionReady == true ? MalmTheme.online : MalmTheme.muted)
                }

                SettingsRowDivider()

                SettingsRowView(
                    title: "Server default reasoning",
                    help: "Fallback reasoning_effort reported by the local engine."
                ) {
                    Text(store.stats?.reasoningEffortDefault ?? "off")
                        .font(MalmTheme.mono(11.5))
                        .foregroundStyle(MalmTheme.text2)
                }
            }
        }
    }

    // MARK: - Engine Section

    private var engineContent: some View {
        VStack(alignment: .leading, spacing: 24) {
            SettingsGroup(title: "Local Server") {
                SettingsRowView(
                    title: "Engine daemon",
                    help: store.isConnected
                        ? (store.isManagingDaemon ? "Managed by Malm.app." : "Connected to an external malm serve process.")
                        : "Not reachable on 127.0.0.1:7420."
                ) {
                    HStack(spacing: 10) {
                        Text(store.isConnected ? (store.stats?.status ?? "ready") : "offline")
                            .font(MalmTheme.mono(11.5))
                            .foregroundStyle(store.isConnected ? MalmTheme.online : MalmTheme.muted)

                        Button(engineButtonTitle) {
                            store.toggleDaemon()
                        }
                        .controlSize(.small)
                        .disabled(store.isConnected && !store.isManagingDaemon)
                    }
                }

                SettingsRowDivider()

                SettingsRowView(
                    title: "OpenAI-compatible endpoint",
                    help: "Base URL for OpenCode, pi.dev, or any OpenAI SDK client."
                ) {
                    HStack(spacing: 8) {
                        Text(verbatim: "http://127.0.0.1:7420/v1")
                            .font(MalmTheme.mono(11.5))
                            .foregroundStyle(MalmTheme.text2)
                            .textSelection(.enabled)

                        Button(copiedEndpoint ? "Copied" : "Copy") {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString("http://127.0.0.1:7420/v1", forType: .string)
                            copiedEndpoint = true
                            Task {
                                try? await Task.sleep(for: .seconds(1.5))
                                copiedEndpoint = false
                            }
                        }
                        .controlSize(.small)
                    }
                }
            }

            SettingsGroup(title: "Hardware & Residency") {
                SettingsRowView(title: "Model", help: "Active GGUF model reported by /v1/stats.") {
                    Text(store.stats?.model ?? "qwen4-35b-a3b")
                        .font(MalmTheme.mono(11.5))
                        .foregroundStyle(MalmTheme.text2)
                }

                SettingsRowDivider()

                SettingsRowView(title: "Backend & version", help: "Compute path and Blood engine binary version.") {
                    let backend = store.stats?.backend ?? "—"
                    let version = store.stats?.version ?? "—"
                    Text("\(backend) · v\(version)")
                        .font(MalmTheme.mono(11.5))
                        .foregroundStyle(MalmTheme.text2)
                }

                SettingsRowDivider()

                SettingsRowView(title: "GPU & memory budget", help: "Metal working set and maximum single buffer allocation.") {
                    if let s = store.stats {
                        Text("\(s.gpuName) · \(MalmTheme.formatGiB(mib: s.workingSetMib)) / \(MalmTheme.formatGiB(mib: store.hostMemoryMib))")
                            .font(MalmTheme.mono(11.5))
                            .foregroundStyle(MalmTheme.text2)
                    } else {
                        Text("—")
                            .font(MalmTheme.mono(11.5))
                            .foregroundStyle(MalmTheme.muted)
                    }
                }
            }
        }
    }

    // MARK: - Appearance Section

    private var appearanceContent: some View {
        VStack(alignment: .leading, spacing: 24) {
            SettingsGroup(title: "Theme") {
                SettingsRowView(
                    title: "Colour mode",
                    help: "Applies to the chat window, sidebar, menubar popover, and settings."
                ) {
                    Picker("Colour mode", selection: $colorModeRaw) {
                        ForEach(ColorMode.allCases) { mode in
                            Text(mode.label).tag(mode.rawValue)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(width: 248)
                }
            }
        }
    }

    private var engineButtonTitle: String {
        if store.isManagingDaemon { return "Stop" }
        if store.isConnected { return "External" }
        return "Start"
    }
}

// MARK: - Browser-style Settings Building Blocks

private struct SettingsNavItem: View {
    let title: String
    let systemImage: String
    let selected: Bool
    let action: () -> Void

    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 9) {
                Image(systemName: systemImage)
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(selected ? MalmTheme.text : MalmTheme.muted)
                    .frame(width: 16)
                Text(title)
                    .font(MalmTheme.sans(13, selected ? .semibold : .regular))
                    .foregroundStyle(selected ? MalmTheme.text : MalmTheme.text2)
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 10)
            .frame(height: 30)
            .background(
                RoundedRectangle(cornerRadius: MalmTheme.radiusRow, style: .continuous)
                    .fill(selected ? MalmTheme.raised : (hovering ? MalmTheme.hover : Color.clear))
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .onHover { hovering = $0 }
    }
}

private struct SettingsGroup<Content: View>: View {
    let title: String
    @ViewBuilder let content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title)
                .font(MalmTheme.sans(12, .semibold))
                .foregroundStyle(MalmTheme.muted)
                .padding(.leading, 2)

            VStack(alignment: .leading, spacing: 0) {
                content
            }
            .background(MalmTheme.card, in: RoundedRectangle(cornerRadius: MalmTheme.radiusCard, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: MalmTheme.radiusCard, style: .continuous)
                    .strokeBorder(MalmTheme.border, lineWidth: 1)
            )
        }
    }
}

private struct SettingsRowView<Control: View>: View {
    let title: String
    let help: String
    @ViewBuilder let control: Control

    var body: some View {
        HStack(alignment: .center, spacing: 20) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(MalmTheme.sans(13, .semibold))
                    .foregroundStyle(MalmTheme.text)
                Text(help)
                    .font(MalmTheme.sans(11.5))
                    .foregroundStyle(MalmTheme.text2)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 12)
            control
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .frame(minHeight: 56)
    }
}

private struct SettingsRowDivider: View {
    var body: some View {
        Rectangle()
            .fill(MalmTheme.rule)
            .frame(height: 1)
    }
}
