import AppKit
import SwiftUI

enum SettingsSection: String, CaseIterable, Identifiable {
    case prompt
    case inference
    case engine

    var id: String { rawValue }

    var title: String {
        switch self {
        case .prompt: "Prompt"
        case .inference: "Inference"
        case .engine: "Engine"
        }
    }

    var systemImage: String {
        switch self {
        case .prompt: "text.alignleft"
        case .inference: "slider.horizontal.3"
        case .engine: "cpu"
        }
    }
}

/// Settings window using the dark obsidian & ember palette from `docs/design/README.md`.
struct SettingsView: View {
    @Bindable var store: MalmStore
    @AppStorage("malm.settingsSection") private var selectedSectionRaw = SettingsSection.prompt.rawValue
    @State private var copiedEndpoint = false

    private var selectedSection: SettingsSection {
        SettingsSection(rawValue: selectedSectionRaw) ?? .prompt
    }

    var body: some View {
        HStack(spacing: 0) {
            navigationColumn
            Rectangle().fill(MalmTheme.line).frame(width: 1)
            contentColumn
        }
        .background(MalmTheme.background)
        .frame(width: 720, height: 480)
        .preferredColorScheme(.dark)
    }

    // MARK: - Left Navigation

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
        .frame(width: 190, alignment: .leading)
        .background(MalmTheme.column)
    }

    // MARK: - Right Content Column

    private var contentColumn: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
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
                }
            }
            .frame(maxWidth: 490, alignment: .leading)
            .padding(.horizontal, 30)
            .padding(.top, 24)
            .padding(.bottom, 30)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .background(MalmTheme.background)
    }

    // MARK: - Prompt Section

    private var promptContent: some View {
        VStack(alignment: .leading, spacing: 22) {
            SettingsGroup(title: "System Prompt") {
                VStack(alignment: .leading, spacing: 10) {
                    HStack(alignment: .firstTextBaseline) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Instructions")
                                .font(MalmTheme.sans(13, .semibold))
                                .foregroundStyle(MalmTheme.text)
                            Text("Sent before every message in Chat.")
                                .font(MalmTheme.sans(11.5))
                                .foregroundStyle(MalmTheme.textMuted)
                        }
                        Spacer()
                        if !store.systemPrompt.isEmpty {
                            Button("Clear") {
                                store.systemPrompt = ""
                            }
                            .buttonStyle(.plain)
                            .font(MalmTheme.sans(11.5, .medium))
                            .foregroundStyle(MalmTheme.accentAction)
                        }
                    }

                    ZStack(alignment: .topLeading) {
                        TextEditor(text: $store.systemPrompt)
                            .font(MalmTheme.sans(12))
                            .foregroundStyle(MalmTheme.text)
                            .scrollContentBackground(.hidden)
                            .padding(6)
                            .frame(minHeight: 130, maxHeight: 200)

                        if store.systemPrompt.isEmpty {
                            Text("Optional instructions for the model…")
                                .font(MalmTheme.sans(12))
                                .foregroundStyle(MalmTheme.textPlaceholder)
                                .padding(.horizontal, 10)
                                .padding(.vertical, 8)
                                .allowsHitTesting(false)
                        }
                    }
                    .background(MalmTheme.control, in: RoundedRectangle(cornerRadius: MalmTheme.radiusDropdown, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: MalmTheme.radiusDropdown, style: .continuous)
                            .strokeBorder(MalmTheme.dropdownBorder, lineWidth: 1)
                    )

                    let chars = store.systemPrompt.count
                    let approxTok = (chars + 3) / 4
                    Text(chars == 0 ? "Empty" : "\(chars) chars · ~\(approxTok) tokens")
                        .font(MalmTheme.mono(10.5))
                        .foregroundStyle(MalmTheme.textFaint)
                }
                .padding(16)
            }

            SettingsGroup(title: "Thinking") {
                SettingsRowView(
                    title: "Default thinking effort",
                    help: "Controls the reasoning effort sent to the engine."
                ) {
                    HStack(spacing: 2) {
                        ForEach(ReasoningEffort.allCases) { effort in
                            let active = store.reasoningEffort == effort
                            Button {
                                store.reasoningEffort = effort
                            } label: {
                                Text(effort.label)
                                    .font(MalmTheme.sans(11, active ? .medium : .regular))
                                    .foregroundStyle(active ? MalmTheme.thinkingSelectedText : MalmTheme.textMuted)
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 5)
                                    .background(
                                        RoundedRectangle(cornerRadius: 4, style: .continuous)
                                            .fill(active ? MalmTheme.thinkingSelectedBg : Color.clear)
                                    )
                            }
                            .buttonStyle(.plain)
                            .focusEffectDisabled()
                        }
                    }
                    .padding(2)
                    .background(MalmTheme.chatSegmentTrack, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(Color(hex: 0x2B2928), lineWidth: 1))
                }
            }
        }
    }

    // MARK: - Inference Section

    private var inferenceContent: some View {
        VStack(alignment: .leading, spacing: 22) {
            SettingsGroup(title: "Generation Defaults") {
                SettingsRowView(
                    title: "Reply limit",
                    help: "Maximum tokens generated per reply (up to 4,096)."
                ) {
                    MalmDropdown(
                        selection: $store.replyLimit,
                        options: [
                            .init(value: 256, label: "256 tokens"),
                            .init(value: 512, label: "512 tokens"),
                            .init(value: 1024, label: "1,024 tokens"),
                            .init(value: 2048, label: "2,048 tokens"),
                            .init(value: 4096, label: "4,096 tokens"),
                        ]
                    )
                }

                SettingsRowDivider()

                SettingsRowView(
                    title: "Temperature",
                    help: "Drafting is active at 0.0 and turns off above 0."
                ) {
                    MalmDropdown(
                        selection: $store.temperature,
                        options: [
                            .init(value: 0.0, label: "0.0"),
                            .init(value: 0.3, label: "0.3"),
                            .init(value: 0.7, label: "0.7"),
                            .init(value: 1.0, label: "1.0"),
                        ]
                    )
                }

                SettingsRowDivider()

                SettingsRowView(
                    title: "Top P",
                    help: "Nucleus sampling threshold when temperature is above 0."
                ) {
                    MalmDropdown(
                        selection: $store.topP,
                        options: [
                            .init(value: 0.9, label: "0.9"),
                            .init(value: 0.95, label: "0.95"),
                            .init(value: 1.0, label: "1.0"),
                        ]
                    )
                }
            }

            SettingsGroup(title: "Capabilities") {
                SettingsRowView(
                    title: "Vision",
                    help: "Image attachments are rejected while vision is unavailable."
                ) {
                    Text(store.stats?.visionReady == true ? "Ready" : "Unavailable")
                        .font(MalmTheme.mono(11.5))
                        .foregroundStyle(store.stats?.visionReady == true ? MalmTheme.ready : MalmTheme.textFaint)
                }
            }
        }
    }

    // MARK: - Engine Section

    private var engineContent: some View {
        VStack(alignment: .leading, spacing: 22) {
            SettingsGroup(title: "Local Server") {
                SettingsRowView(
                    title: "Engine",
                    help: store.isConnected
                        ? (store.isManagingDaemon ? "Managed by malm." : "Connected to an external engine process.")
                        : "Not reachable on 127.0.0.1:7420."
                ) {
                    HStack(spacing: 10) {
                        StatusDot(kind: store.footerDotKind, size: 6)
                        Text(store.footerStatusText)
                            .font(MalmTheme.mono(11.5))
                            .foregroundStyle(MalmTheme.textBody)

                        Button(engineButtonTitle) {
                            store.toggleEngine()
                        }
                        .buttonStyle(.plain)
                        .font(MalmTheme.sans(11, .medium))
                        .foregroundStyle(store.isConnected ? MalmTheme.textControl : MalmTheme.accentInk)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(
                            RoundedRectangle(cornerRadius: 5, style: .continuous)
                                .fill(store.isConnected ? MalmTheme.control : MalmTheme.accent)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 5, style: .continuous)
                                .strokeBorder(store.isConnected ? MalmTheme.controlBorder : MalmTheme.accent, lineWidth: 1)
                        )
                        .disabled((store.isConnected && !store.isManagingDaemon) || store.engineMode.isLoading)
                        .opacity(((store.isConnected && !store.isManagingDaemon) || store.engineMode.isLoading) ? 0.45 : 1)
                    }
                }

                SettingsRowDivider()

                SettingsRowView(
                    title: "API endpoint",
                    help: "OpenAI-compatible local HTTP server."
                ) {
                    HStack(spacing: 8) {
                        Text(verbatim: store.apiURLString)
                            .font(MalmTheme.mono(11))
                            .foregroundStyle(MalmTheme.textBody)
                            .textSelection(.enabled)

                        Button(copiedEndpoint ? "Copied" : "Copy") {
                            store.copyAPIURL()
                            copiedEndpoint = true
                            Task {
                                try? await Task.sleep(for: .seconds(1.5))
                                copiedEndpoint = false
                            }
                        }
                        .buttonStyle(.plain)
                        .font(MalmTheme.sans(11, .medium))
                        .foregroundStyle(copiedEndpoint ? MalmTheme.ready : MalmTheme.textControl)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 5)
                        .background(MalmTheme.control, in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                        .overlay(RoundedRectangle(cornerRadius: 5, style: .continuous).strokeBorder(MalmTheme.controlBorder, lineWidth: 1))
                    }
                }
            }

            SettingsGroup(title: "Hardware") {
                SettingsRowView(title: "Model", help: "Active model reported by /v1/stats.") {
                    Text(store.modelName)
                        .font(MalmTheme.mono(11.5))
                        .foregroundStyle(MalmTheme.textPairValue)
                }

                SettingsRowDivider()

                SettingsRowView(title: "Backend & version", help: "Compute backend and engine binary version.") {
                    Text("\(store.stats?.backend ?? "–") · v\(store.engineVersion)")
                        .font(MalmTheme.mono(11.5))
                        .foregroundStyle(MalmTheme.textPairValue)
                }

                SettingsRowDivider()

                SettingsRowView(title: "GPU & memory limit", help: "Metal device and recommended working set.") {
                    Text("\(store.gpuName) · \(MalmTheme.formatGiBUnit(mib: store.workingSetMib))")
                        .font(MalmTheme.mono(11.5))
                        .foregroundStyle(MalmTheme.textPairValue)
                }
            }
        }
    }

    private var engineButtonTitle: String {
        if store.engineMode.isLoading { return "Starting" }
        if store.isManagingDaemon && store.isConnected { return "Stop" }
        if store.isConnected { return "External" }
        return "Start"
    }
}

// MARK: - Settings Subcomponents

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
                    .foregroundStyle(selected ? MalmTheme.accentText : MalmTheme.textMuted)
                    .frame(width: 16)
                Text(title)
                    .font(MalmTheme.sans(12.5, selected ? .semibold : .regular))
                    .foregroundStyle(selected ? MalmTheme.text : MalmTheme.textBody)
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 10)
            .frame(height: 30)
            .background(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(selected ? MalmTheme.selectedRowBg : (hovering ? MalmTheme.rowHoverBg : Color.clear))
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
            Text(title.uppercased())
                .font(MalmTheme.sans(10, .semibold))
                .tracking(1)
                .foregroundStyle(MalmTheme.textKicker)
                .padding(.leading, 2)

            VStack(alignment: .leading, spacing: 0) {
                content
            }
            .background(MalmTheme.composer, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .strokeBorder(MalmTheme.line, lineWidth: 1)
            )
        }
    }
}

private struct SettingsRowView<Control: View>: View {
    let title: String
    let help: String
    @ViewBuilder let control: Control

    var body: some View {
        HStack(alignment: .center, spacing: 18) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(MalmTheme.sans(12.5, .semibold))
                    .foregroundStyle(MalmTheme.text)
                Text(help)
                    .font(MalmTheme.sans(11))
                    .foregroundStyle(MalmTheme.textMuted)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 10)
            control
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .frame(minHeight: 54)
    }
}

private struct SettingsRowDivider: View {
    var body: some View {
        Rectangle()
            .fill(MalmTheme.line)
            .frame(height: 1)
    }
}
