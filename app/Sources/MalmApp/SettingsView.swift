import AppKit
import SwiftUI

/// Streamlined Settings window for app-level engine & storage actions without duplicating Chat/Monitor sidebars.
struct SettingsView: View {
    @Bindable var store: MalmStore
    @State private var copiedEndpoint = false

    var body: some View {
        ScrollView(.vertical, showsIndicators: false) {
            VStack(alignment: .leading, spacing: 20) {
                SettingsGroup(title: "Local Server") {
                    SettingsRowView(
                        title: "Engine",
                        help: engineHelpText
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
                            .focusEffectDisabled()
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
                            .disabled(isEngineActionDisabled)
                            .opacity(isEngineActionDisabled ? 0.45 : 1)
                            .pointingHandCursor(!isEngineActionDisabled)
                        }
                    }

                    SettingsRowDivider()

                    SettingsRowView(
                        title: "API endpoint",
                        help: "OpenAI & Anthropic server."
                    ) {
                        HStack(spacing: 8) {
                            Text(verbatim: store.apiURLString)
                                .font(MalmTheme.mono(10.5))
                                .foregroundStyle(MalmTheme.textBody)
                                .lineLimit(1)
                                .fixedSize(horizontal: true, vertical: false)
                                .textSelection(.enabled)

                            Button(copiedEndpoint ? "Copied" : "Copy") {
                                store.copyAPIURL()
                                copiedEndpoint = true
                                Task {
                                    try? await Task.sleep(for: .seconds(1.2))
                                    copiedEndpoint = false
                                }
                            }
                            .buttonStyle(.plain)
                            .focusEffectDisabled()
                            .font(MalmTheme.sans(11, .medium))
                            .foregroundStyle(copiedEndpoint ? MalmTheme.ready : MalmTheme.textControl)
                            .lineLimit(1)
                            .fixedSize(horizontal: true, vertical: false)
                            .padding(.horizontal, 9)
                            .padding(.vertical, 5)
                            .background(MalmTheme.control, in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                            .overlay(RoundedRectangle(cornerRadius: 5, style: .continuous).strokeBorder(MalmTheme.controlBorder, lineWidth: 1))
                            .pointingHandCursor()
                        }
                    }

                    SettingsRowDivider()

                    VStack(alignment: .leading, spacing: 8) {
                        HStack(alignment: .center, spacing: 16) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Model variant")
                                    .font(MalmTheme.sans(12.5, .semibold))
                                    .foregroundStyle(MalmTheme.text)
                                if !showModelVariantActionRow {
                                    Text(modelVariantHelpText)
                                        .font(MalmTheme.sans(11))
                                        .foregroundStyle(MalmTheme.textMuted)
                                        .fixedSize(horizontal: false, vertical: true)
                                }
                            }
                            Spacer(minLength: 10)
                            HStack(spacing: 4) {
                                ForEach(ModelVariant.allCases) { variant in
                                    SettingsPillButton(
                                        label: variant.label,
                                        selected: store.configuredModelVariant == variant
                                    ) {
                                        store.selectModelVariant(variant)
                                    }
                                    .disabled(!store.canSwitchModelVariant)
                                    .opacity(store.canSwitchModelVariant ? 1 : 0.45)
                                }
                            }
                        }

                        if showModelVariantActionRow {
                            VStack(alignment: .leading, spacing: 6) {
                                HStack(spacing: 10) {
                                    Text(modelVariantHelpText)
                                        .font(MalmTheme.sans(11))
                                        .foregroundStyle(store.modelVariantFetchError != nil ? MalmTheme.failedText : MalmTheme.accentSoft)
                                        .fixedSize(horizontal: false, vertical: true)
                                    Spacer(minLength: 8)
                                    if needsHereticV3Download && !store.isFetchingModelVariant {
                                        Button(MalmStore.modelVariantDownloadLabel(stockInstalled: store.isStockInstalled)) {
                                            store.fetchModelVariant(.hereticV3, autoSwitchWhenDone: true)
                                        }
                                        .buttonStyle(.plain)
                                        .focusEffectDisabled()
                                        .font(MalmTheme.sans(11, .medium))
                                        .foregroundStyle(MalmTheme.accentText)
                                        .padding(.horizontal, 9)
                                        .padding(.vertical, 4)
                                        .background(
                                            RoundedRectangle(cornerRadius: 5, style: .continuous)
                                                .fill(MalmTheme.amberBadgeBg)
                                        )
                                        .overlay(
                                            RoundedRectangle(cornerRadius: 5, style: .continuous)
                                                .strokeBorder(MalmTheme.amberBadgeBorder, lineWidth: 1)
                                        )
                                        .pointingHandCursor()
                                    } else if store.needsRestartForModelVariant && !store.isFetchingModelVariant {
                                        Button(store.isRestartingEngine ? "Restarting…" : "Restart") {
                                            store.restartEngine()
                                        }
                                        .buttonStyle(.plain)
                                        .focusEffectDisabled()
                                        .font(MalmTheme.sans(11, .medium))
                                        .foregroundStyle(MalmTheme.accentText)
                                        .padding(.horizontal, 9)
                                        .padding(.vertical, 4)
                                        .background(
                                            RoundedRectangle(cornerRadius: 5, style: .continuous)
                                                .fill(MalmTheme.amberBadgeBg)
                                        )
                                        .overlay(
                                            RoundedRectangle(cornerRadius: 5, style: .continuous)
                                                .strokeBorder(MalmTheme.amberBadgeBorder, lineWidth: 1)
                                        )
                                        .disabled(store.isRestartingEngine || store.engineMode.isLoading)
                                        .opacity((store.isRestartingEngine || store.engineMode.isLoading) ? 0.5 : 1)
                                        .pointingHandCursor(!(store.isRestartingEngine || store.engineMode.isLoading))
                                    }
                                }
                                if store.isFetchingModelVariant, let frac = store.modelVariantFetchProgress {
                                    MeterBar(fraction: frac, height: 4)
                                }
                            }
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.vertical, 12)
                    .frame(minHeight: 54)
                    .onAppear { store.refreshInstalledModelVariants() }

                    SettingsRowDivider()

                    SettingsRowView(
                        title: "Default reasoning",
                        help: "Applied to API clients (OpenCode, Pi, Claude) that omit reasoning_effort."
                    ) {
                        HStack(spacing: 4) {
                            ForEach(ReasoningEffort.allCases) { effort in
                                SettingsPillButton(
                                    label: effort.label,
                                    selected: store.activeServerDefaultReasoningEffort == effort
                                ) {
                                    store.updateServerDefaultReasoningEffort(effort)
                                }
                            }
                        }
                    }

                    SettingsRowDivider()

                    VStack(alignment: .leading, spacing: 8) {
                        HStack(alignment: .center, spacing: 16) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Context cap")
                                    .font(MalmTheme.sans(12.5, .semibold))
                                    .foregroundStyle(MalmTheme.text)
                                if !showContextRestartRow {
                                    Text(contextCapHelpText)
                                        .font(MalmTheme.sans(11))
                                        .foregroundStyle(MalmTheme.textMuted)
                                        .fixedSize(horizontal: false, vertical: true)
                                }
                            }
                            Spacer(minLength: 10)
                            HStack(spacing: 4) {
                                ForEach(MalmStore.contextCapOptions, id: \.tokens) { opt in
                                    SettingsPillButton(
                                        label: opt.label,
                                        selected: store.configuredCtx == opt.tokens
                                    ) {
                                        store.configuredCtx = opt.tokens
                                    }
                                }
                            }
                        }

                        if showContextRestartRow {
                            HStack(spacing: 10) {
                                Text(contextCapHelpText)
                                    .font(MalmTheme.sans(11))
                                    .foregroundStyle(MalmTheme.accentSoft)
                                    .fixedSize(horizontal: false, vertical: true)
                                Spacer(minLength: 8)
                                Button(store.isRestartingEngine ? "Restarting…" : "Restart") {
                                    store.restartEngine()
                                }
                                .buttonStyle(.plain)
                                .focusEffectDisabled()
                                .font(MalmTheme.sans(11, .medium))
                                .foregroundStyle(MalmTheme.accentText)
                                .padding(.horizontal, 9)
                                .padding(.vertical, 4)
                                .background(
                                    RoundedRectangle(cornerRadius: 5, style: .continuous)
                                        .fill(MalmTheme.amberBadgeBg)
                                )
                                .overlay(
                                    RoundedRectangle(cornerRadius: 5, style: .continuous)
                                        .strokeBorder(MalmTheme.amberBadgeBorder, lineWidth: 1)
                                )
                                .disabled(store.isRestartingEngine || store.engineMode.isLoading)
                                .opacity((store.isRestartingEngine || store.engineMode.isLoading) ? 0.5 : 1)
                                .pointingHandCursor(!(store.isRestartingEngine || store.engineMode.isLoading))
                            }
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.vertical, 12)
                    .frame(minHeight: 54)
                }

                SettingsGroup(title: "GPU Residency") {
                    SettingsRowView(
                        title: "Idle unpin",
                        help: idleUnpinHelpText
                    ) {
                        HStack(spacing: 4) {
                            ForEach(idleUnpinOptions, id: \.seconds) { opt in
                                SettingsPillButton(
                                    label: opt.label,
                                    selected: store.activeIdleUnpinSec == opt.seconds
                                ) {
                                    store.updateIdleUnpinSec(opt.seconds)
                                }
                            }
                        }
                    }

                    SettingsRowDivider()

                    SettingsRowView(
                        title: "GPU memory",
                        help: gpuMemoryHelpText
                    ) {
                        Button(store.isUpdatingResidency ? "Unpinning…" : "Unpin now") {
                            store.unpinGPU()
                        }
                        .buttonStyle(.plain)
                        .focusEffectDisabled()
                        .font(MalmTheme.sans(11, .medium))
                        .foregroundStyle(canUnpinNow ? MalmTheme.textControl : MalmTheme.textFaint)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(MalmTheme.control, in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                        .overlay(RoundedRectangle(cornerRadius: 5, style: .continuous).strokeBorder(MalmTheme.controlBorder, lineWidth: 1))
                        .disabled(!canUnpinNow)
                        .opacity(canUnpinNow ? 1 : 0.45)
                        .pointingHandCursor(canUnpinNow)
                    }
                }

                SettingsGroup(title: "Storage") {
                    SettingsRowView(
                        title: "Prefix cache",
                        help: prefixCacheHelpText
                    ) {
                        HStack(spacing: 8) {
                            Button("Clear RAM") {
                                store.clearPrefixCache(includeDisk: false)
                            }
                            .buttonStyle(.plain)
                            .focusEffectDisabled()
                            .font(MalmTheme.sans(11, .medium))
                            .foregroundStyle(store.isConnected ? MalmTheme.textControl : MalmTheme.textFaint)
                            .padding(.horizontal, 9)
                            .padding(.vertical, 5)
                            .background(MalmTheme.control, in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                            .overlay(RoundedRectangle(cornerRadius: 5, style: .continuous).strokeBorder(MalmTheme.controlBorder, lineWidth: 1))
                            .pointingHandCursor()
                            .disabled(!store.isConnected || store.isClearingCache)
                            .opacity((!store.isConnected || store.isClearingCache) ? 0.45 : 1)
                            .pointingHandCursor(store.isConnected && !store.isClearingCache)

                            Button("Clear all") {
                                store.clearPrefixCache(includeDisk: true)
                            }
                            .buttonStyle(.plain)
                            .focusEffectDisabled()
                            .font(MalmTheme.sans(11, .medium))
                            .foregroundStyle(store.isConnected ? MalmTheme.accentMenuPower : MalmTheme.textFaint)
                            .padding(.horizontal, 9)
                            .padding(.vertical, 5)
                            .background(MalmTheme.control, in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                            .overlay(RoundedRectangle(cornerRadius: 5, style: .continuous).strokeBorder(MalmTheme.controlBorder, lineWidth: 1))
                            .pointingHandCursor()
                            .disabled(!store.isConnected || store.isClearingCache)
                            .opacity((!store.isConnected || store.isClearingCache) ? 0.45 : 1)
                            .pointingHandCursor(store.isConnected && !store.isClearingCache)
                        }
                    }

                    SettingsRowDivider()

                    SettingsRowView(
                        title: "Saved chats",
                        help: "\(store.savedChats.count) conversation\(store.savedChats.count == 1 ? "" : "s") stored locally."
                    ) {
                        Button("Clear all") {
                            store.clearAllSavedChats()
                        }
                        .buttonStyle(.plain)
                        .focusEffectDisabled()
                        .font(MalmTheme.sans(11, .medium))
                        .foregroundStyle(store.savedChats.isEmpty ? MalmTheme.textFaint : MalmTheme.failedText)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(MalmTheme.control, in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                        .overlay(RoundedRectangle(cornerRadius: 5, style: .continuous).strokeBorder(MalmTheme.controlBorder, lineWidth: 1))
                        .disabled(store.savedChats.isEmpty)
                        .opacity(store.savedChats.isEmpty ? 0.45 : 1)
                        .pointingHandCursor(!store.savedChats.isEmpty)
                    }

                    if store.isHereticV3Installed {
                        SettingsRowDivider()

                        SettingsRowView(
                            title: "Heretic v3",
                            help: "~210 MB APFS clone · shares Stock Engram & DFlash2."
                        ) {
                            Button(store.isRemovingModelVariant ? "Removing…" : "Remove") {
                                store.removeHereticV3Variant()
                            }
                            .buttonStyle(.plain)
                            .focusEffectDisabled()
                            .font(MalmTheme.sans(11, .medium))
                            .foregroundStyle(store.canRemoveHereticV3 ? MalmTheme.failedText : MalmTheme.textFaint)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(MalmTheme.control, in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                            .overlay(RoundedRectangle(cornerRadius: 5, style: .continuous).strokeBorder(MalmTheme.controlBorder, lineWidth: 1))
                            .disabled(!store.canRemoveHereticV3)
                            .opacity(store.canRemoveHereticV3 ? 1 : 0.45)
                            .pointingHandCursor(store.canRemoveHereticV3)
                        }
                    }
                }
            }
            .padding(24)
        }
        .scrollBounceBehavior(.basedOnSize)
        .background(MalmTheme.background)
        .frame(width: 540, height: 660)
        .preferredColorScheme(.dark)
    }

    private var idleUnpinOptions: [(label: String, seconds: Int)] {
        [("15s", 15), ("1m", 60), ("5m", 300), ("Off", 0)]
    }

    private var showContextRestartRow: Bool {
        store.needsRestartForContextCap || store.isRestartingEngine
    }

    private var needsHereticV3Download: Bool {
        store.configuredModelVariant == .hereticV3 && !store.isHereticV3Installed
    }

    private var showModelVariantActionRow: Bool {
        needsHereticV3Download
            || store.isFetchingModelVariant
            || store.modelVariantFetchError != nil
            || store.needsRestartForModelVariant
    }

    private var modelVariantHelpText: String {
        if store.isFetchingModelVariant {
            return store.modelVariantFetchStatus ?? "Fetching Heretic v3 delta…"
        }
        if let err = store.modelVariantFetchError {
            return err
        }
        if store.isConnected && !store.isManagingDaemon {
            return "External server runs \(store.activeModelVariant.label) — restart externally with --variant heretic-v3."
        }
        if needsHereticV3Download {
            return store.isStockInstalled
                ? "Heretic v3 Shard 1 not downloaded yet (~210 MB APFS delta from Stock)."
                : "Heretic v3 Shard 1 not downloaded yet (20.5 GB full download without Stock)."
        }
        if store.needsRestartForModelVariant {
            return "Active server runs \(store.activeModelVariant.label) — restart to switch to \(store.configuredModelVariant.label)."
        }
        switch store.configuredModelVariant {
        case .stock:
            return "Standard Qwen4-35B-A3B (UD-IQ4_XS)."
        case .hereticV3:
            return "Uncensored OS-Software Heretic v3 (44 edited Q8_0 tensors; shares Engram & DFlash2)."
        }
    }

    private var isEngineActionDisabled: Bool {
        (store.isConnected && !store.isManagingDaemon) || store.engineMode.isLoading || store.isRestartingEngine
    }

    private var contextCapHelpText: String {
        if store.isRestartingEngine {
            return "Restarting server with \(MalmStore.formatContextCapLabel(store.configuredCtx)) context…"
        }
        if store.needsRestartForContextCap {
            return "Active server uses \(MalmStore.formatContextCapLabel(store.contextLimit)) — restart to apply."
        }
        if store.isConnected && !store.isManagingDaemon && store.contextLimit != store.configuredCtx {
            return "Active external server uses \(MalmStore.formatContextCapLabel(store.contextLimit))."
        }
        return "Max KV context per request. Applies on server start."
    }

    private var canUnpinNow: Bool {
        store.isConnected && !store.isBusy && !store.isUpdatingResidency && (store.stats?.resident ?? false)
    }

    private var idleUnpinHelpText: String {
        let sec = store.activeIdleUnpinSec
        if sec == 0 {
            return "Stays pinned in GPU memory until quit or manually unpinned."
        }
        if sec < 60 {
            return "Releases ~20.6 GiB wired GPU RAM after \(sec) s idle."
        }
        let mins = sec / 60
        return "Releases ~20.6 GiB wired GPU RAM after \(mins) min idle."
    }

    private var gpuMemoryHelpText: String {
        guard store.isConnected else { return "Engine not running." }
        if store.stats?.resident == false {
            return "Unpinned · 0 MiB wired GPU RAM."
        }
        let alloc = store.stats?.allocatedMib ?? 0
        if alloc > 0 {
            return String(format: "Pinned · %.1f GiB wired in Metal residency.", Double(alloc) / 1024.0)
        }
        return "Pinned in Metal residency."
    }

    private var prefixCacheHelpText: String {
        guard store.isConnected, let s = store.stats else {
            return "Engine not running."
        }
        let ramMib = MalmTheme.formatMiBNumber(s.prefixRamMib ?? 0)
        let ramSlots = s.prefixRamSlots ?? 0
        let ramMaxSlots = s.prefixRamMaxSlots ?? 6
        let diskMax = s.prefixDiskMaxMib ?? 0
        if diskMax > 0 {
            let diskMib = MalmTheme.formatMiBNumber(s.prefixDiskMib ?? 0)
            let diskEntries = s.prefixDiskEntries ?? 0
            return "\(ramMib) MiB RAM (\(ramSlots)/\(ramMaxSlots)) · \(diskMib) MiB NVMe (\(diskEntries) saved)."
        }
        return "\(ramMib) MiB RAM (\(ramSlots)/\(ramMaxSlots))."
    }

    private var engineHelpText: String {
        guard store.isConnected else {
            return "Not running on 127.0.0.1:7420."
        }
        let origin = store.isManagingDaemon ? "Managed" : "External"
        return "\(origin) · \(store.drafterLabel) · \(MalmTheme.formatInt(store.contextLimit)) ctx · \(store.kvQuantLabel) KV"
    }

    private var engineButtonTitle: String {
        if store.isRestartingEngine { return "Restarting" }
        if store.engineMode.isLoading { return "Starting" }
        if store.isManagingDaemon && store.isConnected { return "Stop" }
        if store.isConnected { return "External" }
        return "Start"
    }
}

private struct SettingsPillButton: View {
    let label: String
    let selected: Bool
    let action: () -> Void

    var body: some View {
        Button(label, action: action)
            .buttonStyle(.plain)
            .focusEffectDisabled()
            .font(MalmTheme.mono(10.5))
            .foregroundStyle(selected ? MalmTheme.accentInk : MalmTheme.textControl)
            .padding(.horizontal, 8)
            .padding(.vertical, 5)
            .background(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .fill(selected ? MalmTheme.accent : MalmTheme.control)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .strokeBorder(selected ? MalmTheme.accent : MalmTheme.controlBorder, lineWidth: 1)
            )
            .pointingHandCursor()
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
        HStack(alignment: .center, spacing: 16) {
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
