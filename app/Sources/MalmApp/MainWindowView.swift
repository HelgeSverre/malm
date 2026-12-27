import AppKit
import SwiftUI

struct MainWindowView: View {
    @Bindable var store: MalmStore
    @State private var showEngineMenu = false

    var body: some View {
        GeometryReader { geo in
            let isNarrow = geo.size.width <= MalmTheme.narrowBreakpoint

            ZStack(alignment: .topTrailing) {
                VStack(spacing: 0) {
                    HeaderChrome(
                        store: store,
                        isNarrow: isNarrow,
                        showEngineMenu: $showEngineMenu
                    )

                    Group {
                        switch store.selectedTab {
                        case .monitor:
                            MonitorView(store: store, isNarrow: isNarrow)
                        case .chat:
                            ChatView(store: store, isNarrow: isNarrow)
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)

                    FooterStatusLine(store: store)
                }
                .background(MalmTheme.background)

                // Click-away veil + Engine Menu dropdown
                if showEngineMenu {
                    Color.black.opacity(0.001)
                        .ignoresSafeArea()
                        .onTapGesture {
                            showEngineMenu = false
                        }

                    EngineMenuPopup(store: store, isPresented: $showEngineMenu)
                        .padding(.top, MalmTheme.headerHeight - 6)
                        .padding(.trailing, 17)
                        .transition(.opacity.combined(with: .scale(scale: 0.98, anchor: .topTrailing)))
                        .zIndex(20)
                }

                // Floating toast above footer
                if let toast = store.toastMessage {
                    VStack {
                        Spacer()
                        Text(toast)
                            .font(MalmTheme.sans(12))
                            .foregroundStyle(MalmTheme.textToast)
                            .padding(.horizontal, 14)
                            .padding(.vertical, 9)
                            .background(
                                RoundedRectangle(cornerRadius: 7, style: .continuous)
                                    .fill(MalmTheme.toastBg)
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 7, style: .continuous)
                                    .strokeBorder(MalmTheme.toastBorder, lineWidth: 1)
                            )
                            .shadow(color: .black.opacity(0.55), radius: 14, y: 6)
                            .padding(.bottom, MalmTheme.footerHeight + 14)
                    }
                    .frame(maxWidth: .infinity)
                    .allowsHitTesting(false)
                    .transition(.opacity)
                    .zIndex(30)
                }
            }
            .animation(.easeOut(duration: 0.14), value: showEngineMenu)
            .animation(.easeOut(duration: 0.16), value: store.toastMessage)
        }
        .ignoresSafeArea(.container, edges: .top)
        .frame(minWidth: 900, minHeight: 700)
        .preferredColorScheme(.dark)
        .onAppear {
            store.setMainWindowVisible(true)
        }
        .onDisappear {
            store.setMainWindowVisible(false)
        }
    }
}

// MARK: - Header (52 pt high, integrates macOS traffic lights)

private struct HeaderChrome: View {
    @Bindable var store: MalmStore
    let isNarrow: Bool
    @Binding var showEngineMenu: Bool

    var body: some View {
        HStack(spacing: isNarrow ? 13 : 22) {
            // Brand: malm + ember cloud (sits right beside macOS traffic lights)
            HStack(spacing: 10) {
                Text("malm")
                    .font(.system(size: 23, weight: .bold))
                    .tracking(-1.5)
                    .foregroundStyle(MalmTheme.textBrand)

                LogoEmbersView(width: isNarrow ? 45 : 66, height: 30)
            }
            .padding(.leading, 66) // Clear native macOS traffic lights

            // Navigation tabs
            HStack(spacing: 5) {
                HeaderTabButton(
                    title: "Monitor",
                    icon: .monitor,
                    isActive: store.selectedTab == .monitor
                ) {
                    showEngineMenu = false
                    store.selectedTab = .monitor
                }

                HeaderTabButton(
                    title: "Chat",
                    icon: .chat,
                    isActive: store.selectedTab == .chat
                ) {
                    showEngineMenu = false
                    store.selectedTab = .chat
                }
            }

            Spacer(minLength: 8)

            // Right tools: model/status dropdown, Copy API URL, ···
            HStack(spacing: 8) {
                HeaderControlButton {
                    showEngineMenu.toggle()
                } label: {
                    HStack(spacing: 7) {
                        StatusDot(kind: store.footerDotKind, size: 6)
                        Text(store.headerStatusLabel)
                            .font(MalmTheme.sans(11.5))
                            .foregroundStyle(MalmTheme.textControl)
                            .monospacedDigit()
                            .lineLimit(1)
                        MalmIcon(kind: .down, size: 10)
                            .foregroundStyle(MalmTheme.textMuted)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 7)
                }

                HeaderControlButton {
                    store.copyAPIURL()
                } label: {
                    HStack(spacing: 7) {
                        MalmIcon(kind: .copy, size: 13)
                            .foregroundStyle(MalmTheme.textControl)
                        if !isNarrow {
                            Text("Copy API URL")
                                .font(MalmTheme.sans(11.5))
                                .foregroundStyle(MalmTheme.textControl)
                        }
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 7)
                }
                .help("Copy API URL (⌘⇧C)")
            }
        }
        .padding(.horizontal, 17)
        .frame(height: MalmTheme.headerHeight)
        .background(MalmTheme.chrome)
        .overlay(alignment: .bottom) {
            Rectangle().fill(MalmTheme.line).frame(height: 1)
        }
    }
}

private struct HeaderTabButton: View {
    let title: String
    let icon: MalmIconKind
    let isActive: Bool
    let action: () -> Void

    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 7) {
                MalmIcon(kind: icon, size: 15)
                Text(title)
                    .font(MalmTheme.sans(12, .medium))
            }
            .foregroundStyle(isActive ? MalmTheme.accentText : (hovering ? Color.white : MalmTheme.textNav))
            .padding(.horizontal, 14)
            .frame(maxHeight: .infinity)
            .overlay(alignment: .bottom) {
                if isActive {
                    Rectangle()
                        .fill(MalmTheme.accent)
                        .frame(height: 2)
                        .padding(.horizontal, 8)
                }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .onHover { hovering = $0 }
    }
}

private struct HeaderControlButton<Label: View>: View {
    let action: () -> Void
    @ViewBuilder let label: Label
    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            label
                .background(
                    RoundedRectangle(cornerRadius: MalmTheme.radiusControl, style: .continuous)
                        .fill(hovering ? MalmTheme.controlHover : MalmTheme.control)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: MalmTheme.radiusControl, style: .continuous)
                        .strokeBorder(MalmTheme.controlBorder, lineWidth: 1)
                )
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .onHover { hovering = $0 }
    }
}

// MARK: - Engine Menu Popup (250 pt wide)

private struct EngineMenuPopup: View {
    @Bindable var store: MalmStore
    @Binding var isPresented: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Engine status metadata
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text(store.menuStatusTitle)
                        .font(MalmTheme.sans(12, .semibold))
                        .foregroundStyle(MalmTheme.text)
                    Spacer()
                    StatusDot(kind: store.footerDotKind, size: 6)
                }

                Text(store.modelName)
                    .font(MalmTheme.mono(11))
                    .foregroundStyle(MalmTheme.textMuted)

                Text("\(store.gpuName) · Metal")
                    .font(MalmTheme.sans(10.5))
                    .foregroundStyle(MalmTheme.textFaint)

                if let err = store.failedErrorMessage {
                    Text(err)
                        .font(MalmTheme.sans(10.5))
                        .foregroundStyle(MalmTheme.failedText)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.top, 3)
                }
            }
            .padding(10)

            Rectangle()
                .fill(MalmTheme.menuDivider)
                .frame(height: 1)
                .padding(.horizontal, 5)
                .padding(.vertical, 5)

            EngineMenuRow(title: "Open Monitor", shortcut: "⌘1") {
                store.selectedTab = .monitor
                isPresented = false
            }

            EngineMenuRow(title: "Open Chat", shortcut: "⌘2") {
                store.selectedTab = .chat
                isPresented = false
            }

            EngineMenuRow(title: "Copy API URL", shortcut: "⌘⇧C") {
                store.copyAPIURL()
                isPresented = false
            }

            Rectangle()
                .fill(MalmTheme.menuDivider)
                .frame(height: 1)
                .padding(.horizontal, 5)
                .padding(.vertical, 5)

            if store.engineMode.isUp {
                let isExternal = !store.isManagingDaemon
                EngineMenuRow(
                    title: isExternal ? "Running externally" : "Stop engine",
                    icon: .stop,
                    tint: MalmTheme.accentMenuPower,
                    disabled: isExternal
                ) {
                    store.stopEngine()
                    isPresented = false
                }
            } else {
                EngineMenuRow(
                    title: store.engineMode.isLoading ? "Starting" : "Start engine",
                    icon: .play,
                    tint: MalmTheme.accentMenuPower,
                    disabled: store.engineMode.isLoading
                ) {
                    store.startEngine()
                    isPresented = false
                }
            }
        }
        .padding(6)
        .frame(width: 250)
        .background(
            RoundedRectangle(cornerRadius: MalmTheme.radiusMenu, style: .continuous)
                .fill(MalmTheme.menu)
        )
        .overlay(
            RoundedRectangle(cornerRadius: MalmTheme.radiusMenu, style: .continuous)
                .strokeBorder(MalmTheme.menuBorder, lineWidth: 1)
        )
        .shadow(color: .black.opacity(0.65), radius: 24, y: 12)
    }
}

private struct EngineMenuRow: View {
    let title: String
    var shortcut: String? = nil
    var icon: MalmIconKind? = nil
    var tint: Color = MalmTheme.text
    var disabled: Bool = false
    let action: () -> Void

    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 7) {
                if let icon {
                    MalmIcon(kind: icon, size: 11)
                        .foregroundStyle(tint)
                }
                Text(title)
                    .font(MalmTheme.sans(12))
                    .foregroundStyle(tint)
                Spacer(minLength: 8)
                if let shortcut {
                    Text(shortcut)
                        .font(MalmTheme.sans(11))
                        .foregroundStyle(MalmTheme.textMuted)
                }
            }
            .padding(9)
            .background(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .fill(hovering && !disabled ? Color.white.opacity(0.05) : Color.clear)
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

// MARK: - Footer Status Line (29 pt high)

private struct FooterStatusLine: View {
    @Bindable var store: MalmStore
    @State private var hoveringAddr = false

    var body: some View {
        HStack(spacing: 14) {
            HStack(spacing: 6) {
                StatusDot(kind: store.footerDotKind, size: 6)
                Text(store.footerStatusText)
            }

            Button {
                store.copyAPIURL()
            } label: {
                Text("127.0.0.1:7420")
                    .foregroundStyle(hoveringAddr ? MalmTheme.text : MalmTheme.textFooter)
                    .padding(.vertical, 3)
                    .padding(.horizontal, 4)
                    .background(
                        RoundedRectangle(cornerRadius: 4, style: .continuous)
                            .fill(hoveringAddr ? Color.white.opacity(0.04) : Color.clear)
                    )
            }
            .buttonStyle(.plain)
            .focusEffectDisabled()
            .onHover { hoveringAddr = $0 }

            Text("Metal · \(store.gpuName)")

            Spacer()

            Text("v\(store.engineVersion)")
        }
        .font(MalmTheme.mono(10))
        .foregroundStyle(MalmTheme.textFooter)
        .padding(.horizontal, 17)
        .frame(height: MalmTheme.footerHeight)
        .background(MalmTheme.chrome)
        .overlay(alignment: .top) {
            Rectangle().fill(MalmTheme.line).frame(height: 1)
        }
    }
}
