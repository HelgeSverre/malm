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

                // Floating toast above footer (animation scoped strictly to toast overlay)
                VStack {
                    Spacer()
                    if let toast = store.toastMessage {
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
                            .padding(.bottom, MalmTheme.footerHeight + 12)
                            .transition(.opacity)
                    }
                }
                .frame(maxWidth: .infinity)
                .allowsHitTesting(false)
                .animation(MalmTheme.animFast, value: store.toastMessage)
                .zIndex(30)
            }
        }
        .background(WindowTrafficLightAligner(headerHeight: MalmTheme.headerHeight))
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

// MARK: - Traffic Light Vertical Alignment (centered inside 52 pt header)

private struct WindowTrafficLightAligner: NSViewRepresentable {
    let headerHeight: CGFloat

    func makeCoordinator() -> Coordinator {
        Coordinator(headerHeight: headerHeight)
    }

    func makeNSView(context: Context) -> NSView {
        let v = NSView(frame: .zero)
        DispatchQueue.main.async {
            if let win = v.window {
                context.coordinator.attach(to: win)
            }
        }
        return v
    }

    func updateNSView(_ nsView: NSView, context: Context) {
        context.coordinator.headerHeight = headerHeight
        if let win = nsView.window {
            context.coordinator.attach(to: win)
        }
    }

    @MainActor
    final class Coordinator: NSObject {
        var headerHeight: CGFloat
        private weak var observedWindow: NSWindow?
        nonisolated(unsafe) private var observers: [NSObjectProtocol] = []

        init(headerHeight: CGFloat) {
            self.headerHeight = headerHeight
        }

        deinit {
            for obs in observers {
                NotificationCenter.default.removeObserver(obs)
            }
        }

        func attach(to window: NSWindow) {
            if observedWindow !== window {
                for obs in observers {
                    NotificationCenter.default.removeObserver(obs)
                }
                observers.removeAll()
                observedWindow = window

                let nc = NotificationCenter.default
                let names: [Notification.Name] = [
                    NSWindow.didResizeNotification,
                    NSWindow.didBecomeKeyNotification,
                    NSWindow.didEndLiveResizeNotification,
                    NSWindow.didExitFullScreenNotification,
                ]
                for name in names {
                    let token = nc.addObserver(forName: name, object: window, queue: .main) { [weak self, weak window] _ in
                        Task { @MainActor [weak self, weak window] in
                            if let window { self?.align(window) }
                        }
                    }
                    observers.append(token)
                }
            }
            align(window)
        }

        func align(_ window: NSWindow) {
            guard !window.styleMask.contains(.fullScreen) else { return }
            let types: [NSWindow.ButtonType] = [.closeButton, .miniaturizeButton, .zoomButton]
            let buttons = types.compactMap { window.standardWindowButton($0) }
            guard let first = buttons.first, let titlebarView = first.superview else { return }

            let btnH = first.frame.height
            let btnW = first.frame.width
            // Distance from top of window to button top = (headerHeight - btnH) / 2
            let topOffset = floor((headerHeight - btnH) / 2.0)
            let y: CGFloat = titlebarView.isFlipped
                ? topOffset
                : (titlebarView.bounds.height - topOffset - btnH)

            var x: CGFloat = 16
            let gap: CGFloat = 8
            for btn in buttons {
                var f = btn.frame
                f.origin.x = x
                f.origin.y = y
                btn.setFrameOrigin(f.origin)
                x += btnW + gap
            }
        }
    }
}

// MARK: - Header (52 pt high, integrates macOS traffic lights)

private struct HeaderChrome: View {
    @Bindable var store: MalmStore
    let isNarrow: Bool
    @Binding var showEngineMenu: Bool

    var body: some View {
        HStack(spacing: isNarrow ? 13 : 20) {
            // Brand: malm + ember cloud (sits right beside vertically-centered traffic lights)
            HStack(spacing: 10) {
                Text("malm")
                    .font(.system(size: 22, weight: .bold))
                    .tracking(-1.4)
                    .foregroundStyle(MalmTheme.textBrand)

                LogoEmbersView(width: isNarrow ? 45 : 64, height: 28)
            }
            .padding(.leading, 62)

            // Navigation tabs
            HStack(spacing: 4) {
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

            // Right tools: optional live activity pill + model/status popover button + Copy API URL
            HStack(spacing: 8) {
                if let liveText = isNarrow ? store.liveActivityCompactText : store.liveActivityText {
                    HStack(spacing: 6) {
                        StatusDot(kind: .busy, size: 5.5)
                        Text(liveText)
                            .font(MalmTheme.mono(10.5))
                            .monospacedDigit()
                            .foregroundStyle(MalmTheme.selectedRowText)
                            .lineLimit(1)
                    }
                    .padding(.horizontal, 9)
                    .padding(.vertical, 5.5)
                    .background(
                        RoundedRectangle(cornerRadius: MalmTheme.radiusControl, style: .continuous)
                            .fill(MalmTheme.livePillBg)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: MalmTheme.radiusControl, style: .continuous)
                            .strokeBorder(MalmTheme.livePillBorder, lineWidth: 1)
                    )
                    .help("Live engine inference activity")
                }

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
                    .padding(.vertical, 6.5)
                }
                .popover(isPresented: $showEngineMenu, arrowEdge: .bottom) {
                    EngineMenuPopup(store: store, isPresented: $showEngineMenu)
                        .preferredColorScheme(.dark)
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
                    .padding(.vertical, 6.5)
                }
                .help("Copy API URL (⌘⇧C)")
            }
        }
        .padding(.horizontal, 17)
        .frame(height: MalmTheme.headerHeight)
        .background(
            MalmTheme.chrome
                .overlay(alignment: .bottom) {
                    Rectangle().fill(MalmTheme.line).frame(height: 1)
                }
        )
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
        .pointingHandCursor()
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
        .pointingHandCursor()
        .onHover { hovering = $0 }
    }
}

// MARK: - Focused Engine Status Popover (anchored directly to model pill)

private struct EngineMenuPopup: View {
    @Bindable var store: MalmStore
    @Binding var isPresented: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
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
                    .font(MalmTheme.sans(11))
                    .foregroundStyle(MalmTheme.textFaint)

                if store.engineMode.isUp {
                    Text("\(store.drafterLabel) · \(MalmTheme.formatInt(store.contextLimit)) ctx · \(store.kvQuantLabel)")
                        .font(MalmTheme.mono(10))
                        .monospacedDigit()
                        .foregroundStyle(MalmTheme.textMuted)
                        .padding(.top, 2)
                }

                if let err = store.failedErrorMessage {
                    Text(err)
                        .font(MalmTheme.sans(11))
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
                .padding(.vertical, 4)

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
                    title: store.engineMode.isLoading ? "Starting…" : "Start engine",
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
        .frame(width: 236)
        .background(MalmTheme.menu)
    }
}

private struct EngineMenuRow: View {
    let title: String
    var icon: MalmIconKind? = nil
    var tint: Color = MalmTheme.text
    var disabled: Bool = false
    let action: () -> Void

    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                if let icon {
                    MalmIcon(kind: icon, size: 11)
                        .foregroundStyle(tint)
                }
                Text(title)
                    .font(MalmTheme.sans(12, .medium))
                    .foregroundStyle(tint)
                Spacer(minLength: 8)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .background(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .fill(hovering && !disabled ? Color.white.opacity(0.06) : Color.clear)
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

// MARK: - Footer Status Line (29 pt high, minimal & crisp)

private struct FooterStatusLine: View {
    @Bindable var store: MalmStore
    @State private var hoveringAddr = false

    var body: some View {
        HStack(spacing: 14) {
            HStack(spacing: 6) {
                StatusDot(kind: store.footerDotKind, size: 6)
                Text(store.footerStatusText)
                    .monospacedDigit()
                    .foregroundStyle(store.liveActivityText != nil ? MalmTheme.selectedRowText : MalmTheme.textFooter)
                    .lineLimit(1)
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
            .pointingHandCursor()
            .onHover { hoveringAddr = $0 }

            Spacer()

            Text("v\(store.engineVersion)")
        }
        .font(MalmTheme.mono(10.5))
        .foregroundStyle(MalmTheme.textFooter)
        .padding(.horizontal, 17)
        .frame(height: MalmTheme.footerHeight)
        .background(MalmTheme.chrome)
        .overlay(alignment: .top) {
            Rectangle().fill(MalmTheme.line).frame(height: 1)
        }
    }
}
