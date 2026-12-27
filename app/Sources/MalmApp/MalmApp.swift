import AppKit
import SwiftUI

@MainActor
final class MalmAppDelegate: NSObject, NSApplicationDelegate {
    var onLaunch: (() -> Void)?
    var onTerminate: (() -> Void)?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
        onLaunch?()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag {
            NSApp.windows.first { $0.title == "Malm" }?.makeKeyAndOrderFront(nil)
        }
        NSApp.activate(ignoringOtherApps: true)
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        onTerminate?()
    }
}

@main
struct MalmApp: App {
    @NSApplicationDelegateAdaptor(MalmAppDelegate.self) private var delegate
    @State private var store: MalmStore

    init() {
        let s = MalmStore()
        _store = State(initialValue: s)
        delegate.onLaunch = {
            s.ensureEngineRunningIfNeeded()
        }
        delegate.onTerminate = {
            s.shutdownOwnedDaemon()
        }
    }

    var body: some Scene {
        Window("Malm", id: "chat") {
            ChatView(store: store)
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 860, height: 640)

        MenuBarExtra {
            MenuBarView(store: store)
        } label: {
            HStack(spacing: 3) {
                Image(systemName: store.isConnected ? "flame.fill" : "flame")
                if let label = store.compactMenuBarLabel {
                    Text(label)
                        .monospacedDigit()
                }
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Malm")
        }
        .menuBarExtraStyle(.window)
    }
}
