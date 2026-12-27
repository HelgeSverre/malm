import AppKit
import SwiftUI

final class MalmAppDelegate: NSObject, NSApplicationDelegate {
    var onTerminate: (@MainActor () -> Void)?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag {
            NSApp.windows.first { $0.title == "Malm" }?.makeKeyAndOrderFront(nil)
        }
        NSApp.activate(ignoringOtherApps: true)
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        MainActor.assumeIsolated {
            onTerminate?()
        }
    }
}

@main
struct MalmApp: App {
    @NSApplicationDelegateAdaptor(MalmAppDelegate.self) private var delegate
    @State private var store = MalmStore()

    var body: some Scene {
        Window("Malm", id: "chat") {
            ChatView(store: store)
                .onAppear {
                    delegate.onTerminate = { [store] in
                        store.shutdownOwnedDaemon()
                    }
                    store.ensureEngineRunningIfNeeded()
                }
        }
        .defaultSize(width: 780, height: 580)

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
        }
        .menuBarExtraStyle(.window)
    }
}
