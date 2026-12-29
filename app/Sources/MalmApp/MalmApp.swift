import AppKit
import SwiftUI

@MainActor
final class MalmAppDelegate: NSObject, NSApplicationDelegate {
    var onLaunch: (() -> Void)?
    var onTerminate: (() -> Void)?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.appearance = NSAppearance(named: .darkAqua)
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
        Window("Malm", id: "main") {
            MainWindowView(store: store)
                .preferredColorScheme(.dark)
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 1200, height: 860)
        .commands {
            CommandGroup(after: .toolbar) {
                Button("Monitor") {
                    store.selectedTab = .monitor
                }
                .keyboardShortcut("1", modifiers: .command)

                Button("Chat") {
                    store.selectedTab = .chat
                }
                .keyboardShortcut("2", modifiers: .command)

                Divider()

                Button("New Chat") {
                    store.selectedTab = .chat
                    store.startNewChat()
                }
                .keyboardShortcut("n", modifiers: .command)

                Button("Stop Generating") {
                    store.cancelGeneration()
                }
                .keyboardShortcut(".", modifiers: .command)
                .disabled(!store.isGenerating)

                Divider()

                Button("Copy API URL") {
                    store.copyAPIURL()
                }
                .keyboardShortcut("c", modifiers: [.command, .shift])
            }
        }

        Settings {
            SettingsView(store: store)
                .preferredColorScheme(.dark)
        }

        MenuBarExtra {
            MenuBarView(store: store)
                .preferredColorScheme(.dark)
        } label: {
            // Design rule: "The icon has no label when idle, and Busy during a reply.
            // Do not show a live speed there; the engine cannot report one mid-reply."
            HStack(spacing: 4) {
                Image(nsImage: MenuBarMarkImage.makeTemplateImage(dimmed: !store.engineMode.isUp))
                if store.isBusy {
                    Text("Busy")
                        .font(.system(size: 11, weight: .medium))
                }
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(store.isBusy ? "malm Busy" : "malm")
        }
        .menuBarExtraStyle(.window)
    }
}
