import SwiftUI

@main
struct MalmApp: App {
    @State private var store = MalmStore()

    var body: some Scene {
        MenuBarExtra {
            MenuBarView(store: store)
        } label: {
            HStack(spacing: 4) {
                Image(systemName: store.isConnected ? "flame.fill" : "flame")
                Text(store.menuBarLabel)
                    .monospacedDigit()
            }
        }
        .menuBarExtraStyle(.window)

        Window("Malm", id: "chat") {
            ChatView(store: store)
        }
        .defaultSize(width: 760, height: 560)
    }
}
