import SwiftUI

struct ChatView: View {
    @Bindable var store: MalmStore
    @State private var draft = ""

    var body: some View {
        VStack(spacing: 0) {
            statusBar
            Divider()
            messageList
            if let err = store.lastError {
                Text(err)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 6)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(.red.opacity(0.08))
            }
            Divider()
            composer
        }
        .frame(minWidth: 620, minHeight: 480)
    }

    private var statusBar: some View {
        HStack(spacing: 10) {
            Circle()
                .fill(store.isConnected ? (store.isGenerating ? Color.orange : Color.green) : Color.gray)
                .frame(width: 8, height: 8)
            Text(store.stats?.model ?? "qwen4-35b-a3b")
                .font(.subheadline.weight(.semibold))
            if let s = store.stats, store.isConnected {
                Text("· \(s.gpuName) · \(String(format: "%.1f", s.decodeTokS)) t/s")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            } else {
                Text("· engine offline")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            if !store.isConnected {
                Button("Start Engine") {
                    store.toggleDaemon()
                }
                .controlSize(.small)
            }
            Button("Clear") {
                store.clearChat()
            }
            .controlSize(.small)
            .disabled(store.messages.isEmpty)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
    }

    private var messageList: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 14) {
                    if store.messages.isEmpty {
                        VStack(spacing: 8) {
                            Image(systemName: "cpu")
                                .font(.system(size: 32))
                                .foregroundStyle(.secondary)
                            Text("Malm — Qwen4-35B-A3B on M2 Max")
                                .font(.headline)
                            Text("Streaming directly over http://127.0.0.1:7420/v1")
                                .font(.caption.monospaced())
                                .foregroundStyle(.secondary)
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.top, 90)
                    } else {
                        ForEach(store.messages) { msg in
                            messageRow(msg)
                                .id(msg.id)
                        }
                    }
                }
                .padding(16)
            }
            .onChange(of: store.messages.last?.content) { _, _ in
                if let lastID = store.messages.last?.id {
                    proxy.scrollTo(lastID, anchor: .bottom)
                }
            }
        }
    }

    private func messageRow(_ msg: ChatMessageItem) -> some View {
        let isUser = msg.role == "user"
        return VStack(alignment: isUser ? .trailing : .leading, spacing: 4) {
            Text(isUser ? "You" : "Malm")
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.secondary)
            Text(msg.content.isEmpty && !isUser ? "…" : msg.content)
                .textSelection(.enabled)
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(
                    isUser ? Color.accentColor.opacity(0.18) : Color.primary.opacity(0.06),
                    in: RoundedRectangle(cornerRadius: 10, style: .continuous)
                )
            if !isUser, let tps = msg.tokPerSec, let count = msg.tokenCount {
                HStack(spacing: 8) {
                    Text(String(format: "%.1f t/s", tps))
                    if let ttft = msg.ttftMs {
                        Text(String(format: "TTFT %.1f ms", ttft))
                    }
                    Text("\(count) chunks")
                }
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: .infinity, alignment: isUser ? .trailing : .leading)
    }

    private var composer: some View {
        HStack(alignment: .bottom, spacing: 10) {
            TextField("Message Qwen4-35B-A3B…", text: $draft, axis: .vertical)
                .textFieldStyle(.plain)
                .lineLimit(1...6)
                .padding(10)
                .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 10))
                .onSubmit {
                    submit()
                }

            if store.isGenerating {
                Button {
                    store.cancelGeneration()
                } label: {
                    Image(systemName: "stop.circle.fill")
                        .font(.title2)
                }
                .buttonStyle(.plain)
                .foregroundStyle(.red)
            } else {
                Button {
                    submit()
                } label: {
                    Image(systemName: "arrow.up.circle.fill")
                        .font(.title2)
                }
                .buttonStyle(.plain)
                .foregroundStyle(draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? .secondary : Color.accentColor)
                .disabled(draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .padding(12)
    }

    private func submit() {
        let text = draft
        draft = ""
        store.send(prompt: text)
    }
}
