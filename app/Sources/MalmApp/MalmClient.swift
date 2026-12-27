import Foundation
import Observation

struct EngineStats: Codable, Sendable {
    var status: String
    var engine: String
    var version: String
    var backend: String
    var model: String
    var gpuName: String
    var workingSetMib: UInt64
    var maxBufferMib: UInt64
    var decodeTokS: Double
    var prefillTokS: Double
    var ttftMs: Double
    var engramHitRate: Double
    var mtpAcceptRate: Double
    var totalRequests: UInt64
    var totalTokens: UInt64

    enum CodingKeys: String, CodingKey {
        case status, engine, version, backend, model
        case gpuName = "gpu_name"
        case workingSetMib = "working_set_mib"
        case maxBufferMib = "max_buffer_mib"
        case decodeTokS = "decode_tok_s"
        case prefillTokS = "prefill_tok_s"
        case ttftMs = "ttft_ms"
        case engramHitRate = "engram_hit_rate"
        case mtpAcceptRate = "mtp_accept_rate"
        case totalRequests = "total_requests"
        case totalTokens = "total_tokens"
    }
}

struct ChatMessageItem: Identifiable, Sendable {
    let id = UUID()
    let role: String
    var content: String
    var tokPerSec: Double?
    var ttftMs: Double?
    var tokenCount: Int?
}

private struct StreamChunk: Decodable {
    struct Choice: Decodable {
        struct Delta: Decodable {
            let content: String?
        }
        let delta: Delta
    }
    let choices: [Choice]
}

@Observable
@MainActor
final class MalmStore {
    let baseURL = URL(string: "http://127.0.0.1:7420")!

    var stats: EngineStats?
    var isConnected = false
    var isGenerating = false
    var isManagingDaemon = false
    var lastError: String?
    var messages: [ChatMessageItem] = []

    private var pollTask: Task<Void, Never>?
    private var streamTask: Task<Void, Never>?
    private var daemonProcess: Process?

    var compactMenuBarLabel: String? {
        guard isConnected, let s = stats else { return nil }
        if isGenerating || s.status == "generating" || s.decodeTokS > 0 {
            return String(format: "%.0f t/s", s.decodeTokS)
        }
        return nil
    }

    private var didAutoStart = false

    func ensureEngineRunningIfNeeded() {
        guard !didAutoStart else { return }
        didAutoStart = true
        Task {
            await refreshStats()
            if !isConnected && daemonProcess == nil {
                toggleDaemon()
            }
        }
    }

    init() {
        startPolling()
    }

    func startPolling() {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                await self?.refreshStats()
                try? await Task.sleep(for: .seconds(1))
            }
        }
    }

    func refreshStats() async {
        let url = baseURL.appending(path: "v1/stats")
        var req = URLRequest(url: url)
        req.timeoutInterval = 1.5
        do {
            let (data, resp) = try await URLSession.shared.data(for: req)
            guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else {
                isConnected = false
                return
            }
            let decoded = try JSONDecoder().decode(EngineStats.self, from: data)
            stats = decoded
            isConnected = true
            lastError = nil
        } catch {
            isConnected = false
        }
    }

    func toggleDaemon() {
        if let proc = daemonProcess, proc.isRunning {
            proc.terminate()
            daemonProcess = nil
            isManagingDaemon = false
            isConnected = false
            return
        }
        guard let binary = locateMalmBinary() else {
            lastError = "malm binary not found; run `just build` first"
            return
        }
        let proc = Process()
        proc.executableURL = binary
        proc.arguments = ["serve", "--port", "7420"]
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        do {
            try proc.run()
            daemonProcess = proc
            isManagingDaemon = true
            lastError = nil
            Task {
                try? await Task.sleep(for: .milliseconds(250))
                await refreshStats()
            }
        } catch {
            lastError = "Failed to launch malm: \(error.localizedDescription)"
        }
    }

    func shutdownOwnedDaemon() {
        if let proc = daemonProcess, proc.isRunning {
            proc.terminate()
        }
        daemonProcess = nil
    }

    private func locateMalmBinary() -> URL? {
        // 1. Embedded inside Malm.app/Contents/MacOS/malm-engine
        if let execDir = Bundle.main.executableURL?.deletingLastPathComponent() {
            let embedded = execDir.appending(path: "malm-engine")
            if FileManager.default.isExecutableFile(atPath: embedded.path) {
                return embedded
            }
        }
        // 2. Repo dev/release targets relative to cwd or standard path
        let candidates = [
            URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appending(path: "target/malm-release"),
            URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appending(path: "target/malm"),
            URL(fileURLWithPath: "/Users/helge/code/malm/target/malm-release"),
            URL(fileURLWithPath: "/Users/helge/code/malm/target/malm"),
        ]
        return candidates.first { FileManager.default.isExecutableFile(atPath: $0.path) }
    }

    func clearChat() {
        cancelGeneration()
        messages.removeAll()
        lastError = nil
    }

    func cancelGeneration() {
        streamTask?.cancel()
        streamTask = nil
        isGenerating = false
    }

    func send(prompt: String) {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !isGenerating else { return }

        messages.append(ChatMessageItem(role: "user", content: trimmed))
        let assistantIdx = messages.count
        messages.append(ChatMessageItem(role: "assistant", content: ""))
        isGenerating = true
        lastError = nil

        let payloadMessages = messages.prefix(assistantIdx).map { ["role": $0.role, "content": $0.content] }
        let modelID = stats?.model ?? "qwen4-35b-a3b"
        let bodyObj: [String: Any] = [
            "model": modelID,
            "messages": payloadMessages,
            "stream": true,
        ]
        guard let bodyData = try? JSONSerialization.data(withJSONObject: bodyObj) else {
            isGenerating = false
            return
        }

        streamTask = Task { [weak self] in
            guard let self else { return }
            let start = ContinuousClock.now
            var firstTokenTime: ContinuousClock.Instant?
            var chunks = 0

            do {
                var req = URLRequest(url: baseURL.appending(path: "v1/chat/completions"))
                req.httpMethod = "POST"
                req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                req.httpBody = bodyData

                let (bytes, resp) = try await URLSession.shared.bytes(for: req)
                guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else {
                    lastError = "Server returned error status"
                    isGenerating = false
                    return
                }

                for try await line in bytes.lines {
                    if Task.isCancelled { break }
                    guard line.hasPrefix("data: ") else { continue }
                    let jsonStr = String(line.dropFirst(6))
                    if jsonStr == "[DONE]" { break }
                    guard let data = jsonStr.data(using: .utf8),
                          let chunk = try? JSONDecoder().decode(StreamChunk.self, from: data),
                          let delta = chunk.choices.first?.delta.content else { continue }
                    if firstTokenTime == nil {
                        firstTokenTime = ContinuousClock.now
                    }
                    chunks += 1
                    if assistantIdx < messages.count {
                        messages[assistantIdx].content += delta
                    }
                }

                let totalDur = start.duration(to: .now)
                let totalSec = max(Double(totalDur.components.seconds) + Double(totalDur.components.attoseconds) * 1e-18, 0.0001)
                if assistantIdx < messages.count {
                    messages[assistantIdx].tokenCount = chunks
                    messages[assistantIdx].tokPerSec = Double(chunks) / totalSec
                    if let ft = firstTokenTime {
                        let ttftDur = start.duration(to: ft)
                        messages[assistantIdx].ttftMs = (Double(ttftDur.components.seconds) + Double(ttftDur.components.attoseconds) * 1e-18) * 1000.0
                    }
                }
            } catch {
                if !Task.isCancelled {
                    lastError = error.localizedDescription
                }
            }
            isGenerating = false
            await refreshStats()
        }
    }
}
