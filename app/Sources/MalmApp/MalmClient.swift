import AppKit
import Foundation
import Observation
import UniformTypeIdentifiers

enum ReasoningEffort: String, CaseIterable, Identifiable, Sendable {
    case off
    case low
    case high
    case xhigh

    var id: String { rawValue }

    var label: String {
        switch self {
        case .off: return "Off"
        case .low: return "Low"
        case .high: return "High"
        case .xhigh: return "XHigh"
        }
    }
}

struct AttachedImage: Identifiable, Sendable {
    let id = UUID()
    let filename: String
    let mimeType: String
    let data: Data

    var dataURI: String {
        "data:\(mimeType);base64,\(data.base64EncodedString())"
    }

    static func from(url: URL) -> AttachedImage? {
        guard let data = try? Data(contentsOf: url), !data.isEmpty else { return nil }
        guard NSImage(data: data) != nil else { return nil }
        let ext = url.pathExtension.lowercased()
        let mime: String
        switch ext {
        case "jpg", "jpeg": mime = "image/jpeg"
        case "webp": mime = "image/webp"
        case "gif": mime = "image/gif"
        case "heic": mime = "image/heic"
        default:
            // Convert non-standard formats (e.g. TIFF) to PNG for broad multimodal API compatibility
            if ext == "png" {
                mime = "image/png"
            } else if let img = NSImage(data: data), let png = pngData(from: img) {
                return AttachedImage(
                    filename: url.deletingPathExtension().lastPathComponent + ".png",
                    mimeType: "image/png",
                    data: png
                )
            } else {
                mime = "image/png"
            }
        }
        return AttachedImage(filename: url.lastPathComponent, mimeType: mime, data: data)
    }

    static func from(nsImage: NSImage, filename: String = "pasted-image.png") -> AttachedImage? {
        guard let png = pngData(from: nsImage) else { return nil }
        return AttachedImage(filename: filename, mimeType: "image/png", data: png)
    }

    private static func pngData(from image: NSImage) -> Data? {
        guard let tiff = image.tiffRepresentation,
              let rep = NSBitmapImageRep(data: tiff)
        else { return nil }
        return rep.representation(using: .png, properties: [:])
    }
}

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
    var visionReady: Bool
    var reasoningEffortDefault: String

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
        case visionReady = "vision_ready"
        case reasoningEffortDefault = "reasoning_effort_default"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        status = try c.decode(String.self, forKey: .status)
        engine = try c.decode(String.self, forKey: .engine)
        version = try c.decode(String.self, forKey: .version)
        backend = try c.decode(String.self, forKey: .backend)
        model = try c.decode(String.self, forKey: .model)
        gpuName = try c.decode(String.self, forKey: .gpuName)
        workingSetMib = try c.decode(UInt64.self, forKey: .workingSetMib)
        maxBufferMib = try c.decode(UInt64.self, forKey: .maxBufferMib)
        decodeTokS = try c.decode(Double.self, forKey: .decodeTokS)
        prefillTokS = try c.decode(Double.self, forKey: .prefillTokS)
        ttftMs = try c.decode(Double.self, forKey: .ttftMs)
        engramHitRate = try c.decode(Double.self, forKey: .engramHitRate)
        mtpAcceptRate = try c.decode(Double.self, forKey: .mtpAcceptRate)
        totalRequests = try c.decode(UInt64.self, forKey: .totalRequests)
        totalTokens = try c.decode(UInt64.self, forKey: .totalTokens)
        visionReady = try c.decodeIfPresent(Bool.self, forKey: .visionReady) ?? false
        reasoningEffortDefault = try c.decodeIfPresent(String.self, forKey: .reasoningEffortDefault) ?? "off"
    }
}

struct ChatMessageItem: Identifiable, Sendable {
    let id = UUID()
    let role: String
    var content: String
    var reasoning: String = ""
    var isThinking: Bool = false
    var thinkingSeconds: Double?
    var images: [AttachedImage] = []
    var tokPerSec: Double?
    var ttftMs: Double?
    var tokenCount: Int?
}

private struct StreamChunk: Decodable {
    struct Choice: Decodable {
        struct Delta: Decodable {
            let content: String?
            let reasoningContent: String?

            enum CodingKeys: String, CodingKey {
                case content
                case reasoningContent = "reasoning_content"
            }
        }
        let delta: Delta
    }
    let choices: [Choice]
}

/// Handles fallback inline `<think>...</think>` tags if a model or server ever emits them inside `delta.content`.
private struct InlineThinkParser {
    private var inThink = false
    private var pending = ""
    private let openTag = "<think>"
    private let closeTag = "</think>"

    mutating func consume(_ chunk: String) -> (reasoning: String, content: String, insideThink: Bool) {
        pending += chunk
        var outReasoning = ""
        var outContent = ""

        while !pending.isEmpty {
            let tag = inThink ? closeTag : openTag
            if let range = pending.range(of: tag) {
                let before = String(pending[..<range.lowerBound])
                if inThink {
                    outReasoning += before
                } else {
                    outContent += before
                }
                pending = String(pending[range.upperBound...])
                inThink.toggle()
            } else {
                // Keep any trailing prefix that could be the start of `tag`
                let hold = trailingPartialTagLength(pending, tag: tag)
                let emitCount = pending.count - hold
                if emitCount > 0 {
                    let idx = pending.index(pending.startIndex, offsetBy: emitCount)
                    let ready = String(pending[..<idx])
                    pending = String(pending[idx...])
                    if inThink {
                        outReasoning += ready
                    } else {
                        outContent += ready
                    }
                }
                break
            }
        }
        return (outReasoning, outContent, inThink)
    }

    mutating func flush() -> (reasoning: String, content: String) {
        defer { pending = "" }
        if inThink {
            return (pending, "")
        }
        return ("", pending)
    }

    private func trailingPartialTagLength(_ text: String, tag: String) -> Int {
        let maxCheck = min(text.count, tag.count - 1)
        guard maxCheck > 0 else { return 0 }
        for len in stride(from: maxCheck, through: 1, by: -1) {
            if text.hasSuffix(tag.prefix(len)) {
                return len
            }
        }
        return 0
    }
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
    var decodeHistory: [Double] = []
    let hostMemoryMib: UInt64 = ProcessInfo.processInfo.physicalMemory / (1024 * 1024)

    var sessionTurns: Int {
        messages.filter { $0.role == "user" }.count
    }

    var sessionOutputTokens: Int {
        messages.compactMap(\.tokenCount).reduce(0, +)
    }

    var sessionAvgTokS: Double? {
        let vals = messages.compactMap(\.tokPerSec).filter { $0 > 0 }
        guard !vals.isEmpty else { return nil }
        return vals.reduce(0, +) / Double(vals.count)
    }

    var sessionAvgTtftMs: Double? {
        let vals = messages.compactMap(\.ttftMs).filter { $0 > 0 }
        guard !vals.isEmpty else { return nil }
        return vals.reduce(0, +) / Double(vals.count)
    }

    private(set) var isPopoverVisible = false
    private(set) var isChatVisible = false

    private var pollTask: Task<Void, Never>?
    private var streamTask: Task<Void, Never>?
    private var daemonProcess: Process?
    private var didAutoStart = false

    /// Strictly nil when idle so the status bar item stays compact (~29px) and avoids MacBook Pro notch clipping.
    var compactMenuBarLabel: String? {
        guard isConnected, let s = stats else { return nil }
        if isGenerating || s.status == "generating" {
            return String(format: "%.0f t/s", s.decodeTokS)
        }
        return nil
    }

    private var currentPollInterval: Duration {
        if isGenerating || stats?.status == "generating" || isPopoverVisible || isChatVisible {
            return .seconds(1)
        }
        return isConnected ? .seconds(5) : .seconds(8)
    }

    init() {
        startPolling(immediate: false)
    }

    func setPopoverVisible(_ visible: Bool) {
        isPopoverVisible = visible
        if visible {
            startPolling(immediate: true)
        }
    }

    func setChatVisible(_ visible: Bool) {
        isChatVisible = visible
        if visible {
            startPolling(immediate: true)
        }
    }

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

    func startPolling(immediate: Bool = true) {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            guard let self else { return }
            if immediate {
                await self.refreshStats()
            }
            while !Task.isCancelled {
                let interval = self.currentPollInterval
                try? await Task.sleep(for: interval)
                if Task.isCancelled { break }
                await self.refreshStats()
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
            if decoded.decodeTokS > 0 {
                if decodeHistory.last != decoded.decodeTokS || decoded.status == "generating" {
                    decodeHistory.append(decoded.decodeTokS)
                    if decodeHistory.count > 36 {
                        decodeHistory.removeFirst(decodeHistory.count - 36)
                    }
                }
            }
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
        if let execDir = Bundle.main.executableURL?.deletingLastPathComponent() {
            let embedded = execDir.appending(path: "malm-engine")
            if FileManager.default.isExecutableFile(atPath: embedded.path) {
                return embedded
            }
        }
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
        if let lastIdx = messages.indices.last, messages[lastIdx].isThinking {
            messages[lastIdx].isThinking = false
        }
        isGenerating = false
    }

    func send(
        prompt: String,
        images: [AttachedImage] = [],
        reasoningEffort: ReasoningEffort = .off,
        systemPrompt: String = ""
    ) {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard (!trimmed.isEmpty || !images.isEmpty), !isGenerating else { return }

        messages.append(ChatMessageItem(role: "user", content: trimmed, images: images))
        let assistantIdx = messages.count
        messages.append(ChatMessageItem(
            role: "assistant",
            content: "",
            reasoning: "",
            isThinking: reasoningEffort != .off
        ))
        isGenerating = true
        lastError = nil
        startPolling(immediate: false)

        var payloadMessages: [[String: Any]] = []
        let trimmedSystem = systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedSystem.isEmpty {
            payloadMessages.append(["role": "system", "content": trimmedSystem])
        }
        for msg in messages.prefix(assistantIdx) {
            if msg.role == "user" && !msg.images.isEmpty {
                var parts: [[String: Any]] = []
                if !msg.content.isEmpty {
                    parts.append(["type": "text", "text": msg.content])
                }
                for img in msg.images {
                    parts.append([
                        "type": "image_url",
                        "image_url": ["url": img.dataURI],
                    ])
                }
                payloadMessages.append(["role": msg.role, "content": parts])
            } else {
                var entry: [String: Any] = ["role": msg.role, "content": msg.content]
                if msg.role == "assistant", !msg.reasoning.isEmpty {
                    entry["reasoning_content"] = msg.reasoning
                }
                payloadMessages.append(entry)
            }
        }

        let modelID = stats?.model ?? "qwen4-35b-a3b"
        let bodyObj: [String: Any] = [
            "model": modelID,
            "messages": payloadMessages,
            "stream": true,
            "reasoning_effort": reasoningEffort.rawValue,
        ]
        guard let bodyData = try? JSONSerialization.data(withJSONObject: bodyObj) else {
            isGenerating = false
            return
        }

        streamTask = Task { [weak self] in
            guard let self else { return }
            let start = ContinuousClock.now
            var firstTokenTime: ContinuousClock.Instant?
            var thinkingStart: ContinuousClock.Instant? = reasoningEffort != .off ? start : nil
            var chunks = 0
            var inlineParser = InlineThinkParser()

            func elapsedSeconds(from origin: ContinuousClock.Instant) -> Double {
                let d = origin.duration(to: .now)
                return max(Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18, 0.0)
            }

            do {
                var req = URLRequest(url: baseURL.appending(path: "v1/chat/completions"))
                req.httpMethod = "POST"
                req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                req.httpBody = bodyData

                let (bytes, resp) = try await URLSession.shared.bytes(for: req)
                guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else {
                    lastError = "Server returned error status"
                    if assistantIdx < messages.count {
                        messages[assistantIdx].isThinking = false
                    }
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
                          let delta = chunk.choices.first?.delta
                    else { continue }

                    if let rPiece = delta.reasoningContent, !rPiece.isEmpty {
                        if firstTokenTime == nil { firstTokenTime = ContinuousClock.now }
                        if thinkingStart == nil { thinkingStart = ContinuousClock.now }
                        chunks += 1
                        if assistantIdx < messages.count {
                            messages[assistantIdx].isThinking = true
                            messages[assistantIdx].reasoning += rPiece
                            if let ts = thinkingStart {
                                messages[assistantIdx].thinkingSeconds = elapsedSeconds(from: ts)
                            }
                        }
                    }

                    if let cPiece = delta.content, !cPiece.isEmpty {
                        if firstTokenTime == nil { firstTokenTime = ContinuousClock.now }
                        chunks += 1
                        let parsed = inlineParser.consume(cPiece)
                        if assistantIdx < messages.count {
                            if !parsed.reasoning.isEmpty {
                                if thinkingStart == nil { thinkingStart = ContinuousClock.now }
                                messages[assistantIdx].isThinking = true
                                messages[assistantIdx].reasoning += parsed.reasoning
                                if let ts = thinkingStart {
                                    messages[assistantIdx].thinkingSeconds = elapsedSeconds(from: ts)
                                }
                            }
                            if !parsed.content.isEmpty {
                                if messages[assistantIdx].isThinking {
                                    messages[assistantIdx].isThinking = false
                                    if let ts = thinkingStart {
                                        messages[assistantIdx].thinkingSeconds = elapsedSeconds(from: ts)
                                    }
                                }
                                messages[assistantIdx].content += parsed.content
                            } else if parsed.insideThink {
                                if thinkingStart == nil { thinkingStart = ContinuousClock.now }
                                messages[assistantIdx].isThinking = true
                            }
                        }
                    }
                }

                // Flush any buffered partial inline tag characters
                let tail = inlineParser.flush()
                if assistantIdx < messages.count {
                    if !tail.reasoning.isEmpty {
                        messages[assistantIdx].reasoning += tail.reasoning
                    }
                    if !tail.content.isEmpty {
                        messages[assistantIdx].content += tail.content
                    }
                    if messages[assistantIdx].isThinking {
                        messages[assistantIdx].isThinking = false
                        if let ts = thinkingStart, !messages[assistantIdx].reasoning.isEmpty {
                            messages[assistantIdx].thinkingSeconds = elapsedSeconds(from: ts)
                        }
                    }
                }

                let totalSec = max(elapsedSeconds(from: start), 0.0001)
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
                if assistantIdx < messages.count {
                    messages[assistantIdx].isThinking = false
                }
            }
            isGenerating = false
            await refreshStats()
        }
    }
}
