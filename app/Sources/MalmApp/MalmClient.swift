import AppKit
import Foundation
import Observation
import UniformTypeIdentifiers

// MARK: - App Navigation & Reasoning

enum AppTab: String, CaseIterable, Identifiable, Sendable {
    case monitor
    case chat

    var id: String { rawValue }
}

enum ReasoningEffort: String, CaseIterable, Identifiable, Sendable {
    case off
    case low
    case high
    case xhigh

    var id: String { rawValue }

    var label: String {
        switch self {
        case .off: "Off"
        case .low: "Low"
        case .high: "High"
        case .xhigh: "Max"
        }
    }
}

enum StreamingPhase: Equatable, Sendable {
    case readingPrompt
    case thinking
    case writingReply

    var statusText: String {
        switch self {
        case .readingPrompt: "Reading prompt"
        case .thinking: "Thinking"
        case .writingReply: "Writing reply"
        }
    }
}

enum EngineStatusMode: Equatable, Sendable {
    case ready
    case answering
    case loading
    case stopped
    case failed(String)

    var isUp: Bool {
        self == .ready || self == .answering
    }

    var isLoading: Bool {
        self == .loading
    }

    var dotKind: StatusDotKind {
        switch self {
        case .ready: .ready
        case .answering, .loading: .busy
        case .stopped: .stopped
        case .failed: .failed
        }
    }
}

// MARK: - Attachments (Text Files + Images when vision_ready == true)

struct AttachedTextFile: Identifiable, Codable, Equatable, Sendable {
    let id: UUID
    let filename: String
    let byteCount: Int
    let content: String
    let isImage: Bool
    let mimeType: String?
    let imageBase64: String?
    let imageWidth: Int?
    let imageHeight: Int?

    init(id: UUID = UUID(), filename: String, byteCount: Int, content: String) {
        self.id = id
        self.filename = filename
        self.byteCount = byteCount
        self.content = content
        self.isImage = false
        self.mimeType = nil
        self.imageBase64 = nil
        self.imageWidth = nil
        self.imageHeight = nil
    }

    init(
        id: UUID = UUID(),
        imageFilename: String,
        byteCount: Int,
        mimeType: String,
        imageBase64: String,
        width: Int,
        height: Int
    ) {
        self.id = id
        self.filename = imageFilename
        self.byteCount = byteCount
        self.content = ""
        self.isImage = true
        self.mimeType = mimeType
        self.imageBase64 = imageBase64
        self.imageWidth = width
        self.imageHeight = height
    }

    enum CodingKeys: String, CodingKey {
        case id, filename, byteCount, content, isImage, mimeType, imageBase64, imageWidth, imageHeight
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id)
        filename = try c.decode(String.self, forKey: .filename)
        byteCount = try c.decode(Int.self, forKey: .byteCount)
        content = try c.decodeIfPresent(String.self, forKey: .content) ?? ""
        isImage = try c.decodeIfPresent(Bool.self, forKey: .isImage) ?? false
        mimeType = try c.decodeIfPresent(String.self, forKey: .mimeType)
        imageBase64 = try c.decodeIfPresent(String.self, forKey: .imageBase64)
        imageWidth = try c.decodeIfPresent(Int.self, forKey: .imageWidth)
        imageHeight = try c.decodeIfPresent(Int.self, forKey: .imageHeight)
    }

    var dataURI: String? {
        guard isImage, let mimeType, let imageBase64 else { return nil }
        return "data:\(mimeType);base64,\(imageBase64)"
    }

    var nsImage: NSImage? {
        guard isImage, let imageBase64, let data = Data(base64Encoded: imageBase64) else { return nil }
        return NSImage(data: data)
    }

    var estimatedTokens: Int {
        if isImage {
            if let w = imageWidth, let h = imageHeight, w > 0, h > 0 {
                let gridW = max(1, (w + 31) / 32)
                let gridH = max(1, (h + 31) / 32)
                return max(16, min(1024, gridW * gridH))
            }
            return 256
        }
        return max(1, Int(ceil(Double(byteCount) / 4.0)))
    }
}

enum FileAttachmentResult {
    case accepted(AttachedTextFile)
    case rejected(String)
}

enum TextFileLoader {
    static let maxBytes = 4_000_000
    static let maxImageBytes = 20_000_000
    private static let maxImageDimension: CGFloat = 1536
    private static let imageExtensions: Set<String> = [
        "png", "jpg", "jpeg", "gif", "webp", "heic", "heif", "tiff", "tif", "bmp", "ico", "avif",
    ]

    static func load(url: URL, visionReady: Bool) -> FileAttachmentResult {
        let name = url.lastPathComponent
        let ext = url.pathExtension.lowercased()

        // Check UTType or extension for images
        let isImageExt = imageExtensions.contains(ext)
        let isImageUTType = (try? url.resourceValues(forKeys: [.contentTypeKey]).contentType)?.conforms(to: .image) ?? false
        if isImageExt || isImageUTType {
            if !visionReady {
                return .rejected("\(name) is an image, and vision is not loaded.")
            }
            guard let data = try? Data(contentsOf: url) else {
                return .rejected("Could not read \(name).")
            }
            return loadImageData(data, filename: name, fileExtension: ext, visionReady: visionReady)
        }

        guard let data = try? Data(contentsOf: url) else {
            return .rejected("Could not read \(name).")
        }

        if data.count > maxBytes {
            return .rejected("\(name) is too large for the context.")
        }

        // Binary check: NUL byte or non-UTF8
        if data.contains(0) {
            return .rejected("\(name) is not a text file.")
        }

        guard let text = String(data: data, encoding: .utf8) ?? String(data: data, encoding: .isoLatin1) else {
            return .rejected("\(name) is not a text file.")
        }

        return .accepted(AttachedTextFile(filename: name, byteCount: data.count, content: text))
    }

    static func loadImageData(
        _ data: Data,
        filename: String,
        fileExtension ext: String = "png",
        visionReady: Bool
    ) -> FileAttachmentResult {
        guard visionReady else {
            return .rejected("\(filename) is an image, and vision is not loaded.")
        }
        if data.count > maxImageBytes {
            return .rejected("\(filename) is too large (>20 MB).")
        }
        guard let nsImage = NSImage(data: data),
              let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil)
        else {
            return .rejected("Could not decode image \(filename).")
        }

        let origW = cgImage.width
        let origH = cgImage.height
        guard origW > 0, origH > 0 else {
            return .rejected("Could not decode image \(filename).")
        }

        // Preserve original PNG/JPEG bytes when within dimension & size limits;
        // otherwise transcode/downscale cleanly to PNG or JPEG so Vision prefill stays fast.
        let needsResize = CGFloat(max(origW, origH)) > maxImageDimension
        let isDirectPNG = ext == "png" && !needsResize && data.count <= 6_000_000
        let isDirectJPEG = (ext == "jpg" || ext == "jpeg") && !needsResize && data.count <= 6_000_000

        if isDirectPNG {
            return .accepted(AttachedTextFile(
                imageFilename: filename,
                byteCount: data.count,
                mimeType: "image/png",
                imageBase64: data.base64EncodedString(),
                width: origW,
                height: origH
            ))
        }
        if isDirectJPEG {
            return .accepted(AttachedTextFile(
                imageFilename: filename,
                byteCount: data.count,
                mimeType: "image/jpeg",
                imageBase64: data.base64EncodedString(),
                width: origW,
                height: origH
            ))
        }

        let scale = needsResize ? (maxImageDimension / CGFloat(max(origW, origH))) : 1.0
        let outW = max(1, Int(round(CGFloat(origW) * scale)))
        let outH = max(1, Int(round(CGFloat(origH) * scale)))

        guard let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil,
            pixelsWide: outW,
            pixelsHigh: outH,
            bitsPerSample: 8,
            samplesPerPixel: 4,
            hasAlpha: true,
            isPlanar: false,
            colorSpaceName: .deviceRGB,
            bytesPerRow: 0,
            bitsPerPixel: 0
        ) else {
            return .rejected("Could not encode image \(filename).")
        }
        rep.size = NSSize(width: outW, height: outH)
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
        NSGraphicsContext.current?.imageInterpolation = .high
        nsImage.draw(
            in: NSRect(x: 0, y: 0, width: outW, height: outH),
            from: .zero,
            operation: .copy,
            fraction: 1.0
        )
        NSGraphicsContext.restoreGraphicsState()

        if let jpeg = rep.representation(using: .jpeg, properties: [.compressionFactor: 0.9]),
           jpeg.count <= 6_000_000
        {
            return .accepted(AttachedTextFile(
                imageFilename: filename,
                byteCount: jpeg.count,
                mimeType: "image/jpeg",
                imageBase64: jpeg.base64EncodedString(),
                width: outW,
                height: outH
            ))
        }
        if let png = rep.representation(using: .png, properties: [:]) {
            return .accepted(AttachedTextFile(
                imageFilename: filename,
                byteCount: png.count,
                mimeType: "image/png",
                imageBase64: png.base64EncodedString(),
                width: outW,
                height: outH
            ))
        }
        return .rejected("Could not encode image \(filename).")
    }
}

// MARK: - Engine Stats & Request History

struct EngineRequestStat: Codable, Sendable {
    let id: UInt64
    let promptTokens: UInt64
    let outputTokens: UInt64
    let ttftMs: Double
    let prefillTokS: Double
    let decodeTokS: Double
    let mtpAcceptRate: Double
    let engramHitRate: Double
    let draftingEnabled: Bool

    enum CodingKeys: String, CodingKey {
        case id
        case promptTokens = "prompt_tokens"
        case outputTokens = "output_tokens"
        case ttftMs = "ttft_ms"
        case prefillTokS = "prefill_tok_s"
        case decodeTokS = "decode_tok_s"
        case mtpAcceptRate = "mtp_accept_rate"
        case engramHitRate = "engram_hit_rate"
        case draftingEnabled = "drafting_enabled"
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
    var allocatedMib: UInt64?
    var engramCacheMib: UInt64?
    var maxCtx: UInt64?
    var decodeTokS: Double
    var prefillTokS: Double
    var ttftMs: Double
    var engramHitRate: Double
    var mtpAcceptRate: Double
    var totalRequests: UInt64
    var totalTokens: UInt64
    var visionReady: Bool
    var drafter: String?
    var kvQuant: String?
    var reasoningEffortDefault: String
    var recentRequests: [EngineRequestStat]?

    enum CodingKeys: String, CodingKey {
        case status, engine, version, backend, model
        case gpuName = "gpu_name"
        case workingSetMib = "working_set_mib"
        case maxBufferMib = "max_buffer_mib"
        case allocatedMib = "allocated_mib"
        case engramCacheMib = "engram_cache_mib"
        case maxCtx = "max_ctx"
        case decodeTokS = "decode_tok_s"
        case prefillTokS = "prefill_tok_s"
        case ttftMs = "ttft_ms"
        case engramHitRate = "engram_hit_rate"
        case mtpAcceptRate = "mtp_accept_rate"
        case totalRequests = "total_requests"
        case totalTokens = "total_tokens"
        case visionReady = "vision_ready"
        case drafter
        case kvQuant = "kv_quant"
        case reasoningEffortDefault = "reasoning_effort_default"
        case recentRequests = "recent_requests"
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
        allocatedMib = try c.decodeIfPresent(UInt64.self, forKey: .allocatedMib)
        engramCacheMib = try c.decodeIfPresent(UInt64.self, forKey: .engramCacheMib)
        maxCtx = try c.decodeIfPresent(UInt64.self, forKey: .maxCtx)
        decodeTokS = try c.decode(Double.self, forKey: .decodeTokS)
        prefillTokS = try c.decode(Double.self, forKey: .prefillTokS)
        ttftMs = try c.decode(Double.self, forKey: .ttftMs)
        engramHitRate = try c.decode(Double.self, forKey: .engramHitRate)
        mtpAcceptRate = try c.decode(Double.self, forKey: .mtpAcceptRate)
        totalRequests = try c.decode(UInt64.self, forKey: .totalRequests)
        totalTokens = try c.decode(UInt64.self, forKey: .totalTokens)
        visionReady = try c.decodeIfPresent(Bool.self, forKey: .visionReady) ?? false
        drafter = try c.decodeIfPresent(String.self, forKey: .drafter)
        kvQuant = try c.decodeIfPresent(String.self, forKey: .kvQuant)
        reasoningEffortDefault = try c.decodeIfPresent(String.self, forKey: .reasoningEffortDefault) ?? "off"
        recentRequests = try c.decodeIfPresent([EngineRequestStat].self, forKey: .recentRequests)
    }
}

struct RequestRecord: Identifiable, Equatable, Sendable {
    let id: UInt64
    let seenAt: Date
    let promptTokens: Int
    let outputTokens: Int
    let ttftSeconds: Double
    let prefillTokS: Double
    let decodeTokS: Double
    let acceptPercent: Double? // nil if drafting was off
    let cacheHitPercent: Double

    var timeString: String {
        Self.timeFormatter.string(from: seenAt)
    }

    var writeSeconds: Double {
        guard decodeTokS > 0 else { return 0 }
        return Double(outputTokens) / decodeTokS
    }

    var totalSeconds: Double {
        ttftSeconds + writeSeconds
    }

    var contextTokens: Int {
        promptTokens + outputTokens
    }

    private static let timeFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss"
        return f
    }()
}

// MARK: - Chat Models & Persistence

struct ChatTurn: Identifiable, Codable, Equatable, Sendable {
    let id: UUID
    var userPrompt: String
    var attachedFiles: [AttachedTextFile]
    var reasoning: String
    var content: String
    var promptTokens: Int
    var thinkingTokens: Int
    var replyTokens: Int
    var ttftSeconds: Double?
    var thinkingSeconds: Double?
    var decodeTokS: Double?
    var mtpAcceptRate: Double? // nil when stopped or drafting off
    var draftingOff: Bool
    var wasStopped: Bool
    var hitReplyLimit: Bool
    var errorMessage: String?

    init(
        id: UUID = UUID(),
        userPrompt: String,
        attachedFiles: [AttachedTextFile] = [],
        reasoning: String = "",
        content: String = "",
        promptTokens: Int = 0,
        thinkingTokens: Int = 0,
        replyTokens: Int = 0,
        ttftSeconds: Double? = nil,
        thinkingSeconds: Double? = nil,
        decodeTokS: Double? = nil,
        mtpAcceptRate: Double? = nil,
        draftingOff: Bool = false,
        wasStopped: Bool = false,
        hitReplyLimit: Bool = false,
        errorMessage: String? = nil
    ) {
        self.id = id
        self.userPrompt = userPrompt
        self.attachedFiles = attachedFiles
        self.reasoning = reasoning
        self.content = content
        self.promptTokens = promptTokens
        self.thinkingTokens = thinkingTokens
        self.replyTokens = replyTokens
        self.ttftSeconds = ttftSeconds
        self.thinkingSeconds = thinkingSeconds
        self.decodeTokS = decodeTokS
        self.mtpAcceptRate = mtpAcceptRate
        self.draftingOff = draftingOff
        self.wasStopped = wasStopped
        self.hitReplyLimit = hitReplyLimit
        self.errorMessage = errorMessage
    }

    var totalOutputTokens: Int {
        thinkingTokens + replyTokens
    }
}

struct ChatSession: Identifiable, Codable, Equatable, Sendable {
    let id: UUID
    var title: String
    var updatedAt: Date
    var turns: [ChatTurn]

    init(id: UUID = UUID(), title: String = "New chat", updatedAt: Date = Date(), turns: [ChatTurn] = []) {
        self.id = id
        self.title = title
        self.updatedAt = updatedAt
        self.turns = turns
    }
}

// MARK: - SSE Parsing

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
        let finishReason: String?

        enum CodingKeys: String, CodingKey {
            case delta
            case finishReason = "finish_reason"
        }
    }
    struct Usage: Decodable {
        let promptTokens: Int?
        let completionTokens: Int?

        enum CodingKeys: String, CodingKey {
            case promptTokens = "prompt_tokens"
            case completionTokens = "completion_tokens"
        }
    }
    let choices: [Choice]
    let usage: Usage?
}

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

// MARK: - MalmStore

@Observable
@MainActor
final class MalmStore {
    let baseURL = URL(string: "http://127.0.0.1:7420")!
    let apiURLString = "http://127.0.0.1:7420/v1"
    var contextLimit: Int {
        if let ctx = stats?.maxCtx, ctx > 0 {
            return Int(ctx)
        }
        return 65536
    }

    // Navigation & toast
    var selectedTab: AppTab = .monitor
    var toastMessage: String?

    // Engine state
    var stats: EngineStats?
    var engineMode: EngineStatusMode = .stopped
    var isManagingDaemon = false
    var engineStartedAt: Date?
    var loadingStartedAt: Date?
    var busyStartedAt: Date?
    var nowTick = Date()
    var lastColdStartSeconds: Double?

    // Request history (retained when engine stops per design spec)
    var requests: [RequestRecord] = []
    private var seenRequestTimes: [UInt64: Date] = [:]
    private var lastObservedTotalRequests: UInt64 = 0
    private var lastObservedTotalTokens: UInt64 = 0

    // Chat state & persistence
    var savedChats: [ChatSession] = []
    var activeChatID: UUID
    var turns: [ChatTurn] = []
    var chatTitle: String = "New chat"

    // Live generation state
    var isGenerating = false
    var streamingPhase: StreamingPhase?
    var liveElapsedSeconds: Double = 0
    var activeTurnID: UUID?

    // Generation settings (persisted in UserDefaults)
    var replyLimit: Int {
        didSet { UserDefaults.standard.set(replyLimit, forKey: "malm.replyLimit") }
    }
    var temperature: Double {
        didSet { UserDefaults.standard.set(temperature, forKey: "malm.temperature") }
    }
    var topP: Double {
        didSet { UserDefaults.standard.set(topP, forKey: "malm.topP") }
    }
    var reasoningEffort: ReasoningEffort {
        didSet { UserDefaults.standard.set(reasoningEffort.rawValue, forKey: "malm.reasoningEffort") }
    }
    var systemPrompt: String {
        didSet { UserDefaults.standard.set(systemPrompt, forKey: "malm.systemPrompt") }
    }

    let hostMemoryMib: UInt64 = ProcessInfo.processInfo.physicalMemory / (1024 * 1024)

    // Visibility & tasks
    private(set) var isPopoverVisible = false
    private(set) var isMainWindowVisible = false
    private var pollTask: Task<Void, Never>?
    private var tickTask: Task<Void, Never>?
    private var streamTask: Task<Void, Never>?
    private var toastTask: Task<Void, Never>?
    private var daemonProcess: Process?
    private var didAutoStart = false

    // MARK: - Computed Properties

    var isConnected: Bool {
        engineMode.isUp
    }

    var isBusy: Bool {
        isGenerating || engineMode == .answering
    }

    var modelName: String {
        stats?.model ?? "qwen4-35b-a3b"
    }

    var gpuName: String {
        stats?.gpuName ?? "Apple M2 Max"
    }

    var engineVersion: String {
        stats?.version ?? "0.3.0"
    }

    var workingSetMib: UInt64 {
        stats?.workingSetMib ?? 21845 // ~21.3 GiB fallback only if no stats seen yet
    }

    /// Only returns a value when the engine explicitly reported `allocated_mib > 0`.
    var allocatedMib: UInt64? {
        guard engineMode.isUp, let alloc = stats?.allocatedMib, alloc > 0 else { return nil }
        return alloc
    }

    var engramCacheMib: UInt64? {
        guard engineMode.isUp, let cache = stats?.engramCacheMib, cache > 0 else { return nil }
        return cache
    }

    var isVisionReady: Bool {
        engineMode.isUp && stats?.visionReady == true
    }

    var drafterLabel: String {
        guard engineMode.isUp else { return "—" }
        switch stats?.drafter {
        case "dflash2+hybrid": return "DFlash2 + Hybrid"
        case "mtp": return "blk.40 MTP"
        case "none": return "Off"
        case let other? where !other.isEmpty: return other
        default: return "—"
        }
    }

    var kvQuantLabel: String {
        guard engineMode.isUp else { return "—" }
        switch stats?.kvQuant {
        case let q? where !q.isEmpty && q != "none": return q
        default: return "—"
        }
    }

    var loadingElapsedSeconds: Double {
        guard let start = loadingStartedAt else { return 0 }
        return max(0, nowTick.timeIntervalSince(start))
    }

    var answeringElapsedSeconds: Double {
        if isGenerating {
            return liveElapsedSeconds
        }
        guard let start = busyStartedAt else { return 0 }
        return max(0, nowTick.timeIntervalSince(start))
    }

    var uptimeSeconds: TimeInterval? {
        guard engineMode.isUp, let started = engineStartedAt else { return nil }
        return max(0, nowTick.timeIntervalSince(started))
    }

    var lastPrefillTokS: Double {
        if let latest = requests.last, latest.prefillTokS > 0 {
            return latest.prefillTokS
        }
        if let s = stats, s.prefillTokS > 0 {
            return s.prefillTokS
        }
        return 310.0
    }

    /// Cold (uncached) prefill throughput estimate: avoids letting a 2,500+ tok/s prefix-cached
    /// follow-up skew cold turn-1 TTFT estimates.
    var estimatedColdPrefillTokS: Double {
        let coldCandidates = requests.suffix(12).map(\.prefillTokS).filter { $0 > 0 && $0 <= 650 }
        if let lastCold = coldCandidates.last {
            return lastCold
        }
        return lastPrefillTokS
    }

    var hasMeasuredPrefillSpeed: Bool {
        (requests.last?.prefillTokS ?? 0) > 0 || (stats?.prefillTokS ?? 0) > 0
    }

    /// Estimates TTFT accounting for Sprint G multi-turn prefix caching:
    /// - Turn 1 (cold): full prompt is prefilled.
    /// - Turn 2+ (Thinking Off): live prefix cache hits all prior turns; only new draft/files are prefilled.
    /// - Turn 2+ (Thinking On): turn-boundary checkpoint hits prior prompt; last reply + new draft/files are prefilled.
    func estimateWaitSeconds(draft: String, files: [AttachedTextFile]) -> Double? {
        guard hasMeasuredPrefillSpeed else { return nil }
        let rate = max(estimatedColdPrefillTokS, 1.0)
        let newTokens = estimateDraftTokens(draft: draft, files: files)
        if turns.isEmpty {
            return Double(max(newTokens, 1)) / rate
        }
        let suffixTokens: Int
        if reasoningEffort == .off {
            suffixTokens = max(newTokens + 12, 1)
        } else {
            let lastReply = turns.last?.replyTokens ?? 0
            suffixTokens = max(newTokens + lastReply + 16, 1)
        }
        return Double(suffixTokens) / rate
    }

    /// Label shown on the header model/status pill.
    var headerStatusLabel: String {
        switch engineMode {
        case .ready, .answering:
            return modelName
        case .stopped:
            return "Stopped"
        case .loading:
            return String(format: "Loading %.0f s", loadingElapsedSeconds)
        case .failed:
            return "Not running"
        }
    }

    /// Engine menu headline.
    var menuStatusTitle: String {
        switch engineMode {
        case .ready:
            return isGenerating ? "Engine answering" : "Engine ready"
        case .answering:
            return "Engine answering"
        case .loading:
            return "Loading model"
        case .stopped:
            return "Engine stopped"
        case .failed:
            return "Engine did not start"
        }
    }

    /// Footer status text.
    var footerStatusText: String {
        if let phase = streamingPhase, isGenerating {
            return phase.statusText
        }
        switch engineMode {
        case .ready: return "Ready"
        case .answering: return "Answering"
        case .loading: return "Loading model"
        case .stopped: return "Stopped"
        case .failed: return "Engine did not start"
        }
    }

    var footerDotKind: StatusDotKind {
        if isGenerating { return .busy }
        return engineMode.dotKind
    }

    var failedErrorMessage: String? {
        if case .failed(let msg) = engineMode { return msg }
        return nil
    }

    /// Last 24 non-zero decode speeds for sparklines (Chat right column & Menu bar popover).
    /// Excludes 1-token prefill-only requests (`decode_tok_s == 0.0`).
    var recentDecodeSpeeds: [Double] {
        let fromReqs = requests.filter { $0.decodeTokS > 0 }.suffix(24).map(\.decodeTokS)
        if !fromReqs.isEmpty { return fromReqs }
        let fromTurns = turns.compactMap(\.decodeTokS).filter { $0 > 0 }.suffix(24)
        return Array(fromTurns)
    }

    /// Base conversation token count already in context for the current chat.
    var conversationBaseTokens: Int {
        guard let last = turns.last else { return 0 }
        return last.promptTokens + last.replyTokens + 8
    }

    /// Current context used in Chat (including active streaming turn if any).
    var chatContextUsedTokens: Int {
        guard let last = turns.last else { return 0 }
        return last.promptTokens + last.totalOutputTokens
    }

    // MARK: - Init

    init() {
        let ud = UserDefaults.standard
        let savedLimit = ud.integer(forKey: "malm.replyLimit")
        self.replyLimit = [256, 512, 1024, 2048, 4096, 8192].contains(savedLimit) ? savedLimit : 2048

        if ud.object(forKey: "malm.temperature") != nil {
            self.temperature = ud.double(forKey: "malm.temperature")
        } else {
            self.temperature = 0.0
        }

        if ud.object(forKey: "malm.topP") != nil {
            self.topP = ud.double(forKey: "malm.topP")
        } else {
            self.topP = 0.95
        }

        if let raw = ud.string(forKey: "malm.reasoningEffort"), let eff = ReasoningEffort(rawValue: raw) {
            self.reasoningEffort = eff
        } else {
            self.reasoningEffort = .high
        }

        self.systemPrompt = ud.string(forKey: "malm.systemPrompt") ?? ""

        if ud.object(forKey: "malm.lastColdStartSeconds") != nil {
            let v = ud.double(forKey: "malm.lastColdStartSeconds")
            self.lastColdStartSeconds = v > 0 ? v : nil
        }

        self.activeChatID = UUID()
        loadSavedChats()

        startPolling(immediate: false)
        startTicker()
    }

    // MARK: - Toast & Clipboard

    func copyAPIURL() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(apiURLString, forType: .string)
        showToast("API URL copied")
    }

    func copyText(_ text: String, toast: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
        showToast(toast)
    }

    func showToast(_ message: String) {
        toastTask?.cancel()
        toastMessage = message
        toastTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(2300))
            if !Task.isCancelled {
                self?.toastMessage = nil
            }
        }
    }

    // MARK: - Visibility & Polling

    func setPopoverVisible(_ visible: Bool) {
        isPopoverVisible = visible
        if visible {
            startPolling(immediate: true)
        }
    }

    func setMainWindowVisible(_ visible: Bool) {
        isMainWindowVisible = visible
        if visible {
            startPolling(immediate: true)
        }
    }

    private var currentPollInterval: Duration {
        if engineMode == .loading {
            return .milliseconds(350)
        }
        if isGenerating || engineMode == .answering || isPopoverVisible || isMainWindowVisible {
            return .seconds(1)
        }
        return engineMode.isUp ? .seconds(5) : .seconds(8)
    }

    private func startTicker() {
        tickTask?.cancel()
        tickTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { break }
                let visible = self.isMainWindowVisible || self.isPopoverVisible
                let needsFastTick = visible && (self.engineMode == .loading || self.engineMode == .answering || self.isGenerating)
                let sleepDuration: Duration = needsFastTick ? .milliseconds(250) : .seconds(1)
                try? await Task.sleep(for: sleepDuration)
                guard !Task.isCancelled else { break }
                if self.isMainWindowVisible || self.isPopoverVisible {
                    if self.engineMode == .loading || self.engineMode == .answering || self.isGenerating || self.engineStartedAt != nil {
                        self.nowTick = Date()
                    }
                }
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

    func ensureEngineRunningIfNeeded() {
        guard !didAutoStart else { return }
        didAutoStart = true
        Task {
            await refreshStats()
            if !engineMode.isUp && engineMode != .loading && daemonProcess == nil {
                startEngine()
            }
        }
    }

    func refreshStats() async {
        // Check if owned daemon died unexpectedly while loading or running
        if let proc = daemonProcess, !proc.isRunning {
            let status = proc.terminationStatus
            daemonProcess = nil
            isManagingDaemon = false
            engineStartedAt = nil
            if engineMode == .loading {
                loadingStartedAt = nil
                engineMode = .failed("Engine exited during startup (status \(status)).")
                return
            }
        }

        let url = baseURL.appending(path: "v1/stats")
        var req = URLRequest(url: url)
        req.timeoutInterval = 1.5

        do {
            let (data, resp) = try await URLSession.shared.data(for: req)
            guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else {
                if engineMode != .loading {
                    engineMode = .stopped
                }
                return
            }

            let decoded = try JSONDecoder().decode(EngineStats.self, from: data)
            let wasLoading = engineMode == .loading

            stats = decoded

            if wasLoading, let lStart = loadingStartedAt {
                let elapsed = Date().timeIntervalSince(lStart)
                if elapsed > 0.1 {
                    lastColdStartSeconds = elapsed
                    UserDefaults.standard.set(elapsed, forKey: "malm.lastColdStartSeconds")
                }
                loadingStartedAt = nil
                engineStartedAt = Date()
            }

            if isGenerating || decoded.status == "generating" {
                if engineMode != .answering {
                    busyStartedAt = Date()
                }
                engineMode = .answering
            } else {
                busyStartedAt = nil
                engineMode = .ready
            }

            ingestRequests(from: decoded)
        } catch let urlErr as URLError {
            // TRAP FIX from docs/design/README.md:
            // The engine serves one connection at a time, so /v1/stats times out during a reply.
            // Treat a timeout as busy (answering), NOT stopped. Treat refused connection as stopped.
            switch urlErr.code {
            case .timedOut:
                if engineMode == .loading {
                    // Still loading model weights
                    return
                }
                if isGenerating || engineMode.isUp || (daemonProcess?.isRunning == true) {
                    if engineMode != .answering {
                        busyStartedAt = Date()
                    }
                    engineMode = .answering
                }
            case .cannotConnectToHost, .cannotFindHost, .networkConnectionLost:
                if engineMode == .loading {
                    // Wait while daemon starts listening
                    if let proc = daemonProcess, !proc.isRunning {
                        daemonProcess = nil
                        isManagingDaemon = false
                        loadingStartedAt = nil
                        engineMode = .failed("Engine process exited before listening.")
                    }
                    return
                }
                if isGenerating {
                    // Active stream failed or engine died; streamTask handles error
                    return
                }
                if case .failed = engineMode {
                    return
                }
                busyStartedAt = nil
                engineMode = .stopped
            default:
                if engineMode != .loading && !isGenerating {
                    if case .failed = engineMode { return }
                    engineMode = .stopped
                }
            }
        } catch {
            if engineMode != .loading && !isGenerating {
                if case .failed = engineMode { return }
                engineMode = .stopped
            }
        }
    }

    private func ingestRequests(from decoded: EngineStats) {
        let now = Date()
        if let recent = decoded.recentRequests {
            if recent.isEmpty {
                lastObservedTotalRequests = decoded.totalRequests
                lastObservedTotalTokens = decoded.totalTokens
                return
            }
            var updated: [RequestRecord] = []
            updated.reserveCapacity(recent.count)
            for item in recent {
                let ts = seenRequestTimes[item.id] ?? now
                seenRequestTimes[item.id] = ts
                updated.append(RequestRecord(
                    id: item.id,
                    seenAt: ts,
                    promptTokens: Int(item.promptTokens),
                    outputTokens: Int(item.outputTokens),
                    ttftSeconds: item.ttftMs / 1000.0,
                    prefillTokS: item.prefillTokS,
                    decodeTokS: item.decodeTokS,
                    acceptPercent: item.draftingEnabled ? (item.mtpAcceptRate * 100.0) : nil,
                    cacheHitPercent: item.engramHitRate * 100.0
                ))
            }
            // Merge by ID so historical requests from prior runs before restart remain if IDs reset?
            // If engine restarted with total_requests smaller than our max ID, start fresh or replace with current session list.
            requests = updated
            lastObservedTotalRequests = decoded.totalRequests
            lastObservedTotalTokens = decoded.totalTokens
            return
        }

        // Fallback for older engine binaries without `recent_requests`
        if decoded.totalRequests > lastObservedTotalRequests {
            let outputDelta: Int
            if decoded.totalTokens >= lastObservedTotalTokens {
                outputDelta = Int(decoded.totalTokens - lastObservedTotalTokens)
            } else {
                outputDelta = Int(decoded.totalTokens)
            }
            let promptEst = Int((decoded.prefillTokS * decoded.ttftMs / 1000.0).rounded())
            let id = decoded.totalRequests
            seenRequestTimes[id] = now
            let rec = RequestRecord(
                id: id,
                seenAt: now,
                promptTokens: max(0, promptEst),
                outputTokens: max(0, outputDelta),
                ttftSeconds: decoded.ttftMs / 1000.0,
                prefillTokS: decoded.prefillTokS,
                decodeTokS: decoded.decodeTokS,
                acceptPercent: decoded.mtpAcceptRate * 100.0,
                cacheHitPercent: decoded.engramHitRate * 100.0
            )
            requests.append(rec)
            if requests.count > 96 {
                requests.removeFirst(requests.count - 96)
            }
        }
        lastObservedTotalRequests = decoded.totalRequests
        lastObservedTotalTokens = decoded.totalTokens
    }

    // MARK: - Daemon Lifecycle

    func toggleEngine() {
        if engineMode.isUp {
            stopEngine()
        } else if engineMode != .loading {
            startEngine()
        }
    }

    func startEngine() {
        guard engineMode != .loading else { return }
        guard let binary = locateMalmBinary() else {
            engineMode = .failed("malm binary not found. Run just build, then start the engine again.")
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
            loadingStartedAt = Date()
            busyStartedAt = nil
            engineMode = .loading
            startPolling(immediate: false)
        } catch {
            engineMode = .failed("Failed to launch malm: \(error.localizedDescription)")
        }
    }

    func stopEngine() {
        if isGenerating {
            cancelGeneration()
        }
        if let proc = daemonProcess, proc.isRunning {
            proc.terminate()
        }
        daemonProcess = nil
        isManagingDaemon = false
        engineStartedAt = nil
        loadingStartedAt = nil
        busyStartedAt = nil
        engineMode = .stopped
    }

    func shutdownOwnedDaemon() {
        if let proc = daemonProcess, proc.isRunning {
            proc.terminate()
        }
        daemonProcess = nil
    }

    var canStopEngine: Bool {
        isManagingDaemon && engineMode.isUp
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

    // MARK: - Chat History Persistence

    private static var chatsFileURL: URL {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory())
        let dir = appSupport.appending(path: "Malm", directoryHint: .isDirectory)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appending(path: "chats.json")
    }

    private func loadSavedChats() {
        let url = Self.chatsFileURL
        guard let data = try? Data(contentsOf: url),
              let decoded = try? JSONDecoder().decode([ChatSession].self, from: data)
        else { return }
        savedChats = decoded.sorted { $0.updatedAt > $1.updatedAt }
    }

    private func persistCurrentChat() {
        guard !turns.isEmpty else { return }
        let now = Date()
        if let idx = savedChats.firstIndex(where: { $0.id == activeChatID }) {
            savedChats[idx].title = chatTitle
            savedChats[idx].updatedAt = now
            savedChats[idx].turns = turns
        } else {
            savedChats.insert(
                ChatSession(id: activeChatID, title: chatTitle, updatedAt: now, turns: turns),
                at: 0
            )
        }
        savedChats.sort { $0.updatedAt > $1.updatedAt }
        if savedChats.count > 30 {
            savedChats = Array(savedChats.prefix(30))
        }
        if let data = try? JSONEncoder().encode(savedChats) {
            try? data.write(to: Self.chatsFileURL, options: .atomic)
        }
    }

    func startNewChat() {
        if isGenerating {
            cancelGeneration()
        }
        persistCurrentChat()
        activeChatID = UUID()
        turns = []
        chatTitle = "New chat"
    }

    func selectChat(_ session: ChatSession) {
        if isGenerating {
            cancelGeneration()
        }
        persistCurrentChat()
        activeChatID = session.id
        chatTitle = session.title
        turns = session.turns
    }

    func clearAllSavedChats() {
        if isGenerating {
            cancelGeneration()
        }
        savedChats.removeAll()
        activeChatID = UUID()
        turns = []
        chatTitle = "New chat"
        try? FileManager.default.removeItem(at: Self.chatsFileURL)
    }

    // MARK: - Chat Streaming

    func estimateDraftTokens(draft: String, files: [AttachedTextFile]) -> Int {
        let draftTok = Int(ceil(Double(draft.trimmingCharacters(in: .whitespacesAndNewlines).count) / 4.0))
        let fileTok = files.reduce(0) { $0 + $1.estimatedTokens + 12 }
        let sysTok = Int(ceil(Double(systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines).count) / 4.0))
        return draftTok + fileTok + sysTok
    }

    func cancelGeneration() {
        streamTask?.cancel()
        streamTask = nil
        if let tid = activeTurnID, let idx = turns.firstIndex(where: { $0.id == tid }) {
            turns[idx].wasStopped = true
            turns[idx].mtpAcceptRate = nil
        }
        isGenerating = false
        streamingPhase = nil
        activeTurnID = nil
        persistCurrentChat()
        Task {
            await refreshStats()
        }
    }

    func send(prompt: String, files: [AttachedTextFile]) {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard (!trimmed.isEmpty || !files.isEmpty), !isGenerating, engineMode == .ready else { return }

        let promptEst = conversationBaseTokens + estimateDraftTokens(draft: trimmed, files: files)
        guard promptEst < contextLimit else { return }

        if turns.isEmpty {
            if !trimmed.isEmpty {
                let firstLine = trimmed.split(separator: "\n", maxSplits: 1).first.map(String.init) ?? trimmed
                chatTitle = String(firstLine.prefix(48))
            } else if let firstFile = files.first {
                chatTitle = String(firstFile.filename.prefix(48))
            }
        }

        let reqMaxTokens = replyLimit
        let reqTemp = temperature
        let reqTopP = topP
        let reqEffort = reasoningEffort
        let preRequestID = requests.last?.id ?? 0

        let turnID = UUID()
        let newTurn = ChatTurn(
            id: turnID,
            userPrompt: trimmed,
            attachedFiles: files,
            promptTokens: promptEst,
            draftingOff: false
        )
        turns.append(newTurn)
        activeTurnID = turnID
        isGenerating = true
        streamingPhase = .readingPrompt
        liveElapsedSeconds = 0
        busyStartedAt = Date()
        engineMode = .answering

        // Assemble OpenAI messages payload (multimodal array when images are attached)
        var payloadMessages: [[String: Any]] = []
        let trimmedSys = systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedSys.isEmpty {
            payloadMessages.append(["role": "system", "content": trimmedSys])
        }
        for t in turns {
            let imageFiles = t.attachedFiles.filter(\.isImage)
            let textFiles = t.attachedFiles.filter { !$0.isImage }
            var userText = t.userPrompt
            if !textFiles.isEmpty {
                for f in textFiles {
                    if !userText.isEmpty {
                        userText += "\n\n"
                    }
                    userText += "--- \(f.filename) ---\n\(f.content)"
                }
            }
            if imageFiles.isEmpty {
                payloadMessages.append(["role": "user", "content": userText])
            } else {
                var parts: [[String: Any]] = []
                for img in imageFiles {
                    if let uri = img.dataURI {
                        parts.append([
                            "type": "image_url",
                            "image_url": ["url": uri],
                        ])
                    }
                }
                if !userText.isEmpty {
                    parts.append(["type": "text", "text": userText])
                }
                payloadMessages.append(["role": "user", "content": parts])
            }
            if t.id != turnID {
                var assistantEntry: [String: Any] = ["role": "assistant", "content": t.content]
                if !t.reasoning.isEmpty {
                    assistantEntry["reasoning_content"] = t.reasoning
                }
                payloadMessages.append(assistantEntry)
            }
        }

        let bodyObj: [String: Any] = [
            "model": modelName,
            "messages": payloadMessages,
            "stream": true,
            "max_tokens": reqMaxTokens,
            "temperature": reqTemp,
            "top_p": reqTopP,
            "reasoning_effort": reqEffort.rawValue,
        ]
        guard let bodyData = try? JSONSerialization.data(withJSONObject: bodyObj) else {
            isGenerating = false
            streamingPhase = nil
            activeTurnID = nil
            return
        }

        streamTask = Task { [weak self] in
            guard let self else { return }
            let start = ContinuousClock.now
            var firstTokenInstant: ContinuousClock.Instant?
            var thinkingStartInstant: ContinuousClock.Instant?
            var thinkingCount = 0
            var replyCount = 0
            var inlineParser = InlineThinkParser()
            var streamFinishReason: String?
            var streamUsagePromptTokens: Int?
            var streamUsageCompletionTokens: Int?

            // Coalesce rapid SSE token bursts (~30 Hz / 33 ms) so SwiftUI doesn't run
            // 200 full body passes/sec at 195+ tok/s while keeping perceived latency instant.
            var pendingReasoning = ""
            var pendingContent = ""
            var pendingPhase: StreamingPhase? = streamingPhase
            var pendingTTFT: Double?
            var pendingThinkSec: Double?
            var pendingDecodeTokS: Double?
            var lastFlush = ContinuousClock.now
            let flushInterval: Duration = .milliseconds(33)

            func secs(since origin: ContinuousClock.Instant) -> Double {
                let d = origin.duration(to: .now)
                return max(Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18, 0.0)
            }

            @MainActor
            func flushPending(force: Bool = false) {
                let hasDelta = !pendingReasoning.isEmpty || !pendingContent.isEmpty
                    || pendingPhase != streamingPhase
                    || pendingTTFT != nil
                guard hasDelta || force else { return }
                if !force && lastFlush.duration(to: .now) < flushInterval && pendingPhase == streamingPhase && pendingTTFT == nil {
                    return
                }
                if let idx = turns.firstIndex(where: { $0.id == turnID }) {
                    var updated = turns[idx]
                    if !pendingReasoning.isEmpty {
                        updated.reasoning += pendingReasoning
                        pendingReasoning = ""
                    }
                    if !pendingContent.isEmpty {
                        updated.content += pendingContent
                        pendingContent = ""
                    }
                    updated.thinkingTokens = thinkingCount
                    updated.replyTokens = replyCount
                    if let ttft = pendingTTFT {
                        updated.ttftSeconds = ttft
                        pendingTTFT = nil
                    }
                    if let ts = pendingThinkSec {
                        updated.thinkingSeconds = ts
                    }
                    if let tps = pendingDecodeTokS {
                        updated.decodeTokS = tps
                    }
                    turns[idx] = updated
                }
                if streamingPhase != pendingPhase {
                    streamingPhase = pendingPhase
                }
                lastFlush = ContinuousClock.now
            }

            // Live timer while reading prompt / streaming
            let elapsedUpdater = Task { [weak self] in
                while !Task.isCancelled {
                    try? await Task.sleep(for: .milliseconds(100))
                    guard let self, !Task.isCancelled else { break }
                    self.liveElapsedSeconds = secs(since: start)
                }
            }
            defer { elapsedUpdater.cancel() }

            do {
                var req = URLRequest(url: baseURL.appending(path: "v1/chat/completions"))
                req.httpMethod = "POST"
                req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                req.timeoutInterval = 300
                req.httpBody = bodyData

                let (bytes, resp) = try await URLSession.shared.bytes(for: req)
                guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else {
                    if let idx = turns.firstIndex(where: { $0.id == turnID }) {
                        turns[idx].errorMessage = "Engine returned an error"
                    }
                    isGenerating = false
                    streamingPhase = nil
                    activeTurnID = nil
                    persistCurrentChat()
                    await refreshStats()
                    return
                }

                for try await line in bytes.lines {
                    if Task.isCancelled { break }
                    guard line.hasPrefix("data: ") else { continue }
                    let jsonStr = String(line.dropFirst(6))
                    if jsonStr == "[DONE]" { break }
                    guard let data = jsonStr.data(using: .utf8),
                          let chunk = try? JSONDecoder().decode(StreamChunk.self, from: data)
                    else { continue }

                    if let usage = chunk.usage {
                        if let pt = usage.promptTokens, pt > 0 { streamUsagePromptTokens = pt }
                        if let ct = usage.completionTokens, ct > 0 { streamUsageCompletionTokens = ct }
                    }
                    guard let choice = chunk.choices.first else { continue }
                    if let fr = choice.finishReason, !fr.isEmpty {
                        streamFinishReason = fr
                    }
                    let delta = choice.delta
                    var immediateFlush = false

                    if let rPiece = delta.reasoningContent, !rPiece.isEmpty {
                        if firstTokenInstant == nil {
                            firstTokenInstant = ContinuousClock.now
                            pendingTTFT = secs(since: start)
                            immediateFlush = true
                        }
                        if thinkingStartInstant == nil {
                            thinkingStartInstant = ContinuousClock.now
                        }
                        thinkingCount += 1
                        if pendingPhase != .thinking {
                            pendingPhase = .thinking
                            immediateFlush = true
                        }
                        pendingReasoning += rPiece
                        if let ts = thinkingStartInstant {
                            pendingThinkSec = secs(since: ts)
                        }
                        if let ft = firstTokenInstant {
                            let decSec = max(secs(since: ft), 0.05)
                            pendingDecodeTokS = Double(thinkingCount + replyCount) / decSec
                        }
                    }

                    if let cPiece = delta.content, !cPiece.isEmpty {
                        if firstTokenInstant == nil {
                            firstTokenInstant = ContinuousClock.now
                            pendingTTFT = secs(since: start)
                            immediateFlush = true
                        }
                        let parsed = inlineParser.consume(cPiece)
                        if !parsed.reasoning.isEmpty {
                            if thinkingStartInstant == nil {
                                thinkingStartInstant = ContinuousClock.now
                            }
                            thinkingCount += 1
                            if pendingPhase != .thinking {
                                pendingPhase = .thinking
                                immediateFlush = true
                            }
                            pendingReasoning += parsed.reasoning
                            if let ts = thinkingStartInstant {
                                pendingThinkSec = secs(since: ts)
                            }
                        }
                        if !parsed.content.isEmpty {
                            if pendingPhase == .thinking, let ts = thinkingStartInstant {
                                pendingThinkSec = secs(since: ts)
                            }
                            replyCount += 1
                            if pendingPhase != .writingReply {
                                pendingPhase = .writingReply
                                immediateFlush = true
                            }
                            pendingContent += parsed.content
                        }
                        if let ft = firstTokenInstant {
                            let decSec = max(secs(since: ft), 0.05)
                            pendingDecodeTokS = Double(thinkingCount + replyCount) / decSec
                        }
                    }

                    flushPending(force: immediateFlush)
                }

                // Flush inline parser tail + any remaining coalesced deltas
                let tail = inlineParser.flush()
                if !tail.reasoning.isEmpty { pendingReasoning += tail.reasoning }
                if !tail.content.isEmpty { pendingContent += tail.content }
                flushPending(force: true)

                if let idx = turns.firstIndex(where: { $0.id == turnID }) {
                    var updated = turns[idx]
                    if let pt = streamUsagePromptTokens, pt > 0 {
                        updated.promptTokens = pt
                    }
                    if let ts = thinkingStartInstant, !updated.reasoning.isEmpty, updated.thinkingSeconds == nil {
                        updated.thinkingSeconds = secs(since: ts)
                    }
                    if Task.isCancelled {
                        updated.wasStopped = true
                        updated.mtpAcceptRate = nil
                    } else {
                        let totalOut = streamUsageCompletionTokens ?? (thinkingCount + replyCount)
                        if totalOut == 0 && updated.errorMessage == nil {
                            updated.errorMessage = "No tokens returned"
                        } else if streamFinishReason == "length" || (streamFinishReason == nil && totalOut >= reqMaxTokens) {
                            updated.hitReplyLimit = true
                        }
                    }
                    turns[idx] = updated
                }
            } catch {
                flushPending(force: true)
                if !Task.isCancelled {
                    if let idx = turns.firstIndex(where: { $0.id == turnID }) {
                        turns[idx].errorMessage = error.localizedDescription
                    }
                }
            }

            let wasCancelled = Task.isCancelled
            isGenerating = false
            streamingPhase = nil
            activeTurnID = nil

            await refreshStats()

            // Adopt authoritative engine stats after reply finishes (trap fix from docs/design/README.md)
            if !wasCancelled, let s = stats, let idx = turns.firstIndex(where: { $0.id == turnID }) {
                if turns[idx].errorMessage == nil {
                    var updated = turns[idx]
                    if let lastReq = requests.last, lastReq.id > preRequestID {
                        // Authoritative per-request stats: preserve nil decodeTokS on 1-token prefill-only replies
                        updated.decodeTokS = lastReq.decodeTokS > 0 ? lastReq.decodeTokS : nil
                        if lastReq.ttftSeconds > 0 {
                            updated.ttftSeconds = lastReq.ttftSeconds
                        }
                        if lastReq.promptTokens > 0 {
                            updated.promptTokens = lastReq.promptTokens
                        }
                        if let pct = lastReq.acceptPercent {
                            updated.draftingOff = false
                            updated.mtpAcceptRate = pct / 100.0
                        } else {
                            updated.draftingOff = false
                            updated.mtpAcceptRate = nil
                        }
                    } else {
                        if s.decodeTokS > 0 {
                            updated.decodeTokS = s.decodeTokS
                        }
                        if s.ttftMs > 0 {
                            updated.ttftSeconds = s.ttftMs / 1000.0
                        }
                        updated.draftingOff = false
                        updated.mtpAcceptRate = s.mtpAcceptRate
                    }
                    turns[idx] = updated
                }
            }

            persistCurrentChat()
        }
    }
}
