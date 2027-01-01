import AppKit
import Darwin
import Foundation
import ImageIO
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

enum ModelVariant: String, CaseIterable, Identifiable, Sendable {
    case stock = "stock"
    case hereticV3 = "heretic-v3"

    var id: String { rawValue }

    var label: String {
        switch self {
        case .stock: "Stock"
        case .hereticV3: "Heretic v3"
        }
    }

    var serverModelID: String {
        switch self {
        case .stock: "qwen4-35b-a3b"
        case .hereticV3: "qwen4-35b-a3b-heretic-v3"
        }
    }

    var shard1Filename: String {
        switch self {
        case .stock: "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
        case .hereticV3: "Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-IQ4_XS-00001-of-00002.gguf"
        }
    }

    static func fromServerModelID(_ raw: String?) -> ModelVariant {
        guard let raw else { return .stock }
        let lower = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if lower.contains("heretic") {
            return .hereticV3
        }
        return .stock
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
                let cw = min(w, 65536)
                let ch = min(h, 65536)
                let gridW = max(1, (cw + 31) / 32)
                let gridH = max(1, (ch + 31) / 32)
                return max(16, min(1024, gridW * gridH))
            }
            return 256
        }
        return max(1, Int(ceil(Double(max(0, byteCount)) / 4.0)))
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

    enum RegularFileReadResult {
        case success(Data)
        case failure(String)
    }

    static func readRegularFileData(url: URL, maxBytes: Int) -> RegularFileReadResult {
        let name = url.lastPathComponent
        guard url.isFileURL, maxBytes >= 0 else {
            return .failure("Could not read \(name).")
        }
        // Open directly with O_NOFOLLOW | O_NONBLOCK and fstat() the fd to avoid symlink/FIFO TOCTOU hangs.
        let fd = url.withUnsafeFileSystemRepresentation { cPath -> Int32 in
            guard let cPath else { return -1 }
            return Darwin.open(cPath, O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
        }
        guard fd >= 0 else {
            return .failure("Could not read \(name).")
        }
        defer { _ = Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            return .failure("\(name) is not a regular file.")
        }
        if st.st_size < 0 || UInt64(st.st_size) > UInt64(maxBytes) {
            return .failure("\(name) is too large.")
        }
        let flags = Darwin.fcntl(fd, F_GETFL, 0)
        if flags >= 0, (flags & O_NONBLOCK) != 0 {
            _ = Darwin.fcntl(fd, F_SETFL, flags & ~O_NONBLOCK)
        }
        let expectedCap = Int(st.st_size)
        var data = Data()
        data.reserveCapacity(min(expectedCap, maxBytes))
        var buf = [UInt8](repeating: 0, count: 65536)
        while true {
            let remaining = (maxBytes + 1) - data.count
            if remaining <= 0 {
                return .failure("\(name) is too large.")
            }
            let want = min(buf.count, remaining)
            let n = buf.withUnsafeMutableBytes { ptr in
                Darwin.read(fd, ptr.baseAddress, want)
            }
            if n < 0 {
                if errno == EINTR { continue }
                return .failure("Could not read \(name).")
            }
            if n == 0 { break }
            data.append(contentsOf: buf[0..<n])
            if data.count > maxBytes {
                return .failure("\(name) is too large.")
            }
        }
        return .success(data)
    }

    private static func hasPNGMagic(_ data: Data) -> Bool {
        guard data.count >= 8 else { return false }
        let magic: [UInt8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
        return data.prefix(8).elementsEqual(magic)
    }

    private static func hasJPEGMagic(_ data: Data) -> Bool {
        guard data.count >= 3 else { return false }
        let magic: [UInt8] = [0xFF, 0xD8, 0xFF]
        return data.prefix(3).elementsEqual(magic)
    }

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
            switch readRegularFileData(url: url, maxBytes: maxImageBytes) {
            case .failure(let reason):
                if reason.contains("too large") {
                    return .rejected("\(name) is too large (>20 MB).")
                }
                return .rejected(reason)
            case .success(let data):
                return loadImageData(data, filename: name, fileExtension: ext, visionReady: visionReady)
            }
        }

        let data: Data
        switch readRegularFileData(url: url, maxBytes: maxBytes) {
        case .failure(let reason):
            if reason.contains("too large") {
                return .rejected("\(name) is too large for the context.")
            }
            return .rejected(reason)
        case .success(let readData):
            data = readData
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
        // Preflight pixel dimensions via ImageIO BEFORE decoding to block decompression bombs.
        let srcOpts: [CFString: Any] = [kCGImageSourceShouldCache: false]
        guard let imgSrc = CGImageSourceCreateWithData(data as CFData, srcOpts as CFDictionary),
              let props = CGImageSourceCopyPropertiesAtIndex(imgSrc, 0, nil) as? [CFString: Any],
              let origW = (props[kCGImagePropertyPixelWidth] as? NSNumber)?.intValue,
              let origH = (props[kCGImagePropertyPixelHeight] as? NSNumber)?.intValue,
              origW > 0, origH > 0,
              origW <= 16384, origH <= 16384,
              UInt64(origW) * UInt64(origH) <= 64_000_000
        else {
            return .rejected("Could not decode image \(filename).")
        }

        let exifOrient = (props[kCGImagePropertyOrientation] as? NSNumber)?.intValue
            ?? ((props[kCGImagePropertyTIFFDictionary] as? [CFString: Any])?[kCGImagePropertyTIFFOrientation] as? NSNumber)?.intValue
            ?? 1

        // Preserve original PNG/JPEG bytes ONLY when upright (EXIF orientation 1), verified by magic bytes,
        // and within limits; otherwise transcode/downscale cleanly with EXIF transform applied.
        let needsResize = CGFloat(max(origW, origH)) > maxImageDimension
        let isUpright = (exifOrient == 1)
        let isDirectPNG = isUpright && hasPNGMagic(data) && !needsResize && data.count <= 6_000_000
        let isDirectJPEG = isUpright && hasJPEGMagic(data) && !needsResize && data.count <= 6_000_000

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

        let thumbOpts: [CFString: Any] = [
            kCGImageSourceShouldCache: false,
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: Int(maxImageDimension),
        ]
        guard let cgImage = CGImageSourceCreateThumbnailAtIndex(imgSrc, 0, thumbOpts as CFDictionary)
            ?? CGImageSourceCreateImageAtIndex(imgSrc, 0, srcOpts as CFDictionary)
        else {
            return .rejected("Could not decode image \(filename).")
        }
        let decW = cgImage.width
        let decH = cgImage.height
        guard decW > 0, decH > 0 else {
            return .rejected("Could not decode image \(filename).")
        }

        let scale = (CGFloat(max(decW, decH)) > maxImageDimension) ? (maxImageDimension / CGFloat(max(decW, decH))) : 1.0
        let outW = max(1, Int(round(CGFloat(decW) * scale)))
        let outH = max(1, Int(round(CGFloat(decH) * scale)))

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
        if let cgCtx = NSGraphicsContext.current?.cgContext {
            // Fill opaque white background before JPEG encoding so transparent PNG/TIFF diagrams never go black-on-black.
            cgCtx.setFillColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 1.0)
            cgCtx.fill(CGRect(x: 0, y: 0, width: outW, height: outH))
            cgCtx.interpolationQuality = .high
            cgCtx.draw(cgImage, in: CGRect(x: 0, y: 0, width: outW, height: outH))
        }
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

struct EngineActiveRequest: Codable, Equatable, Sendable {
    let active: Bool
    let stage: String
    let promptTokens: UInt64
    let cachedTokens: UInt64
    let cacheSource: String
    let outputTokens: UInt64
    let liveDecodeTokS: Double
    let elapsedMs: Double
    let drafter: String

    enum CodingKeys: String, CodingKey {
        case active
        case stage
        case promptTokens = "prompt_tokens"
        case cachedTokens = "cached_tokens"
        case cacheSource = "cache_source"
        case outputTokens = "output_tokens"
        case liveDecodeTokS = "live_decode_tok_s"
        case elapsedMs = "elapsed_ms"
        case drafter
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        active = try c.decodeIfPresent(Bool.self, forKey: .active) ?? false
        stage = try c.decodeIfPresent(String.self, forKey: .stage) ?? "idle"
        promptTokens = try c.decodeIfPresent(UInt64.self, forKey: .promptTokens) ?? 0
        cachedTokens = try c.decodeIfPresent(UInt64.self, forKey: .cachedTokens) ?? 0
        cacheSource = try c.decodeIfPresent(String.self, forKey: .cacheSource) ?? "cold"
        outputTokens = try c.decodeIfPresent(UInt64.self, forKey: .outputTokens) ?? 0
        liveDecodeTokS = try c.decodeIfPresent(Double.self, forKey: .liveDecodeTokS) ?? 0
        elapsedMs = try c.decodeIfPresent(Double.self, forKey: .elapsedMs) ?? 0
        drafter = try c.decodeIfPresent(String.self, forKey: .drafter) ?? "none"
    }
}

struct ResidencyResponse: Codable, Equatable, Sendable {
    let resident: Bool?
    let idleUnpinSec: UInt64?
    let allocatedMib: UInt64?

    enum CodingKeys: String, CodingKey {
        case resident
        case idleUnpinSec = "idle_unpin_sec"
        case allocatedMib = "allocated_mib"
    }
}

struct EngineConfigResponse: Codable, Equatable, Sendable {
    let reasoningEffortDefault: String?
    let ctxLimit: UInt64?
    let idleUnpinSec: UInt64?

    enum CodingKeys: String, CodingKey {
        case reasoningEffortDefault = "reasoning_effort_default"
        case ctxLimit = "ctx_limit"
        case idleUnpinSec = "idle_unpin_sec"
    }

    private enum AliasCodingKeys: String, CodingKey {
        case maxCtx = "max_ctx"
    }

    init(
        reasoningEffortDefault: String? = nil,
        ctxLimit: UInt64? = nil,
        idleUnpinSec: UInt64? = nil
    ) {
        self.reasoningEffortDefault = reasoningEffortDefault
        self.ctxLimit = ctxLimit
        self.idleUnpinSec = idleUnpinSec
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        reasoningEffortDefault = try c.decodeIfPresent(String.self, forKey: .reasoningEffortDefault)
        if let limit = try c.decodeIfPresent(UInt64.self, forKey: .ctxLimit) {
            ctxLimit = limit
        } else {
            let alias = try decoder.container(keyedBy: AliasCodingKeys.self)
            ctxLimit = try alias.decodeIfPresent(UInt64.self, forKey: .maxCtx)
        }
        idleUnpinSec = try c.decodeIfPresent(UInt64.self, forKey: .idleUnpinSec)
    }
}

struct CacheClearResponse: Codable, Sendable {
    let cleared: Bool?
    let ramCleared: Bool?
    let diskCleared: Bool?
    let ramSlotsFreed: UInt64?
    let ramMibFreed: Double?
    let diskEntriesFreed: UInt64?
    let diskMibFreed: Double?

    enum CodingKeys: String, CodingKey {
        case cleared
        case ramCleared = "ram_cleared"
        case diskCleared = "disk_cleared"
        case ramSlotsFreed = "ram_slots_freed"
        case ramMibFreed = "ram_mib_freed"
        case diskEntriesFreed = "disk_entries_freed"
        case diskMibFreed = "disk_mib_freed"
    }
}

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
    let cachedTokens: UInt64?
    let cacheSource: String?
    let coldPrefillTokS: Double?
    let tokensPerStep: Double?
    let drafterUsed: String?
    let finishReason: String?
    let requestedMaxTokens: UInt64?
    let thinkingTokens: UInt64?
    let replyTokens: UInt64?
    let toolCallCount: UInt64?
    let imageCount: UInt64?
    let visionMs: Double?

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
        case cachedTokens = "cached_tokens"
        case cacheSource = "cache_source"
        case coldPrefillTokS = "cold_prefill_tok_s"
        case tokensPerStep = "tokens_per_step"
        case drafterUsed = "drafter_used"
        case finishReason = "finish_reason"
        case requestedMaxTokens = "requested_max_tokens"
        case thinkingTokens = "thinking_tokens"
        case replyTokens = "reply_tokens"
        case toolCallCount = "tool_call_count"
        case imageCount = "image_count"
        case visionMs = "vision_ms"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UInt64.self, forKey: .id)
        promptTokens = try c.decode(UInt64.self, forKey: .promptTokens)
        outputTokens = try c.decode(UInt64.self, forKey: .outputTokens)
        ttftMs = try c.decode(Double.self, forKey: .ttftMs)
        prefillTokS = try c.decode(Double.self, forKey: .prefillTokS)
        decodeTokS = try c.decode(Double.self, forKey: .decodeTokS)
        mtpAcceptRate = try c.decode(Double.self, forKey: .mtpAcceptRate)
        engramHitRate = try c.decode(Double.self, forKey: .engramHitRate)
        draftingEnabled = try c.decodeIfPresent(Bool.self, forKey: .draftingEnabled) ?? true
        cachedTokens = try c.decodeIfPresent(UInt64.self, forKey: .cachedTokens)
        cacheSource = try c.decodeIfPresent(String.self, forKey: .cacheSource)
        coldPrefillTokS = try c.decodeIfPresent(Double.self, forKey: .coldPrefillTokS)
        tokensPerStep = try c.decodeIfPresent(Double.self, forKey: .tokensPerStep)
        drafterUsed = try c.decodeIfPresent(String.self, forKey: .drafterUsed)
        finishReason = try c.decodeIfPresent(String.self, forKey: .finishReason)
        requestedMaxTokens = try c.decodeIfPresent(UInt64.self, forKey: .requestedMaxTokens)
        thinkingTokens = try c.decodeIfPresent(UInt64.self, forKey: .thinkingTokens)
        replyTokens = try c.decodeIfPresent(UInt64.self, forKey: .replyTokens)
        toolCallCount = try c.decodeIfPresent(UInt64.self, forKey: .toolCallCount)
        imageCount = try c.decodeIfPresent(UInt64.self, forKey: .imageCount)
        visionMs = try c.decodeIfPresent(Double.self, forKey: .visionMs)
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
    var resident: Bool?
    var idleUnpinSec: UInt64?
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
    var prefixRamMib: Double?
    var prefixRamMaxMib: UInt64?
    var prefixRamSlots: UInt64?
    var prefixRamMaxSlots: UInt64?
    var prefixDiskMib: Double?
    var prefixDiskMaxMib: UInt64?
    var prefixDiskEntries: UInt64?
    var prefixDiskHits: UInt64?
    var prefixTokensSaved: UInt64?
    var tokensPerStep: Double?
    var toolJumpAccepted: UInt64?
    var samHits: UInt64?
    var queuedRequests: UInt64?
    var activeSlots: UInt64?
    var aggregateDecodeTokS: Double?
    var activeRequest: EngineActiveRequest?

    enum CodingKeys: String, CodingKey {
        case status, engine, version, backend, model
        case gpuName = "gpu_name"
        case workingSetMib = "working_set_mib"
        case maxBufferMib = "max_buffer_mib"
        case allocatedMib = "allocated_mib"
        case resident
        case idleUnpinSec = "idle_unpin_sec"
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
        case prefixRamMib = "prefix_ram_mib"
        case prefixRamMaxMib = "prefix_ram_max_mib"
        case prefixRamSlots = "prefix_ram_slots"
        case prefixRamMaxSlots = "prefix_ram_max_slots"
        case prefixDiskMib = "prefix_disk_mib"
        case prefixDiskMaxMib = "prefix_disk_max_mib"
        case prefixDiskEntries = "prefix_disk_entries"
        case prefixDiskHits = "prefix_disk_hits"
        case prefixTokensSaved = "prefix_tokens_saved"
        case tokensPerStep = "tokens_per_step"
        case toolJumpAccepted = "tool_jump_accepted"
        case samHits = "sam_hits"
        case queuedRequests = "queued_requests"
        case activeSlots = "active_slots"
        case aggregateDecodeTokS = "aggregate_decode_tok_s"
        case activeRequest = "active_request"
    }

    private enum AliasCodingKeys: String, CodingKey {
        case ctxLimit = "ctx_limit"
    }

    var ctxLimit: Int? {
        guard let maxCtx, maxCtx > 0 else { return nil }
        return Int(clamping: maxCtx)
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
        resident = try c.decodeIfPresent(Bool.self, forKey: .resident)
        idleUnpinSec = try c.decodeIfPresent(UInt64.self, forKey: .idleUnpinSec)
        engramCacheMib = try c.decodeIfPresent(UInt64.self, forKey: .engramCacheMib)
        if let mc = try c.decodeIfPresent(UInt64.self, forKey: .maxCtx) {
            maxCtx = mc
        } else {
            let alias = try decoder.container(keyedBy: AliasCodingKeys.self)
            maxCtx = try alias.decodeIfPresent(UInt64.self, forKey: .ctxLimit)
        }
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
        prefixRamMib = try c.decodeIfPresent(Double.self, forKey: .prefixRamMib)
        prefixRamMaxMib = try c.decodeIfPresent(UInt64.self, forKey: .prefixRamMaxMib)
        prefixRamSlots = try c.decodeIfPresent(UInt64.self, forKey: .prefixRamSlots)
        prefixRamMaxSlots = try c.decodeIfPresent(UInt64.self, forKey: .prefixRamMaxSlots)
        prefixDiskMib = try c.decodeIfPresent(Double.self, forKey: .prefixDiskMib)
        prefixDiskMaxMib = try c.decodeIfPresent(UInt64.self, forKey: .prefixDiskMaxMib)
        prefixDiskEntries = try c.decodeIfPresent(UInt64.self, forKey: .prefixDiskEntries)
        prefixDiskHits = try c.decodeIfPresent(UInt64.self, forKey: .prefixDiskHits)
        prefixTokensSaved = try c.decodeIfPresent(UInt64.self, forKey: .prefixTokensSaved)
        tokensPerStep = try c.decodeIfPresent(Double.self, forKey: .tokensPerStep)
        toolJumpAccepted = try c.decodeIfPresent(UInt64.self, forKey: .toolJumpAccepted)
        samHits = try c.decodeIfPresent(UInt64.self, forKey: .samHits)
        queuedRequests = try c.decodeIfPresent(UInt64.self, forKey: .queuedRequests)
        activeSlots = try c.decodeIfPresent(UInt64.self, forKey: .activeSlots)
        aggregateDecodeTokS = try c.decodeIfPresent(Double.self, forKey: .aggregateDecodeTokS)
        activeRequest = try c.decodeIfPresent(EngineActiveRequest.self, forKey: .activeRequest)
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
    let cachedTokens: Int
    let cacheSource: String?
    let coldPrefillTokS: Double
    let tokensPerStep: Double
    let drafterUsed: String?
    let finishReason: String?
    let requestedMaxTokens: Int
    let thinkingTokens: Int
    let replyTokens: Int
    let toolCallCount: Int
    let imageCount: Int
    let visionMs: Double

    init(
        id: UInt64,
        seenAt: Date,
        promptTokens: Int,
        outputTokens: Int,
        ttftSeconds: Double,
        prefillTokS: Double,
        decodeTokS: Double,
        acceptPercent: Double?,
        cacheHitPercent: Double,
        cachedTokens: Int = 0,
        cacheSource: String? = nil,
        coldPrefillTokS: Double = 0,
        tokensPerStep: Double = 0,
        drafterUsed: String? = nil,
        finishReason: String? = nil,
        requestedMaxTokens: Int = 0,
        thinkingTokens: Int = 0,
        replyTokens: Int = 0,
        toolCallCount: Int = 0,
        imageCount: Int = 0,
        visionMs: Double = 0
    ) {
        self.id = id
        self.seenAt = seenAt
        self.promptTokens = promptTokens
        self.outputTokens = outputTokens
        self.ttftSeconds = ttftSeconds
        self.prefillTokS = prefillTokS
        self.decodeTokS = decodeTokS
        self.acceptPercent = acceptPercent
        self.cacheHitPercent = cacheHitPercent
        self.cachedTokens = cachedTokens
        self.cacheSource = cacheSource
        self.coldPrefillTokS = coldPrefillTokS
        self.tokensPerStep = tokensPerStep
        self.drafterUsed = drafterUsed
        self.finishReason = finishReason
        self.requestedMaxTokens = requestedMaxTokens
        self.thinkingTokens = thinkingTokens
        self.replyTokens = replyTokens
        self.toolCallCount = toolCallCount
        self.imageCount = imageCount
        self.visionMs = visionMs
    }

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

    var shortDrafterLabel: String? {
        MalmTheme.shortDrafterLabel(drafterUsed)
    }

    var cacheSourceShort: String? {
        MalmTheme.shortCacheSource(cacheSource)
    }

    var cachedTableLabel: String {
        if cachedTokens > 0 {
            let src = cacheSourceShort ?? "RAM"
            return "\(MalmTheme.formatCompactTokens(cachedTokens)) \(src)"
        }
        if cacheSource != nil {
            return "Cold"
        }
        return "—"
    }

    var isTruncated: Bool {
        finishReason == "length"
    }

    var isCancelled: Bool {
        finishReason == "cancelled"
    }

    var hasToolCalls: Bool {
        toolCallCount > 0 || finishReason == "tool_calls"
    }

    var hasVision: Bool {
        imageCount > 0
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
    var cachedTokens: Int?
    var cacheSource: String?
    var tokensPerStep: Double?
    var drafterUsed: String?
    var finishReason: String?
    var requestedMaxTokens: Int?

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
        errorMessage: String? = nil,
        cachedTokens: Int? = nil,
        cacheSource: String? = nil,
        tokensPerStep: Double? = nil,
        drafterUsed: String? = nil,
        finishReason: String? = nil,
        requestedMaxTokens: Int? = nil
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
        self.cachedTokens = cachedTokens
        self.cacheSource = cacheSource
        self.tokensPerStep = tokensPerStep
        self.drafterUsed = drafterUsed
        self.finishReason = finishReason
        self.requestedMaxTokens = requestedMaxTokens
    }

    enum CodingKeys: String, CodingKey {
        case id
        case userPrompt
        case attachedFiles
        case reasoning
        case content
        case promptTokens
        case thinkingTokens
        case replyTokens
        case ttftSeconds
        case thinkingSeconds
        case decodeTokS
        case mtpAcceptRate
        case draftingOff
        case wasStopped
        case hitReplyLimit
        case errorMessage
        case cachedTokens
        case cacheSource
        case tokensPerStep
        case drafterUsed
        case finishReason
        case requestedMaxTokens
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id)
        userPrompt = try c.decode(String.self, forKey: .userPrompt)
        attachedFiles = try c.decodeIfPresent([AttachedTextFile].self, forKey: .attachedFiles) ?? []
        reasoning = try c.decodeIfPresent(String.self, forKey: .reasoning) ?? ""
        content = try c.decodeIfPresent(String.self, forKey: .content) ?? ""
        promptTokens = try c.decodeIfPresent(Int.self, forKey: .promptTokens) ?? 0
        thinkingTokens = try c.decodeIfPresent(Int.self, forKey: .thinkingTokens) ?? 0
        replyTokens = try c.decodeIfPresent(Int.self, forKey: .replyTokens) ?? 0
        ttftSeconds = try c.decodeIfPresent(Double.self, forKey: .ttftSeconds)
        thinkingSeconds = try c.decodeIfPresent(Double.self, forKey: .thinkingSeconds)
        decodeTokS = try c.decodeIfPresent(Double.self, forKey: .decodeTokS)
        mtpAcceptRate = try c.decodeIfPresent(Double.self, forKey: .mtpAcceptRate)
        draftingOff = try c.decodeIfPresent(Bool.self, forKey: .draftingOff) ?? false
        wasStopped = try c.decodeIfPresent(Bool.self, forKey: .wasStopped) ?? false
        hitReplyLimit = try c.decodeIfPresent(Bool.self, forKey: .hitReplyLimit) ?? false
        errorMessage = try c.decodeIfPresent(String.self, forKey: .errorMessage)
        cachedTokens = try c.decodeIfPresent(Int.self, forKey: .cachedTokens)
        cacheSource = try c.decodeIfPresent(String.self, forKey: .cacheSource)
        tokensPerStep = try c.decodeIfPresent(Double.self, forKey: .tokensPerStep)
        drafterUsed = try c.decodeIfPresent(String.self, forKey: .drafterUsed)
        finishReason = try c.decodeIfPresent(String.self, forKey: .finishReason)
        requestedMaxTokens = try c.decodeIfPresent(Int.self, forKey: .requestedMaxTokens)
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

    enum CodingKeys: String, CodingKey {
        case id
        case title
        case updatedAt
        case turns
    }

    init(id: UUID = UUID(), title: String = "New chat", updatedAt: Date = Date(), turns: [ChatTurn] = []) {
        self.id = id
        self.title = title
        self.updatedAt = updatedAt
        self.turns = turns
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id)
        title = try c.decodeIfPresent(String.self, forKey: .title) ?? "New chat"
        updatedAt = try c.decodeIfPresent(Date.self, forKey: .updatedAt) ?? Date(timeIntervalSince1970: 0)
        turns = try c.decodeIfPresent([ChatTurn].self, forKey: .turns) ?? []
    }
}

enum ChatHistoryLoadResult: Equatable, Sendable {
    case empty
    case loaded([ChatSession])
    case backedUpCorrupt(backupURL: URL, errorDescription: String)
    case backupFailed(errorDescription: String)
    case readFailed(errorDescription: String)
}

enum ChatHistoryStorage {
    static let maxHistoryBytes = 64 * 1024 * 1024

    static func load(
        from url: URL,
        fileManager: FileManager = .default,
        now: Date = Date()
    ) -> ChatHistoryLoadResult {
        guard fileManager.fileExists(atPath: url.path) else {
            return .empty
        }
        let data: Data
        switch TextFileLoader.readRegularFileData(url: url, maxBytes: maxHistoryBytes) {
        case .success(let readData):
            data = readData
        case .failure(let reason):
            // Do not move/rename chats.json on transient I/O, permission, or special-file errors.
            return .readFailed(errorDescription: reason)
        }
        do {
            let decoded = try JSONDecoder().decode([ChatSession].self, from: data)
            return .loaded(decoded.sorted { $0.updatedAt > $1.updatedAt })
        } catch {
            let decodeError = error.localizedDescription
            let dir = url.deletingLastPathComponent()
            let stamp = Int(now.timeIntervalSince1970)
            var backupURL = dir.appending(path: "chats.backup-\(stamp).json")
            var suffix = 1
            while fileManager.fileExists(atPath: backupURL.path) {
                backupURL = dir.appending(path: "chats.backup-\(stamp)-\(suffix).json")
                suffix += 1
            }
            do {
                try fileManager.moveItem(at: url, to: backupURL)
                return .backedUpCorrupt(backupURL: backupURL, errorDescription: decodeError)
            } catch let moveError {
                return .backupFailed(errorDescription: moveError.localizedDescription)
            }
        }
    }

    static func save(
        _ sessions: [ChatSession],
        to url: URL,
        persistenceBlocked: Bool,
        fileManager: FileManager = .default
    ) throws {
        guard !persistenceBlocked else { return }
        try fileManager.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let data = try JSONEncoder().encode(sessions)
        try data.write(to: url, options: .atomic)
    }
}

struct DaemonLaunchConfiguration: Equatable, Sendable {
    let arguments: [String]
    let envOverrides: [String: String]

    func mergedEnvironment(with base: [String: String]) -> [String: String] {
        var env = base
        for (key, value) in envOverrides where env[key] == nil {
            env[key] = value
        }
        return env
    }
}

// MARK: - SSE Parsing

struct StreamChunk: Decodable, Equatable, Sendable {
    struct Choice: Decodable, Equatable, Sendable {
        struct Delta: Decodable, Equatable, Sendable {
            let content: String?
            let reasoningContent: String?

            enum CodingKeys: String, CodingKey {
                case content
                case reasoningContent = "reasoning_content"
            }
        }
        let delta: Delta?
        let finishReason: String?

        enum CodingKeys: String, CodingKey {
            case delta
            case finishReason = "finish_reason"
        }
    }
    struct Usage: Decodable, Equatable, Sendable {
        let promptTokens: Int?
        let completionTokens: Int?

        enum CodingKeys: String, CodingKey {
            case promptTokens = "prompt_tokens"
            case completionTokens = "completion_tokens"
        }
    }
    struct StreamError: Decodable, Equatable, Sendable {
        let message: String?
        let type: String?
        let code: String?

        enum CodingKeys: String, CodingKey {
            case message
            case type
            case code
        }

        init(message: String? = nil, type: String? = nil, code: String? = nil) {
            self.message = message
            self.type = type
            self.code = code
        }

        init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            self.message = try c.decodeIfPresent(String.self, forKey: .message)
            self.type = try c.decodeIfPresent(String.self, forKey: .type)
            if let s = try? c.decodeIfPresent(String.self, forKey: .code) {
                self.code = s
            } else if let i = try? c.decodeIfPresent(Int.self, forKey: .code) {
                self.code = String(i)
            } else if let d = try? c.decodeIfPresent(Double.self, forKey: .code) {
                self.code = String(d)
            } else {
                self.code = nil
            }
        }
    }
    let id: String?
    let choices: [Choice]?
    let usage: Usage?
    let error: StreamError?
}

struct ErrorEnvelope: Decodable, Equatable, Sendable {
    let error: StreamChunk.StreamError?
}

enum SSEEvent: Equatable, Sendable {
    case done
    case chunk(StreamChunk)
    case error(StreamChunk.StreamError, requestID: UInt64?)
}

struct SSEStreamParser: Sendable {
    private var buffer = ""

    init() {}

    /// Buffers raw SSE text chunks and emits events for each completed line (`\n` or `\r\n`).
    mutating func feed(_ text: String) -> [SSEEvent] {
        buffer += text
        var events: [SSEEvent] = []
        while let nl = buffer.unicodeScalars.firstIndex(of: "\n") {
            let nextStart = buffer.unicodeScalars.index(after: nl)
            var line = String(buffer.unicodeScalars[..<nl])
            if line.unicodeScalars.last == "\r" {
                line.unicodeScalars.removeLast()
            }
            buffer = String(buffer.unicodeScalars[nextStart...])
            if let event = Self.parseLine(line) {
                events.append(event)
            }
        }
        return events
    }

    /// Flushes any trailing buffered line on EOF (even without a final newline).
    mutating func finish() -> [SSEEvent] {
        guard !buffer.isEmpty else { return [] }
        var line = buffer
        buffer = ""
        if line.unicodeScalars.last == "\r" {
            line.unicodeScalars.removeLast()
        }
        if let event = Self.parseLine(line) {
            return [event]
        }
        return []
    }

    static func parseLine(_ rawLine: String) -> SSEEvent? {
        var line = rawLine
        if line.unicodeScalars.last == "\r" {
            line.unicodeScalars.removeLast()
        }
        guard line.hasPrefix("data:") else { return nil }
        var payload = line.dropFirst(5)
        if payload.first == " " {
            payload = payload.dropFirst()
        }
        let trimmed = payload.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { return nil }
        if trimmed == "[DONE]" {
            return .done
        }
        guard let data = trimmed.data(using: .utf8),
              let chunk = try? JSONDecoder().decode(StreamChunk.self, from: data)
        else { return nil }
        if let err = chunk.error {
            return .error(err, requestID: parseMalmRequestID(chunk.id))
        }
        return .chunk(chunk)
    }

    static func parseMalmRequestID(_ rawID: String?) -> UInt64? {
        guard let rawID, rawID.hasPrefix("chatcmpl-malm-") else { return nil }
        return UInt64(rawID.dropFirst("chatcmpl-malm-".count))
    }
}

struct InlineThinkParser: Sendable {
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
    nonisolated static let contextCapOptions: [(label: String, tokens: Int)] = [
        ("4K", 4096),
        ("8K", 8192),
        ("16K", 16384),
        ("32K", 32768),
        ("64K", 65536),
    ]
    nonisolated static let defaultConfiguredCtx = 65536
    nonisolated static let minConfiguredCtx = 2048
    nonisolated static let maxConfiguredCtx = 65536

    nonisolated static func sanitizeConfiguredCtx(_ value: Int) -> Int {
        guard value > 0 else { return defaultConfiguredCtx }
        return min(max(value, minConfiguredCtx), maxConfiguredCtx)
    }

    nonisolated static func formatContextCapLabel(_ tokens: Int) -> String {
        if tokens >= 1024 && tokens % 1024 == 0 {
            return "\(tokens / 1024)K"
        }
        return MalmTheme.formatInt(tokens)
    }

    nonisolated static func daemonLaunchConfiguration(
        configuredCtx: Int,
        serverDefaultReasoningEffort: ReasoningEffort,
        idleUnpinSec: Int,
        port: Int = 7420,
        modelVariant: ModelVariant = .stock
    ) -> DaemonLaunchConfiguration {
        let safeCtx = sanitizeConfiguredCtx(configuredCtx)
        let safeIdle = max(0, min(86400, idleUnpinSec))
        var envOverrides: [String: String] = [
            "MALM_IDLE_UNPIN_SEC": "\(safeIdle)",
            "MALM_REASONING_EFFORT": serverDefaultReasoningEffort.rawValue,
        ]
        if modelVariant != .stock {
            envOverrides["MALM_VARIANT"] = modelVariant.rawValue
        }
        return DaemonLaunchConfiguration(
            arguments: ["serve", "--port", "\(port)", "--ctx", "\(safeCtx)"],
            envOverrides: envOverrides
        )
    }

    nonisolated static func needsRestartForModelVariant(
        isConnected: Bool,
        isManagingDaemon: Bool,
        activeServerModelID: String?,
        configuredModelVariant: ModelVariant
    ) -> Bool {
        guard isConnected && isManagingDaemon else { return false }
        let active = ModelVariant.fromServerModelID(activeServerModelID)
        return active != configuredModelVariant
    }

    nonisolated static func variantInstallPath(
        _ variant: ModelVariant,
        searchRoots: [String]? = nil
    ) -> String? {
        let fm = FileManager.default
        let roots: [String]
        if let custom = searchRoots {
            roots = custom
        } else {
            let home = fm.homeDirectoryForCurrentUser.path
            roots = [
                "models",
                "\(home)/Library/Application Support/Malm/models",
                "\(home)/.cache/malm/models",
            ]
        }
        let s1Name = variant.shard1Filename
        let s2Name = "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
        for root in roots {
            let dirs = [
                root,
                "\(root)/UD-IQ4_XS",
                "\(root)/Qwen4-35B-A3B/UD-IQ4_XS",
            ]
            for d in dirs {
                let s1Path = "\(d)/\(s1Name)"
                if fm.fileExists(atPath: s1Path) && fm.fileExists(atPath: "\(d)/\(s2Name)") {
                    return s1Path
                }
            }
        }
        return nil
    }

    nonisolated static func isVariantInstalledOnDisk(
        _ variant: ModelVariant,
        searchRoots: [String]? = nil
    ) -> Bool {
        variantInstallPath(variant, searchRoots: searchRoots) != nil
    }

    nonisolated static func modelVariantDownloadLabel(stockInstalled: Bool) -> String {
        stockInstalled ? "Download (~210 MB)" : "Download (20.5 GB)"
    }

    struct VariantFetchProgressUpdate: Equatable, Sendable {
        let fraction: Double?
        let status: String
    }

    nonisolated static func parseFetchProgressLine(_ rawLine: String) -> VariantFetchProgressUpdate? {
        let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !line.isEmpty else { return nil }
        if line.contains("using APFS CoW delta-fetch") {
            return VariantFetchProgressUpdate(fraction: 0.05, status: "Cloning Stock Shard 1 (~0 MB)…")
        }
        if let range = line.range(of: "patched ") {
            let rest = line[range.upperBound...]
            let parts = rest.split(separator: "/")
            if parts.count == 2 {
                let doneStr = parts[0].trimmingCharacters(in: .whitespaces)
                let totalStr = parts[1]
                    .replacingOccurrences(of: "MiB", with: "")
                    .trimmingCharacters(in: .whitespaces)
                if let done = Double(doneStr), let total = Double(totalStr), total > 0 {
                    let ratio = max(0.0, min(1.0, done / total))
                    let frac = 0.08 + 0.72 * ratio
                    return VariantFetchProgressUpdate(
                        fraction: frac,
                        status: String(format: "Downloading delta (%.0f / %.0f MB)…", done, total)
                    )
                }
            }
        }
        if line.contains("verifying full") && line.contains("SHA-256") {
            return VariantFetchProgressUpdate(fraction: 0.85, status: "Verifying full SHA-256…")
        }
        if line.contains("verified SHA-256") {
            return VariantFetchProgressUpdate(fraction: 1.0, status: "Verified SHA-256")
        }
        if line.contains("already present") {
            return VariantFetchProgressUpdate(fraction: 1.0, status: "Already installed")
        }
        if line.contains("downloading ") {
            return VariantFetchProgressUpdate(fraction: nil, status: "Downloading model weights…")
        }
        return nil
    }

    nonisolated static func needsRestartForContextCap(
        isConnected: Bool,
        isManagingDaemon: Bool,
        activeServerCtx: Int?,
        configuredCtx: Int
    ) -> Bool {
        guard isConnected && isManagingDaemon else { return false }
        return (activeServerCtx ?? configuredCtx) != configuredCtx
    }

    nonisolated static func resolveActiveServerDefaultReasoningEffort(
        isConnected: Bool,
        isUpdatingServerConfig: Bool,
        serverReportedRaw: String?,
        localDefault: ReasoningEffort
    ) -> ReasoningEffort {
        if isConnected, !isUpdatingServerConfig,
           let raw = serverReportedRaw,
           let parsed = ReasoningEffort(rawValue: raw.lowercased())
        {
            return parsed
        }
        return localDefault
    }

    let baseURL = URL(string: "http://127.0.0.1:7420")!
    let apiURLString = "http://127.0.0.1:7420/v1"
    var contextLimit: Int {
        if let ctx = stats?.ctxLimit {
            return ctx
        }
        return configuredCtx
    }

    // Navigation & toast
    var selectedTab: AppTab = .monitor
    var toastMessage: String?

    // Engine state
    var stats: EngineStats? {
        didSet { syncMenuBarAnimation() }
    }
    var engineMode: EngineStatusMode = .stopped {
        didSet { syncMenuBarAnimation() }
    }
    var menuBarAnimFrame: Int = 0
    var isManagingDaemon = false
    var isClearingCache = false
    var isUpdatingResidency = false
    var isUpdatingServerConfig = false
    var isRestartingEngine = false
    var isFetchingModelVariant = false
    var modelVariantFetchStatus: String?
    var modelVariantFetchProgress: Double?
    var modelVariantFetchError: String?
    var isRemovingModelVariant = false
    var isStockInstalled = false
    var isHereticV3Installed = false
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
    private var chatPersistenceBlocked = false
    private var pendingStartupToast: String?
    @ObservationIgnored private let userDefaults: UserDefaults
    @ObservationIgnored private let chatsFileURL: URL

    // Live generation state
    var isGenerating = false {
        didSet { syncMenuBarAnimation() }
    }
    var streamingPhase: StreamingPhase?
    var liveElapsedSeconds: Double = 0
    var activeTurnID: UUID?

    // Generation settings (persisted in UserDefaults)
    var replyLimit: Int {
        didSet { userDefaults.set(replyLimit, forKey: "malm.replyLimit") }
    }
    var temperature: Double {
        didSet { userDefaults.set(temperature, forKey: "malm.temperature") }
    }
    var topP: Double {
        didSet { userDefaults.set(topP, forKey: "malm.topP") }
    }
    var reasoningEffort: ReasoningEffort {
        didSet { userDefaults.set(reasoningEffort.rawValue, forKey: "malm.reasoningEffort") }
    }
    var systemPrompt: String {
        didSet { userDefaults.set(systemPrompt, forKey: "malm.systemPrompt") }
    }
    var idleUnpinSec: Int {
        didSet { userDefaults.set(idleUnpinSec, forKey: "malm.idleUnpinSec") }
    }
    var configuredCtx: Int {
        didSet {
            let clamped = Self.sanitizeConfiguredCtx(configuredCtx)
            if configuredCtx != clamped {
                configuredCtx = clamped
                return
            }
            userDefaults.set(clamped, forKey: "malm.configuredCtx")
        }
    }
    var serverDefaultReasoningEffort: ReasoningEffort {
        didSet {
            userDefaults.set(serverDefaultReasoningEffort.rawValue, forKey: "malm.serverDefaultReasoningEffort")
        }
    }
    var configuredModelVariant: ModelVariant {
        didSet {
            userDefaults.set(configuredModelVariant.rawValue, forKey: "malm.modelVariant")
            refreshInstalledModelVariants()
        }
    }

    let hostMemoryMib: UInt64 = ProcessInfo.processInfo.physicalMemory / (1024 * 1024)

    // Visibility & tasks
    private(set) var isPopoverVisible = false
    private(set) var isMainWindowVisible = false
    private var pollTask: Task<Void, Never>?
    private var tickTask: Task<Void, Never>?
    private var streamTask: Task<Void, Never>?
    private var toastTask: Task<Void, Never>?
    private var residencyTask: Task<Void, Never>?
    private var configTask: Task<Void, Never>?
    private var configUpdateGeneration: UInt64 = 0
    private var stopTask: Task<Void, Never>?
    private var restartTask: Task<Void, Never>?
    private var fetchVariantTask: Task<Void, Never>?
    private var removeVariantTask: Task<Void, Never>?
    @ObservationIgnored private var menuBarAnimTask: Task<Void, Never>?
    private var daemonProcess: Process?
    private var stoppingProcess: Process?
    private var didAutoStart = false
    @ObservationIgnored private var cancelFlushCallback: (() -> Void)?
    @ObservationIgnored private let persistQueue = DispatchQueue(label: "com.malm.chat-history-persist", qos: .utility)

    // MARK: - Computed Properties

    var isConnected: Bool {
        engineMode.isUp
    }

    var needsRestartForContextCap: Bool {
        Self.needsRestartForContextCap(
            isConnected: isConnected,
            isManagingDaemon: isManagingDaemon,
            activeServerCtx: stats?.ctxLimit,
            configuredCtx: configuredCtx
        )
    }

    var activeModelVariant: ModelVariant {
        if isConnected, let modelID = stats?.model {
            return ModelVariant.fromServerModelID(modelID)
        }
        return configuredModelVariant
    }

    var needsRestartForModelVariant: Bool {
        Self.needsRestartForModelVariant(
            isConnected: isConnected,
            isManagingDaemon: isManagingDaemon,
            activeServerModelID: stats?.model,
            configuredModelVariant: configuredModelVariant
        )
    }

    var activeServerDefaultReasoningEffort: ReasoningEffort {
        Self.resolveActiveServerDefaultReasoningEffort(
            isConnected: isConnected,
            isUpdatingServerConfig: isUpdatingServerConfig,
            serverReportedRaw: stats?.reasoningEffortDefault,
            localDefault: serverDefaultReasoningEffort
        )
    }

    var liveActiveRequest: EngineActiveRequest? {
        guard engineMode.isUp, let act = stats?.activeRequest, act.active else { return nil }
        return act
    }

    var queuedRequestsCount: Int {
        guard engineMode.isUp else { return 0 }
        return Int(clamping: stats?.queuedRequests ?? 0)
    }

    var activeSlotsCount: Int {
        guard engineMode.isUp else { return 0 }
        return Int(clamping: stats?.activeSlots ?? 0)
    }

    var aggregateDecodeTokS: Double {
        guard engineMode.isUp else { return 0 }
        return stats?.aggregateDecodeTokS ?? 0
    }

    var isBusy: Bool {
        isGenerating || engineMode == .answering || liveActiveRequest != nil || activeSlotsCount > 0
    }

    var liveActivityText: String? {
        let queued = queuedRequestsCount
        let queueSuffix = queued > 0 ? " · \(queued) queued" : ""
        let slots = activeSlotsCount
        if slots >= 2 {
            let agg = aggregateDecodeTokS
            let base = agg > 0
                ? String(format: "%d slots · %.0f tok/s", slots, agg)
                : "\(slots) active slots"
            return base + queueSuffix
        }
        if let act = liveActiveRequest {
            let base: String
            switch act.stage {
            case "waking":
                base = "Waking GPU…"
            case "vision":
                base = "Encoding vision…"
            case "prefill":
                if act.promptTokens > 0 {
                    base = "Prefilling \(MalmTheme.formatCompactTokens(Int(clamping: act.promptTokens)))…"
                } else {
                    base = "Prefilling…"
                }
            case "decoding":
                if act.liveDecodeTokS > 0 {
                    base = String(format: "Decoding · %.0f tok/s", act.liveDecodeTokS)
                } else if act.outputTokens > 0 {
                    base = "Decoding · \(MalmTheme.formatUInt64(act.outputTokens)) tok"
                } else {
                    base = "Decoding…"
                }
            default:
                base = "Answering…"
            }
            return base + queueSuffix
        }
        if queued > 0 {
            return "\(queued) queued"
        }
        return nil
    }

    var liveActivityCompactText: String? {
        let queued = queuedRequestsCount
        let queueSuffix = queued > 0 ? " · +\(queued)" : ""
        let slots = activeSlotsCount
        if slots >= 2 {
            let agg = aggregateDecodeTokS
            let base = agg > 0
                ? String(format: "%d× · %.0f tok/s", slots, agg)
                : "\(slots) slots"
            return base + queueSuffix
        }
        if let act = liveActiveRequest {
            let base: String
            switch act.stage {
            case "waking":
                base = "Waking…"
            case "vision":
                base = "Vision…"
            case "prefill":
                base = act.promptTokens > 0
                    ? "Prefill \(MalmTheme.formatCompactTokens(Int(clamping: act.promptTokens)))…"
                    : "Prefill…"
            case "decoding":
                base = act.liveDecodeTokS > 0
                    ? String(format: "%.0f tok/s", act.liveDecodeTokS)
                    : "Decoding…"
            default:
                base = "Busy"
            }
            return base + queueSuffix
        }
        if queued > 0 {
            return "+\(queued) queued"
        }
        return nil
    }

    var modelName: String {
        stats?.model ?? configuredModelVariant.serverModelID
    }

    var gpuName: String {
        stats?.gpuName ?? "Apple M2 Max"
    }

    var engineVersion: String {
        stats?.version
            ?? (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String)
            ?? "0.0.0"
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
        if let act = liveActiveRequest, act.elapsedMs > 0 {
            return act.elapsedMs / 1000.0
        }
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

    /// Cold (uncached) prefill throughput estimate: prefers authoritative `cold_prefill_tok_s`
    /// when reported by the engine, falling back to heuristic filtering on older binaries.
    var estimatedColdPrefillTokS: Double {
        if let authoritative = requests.suffix(12).map(\.coldPrefillTokS).filter({ $0 > 0 }).last {
            return authoritative
        }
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
        let slots = activeSlotsCount
        switch engineMode {
        case .ready:
            if isBusy {
                return slots >= 2 ? "Engine answering (\(slots) slots)" : "Engine answering"
            }
            return "Engine ready"
        case .answering:
            return slots >= 2 ? "Engine answering (\(slots) slots)" : "Engine answering"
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
        if let live = liveActivityText {
            return live
        }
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
        if isBusy { return .busy }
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

    init(
        userDefaults: UserDefaults = .standard,
        chatsFileURL: URL? = nil,
        startBackgroundTasks: Bool = true
    ) {
        self.userDefaults = userDefaults
        self.chatsFileURL = chatsFileURL ?? Self.defaultChatsFileURL

        let ud = userDefaults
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

        if ud.object(forKey: "malm.idleUnpinSec") != nil {
            let savedIdle = ud.integer(forKey: "malm.idleUnpinSec")
            self.idleUnpinSec = [0, 15, 60, 300].contains(savedIdle) ? savedIdle : 60
        } else {
            self.idleUnpinSec = 60
        }

        if ud.object(forKey: "malm.configuredCtx") != nil {
            self.configuredCtx = Self.sanitizeConfiguredCtx(ud.integer(forKey: "malm.configuredCtx"))
        } else {
            self.configuredCtx = Self.defaultConfiguredCtx
        }

        if let raw = ud.string(forKey: "malm.serverDefaultReasoningEffort"),
           let eff = ReasoningEffort(rawValue: raw)
        {
            self.serverDefaultReasoningEffort = eff
        } else {
            self.serverDefaultReasoningEffort = .off
        }

        if let rawVar = ud.string(forKey: "malm.modelVariant"),
           let mv = ModelVariant(rawValue: rawVar)
        {
            self.configuredModelVariant = mv
        } else {
            self.configuredModelVariant = .stock
        }
        self.isStockInstalled = Self.isVariantInstalledOnDisk(.stock)
        self.isHereticV3Installed = Self.isVariantInstalledOnDisk(.hereticV3)

        if ud.object(forKey: "malm.lastColdStartSeconds") != nil {
            let v = ud.double(forKey: "malm.lastColdStartSeconds")
            self.lastColdStartSeconds = v > 0 ? v : nil
        }

        self.activeChatID = UUID()
        loadSavedChats()

        if startBackgroundTasks {
            startPolling(immediate: false)
            startTicker()
        }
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

    private func syncMenuBarAnimation() {
        let shouldAnimate = isBusy && !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
        if shouldAnimate {
            guard menuBarAnimTask == nil else { return }
            menuBarAnimTask = Task { [weak self] in
                while !Task.isCancelled {
                    try? await Task.sleep(for: .milliseconds(135))
                    guard !Task.isCancelled, let self else { break }
                    guard self.isBusy && !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion else {
                        break
                    }
                    self.menuBarAnimFrame = (self.menuBarAnimFrame + 1) % MenuBarMarkImage.busyFrameCount
                }
                if let self, !Task.isCancelled {
                    self.menuBarAnimTask = nil
                    self.menuBarAnimFrame = 0
                }
            }
        } else {
            menuBarAnimTask?.cancel()
            menuBarAnimTask = nil
            if menuBarAnimFrame != 0 {
                menuBarAnimFrame = 0
            }
        }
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
            if let startupToast = pendingStartupToast {
                pendingStartupToast = nil
                showToast(startupToast)
            }
        }
    }

    private var currentPollInterval: Duration {
        if engineMode == .loading {
            return .milliseconds(350)
        }
        let visible = isPopoverVisible || isMainWindowVisible
        let activeInFlight = isBusy || queuedRequestsCount > 0
        if visible && activeInFlight {
            return .milliseconds(300)
        }
        if visible {
            return .seconds(1)
        }
        if activeInFlight {
            return .seconds(1)
        }
        return engineMode.isUp ? .seconds(4) : .seconds(8)
    }

    private func startTicker() {
        tickTask?.cancel()
        tickTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { break }
                let visible = self.isMainWindowVisible || self.isPopoverVisible
                let needsFastTick = visible && (self.engineMode == .loading || self.isBusy)
                let sleepDuration: Duration = needsFastTick ? .milliseconds(250) : .seconds(1)
                try? await Task.sleep(for: sleepDuration)
                guard !Task.isCancelled else { break }
                if self.isMainWindowVisible || self.isPopoverVisible {
                    if self.engineMode == .loading || self.isBusy || self.engineStartedAt != nil {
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
            if !engineMode.isUp && engineMode != .loading && daemonProcess == nil && stopTask == nil {
                startEngine()
            }
        }
    }

    private func fetchStatsData() async throws -> (Data, URLResponse) {
        let url = baseURL.appending(path: "v1/stats")
        var req = URLRequest(url: url)
        req.timeoutInterval = 1.5
        do {
            return try await URLSession.shared.data(for: req)
        } catch let urlErr as URLError where urlErr.code == .networkConnectionLost {
            // Retry once on a fresh socket if the server closed a Keep-Alive connection mid-poll.
            return try await URLSession.shared.data(for: req)
        }
    }

    func refreshStats() async {
        // While intentionally stopping our daemon, keep state .stopped until it actually exits.
        if let stopping = stoppingProcess {
            if !stopping.isRunning {
                finishStoppingDaemon(stopping)
            }
            return
        }

        // Check if owned daemon died unexpectedly while loading or running
        if let proc = daemonProcess, !proc.isRunning {
            handleUnexpectedDaemonExit(proc, status: proc.terminationStatus)
            return
        }

        do {
            let (data, resp) = try await fetchStatsData()
            guard !Task.isCancelled else { return }
            if let stopping = stoppingProcess {
                if !stopping.isRunning {
                    finishStoppingDaemon(stopping)
                }
                return
            }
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
                    userDefaults.set(elapsed, forKey: "malm.lastColdStartSeconds")
                }
                loadingStartedAt = nil
                engineStartedAt = Date()
            }

            let activeNow = isGenerating || decoded.status == "generating" || (decoded.activeRequest?.active == true)
            if activeNow {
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
            if let stopping = stoppingProcess {
                if !stopping.isRunning {
                    finishStoppingDaemon(stopping)
                }
                return
            }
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
            case .networkConnectionLost:
                if let proc = daemonProcess {
                    if !proc.isRunning {
                        handleUnexpectedDaemonExit(proc, status: proc.terminationStatus)
                        return
                    }
                    // Owned daemon is still alive; don't transition to .stopped on a transient connection drop.
                    return
                }
                if engineMode == .loading || isGenerating {
                    return
                }
                if case .failed = engineMode {
                    return
                }
                busyStartedAt = nil
                engineMode = .stopped
            case .cannotConnectToHost, .cannotFindHost:
                if let proc = daemonProcess, !proc.isRunning {
                    handleUnexpectedDaemonExit(proc, status: proc.terminationStatus)
                    return
                }
                if engineMode == .loading {
                    // Wait while daemon starts listening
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
                if let proc = daemonProcess, !proc.isRunning {
                    handleUnexpectedDaemonExit(proc, status: proc.terminationStatus)
                    return
                }
                if engineMode != .loading && !isGenerating {
                    if case .failed = engineMode { return }
                    engineMode = .stopped
                }
            }
        } catch {
            if let stopping = stoppingProcess {
                if !stopping.isRunning {
                    finishStoppingDaemon(stopping)
                }
                return
            }
            if let proc = daemonProcess, !proc.isRunning {
                handleUnexpectedDaemonExit(proc, status: proc.terminationStatus)
                return
            }
            if engineMode != .loading && !isGenerating {
                if case .failed = engineMode { return }
                engineMode = .stopped
            }
        }
    }

    private func ingestRequests(from decoded: EngineStats) {
        let daemonRestarted = decoded.totalRequests < lastObservedTotalRequests
        if daemonRestarted {
            seenRequestTimes.removeAll()
            requests.removeAll()
        }
        let now = Date()
        if let recent = decoded.recentRequests {
            if recent.isEmpty {
                seenRequestTimes.removeAll()
                if daemonRestarted || (decoded.totalRequests == 0 && lastObservedTotalRequests > 0) {
                    requests.removeAll()
                }
                lastObservedTotalRequests = decoded.totalRequests
                lastObservedTotalTokens = decoded.totalTokens
                return
            }
            var activeIDs = Set<UInt64>(minimumCapacity: recent.count)
            var updated: [RequestRecord] = []
            updated.reserveCapacity(recent.count)
            for item in recent {
                activeIDs.insert(item.id)
                let ts = seenRequestTimes[item.id] ?? now
                seenRequestTimes[item.id] = ts
                updated.append(RequestRecord(
                    id: item.id,
                    seenAt: ts,
                    promptTokens: Int(clamping: item.promptTokens),
                    outputTokens: Int(clamping: item.outputTokens),
                    ttftSeconds: item.ttftMs / 1000.0,
                    prefillTokS: item.prefillTokS,
                    decodeTokS: item.decodeTokS,
                    acceptPercent: item.draftingEnabled ? (item.mtpAcceptRate * 100.0) : nil,
                    cacheHitPercent: item.engramHitRate * 100.0,
                    cachedTokens: Int(clamping: item.cachedTokens ?? 0),
                    cacheSource: item.cacheSource,
                    coldPrefillTokS: item.coldPrefillTokS ?? 0,
                    tokensPerStep: item.tokensPerStep ?? 0,
                    drafterUsed: item.drafterUsed,
                    finishReason: item.finishReason,
                    requestedMaxTokens: Int(clamping: item.requestedMaxTokens ?? 0),
                    thinkingTokens: Int(clamping: item.thinkingTokens ?? 0),
                    replyTokens: Int(clamping: item.replyTokens ?? 0),
                    toolCallCount: Int(clamping: item.toolCallCount ?? 0),
                    imageCount: Int(clamping: item.imageCount ?? 0),
                    visionMs: item.visionMs ?? 0
                ))
            }
            seenRequestTimes = seenRequestTimes.filter { activeIDs.contains($0.key) }
            requests = updated
            lastObservedTotalRequests = decoded.totalRequests
            lastObservedTotalTokens = decoded.totalTokens
            return
        }

        // Fallback for older engine binaries without `recent_requests`
        if decoded.totalRequests > lastObservedTotalRequests {
            let outputDelta: Int
            if decoded.totalTokens >= lastObservedTotalTokens {
                outputDelta = Int(clamping: decoded.totalTokens - lastObservedTotalTokens)
            } else {
                outputDelta = Int(clamping: decoded.totalTokens)
            }
            let rawPromptEst = decoded.prefillTokS * decoded.ttftMs / 1000.0
            let promptEst: Int
            if rawPromptEst.isFinite && rawPromptEst > 0 {
                promptEst = Int(min(rawPromptEst.rounded(), Double(Int.max / 2)))
            } else {
                promptEst = 0
            }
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
            let activeIDs = Set(requests.map(\.id))
            seenRequestTimes = seenRequestTimes.filter { activeIDs.contains($0.key) }
        }
        lastObservedTotalRequests = decoded.totalRequests
        lastObservedTotalTokens = decoded.totalTokens
    }

    // MARK: - GPU Residency Management

    var activeIdleUnpinSec: Int {
        if isConnected, let srv = stats?.idleUnpinSec {
            return Int(clamping: srv)
        }
        return idleUnpinSec
    }

    private func applyResidencyResponse(_ res: ResidencyResponse) {
        guard var current = stats else { return }
        if let idle = res.idleUnpinSec {
            current.idleUnpinSec = idle
        }
        if let resident = res.resident {
            current.resident = resident
        }
        if let alloc = res.allocatedMib {
            current.allocatedMib = alloc
        }
        stats = current
    }

    func updateIdleUnpinSec(_ seconds: Int) {
        let clamped = max(0, min(86400, seconds))
        idleUnpinSec = clamped
        residencyTask?.cancel()
        residencyTask = nil
        guard engineMode.isUp else { return }
        guard let body = try? JSONSerialization.data(withJSONObject: ["idle_unpin_sec": clamped]) else {
            showToast("Failed to encode idle unpin setting")
            return
        }
        residencyTask = Task { [weak self] in
            guard let self else { return }
            let url = self.baseURL.appending(path: "v1/residency")
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.timeoutInterval = 15
            req.httpBody = body
            do {
                let (data, resp) = try await URLSession.shared.data(for: req)
                guard !Task.isCancelled else { return }
                guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else {
                    let code = (resp as? HTTPURLResponse)?.statusCode
                    self.showToast(code.map { "Failed to update idle unpin (HTTP \($0))" } ?? "Failed to update idle unpin")
                    return
                }
                if let decoded = try? JSONDecoder().decode(ResidencyResponse.self, from: data) {
                    self.applyResidencyResponse(decoded)
                    if self.stats == nil {
                        await self.refreshStats()
                    }
                } else {
                    await self.refreshStats()
                }
            } catch {
                let cancelled = Task.isCancelled || error is CancellationError || (error as? URLError)?.code == .cancelled
                guard !cancelled else { return }
                self.showToast("Could not update idle unpin: \(error.localizedDescription)")
            }
        }
    }

    func unpinGPU() {
        guard engineMode.isUp, !isUpdatingResidency, !isBusy else { return }
        guard let body = try? JSONSerialization.data(withJSONObject: ["resident": false]) else {
            showToast("Failed to encode unpin request")
            return
        }
        let prevAllocMib = stats?.allocatedMib
        isUpdatingResidency = true
        Task { [weak self] in
            guard let self else { return }
            defer { self.isUpdatingResidency = false }
            let url = self.baseURL.appending(path: "v1/residency")
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.timeoutInterval = 30
            req.httpBody = body
            do {
                let (data, resp) = try await URLSession.shared.data(for: req)
                guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else {
                    let code = (resp as? HTTPURLResponse)?.statusCode
                    self.showToast(code.map { "Failed to unpin GPU (HTTP \($0))" } ?? "Failed to unpin GPU")
                    return
                }
                let decoded = try? JSONDecoder().decode(ResidencyResponse.self, from: data)
                if let decoded {
                    self.applyResidencyResponse(decoded)
                }
                if decoded?.resident == false {
                    if let before = prevAllocMib, let after = decoded?.allocatedMib, before > after {
                        let freedGib = Double(before - after) / 1024.0
                        if freedGib >= 0.1 {
                            self.showToast(String(format: "GPU unpinned (%.1f GiB freed)", freedGib))
                        } else {
                            self.showToast("GPU unpinned")
                        }
                    } else {
                        self.showToast("GPU unpinned")
                    }
                } else if decoded?.resident == true {
                    self.showToast("GPU remained pinned")
                } else {
                    self.showToast("Failed to confirm GPU unpin")
                }
                await self.refreshStats()
            } catch {
                self.showToast("Could not unpin GPU: \(error.localizedDescription)")
            }
        }
    }

    // MARK: - Prefix Cache Management

    func clearPrefixCache(includeDisk: Bool) {
        guard engineMode.isUp, !isClearingCache else { return }
        isClearingCache = true
        Task { [weak self] in
            guard let self else { return }
            defer { self.isClearingCache = false }

            var comps = URLComponents(
                url: self.baseURL.appending(path: "v1/cache/clear"),
                resolvingAgainstBaseURL: false
            )
            if includeDisk {
                comps?.queryItems = [URLQueryItem(name: "disk", value: "true")]
            }
            guard let url = comps?.url else { return }

            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.timeoutInterval = 60
            req.httpBody = try? JSONSerialization.data(withJSONObject: ["disk": includeDisk])

            do {
                let (data, resp) = try await URLSession.shared.data(for: req)
                guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else {
                    self.showToast("Failed to clear prefix cache")
                    return
                }
                let res = try? JSONDecoder().decode(CacheClearResponse.self, from: data)
                let diskCleared = res?.diskCleared ?? includeDisk
                let scope = diskCleared ? "RAM + NVMe" : "RAM"
                let freedMib = (res?.ramMibFreed ?? 0) + (res?.diskMibFreed ?? 0)
                if freedMib >= 1.0 {
                    self.showToast(String(format: "Cleared prefix %@ (%.0f MiB freed)", scope, freedMib))
                } else {
                    self.showToast("Prefix \(scope) cache cleared")
                }
                await self.refreshStats()
            } catch {
                self.showToast("Could not clear prefix cache")
            }
        }
    }

    // MARK: - Server Config Management

    func applyConfigResponse(_ res: EngineConfigResponse) {
        guard var current = stats else { return }
        if let eff = res.reasoningEffortDefault, !eff.isEmpty {
            current.reasoningEffortDefault = eff
        }
        if let ctx = res.ctxLimit, ctx > 0 {
            current.maxCtx = ctx
        }
        if let idle = res.idleUnpinSec {
            current.idleUnpinSec = idle
        }
        stats = current
    }

    func updateServerDefaultReasoningEffort(_ effort: ReasoningEffort) {
        serverDefaultReasoningEffort = effort
        configTask?.cancel()
        configTask = nil
        configUpdateGeneration &+= 1
        let generation = configUpdateGeneration

        guard engineMode.isUp else {
            isUpdatingServerConfig = false
            return
        }
        guard let body = try? JSONSerialization.data(
            withJSONObject: ["reasoning_effort_default": effort.rawValue]
        ) else {
            isUpdatingServerConfig = false
            return
        }

        isUpdatingServerConfig = true
        configTask = Task { [weak self] in
            guard let self else { return }
            defer {
                if self.configUpdateGeneration == generation {
                    self.isUpdatingServerConfig = false
                    self.configTask = nil
                }
            }
            let url = self.baseURL.appending(path: "v1/config")
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.timeoutInterval = 15
            req.httpBody = body
            do {
                let (data, resp) = try await URLSession.shared.data(for: req)
                guard !Task.isCancelled, self.configUpdateGeneration == generation else { return }
                guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else {
                    // Gracefully tolerate older external servers (e.g. 404) without spamming alerts.
                    return
                }
                if let decoded = try? JSONDecoder().decode(EngineConfigResponse.self, from: data) {
                    self.applyConfigResponse(decoded)
                    if self.stats == nil {
                        await self.refreshStats()
                    }
                } else {
                    await self.refreshStats()
                }
            } catch {
                // Gracefully ignore cancellations or unavailable /v1/config on older servers.
            }
        }
    }

    // MARK: - Daemon Lifecycle

    func toggleEngine() {
        guard !isRestartingEngine else { return }
        if engineMode.isUp {
            stopEngine()
        } else if engineMode != .loading && stopTask == nil {
            startEngine()
        }
    }

    func restartEngine() {
        guard !isRestartingEngine, engineMode != .loading else { return }
        if isConnected && !isManagingDaemon {
            showToast("External engine must be restarted manually")
            return
        }
        if stopTask == nil && stoppingProcess == nil {
            if daemonProcess == nil {
                startEngine()
                return
            }
            stopEngine()
        }
        isRestartingEngine = true
        let pendingStop = stopTask
        restartTask = Task { [weak self] in
            defer {
                if let self {
                    self.isRestartingEngine = false
                    self.restartTask = nil
                }
            }
            await pendingStop?.value
            let waitDeadline = ContinuousClock.now + .seconds(5)
            while let self, self.stoppingProcess != nil, ContinuousClock.now < waitDeadline, !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(25))
            }
            guard let self, !Task.isCancelled else { return }
            if let stillRunning = self.stoppingProcess, stillRunning.isRunning {
                self.engineMode = .failed("Previous engine process (pid \(stillRunning.processIdentifier)) is still running; cannot restart.")
                return
            }
            if let existing = self.daemonProcess, existing.isRunning {
                self.engineMode = .failed("Previous engine process (pid \(existing.processIdentifier)) is still running; cannot restart.")
                return
            }
            self.startEngine()
        }
    }

    func startEngine() {
        guard engineMode != .loading else { return }
        if stopTask != nil || stoppingProcess != nil {
            showToast("Engine is still stopping…")
            return
        }
        if let existing = daemonProcess {
            if existing.isRunning {
                return
            }
            daemonProcess = nil
            isManagingDaemon = false
        }
        guard let binary = locateMalmBinary() else {
            engineMode = .failed("malm binary not found. Run just build, then start the engine again.")
            return
        }
        let launch = Self.daemonLaunchConfiguration(
            configuredCtx: configuredCtx,
            serverDefaultReasoningEffort: serverDefaultReasoningEffort,
            idleUnpinSec: idleUnpinSec,
            modelVariant: configuredModelVariant
        )
        let proc = Process()
        proc.executableURL = binary
        proc.arguments = launch.arguments
        proc.environment = launch.mergedEnvironment(with: ProcessInfo.processInfo.environment)
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        proc.terminationHandler = { [weak self] exitedProc in
            let pid = exitedProc.processIdentifier
            let status = exitedProc.terminationStatus
            Task { @MainActor [weak self] in
                self?.handleDaemonTerminated(pid: pid, status: status)
            }
        }
        do {
            try proc.run()
            daemonProcess = proc
            isManagingDaemon = true
            seenRequestTimes.removeAll()
            lastObservedTotalRequests = 0
            lastObservedTotalTokens = 0
            loadingStartedAt = Date()
            busyStartedAt = nil
            engineMode = .loading
            startPolling(immediate: false)
        } catch {
            engineMode = .failed("Failed to launch malm: \(error.localizedDescription)")
        }
    }

    var canSwitchModelVariant: Bool {
        if isConnected && !isManagingDaemon { return false }
        return !isFetchingModelVariant && !isRemovingModelVariant && !isRestartingEngine
    }

    var canRemoveHereticV3: Bool {
        guard isHereticV3Installed, !isFetchingModelVariant, !isRemovingModelVariant, !isRestartingEngine else {
            return false
        }
        if isConnected && !isManagingDaemon && activeModelVariant == .hereticV3 {
            return false
        }
        if isBusy || isGenerating {
            return false
        }
        return true
    }

    func refreshInstalledModelVariants() {
        isStockInstalled = Self.isVariantInstalledOnDisk(.stock)
        isHereticV3Installed = Self.isVariantInstalledOnDisk(.hereticV3)
    }

    func selectModelVariant(_ variant: ModelVariant) {
        guard canSwitchModelVariant else { return }
        modelVariantFetchError = nil
        configuredModelVariant = variant
        refreshInstalledModelVariants()

        let installed = (variant == .stock) ? isStockInstalled : isHereticV3Installed
        if variant == .hereticV3 && !installed {
            fetchModelVariant(.hereticV3, autoSwitchWhenDone: true)
            return
        }

        if isConnected && isManagingDaemon && !isBusy && !isGenerating && activeModelVariant != variant {
            restartEngine()
        }
    }

    func fetchModelVariant(_ variant: ModelVariant, autoSwitchWhenDone: Bool = true) {
        guard !isFetchingModelVariant else { return }
        guard let binary = locateMalmBinary() else {
            modelVariantFetchError = "malm binary not found."
            showToast("malm binary not found")
            return
        }
        isFetchingModelVariant = true
        modelVariantFetchError = nil
        modelVariantFetchProgress = 0.02
        modelVariantFetchStatus = isStockInstalled && variant == .hereticV3
            ? "Preparing APFS delta-fetch…"
            : "Starting download…"

        fetchVariantTask?.cancel()
        fetchVariantTask = Task { [weak self] in
            let result: (rc: Int32, stderrTail: String) = await Task.detached(priority: .userInitiated) { [weak self] in
                let proc = Process()
                proc.executableURL = binary
                proc.arguments = ["fetch", "--variant", variant.rawValue]
                let outPipe = Pipe()
                let errPipe = Pipe()
                proc.standardOutput = outPipe
                proc.standardError = errPipe
                do {
                    try proc.run()
                } catch {
                    return (-1, error.localizedDescription)
                }

                let errReader = Task.detached(priority: .utility) { () -> String in
                    let data = errPipe.fileHandleForReading.readDataToEndOfFile()
                    let text = String(decoding: data, as: UTF8.self)
                    let lines = text.split(whereSeparator: \.isNewline)
                        .map { String($0).trimmingCharacters(in: .whitespaces) }
                        .filter { !$0.isEmpty }
                    return lines.last ?? ""
                }

                var pending = ""
                let outHandle = outPipe.fileHandleForReading
                while true {
                    let chunk = outHandle.availableData
                    if chunk.isEmpty { break }
                    pending.append(String(decoding: chunk, as: UTF8.self))
                    while let nl = pending.firstIndex(of: "\n") {
                        let line = String(pending[..<nl])
                        pending.removeSubrange(...nl)
                        if let update = Self.parseFetchProgressLine(line) {
                            await MainActor.run { [weak self] in
                                guard let self else { return }
                                self.modelVariantFetchStatus = update.status
                                if let f = update.fraction {
                                    self.modelVariantFetchProgress = f
                                }
                            }
                        }
                    }
                }
                if !pending.isEmpty, let update = Self.parseFetchProgressLine(pending) {
                    await MainActor.run { [weak self] in
                        guard let self else { return }
                        self.modelVariantFetchStatus = update.status
                        if let f = update.fraction {
                            self.modelVariantFetchProgress = f
                        }
                    }
                }

                proc.waitUntilExit()
                let errLine = await errReader.value
                return (proc.terminationStatus, errLine)
            }.value

            guard let self else { return }
            self.fetchVariantTask = nil
            self.isFetchingModelVariant = false
            self.modelVariantFetchStatus = nil
            self.modelVariantFetchProgress = nil
            self.refreshInstalledModelVariants()

            if result.rc == 0 {
                self.modelVariantFetchError = nil
                self.showToast("\(variant.label) ready")
                if autoSwitchWhenDone,
                   self.configuredModelVariant == variant,
                   self.isConnected,
                   self.isManagingDaemon,
                   !self.isBusy,
                   !self.isGenerating,
                   !self.isRestartingEngine,
                   self.activeModelVariant != variant
                {
                    self.restartEngine()
                }
            } else {
                let errMsg = result.stderrTail.isEmpty
                    ? "Fetch failed (exit \(result.rc))."
                    : result.stderrTail
                self.modelVariantFetchError = errMsg
                self.showToast("Failed to fetch \(variant.label)")
            }
        }
    }

    func removeHereticV3Variant() {
        guard canRemoveHereticV3 else { return }
        guard let path = Self.variantInstallPath(.hereticV3) else {
            refreshInstalledModelVariants()
            return
        }
        isRemovingModelVariant = true
        modelVariantFetchError = nil

        let wasRunningHeretic = isConnected && isManagingDaemon && activeModelVariant == .hereticV3
        if configuredModelVariant == .hereticV3 {
            configuredModelVariant = .stock
        }

        removeVariantTask?.cancel()
        removeVariantTask = Task { [weak self] in
            guard let self else { return }
            if wasRunningHeretic {
                self.stopEngine()
                let deadline = ContinuousClock.now + .seconds(5)
                while (self.stoppingProcess != nil || self.stopTask != nil) && ContinuousClock.now < deadline {
                    try? await Task.sleep(for: .milliseconds(50))
                    if Task.isCancelled {
                        self.isRemovingModelVariant = false
                        return
                    }
                }
            }

            do {
                try FileManager.default.removeItem(atPath: path)
                self.refreshInstalledModelVariants()
                self.showToast("Removed Heretic v3 (~210 MB freed)")
            } catch {
                self.refreshInstalledModelVariants()
                self.showToast("Failed to remove Heretic v3: \(error.localizedDescription)")
            }

            self.isRemovingModelVariant = false
            self.removeVariantTask = nil

            if wasRunningHeretic && self.isStockInstalled && !self.isConnected && self.daemonProcess == nil {
                self.startEngine()
            }
        }
    }

    func stopEngine() {
        restartTask?.cancel()
        restartTask = nil
        isRestartingEngine = false
        if isGenerating {
            cancelGeneration()
        }
        seenRequestTimes.removeAll()
        lastObservedTotalRequests = 0
        lastObservedTotalTokens = 0
        if stopTask != nil {
            return
        }
        guard let proc = daemonProcess else {
            isManagingDaemon = false
            engineStartedAt = nil
            loadingStartedAt = nil
            busyStartedAt = nil
            engineMode = .stopped
            return
        }

        stoppingProcess = proc
        engineStartedAt = nil
        loadingStartedAt = nil
        busyStartedAt = nil
        engineMode = .stopped

        if !proc.isRunning {
            finishStoppingDaemon(proc)
            return
        }

        proc.terminate()
        stopTask = Task { [weak self] in
            let deadline = ContinuousClock.now + .seconds(3)
            while proc.isRunning && ContinuousClock.now < deadline {
                try? await Task.sleep(for: .milliseconds(50))
                if Task.isCancelled { return }
            }
            if proc.isRunning {
                let pid = proc.processIdentifier
                if pid > 0 {
                    kill(pid, SIGKILL)
                }
                let killDeadline = ContinuousClock.now + .seconds(2)
                while proc.isRunning && ContinuousClock.now < killDeadline {
                    try? await Task.sleep(for: .milliseconds(50))
                    if Task.isCancelled { return }
                }
            }
            guard let self else { return }
            if proc.isRunning {
                // Keep stoppingProcess/daemonProcess retained so restartEngine/startEngine never spawn a duplicate daemon.
                self.stopTask = nil
                self.engineMode = .failed("Engine process (pid \(proc.processIdentifier)) did not exit after SIGKILL.")
                return
            }
            self.finishStoppingDaemon(proc)
        }
    }

    private func handleDaemonTerminated(pid: Int32, status: Int32) {
        if let stopping = stoppingProcess, stopping.processIdentifier == pid {
            finishStoppingDaemon(stopping)
            return
        }
        guard let proc = daemonProcess, proc.processIdentifier == pid else { return }
        handleUnexpectedDaemonExit(proc, status: status)
    }

    private func finishStoppingDaemon(_ proc: Process) {
        guard stoppingProcess === proc || daemonProcess === proc else { return }
        if stoppingProcess === proc {
            stoppingProcess = nil
            stopTask?.cancel()
            stopTask = nil
        }
        if daemonProcess === proc {
            daemonProcess = nil
            isManagingDaemon = false
        }
        engineStartedAt = nil
        loadingStartedAt = nil
        busyStartedAt = nil
        if engineMode != .loading {
            engineMode = .stopped
        }
    }

    private func handleUnexpectedDaemonExit(_ proc: Process, status: Int32) {
        guard daemonProcess === proc, stoppingProcess !== proc else { return }
        let previousMode = engineMode
        daemonProcess = nil
        isManagingDaemon = false
        engineStartedAt = nil
        busyStartedAt = nil
        if previousMode == .loading {
            loadingStartedAt = nil
            engineMode = .failed("Engine exited during startup (status \(status)).")
        } else if (previousMode == .ready || previousMode == .answering) && status != 0 {
            engineMode = .failed("Engine exited unexpectedly (status \(status))")
        } else if case .failed = previousMode {
            // Preserve existing failure message
        } else {
            engineMode = .stopped
        }
    }

    func shutdownOwnedDaemon() {
        menuBarAnimTask?.cancel()
        menuBarAnimTask = nil
        menuBarAnimFrame = 0
        configTask?.cancel()
        configTask = nil
        isUpdatingServerConfig = false
        restartTask?.cancel()
        restartTask = nil
        isRestartingEngine = false
        stopTask?.cancel()
        stopTask = nil
        var activeProcs: [Process] = []
        var terminatedPIDs = Set<Int32>()
        for proc in [daemonProcess, stoppingProcess].compactMap({ $0 }) {
            let pid = proc.processIdentifier
            guard pid <= 0 || terminatedPIDs.insert(pid).inserted else { continue }
            if proc.isRunning {
                proc.terminate()
                activeProcs.append(proc)
            }
        }
        if !activeProcs.isEmpty {
            let termDeadline = ContinuousClock.now + .milliseconds(600)
            while activeProcs.contains(where: \.isRunning) && ContinuousClock.now < termDeadline {
                usleep(25_000)
            }
            for proc in activeProcs where proc.isRunning {
                let pid = proc.processIdentifier
                if pid > 0 {
                    kill(pid, SIGKILL)
                }
            }
            let killDeadline = ContinuousClock.now + .milliseconds(400)
            while activeProcs.contains(where: \.isRunning) && ContinuousClock.now < killDeadline {
                usleep(25_000)
            }
        }
        persistQueue.sync {}
        daemonProcess = nil
        stoppingProcess = nil
        isManagingDaemon = false
    }

    var canStopEngine: Bool {
        isManagingDaemon && engineMode.isUp && stoppingProcess == nil
    }

    private func locateMalmBinary() -> URL? {
        if let execDir = Bundle.main.executableURL?.deletingLastPathComponent() {
            let embedded = execDir.appending(path: "malm-engine")
            if FileManager.default.isExecutableFile(atPath: embedded.path) {
                return embedded
            }
        }
        var candidates: [URL] = [
            URL(fileURLWithPath: "/opt/homebrew/bin/malm"),
            URL(fileURLWithPath: "/usr/local/bin/malm"),
        ]
        #if DEBUG
        candidates.insert(contentsOf: [
            URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appending(path: "target/malm"),
            URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appending(path: "target/debug/malm"),
        ], at: 0)
        #endif
        return candidates.first { FileManager.default.isExecutableFile(atPath: $0.path) }
    }

    // MARK: - Chat History Persistence

    private static var defaultChatsFileURL: URL {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory())
        let dir = appSupport.appending(path: "Malm", directoryHint: .isDirectory)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appending(path: "chats.json")
    }

    private func loadSavedChats() {
        switch ChatHistoryStorage.load(from: chatsFileURL) {
        case .empty:
            chatPersistenceBlocked = false
        case .loaded(let decoded):
            savedChats = decoded
            chatPersistenceBlocked = false
        case .backedUpCorrupt(let backupURL, let errorDescription):
            chatPersistenceBlocked = false
            let msg = "Unreadable chat history backed up to \(backupURL.lastPathComponent)"
            if isMainWindowVisible {
                showToast(msg)
            } else {
                pendingStartupToast = msg
            }
            fputs("Malm: unreadable chats.json backed up to \(backupURL.lastPathComponent) (\(errorDescription))\n", stderr)
        case .backupFailed(let errorDescription):
            chatPersistenceBlocked = true
            let msg = "Chat history unreadable; saving paused to avoid overwriting"
            if isMainWindowVisible {
                showToast(msg)
            } else {
                pendingStartupToast = msg
            }
            fputs("Malm: unreadable chats.json could not be backed up; disabling chat overwrite (\(errorDescription))\n", stderr)
        case .readFailed(let errorDescription):
            chatPersistenceBlocked = true
            let msg = "Could not read chat history; saving paused"
            if isMainWindowVisible {
                showToast(msg)
            } else {
                pendingStartupToast = msg
            }
            fputs("Malm: could not read chats.json; preserving existing file without overwriting (\(errorDescription))\n", stderr)
        }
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
        let snapshot = savedChats
        let targetURL = chatsFileURL
        let blocked = chatPersistenceBlocked
        persistQueue.async { [weak self] in
            do {
                try ChatHistoryStorage.save(snapshot, to: targetURL, persistenceBlocked: blocked)
            } catch {
                fputs("Malm: failed to persist chats.json (\(error.localizedDescription))\n", stderr)
                Task { @MainActor [weak self] in
                    self?.showToast("Could not save chat history")
                }
            }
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
        if !chatPersistenceBlocked {
            let targetURL = chatsFileURL
            persistQueue.async {
                try? FileManager.default.removeItem(at: targetURL)
            }
        }
    }

    // MARK: - Chat Streaming

    func estimateDraftTokens(draft: String, files: [AttachedTextFile]) -> Int {
        let draftTok = Int(ceil(Double(draft.trimmingCharacters(in: .whitespacesAndNewlines).count) / 4.0))
        let fileTok = files.reduce(0) { $0 + $1.estimatedTokens + 12 }
        // On Turn 2+, conversationBaseTokens already includes the system prompt from Turn 1's promptTokens.
        let sysTok = turns.isEmpty
            ? Int(ceil(Double(systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines).count) / 4.0))
            : 0
        return draftTok + fileTok + sysTok
    }

    nonisolated static func parseMalmRequestID(_ rawID: String?) -> UInt64? {
        SSEStreamParser.parseMalmRequestID(rawID)
    }

    func cancelGeneration() {
        let wasGenerating = isGenerating || activeTurnID != nil
        // Flush any coalesced SSE deltas and InlineThinkParser tail BEFORE marking cancelled & persisting.
        cancelFlushCallback?()
        cancelFlushCallback = nil
        streamTask?.cancel()
        streamTask = nil
        if let tid = activeTurnID, let idx = turns.firstIndex(where: { $0.id == tid }) {
            turns[idx].wasStopped = true
            turns[idx].finishReason = "cancelled"
            turns[idx].mtpAcceptRate = nil
        }
        isGenerating = false
        streamingPhase = nil
        activeTurnID = nil
        if wasGenerating {
            busyStartedAt = nil
            if engineMode == .answering {
                engineMode = .ready
            }
            persistCurrentChat()
        }
        Task {
            await refreshStats()
        }
    }

    func send(prompt: String, files: [AttachedTextFile]) {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard (!trimmed.isEmpty || !files.isEmpty), !isGenerating, engineMode.isUp else { return }

        let promptEst = conversationBaseTokens + estimateDraftTokens(draft: trimmed, files: files)
        guard promptEst < contextLimit else { return }

        let previousChatTitle = chatTitle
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

        let chatID = activeChatID
        let turnID = UUID()
        let newTurn = ChatTurn(
            id: turnID,
            userPrompt: trimmed,
            attachedFiles: files,
            promptTokens: promptEst,
            draftingOff: false,
            requestedMaxTokens: reqMaxTokens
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
            if let idx = turns.firstIndex(where: { $0.id == turnID }) {
                turns.remove(at: idx)
            }
            if turns.isEmpty {
                chatTitle = previousChatTitle
            }
            isGenerating = false
            streamingPhase = nil
            activeTurnID = nil
            busyStartedAt = nil
            if engineMode == .answering {
                engineMode = .ready
            }
            showToast("Could not encode chat request")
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
            var sawDone = false
            var parsedReqID: UInt64?
            var streamFinishReason: String?
            var streamErrorMessage: String?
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
                let isCurrent = (activeTurnID == turnID)
                let hasDelta = !pendingReasoning.isEmpty || !pendingContent.isEmpty
                    || (isCurrent && pendingPhase != streamingPhase)
                    || pendingTTFT != nil
                guard hasDelta || force else { return }
                if !force && lastFlush.duration(to: .now) < flushInterval && (!isCurrent || pendingPhase == streamingPhase) && pendingTTFT == nil {
                    return
                }
                if activeChatID == chatID, let idx = turns.firstIndex(where: { $0.id == turnID }) {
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
                if isCurrent && streamingPhase != pendingPhase {
                    streamingPhase = pendingPhase
                }
                lastFlush = ContinuousClock.now
            }

            // Register synchronous cancellation flush so cancelGeneration() never drops coalesced deltas or parser tail.
            cancelFlushCallback = {
                let tail = inlineParser.flush()
                if !tail.reasoning.isEmpty { pendingReasoning += tail.reasoning }
                if !tail.content.isEmpty { pendingContent += tail.content }
                flushPending(force: true)
            }
            defer {
                if activeTurnID == turnID {
                    cancelFlushCallback = nil
                }
            }

            // Live timer while reading prompt / streaming
            let elapsedUpdater = Task { [weak self] in
                while !Task.isCancelled {
                    try? await Task.sleep(for: .milliseconds(100))
                    guard let self, !Task.isCancelled, self.activeTurnID == turnID else { break }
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
                    var errDetail = "Engine returned an error"
                    var errBytes = Data()
                    for try await byte in bytes {
                        if Task.isCancelled { break }
                        errBytes.append(byte)
                        if errBytes.count >= 4096 { break }
                    }
                    if !Task.isCancelled {
                        if let env = try? JSONDecoder().decode(ErrorEnvelope.self, from: errBytes),
                           let msg = env.error?.message, !msg.isEmpty {
                            errDetail = msg
                        } else if let http = resp as? HTTPURLResponse {
                            errDetail = "Engine returned HTTP \(http.statusCode)"
                        }
                        if activeChatID == chatID, let idx = turns.firstIndex(where: { $0.id == turnID }) {
                            turns[idx].errorMessage = errDetail
                            turns[idx].finishReason = "error"
                        }
                    }
                    if activeTurnID == turnID {
                        isGenerating = false
                        streamingPhase = nil
                        activeTurnID = nil
                        busyStartedAt = nil
                        if engineMode == .answering {
                            engineMode = .ready
                        }
                        streamTask = nil
                        if activeChatID == chatID {
                            persistCurrentChat()
                        }
                        await refreshStats()
                    }
                    return
                }

                sseLoop: for try await line in bytes.lines {
                    if Task.isCancelled { break }
                    guard let event = SSEStreamParser.parseLine(line) else { continue }
                    let chunk: StreamChunk
                    switch event {
                    case .done:
                        sawDone = true
                        break sseLoop
                    case .error(let err, let reqID):
                        if parsedReqID == nil, let reqID {
                            parsedReqID = reqID
                        }
                        streamErrorMessage = err.message ?? "Engine inference failed"
                        streamFinishReason = "error"
                        break sseLoop
                    case .chunk(let parsedChunk):
                        chunk = parsedChunk
                    }

                    if parsedReqID == nil, let reqID = Self.parseMalmRequestID(chunk.id) {
                        parsedReqID = reqID
                    }
                    if let usage = chunk.usage {
                        if let pt = usage.promptTokens, pt > 0 { streamUsagePromptTokens = pt }
                        if let ct = usage.completionTokens, ct > 0 { streamUsageCompletionTokens = ct }
                    }
                    guard let choice = chunk.choices?.first else { continue }
                    if let fr = choice.finishReason, !fr.isEmpty {
                        streamFinishReason = fr
                        if fr == "error" && streamErrorMessage == nil {
                            streamErrorMessage = "Metal GPU inference failed during generation"
                        }
                    }
                    guard let delta = choice.delta else { continue }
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

                // Flush inline parser tail + any remaining coalesced deltas (skip if superseded by cancellation)
                if !Task.isCancelled || activeTurnID == turnID {
                    let tail = inlineParser.flush()
                    if !tail.reasoning.isEmpty { pendingReasoning += tail.reasoning }
                    if !tail.content.isEmpty { pendingContent += tail.content }
                    flushPending(force: true)

                    if activeChatID == chatID, let idx = turns.firstIndex(where: { $0.id == turnID }) {
                        var updated = turns[idx]
                        if let pt = streamUsagePromptTokens, pt > 0 {
                            updated.promptTokens = pt
                        }
                        if let ct = streamUsageCompletionTokens, ct > 0, updated.thinkingTokens == 0 {
                            updated.replyTokens = ct
                        }
                        if let ts = thinkingStartInstant, !updated.reasoning.isEmpty, updated.thinkingSeconds == nil {
                            updated.thinkingSeconds = secs(since: ts)
                        }
                        if Task.isCancelled {
                            updated.wasStopped = true
                            updated.finishReason = "cancelled"
                            updated.mtpAcceptRate = nil
                        } else if let errMsg = streamErrorMessage {
                            updated.errorMessage = errMsg
                            updated.finishReason = "error"
                        } else if !sawDone && streamFinishReason == nil {
                            updated.errorMessage = "Connection closed before response finished"
                            updated.finishReason = "error"
                        } else {
                            let totalOut = streamUsageCompletionTokens ?? (thinkingCount + replyCount)
                            updated.finishReason = streamFinishReason
                            if totalOut == 0 && updated.errorMessage == nil {
                                updated.errorMessage = "No tokens returned"
                            } else if streamFinishReason == "length" || (streamFinishReason == nil && totalOut >= reqMaxTokens) {
                                updated.hitReplyLimit = true
                                updated.finishReason = "length"
                            }
                        }
                        turns[idx] = updated
                    }
                }
            } catch {
                let cancelledError = Task.isCancelled || error is CancellationError || (error as? URLError)?.code == .cancelled
                if activeTurnID == turnID {
                    flushPending(force: true)
                }
                if !cancelledError, activeChatID == chatID, let idx = turns.firstIndex(where: { $0.id == turnID }) {
                    turns[idx].errorMessage = error.localizedDescription
                    turns[idx].finishReason = "error"
                }
            }

            let wasCancelled = Task.isCancelled
            let isOwnedTurn = (activeTurnID == turnID)
            if isOwnedTurn {
                isGenerating = false
                streamingPhase = nil
                activeTurnID = nil
                busyStartedAt = nil
                if engineMode == .answering {
                    engineMode = .ready
                }
                streamTask = nil
                if activeChatID == chatID {
                    persistCurrentChat()
                }
            }

            guard isOwnedTurn else { return }

            await refreshStats()

            if !wasCancelled, let reqID = parsedReqID,
               stats?.recentRequests?.contains(where: { $0.id == reqID }) != true
            {
                try? await Task.sleep(for: .milliseconds(40))
                await refreshStats()
            }

            // Adopt authoritative engine stats after reply finishes (trap fix from docs/design/README.md)
            if !wasCancelled,
               activeChatID == chatID,
               let s = stats,
               let idx = turns.firstIndex(where: { $0.id == turnID }),
               turns[idx].errorMessage == nil
            {
                var updated = turns[idx]
                let matchedStat: EngineRequestStat?
                if let reqID = parsedReqID {
                    matchedStat = s.recentRequests?.first(where: { $0.id == reqID })
                } else if s.totalRequests == preRequestID + 1,
                          let last = s.recentRequests?.last,
                          last.id == preRequestID + 1
                {
                    matchedStat = last
                } else {
                    matchedStat = nil
                }

                if let reqStat = matchedStat {
                    // Authoritative per-request stats: preserve nil decodeTokS on 1-token prefill-only replies
                    updated.decodeTokS = reqStat.decodeTokS > 0 ? reqStat.decodeTokS : nil
                    if reqStat.ttftMs > 0 {
                        updated.ttftSeconds = reqStat.ttftMs / 1000.0
                    }
                    if reqStat.promptTokens > 0 {
                        updated.promptTokens = Int(clamping: reqStat.promptTokens)
                    }
                    if let tt = reqStat.thinkingTokens, let rt = reqStat.replyTokens, (tt > 0 || rt > 0) {
                        updated.thinkingTokens = Int(clamping: tt)
                        updated.replyTokens = Int(clamping: rt)
                    } else if reqStat.outputTokens > 0 && updated.thinkingTokens == 0 {
                        updated.replyTokens = Int(clamping: reqStat.outputTokens)
                    }
                    if reqStat.cacheSource != nil || (reqStat.cachedTokens ?? 0) > 0 {
                        updated.cachedTokens = Int(clamping: reqStat.cachedTokens ?? 0)
                        updated.cacheSource = reqStat.cacheSource
                    }
                    if let tps = reqStat.tokensPerStep, tps > 0 {
                        updated.tokensPerStep = tps
                    }
                    if let drafter = reqStat.drafterUsed, !drafter.isEmpty {
                        updated.drafterUsed = drafter
                    }
                    if let fr = reqStat.finishReason, !fr.isEmpty {
                        updated.finishReason = fr
                        if fr == "length" {
                            updated.hitReplyLimit = true
                        }
                    }
                    if let rMax = reqStat.requestedMaxTokens, rMax > 0 {
                        updated.requestedMaxTokens = Int(rMax)
                    }
                    if reqStat.draftingEnabled {
                        updated.draftingOff = false
                        updated.mtpAcceptRate = reqStat.mtpAcceptRate
                    } else {
                        updated.draftingOff = true
                        updated.mtpAcceptRate = nil
                    }
                } else if parsedReqID == nil && s.totalRequests == preRequestID + 1 {
                    if let lastReq = requests.last, lastReq.id == preRequestID + 1 {
                        updated.decodeTokS = lastReq.decodeTokS > 0 ? lastReq.decodeTokS : nil
                        if lastReq.ttftSeconds > 0 {
                            updated.ttftSeconds = lastReq.ttftSeconds
                        }
                        if lastReq.promptTokens > 0 {
                            updated.promptTokens = lastReq.promptTokens
                        }
                        if lastReq.thinkingTokens > 0 || lastReq.replyTokens > 0 {
                            updated.thinkingTokens = lastReq.thinkingTokens
                            updated.replyTokens = lastReq.replyTokens
                        } else if lastReq.outputTokens > 0 && updated.thinkingTokens == 0 {
                            updated.replyTokens = lastReq.outputTokens
                        }
                        if let pct = lastReq.acceptPercent {
                            updated.draftingOff = false
                            updated.mtpAcceptRate = pct / 100.0
                        } else {
                            updated.draftingOff = true
                            updated.mtpAcceptRate = nil
                        }
                    }
                }
                turns[idx] = updated
                if activeTurnID == nil {
                    persistCurrentChat()
                }
            }
        }
    }
}
