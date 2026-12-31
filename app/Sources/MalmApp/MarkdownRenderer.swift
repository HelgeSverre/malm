import AppKit
import SwiftUI

// MARK: - Block Model

enum MarkdownAlertKind: String, Equatable, Sendable {
    case note, tip, important, warning, caution

    var title: String { rawValue.capitalized }

    var tint: Color {
        switch self {
        case .note, .tip: return MalmTheme.note
        case .important: return MalmTheme.synFunction
        case .warning: return MalmTheme.warn
        case .caution: return MalmTheme.err
        }
    }

    var symbol: String {
        switch self {
        case .note: return "info.circle"
        case .tip: return "lightbulb"
        case .important: return "exclamationmark.bubble"
        case .warning: return "exclamationmark.triangle"
        case .caution: return "exclamationmark.octagon"
        }
    }
}

enum MarkdownColumnAlignment: Equatable, Sendable {
    case leading
    case center
    case trailing

    var horizontalAlignment: HorizontalAlignment {
        switch self {
        case .leading: .leading
        case .center: .center
        case .trailing: .trailing
        }
    }

    var frameAlignment: Alignment {
        switch self {
        case .leading: .leading
        case .center: .center
        case .trailing: .trailing
        }
    }
}

struct MarkdownListItem: Equatable, Sendable {
    var checked: Bool?
    var text: String
}

struct ToolCallParam: Equatable, Sendable {
    let name: String
    let value: String
}

struct ParsedToolCall: Equatable, Sendable {
    let functionName: String
    let parameters: [ToolCallParam]
    let rawBody: String
}

enum MarkdownBlock: Equatable, Sendable {
    case heading(level: Int, text: String)
    case paragraph(String)
    case code(language: String, text: String)
    case list(ordered: Bool, start: Int, items: [MarkdownListItem])
    case quote(alert: MarkdownAlertKind?, text: String)
    case table(header: [String], alignments: [MarkdownColumnAlignment], rows: [[String]])
    case rule
    case toolCall(ParsedToolCall)
}

// MARK: - Parser

enum MarkdownParser {
    static func parse(_ source: String, streaming: Bool = false) -> [MarkdownBlock] {
        // First split out any <tool_call>...</tool_call> blocks (supports streaming unclosed block).
        let segments = splitToolCalls(source)
        var out: [MarkdownBlock] = []
        for (segIdx, seg) in segments.enumerated() {
            let isTrailingSegment = streaming && segIdx == segments.count - 1
            switch seg {
            case .toolCall(let raw):
                out.append(.toolCall(parseToolCall(raw)))
            case .markdown(let md):
                out.append(contentsOf: parseMarkdownBlocks(md, streaming: isTrailingSegment))
            }
        }
        return out
    }

    private enum TopSegment {
        case markdown(String)
        case toolCall(String)
    }

    private static func splitToolCalls(_ source: String) -> [TopSegment] {
        // Scan outside fenced code blocks (``` or ~~~) so literal <tool_call> inside code blocks
        // stays inside the code fence instead of splitting into a ToolCallCard.
        var result: [TopSegment] = []
        let openTag = "<tool_call>"
        let closeTag = "</tool_call>"

        var mdBuffer = ""
        var inFence = false
        var fenceChar: Character = "`"
        var fenceLen = 0
        var inToolCall = false
        var toolBuffer = ""

        func flushMarkdown() {
            if !mdBuffer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                result.append(.markdown(mdBuffer))
            }
            mdBuffer = ""
        }

        let lines = source.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
        for (lineIdx, rawLine) in lines.enumerated() {
            let line = String(rawLine)
            let suffix = (lineIdx + 1 < lines.count) ? "\n" : ""

            if !inToolCall {
                let trimmed = line.drop(while: { $0 == " " || $0 == "\t" })
                if !inFence {
                    if trimmed.hasPrefix("```") || trimmed.hasPrefix("~~~") {
                        let ch = trimmed.first!
                        let count = trimmed.prefix(while: { $0 == ch }).count
                        let info = trimmed.dropFirst(count)
                        // CommonMark §4.5: backtick code fence info strings cannot contain backticks
                        // (prevents single-line ```<tool_call>``` spans from permanently latching inFence).
                        if count >= 3 && (ch == "~" || !info.contains("`")) {
                            inFence = true
                            fenceChar = ch
                            fenceLen = count
                            mdBuffer += line + suffix
                            continue
                        }
                    }
                } else {
                    if trimmed.first == fenceChar {
                        let count = trimmed.prefix(while: { $0 == fenceChar }).count
                        let rest = trimmed.dropFirst(count).trimmingCharacters(in: .whitespaces)
                        if count >= fenceLen && rest.isEmpty {
                            inFence = false
                            fenceLen = 0
                        }
                    }
                    mdBuffer += line + suffix
                    continue
                }
            }

            // Outside fenced code blocks: parse <tool_call>...</tool_call> tags across lines,
            // skipping inline backtick code spans (`<tool_call>`) so prose discussing tags stays intact.
            var cursor = line.startIndex
            while cursor < line.endIndex {
                if inToolCall {
                    if let closeRange = line.range(of: closeTag, range: cursor..<line.endIndex) {
                        toolBuffer += String(line[cursor..<closeRange.lowerBound])
                        result.append(.toolCall(toolBuffer))
                        toolBuffer = ""
                        inToolCall = false
                        cursor = closeRange.upperBound
                    } else {
                        toolBuffer += String(line[cursor...]) + suffix
                        cursor = line.endIndex
                    }
                } else {
                    // Find earliest of inline backtick or <tool_call> from cursor.
                    let tickIdx = line[cursor...].firstIndex(of: "`")
                    let openRange = line.range(of: openTag, range: cursor..<line.endIndex)
                    if let tIdx = tickIdx, (openRange == nil || tIdx < openRange!.lowerBound) {
                        // Count opening backtick run length and seek matching closing run on this line.
                        var runEnd = tIdx
                        var tickCount = 0
                        while runEnd < line.endIndex && line[runEnd] == "`" {
                            runEnd = line.index(after: runEnd)
                            tickCount += 1
                        }
                        var scan = runEnd
                        var closedAt: String.Index?
                        while scan < line.endIndex {
                            if line[scan] == "`" {
                                var cEnd = scan
                                var cCount = 0
                                while cEnd < line.endIndex && line[cEnd] == "`" {
                                    cEnd = line.index(after: cEnd)
                                    cCount += 1
                                }
                                if cCount == tickCount {
                                    closedAt = cEnd
                                    break
                                }
                                scan = cEnd
                            } else {
                                scan = line.index(after: scan)
                            }
                        }
                        if let spanEnd = closedAt {
                            mdBuffer += String(line[cursor..<spanEnd])
                            cursor = spanEnd
                            if cursor == line.endIndex {
                                mdBuffer += suffix
                            }
                        } else {
                            // Unmatched backtick run: emit through end of tick run and keep scanning.
                            mdBuffer += String(line[cursor..<runEnd])
                            cursor = runEnd
                            if cursor == line.endIndex {
                                mdBuffer += suffix
                            }
                        }
                    } else if let openRange {
                        mdBuffer += String(line[cursor..<openRange.lowerBound])
                        flushMarkdown()
                        inToolCall = true
                        toolBuffer = ""
                        cursor = openRange.upperBound
                    } else {
                        mdBuffer += String(line[cursor...]) + suffix
                        cursor = line.endIndex
                    }
                }
            }
            if line.isEmpty && !suffix.isEmpty {
                if inToolCall {
                    toolBuffer += suffix
                } else {
                    mdBuffer += suffix
                }
            }
        }

        if inToolCall {
            // Streaming unclosed <tool_call>
            result.append(.toolCall(toolBuffer))
        }
        flushMarkdown()
        return result
    }

    /// Parses Qwen4 XML tool calls (`<function=name><parameter=k>v</parameter></function>`)
    /// as well as JSON tool calls (`{"name":"...","arguments":{...}}`).
    private static func parseToolCall(_ raw: String) -> ParsedToolCall {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)

        // 1. Qwen4 native XML format
        if let fnOpen = trimmed.range(of: "<function="),
           let fnEnd = trimmed.range(of: ">", range: fnOpen.upperBound..<trimmed.endIndex)
        {
            let fnName = String(trimmed[fnOpen.upperBound..<fnEnd.lowerBound]).trimmingCharacters(in: .whitespaces)
            var params: [ToolCallParam] = []
            var scan = fnEnd.upperBound
            while let pOpen = trimmed.range(of: "<parameter=", range: scan..<trimmed.endIndex),
                  let pEnd = trimmed.range(of: ">", range: pOpen.upperBound..<trimmed.endIndex)
            {
                let pName = String(trimmed[pOpen.upperBound..<pEnd.lowerBound]).trimmingCharacters(in: .whitespaces)
                let valStart = pEnd.upperBound
                if let pClose = trimmed.range(of: "</parameter>", range: valStart..<trimmed.endIndex) {
                    let val = String(trimmed[valStart..<pClose.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                    params.append(ToolCallParam(name: pName, value: val))
                    scan = pClose.upperBound
                } else {
                    let val = String(trimmed[valStart...])
                        .replacingOccurrences(of: "</function>", with: "")
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    params.append(ToolCallParam(name: pName, value: val))
                    break
                }
            }
            return ParsedToolCall(functionName: fnName.isEmpty ? "tool_call" : fnName, parameters: params, rawBody: trimmed)
        }

        // 2. JSON format fallback
        if let data = trimmed.data(using: .utf8),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let name = obj["name"] as? String
        {
            var params: [ToolCallParam] = []
            if let args = obj["arguments"] as? [String: Any] {
                for key in args.keys.sorted() {
                    let val: String
                    if let s = args[key] as? String {
                        val = s
                    } else if let d = try? JSONSerialization.data(withJSONObject: args[key]!, options: [.fragmentsAllowed]),
                              let s = String(data: d, encoding: .utf8)
                    {
                        val = s
                    } else {
                        val = "\(args[key]!)"
                    }
                    params.append(ToolCallParam(name: key, value: val))
                }
            }
            return ParsedToolCall(functionName: name, parameters: params, rawBody: trimmed)
        }

        return ParsedToolCall(functionName: "tool_call", parameters: [], rawBody: trimmed)
    }

    private static func parseMarkdownBlocks(_ text: String, streaming: Bool = false) -> [MarkdownBlock] {
        var lines = text.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        // While streaming, hide transient 1–2 char partial fence openers (`` ` `` / `` `` `` / `~~`)
        // or empty heading markers (`#`, `## `) on the very last line so they don't flash as raw
        // paragraph text and jump height/font size one token later.
        if streaming, let last = lines.last {
            let trimmedLast = last.trimmingCharacters(in: .whitespaces)
            let isPartialFence = trimmedLast == "`" || trimmedLast == "``" || trimmedLast == "~" || trimmedLast == "~~"
            let isBareHeading = !trimmedLast.isEmpty && trimmedLast.count <= 6 && trimmedLast.allSatisfy { $0 == "#" }
            if (isPartialFence || isBareHeading) && !isInsideOpenFence(lines.dropLast()) {
                lines.removeLast()
            }
        }
        var blocks: [MarkdownBlock] = []
        var i = 0
        var paraBuf: [String] = []

        func flushPara() {
            let joined = paraBuf.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
            if !joined.isEmpty {
                blocks.append(.paragraph(joined))
            }
            paraBuf.removeAll()
        }

        while i < lines.count {
            let line = lines[i]
            let trimmed = line.trimmingCharacters(in: .whitespaces)

            // Blank line ends paragraph
            if trimmed.isEmpty {
                flushPara()
                i += 1
                continue
            }

            // Fenced code block (``` or ~~~)
            if trimmed.hasPrefix("```") || trimmed.hasPrefix("~~~") {
                flushPara()
                let fenceChar = trimmed.first!
                let fenceCount = trimmed.prefix(while: { $0 == fenceChar }).count
                let fence = String(repeating: fenceChar, count: max(fenceCount, 3))
                let lang = String(trimmed.dropFirst(fenceCount)).trimmingCharacters(in: .whitespaces).lowercased()
                i += 1
                var codeLines: [String] = []
                while i < lines.count {
                    let curTrimmed = lines[i].trimmingCharacters(in: .whitespaces)
                    if curTrimmed.hasPrefix(fence),
                       curTrimmed.dropFirst(fence.count).trimmingCharacters(in: .whitespaces).isEmpty
                    {
                        i += 1
                        break
                    }
                    codeLines.append(lines[i])
                    i += 1
                }
                blocks.append(.code(language: lang, text: codeLines.joined(separator: "\n")))
                continue
            }

            // Horizontal rule
            if isHorizontalRule(trimmed) {
                flushPara()
                blocks.append(.rule)
                i += 1
                continue
            }

            // Heading (# .. ######)
            if let (level, headingText) = parseHeading(trimmed) {
                flushPara()
                if !(streaming && headingText.isEmpty && i == lines.count - 1) {
                    blocks.append(.heading(level: level, text: headingText))
                }
                i += 1
                continue
            }

            // Blockquote / GitHub Alert
            if trimmed.hasPrefix(">") {
                flushPara()
                var qLines: [String] = []
                while i < lines.count {
                    let t = lines[i].trimmingCharacters(in: .whitespaces)
                    if t.hasPrefix(">") {
                        var body = String(t.dropFirst())
                        if body.hasPrefix(" ") { body.removeFirst() }
                        qLines.append(body)
                        i += 1
                    } else {
                        break
                    }
                }
                var alert: MarkdownAlertKind? = nil
                if let first = qLines.first?.trimmingCharacters(in: .whitespaces),
                   first.hasPrefix("[!"), first.hasSuffix("]")
                {
                    let key = String(first.dropFirst(2).dropLast()).lowercased()
                    if let kind = MarkdownAlertKind(rawValue: key) {
                        alert = kind
                        qLines.removeFirst()
                    }
                }
                blocks.append(.quote(alert: alert, text: qLines.joined(separator: "\n")))
                continue
            }

            // GFM pipe table (header + separator line)
            if i + 1 < lines.count,
               line.contains("|"),
               let alignments = parseTableSeparator(lines[i + 1])
            {
                flushPara()
                let header = splitTableRow(line)
                i += 2
                var rows: [[String]] = []
                while i < lines.count {
                    let r = lines[i].trimmingCharacters(in: .whitespaces)
                    if r.isEmpty || !r.contains("|") { break }
                    rows.append(splitTableRow(lines[i]))
                    i += 1
                }
                blocks.append(.table(header: header, alignments: alignments, rows: rows))
                continue
            }

            // Unordered list (- / * / +)
            if let item = parseUnorderedItem(trimmed) {
                flushPara()
                var items: [MarkdownListItem] = [item]
                i += 1
                while i < lines.count {
                    let t = lines[i].trimmingCharacters(in: .whitespaces)
                    if let next = parseUnorderedItem(t) {
                        items.append(next)
                        i += 1
                    } else {
                        break
                    }
                }
                blocks.append(.list(ordered: false, start: 1, items: items))
                continue
            }

            // Ordered list (1. / 2) )
            if let (startNum, firstItem) = parseOrderedItem(trimmed) {
                flushPara()
                var items: [MarkdownListItem] = [firstItem]
                i += 1
                while i < lines.count {
                    let t = lines[i].trimmingCharacters(in: .whitespaces)
                    if let (_, next) = parseOrderedItem(t) {
                        items.append(next)
                        i += 1
                    } else {
                        break
                    }
                }
                blocks.append(.list(ordered: true, start: startNum, items: items))
                continue
            }

            paraBuf.append(line)
            i += 1
        }
        flushPara()
        return blocks
    }

    private static func isHorizontalRule(_ trimmed: String) -> Bool {
        let stripped = trimmed.replacingOccurrences(of: " ", with: "")
        guard stripped.count >= 3 else { return false }
        return stripped.allSatisfy { $0 == "-" }
            || stripped.allSatisfy { $0 == "*" }
            || stripped.allSatisfy { $0 == "_" }
    }

    private static func parseHeading(_ trimmed: String) -> (Int, String)? {
        let hashes = trimmed.prefix(while: { $0 == "#" }).count
        guard hashes >= 1 && hashes <= 6 else { return nil }
        let rest = trimmed.dropFirst(hashes)
        guard rest.first == " " else { return nil }
        return (hashes, String(rest.dropFirst()).trimmingCharacters(in: .whitespaces))
    }

    private static func parseUnorderedItem(_ trimmed: String) -> MarkdownListItem? {
        guard trimmed.count >= 2 else { return nil }
        let first = trimmed.first!
        guard (first == "-" || first == "*" || first == "+") else { return nil }
        let after = trimmed.dropFirst()
        guard after.first == " " else { return nil }
        var body = String(after.dropFirst())
        var checked: Bool? = nil
        if body.hasPrefix("[ ] ") {
            checked = false
            body = String(body.dropFirst(4))
        } else if body.hasPrefix("[x] ") || body.hasPrefix("[X] ") {
            checked = true
            body = String(body.dropFirst(4))
        }
        return MarkdownListItem(checked: checked, text: body)
    }

    private static func parseOrderedItem(_ trimmed: String) -> (Int, MarkdownListItem)? {
        let digits = trimmed.prefix(while: { $0.isNumber })
        guard !digits.isEmpty, let num = Int(digits) else { return nil }
        let rest = trimmed.dropFirst(digits.count)
        guard rest.first == "." || rest.first == ")" else { return nil }
        let after = rest.dropFirst()
        guard after.first == " " else { return nil }
        return (num, MarkdownListItem(checked: nil, text: String(after.dropFirst())))
    }

    private static func splitTableRow(_ line: String) -> [String] {
        var s = line.trimmingCharacters(in: .whitespaces)
        if s.hasPrefix("|") { s.removeFirst() }
        if s.hasSuffix("|") { s.removeLast() }
        return s.split(separator: "|", omittingEmptySubsequences: false)
            .map { $0.trimmingCharacters(in: .whitespaces) }
    }

    private static func isInsideOpenFence<S: Sequence>(_ priorLines: S) -> Bool where S.Element == String {
        var openFence: String? = nil
        for line in priorLines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if let fence = openFence {
                if trimmed.hasPrefix(fence),
                   trimmed.dropFirst(fence.count).trimmingCharacters(in: .whitespaces).isEmpty
                {
                    openFence = nil
                }
            } else if trimmed.hasPrefix("```") || trimmed.hasPrefix("~~~") {
                let ch = trimmed.first!
                let count = trimmed.prefix(while: { $0 == ch }).count
                openFence = String(repeating: ch, count: max(count, 3))
            }
        }
        return openFence != nil
    }

    private static func parseTableSeparator(_ line: String) -> [MarkdownColumnAlignment]? {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard trimmed.contains("|"), trimmed.contains("-") else { return nil }
        let cells = splitTableRow(trimmed)
        guard !cells.isEmpty else { return nil }
        var alignments: [MarkdownColumnAlignment] = []
        for cell in cells {
            let c = cell.trimmingCharacters(in: .whitespaces)
            guard !c.isEmpty else { return nil }
            let valid = c.allSatisfy { $0 == "-" || $0 == ":" }
            guard valid, c.contains("-") else { return nil }
            let left = c.hasPrefix(":")
            let right = c.hasSuffix(":")
            if left && right {
                alignments.append(.center)
            } else if right {
                alignments.append(.trailing)
            } else {
                alignments.append(.leading)
            }
        }
        return alignments
    }

    /// Stabilizes dangling inline formatting markers (`**`, `` ` ``, `~~`) on the active
    /// streaming tail line so partial markdown renders in its target style immediately
    /// instead of flashing raw delimiters and reflowing when the closing marker arrives.
    static func stabilizeStreamingInline(_ raw: String) -> String {
        guard !raw.isEmpty else { return raw }
        let lastLineStart = raw.lastIndex(of: "\n").map { raw.index(after: $0) } ?? raw.startIndex
        let tail = raw[lastLineStart...]

        // 1. Check unclosed inline code backtick on the trailing line
        var backtickCount = 0
        var prevBackslash = false
        for ch in tail {
            if ch == "\\" && !prevBackslash {
                prevBackslash = true
                continue
            }
            if ch == "`" && !prevBackslash {
                backtickCount += 1
            }
            prevBackslash = false
        }
        if backtickCount % 2 == 1 {
            // Only auto-close if there is content after the opening backtick
            if !raw.hasSuffix("`") {
                return raw + "`"
            }
            return raw
        }

        // 2. Check unclosed **bold** / ~~strike~~ on the trailing line (outside code spans).
        // Insert synthetic closing delimiters BEFORE trailing whitespace to satisfy CommonMark
        // right-flanking rules, and complete partial 1-char closers (`*` / `~`) with only 1 char.
        var result = raw
        let starOpener = unclosedDoubleDelimiterOffset(tail, char: "*")
        let tildeOpener = unclosedDoubleDelimiterOffset(tail, char: "~")
        // Close innermost (later-opened) delimiter first so nested `**a ~~b ` -> `**a ~~b~~** `
        let orderedClosers: [Character] = switch (starOpener, tildeOpener) {
        case let (s?, t?): s > t ? ["*", "~"] : ["~", "*"]
        case (_?, nil): ["*"]
        case (nil, _?): ["~"]
        case (nil, nil): []
        }
        for delim in orderedClosers {
            result = insertClosingDoubleDelimiter(result, char: delim)
        }
        return result
    }

    /// Returns the character offset of the unclosed double delimiter (`**` or `~~`) on the tail
    /// line if there is at least one non-whitespace, non-delimiter character after it; else `nil`.
    private static func unclosedDoubleDelimiterOffset(_ text: Substring, char: Character) -> Int? {
        let chars = Array(text)
        var i = 0
        var inCode = false
        var openCount = 0
        var lastOpenEnd = -1
        while i < chars.count {
            let ch = chars[i]
            if ch == "\\" {
                i += 2
                continue
            }
            if ch == "`" {
                inCode.toggle()
                i += 1
                continue
            }
            if !inCode && ch == char && i + 1 < chars.count && chars[i + 1] == char {
                openCount += 1
                lastOpenEnd = i + 2
                i += 2
                continue
            }
            i += 1
        }
        guard openCount % 2 == 1, lastOpenEnd < chars.count else { return nil }
        guard chars[lastOpenEnd...].contains(where: { !$0.isWhitespace && $0 != char }) else {
            return nil
        }
        return lastOpenEnd
    }

    private static func insertClosingDoubleDelimiter(_ raw: String, char: Character) -> String {
        // Split off any trailing horizontal whitespace on the active line so the closing
        // delimiter stays right-flanking per CommonMark (`"**bold "` -> `"**bold** "`).
        var splitIdx = raw.endIndex
        while splitIdx > raw.startIndex {
            let prev = raw.index(before: splitIdx)
            let ch = raw[prev]
            if ch == " " || ch == "\t" {
                splitIdx = prev
            } else {
                break
            }
        }
        let body = raw[..<splitIdx]
        let trailingWS = raw[splitIdx...]
        guard !body.isEmpty, body.last != "\\" else { return raw }

        // If the model already emitted the first char of a 2-char closing delimiter
        // (e.g. `"**bold*"` or `"~~strike~"`), append only 1 char instead of 2.
        let closing = (body.last == char) ? String(char) : String(repeating: char, count: 2)
        return String(body) + closing + String(trailingWS)
    }

    private struct InlineCacheKey: Hashable {
        let raw: String
        let sizeTenths: Int
        let isSemibold: Bool
    }

    @MainActor
    private static var inlineCache: [InlineCacheKey: AttributedString] = [:]

    /// Renders inline Markdown (**bold**, *italic*, `code`, ~~strike~~, [links](url)).
    @MainActor
    static func inlineAttributed(
        _ raw: String,
        size: CGFloat = 13,
        weight: Font.Weight = .regular,
        streaming: Bool = false
    ) -> AttributedString {
        let effectiveRaw = streaming ? stabilizeStreamingInline(raw) : raw
        let isSemibold = (weight == .semibold || weight == .bold)
        let key = InlineCacheKey(raw: effectiveRaw, sizeTenths: Int((size * 10).rounded()), isSemibold: isSemibold)
        if !streaming, let cached = inlineCache[key] {
            return cached
        }

        let opts = AttributedString.MarkdownParsingOptions(
            allowsExtendedAttributes: true,
            interpretedSyntax: .inlineOnlyPreservingWhitespace,
            failurePolicy: .returnPartiallyParsedIfPossible
        )
        guard var attr = try? AttributedString(markdown: effectiveRaw, options: opts) else {
            var plain = AttributedString(effectiveRaw)
            plain.font = MalmTheme.sans(size, weight)
            return plain
        }
        for run in attr.runs {
            if let intent = run.inlinePresentationIntent {
                if intent.contains(.code) {
                    attr[run.range].font = MalmTheme.mono(max(10.0, size - 1.5))
                    attr[run.range].foregroundColor = MalmTheme.codeText
                    attr[run.range].backgroundColor = MalmTheme.codeBg
                } else {
                    let runWeight: Font.Weight = (intent.contains(.stronglyEmphasized) || isSemibold) ? .semibold : weight
                    var font = MalmTheme.sans(size, runWeight)
                    if intent.contains(.emphasized) {
                        font = font.italic()
                    }
                    attr[run.range].font = font
                    if intent.contains(.stronglyEmphasized) {
                        attr[run.range].foregroundColor = Color(hex: 0xEBE8E4)
                    }
                    if intent.contains(.strikethrough) {
                        attr[run.range].strikethroughStyle = .single
                        attr[run.range].foregroundColor = MalmTheme.muted
                    }
                }
            } else {
                attr[run.range].font = MalmTheme.sans(size, weight)
            }
            if let link = run.link {
                let scheme = link.scheme?.lowercased() ?? ""
                if scheme == "http" || scheme == "https" {
                    attr[run.range].foregroundColor = MalmTheme.accentText
                    attr[run.range].underlineStyle = .single
                } else {
                    // Strip non-HTTP(S) link schemes (file://, ssh://, custom app schemes) from model output.
                    attr[run.range].link = nil
                }
            }
        }
        if !streaming {
            if inlineCache.count >= 300 {
                inlineCache.removeAll(keepingCapacity: true)
            }
            inlineCache[key] = attr
        }
        return attr
    }
}

// MARK: - SwiftUI Views

struct MarkdownMessageView: View {
    let text: String
    var streaming = false
    var baseFontSize: CGFloat = 13
    var muted = false

    private var blocks: [MarkdownBlock] {
        MarkdownParser.parse(text, streaming: streaming)
    }

    var body: some View {
        let parsed = blocks
        let lastIndex = parsed.count - 1
        VStack(alignment: .leading, spacing: muted ? 7 : 9) {
            ForEach(Array(parsed.enumerated()), id: \.offset) { idx, block in
                MarkdownBlockRow(
                    block: block,
                    showCaret: streaming && idx == lastIndex,
                    baseFontSize: baseFontSize,
                    muted: muted
                )
                .equatable()
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .textSelection(.enabled)
    }
}

private struct MarkdownBlockRow: View, Equatable {
    let block: MarkdownBlock
    let showCaret: Bool
    let baseFontSize: CGFloat
    let muted: Bool

    private var primaryInk: Color {
        muted ? MalmTheme.textThinking : MalmTheme.textBody
    }

    /// Caret explicitly sized below `baseFontSize` so its glyph box stays strictly inside
    /// the surrounding sans line height — eliminating vertical line-wrap & end-of-stream jitter.
    private func streamingCaret(for size: CGFloat) -> AttributedString {
        var a = AttributedString(" ▍")
        a.font = MalmTheme.mono(max(9.5, size - 2.0))
        a.foregroundColor = MalmTheme.accent
        return a
    }

    var body: some View {
        switch block {
        case .heading(let level, let text):
            let size: CGFloat = level == 1 ? (baseFontSize + 4) : (level == 2 ? (baseFontSize + 2) : (baseFontSize + 1))
            let attr = MarkdownParser.inlineAttributed(text, size: size, weight: .semibold, streaming: showCaret)
            Text(showCaret ? attr + streamingCaret(for: size) : attr)
                .foregroundStyle(muted ? MalmTheme.textBody : (level >= 3 ? MalmTheme.textBody : MalmTheme.text))
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.top, 2)

        case .paragraph(let text):
            let attr = MarkdownParser.inlineAttributed(text, size: baseFontSize, streaming: showCaret)
            Text(showCaret ? attr + streamingCaret(for: baseFontSize) : attr)
                .foregroundStyle(primaryInk)
                .lineSpacing(muted ? 3.5 : 5)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)

        case .code(let language, let code):
            CodeBlockCard(language: language, code: code)

        case .list(let ordered, let start, let items):
            VStack(alignment: .leading, spacing: 4) {
                ForEach(Array(items.enumerated()), id: \.offset) { i, item in
                    let itemCaret = showCaret && i == items.count - 1
                    let attr = MarkdownParser.inlineAttributed(item.text, size: baseFontSize, streaming: itemCaret)
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        if let checked = item.checked {
                            Image(systemName: checked ? "checkmark.square.fill" : "square")
                                .font(.system(size: 12))
                                .foregroundStyle(checked ? MalmTheme.accent : MalmTheme.muted)
                        } else {
                            Text(ordered ? "\(start + i)." : "•")
                                .font(MalmTheme.mono(max(10.5, baseFontSize - 2)))
                                .monospacedDigit()
                                .foregroundStyle(MalmTheme.textMuted)
                                .frame(minWidth: ordered ? 18 : 8, alignment: .trailing)
                        }
                        Text(itemCaret ? attr + streamingCaret(for: baseFontSize) : attr)
                            .foregroundStyle(primaryInk)
                            .lineSpacing(muted ? 3.5 : 4.5)
                            .opacity(item.checked == true ? 0.65 : 1)
                            .fixedSize(horizontal: false, vertical: true)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)

        case .quote(let alert, let text):
            let attr = MarkdownParser.inlineAttributed(text, size: baseFontSize, streaming: showCaret)
            if let alert {
                VStack(alignment: .leading, spacing: 5) {
                    Label(alert.title, systemImage: alert.symbol)
                        .font(MalmTheme.sans(12, .semibold))
                        .foregroundStyle(alert.tint)
                    Text(showCaret ? attr + streamingCaret(for: baseFontSize) : attr)
                        .foregroundStyle(primaryInk)
                        .lineSpacing(4)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: MalmTheme.radiusRow).fill(alert.tint.opacity(0.08)))
                .overlay(RoundedRectangle(cornerRadius: MalmTheme.radiusRow).strokeBorder(alert.tint.opacity(0.35), lineWidth: 1))
            } else {
                Text(showCaret ? attr + streamingCaret(for: baseFontSize) : attr)
                    .foregroundStyle(primaryInk)
                    .lineSpacing(4)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(RoundedRectangle(cornerRadius: MalmTheme.radiusRow).fill(MalmTheme.control))
                    .overlay(RoundedRectangle(cornerRadius: MalmTheme.radiusRow).strokeBorder(MalmTheme.line, lineWidth: 1))
            }

        case .table(let header, let alignments, let rows):
            MarkdownTableCard(header: header, alignments: alignments, rows: rows)

        case .rule:
            Rectangle()
                .fill(MalmTheme.borderStrong)
                .frame(height: 1)
                .frame(maxWidth: .infinity)
                .padding(.vertical, 3)

        case .toolCall(let call):
            ToolCallCard(call: call)
        }
    }
}

// MARK: - Code Block Card

struct CodeBlockCard: View {
    let language: String
    let code: String
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(language.isEmpty ? "text" : language)
                    .font(MalmTheme.mono(11, .medium))
                    .foregroundStyle(MalmTheme.muted)
                Spacer()
                Button {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(code, forType: .string)
                    copied = true
                    Task {
                        try? await Task.sleep(for: .seconds(1.5))
                        copied = false
                    }
                } label: {
                    Label(copied ? "Copied" : "Copy", systemImage: copied ? "checkmark" : "doc.on.doc")
                        .font(MalmTheme.sans(11))
                        .foregroundStyle(copied ? Color.green : MalmTheme.text2)
                        .padding(.horizontal, 7)
                        .frame(height: 22)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
            .padding(.leading, 12)
            .padding(.trailing, 6)
            .frame(height: 28)
            .background(MalmTheme.raised)

            Rectangle().fill(MalmTheme.border).frame(height: 1)

            ScrollView(.horizontal, showsIndicators: false) {
                if language == "diff" || language == "patch" {
                    diffBody
                } else {
                    Text(SyntaxHighlighter.highlight(code.isEmpty ? " " : code, language: language))
                        .lineSpacing(3)
                        .fixedSize(horizontal: true, vertical: true)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(MalmTheme.ground)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .clipShape(RoundedRectangle(cornerRadius: MalmTheme.radiusRow, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: MalmTheme.radiusRow, style: .continuous)
                .strokeBorder(MalmTheme.borderStrong, lineWidth: 1)
        )
    }

    private var diffBody: some View {
        VStack(alignment: .leading, spacing: 0) {
            ForEach(Array(code.split(separator: "\n", omittingEmptySubsequences: false).enumerated()), id: \.offset) { _, line in
                let s = String(line)
                let token = SyntaxHighlighter.tokens(s, language: "diff").first?.1 ?? .plain
                Text(s.isEmpty ? " " : s)
                    .font(MalmTheme.mono(12))
                    .foregroundStyle(SyntaxHighlighter.color(token))
                    .fixedSize()
                    .padding(.horizontal, 12)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(
                        token == .added ? MalmTheme.addedBackground :
                            (token == .removed ? MalmTheme.removedBackground : Color.clear)
                    )
            }
        }
        .padding(.vertical, 8)
    }
}

// MARK: - Table Card

private struct MarkdownTableCard: View {
    let header: [String]
    let alignments: [MarkdownColumnAlignment]
    let rows: [[String]]

    private func colAlign(_ i: Int) -> HorizontalAlignment {
        alignments.indices.contains(i) ? alignments[i].horizontalAlignment : .leading
    }

    private func frameAlign(_ i: Int) -> Alignment {
        alignments.indices.contains(i) ? alignments[i].frameAlignment : .leading
    }

    var body: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            Grid(alignment: .leading, horizontalSpacing: 0, verticalSpacing: 0) {
                GridRow {
                    ForEach(Array(header.enumerated()), id: \.offset) { i, h in
                        Text(MarkdownParser.inlineAttributed(h, size: 12, weight: .semibold))
                            .foregroundStyle(MalmTheme.text2)
                            .fixedSize(horizontal: false, vertical: true)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 6)
                            .frame(minWidth: 72, maxWidth: 260, alignment: frameAlign(i))
                            .gridColumnAlignment(colAlign(i))
                    }
                }
                .background(MalmTheme.raised)

                ForEach(Array(rows.enumerated()), id: \.offset) { _, row in
                    Rectangle().fill(MalmTheme.border).frame(height: 1).gridCellUnsizedAxes(.horizontal)
                    GridRow {
                        ForEach(Array(header.indices), id: \.self) { i in
                            let val = row.indices.contains(i) ? row[i] : ""
                            Text(MarkdownParser.inlineAttributed(val, size: 12))
                                .foregroundStyle(MalmTheme.text)
                                .fixedSize(horizontal: false, vertical: true)
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .frame(minWidth: 72, maxWidth: 260, alignment: frameAlign(i))
                                .gridColumnAlignment(colAlign(i))
                        }
                    }
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: MalmTheme.radiusChip))
            .overlay(RoundedRectangle(cornerRadius: MalmTheme.radiusChip).strokeBorder(MalmTheme.borderStrong, lineWidth: 1))
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

// MARK: - Qwen4 Tool Call Card

struct ToolCallCard: View {
    let call: ParsedToolCall
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 7) {
                Image(systemName: "wrench.and.screwdriver")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(MalmTheme.synFunction)
                Text("Tool Call")
                    .font(MalmTheme.sans(11, .medium))
                    .foregroundStyle(MalmTheme.muted)
                Text(call.functionName)
                    .font(MalmTheme.mono(11.5, .semibold))
                    .foregroundStyle(MalmTheme.text)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(MalmTheme.soft, in: RoundedRectangle(cornerRadius: 4))
                Spacer()
                Button {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(call.rawBody, forType: .string)
                    copied = true
                    Task {
                        try? await Task.sleep(for: .seconds(1.5))
                        copied = false
                    }
                } label: {
                    Image(systemName: copied ? "checkmark" : "doc.on.doc")
                        .font(.system(size: 10.5))
                        .foregroundStyle(copied ? .green : MalmTheme.muted)
                }
                .buttonStyle(.plain)
                .help("Copy tool call")
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 7)
            .background(MalmTheme.raised)

            if !call.parameters.isEmpty {
                Rectangle().fill(MalmTheme.border).frame(height: 1)
                VStack(alignment: .leading, spacing: 5) {
                    ForEach(Array(call.parameters.enumerated()), id: \.offset) { _, p in
                        HStack(alignment: .top, spacing: 8) {
                            Text(p.name)
                                .font(MalmTheme.mono(11.5, .medium))
                                .foregroundStyle(MalmTheme.synType)
                                .frame(minWidth: 72, alignment: .leading)
                            Text(p.value)
                                .font(MalmTheme.mono(11.5))
                                .foregroundStyle(MalmTheme.text)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 8)
                .background(MalmTheme.ground)
            } else if !call.rawBody.isEmpty {
                Rectangle().fill(MalmTheme.border).frame(height: 1)
                Text(call.rawBody)
                    .font(MalmTheme.mono(11.5))
                    .foregroundStyle(MalmTheme.text2)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(MalmTheme.ground)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: MalmTheme.radiusRow, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: MalmTheme.radiusRow, style: .continuous)
                .strokeBorder(MalmTheme.synFunction.opacity(0.35), lineWidth: 1)
        )
    }
}
