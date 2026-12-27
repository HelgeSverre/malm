import AppKit
import SwiftUI

// MARK: - Block Model

enum MarkdownAlertKind: String {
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

struct MarkdownListItem {
    var checked: Bool?
    var text: String
}

struct ToolCallParam {
    let name: String
    let value: String
}

struct ParsedToolCall {
    let functionName: String
    let parameters: [ToolCallParam]
    let rawBody: String
}

enum MarkdownBlock {
    case heading(level: Int, text: String)
    case paragraph(String)
    case code(language: String, text: String)
    case list(ordered: Bool, start: Int, items: [MarkdownListItem])
    case quote(alert: MarkdownAlertKind?, text: String)
    case table(header: [String], alignments: [HorizontalAlignment], rows: [[String]])
    case rule
    case toolCall(ParsedToolCall)
}

// MARK: - Parser

enum MarkdownParser {
    static func parse(_ source: String) -> [MarkdownBlock] {
        // First split out any <tool_call>...</tool_call> blocks (supports streaming unclosed block).
        let segments = splitToolCalls(source)
        var out: [MarkdownBlock] = []
        for seg in segments {
            switch seg {
            case .toolCall(let raw):
                out.append(.toolCall(parseToolCall(raw)))
            case .markdown(let md):
                out.append(contentsOf: parseMarkdownBlocks(md))
            }
        }
        return out
    }

    private enum TopSegment {
        case markdown(String)
        case toolCall(String)
    }

    private static func splitToolCalls(_ source: String) -> [TopSegment] {
        var result: [TopSegment] = []
        let openTag = "<tool_call>"
        let closeTag = "</tool_call>"
        var cursor = source.startIndex

        while cursor < source.endIndex {
            guard let openRange = source.range(of: openTag, range: cursor..<source.endIndex) else {
                let tail = String(source[cursor...])
                if !tail.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    result.append(.markdown(tail))
                }
                break
            }
            if openRange.lowerBound > cursor {
                let before = String(source[cursor..<openRange.lowerBound])
                if !before.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    result.append(.markdown(before))
                }
            }
            let bodyStart = openRange.upperBound
            if let closeRange = source.range(of: closeTag, range: bodyStart..<source.endIndex) {
                let body = String(source[bodyStart..<closeRange.lowerBound])
                result.append(.toolCall(body))
                cursor = closeRange.upperBound
            } else {
                // Streaming unclosed <tool_call>
                let body = String(source[bodyStart...])
                result.append(.toolCall(body))
                break
            }
        }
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

    private static func parseMarkdownBlocks(_ text: String) -> [MarkdownBlock] {
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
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
                blocks.append(.heading(level: level, text: headingText))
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

    private static func parseTableSeparator(_ line: String) -> [HorizontalAlignment]? {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard trimmed.contains("|"), trimmed.contains("-") else { return nil }
        let cells = splitTableRow(trimmed)
        guard !cells.isEmpty else { return nil }
        var alignments: [HorizontalAlignment] = []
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

    /// Renders inline Markdown (**bold**, *italic*, `code`, ~~strike~~, [links](url)).
    static func inlineAttributed(_ raw: String, size: CGFloat = 13) -> AttributedString {
        let opts = AttributedString.MarkdownParsingOptions(
            allowsExtendedAttributes: true,
            interpretedSyntax: .inlineOnlyPreservingWhitespace,
            failurePolicy: .returnPartiallyParsedIfPossible
        )
        guard var attr = try? AttributedString(markdown: raw, options: opts) else {
            var plain = AttributedString(raw)
            plain.font = MalmTheme.sans(size)
            return plain
        }
        for run in attr.runs {
            if let intent = run.inlinePresentationIntent {
                if intent.contains(.code) {
                    attr[run.range].font = MalmTheme.mono(max(11.5, size - 1.5))
                    attr[run.range].foregroundColor = MalmTheme.codeText
                    attr[run.range].backgroundColor = MalmTheme.codeBg
                } else {
                    var font = MalmTheme.sans(size, intent.contains(.stronglyEmphasized) ? .semibold : .regular)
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
                attr[run.range].font = MalmTheme.sans(size)
            }
            if run.link != nil {
                attr[run.range].foregroundColor = MalmTheme.accentText
                attr[run.range].underlineStyle = .single
            }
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
        MarkdownParser.parse(text)
    }

    private var primaryInk: Color {
        muted ? MalmTheme.textThinking : MalmTheme.textBody
    }

    private static var streamingCaret: AttributedString {
        var a = AttributedString(" ▍")
        a.foregroundColor = MalmTheme.accent
        return a
    }

    var body: some View {
        VStack(alignment: .leading, spacing: muted ? 7 : 9) {
            ForEach(Array(blocks.enumerated()), id: \.offset) { idx, block in
                blockView(block, showCaret: streaming && idx == blocks.count - 1)
            }
        }
        .textSelection(.enabled)
    }

    @ViewBuilder
    private func blockView(_ block: MarkdownBlock, showCaret: Bool) -> some View {
        switch block {
        case .heading(let level, let text):
            let size: CGFloat = level == 1 ? (baseFontSize + 4) : (level == 2 ? (baseFontSize + 2) : (baseFontSize + 1))
            Text(MarkdownParser.inlineAttributed(text, size: size))
                .font(MalmTheme.sans(size, .semibold))
                .foregroundStyle(muted ? MalmTheme.textBody : (level >= 3 ? MalmTheme.textBody : MalmTheme.text))
                .padding(.top, 2)

        case .paragraph(let text):
            let attr = MarkdownParser.inlineAttributed(text, size: baseFontSize)
            Text(showCaret ? attr + Self.streamingCaret : attr)
                .foregroundStyle(primaryInk)
                .lineSpacing(muted ? 3.5 : 5)
                .fixedSize(horizontal: false, vertical: true)

        case .code(let language, let code):
            CodeBlockCard(language: language, code: code)

        case .list(let ordered, let start, let items):
            VStack(alignment: .leading, spacing: 4) {
                ForEach(Array(items.enumerated()), id: \.offset) { i, item in
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        if let checked = item.checked {
                            Image(systemName: checked ? "checkmark.square.fill" : "square")
                                .font(.system(size: 12))
                                .foregroundStyle(checked ? MalmTheme.accent : MalmTheme.muted)
                        } else {
                            Text(ordered ? "\(start + i)." : "•")
                                .font(MalmTheme.mono(max(10.5, baseFontSize - 2)))
                                .foregroundStyle(MalmTheme.textMuted)
                                .frame(minWidth: ordered ? 18 : 8, alignment: .trailing)
                        }
                        Text(MarkdownParser.inlineAttributed(item.text, size: baseFontSize))
                            .foregroundStyle(primaryInk)
                            .lineSpacing(muted ? 3.5 : 4.5)
                            .opacity(item.checked == true ? 0.65 : 1)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }

        case .quote(let alert, let text):
            if let alert {
                VStack(alignment: .leading, spacing: 5) {
                    Label(alert.title, systemImage: alert.symbol)
                        .font(MalmTheme.sans(12, .semibold))
                        .foregroundStyle(alert.tint)
                    Text(MarkdownParser.inlineAttributed(text, size: baseFontSize))
                        .foregroundStyle(primaryInk)
                        .lineSpacing(4)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: MalmTheme.radiusRow).fill(alert.tint.opacity(0.08)))
                .overlay(RoundedRectangle(cornerRadius: MalmTheme.radiusRow).strokeBorder(alert.tint.opacity(0.35), lineWidth: 1))
            } else {
                Text(MarkdownParser.inlineAttributed(text, size: baseFontSize))
                    .foregroundStyle(primaryInk)
                    .lineSpacing(4)
                    .fixedSize(horizontal: false, vertical: true)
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
                    Text(SyntaxHighlighter.highlight(code, language: language))
                        .lineSpacing(3)
                        .fixedSize(horizontal: true, vertical: true)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 10)
                }
            }
            .background(MalmTheme.ground)
        }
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
    let alignments: [HorizontalAlignment]
    let rows: [[String]]

    private func colAlign(_ i: Int) -> HorizontalAlignment {
        alignments.indices.contains(i) ? alignments[i] : .leading
    }

    private func frameAlign(_ i: Int) -> Alignment {
        switch colAlign(i) {
        case .center: return .center
        case .trailing: return .trailing
        default: return .leading
        }
    }

    var body: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            Grid(alignment: .leading, horizontalSpacing: 0, verticalSpacing: 0) {
                GridRow {
                    ForEach(Array(header.enumerated()), id: \.offset) { i, h in
                        Text(MarkdownParser.inlineAttributed(h, size: 12))
                            .font(MalmTheme.sans(12, .semibold))
                            .foregroundStyle(MalmTheme.text2)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 6)
                            .frame(minWidth: 60, maxWidth: 260, alignment: frameAlign(i))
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
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .frame(minWidth: 60, maxWidth: 260, alignment: frameAlign(i))
                                .gridColumnAlignment(colAlign(i))
                        }
                    }
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: MalmTheme.radiusChip))
            .overlay(RoundedRectangle(cornerRadius: MalmTheme.radiusChip).strokeBorder(MalmTheme.borderStrong, lineWidth: 1))
        }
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
