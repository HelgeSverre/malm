import SwiftUI

enum MonitorMetric: Int, CaseIterable, Identifiable {
    case decode = 0
    case prefill = 1
    case firstToken = 2
    case draftsAccepted = 3
    case cacheHits = 4

    var id: Int { rawValue }

    var label: String {
        switch self {
        case .decode: "Decode"
        case .prefill: "Prefill"
        case .firstToken: "First token"
        case .draftsAccepted: "Drafts accepted"
        case .cacheHits: "Engram hits"
        }
    }

    var unit: String {
        switch self {
        case .decode, .prefill: "tok/s"
        case .firstToken: "s"
        case .draftsAccepted, .cacheHits: "%"
        }
    }

    var chartTitle: String {
        switch self {
        case .decode: "Decode throughput"
        case .prefill: "Prefill throughput"
        case .firstToken: "Time to first token"
        case .draftsAccepted: "Draft acceptance"
        case .cacheHits: "Engram cache hit rate, since start"
        }
    }

    var defaultMax: Double {
        switch self {
        case .decode, .prefill: 100
        case .firstToken: 6
        case .draftsAccepted: 100
        case .cacheHits: 20
        }
    }

    var decimals: Int {
        switch self {
        case .decode, .prefill, .cacheHits: 1
        case .firstToken: 2
        case .draftsAccepted: 0
        }
    }

    func value(for req: RequestRecord) -> Double? {
        switch self {
        case .decode: req.decodeTokS > 0 ? req.decodeTokS : nil
        case .prefill: req.prefillTokS > 0 ? req.prefillTokS : nil
        case .firstToken: req.ttftSeconds > 0 ? req.ttftSeconds : nil
        case .draftsAccepted: req.acceptPercent
        case .cacheHits: req.cacheHitPercent
        }
    }

    func formatValue(_ val: Double?) -> String {
        guard let val else { return "—" }
        return String(format: "%.\(decimals)f", val)
    }

    func formatAxisTick(_ val: Double) -> String {
        if val == 0 { return "0" }
        if val.truncatingRemainder(dividingBy: 1) == 0 {
            return String(format: "%.0f", val)
        }
        return String(format: "%.1f", val)
    }
}

struct MonitorView: View {
    @Bindable var store: MalmStore
    let isNarrow: Bool

    @State private var selectedMetric: MonitorMetric = .decode
    @State private var rangeLimit: Int = 48
    @State private var selectedRequestID: UInt64? = nil
    @State private var hoveredRequestID: UInt64? = nil
    @State private var filterText: String = ""

    private var latestRequest: RequestRecord? {
        store.requests.last
    }

    private var activeRequest: RequestRecord? {
        if let sel = selectedRequestID, let found = store.requests.first(where: { $0.id == sel }) {
            return found
        }
        return latestRequest
    }

    private var isLatestSelected: Bool {
        guard let active = activeRequest, let latest = latestRequest else { return true }
        return active.id == latest.id
    }

    private var visibleChartRequests: [RequestRecord] {
        Array(store.requests.suffix(rangeLimit))
    }

    private var chartScaleMax: Double {
        let base = selectedMetric.defaultMax
        let peak = visibleChartRequests.compactMap { selectedMetric.value(for: $0) }.max() ?? 0
        guard peak > base else { return base }
        let step: Double = switch selectedMetric {
        case .firstToken:
            peak > 12 ? 4.0 : 2.0
        case .cacheHits:
            20.0
        default:
            if peak > 1000 { 400.0 }
            else if peak > 400 { 200.0 }
            else if peak > 160 { 40.0 }
            else { 20.0 }
        }
        return ceil(peak / step) * step
    }

    private var chartAverage: Double? {
        let vals = visibleChartRequests.compactMap { selectedMetric.value(for: $0) }
        guard !vals.isEmpty else { return nil }
        return vals.reduce(0, +) / Double(vals.count)
    }

    private var filteredRequests: [RequestRecord] {
        let rev = store.requests.reversed()
        let q = filterText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return Array(rev) }
        return rev.filter { req in
            var parts = [
                "#\(req.id)",
                req.timeString,
                String(format: "%.1f", req.decodeTokS),
                req.cachedTableLabel,
            ]
            if let fr = req.finishReason { parts.append(fr) }
            if let d = req.shortDrafterLabel { parts.append(d) }
            if req.hasToolCalls { parts.append("tools") }
            if req.hasVision { parts.append("vision") }
            return parts.joined(separator: " ").lowercased().contains(q)
        }
    }

    var body: some View {
        GeometryReader { geo in
            let chartHeight = min(max(geo.size.height * 0.28, 170), 280)

            HStack(spacing: 0) {
                // Left primary column
                VStack(spacing: 0) {
                    metricsRow
                        .padding(.horizontal, isNarrow ? 15 : 22)

                    chartSection(chartHeight: chartHeight)
                        .padding(.horizontal, isNarrow ? 15 : 22)

                    requestsSection
                        .padding(.horizontal, isNarrow ? 15 : 22)
                        .frame(maxHeight: .infinity)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(MalmTheme.background)

                Rectangle()
                    .fill(MalmTheme.line)
                    .frame(width: 1)

                // Right inspector column
                MonitorRightColumn(
                    store: store,
                    activeRequest: activeRequest,
                    isLatestSelected: isLatestSelected,
                    isNarrow: isNarrow
                )
            }
        }
        .onChange(of: store.requests.last?.id) { oldID, newID in
            if selectedRequestID == nil || selectedRequestID == oldID {
                selectedRequestID = newID
            }
        }
    }

    // MARK: - Top 5 Metrics Strip

    private var metricsRow: some View {
        HStack(spacing: 0) {
            ForEach(MonitorMetric.allCases) { metric in
                let isSelected = metric == selectedMetric
                let valStr: String = {
                    if let req = activeRequest {
                        return metric.formatValue(metric.value(for: req))
                    }
                    if metric == .cacheHits, let s = store.stats, store.engineMode.isUp, s.totalRequests > 0 {
                        return metric.formatValue(s.engramHitRate * 100.0)
                    }
                    return "—"
                }()

                // Informative sub-labels without repetitive "Last request"
                let subText: String? = {
                    if metric == .cacheHits {
                        return "Since start"
                    }
                    guard let req = activeRequest else {
                        return "No requests"
                    }
                    if metric == .draftsAccepted, req.acceptPercent != nil, req.tokensPerStep > 0 {
                        if let d = req.shortDrafterLabel {
                            return String(format: "%.1f× / step · %@", req.tokensPerStep, d)
                        }
                        return String(format: "%.1f× / step", req.tokensPerStep)
                    }
                    return isLatestSelected ? nil : "Request #\(req.id)"
                }()

                MetricCardButton(
                    label: metric.label,
                    value: valStr,
                    unit: metric.unit,
                    sublabel: subText,
                    isActive: isSelected,
                    isFirst: metric == .decode,
                    isNarrow: isNarrow
                ) {
                    selectedMetric = metric
                }
            }
        }
        .padding(.top, 16)
        .padding(.bottom, 14)
        .overlay(alignment: .bottom) {
            Rectangle().fill(MalmTheme.line).frame(height: 1)
        }
    }

    // MARK: - Dotted Molten Bar Chart Section

    private func chartSection(chartHeight: CGFloat) -> some View {
        let maxV = chartScaleMax
        let visible = visibleChartRequests
        let displayCount = min(visible.count, rangeLimit)
        let startSlot = max(0, rangeLimit - displayCount)

        let entries: [MainDotBarChart.Entry] = visible.map { req in
            let v = selectedMetric.value(for: req)
            let tooltip: String
            if let v {
                tooltip = "#\(req.id)  ·  \(selectedMetric.formatValue(v)) \(selectedMetric.unit)"
            } else {
                tooltip = "#\(req.id)  ·  —"
            }
            return MainDotBarChart.Entry(
                id: req.id,
                value: v,
                formattedTooltip: tooltip
            )
        }

        // Compute selected slot index for X-axis collision suppression
        let selectedSlot: Int? = {
            guard let selID = activeRequest?.id,
                  let idx = visible.firstIndex(where: { $0.id == selID })
            else { return nil }
            return startSlot + idx
        }()

        return VStack(alignment: .leading, spacing: 0) {
            // Chart header
            HStack(spacing: 10) {
                Text(selectedMetric.chartTitle)
                    .font(MalmTheme.sans(12, .semibold))
                    .tracking(-0.1)
                    .foregroundStyle(MalmTheme.text)

                Spacer()

                HStack(spacing: 6) {
                    DashedLegendLine()
                        .frame(width: 15, height: 1)
                    Text(chartAverage.map { "avg \(selectedMetric.formatValue($0)) \(selectedMetric.unit)" } ?? "no data")
                        .font(MalmTheme.mono(10.5))
                        .monospacedDigit()
                        .foregroundStyle(MalmTheme.textMuted)
                }

                // 24 / 48 / 96 segmented range control
                HStack(spacing: 2) {
                    ForEach([24, 48, 96], id: \.self) { count in
                        let active = rangeLimit == count
                        Button {
                            rangeLimit = count
                            hoveredRequestID = nil
                        } label: {
                            Text("\(count)")
                                .font(MalmTheme.sans(10.5, active ? .medium : .regular))
                                .monospacedDigit()
                                .foregroundStyle(active ? MalmTheme.textBright : MalmTheme.textMuted)
                                .padding(.horizontal, 9)
                                .padding(.vertical, 4)
                                .background(
                                    RoundedRectangle(cornerRadius: 3, style: .continuous)
                                        .fill(active ? MalmTheme.segmentActive : Color.clear)
                                )
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .focusEffectDisabled()
                        .pointingHandCursor()
                    }
                }
                .padding(2)
                .background(
                    RoundedRectangle(cornerRadius: 5, style: .continuous)
                        .fill(MalmTheme.segmentTrack)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 5, style: .continuous)
                        .strokeBorder(MalmTheme.line, lineWidth: 1)
                )
            }

            // Plot area: Y axis ticks centered on gridlines + Canvas
            HStack(alignment: .top, spacing: 8) {
                YAxisColumn(
                    ticks: [
                        selectedMetric.formatAxisTick(maxV),
                        selectedMetric.formatAxisTick(maxV * 0.75),
                        selectedMetric.formatAxisTick(maxV * 0.5),
                        selectedMetric.formatAxisTick(maxV * 0.25),
                        "0",
                    ],
                    height: chartHeight
                )

                MainDotBarChart(
                    entries: entries,
                    slotCount: rangeLimit,
                    maxValue: maxV,
                    averageValue: chartAverage,
                    selectedID: activeRequest?.id,
                    hoveredID: $hoveredRequestID
                ) { pickedID in
                    selectedRequestID = pickedID
                }
                .frame(height: chartHeight)
            }
            .padding(.top, 16)

            // Right-aligned X-axis ticks with ±2-slot collision suppression around selected tick
            HStack(spacing: 0) {
                let tickStep = max(1, rangeLimit / 8)
                let minSep = rangeLimit >= 96 ? 3 : 2
                ForEach(0..<rangeLimit, id: \.self) { slot in
                    if slot >= startSlot, (slot - startSlot) < displayCount {
                        let idx = slot - startSlot
                        let req = visible[idx]
                        let isSel = req.id == activeRequest?.id
                        let isStep = (req.id % UInt64(tickStep) == 0) || idx == 0
                        let nearSelected = selectedSlot.map { !isSel && abs(slot - $0) <= minSep } ?? false
                        let showTick = isSel || (isStep && !nearSelected)

                        Text(showTick ? "\(req.id)" : "")
                            .font(MalmTheme.mono(10))
                            .foregroundStyle(isSel ? MalmTheme.selectedTickText : MalmTheme.textAxis)
                            .lineLimit(1)
                            .fixedSize(horizontal: true, vertical: false)
                            .frame(maxWidth: .infinity)
                    } else {
                        Color.clear.frame(maxWidth: .infinity)
                    }
                }
            }
            .padding(.leading, 44)
            .padding(.top, 9)
            .frame(height: 18)
        }
        .padding(.top, 16)
        .padding(.bottom, 12)
        .overlay(alignment: .bottom) {
            Rectangle().fill(MalmTheme.line).frame(height: 1)
        }
    }

    // MARK: - Requests Table Section

    private var requestsSection: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Text("Requests")
                        .font(MalmTheme.sans(12, .semibold))
                        .tracking(-0.1)
                        .foregroundStyle(MalmTheme.text)
                    Text("\(store.requests.count)")
                        .font(MalmTheme.mono(10.5))
                        .monospacedDigit()
                        .foregroundStyle(MalmTheme.textFaint)
                }

                Spacer()

                HStack(spacing: 6) {
                    MalmIcon(kind: .search, size: 12)
                        .foregroundStyle(MalmTheme.textFaint)
                    TextField("Filter requests", text: $filterText)
                        .textFieldStyle(.plain)
                        .font(MalmTheme.sans(11))
                        .foregroundStyle(MalmTheme.textControl)
                        .frame(width: 112)
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
                .background(
                    RoundedRectangle(cornerRadius: 5, style: .continuous)
                        .fill(MalmTheme.chrome)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 5, style: .continuous)
                        .strokeBorder(MalmTheme.searchBorder, lineWidth: 1)
                )
            }
            .padding(.top, 14)
            .padding(.bottom, 10)

            RequestTableHeaderRow(isNarrow: isNarrow)

            if filteredRequests.isEmpty {
                VStack {
                    Text(store.requests.isEmpty
                         ? "No requests yet. Send one from Chat or to the API."
                         : "No matching requests")
                        .font(MalmTheme.sans(12))
                        .foregroundStyle(MalmTheme.textMuted)
                        .padding(.vertical, 28)
                    Spacer(minLength: 0)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ScrollView {
                    LazyVStack(spacing: 0) {
                        ForEach(filteredRequests) { req in
                            RequestTableRow(
                                request: req,
                                isSelected: req.id == activeRequest?.id,
                                isNarrow: isNarrow
                            ) {
                                selectedRequestID = req.id
                                hoveredRequestID = nil
                            }
                        }
                    }
                    .padding(.bottom, 10)
                }
            }
        }
    }
}

// MARK: - Y-Axis Aligned Directly on Gridlines

private struct YAxisColumn: View {
    let ticks: [String] // 5 ticks from top (0%) to bottom (100%)
    let height: CGFloat

    var body: some View {
        ZStack(alignment: .topTrailing) {
            Color.clear
            ForEach(Array(ticks.enumerated()), id: \.offset) { idx, label in
                let frac = CGFloat(idx) / CGFloat(max(ticks.count - 1, 1))
                Text(label)
                    .font(MalmTheme.mono(10))
                    .foregroundStyle(MalmTheme.textAxis)
                    .lineLimit(1)
                    .frame(width: 36, alignment: .trailing)
                    .position(x: 18, y: frac * height)
            }
        }
        .frame(width: 36, height: height)
    }
}

// MARK: - Monitor Subcomponents

private struct MetricCardButton: View {
    let label: String
    let value: String
    let unit: String
    let sublabel: String?
    let isActive: Bool
    let isFirst: Bool
    let isNarrow: Bool
    let action: () -> Void

    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 0) {
                HStack(spacing: 6) {
                    if isActive {
                        Circle()
                            .fill(MalmTheme.accent)
                            .frame(width: 5, height: 5)
                    }
                    Text(label)
                        .font(MalmTheme.sans(isNarrow ? 10.5 : 11))
                        .foregroundStyle(isActive ? MalmTheme.accent : (hovering ? Color.white : MalmTheme.textLabel))
                        .lineLimit(1)
                }

                HStack(alignment: .firstTextBaseline, spacing: 4) {
                    Text(value)
                        .font(.system(size: isNarrow ? 21 : 25, weight: .semibold))
                        .tracking(-1)
                        .monospacedDigit()
                        .foregroundStyle(MalmTheme.textBright)
                        .lineLimit(1)
                    Text(unit)
                        .font(MalmTheme.mono(isNarrow ? 10 : 11))
                        .foregroundStyle(MalmTheme.textMuted)
                }
                .padding(.top, 5)

                Text(sublabel ?? " ")
                    .font(MalmTheme.mono(10))
                    .foregroundStyle(sublabel != nil ? MalmTheme.textFaint : .clear)
                    .lineLimit(1)
                    .padding(.top, 4)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.leading, isFirst ? 0 : (isNarrow ? 10 : 15))
            .padding(.trailing, isNarrow ? 4 : 10)
            .padding(.vertical, 4)
            .background(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .fill(hovering ? Color.white.opacity(0.03) : Color.clear)
                    .padding(.leading, isFirst ? -4 : 4)
            )
            .overlay(alignment: .leading) {
                if !isFirst {
                    Rectangle().fill(MalmTheme.metricDivider).frame(width: 1)
                }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .pointingHandCursor()
        .onHover { hovering = $0 }
    }
}

private struct DashedLegendLine: View {
    var body: some View {
        Canvas { ctx, size in
            var p = Path()
            p.move(to: CGPoint(x: 0, y: size.height / 2))
            p.addLine(to: CGPoint(x: size.width, y: size.height / 2))
            ctx.stroke(p, with: .color(MalmTheme.chartAvgLine), style: StrokeStyle(lineWidth: 1, dash: [3, 2]))
        }
    }
}

private struct RequestTableHeaderRow: View {
    let isNarrow: Bool

    var body: some View {
        let hp: CGFloat = isNarrow ? 4 : 8
        HStack(spacing: isNarrow ? 4 : 6) {
            Text("ID").frame(width: isNarrow ? 40 : 48, alignment: .leading)
            Text("Time").frame(width: isNarrow ? 58 : 66, alignment: .leading)
            Text("Prompt").frame(maxWidth: .infinity, alignment: .trailing)
            Text("Cached").frame(width: isNarrow ? 66 : 80, alignment: .trailing)
            Text("Output").frame(maxWidth: .infinity, alignment: .trailing)
            Text(isNarrow ? "First tok" : "First token").frame(maxWidth: .infinity, alignment: .trailing)
            Text("Prefill").frame(maxWidth: .infinity, alignment: .trailing)
            Text("Decode").frame(maxWidth: .infinity, alignment: .trailing)
            Text("Accepted").frame(width: isNarrow ? 56 : 70, alignment: .trailing)
            Text("Tags").frame(width: isNarrow ? 82 : 122, alignment: .trailing)
        }
        .font(MalmTheme.sans(10.5))
        .foregroundStyle(MalmTheme.textKicker)
        .padding(.horizontal, hp)
        .padding(.vertical, 8)
        .overlay(alignment: .bottom) {
            Rectangle().fill(MalmTheme.tableHeaderLine).frame(height: 1)
        }
    }
}

private struct RequestTableRow: View {
    let request: RequestRecord
    let isSelected: Bool
    let isNarrow: Bool
    let action: () -> Void

    @State private var hovering = false

    private enum TagStyle {
        case amber
        case cancelled
        case neutral
        case vision
        case subtle
    }

    private var tags: [(String, TagStyle)] {
        var list: [(String, TagStyle)] = []
        if request.isTruncated {
            list.append(("length", .amber))
        } else if request.isCancelled {
            list.append(("cancelled", .cancelled))
        }
        if request.hasToolCalls {
            list.append(("tools", .neutral))
        }
        if request.hasVision {
            list.append(("vision", .vision))
        }
        if let d = request.shortDrafterLabel {
            list.append((d, .subtle))
        }
        let maxCount = isNarrow ? 2 : 3
        return Array(list.prefix(maxCount))
    }

    var body: some View {
        let hp: CGFloat = isNarrow ? 4 : 8
        let baseColor = isSelected ? MalmTheme.selectedRowText : MalmTheme.textTable
        let idColor = isSelected ? MalmTheme.accent : MalmTheme.textKicker
        let decodeColor = isSelected ? MalmTheme.selectedRowDecode : baseColor
        let prefillStr = request.prefillTokS > 0 ? String(format: "%.1f", request.prefillTokS) : "—"
        let decodeStr = request.decodeTokS > 0 ? String(format: "%.1f", request.decodeTokS) : "—"
        let acceptStr = request.acceptPercent.map { String(format: "%.0f%%", $0) } ?? "—"
        let cachedColor: Color = {
            if request.cachedTokens > 0 {
                return isSelected ? MalmTheme.selectedRowText : MalmTheme.accentSoft
            }
            return MalmTheme.textFaint
        }()

        Button(action: action) {
            HStack(spacing: isNarrow ? 4 : 6) {
                Text("#\(request.id)")
                    .foregroundStyle(idColor)
                    .frame(width: isNarrow ? 40 : 48, alignment: .leading)

                Text(request.timeString)
                    .foregroundStyle(baseColor)
                    .frame(width: isNarrow ? 58 : 66, alignment: .leading)

                Text(isNarrow && request.promptTokens >= 10_000
                     ? MalmTheme.formatCompactTokens(request.promptTokens)
                     : "\(request.promptTokens)")
                    .foregroundStyle(baseColor)
                    .frame(maxWidth: .infinity, alignment: .trailing)

                Text(request.cachedTableLabel)
                    .foregroundStyle(cachedColor)
                    .lineLimit(1)
                    .frame(width: isNarrow ? 66 : 80, alignment: .trailing)

                Text("\(request.outputTokens)")
                    .foregroundStyle(baseColor)
                    .frame(maxWidth: .infinity, alignment: .trailing)

                Text(String(format: "%.2f s", request.ttftSeconds))
                    .foregroundStyle(baseColor)
                    .frame(maxWidth: .infinity, alignment: .trailing)

                Text(prefillStr)
                    .foregroundStyle(baseColor)
                    .frame(maxWidth: .infinity, alignment: .trailing)

                Text(decodeStr)
                    .foregroundStyle(request.decodeTokS > 0 ? decodeColor : MalmTheme.textFaint)
                    .frame(maxWidth: .infinity, alignment: .trailing)

                Text(acceptStr)
                    .foregroundStyle(request.acceptPercent != nil ? baseColor : MalmTheme.textFaint)
                    .frame(width: isNarrow ? 56 : 70, alignment: .trailing)

                HStack(spacing: 4) {
                    if tags.isEmpty {
                        Text("—")
                            .foregroundStyle(MalmTheme.textFaint)
                    } else {
                        ForEach(Array(tags.enumerated()), id: \.offset) { _, tag in
                            RequestTagPill(text: tag.0, style: tag.1)
                        }
                    }
                }
                .frame(width: isNarrow ? 82 : 122, alignment: .trailing)
            }
            .font(MalmTheme.mono(11))
            .monospacedDigit()
            .padding(.horizontal, hp)
            .padding(.vertical, 8)
            .background(isSelected ? MalmTheme.selectedRowBg : (hovering ? MalmTheme.rowHoverBg : Color.clear))
            .overlay(alignment: .bottom) {
                Rectangle()
                    .fill(isSelected ? MalmTheme.selectedRowBorder : MalmTheme.tableRowLine)
                    .frame(height: 1)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .pointingHandCursor()
        .onHover { hovering = $0 }
    }

    private struct RequestTagPill: View {
        let text: String
        let style: TagStyle

        private var fg: Color {
            switch style {
            case .amber: MalmTheme.accentText
            case .cancelled: MalmTheme.failedText
            case .neutral: MalmTheme.textControl
            case .vision: MalmTheme.codeText
            case .subtle: MalmTheme.textMuted
            }
        }

        private var bg: Color {
            switch style {
            case .amber: MalmTheme.amberBadgeBg
            case .cancelled: MalmTheme.cancelledBadgeBg
            case .neutral: MalmTheme.control
            case .vision: MalmTheme.attachmentBg
            case .subtle: MalmTheme.controlSubtle
            }
        }

        private var border: Color {
            switch style {
            case .amber: MalmTheme.amberBadgeBorder
            case .cancelled: MalmTheme.cancelledBadgeBorder
            case .neutral: MalmTheme.controlBorder
            case .vision: MalmTheme.attachmentBorder
            case .subtle: MalmTheme.line
            }
        }

        var body: some View {
            Text(text)
                .font(MalmTheme.mono(9.5, style == .amber ? .medium : .regular))
                .foregroundStyle(fg)
                .lineLimit(1)
                .padding(.horizontal, 5)
                .padding(.vertical, 1.5)
                .background(
                    RoundedRectangle(cornerRadius: 3.5, style: .continuous)
                        .fill(bg)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 3.5, style: .continuous)
                        .strokeBorder(border, lineWidth: 1)
                )
        }
    }
}

// MARK: - Monitor Right Column (245 pt / 215 pt narrow)

private struct MonitorRightColumn: View {
    @Bindable var store: MalmStore
    let activeRequest: RequestRecord?
    let isLatestSelected: Bool
    let isNarrow: Bool

    @State private var showClearCacheMenu = false
    @State private var hoveringClear = false

    var body: some View {
        let pad: CGFloat = isNarrow ? 13 : 18
        let colW: CGFloat = isNarrow ? 228 : 264

        ScrollView {
            VStack(alignment: .leading, spacing: 0) {
                requestBreakdownBlock
                sectionDivider
                resourcesBlock
                sectionDivider
                engineBlock
                sectionDivider
                sessionBlock
            }
            .padding(.horizontal, pad)
        }
        .frame(width: colW)
        .background(MalmTheme.column)
    }

    private var sectionDivider: some View {
        Rectangle().fill(MalmTheme.line).frame(height: 1)
    }

    private var requestBreakdownBlock: some View {
        let req = activeRequest
        let total = req?.totalSeconds ?? 0
        let readFrac = (req != nil && total > 0) ? (req!.ttftSeconds / total) : 0
        let writeFrac = (req != nil && total > 0) ? (req!.writeSeconds / total) : 0

        return VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(req.map { "REQUEST #\($0.id)" } ?? "REQUEST")
                    .font(MalmTheme.sans(10, .semibold))
                    .tracking(1)
                    .foregroundStyle(MalmTheme.textKicker)
                Spacer()
                Text(req == nil ? "NONE YET" : (isLatestSelected ? "LATEST" : "SELECTED"))
                    .font(MalmTheme.sans(10, .semibold))
                    .tracking(1)
                    .foregroundStyle(MalmTheme.accent)
            }
            .padding(.bottom, 12)

            HStack(alignment: .firstTextBaseline, spacing: 5) {
                Text(req.map { String(format: "%.2f", $0.totalSeconds) } ?? "–")
                    .font(.system(size: isNarrow ? 25 : 27, weight: .semibold))
                    .tracking(-1)
                    .monospacedDigit()
                    .foregroundStyle(MalmTheme.text)
                Text("s total")
                    .font(MalmTheme.mono(11))
                    .foregroundStyle(MalmTheme.textMuted)
            }

            DualPhaseBar(readFraction: readFrac, writeFraction: writeFrac, height: 5)
                .padding(.vertical, 11)

            VStack(spacing: 10) {
                HStack {
                    HStack(spacing: 6) {
                        RoundedRectangle(cornerRadius: 1)
                            .fill(MalmTheme.promptBarRed)
                            .frame(width: 6, height: 6)
                        Text("Reading prompt")
                            .font(MalmTheme.sans(11.5))
                            .foregroundStyle(MalmTheme.textPairLabel)
                    }
                    Spacer()
                    Text(req.map { String(format: "%.2f s", $0.ttftSeconds) } ?? "—")
                        .font(MalmTheme.mono(11))
                        .monospacedDigit()
                        .foregroundStyle(MalmTheme.textPairValue)
                }

                HStack {
                    HStack(spacing: 6) {
                        RoundedRectangle(cornerRadius: 1)
                            .fill(MalmTheme.replyBarOrange)
                            .frame(width: 6, height: 6)
                        Text("Writing reply")
                            .font(MalmTheme.sans(11.5))
                            .foregroundStyle(MalmTheme.textPairLabel)
                    }
                    Spacer()
                    Text(req.map { $0.decodeTokS > 0 ? String(format: "%.2f s", $0.writeSeconds) : "—" } ?? "—")
                        .font(MalmTheme.mono(11))
                        .monospacedDigit()
                        .foregroundStyle(MalmTheme.textPairValue)
                }
            }

            if let req {
                Rectangle()
                    .fill(MalmTheme.tableRowLine)
                    .frame(height: 1)
                    .padding(.vertical, 11)

                VStack(spacing: 8) {
                    let promptVal: String = {
                        let base = MalmTheme.formatInt(req.promptTokens)
                        if req.cachedTokens > 0 {
                            let src = req.cacheSourceShort ?? "RAM"
                            return "\(base) · \(MalmTheme.formatCompactTokens(req.cachedTokens)) \(src)"
                        }
                        if req.cacheSource == "cold" {
                            return "\(base) · Cold"
                        }
                        return base
                    }()
                    RightPairRow(label: "Prompt", value: promptVal, compactScale: true)

                    let outputVal: String = {
                        let base = MalmTheme.formatInt(req.outputTokens)
                        if req.thinkingTokens > 0 {
                            if isNarrow {
                                return "\(base) · \(MalmTheme.formatInt(req.thinkingTokens))t / \(MalmTheme.formatInt(req.replyTokens))r"
                            }
                            return "\(base) · \(MalmTheme.formatInt(req.thinkingTokens)) think / \(MalmTheme.formatInt(req.replyTokens)) reply"
                        }
                        return base
                    }()
                    RightPairRow(label: "Output", value: outputVal, compactScale: true)

                    if req.tokensPerStep > 0 || req.shortDrafterLabel != nil {
                        let speedVal: String = {
                            if req.tokensPerStep > 0, let d = req.shortDrafterLabel {
                                return String(format: "%.1f× / step · %@", req.tokensPerStep, d)
                            }
                            if req.tokensPerStep > 0 {
                                return String(format: "%.1f× / step", req.tokensPerStep)
                            }
                            return req.shortDrafterLabel ?? "—"
                        }()
                        RightPairRow(label: "Speed", value: speedVal, compactScale: true)
                    }

                    if let fr = req.finishReason, !fr.isEmpty {
                        let finishDisplay: (String, Color) = {
                            switch fr {
                            case "length":
                                let suffix = req.requestedMaxTokens > 0
                                    ? " (max \(MalmTheme.formatInt(req.requestedMaxTokens)))"
                                    : ""
                                return ("length\(suffix)", MalmTheme.accentText)
                            case "tool_calls":
                                let suffix = req.toolCallCount > 0 ? " (\(req.toolCallCount))" : ""
                                return ("tool_calls\(suffix)", MalmTheme.textPairValue)
                            case "cancelled":
                                return ("cancelled", MalmTheme.failedText)
                            default:
                                return (fr, MalmTheme.textPairValue)
                            }
                        }()
                        RightPairRow(
                            label: "Finish",
                            value: finishDisplay.0,
                            valueColor: finishDisplay.1,
                            compactScale: true
                        )
                    }

                    if req.imageCount > 0 {
                        let visVal = String(
                            format: "%.2f s · %d img",
                            req.visionMs / 1000.0,
                            req.imageCount
                        )
                        RightPairRow(label: "Vision", value: visVal, compactScale: true)
                    }
                }
            }
        }
        .padding(.vertical, 16)
    }

    private var resourcesBlock: some View {
        let ctxUsed = activeRequest?.contextTokens ?? 0
        let ctxFrac = Double(ctxUsed) / Double(store.contextLimit)

        let wsGiB = Double(store.workingSetMib) / 1024.0
        let isUp = store.engineMode.isUp
        let allocMib = store.allocatedMib

        let memLabel: String = {
            if !isUp {
                return String(format: "0 / %.1f GiB", wsGiB)
            }
            if let a = allocMib {
                return String(format: "%.1f / %.1f GiB", Double(a) / 1024.0, wsGiB)
            }
            return String(format: "– / %.1f GiB", wsGiB)
        }()

        let memFrac: Double = {
            guard isUp, let a = allocMib, store.workingSetMib > 0 else { return 0 }
            return Double(a) / Double(store.workingSetMib)
        }()

        let isResident = store.stats?.resident ?? true

        let memNote: String = {
            if !isUp {
                return "Model unloaded"
            }
            if !isResident {
                return "Idle · unpinned (freed for macOS)"
            }
            if let a = allocMib {
                let freeGiB = max(0, wsGiB - Double(a) / 1024.0)
                return String(format: "%.1f GiB available", freeGiB)
            }
            return "–"
        }()

        let ramMib = isUp ? (store.stats?.prefixRamMib ?? 0) : 0
        let ramMax = store.stats?.prefixRamMaxMib ?? 1024
        let ramSlots = isUp ? (store.stats?.prefixRamSlots ?? 0) : 0
        let ramMaxSlots = store.stats?.prefixRamMaxSlots ?? 6
        let ramFrac: Double = (isUp && ramMax > 0) ? (ramMib / Double(ramMax)) : 0
        let hasPrefixTelemetry = store.stats?.prefixRamMaxMib != nil || store.stats?.prefixDiskMaxMib != nil

        let diskMib = isUp ? (store.stats?.prefixDiskMib ?? 0) : 0
        let diskMax = store.stats?.prefixDiskMaxMib ?? 4096
        let diskEntries = isUp ? (store.stats?.prefixDiskEntries ?? 0) : 0
        let diskHits = isUp ? (store.stats?.prefixDiskHits ?? 0) : 0
        let diskFrac: Double = (isUp && diskMax > 0) ? (diskMib / Double(diskMax)) : 0

        return VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text("RESOURCES")
                    .font(MalmTheme.sans(10, .semibold))
                    .tracking(1)
                    .foregroundStyle(MalmTheme.textKicker)
                Spacer()
                if isUp {
                    Button {
                        showClearCacheMenu.toggle()
                    } label: {
                        Text(store.isClearingCache ? "Clearing…" : "Clear")
                            .font(MalmTheme.sans(10.5, .medium))
                            .foregroundStyle(hoveringClear ? MalmTheme.text : MalmTheme.textMuted)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2.5)
                            .background(
                                RoundedRectangle(cornerRadius: 4, style: .continuous)
                                    .fill(hoveringClear ? MalmTheme.controlHover : MalmTheme.controlSubtle)
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 4, style: .continuous)
                                    .strokeBorder(MalmTheme.controlBorder, lineWidth: 1)
                            )
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .focusEffectDisabled()
                    .disabled(store.isClearingCache)
                    .pointingHandCursor(!store.isClearingCache)
                    .onHover { hoveringClear = $0 }
                    .help("Clear prefix KV cache")
                    .popover(isPresented: $showClearCacheMenu, arrowEdge: .bottom) {
                        ClearCachePopover(
                            diskAvailable: diskMax > 0,
                            onClearRAM: {
                                showClearCacheMenu = false
                                store.clearPrefixCache(includeDisk: false)
                            },
                            onClearAll: {
                                showClearCacheMenu = false
                                store.clearPrefixCache(includeDisk: true)
                            }
                        )
                        .preferredColorScheme(.dark)
                    }
                }
            }
            .padding(.bottom, 12)

            RightPairRow(
                label: "Context",
                value: "\(MalmTheme.formatInt(ctxUsed)) / \(MalmTheme.formatInt(store.contextLimit))",
                compactScale: true
            )

            MeterBar(fraction: ctxFrac, height: 5)
                .padding(.top, 10)

            RightPairRow(label: "Metal memory", value: memLabel, compactScale: true)
                .padding(.top, 16)

            MeterBar(fraction: memFrac, height: 5, gradient: true)
                .padding(.top, 10)
                .padding(.bottom, 8)

            Text(memNote)
                .font(MalmTheme.sans(10.5))
                .monospacedDigit()
                .foregroundStyle(MalmTheme.textFaint)

            if hasPrefixTelemetry || !isUp {
                let ramVal = isUp
                    ? "\(MalmTheme.formatMiBNumber(ramMib)) / \(MalmTheme.formatUInt64(ramMax)) MiB"
                    : "0 / \(MalmTheme.formatUInt64(ramMax)) MiB"
                RightPairRow(label: "Prefix RAM", value: ramVal, compactScale: true)
                    .padding(.top, 15)

                MeterBar(fraction: ramFrac, height: 4)
                    .padding(.top, 7)
                    .padding(.bottom, 5)

                Text("\(ramSlots)/\(ramMaxSlots) slots")
                    .font(MalmTheme.mono(10))
                    .monospacedDigit()
                    .foregroundStyle(MalmTheme.textFaint)

                let diskVal: String = {
                    if diskMax == 0 { return "Off" }
                    let used = isUp ? MalmTheme.formatMiBNumber(diskMib) : "0"
                    return "\(used) / \(MalmTheme.formatUInt64(diskMax)) MiB"
                }()
                RightPairRow(
                    label: "Prefix NVMe",
                    value: diskVal,
                    valueColor: diskMax == 0 ? MalmTheme.textFaint : MalmTheme.textPairValue,
                    compactScale: true
                )
                .padding(.top, 13)

                MeterBar(fraction: diskFrac, height: 4)
                    .padding(.top, 7)
                    .padding(.bottom, 5)

                let diskNote: String = {
                    if diskMax == 0 { return "Disk cache disabled" }
                    if diskHits > 0 {
                        return "\(diskEntries) saved · \(diskHits) \(diskHits == 1 ? "hit" : "hits")"
                    }
                    return "\(diskEntries) saved"
                }()
                Text(diskNote)
                    .font(MalmTheme.mono(10))
                    .monospacedDigit()
                    .foregroundStyle(MalmTheme.textFaint)
            }
        }
        .padding(.vertical, 16)
    }

    private var engineBlock: some View {
        let isUp = store.engineMode.isUp
        let visionText: String = isUp ? (store.isVisionReady ? "Ready" : "Unavailable") : "—"
        let visionColor: Color = isUp ? (store.isVisionReady ? MalmTheme.ready : MalmTheme.textFaint) : MalmTheme.textFaint

        return VStack(alignment: .leading, spacing: 9) {
            Text("ENGINE")
                .font(MalmTheme.sans(10, .semibold))
                .tracking(1)
                .foregroundStyle(MalmTheme.textKicker)
                .padding(.bottom, 3)

            RightPairRow(label: "Model", value: store.modelName)
            RightPairRow(label: "Backend", value: store.stats?.backend ?? "qwen4-metal3")
            RightPairRow(label: "GPU", value: store.gpuName)
            RightPairRow(label: "Drafter", value: store.drafterLabel)
            RightPairRow(label: "KV cache", value: store.kvQuantLabel)
            if let cacheMib = store.engramCacheMib {
                RightPairRow(label: "Engram cache", value: "\(cacheMib) MiB")
            }
            RightPairRow(label: "Vision", value: visionText, valueColor: visionColor)
            RightPairRow(label: "Version", value: store.engineVersion)
        }
        .padding(.vertical, 16)
    }

    private var sessionBlock: some View {
        let isUp = store.engineMode.isUp
        let reqCount = isUp ? store.stats.map { MalmTheme.formatUInt64($0.totalRequests) } ?? "0" : "–"
        let tokWritten = isUp ? store.stats.map { MalmTheme.formatUInt64($0.totalTokens) } ?? "0" : "–"
        let tokSavedNum = isUp ? (store.stats?.prefixTokensSaved ?? 0) : 0
        let tokSaved = isUp ? MalmTheme.formatUInt64(tokSavedNum) : "–"
        let toolJumpsNum = isUp ? (store.stats?.toolJumpAccepted ?? 0) : 0
        let toolJumps = isUp ? MalmTheme.formatUInt64(toolJumpsNum) : "–"
        let samCopiesNum = isUp ? (store.stats?.samHits ?? 0) : 0
        let samCopies = isUp ? MalmTheme.formatUInt64(samCopiesNum) : "–"
        let uptimeStr = store.uptimeSeconds.map { MalmTheme.formatUptime($0) } ?? "–"

        return VStack(alignment: .leading, spacing: 9) {
            Text("SESSION")
                .font(MalmTheme.sans(10, .semibold))
                .tracking(1)
                .foregroundStyle(MalmTheme.textKicker)
                .padding(.bottom, 3)

            RightPairRow(label: "Requests", value: reqCount)
            RightPairRow(label: "Tokens written", value: tokWritten)
            RightPairRow(
                label: "Tokens saved",
                value: tokSaved,
                valueColor: tokSavedNum > 0 ? MalmTheme.textPairValue : MalmTheme.textFaint
            )
            RightPairRow(
                label: "Tool jumps",
                value: toolJumps,
                valueColor: toolJumpsNum > 0 ? MalmTheme.textPairValue : MalmTheme.textFaint
            )
            RightPairRow(
                label: "SAM copies",
                value: samCopies,
                valueColor: samCopiesNum > 0 ? MalmTheme.textPairValue : MalmTheme.textFaint
            )
            RightPairRow(label: "Uptime", value: uptimeStr)
        }
        .padding(.vertical, 16)
    }
}

private struct ClearCachePopover: View {
    let diskAvailable: Bool
    let onClearRAM: () -> Void
    let onClearAll: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("CLEAR PREFIX CACHE")
                .font(MalmTheme.sans(9.5, .semibold))
                .tracking(0.9)
                .foregroundStyle(MalmTheme.textKicker)
                .padding(.horizontal, 9)
                .padding(.top, 6)
                .padding(.bottom, 4)

            ClearCacheOptionRow(
                title: "Clear RAM cache",
                subtitle: "Frees RAM slots & active KV",
                tint: MalmTheme.text,
                disabled: false,
                action: onClearRAM
            )

            ClearCacheOptionRow(
                title: "Clear RAM + NVMe",
                subtitle: diskAvailable ? "Also deletes saved disk entries" : "Disk cache disabled",
                tint: MalmTheme.accentMenuPower,
                disabled: !diskAvailable,
                action: onClearAll
            )
        }
        .padding(5)
        .frame(width: 204)
        .background(MalmTheme.menu)
    }
}

private struct ClearCacheOptionRow: View {
    let title: String
    let subtitle: String
    let tint: Color
    let disabled: Bool
    let action: () -> Void

    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(MalmTheme.sans(11.5, .medium))
                    .foregroundStyle(tint)
                Text(subtitle)
                    .font(MalmTheme.sans(10))
                    .foregroundStyle(MalmTheme.textMuted)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 9)
            .padding(.vertical, 7)
            .background(
                RoundedRectangle(cornerRadius: 4, style: .continuous)
                    .fill(hovering && !disabled ? Color.white.opacity(0.06) : Color.clear)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .disabled(disabled)
        .opacity(disabled ? 0.45 : 1)
        .pointingHandCursor(!disabled)
        .onHover { hovering = $0 }
    }
}

struct RightPairRow: View {
    let label: String
    let value: String
    var valueColor: Color = MalmTheme.textPairValue
    var compactScale: Bool = false

    var body: some View {
        HStack(spacing: 6) {
            Text(label)
                .font(MalmTheme.sans(11.5))
                .foregroundStyle(MalmTheme.textPairLabel)
                .lineLimit(1)
            Spacer(minLength: 6)
            Text(value)
                .font(MalmTheme.mono(compactScale ? 10.5 : 11))
                .monospacedDigit()
                .foregroundStyle(valueColor)
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
                .layoutPriority(1)
        }
    }
}
