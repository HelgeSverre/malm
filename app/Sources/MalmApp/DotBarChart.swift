import SwiftUI

/// Single-pass SwiftUI `Canvas` bar chart with the shared molten-ember vertical gradient
/// (0% to 78% of chart height) and fine dotted square mask per `docs/design/README.md`.
/// Bars are right-aligned so the newest request always anchors on the right edge.
struct MainDotBarChart: View {
    struct Entry: Identifiable {
        let id: UInt64
        let value: Double?
        let formattedTooltip: String
    }

    let entries: [Entry]
    let slotCount: Int // 24, 48, or 96
    let maxValue: Double
    let averageValue: Double?
    let selectedID: UInt64?
    @Binding var hoveredID: UInt64?
    let onSelect: (UInt64) -> Void

    private let viewBoxW: CGFloat = 1008
    private let viewBoxH: CGFloat = 210

    var body: some View {
        GeometryReader { geo in
            let width = max(geo.size.width, 1)
            let slotW = viewBoxW / CGFloat(max(slotCount, 1))
            let barW: CGFloat = switch slotCount {
            case 24: 31.5
            case 96: 7.0
            default: 14.0
            }
            let rawOff = (slotW - barW) / 2.0
            let alignedOff = (rawOff / 3.5).rounded() * 3.5
            let displayCount = min(entries.count, slotCount)
            let startSlot = max(0, slotCount - displayCount)

            ZStack(alignment: .topLeading) {
                Canvas { ctx, size in
                    let sx = size.width / viewBoxW
                    let sy = size.height / viewBoxH

                    // 1. Horizontal grid lines (5 lines: 0, 25%, 50%, 75%, 100%)
                    let gridYs: [CGFloat] = [0.5, 52.5, 105.0, 157.5, 209.5]
                    var gridPath = Path()
                    for gy in gridYs {
                        let y = gy * sy
                        gridPath.move(to: CGPoint(x: 0, y: y))
                        gridPath.addLine(to: CGPoint(x: size.width, y: y))
                    }
                    ctx.stroke(gridPath, with: .color(MalmTheme.chartGrid), lineWidth: 1)

                    // 2. Column highlight backgrounds for selected and hovered bars
                    for i in 0..<displayCount {
                        let entry = entries[i]
                        let slot = startSlot + i
                        let colX = CGFloat(slot) * slotW * sx
                        let colW = slotW * sx
                        if entry.id == hoveredID {
                            ctx.fill(
                                Path(CGRect(x: colX, y: 0, width: colW, height: size.height)),
                                with: .color(Color(hex: 0xFF8A39, alpha: 0.125))
                            )
                        } else if entry.id == selectedID {
                            ctx.fill(
                                Path(CGRect(x: colX, y: 0, width: colW, height: size.height)),
                                with: .color(Color(hex: 0xFF8A39, alpha: 0.09))
                            )
                        }
                    }

                    // 3. Dotted bars with shared vertical gradient spanning 0 to 78% of chart height
                    if displayCount > 0 && maxValue > 0 {
                        let gradient = Gradient(stops: [
                            .init(color: MalmTheme.chartStop0, location: 0.0),
                            .init(color: MalmTheme.chartStop41, location: 0.41),
                            .init(color: MalmTheme.chartStop82, location: 0.82),
                            .init(color: MalmTheme.chartStop100, location: 1.0),
                        ])
                        let gradStart = CGPoint(x: 0, y: size.height)
                        let gradEnd = CGPoint(x: 0, y: size.height * 0.22)

                        var dotMaskPath = Path()
                        let gridStep: CGFloat = 3.5
                        let dotSize: CGFloat = 2.6
                        let dotCorner: CGFloat = 0.5
                        var selectedCapRect: CGRect?

                        for i in 0..<displayCount {
                            let entry = entries[i]
                            guard let rawVal = entry.value, rawVal > 0 else { continue }
                            let slot = startSlot + i
                            let clamped = min(max(rawVal / maxValue, 0), 1)
                            let barH = CGFloat(clamped) * viewBoxH
                            guard barH > 0.5 else { continue }
                            let bx = CGFloat(slot) * slotW + alignedOff
                            let by = viewBoxH - barH

                            let startCol = Int(floor(bx / gridStep))
                            let endCol = Int(ceil((bx + barW) / gridStep))
                            let startRow = Int(floor(by / gridStep))
                            let endRow = Int(ceil(viewBoxH / gridStep))

                            for c in startCol..<endCol {
                                let dx = CGFloat(c) * gridStep
                                let x0 = max(dx, bx)
                                let x1 = min(dx + dotSize, bx + barW)
                                if x1 <= x0 { continue }
                                for r in startRow..<endRow {
                                    let dy = CGFloat(r) * gridStep
                                    let y0 = max(dy, by)
                                    let y1 = min(dy + dotSize, viewBoxH)
                                    if y1 <= y0 { continue }
                                    let rect = CGRect(
                                        x: x0 * sx,
                                        y: y0 * sy,
                                        width: (x1 - x0) * sx,
                                        height: (y1 - y0) * sy
                                    )
                                    dotMaskPath.addRoundedRect(
                                        in: rect,
                                        cornerSize: CGSize(width: dotCorner * sx, height: dotCorner * sy)
                                    )
                                }
                            }

                            if entry.id == selectedID {
                                selectedCapRect = CGRect(
                                    x: bx * sx,
                                    y: max(0, (by - 2.0) * sy),
                                    width: max(0, (barW - 0.9) * sx),
                                    height: max(1.5, 2.0 * sy)
                                )
                            }
                        }

                        ctx.fill(
                            dotMaskPath,
                            with: .linearGradient(gradient, startPoint: gradStart, endPoint: gradEnd)
                        )

                        if let cap = selectedCapRect {
                            ctx.fill(Path(cap), with: .color(MalmTheme.chartSelectedCap))
                        }
                    }

                    // 4. Dashed average line
                    if let avg = averageValue, maxValue > 0, displayCount > 0 {
                        let clampedAvg = min(max(avg / maxValue, 0), 1)
                        let ay = (viewBoxH - CGFloat(clampedAvg) * viewBoxH) * sy
                        var avgPath = Path()
                        avgPath.move(to: CGPoint(x: 0, y: ay))
                        avgPath.addLine(to: CGPoint(x: size.width, y: ay))
                        ctx.stroke(
                            avgPath,
                            with: .color(MalmTheme.chartAvgLine.opacity(0.6)),
                            style: StrokeStyle(lineWidth: 1, dash: [3, 4])
                        )
                    }
                }
                .allowsHitTesting(false)

                // Interactive hit columns overlay (right-aligned)
                HStack(spacing: 0) {
                    ForEach(0..<slotCount, id: \.self) { slot in
                        if slot >= startSlot, (slot - startSlot) < displayCount {
                            let entry = entries[slot - startSlot]
                            Color.clear
                                .contentShape(Rectangle())
                                .onTapGesture {
                                    hoveredID = nil
                                    onSelect(entry.id)
                                }
                                .onHover { inside in
                                    if inside {
                                        hoveredID = entry.id
                                    } else if hoveredID == entry.id {
                                        hoveredID = nil
                                    }
                                }
                        } else {
                            Color.clear
                        }
                    }
                }

                // Floating hover tooltip
                if let hid = hoveredID, let hi = entries.firstIndex(where: { $0.id == hid }) {
                    let entry = entries[hi]
                    let slot = startSlot + hi
                    let fraction = (CGFloat(slot) + 0.5) / CGFloat(max(slotCount, 1))
                    let clampedFrac = min(max(fraction, 0.08), 0.92)
                    Text(entry.formattedTooltip)
                        .font(MalmTheme.mono(11))
                        .foregroundStyle(MalmTheme.tooltipText)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 5)
                        .background(
                            RoundedRectangle(cornerRadius: 5, style: .continuous)
                                .fill(MalmTheme.tooltipBg)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 5, style: .continuous)
                                .strokeBorder(MalmTheme.tooltipBorder, lineWidth: 1)
                        )
                        .fixedSize()
                        .position(x: width * clampedFrac, y: 12)
                        .allowsHitTesting(false)
                }
            }
            .accessibilityLabel("Metrics bar chart")
        }
    }
}

/// Compact dotted molten-ember bar chart used in the Chat right column (`216 × 36`)
/// and Menu Bar popover (`216 × 63`). Dot mask: `1.7 pt` squares on `2.25 pt` grid.
/// Bars are right-aligned so the newest sample anchors on the right edge.
struct SmallDotBarChart: View {
    let values: [Double]
    let maxValue: Double
    let viewBoxHeight: CGFloat // 36 for Chat sparkline, 63 for Menu Bar
    let gridLineCount: Int     // 3 for Chat sparkline, 5 for Menu Bar

    private let viewBoxW: CGFloat = 216
    private let maxBars = 24
    private let barStep: CGFloat = 9.0
    private let barWidth: CGFloat = 6.75

    var body: some View {
        Canvas { ctx, size in
            let sx = size.width / viewBoxW
            let sy = size.height / viewBoxHeight

            // 1. Horizontal hairlines
            var gridPath = Path()
            let count = max(gridLineCount, 2)
            for i in 0..<count {
                let frac = CGFloat(i) / CGFloat(count - 1)
                let gy = frac * (viewBoxHeight - 1.0) + 0.5
                let y = gy * sy
                gridPath.move(to: CGPoint(x: 0, y: y))
                gridPath.addLine(to: CGPoint(x: size.width, y: y))
            }
            ctx.stroke(gridPath, with: .color(MalmTheme.miniChartGrid), lineWidth: 0.7)

            // 2. Dotted bars (right-aligned to slot 23)
            let slice = Array(values.suffix(maxBars))
            guard !slice.isEmpty, maxValue > 0 else { return }

            let startSlot = maxBars - slice.count
            let gradient = Gradient(stops: [
                .init(color: MalmTheme.chartStop0, location: 0.0),
                .init(color: MalmTheme.chartStop41, location: 0.41),
                .init(color: MalmTheme.chartStop82, location: 0.82),
                .init(color: MalmTheme.chartStop100, location: 1.0),
            ])
            let gradStart = CGPoint(x: 0, y: size.height)
            let gradEnd = CGPoint(x: 0, y: size.height * 0.22)

            var dotMaskPath = Path()
            let gridStep: CGFloat = 2.25
            let dotSize: CGFloat = 1.7
            let dotCorner: CGFloat = 0.5

            for (i, val) in slice.enumerated() {
                let clamped = min(max(val / maxValue, 0), 1)
                let barH = CGFloat(clamped) * viewBoxHeight
                guard barH > 0.5 else { continue }
                let slot = startSlot + i
                let bx = CGFloat(slot) * barStep
                let by = viewBoxHeight - barH

                let startCol = Int(floor(bx / gridStep))
                let endCol = Int(ceil((bx + barWidth) / gridStep))
                let startRow = Int(floor(by / gridStep))
                let endRow = Int(ceil(viewBoxHeight / gridStep))

                for c in startCol..<endCol {
                    let dx = CGFloat(c) * gridStep
                    let x0 = max(dx, bx)
                    let x1 = min(dx + dotSize, bx + barWidth)
                    if x1 <= x0 { continue }
                    for r in startRow..<endRow {
                        let dy = CGFloat(r) * gridStep
                        let y0 = max(dy, by)
                        let y1 = min(dy + dotSize, viewBoxHeight)
                        if y1 <= y0 { continue }
                        let rect = CGRect(
                            x: x0 * sx,
                            y: y0 * sy,
                            width: (x1 - x0) * sx,
                            height: (y1 - y0) * sy
                        )
                        dotMaskPath.addRoundedRect(
                            in: rect,
                            cornerSize: CGSize(width: dotCorner * sx, height: dotCorner * sy)
                        )
                    }
                }
            }

            ctx.fill(
                dotMaskPath,
                with: .linearGradient(gradient, startPoint: gradStart, endPoint: gradEnd)
            )
        }
    }
}
