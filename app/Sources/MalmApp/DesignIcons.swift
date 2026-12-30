import AppKit
import SwiftUI

/// Pixel-exact vector icons matching `docs/design/icons/*.svg` (16×16 viewBox).
enum MalmIconKind {
    case mark
    case monitor
    case chat
    case copy
    case power
    case down
    case file
    case attach
    case search
    case history
    case up
    case x
    case plus
    case stop
    case play
    case chevronDown // 9×6 dropdown chevron
}

struct MalmIcon: View {
    let kind: MalmIconKind
    var size: CGFloat = 15

    var body: some View {
        Canvas { ctx, s in
            let w = s.width
            let h = s.height
            let sx = w / 16.0
            let sy = h / 16.0
            let scale = min(sx, sy)

            switch kind {
            case .mark:
                let pts: [(CGFloat, CGFloat)] = [
                    (2, 12), (2, 9),
                    (6, 12), (6, 9), (6, 6), (6, 3),
                    (10, 12), (10, 9), (10, 6),
                    (14, 12), (14, 9), (14, 6), (14, 3),
                ]
                for (cx, cy) in pts {
                    let r = 1.1 * scale
                    let rect = CGRect(x: cx * sx - r, y: cy * sy - r, width: r * 2, height: r * 2)
                    ctx.fill(Path(ellipseIn: rect), with: .foreground)
                }

            case .monitor:
                var p = Path()
                p.move(to: CGPoint(x: 2 * sx, y: 13 * sy)); p.addLine(to: CGPoint(x: 2 * sx, y: 8 * sy))
                p.move(to: CGPoint(x: 6 * sx, y: 13 * sy)); p.addLine(to: CGPoint(x: 6 * sx, y: 3 * sy))
                p.move(to: CGPoint(x: 10 * sx, y: 13 * sy)); p.addLine(to: CGPoint(x: 10 * sx, y: 6 * sy))
                p.move(to: CGPoint(x: 14 * sx, y: 13 * sy)); p.addLine(to: CGPoint(x: 14 * sx, y: 2 * sy))
                ctx.stroke(p, with: .foreground, style: StrokeStyle(lineWidth: 1.5 * scale, lineCap: .round))

            case .chat:
                var p = Path()
                let r = 1.5 * scale
                p.move(to: CGPoint(x: 3 * sx, y: 2.5 * sy))
                p.addLine(to: CGPoint(x: 13 * sx, y: 2.5 * sy))
                p.addArc(center: CGPoint(x: 13 * sx, y: 4 * sy), radius: r, startAngle: .degrees(-90), endAngle: .degrees(0), clockwise: false)
                p.addLine(to: CGPoint(x: 14.5 * sx, y: 10 * sy))
                p.addArc(center: CGPoint(x: 13 * sx, y: 10 * sy), radius: r, startAngle: .degrees(0), endAngle: .degrees(90), clockwise: false)
                p.addLine(to: CGPoint(x: 7 * sx, y: 11.5 * sy))
                p.addLine(to: CGPoint(x: 3 * sx, y: 14 * sy))
                p.addLine(to: CGPoint(x: 3 * sx, y: 11.5 * sy))
                p.addArc(center: CGPoint(x: 3 * sx, y: 10 * sy), radius: r, startAngle: .degrees(90), endAngle: .degrees(180), clockwise: false)
                p.addLine(to: CGPoint(x: 1.5 * sx, y: 4 * sy))
                p.addArc(center: CGPoint(x: 3 * sx, y: 4 * sy), radius: r, startAngle: .degrees(180), endAngle: .degrees(270), clockwise: false)
                p.closeSubpath()
                ctx.stroke(p, with: .foreground, style: StrokeStyle(lineWidth: 1.3 * scale, lineJoin: .round))

            case .copy:
                let rect = CGRect(x: 5 * sx, y: 5 * sy, width: 9 * sx, height: 9 * sy)
                let rp = Path(roundedRect: rect, cornerRadius: 1.5 * scale)
                ctx.stroke(rp, with: .foreground, lineWidth: 1.2 * scale)
                var p = Path()
                p.move(to: CGPoint(x: 11 * sx, y: 3 * sy))
                p.addLine(to: CGPoint(x: 11 * sx, y: 2 * sy))
                p.addLine(to: CGPoint(x: 2 * sx, y: 2 * sy))
                p.addLine(to: CGPoint(x: 2 * sx, y: 11 * sy))
                p.addLine(to: CGPoint(x: 3 * sx, y: 11 * sy))
                ctx.stroke(p, with: .foreground, style: StrokeStyle(lineWidth: 1.2 * scale, lineCap: .square, lineJoin: .miter))

            case .power:
                var p = Path()
                p.move(to: CGPoint(x: 8 * sx, y: 1 * sy))
                p.addLine(to: CGPoint(x: 8 * sx, y: 8 * sy))
                ctx.stroke(p, with: .foreground, style: StrokeStyle(lineWidth: 1.3 * scale, lineCap: .round))
                var arc = Path()
                arc.addArc(center: CGPoint(x: 8 * sx, y: 8.5 * sy), radius: 5.7 * scale, startAngle: .degrees(-50), endAngle: .degrees(230), clockwise: false)
                ctx.stroke(arc, with: .foreground, style: StrokeStyle(lineWidth: 1.3 * scale, lineCap: .round))

            case .down:
                var p = Path()
                p.move(to: CGPoint(x: 4 * sx, y: 6 * sy))
                p.addLine(to: CGPoint(x: 8 * sx, y: 10 * sy))
                p.addLine(to: CGPoint(x: 12 * sx, y: 6 * sy))
                ctx.stroke(p, with: .foreground, style: StrokeStyle(lineWidth: 1.6 * scale, lineCap: .round, lineJoin: .round))

            case .chevronDown:
                let csx = w / 9.0
                let csy = h / 6.0
                var p = Path()
                p.move(to: CGPoint(x: 1 * csx, y: 1 * csy))
                p.addLine(to: CGPoint(x: 4.5 * csx, y: 4.5 * csy))
                p.addLine(to: CGPoint(x: 8 * csx, y: 1 * csy))
                ctx.stroke(p, with: .foreground, style: StrokeStyle(lineWidth: 1.3, lineCap: .round, lineJoin: .round))

            case .file:
                var p = Path()
                p.move(to: CGPoint(x: 3 * sx, y: 1.5 * sy))
                p.addLine(to: CGPoint(x: 9 * sx, y: 1.5 * sy))
                p.addLine(to: CGPoint(x: 13 * sx, y: 6 * sy))
                p.addLine(to: CGPoint(x: 13 * sx, y: 14.5 * sy))
                p.addLine(to: CGPoint(x: 3 * sx, y: 14.5 * sy))
                p.closeSubpath()
                p.move(to: CGPoint(x: 9 * sx, y: 1.5 * sy))
                p.addLine(to: CGPoint(x: 9 * sx, y: 6 * sy))
                p.addLine(to: CGPoint(x: 13 * sx, y: 6 * sy))
                p.move(to: CGPoint(x: 5.5 * sx, y: 9 * sy))
                p.addLine(to: CGPoint(x: 10.5 * sx, y: 9 * sy))
                p.move(to: CGPoint(x: 5.5 * sx, y: 11.5 * sy))
                p.addLine(to: CGPoint(x: 9.5 * sx, y: 11.5 * sy))
                ctx.stroke(p, with: .foreground, style: StrokeStyle(lineWidth: 1.1 * scale, lineCap: .round, lineJoin: .round))

            case .attach:
                var p = Path()
                p.move(to: CGPoint(x: 6 * sx, y: 9.5 * sy))
                p.addLine(to: CGPoint(x: 11 * sx, y: 4.5 * sy))
                p.addQuadCurve(to: CGPoint(x: 14 * sx, y: 7.5 * sy), control: CGPoint(x: 14 * sx, y: 4.2 * sy))
                p.addLine(to: CGPoint(x: 8 * sx, y: 13.5 * sy))
                p.addCurve(
                    to: CGPoint(x: 3 * sx, y: 8.5 * sy),
                    control1: CGPoint(x: 5.5 * sx, y: 16 * sy),
                    control2: CGPoint(x: 0.5 * sx, y: 11 * sy)
                )
                p.addLine(to: CGPoint(x: 9.5 * sx, y: 2 * sy))
                ctx.stroke(p, with: .foreground, style: StrokeStyle(lineWidth: 1.4 * scale, lineCap: .round, lineJoin: .round))

            case .search:
                let r = 4.8 * scale
                let circleRect = CGRect(x: 6.5 * sx - r, y: 6.5 * sy - r, width: r * 2, height: r * 2)
                ctx.stroke(Path(ellipseIn: circleRect), with: .foreground, lineWidth: 1.5 * scale)
                var p = Path()
                p.move(to: CGPoint(x: 10 * sx, y: 10 * sy))
                p.addLine(to: CGPoint(x: 14 * sx, y: 14 * sy))
                ctx.stroke(p, with: .foreground, style: StrokeStyle(lineWidth: 1.5 * scale, lineCap: .round))

            case .history:
                var p = Path()
                p.move(to: CGPoint(x: 2 * sx, y: 2 * sy))
                p.addLine(to: CGPoint(x: 2 * sx, y: 6 * sy))
                p.addLine(to: CGPoint(x: 6 * sx, y: 6 * sy))
                ctx.stroke(p, with: .foreground, style: StrokeStyle(lineWidth: 1.3 * scale, lineCap: .round, lineJoin: .round))
                var arc = Path()
                arc.addArc(center: CGPoint(x: 8 * sx, y: 8 * sy), radius: 6 * scale, startAngle: .degrees(200), endAngle: .degrees(145), clockwise: false)
                ctx.stroke(arc, with: .foreground, style: StrokeStyle(lineWidth: 1.3 * scale, lineCap: .round))
                var hands = Path()
                hands.move(to: CGPoint(x: 8 * sx, y: 4.5 * sy))
                hands.addLine(to: CGPoint(x: 8 * sx, y: 8 * sy))
                hands.addLine(to: CGPoint(x: 10.5 * sx, y: 9.5 * sy))
                ctx.stroke(hands, with: .foreground, style: StrokeStyle(lineWidth: 1.3 * scale, lineCap: .round, lineJoin: .round))

            case .up:
                var p = Path()
                p.move(to: CGPoint(x: 8 * sx, y: 14 * sy))
                p.addLine(to: CGPoint(x: 8 * sx, y: 2 * sy))
                p.move(to: CGPoint(x: 3 * sx, y: 7 * sy))
                p.addLine(to: CGPoint(x: 8 * sx, y: 2 * sy))
                p.addLine(to: CGPoint(x: 13 * sx, y: 7 * sy))
                ctx.stroke(p, with: .foreground, style: StrokeStyle(lineWidth: 1.9 * scale, lineCap: .round, lineJoin: .round))

            case .x:
                var p = Path()
                p.move(to: CGPoint(x: 4 * sx, y: 4 * sy)); p.addLine(to: CGPoint(x: 12 * sx, y: 12 * sy))
                p.move(to: CGPoint(x: 12 * sx, y: 4 * sy)); p.addLine(to: CGPoint(x: 4 * sx, y: 12 * sy))
                ctx.stroke(p, with: .foreground, style: StrokeStyle(lineWidth: 1.4 * scale, lineCap: .round))

            case .plus:
                var p = Path()
                p.move(to: CGPoint(x: 8 * sx, y: 3 * sy)); p.addLine(to: CGPoint(x: 8 * sx, y: 13 * sy))
                p.move(to: CGPoint(x: 3 * sx, y: 8 * sy)); p.addLine(to: CGPoint(x: 13 * sx, y: 8 * sy))
                ctx.stroke(p, with: .foreground, style: StrokeStyle(lineWidth: 1.4 * scale, lineCap: .round))

            case .stop:
                let rect = CGRect(x: 3.5 * sx, y: 3.5 * sy, width: 9 * sx, height: 9 * sy)
                ctx.fill(Path(roundedRect: rect, cornerRadius: 1.3 * scale), with: .foreground)

            case .play:
                var p = Path()
                p.move(to: CGPoint(x: 4.5 * sx, y: 2.8 * sy))
                p.addLine(to: CGPoint(x: 4.5 * sx, y: 13.2 * sy))
                p.addLine(to: CGPoint(x: 13 * sx, y: 8 * sy))
                p.closeSubpath()
                ctx.fill(p, with: .foreground)
            }
        }
        .frame(width: kind == .chevronDown ? 9 : size, height: kind == .chevronDown ? 6 : size)
        .accessibilityHidden(true)
    }
}

/// Renders `docs/design/icons/mark.svg` as a crisp macOS template `NSImage` for `MenuBarExtra`.
@MainActor
enum MenuBarMarkImage {
    private static let columnXs: [CGFloat] = [2, 6, 10, 14]
    private static let rowYs: [CGFloat] = [12, 9, 6, 3]
    private static let canonicalHeights: [Int] = [2, 4, 3, 4]
    private static let busyHeightFrames: [[Int]] = [
        [2, 4, 3, 4], // Frame 0: canonical Malm mark
        [3, 3, 4, 3], // Frame 1
        [4, 2, 3, 2], // Frame 2
        [3, 2, 2, 3], // Frame 3
        [2, 3, 2, 4], // Frame 4
        [1, 4, 3, 3], // Frame 5
        [2, 3, 4, 2], // Frame 6
        [2, 3, 3, 3], // Frame 7
    ]

    static let busyFrameCount: Int = busyHeightFrames.count

    private static let cachedNormal: NSImage = render(heights: canonicalHeights, dimmed: false)
    private static let cachedDimmed: NSImage = render(heights: canonicalHeights, dimmed: true)
    private static let cachedBusyFrames: [NSImage] = busyHeightFrames.map {
        render(heights: $0, dimmed: false)
    }

    static func makeTemplateImage(dimmed: Bool = false) -> NSImage {
        dimmed ? cachedDimmed : cachedNormal
    }

    static func busyFrame(_ index: Int) -> NSImage {
        let count = cachedBusyFrames.count
        guard count > 0 else { return cachedNormal }
        let safeIdx = ((index % count) + count) % count
        return cachedBusyFrames[safeIdx]
    }

    private static func render(heights: [Int], dimmed: Bool) -> NSImage {
        let size = NSSize(width: 15, height: 15)
        let img = NSImage(size: size, flipped: true) { rect in
            let sx = rect.width / 16.0
            let sy = rect.height / 16.0
            NSColor.labelColor.withAlphaComponent(dimmed ? 0.55 : 1.0).setFill()
            let r = 1.15 * sx
            for (colIdx, count) in heights.enumerated() where colIdx < columnXs.count {
                let cx = columnXs[colIdx]
                let clamped = min(max(count, 0), rowYs.count)
                for rowIdx in 0..<clamped {
                    let cy = rowYs[rowIdx]
                    let dotRect = NSRect(x: cx * sx - r, y: cy * sy - r, width: r * 2, height: r * 2)
                    NSBezierPath(ovalIn: dotRect).fill()
                }
            }
            return true
        }
        img.isTemplate = true
        return img
    }
}

/// Status dot with snappy pulse (held still under Reduce Motion).
enum StatusDotKind {
    case ready
    case busy
    case stopped
    case failed
}

struct StatusDot: View {
    let kind: StatusDotKind
    var size: CGFloat = 6

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var pulsing = false

    private var color: Color {
        switch kind {
        case .ready: MalmTheme.ready
        case .busy: MalmTheme.busy
        case .stopped: MalmTheme.stopped
        case .failed: MalmTheme.failed
        }
    }

    var body: some View {
        Circle()
            .fill(color)
            .frame(width: size, height: size)
            .shadow(
                color: kind == .busy ? MalmTheme.busy.opacity(pulsing ? 0.18 : 0.5) :
                    (kind == .ready ? MalmTheme.ready.opacity(0.22) : .clear),
                radius: kind == .busy ? (pulsing ? 2 : 5) : 4
            )
            .opacity(kind == .busy && pulsing ? 0.7 : 1.0)
            .onAppear { updatePulse() }
            .onChange(of: kind) { _, _ in updatePulse() }
            .onChange(of: reduceMotion) { _, _ in updatePulse() }
    }

    private func updatePulse() {
        if kind == .busy && !reduceMotion {
            withAnimation(.easeInOut(duration: 0.7).repeatForever(autoreverses: true)) {
                pulsing = true
            }
        } else {
            withAnimation(MalmTheme.animFast) {
                pulsing = false
            }
        }
    }
}

/// Custom dark dropdown matching `docs/design/README.md`:
/// Uniform fixed width, custom vertically-centered chevron with matching right inset.
struct MalmDropdown<Value: Hashable>: View {
    struct Option: Identifiable {
        let value: Value
        let label: String
        var id: Value { value }
    }

    @Binding var selection: Value
    let options: [Option]
    var width: CGFloat = 114

    @State private var isOpen = false
    @State private var hovering = false

    private var currentLabel: String {
        options.first(where: { $0.value == selection })?.label ?? ""
    }

    var body: some View {
        Button {
            isOpen.toggle()
        } label: {
            HStack(spacing: 6) {
                Text(currentLabel)
                    .font(MalmTheme.sans(11))
                    .foregroundStyle(MalmTheme.text)
                    .lineLimit(1)
                Spacer(minLength: 4)
                MalmIcon(kind: .chevronDown)
                    .foregroundStyle(MalmTheme.textNav)
            }
            .padding(.horizontal, 9)
            .frame(width: width, height: 27)
            .background(
                RoundedRectangle(cornerRadius: MalmTheme.radiusDropdown, style: .continuous)
                    .fill(hovering ? MalmTheme.controlHover : MalmTheme.control)
            )
            .overlay(
                RoundedRectangle(cornerRadius: MalmTheme.radiusDropdown, style: .continuous)
                    .strokeBorder(MalmTheme.dropdownBorder, lineWidth: 1)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .pointingHandCursor()
        .onHover { hovering = $0 }
        .popover(isPresented: $isOpen, arrowEdge: .bottom) {
            VStack(alignment: .leading, spacing: 2) {
                ForEach(options) { opt in
                    DropdownMenuOptionRow(
                        label: opt.label,
                        isSelected: opt.value == selection
                    ) {
                        selection = opt.value
                        isOpen = false
                    }
                }
            }
            .padding(5)
            .frame(width: max(width + 10, 126))
            .background(MalmTheme.menu)
            .preferredColorScheme(.dark)
        }
    }
}

private struct DropdownMenuOptionRow: View {
    let label: String
    let isSelected: Bool
    let action: () -> Void
    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack {
                Text(label)
                    .font(MalmTheme.sans(11.5, isSelected ? .medium : .regular))
                    .foregroundStyle(isSelected ? MalmTheme.accentText : MalmTheme.text)
                Spacer(minLength: 8)
            }
            .padding(.horizontal, 9)
            .padding(.vertical, 6)
            .background(
                RoundedRectangle(cornerRadius: 4, style: .continuous)
                    .fill(hovering ? Color.white.opacity(0.06) : Color.clear)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .pointingHandCursor()
        .onHover { hovering = $0 }
    }
}

/// Progress bar with 2 pt corner radius.
struct MeterBar: View {
    let fraction: Double
    var height: CGFloat = 5
    var gradient: Bool = false
    var popGradient: Bool = false

    private var clamped: Double {
        min(max(fraction, 0), 1)
    }

    var body: some View {
        GeometryReader { geo in
            ZStack(alignment: .leading) {
                RoundedRectangle(cornerRadius: MalmTheme.radiusBar, style: .continuous)
                    .fill(MalmTheme.barTrack)
                if clamped > 0 {
                    let fillShape = RoundedRectangle(cornerRadius: MalmTheme.radiusBar, style: .continuous)
                    if gradient {
                        fillShape
                            .fill(LinearGradient(
                                colors: popGradient
                                    ? [MalmTheme.popMemBarStart, MalmTheme.popMemBarEnd]
                                    : [MalmTheme.memBarStart, MalmTheme.memBarEnd],
                                startPoint: .leading,
                                endPoint: .trailing
                            ))
                            .frame(width: max(2, geo.size.width * clamped))
                    } else {
                        fillShape
                            .fill(MalmTheme.replyBarOrange)
                            .frame(width: max(2, geo.size.width * clamped))
                    }
                }
            }
        }
        .frame(height: height)
    }
}

/// Dual-segment bar for Reading prompt (`#AD3824`) + Writing reply (`#F58438`).
struct DualPhaseBar: View {
    let readFraction: Double
    let writeFraction: Double
    var height: CGFloat = 5

    var body: some View {
        GeometryReader { geo in
            let r = min(max(readFraction, 0), 1)
            let w = min(max(writeFraction, 0), 1 - r)
            ZStack(alignment: .leading) {
                RoundedRectangle(cornerRadius: MalmTheme.radiusBar, style: .continuous)
                    .fill(MalmTheme.barTrack)
                HStack(spacing: 0) {
                    if r > 0 {
                        Rectangle()
                            .fill(MalmTheme.promptBarRed)
                            .frame(width: geo.size.width * r)
                    }
                    if w > 0 {
                        Rectangle()
                            .fill(MalmTheme.replyBarOrange)
                            .frame(width: geo.size.width * w)
                    }
                }
                .clipShape(RoundedRectangle(cornerRadius: MalmTheme.radiusBar, style: .continuous))
            }
        }
        .frame(height: height)
    }
}
