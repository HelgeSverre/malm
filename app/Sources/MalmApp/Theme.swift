import AppKit
import SwiftUI

/// Dark-only design tokens matching `docs/design/README.md` and `docs/design/prototype/*.html`.
enum MalmTheme {
    // MARK: - Animation Timings (crisp & snappy)
    static let animFast: Animation = .easeOut(duration: 0.08)
    static let animQuick: Animation = .easeOut(duration: 0.10)

    // MARK: - Core Surfaces
    static let background = Color(hex: 0x090909)
    static let chrome = Color(hex: 0x101010)
    static let column = Color(hex: 0x0E0E0E)
    static let control = Color(hex: 0x171717)
    static let controlHover = Color(hex: 0x252525)
    static let controlSubtle = Color(hex: 0x141414)
    static let controlDisabled = Color(hex: 0x1C1B1A)
    static let popoverControl = Color(hex: 0x1B1B1B)
    static let popoverControlHover = Color(hex: 0x292827)
    static let popoverChip = Color(hex: 0x151414)
    static let menu = Color(hex: 0x181818)
    static let historyMenu = Color(hex: 0x191919)
    static let composer = Color(hex: 0x121212)
    static let segmentTrack = Color(hex: 0x111111)
    static let chatSegmentTrack = Color(hex: 0x0E0E0E)
    static let segmentActive = Color(hex: 0x292827)
    static let attachmentBg = Color(hex: 0x1B1917)
    static let tooltipBg = Color(hex: 0x201D1A)
    static let toastBg = Color(hex: 0x262320)
    static let codeBg = Color(hex: 0x191817)
    static let thinkingCardBg = Color(hex: 0x11100F)

    // MARK: - Lines & Borders
    static let line = Color(hex: 0x262524)
    static let metricDivider = Color(hex: 0x222222)
    static let chatHeadLine = Color(hex: 0x1E1E1E)
    static let tableRowLine = Color(hex: 0x191919)
    static let tableHeaderLine = Color(hex: 0x282725)
    static let chartGrid = Color(hex: 0x232221)
    static let miniChartGrid = Color(hex: 0x272523)
    static let controlBorder = Color(hex: 0x2C2B2B)
    static let controlDisabledBorder = Color(hex: 0x2B2A29)
    static let dropdownBorder = Color(hex: 0x302E2D)
    static let popoverControlBorder = Color(hex: 0x30302F)
    static let popoverChipBorder = Color(hex: 0x302E2C)
    static let popoverSep = Color(hex: 0x292827)
    static let menuBorder = Color(hex: 0x393736)
    static let menuDivider = Color(hex: 0x303030)
    static let historyBorder = Color(hex: 0x353331)
    static let composerBorder = Color(hex: 0x34312E)
    static let composerFocusBorder = Color(hex: 0x564236)
    static let attachmentBorder = Color(hex: 0x342C26)
    static let tooltipBorder = Color(hex: 0x493326)
    static let toastBorder = Color(hex: 0x4C4035)
    static let searchBorder = Color(hex: 0x282828)
    static let codeBorder = Color(hex: 0x272523)
    static let segmentBorder = Color(hex: 0x2B2928)

    // MARK: - Text (unified hierarchy)
    static let text = Color(hex: 0xE8E6E3)
    static let textBright = Color(hex: 0xF1EFEB)
    static let textBrand = Color(hex: 0xF8F7F5)
    static let textControl = Color(hex: 0xD6D4D1)
    static let textBody = Color(hex: 0xD4D1CD)
    static let textTable = Color(hex: 0xC8C5C0)
    static let textPairValue = Color(hex: 0xDAD7D1)
    static let textPopoverValue = Color(hex: 0xDEDBD7)
    static let textThinking = Color(hex: 0xA8A4A0)
    static let textMuted = Color(hex: 0x898784)
    static let textNav = Color(hex: 0x92908E)
    static let textLabel = Color(hex: 0x969390)
    static let textPairLabel = Color(hex: 0x92908D)
    static let textKicker = Color(hex: 0x817E7B)
    static let textFaint = Color(hex: 0x777572)
    static let textPlaceholder = Color(hex: 0x6D6966)
    static let textAxis = Color(hex: 0x767370)
    static let textFooter = Color(hex: 0x817E7B)
    static let textToast = Color(hex: 0xE4D8CF)
    static let codeText = Color(hex: 0xE5B18D)

    // MARK: - Accent & Semantic
    static let accent = Color(hex: 0xFF8B43)
    static let accentHover = Color(hex: 0xFFA05C)
    static let accentText = Color(hex: 0xFF9656)
    static let accentSoft = Color(hex: 0xC48C67)
    static let accentAction = Color(hex: 0xD28F62)
    static let accentMenuPower = Color(hex: 0xF19A70)
    static let accentInk = Color(hex: 0x210E02)
    static let tooltipText = Color(hex: 0xFFAE73)
    static let selectedTickText = Color(hex: 0xF49A60)
    static let popoverHoverBg = Color(hex: 0x913E1E)

    // Selected row & bubbles
    static let selectedRowBg = Color(hex: 0x211811)
    static let selectedRowBorder = Color(hex: 0x312219)
    static let selectedRowText = Color(hex: 0xF5E7DA)
    static let selectedRowDecode = Color(hex: 0xFFA361)
    static let rowHoverBg = Color(hex: 0x1B1A19)

    static let userBubbleBg = Color(hex: 0x241B15)
    static let userBubbleBorder = Color(hex: 0x3B2B20)
    static let userBubbleText = Color(hex: 0xF0DFD1)
    static let userBubbleFileText = Color(hex: 0xC9A88F)

    static let thinkingSelectedBg = Color(hex: 0x42291A)
    static let thinkingSelectedText = Color(hex: 0xFFAC75)

    // Status dots
    static let ready = Color(hex: 0x59C893)
    static let busy = Color(hex: 0xFF8B43)
    static let stopped = Color(hex: 0x6E6C69)
    static let failed = Color(hex: 0xE5534B)
    static let failedText = Color(hex: 0xFF8F73)

    // Bars & meters
    static let barTrack = Color(hex: 0x292724)
    static let promptBarRed = Color(hex: 0xAD3824)
    static let replyBarOrange = Color(hex: 0xF58438)
    static let memBarStart = Color(hex: 0xB34724)
    static let memBarEnd = Color(hex: 0xFA8C43)
    static let popMemBarStart = Color(hex: 0xA43B22)
    static let popMemBarEnd = Color(hex: 0xF98A3F)

    // Restrained semantic badges & live pills
    static let amberBadgeBg = Color(hex: 0x2A1B10)
    static let amberBadgeBorder = Color(hex: 0x4D301A)
    static let amberBannerBg = Color(hex: 0x1D130C)
    static let amberBannerBorder = Color(hex: 0x3D2615)
    static let cancelledBadgeBg = Color(hex: 0x261414)
    static let cancelledBadgeBorder = Color(hex: 0x452221)
    static let livePillBg = Color(hex: 0x1E150F)
    static let livePillBorder = Color(hex: 0x3E291B)

    // Chart gradient stops (bottom to top)
    static let chartStop0 = Color(hex: 0x70251B)
    static let chartStop41 = Color(hex: 0xC24420)
    static let chartStop82 = Color(hex: 0xF77A2F)
    static let chartStop100 = Color(hex: 0xFFB45E)
    static let chartSelectedCap = Color(hex: 0xFFC17F)
    static let chartAvgLine = Color(hex: 0xD7B99A)

    // MARK: - Backwards-compatible aliases (MarkdownRenderer, SyntaxHighlighter, SettingsView)
    static let page = background
    static let ground = column
    static let surface = chrome
    static let card = composer
    static let soft = control
    static let raised = Color(hex: 0x222120)
    static let hover = controlHover
    static let rule = line
    static let border = controlBorder
    static let borderStrong = menuBorder
    static let text2 = textBody
    static let muted = textMuted
    static let online = ready
    static let note = Color(hex: 0x8AB4FF)
    static let warn = accent
    static let err = failed

    // Syntax & diff colors (warm dark)
    static let synKeyword = Color(hex: 0xFF9656)
    static let synString = Color(hex: 0x7DD3A0)
    static let synType = Color(hex: 0xE5B18D)
    static let synNumber = Color(hex: 0xB79CFF)
    static let synFunction = Color(hex: 0xFFB45E)
    static let synRemoved = failedText
    static let addedBackground = Color(hex: 0x59C893, alpha: 0.14)
    static let removedBackground = Color(hex: 0xE5534B, alpha: 0.14)

    // MARK: - Radii & Layout
    static let radiusControl: CGFloat = 6
    static let radiusDropdown: CGFloat = 5
    static let radiusMenu: CGFloat = 9
    static let radiusComposer: CGFloat = 10
    static let radiusPopover: CGFloat = 12
    static let radiusBar: CGFloat = 2
    static let radiusCard: CGFloat = 8
    static let radiusRow: CGFloat = 6
    static let radiusChip: CGFloat = 6

    static let headerHeight: CGFloat = 52
    static let footerHeight: CGFloat = 29
    static let chatMaxWidth: CGFloat = 760
    static let narrowBreakpoint: CGFloat = 970

    // MARK: - Typography
    static func sans(_ size: CGFloat, _ weight: Font.Weight = .regular) -> Font {
        .system(size: size, weight: weight)
    }

    static func mono(_ size: CGFloat, _ weight: Font.Weight = .regular) -> Font {
        .system(size: size, weight: weight, design: .monospaced)
    }

    // MARK: - Formatters
    private static let decimalFormatter: NumberFormatter = {
        let fmt = NumberFormatter()
        fmt.numberStyle = .decimal
        fmt.groupingSeparator = " "
        fmt.decimalSeparator = "."
        return fmt
    }()

    static func formatInt(_ value: Int) -> String {
        decimalFormatter.string(from: NSNumber(value: value)) ?? "\(value)"
    }

    static func formatUInt64(_ value: UInt64) -> String {
        decimalFormatter.string(from: NSNumber(value: value)) ?? "\(value)"
    }

    static func formatCompactTokens(_ value: Int) -> String {
        if value >= 100_000 {
            return String(format: "%.0fk", Double(value) / 1000.0)
        }
        if value >= 1_000 {
            return String(format: "%.1fk", Double(value) / 1000.0)
        }
        return "\(value)"
    }

    static func formatMiBNumber(_ value: Double) -> String {
        if value <= 0.05 { return "0" }
        if value < 10.0 { return String(format: "%.1f", value) }
        return formatInt(Int(value.rounded()))
    }

    static func shortDrafterLabel(_ raw: String?) -> String? {
        switch raw?.lowercased() {
        case "df2", "dflash2": return "DF2"
        case "mtp": return "MTP"
        case "hybrid", "dflash2+hybrid": return "Hybrid"
        case "none", "", nil: return nil
        case let other?: return other.uppercased()
        }
    }

    static func shortCacheSource(_ raw: String?) -> String? {
        switch raw?.lowercased() {
        case "ram": return "RAM"
        case "nvme": return "NVMe"
        case "cold": return "Cold"
        default: return nil
        }
    }

    static func formatGiB(mib: UInt64) -> String {
        String(format: "%.1f", Double(mib) / 1024.0)
    }

    static func formatGiBUnit(mib: UInt64) -> String {
        String(format: "%.1f GiB", Double(mib) / 1024.0)
    }

    static func formatUptime(_ seconds: TimeInterval) -> String {
        let total = max(0, Int(seconds))
        let h = total / 3600
        let m = (total % 3600) / 60
        let s = total % 60
        return String(format: "%02d:%02d:%02d", h, m, s)
    }
}

extension Color {
    init(hex: UInt32, alpha: Double = 1.0) {
        self.init(
            .sRGB,
            red: Double((hex >> 16) & 0xFF) / 255.0,
            green: Double((hex >> 8) & 0xFF) / 255.0,
            blue: Double(hex & 0xFF) / 255.0,
            opacity: alpha
        )
    }
}

extension View {
    /// Native macOS 15 pointing-hand cursor on hover when interactive.
    func pointingHandCursor(_ enabled: Bool = true) -> some View {
        pointerStyle(enabled ? .link : nil)
    }
}
