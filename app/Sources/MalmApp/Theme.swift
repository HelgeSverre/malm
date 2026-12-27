import AppKit
import SwiftUI

enum ColorMode: String, CaseIterable, Identifiable, Sendable {
    case system
    case dark
    case light

    var id: String { rawValue }

    var label: String {
        switch self {
        case .system: "Match system"
        case .dark: "Dark"
        case .light: "Light"
        }
    }

    var preferredColorScheme: ColorScheme? {
        switch self {
        case .system: nil
        case .dark: .dark
        case .light: .light
        }
    }
}

/// Adaptive Dark/Light color, radius, and typography tokens aligned with ../helge-browser's Palette.
enum MalmTheme {
    private static func dynamic(
        _ dark: UInt32,
        _ light: UInt32,
        darkAlpha: CGFloat = 1,
        lightAlpha: CGFloat = 1
    ) -> Color {
        Color(
            nsColor: NSColor(name: nil) { appearance in
                let isDark = appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
                return NSColor(hex: isDark ? dark : light, alpha: isDark ? darkAlpha : lightAlpha)
            }
        )
    }

    // Surfaces (matching helge-browser Palette hierarchy)
    static let page = dynamic(0x111214, 0xF3F4F6)
    static let ground = dynamic(0x0F1012, 0xFBFBFC)
    static let surface = dynamic(0x18191C, 0xFFFFFF)
    static let card = dynamic(0x1C1D21, 0xFFFFFF)
    static let soft = dynamic(0x1E2025, 0xF5F6F8)
    static let raised = dynamic(0x2B2D33, 0xE8E9EC)
    static let hover = dynamic(0x26282D, 0xEAECEF)

    // Hairlines & borders
    static let rule = dynamic(0x202226, 0xECEDF0)
    static let border = dynamic(0x2E3138, 0xD8DBE0)
    static let borderStrong = dynamic(0x3D4048, 0xC6CAD2)

    // Ink
    static let text = dynamic(0xECEDEF, 0x1B1C1F)
    static let text2 = dynamic(0xB1B5BD, 0x4E5259)
    static let muted = dynamic(0x8E939D, 0x666B73)

    // Semantic
    static let online = dynamic(0x34D399, 0x1F7A46)
    static let note = dynamic(0x8AB4FF, 0x2F5FD0)
    static let warn = dynamic(0xF2C46D, 0x8A5A00)
    static let err = dynamic(0xFF8A80, 0xB3261E)

    // Syntax & diff colors (dark / light adaptive)
    static let synKeyword = dynamic(0x8AB4FF, 0x2F5FD0)
    static let synString = dynamic(0x7DD3A0, 0x1F7A46)
    static let synType = dynamic(0x8FC1E8, 0x1F6AA5)
    static let synNumber = dynamic(0xB79CFF, 0x7445C7)
    static let synFunction = dynamic(0xC9B6F2, 0x6E48B8)
    static let synRemoved = dynamic(0xFF8A80, 0xB3261E)
    static let addedBackground = dynamic(0x6EBE64, 0x2F6A22, darkAlpha: 0.14, lightAlpha: 0.10)
    static let removedBackground = dynamic(0xFF6B6B, 0xB3261E, darkAlpha: 0.12, lightAlpha: 0.09)

    static let radiusComposer: CGFloat = 14
    static let radiusCard: CGFloat = 10
    static let radiusRow: CGFloat = 8
    static let radiusChip: CGFloat = 6
    static let chatMaxWidth: CGFloat = 760
    static let inspectorWidth: CGFloat = 264

    static func sans(_ size: CGFloat, _ weight: Font.Weight = .regular) -> Font {
        .system(size: size, weight: weight)
    }

    static func mono(_ size: CGFloat, _ weight: Font.Weight = .regular) -> Font {
        .system(size: size, weight: weight, design: .monospaced)
    }

    static func formatLatencyMs(_ ms: Double) -> String {
        if ms >= 1000.0 {
            return String(format: "%.1f s", ms / 1000.0)
        }
        return String(format: "%.0f ms", ms)
    }

    static func formatGiB(mib: UInt64) -> String {
        String(format: "%.1f GiB", Double(mib) / 1024.0)
    }
}

private extension NSColor {
    convenience init(hex: UInt32, alpha: CGFloat = 1) {
        self.init(
            srgbRed: CGFloat((hex >> 16) & 0xFF) / 255,
            green: CGFloat((hex >> 8) & 0xFF) / 255,
            blue: CGFloat(hex & 0xFF) / 255,
            alpha: alpha
        )
    }
}
