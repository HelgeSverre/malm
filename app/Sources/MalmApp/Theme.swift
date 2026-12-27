import AppKit
import SwiftUI

/// Adaptive Dark/Light color, radius, and typography tokens inspired by Helge's native macOS apps.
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

    static let ground = dynamic(0x141518, 0xFAFAF8)
    static let surface = dynamic(0x1A1B1F, 0xFFFFFF)
    static let soft = dynamic(0x202227, 0xF5F5F2)
    static let raised = dynamic(0x26282E, 0xEEEEEC)
    static let border = dynamic(0x30333B, 0xE2E2DC)
    static let borderStrong = dynamic(0x3D414B, 0xCCCCCC)
    static let text = dynamic(0xECECEF, 0x18181B)
    static let text2 = dynamic(0xA4A8B0, 0x5A5A62)
    static let muted = dynamic(0x767B85, 0x7A7A82)
    static let online = dynamic(0x34D399, 0x15803D)

    // Syntax & semantic colors (dark / light adaptive)
    static let synKeyword = dynamic(0xE8C547, 0x8A6A00)
    static let synString = dynamic(0xA8D58F, 0x3F7A2E)
    static let synType = dynamic(0x8FC1E8, 0x1F6AA5)
    static let synNumber = dynamic(0xF0A36B, 0xB4561C)
    static let synFunction = dynamic(0xC9B6F2, 0x6E48B8)
    static let synRemoved = dynamic(0xF0A3A0, 0x9B2F25)
    static let addedBackground = dynamic(0x6EBE64, 0x2F6A22, darkAlpha: 0.14, lightAlpha: 0.10)
    static let removedBackground = dynamic(0xEF4444, 0x9B2F25, darkAlpha: 0.13, lightAlpha: 0.10)
    static let note = dynamic(0x8FC1E8, 0x1F6AA5)
    static let warn = dynamic(0xEAB308, 0xA9520C)
    static let err = dynamic(0xEF4444, 0xB83434)

    static let radiusComposer: CGFloat = 15
    static let radiusCard: CGFloat = 11
    static let radiusRow: CGFloat = 8
    static let radiusChip: CGFloat = 6
    static let chatMaxWidth: CGFloat = 760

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
