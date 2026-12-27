// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "MalmApp",
    platforms: [.macOS(.v15)],
    products: [
        .executable(name: "Malm", targets: ["MalmApp"]),
    ],
    targets: [
        .executableTarget(
            name: "MalmApp",
            path: "Sources/MalmApp"
        ),
    ]
)
