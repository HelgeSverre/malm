// swift-tools-version: 6.0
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
        .testTarget(
            name: "MalmAppTests",
            dependencies: ["MalmApp"],
            path: "Tests/MalmAppTests"
        ),
    ]
)
