// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "TasmeeEngine",
    platforms: [.iOS(.v15), .macOS(.v12)],
    products: [
        .library(name: "TasmeeEngine", targets: ["TasmeeEngine"]),
    ],
    dependencies: [
        .package(url: "https://github.com/k2-fsa/sherpa-onnx", from: "1.13.7"),
    ],
    targets: [
        .target(
            name: "TasmeeEngine",
            dependencies: [.product(name: "sherpa-onnx", package: "sherpa-onnx")],
            // The model sits apart from the data so Android can ship it as its own artifact.
            resources: [.copy("Resources/tasmee"), .copy("Model/tasmee/model.int8.onnx")]
        ),
        .testTarget(
            name: "TasmeeEngineTests",
            dependencies: ["TasmeeEngine"]
        ),
    ]
)
