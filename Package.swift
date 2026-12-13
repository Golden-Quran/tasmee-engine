// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "TasmeeEngine",
    platforms: [.iOS(.v15), .macOS(.v12)],
    products: [
        .library(name: "TasmeeEngine", targets: ["TasmeeEngine"]),
    ],
    targets: [
        // The engine itself: recognition and grading in portable C (c/include/tasmee.h).
        // No unsafe flags: the sources turn fused multiply-add off themselves
        // (#pragma STDC FP_CONTRACT OFF), which is what keeps the results the same bits everywhere.
        .target(
            name: "CTasmee",
            path: "c",
            exclude: ["CMakeLists.txt", "NOTES.md", "tests", "tools"],
            sources: ["src"],
            publicHeadersPath: "include",
            cSettings: [.define("_DEFAULT_SOURCE")]
        ),
        .target(
            name: "TasmeeEngine",
            dependencies: ["CTasmee"],
            // The model sits apart from the data so Android can ship it as its own artifact.
            resources: [.copy("Resources/tasmee"), .copy("Model/tasmee/model.tsm")]
        ),
        .testTarget(
            name: "TasmeeEngineTests",
            dependencies: ["TasmeeEngine", "CTasmee"]
        ),
    ]
)
