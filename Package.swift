// swift-tools-version: 5.9
// Copyright 2026 OpenSkinRetouch Contributors
// SPDX-License-Identifier: Apache-2.0

import PackageDescription

let package = Package(
    name: "OpenSkinRetouch",
    platforms: [
        .iOS(.v16),
        .macOS(.v13),
    ],
    products: [
        .library(
            name: "OpenSkinRetouchCore",
            targets: ["OpenSkinRetouchCore"]
        ),
        .library(
            name: "OpenSkinRetouchMetal",
            targets: ["OpenSkinRetouchMetal"]
        ),
    ],
    targets: [
        .target(
            name: "OpenSkinRetouchCore",
            path: "Sources/OpenSkinRetouchCore"
        ),
        .target(
            name: "OpenSkinRetouchMetal",
            dependencies: ["OpenSkinRetouchCore"],
            path: "Sources/OpenSkinRetouchMetal",
            resources: [
                .copy("Resources/GuidedMaskRefine.metal"),
                .copy("Resources/OpenSkinRetouch.metal"),
            ]
        ),
        .testTarget(
            name: "OpenSkinRetouchTests",
            dependencies: [
                "OpenSkinRetouchCore",
                "OpenSkinRetouchMetal",
            ],
            path: "Tests/OpenSkinRetouchTests"
        ),
    ]
)
