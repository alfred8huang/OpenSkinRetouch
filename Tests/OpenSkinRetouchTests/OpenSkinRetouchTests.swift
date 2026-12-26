// Copyright 2026 OpenSkinRetouch Contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import XCTest
@testable import OpenSkinRetouchCore
@testable import OpenSkinRetouchMetal

final class OpenSkinRetouchTests: XCTestCase {
    func testUniformABISizesAndOffsets() {
        XCTAssertEqual(MemoryLayout<GuidedRefineUniforms>.stride, 32)
        XCTAssertEqual(MemoryLayout<GuidedPackRGUniforms>.stride, 16)
        XCTAssertEqual(MemoryLayout<OpenFaceSkinAnchor>.stride, 32)
        XCTAssertEqual(MemoryLayout<OpenSkinRetouchUniforms>.stride, 96)

        XCTAssertEqual(MemoryLayout<GuidedRefineUniforms>.offset(of: \.radius), 8)
        XCTAssertEqual(MemoryLayout<GuidedRefineUniforms>.offset(of: \.colorSpace), 16)
        XCTAssertEqual(MemoryLayout<OpenSkinRetouchUniforms>.offset(of: \.colorSpace), 28)
        XCTAssertEqual(MemoryLayout<OpenSkinRetouchUniforms>.offset(of: \.smoothStrength), 48)
        XCTAssertEqual(MemoryLayout<OpenSkinRetouchUniforms>.offset(of: \.refSkinChroma), 80)
    }

    func testRequiredVerticalHaloCalculation() {
        let inactive = SkinRetouchConfig(filterRadiusPx: 12.0, smoothStrength: 0.0)
        XCTAssertFalse(inactive.needsLowFrequency)
        XCTAssertEqual(inactive.requiredVerticalHaloPx, 0)

        let active = SkinRetouchConfig(filterRadiusPx: 10.0, smoothStrength: 0.5)
        XCTAssertTrue(active.needsLowFrequency)
        // ceil(10.0 * 2.15) + 2 = 22 + 2 = 24
        XCTAssertEqual(active.requiredVerticalHaloPx, 24)
    }

    func testMetalPipelineEndToEndAcrossAllColorSpaces() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available in this environment")
        }
        let engine = try OpenSkinRetouchMetalEngine(device: device)

        let w = 64, h = 64
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba32Float, width: w, height: h, mipmapped: false
        )
        desc.usage = [.shaderRead, .shaderWrite]
        desc.storageMode = .shared

        let maskDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: w, height: h, mipmapped: false
        )
        maskDesc.usage = [.shaderRead]
        maskDesc.storageMode = .shared

        guard let srcTex = device.makeTexture(descriptor: desc),
              let dstTex = device.makeTexture(descriptor: desc),
              let coarseMaskTex = device.makeTexture(descriptor: maskDesc) else {
            XCTFail("Failed to create test textures")
            return
        }

        // Left half: background (mask = 0), Right half: skin with mid-frequency variation (mask = 1)
        // Include an HDR highlight pixel (> 1.0) in the skin region to verify linear HDR preservation.
        var srcPixels = [Float](repeating: 0, count: w * h * 4)
        var maskPixels = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                let i = (y * w + x) * 4
                let ripple: Float = ((x / 4 + y / 4) % 2 == 0) ? 0.04 : -0.04
                if x >= w / 2 {
                    maskPixels[y * w + x] = 1.0
                    let isHDR = (x == w - 2 && y == h - 2)
                    srcPixels[i] = isHDR ? 1.6 : (0.65 + ripple)
                    srcPixels[i + 1] = isHDR ? 1.4 : (0.48 + ripple)
                    srcPixels[i + 2] = isHDR ? 1.2 : (0.38 + ripple)
                    srcPixels[i + 3] = 1.0
                } else {
                    maskPixels[y * w + x] = 0.0
                    srcPixels[i] = 0.25
                    srcPixels[i + 1] = 0.35
                    srcPixels[i + 2] = 0.55
                    srcPixels[i + 3] = 0.75
                }
            }
        }
        srcTex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: srcPixels, bytesPerRow: w * 16)
        coarseMaskTex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: maskPixels, bytesPerRow: w * 4)

        for cs in WorkingColorSpace.allCases {
            let refined = try engine.refineMask(
                guideTexture: srcTex,
                coarseMaskTexture: coarseMaskTex,
                config: GuidedRefineConfig(radius: 4, eps: 5e-4, colorSpace: cs)
            )
            let packedRG = try engine.packMaskRG(refinedFaceSkin: refined, bodySkinMask: nil)

            let cfg = SkinRetouchConfig(
                colorSpace: cs,
                smoothMode: .neutralGray,
                filterRadiusPx: 6.0,
                smoothStrength: 0.65,
                textureKeep: 0.7,
                skinEven: 0.3,
                skinSatEven: 0.2,
                skinShadowLift: 0.15
            )
            try engine.retouch(
                srcTexture: srcTex,
                skinMaskRGTexture: packedRG,
                dstTexture: dstTex,
                config: cfg
            )

            var outPixels = [Float](repeating: 0, count: w * h * 4)
            dstTex.getBytes(&outPixels, bytesPerRow: w * 16, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)

            // 1. Background pixel far from boundary must remain untouched (including alpha = 0.75).
            let bgIdx = (8 * w + 4) * 4
            XCTAssertEqual(outPixels[bgIdx], 0.25, accuracy: 1e-4, "Background R altered in \(cs)")
            XCTAssertEqual(outPixels[bgIdx + 3], 0.75, accuracy: 1e-4, "Background alpha altered in \(cs)")

            // 2. All outputs must be finite.
            XCTAssertTrue(outPixels.allSatisfy(\.isFinite), "Non-finite output detected in \(cs)")

            // 3. Linear modes must preserve HDR > 1.0 highlight instead of hard-clamping to 1.0.
            let hdrIdx = ((h - 2) * w + (w - 2)) * 4
            if cs != .sRGB {
                XCTAssertGreaterThan(outPixels[hdrIdx], 1.05, "HDR > 1.0 clipped in \(cs)")
            }
        }
    }

    func testMetalShaderResourcesMatchCanonicalShaders() throws {
        let packageRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // OpenSkinRetouchTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // package root

        let canonicalDir = packageRoot.appendingPathComponent("shaders/metal")
        let resourcesDir = packageRoot.appendingPathComponent("Sources/OpenSkinRetouchMetal/Resources")
        let fm = FileManager.default

        let canonicalFiles = try fm.contentsOfDirectory(atPath: canonicalDir.path)
            .filter { $0.hasSuffix(".metal") }
            .sorted()
        let resourceFiles = try fm.contentsOfDirectory(atPath: resourcesDir.path)
            .filter { $0.hasSuffix(".metal") }
            .sorted()

        XCTAssertFalse(canonicalFiles.isEmpty, "Expected .metal shaders in shaders/metal/")
        XCTAssertEqual(
            resourceFiles,
            canonicalFiles,
            "Sources/OpenSkinRetouchMetal/Resources/ must contain the exact same .metal files as shaders/metal/"
        )

        for fileName in canonicalFiles {
            let canonicalData = try Data(contentsOf: canonicalDir.appendingPathComponent(fileName))
            let resourceData = try Data(contentsOf: resourcesDir.appendingPathComponent(fileName))
            XCTAssertEqual(
                resourceData,
                canonicalData,
                "Shader resource \(fileName) is out of sync with shaders/metal/\(fileName)"
            )
        }
    }
}
