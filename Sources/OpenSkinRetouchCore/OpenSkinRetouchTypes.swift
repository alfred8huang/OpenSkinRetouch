// Copyright 2026 OpenSkinRetouch Contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

/// Input/output working color space matching `u.colorSpace` across Metal and Vulkan shaders.
public enum WorkingColorSpace: UInt32, Sendable, CaseIterable {
    /// Gamma-encoded sRGB [0, 1].
    case sRGB = 0
    /// Linear sRGB / Rec.709 (32-bit float, HDR > 1.0 preserved).
    case linearSRGB = 1
    /// Linear Display P3 (32-bit float, HDR > 1.0 & wide-gamut preserved).
    case linearDisplayP3 = 2
    /// Linear AP1 / ACEScg scene-referred (32-bit float, HDR > 1.0 & legal negatives preserved).
    case linearAP1 = 3
}

/// Skin smoothing algorithm mode matching `u.smoothMode`.
public enum SmoothMode: UInt32, Sendable {
    /// Neutral Gray (Dodge & Burn) low-frequency luminance smoothing with pore preservation.
    case neutralGray = 0
    /// Classic Frequency Separation smoothing with explicit `textureKeep` high-frequency retention.
    case frequencySeparation = 1
}

/// High-level configuration for 5-pass separable Fast Guided Filter mask refinement.
public struct GuidedRefineConfig: Sendable, Equatable {
    /// Box filter half-width in pixels (recommended: 6 interactive / 12 export).
    public var radius: Int32
    /// Regularization epsilon (recommended: 5e-4).
    public var eps: Float
    /// Working color space of the guide image.
    public var colorSpace: WorkingColorSpace
    /// Optional soft lower cut (0.0 disables).
    public var maskLowCut: Float
    /// Optional soft upper cut (1.0 disables).
    public var maskHighCut: Float

    public init(
        radius: Int32 = 6,
        eps: Float = 5e-4,
        colorSpace: WorkingColorSpace = .sRGB,
        maskLowCut: Float = 0.0,
        maskHighCut: Float = 1.0
    ) {
        self.radius = radius
        self.eps = eps
        self.colorSpace = colorSpace
        self.maskLowCut = maskLowCut
        self.maskHighCut = maskHighCut
    }
}

/// High-level parameters for Oklab/Oklch portrait skin retouching.
public struct SkinRetouchConfig: Sendable, Equatable {
    public var colorSpace: WorkingColorSpace
    public var smoothMode: SmoothMode
    public var filterRadiusPx: Float
    public var smoothStrength: Float
    public var textureKeep: Float
    public var skinEven: Float
    public var skinSatEven: Float
    public var skinShadowLift: Float
    public var skinRosy: Float
    public var skinTone: Float
    public var refSkinChroma: SIMD4<Float>

    public init(
        colorSpace: WorkingColorSpace = .sRGB,
        smoothMode: SmoothMode = .neutralGray,
        filterRadiusPx: Float = 8.0,
        smoothStrength: Float = 0.0,
        textureKeep: Float = 0.72,
        skinEven: Float = 0.0,
        skinSatEven: Float = 0.0,
        skinShadowLift: Float = 0.0,
        skinRosy: Float = 0.0,
        skinTone: Float = 0.0,
        refSkinChroma: SIMD4<Float> = .zero
    ) {
        self.colorSpace = colorSpace
        self.smoothMode = smoothMode
        self.filterRadiusPx = filterRadiusPx
        self.smoothStrength = smoothStrength
        self.textureKeep = textureKeep
        self.skinEven = skinEven
        self.skinSatEven = skinSatEven
        self.skinShadowLift = skinShadowLift
        self.skinRosy = skinRosy
        self.skinTone = skinTone
        self.refSkinChroma = refSkinChroma
    }

    /// True when low-frequency Oklab decomposition (`skin_filter_h` + `skin_filter_v`) is required.
    public var needsLowFrequency: Bool {
        smoothStrength > 0.001 || skinShadowLift > 0.001 || skinEven > 0.001 || skinSatEven > 0.001
    }

    /// Minimum vertical halo padding (pixels) required above and below a horizontal strip to avoid seams.
    public var requiredVerticalHaloPx: Int {
        guard needsLowFrequency else { return 0 }
        let macroRad = max(1.5, filterRadiusPx) * 2.15
        return Int(ceil(macroRad)) + 2
    }
}

// MARK: - GPU Uniform & Buffer ABI Structs (Bit-Exact with Metal & Vulkan std140/std430)

/// 32-byte uniform block for `GuidedMaskRefine.metal` and `guided_*.comp`.
public struct GuidedRefineUniforms: Sendable {
    public var width: UInt32
    public var height: UInt32
    public var radius: Int32
    public var eps: Float
    public var colorSpace: UInt32
    public var maskLowCut: Float
    public var maskHighCut: Float
    public var _pad0: UInt32

    public init(
        width: UInt32,
        height: UInt32,
        radius: Int32,
        eps: Float,
        colorSpace: UInt32,
        maskLowCut: Float = 0.0,
        maskHighCut: Float = 1.0
    ) {
        self.width = width
        self.height = height
        self.radius = radius
        self.eps = eps
        self.colorSpace = colorSpace
        self.maskLowCut = maskLowCut
        self.maskHighCut = maskHighCut
        self._pad0 = 0
    }
}

/// 16-byte uniform block for `guidedMaskPackRG` and `guided_pack_rg.comp`.
public struct GuidedPackRGUniforms: Sendable {
    public var width: UInt32
    public var height: UInt32
    public var hasBodyMask: UInt32
    public var _pad0: UInt32

    public init(width: UInt32, height: UInt32, hasBodyMask: Bool) {
        self.width = width
        self.height = height
        self.hasBodyMask = hasBodyMask ? 1 : 0
        self._pad0 = 0
    }
}

/// 32-byte per-face Oklch skin reference anchor for `OpenSkinRetouch.metal` and `skin_retouch.comp`.
public struct OpenFaceSkinAnchor: Sendable {
    /// x = Oklch L_ref, y = C_ref, z = h_ref (rad), w = valid (0 or 1).
    public var refLch: SIMD4<Float>
    /// x = midX, y = midY, z = max(width, 0.04), w = max(height, 0.04) in normalized [0, 1] coords.
    public var centerAndSize: SIMD4<Float>

    public init(refLch: SIMD4<Float> = .zero, centerAndSize: SIMD4<Float> = .zero) {
        self.refLch = refLch
        self.centerAndSize = centerAndSize
    }
}

/// 96-byte uniform block for `OpenSkinRetouch.metal` and `skin_filter_h/v` + `skin_retouch.comp`.
public struct OpenSkinRetouchUniforms: Sendable {
    public var tileWidth: UInt32
    public var tileHeight: UInt32
    public var fullWidth: UInt32
    public var fullHeight: UInt32
    public var tileTop: Int32
    public var srcTop: Int32
    public var srcHeight: UInt32
    public var colorSpace: UInt32
    public var smoothMode: UInt32
    public var faceAnchorCount: UInt32
    public var filterRadiusPx: Float
    public var hasLowFreq: Float
    public var smoothStrength: Float
    public var textureKeep: Float
    public var skinEven: Float
    public var skinSatEven: Float
    public var skinShadowLift: Float
    public var skinRosy: Float
    public var skinTone: Float
    public var _pad0: Float
    public var refSkinChroma: SIMD4<Float>

    public init(
        tileWidth: UInt32,
        tileHeight: UInt32,
        fullWidth: UInt32,
        fullHeight: UInt32,
        tileTop: Int32,
        srcTop: Int32,
        srcHeight: UInt32,
        config: SkinRetouchConfig,
        faceAnchorCount: UInt32,
        hasLowFreq: Bool
    ) {
        self.tileWidth = tileWidth
        self.tileHeight = tileHeight
        self.fullWidth = fullWidth
        self.fullHeight = fullHeight
        self.tileTop = tileTop
        self.srcTop = srcTop
        self.srcHeight = srcHeight
        self.colorSpace = config.colorSpace.rawValue
        self.smoothMode = config.smoothMode.rawValue
        self.faceAnchorCount = faceAnchorCount
        self.filterRadiusPx = config.filterRadiusPx
        self.hasLowFreq = hasLowFreq ? 1.0 : 0.0
        self.smoothStrength = config.smoothStrength
        self.textureKeep = config.textureKeep
        self.skinEven = config.skinEven
        self.skinSatEven = config.skinSatEven
        self.skinShadowLift = config.skinShadowLift
        self.skinRosy = config.skinRosy
        self.skinTone = config.skinTone
        self._pad0 = 0
        self.refSkinChroma = config.refSkinChroma
    }
}
