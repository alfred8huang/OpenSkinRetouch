// Copyright 2026 OpenSkinRetouch Contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import OpenSkinRetouchCore

public enum OpenSkinRetouchMetalError: Error, LocalizedError {
    case missingShaderResource(String)
    case missingKernelFunction(String)
    case commandQueueUnavailable
    case commandBufferFailed
    case textureAllocationFailed(width: Int, height: Int, pixelFormat: MTLPixelFormat)
    case invalidDimensions(width: Int, height: Int)

    public var errorDescription: String? {
        switch self {
        case .missingShaderResource(let name): return "Missing Metal shader resource: \(name)"
        case .missingKernelFunction(let name): return "Missing Metal compute kernel: \(name)"
        case .commandQueueUnavailable: return "Failed to create MTLCommandQueue"
        case .commandBufferFailed: return "Metal command buffer creation or execution failed"
        case .textureAllocationFailed(let w, let h, let fmt):
            return "Failed to allocate Metal texture \(w)x\(h) format=\(fmt.rawValue)"
        case .invalidDimensions(let w, let h):
            return "Invalid texture dimensions: \(w)x\(h)"
        }
    }
}

/// Standalone, zero-UI Apple Metal execution engine for OpenSkinRetouch.
///
/// Compiles and dispatches:
/// - 5-pass separable Fast Guided Filter (`GuidedMaskRefine.metal`) with `.rg32Float` intermediate AB buffers
/// - Optional RG mask packing (`guidedMaskPackRG`)
/// - 2-pass separable Oklab decomposition (`openSkinFilterH`, `openSkinFilterV`) + Oklch retouching (`openSkinRetouch`)
public final class OpenSkinRetouchMetalEngine {
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue

    private let prepareMomentsPSO: MTLComputePipelineState
    private let boxBlurH_RGBAPSO: MTLComputePipelineState
    private let boxBlurV_SolveABPSO: MTLComputePipelineState
    private let boxBlurH_RGPSO: MTLComputePipelineState
    private let boxBlurV_ApplyPSO: MTLComputePipelineState
    private let packRGPSO: MTLComputePipelineState

    private let skinFilterHPSO: MTLComputePipelineState
    private let skinFilterVPSO: MTLComputePipelineState
    private let skinRetouchPSO: MTLComputePipelineState

    public convenience init(device: MTLDevice, commandQueue: MTLCommandQueue? = nil) throws {
        let guidedSource = try Self.loadShaderResource(named: "GuidedMaskRefine")
        let retouchSource = try Self.loadShaderResource(named: "OpenSkinRetouch")
        try self.init(
            device: device,
            commandQueue: commandQueue,
            guidedShaderSource: guidedSource,
            retouchShaderSource: retouchSource
        )
    }

    public init(
        device: MTLDevice,
        commandQueue: MTLCommandQueue? = nil,
        guidedShaderSource: String,
        retouchShaderSource: String
    ) throws {
        self.device = device
        guard let queue = commandQueue ?? device.makeCommandQueue() else {
            throw OpenSkinRetouchMetalError.commandQueueUnavailable
        }
        self.commandQueue = queue

        let guidedLib = try device.makeLibrary(source: guidedShaderSource, options: nil)
        let retouchLib = try device.makeLibrary(source: retouchShaderSource, options: nil)

        self.prepareMomentsPSO = try Self.makePipeline(library: guidedLib, name: "guidedMaskPrepareMoments", device: device)
        self.boxBlurH_RGBAPSO = try Self.makePipeline(library: guidedLib, name: "guidedBoxBlurH_RGBA", device: device)
        self.boxBlurV_SolveABPSO = try Self.makePipeline(library: guidedLib, name: "guidedBoxBlurV_SolveAB", device: device)
        self.boxBlurH_RGPSO = try Self.makePipeline(library: guidedLib, name: "guidedBoxBlurH_RG", device: device)
        self.boxBlurV_ApplyPSO = try Self.makePipeline(library: guidedLib, name: "guidedBoxBlurV_Apply", device: device)
        self.packRGPSO = try Self.makePipeline(library: guidedLib, name: "guidedMaskPackRG", device: device)

        self.skinFilterHPSO = try Self.makePipeline(library: retouchLib, name: "openSkinFilterH", device: device)
        self.skinFilterVPSO = try Self.makePipeline(library: retouchLib, name: "openSkinFilterV", device: device)
        self.skinRetouchPSO = try Self.makePipeline(library: retouchLib, name: "openSkinRetouch", device: device)
    }

    /// Runs the 5-pass separable Fast Guided Filter on `guideTexture` + `coarseMaskTexture`
    /// and returns a refined `R32Float` mask texture at the guide resolution.
    public func refineMask(
        guideTexture: MTLTexture,
        coarseMaskTexture: MTLTexture,
        config: GuidedRefineConfig
    ) throws -> MTLTexture {
        let w = guideTexture.width
        let h = guideTexture.height
        guard w > 0, h > 0 else { throw OpenSkinRetouchMetalError.invalidDimensions(width: w, height: h) }

        let momentsA = try makeTexture(width: w, height: h, pixelFormat: .rgba32Float, usage: [.shaderRead, .shaderWrite])
        let momentsB = try makeTexture(width: w, height: h, pixelFormat: .rgba32Float, usage: [.shaderRead, .shaderWrite])
        let abA = try makeTexture(width: w, height: h, pixelFormat: .rg32Float, usage: [.shaderRead, .shaderWrite])
        let abB = try makeTexture(width: w, height: h, pixelFormat: .rg32Float, usage: [.shaderRead, .shaderWrite])
        let outMask = try makeTexture(width: w, height: h, pixelFormat: .r32Float, usage: [.shaderRead, .shaderWrite])

        var uniforms = GuidedRefineUniforms(
            width: UInt32(w),
            height: UInt32(h),
            radius: max(1, config.radius),
            eps: config.eps,
            colorSpace: config.colorSpace.rawValue,
            maskLowCut: config.maskLowCut,
            maskHighCut: config.maskHighCut
        )

        guard let cmd = commandQueue.makeCommandBuffer() else {
            throw OpenSkinRetouchMetalError.commandBufferFailed
        }

        // Pass 1: Prepare moments (I, p, I*I, I*p)
        try encodeCompute(cmd: cmd, pso: prepareMomentsPSO, width: w, height: h) { enc in
            enc.setTexture(guideTexture, index: 0)
            enc.setTexture(coarseMaskTexture, index: 1)
            enc.setTexture(momentsA, index: 2)
            enc.setBytes(&uniforms, length: MemoryLayout<GuidedRefineUniforms>.stride, index: 0)
        }
        // Pass 2: Horizontal box blur on moments (RGBA32F)
        try encodeCompute(cmd: cmd, pso: boxBlurH_RGBAPSO, width: w, height: h) { enc in
            enc.setTexture(momentsA, index: 0)
            enc.setTexture(momentsB, index: 1)
            enc.setBytes(&uniforms, length: MemoryLayout<GuidedRefineUniforms>.stride, index: 0)
        }
        // Pass 3: Vertical box blur + solve (a, b) into RG32F
        try encodeCompute(cmd: cmd, pso: boxBlurV_SolveABPSO, width: w, height: h) { enc in
            enc.setTexture(momentsB, index: 0)
            enc.setTexture(abA, index: 1)
            enc.setBytes(&uniforms, length: MemoryLayout<GuidedRefineUniforms>.stride, index: 0)
        }
        // Pass 4: Horizontal box blur on (a, b) (RG32F)
        try encodeCompute(cmd: cmd, pso: boxBlurH_RGPSO, width: w, height: h) { enc in
            enc.setTexture(abA, index: 0)
            enc.setTexture(abB, index: 1)
            enc.setBytes(&uniforms, length: MemoryLayout<GuidedRefineUniforms>.stride, index: 0)
        }
        // Pass 5: Vertical box blur + apply q = meanA * I + meanB
        try encodeCompute(cmd: cmd, pso: boxBlurV_ApplyPSO, width: w, height: h) { enc in
            enc.setTexture(abB, index: 0)
            enc.setTexture(guideTexture, index: 1)
            enc.setTexture(outMask, index: 2)
            enc.setBytes(&uniforms, length: MemoryLayout<GuidedRefineUniforms>.stride, index: 0)
        }

        cmd.commit()
        cmd.waitUntilCompleted()
        if cmd.error != nil {
            throw OpenSkinRetouchMetalError.commandBufferFailed
        }
        return outMask
    }

    /// Packs `R = refinedFaceSkin` and `G = bodySkinMask ?? 0` into an `RG16Float` (or custom) mask texture.
    public func packMaskRG(
        refinedFaceSkin: MTLTexture,
        bodySkinMask: MTLTexture? = nil,
        pixelFormat: MTLPixelFormat = .rg16Float
    ) throws -> MTLTexture {
        let w = refinedFaceSkin.width
        let h = refinedFaceSkin.height
        guard w > 0, h > 0 else { throw OpenSkinRetouchMetalError.invalidDimensions(width: w, height: h) }

        let outRG = try makeTexture(width: w, height: h, pixelFormat: pixelFormat, usage: [.shaderRead, .shaderWrite])
        var uniforms = GuidedPackRGUniforms(
            width: UInt32(w),
            height: UInt32(h),
            hasBodyMask: bodySkinMask != nil
        )

        guard let cmd = commandQueue.makeCommandBuffer() else {
            throw OpenSkinRetouchMetalError.commandBufferFailed
        }
        try encodeCompute(cmd: cmd, pso: packRGPSO, width: w, height: h) { enc in
            enc.setTexture(refinedFaceSkin, index: 0)
            enc.setTexture(bodySkinMask ?? refinedFaceSkin, index: 1)
            enc.setTexture(outRG, index: 2)
            enc.setBytes(&uniforms, length: MemoryLayout<GuidedPackRGUniforms>.stride, index: 0)
        }
        cmd.commit()
        cmd.waitUntilCompleted()
        if cmd.error != nil {
            throw OpenSkinRetouchMetalError.commandBufferFailed
        }
        return outRG
    }

    /// Runs the Oklab/Oklch retouching pipeline on a full image or horizontal strip texture.
    ///
    /// - Parameters:
    ///   - srcTexture: Source image or padded horizontal strip (`RGBA32Float` or `RGBA16Float`).
    ///   - skinMaskRGTexture: Full-frame normalized mask (`R = faceSkin`, `G = bodySkinAllow`).
    ///   - dstTexture: Destination output texture of size `(tileWidth, tileHeight)`.
    ///   - fullWidth: Full frame width in pixels (defaults to `srcTexture.width`).
    ///   - fullHeight: Full frame height in pixels (defaults to `srcTexture.height`).
    ///   - tileTop: Vertical pixel offset of `dstTexture` in the full frame (0 for full-frame).
    ///   - srcTop: Vertical pixel offset of `srcTexture` in the full frame (0 for full-frame).
    ///   - config: Retouching parameters.
    ///   - faceAnchors: Optional per-face Oklch anchors; when empty, a valid 32-byte placeholder buffer is bound automatically.
    public func retouch(
        srcTexture: MTLTexture,
        skinMaskRGTexture: MTLTexture,
        dstTexture: MTLTexture,
        fullWidth: Int? = nil,
        fullHeight: Int? = nil,
        tileTop: Int = 0,
        srcTop: Int = 0,
        config: SkinRetouchConfig,
        faceAnchors: [OpenFaceSkinAnchor] = []
    ) throws {
        let tileW = dstTexture.width
        let tileH = dstTexture.height
        let srcH = srcTexture.height
        let fw = fullWidth ?? tileW
        let fh = fullHeight ?? tileH
        guard tileW > 0, tileH > 0, srcH > 0, fw > 0, fh > 0 else {
            throw OpenSkinRetouchMetalError.invalidDimensions(width: tileW, height: tileH)
        }

        let needLowFreq = config.needsLowFrequency
        var uniforms = OpenSkinRetouchUniforms(
            tileWidth: UInt32(tileW),
            tileHeight: UInt32(tileH),
            fullWidth: UInt32(fw),
            fullHeight: UInt32(fh),
            tileTop: Int32(tileTop),
            srcTop: Int32(srcTop),
            srcHeight: UInt32(srcH),
            config: config,
            faceAnchorCount: UInt32(faceAnchors.count),
            hasLowFreq: needLowFreq
        )

        let lowTex: MTLTexture
        let macroTex: MTLTexture
        let lowHTex: MTLTexture?
        let macroHTex: MTLTexture?
        if needLowFreq {
            lowHTex = try makeTexture(width: tileW, height: srcH, pixelFormat: .rgba16Float, usage: [.shaderRead, .shaderWrite])
            macroHTex = try makeTexture(width: tileW, height: srcH, pixelFormat: .rgba16Float, usage: [.shaderRead, .shaderWrite])
            lowTex = try makeTexture(width: tileW, height: tileH, pixelFormat: .rgba16Float, usage: [.shaderRead, .shaderWrite])
            macroTex = try makeTexture(width: tileW, height: tileH, pixelFormat: .rgba16Float, usage: [.shaderRead, .shaderWrite])
        } else {
            lowHTex = nil
            macroHTex = nil
            lowTex = srcTexture
            macroTex = srcTexture
        }

        // ABI rule: always bind at least 1 valid 32-byte anchor element even when faceAnchorCount == 0.
        let anchorPayload = faceAnchors.isEmpty ? [OpenFaceSkinAnchor()] : faceAnchors
        guard let anchorBuf = device.makeBuffer(
            bytes: anchorPayload,
            length: anchorPayload.count * MemoryLayout<OpenFaceSkinAnchor>.stride,
            options: .storageModeShared
        ) else {
            throw OpenSkinRetouchMetalError.commandBufferFailed
        }

        guard let cmd = commandQueue.makeCommandBuffer() else {
            throw OpenSkinRetouchMetalError.commandBufferFailed
        }

        if needLowFreq, let lowH = lowHTex, let macroH = macroHTex {
            try encodeCompute(cmd: cmd, pso: skinFilterHPSO, width: tileW, height: srcH) { enc in
                enc.setTexture(srcTexture, index: 0)
                enc.setTexture(lowH, index: 1)
                enc.setTexture(macroH, index: 2)
                enc.setBytes(&uniforms, length: MemoryLayout<OpenSkinRetouchUniforms>.stride, index: 0)
            }
            try encodeCompute(cmd: cmd, pso: skinFilterVPSO, width: tileW, height: tileH) { enc in
                enc.setTexture(srcTexture, index: 0)
                enc.setTexture(lowH, index: 1)
                enc.setTexture(macroH, index: 2)
                enc.setTexture(lowTex, index: 3)
                enc.setTexture(macroTex, index: 4)
                enc.setBytes(&uniforms, length: MemoryLayout<OpenSkinRetouchUniforms>.stride, index: 0)
            }
        }

        try encodeCompute(cmd: cmd, pso: skinRetouchPSO, width: tileW, height: tileH) { enc in
            enc.setTexture(srcTexture, index: 0)
            enc.setTexture(lowTex, index: 1)
            enc.setTexture(macroTex, index: 2)
            enc.setTexture(skinMaskRGTexture, index: 3)
            enc.setTexture(dstTexture, index: 4)
            enc.setBytes(&uniforms, length: MemoryLayout<OpenSkinRetouchUniforms>.stride, index: 0)
            enc.setBuffer(anchorBuf, offset: 0, index: 1)
        }

        cmd.commit()
        cmd.waitUntilCompleted()
        if cmd.error != nil {
            throw OpenSkinRetouchMetalError.commandBufferFailed
        }
    }

    // MARK: - Helpers

    private static func loadShaderResource(named name: String) throws -> String {
        #if SWIFT_PACKAGE
        let bundle = Bundle.module
        #else
        let bundle = Bundle(for: OpenSkinRetouchMetalEngine.self)
        #endif
        guard let url = bundle.url(forResource: name, withExtension: "metal") else {
            throw OpenSkinRetouchMetalError.missingShaderResource("\(name).metal")
        }
        return try String(contentsOf: url, encoding: .utf8)
    }

    private static func makePipeline(library: MTLLibrary, name: String, device: MTLDevice) throws -> MTLComputePipelineState {
        guard let fn = library.makeFunction(name: name) else {
            throw OpenSkinRetouchMetalError.missingKernelFunction(name)
        }
        return try device.makeComputePipelineState(function: fn)
    }

    private func makeTexture(
        width: Int,
        height: Int,
        pixelFormat: MTLPixelFormat,
        usage: MTLTextureUsage
    ) throws -> MTLTexture {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat,
            width: width,
            height: height,
            mipmapped: false
        )
        desc.usage = usage
        desc.storageMode = .private
        guard let tex = device.makeTexture(descriptor: desc) else {
            throw OpenSkinRetouchMetalError.textureAllocationFailed(width: width, height: height, pixelFormat: pixelFormat)
        }
        return tex
    }

    private func encodeCompute(
        cmd: MTLCommandBuffer,
        pso: MTLComputePipelineState,
        width: Int,
        height: Int,
        bind: (MTLComputeCommandEncoder) -> Void
    ) throws {
        guard let enc = cmd.makeComputeCommandEncoder() else {
            throw OpenSkinRetouchMetalError.commandBufferFailed
        }
        enc.setComputePipelineState(pso)
        bind(enc)
        let tgW = min(16, pso.threadExecutionWidth)
        let tgH = max(1, min(16, pso.maxTotalThreadsPerThreadgroup / max(1, tgW)))
        let threadsPerGroup = MTLSize(width: tgW, height: tgH, depth: 1)
        let threadgroups = MTLSize(
            width: (width + tgW - 1) / tgW,
            height: (height + tgH - 1) / tgH,
            depth: 1
        )
        enc.dispatchThreadgroups(threadgroups, threadsPerThreadgroup: threadsPerGroup)
        enc.endEncoding()
    }
}
