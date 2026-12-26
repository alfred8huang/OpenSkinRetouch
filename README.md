# OpenSkinRetouch

**Apache-2.0 cross-platform, 32-bit float Oklab/Oklch portrait skin retouching shaders** designed for high-resolution RAW editors (61MP–100MP) across **Vulkan (Windows / Linux / Android / macOS MoltenVK)** and **Apple Metal (iOS / macOS)**.

- **Zero proprietary or non-commercial weights**: No BiSeNet, no CelebAMask-HQ models, no 8-bit 512px neural retouching bottlenecks.
- **Single-source GLSL 450 + native Metal**: Compile `shaders/glsl/*.comp` to SPIR-V for Vulkan (Windows / Linux / Android / macOS MoltenVK) or transpile offline to `.metal` via `SPIRV-Cross`; ready-to-use native Metal shaders are also provided in `shaders/metal/`.
- **Scene-referred / wide-gamut ready**: Native support for **sRGB**, **Linear sRGB**, **Linear Display P3**, and **Linear AP1 (ACEScg)** via a `colorSpace` uniform flag, preserving negative Linear sRGB intermediates via signed cube-root LMS and preserving HDR highlights (`> 1.0`) in all linear modes.

## Pipeline Overview

1. **Coarse Semantic Skin Mask (Optional, Apache-2.0)**
   - Uses Google MediaPipe `selfie_multiclass_256x256.tflite` (Apache-2.0, 6 classes: `0=bg, 1=hair, 2=body-skin, 3=face-skin, 4=clothes, 5=others`) or an existing host person mask (e.g. Apple Vision or custom AI segmentation).
   - Run `scripts/convert_mediapipe_skin_seg.py` to export `.onnx` (for Vulkan/C++ hosts) and `.mlpackage` (for iOS/macOS Core ML). Use `build_face_body_masks_from_logits(...)` to keep `face_skin` and `body_skin` separate.
2. **Full-Frame Low-Resolution Guided Mask Refinement (`GuidedMaskRefine`)**
   - Run the 5-pass separable **Fast Guided Filter** **once on the full low-resolution guide** (e.g. 512px interactive / 1024px export) to produce a full-frame `R32Float` refined face-skin mask.
   - Optionally pack the 2-channel mask (`R = refinedFaceSkin`, `G = bodySkinAllow`, with `G = 0` when no body mask is supplied) via `guided_pack_rg.comp` / `guidedMaskPackRG` (or equivalent host packing). Do **not** feed `combined_skin` into `R`; `G` uses `strictBody` adaptive weighting.
3. **2-Pass Separable Oklab Edge-Preserving Decomposition (`skin_filter_h` + `skin_filter_v`)**
   - Decomposes skin into **high-frequency pores** (`orig - low`), **mid-frequency unevenness** (`low - macroLow`), and **low-frequency bone shading** (`macroLow`).
4. **Oklch Skin Retouching & Tone Unification (`skin_retouch`)**
   - Samples the full-frame normalized RG mask via `uvFull` (never re-stretching the full semantic mask per tile).
   - **Neutral Gray (Dodge & Burn)** or **Frequency Separation** smoothing with explicit pore retention (`textureKeep`).
   - **Oklch Hue Unification** (`skinEven`), **Luminance-Aware Saturation Unification** (`skinSatEven`), and **Low-Frequency Shadow Softening** (`skinShadowLift`).
   - **Zero-strength / zero-mask passthrough**: when `mask == 0` or all strengths are `0`, `origRGBA` (including alpha) is written verbatim without unnecessary color-space round-trips.

## Tiling Architecture & Seam Prevention

- **Recommended Mask Stage**: Always run Guided Filter once on a full-frame downscaled guide (512–1024px long edge) to produce one complete normalized `R = faceSkin, G = bodySkinAllow` texture, and sample it via `uvFull` in `skin_retouch`.
- **High-Resolution Retouch Tiling (Full-Width Horizontal Strips)**:
  - `skin_filter_h`, `skin_filter_v`, and `skin_retouch` are designed for **full-width horizontal strips** (`tileWidth == fullWidth`), stepped vertically by `tileTop` and `tileHeight`.
  - To guarantee seam-free strip boundaries, upload source strip `[srcTop, srcTop + srcHeight)` with vertical halo padding on both top and bottom of at least:
    $$\text{padY} \ge \lceil \text{filterRadiusPx} \times 2.15 \rceil + 2$$
    (matching `macroRad = max(1.5, filterRadiusPx) * 2.15`).
  - `skin_filter_h` runs over `(tileWidth, srcHeight)`; `skin_filter_v` and `skin_retouch` run over `(tileWidth, tileHeight)` using `(tileTop - srcTop) + gid.y` to index into the padded strip.

## Color Space Integration

Set `u.colorSpace` in both `GuidedRefineUniforms` and `SkinRetouchUniforms`:

| Value | Input / Output Color Space | Gamut & HDR Behavior |
| :--- | :--- | :--- |
| `0` | Gamma-encoded sRGB `[0, 1]` | Equal-L/h chroma gamut compression into `[0, 1]`, final clamp `[0, 1]` |
| `1` | Linear sRGB / Rec.709 (32-bit float) | Preserves HDR `> 1.0`; gamut check evaluated in Linear sRGB (`>= 0`) |
| `2` | Linear Display P3 (32-bit float) | Preserves negative Linear sRGB intermediates & HDR `> 1.0`; gamut check in Linear P3 (`>= 0`) |
| `3` | Linear AP1 / ACEScg (32-bit float, scene-referred) | Preserves legal scene-referred negatives & HDR `> 1.0`; no false Linear sRGB clamping |

## Uniform & Buffer ABI Contract

All structs match across C++, Swift, Metal, and Vulkan `std140` / `std430`:

- **`GuidedRefineUniforms` (32 bytes)**: `width` (`0`), `height` (`4`), `radius` (`8`), `eps` (`12`), `colorSpace` (`16`), `maskLowCut` (`20`), `maskHighCut` (`24`), `_pad0` (`28`).
- **`GuidedPackRGUniforms` (16 bytes)**: `width` (`0`), `height` (`4`), `hasBodyMask` (`8`), `_pad0` (`12`).
- **`OpenSkinRetouchUniforms` / `SkinRetouchUniforms` (96 bytes)**: `tileWidth` (`0`), `tileHeight` (`4`), `fullWidth` (`8`), `fullHeight` (`12`), `tileTop` (`16`), `srcTop` (`20`), `srcHeight` (`24`), `colorSpace` (`28`), `smoothMode` (`32`), `faceAnchorCount` (`36`), `filterRadiusPx` (`40`), `hasLowFreq` (`44`), `smoothStrength` (`48`), `textureKeep` (`52`), `skinEven` (`56`), `skinSatEven` (`60`), `skinShadowLift` (`64`), `skinRosy` (`68`), `skinTone` (`72`), `_pad0` (`76`), `refSkinChroma` (`80`, `vec4`/`float4`).
- **`FaceSkinAnchor` / `OpenFaceSkinAnchor` (32 bytes)**: `refLch` (`0`, `vec4`), `centerAndSize` (`16`, `vec4`).
- **Empty Anchor Buffer Rule**: Even when `faceAnchorCount == 0`, bind a valid 1-element (32-byte) placeholder buffer to Vulkan `binding = 6` / Metal `buffer(1)` to satisfy API validation.

## Vulkan & Metal Resource Bindings

| Pass | Vulkan (`set = 0`) | Metal | Formats & Samplers |
| :--- | :--- | :--- | :--- |
| `guided_prepare_moments` | `0`: `rgba32f` read, `1`: `sampler2D` coarseMask, `2`: `rgba32f` write, `3`: UBO (32B) | `tex(0)` read, `tex(1)` sample, `tex(2)` write, `buf(0)` | `RGBA32F` guide/moments; linear clamp-to-edge sampler for `coarseMask` |
| `guided_blur_h_rgba` | `0`: `rgba32f` read, `1`: `rgba32f` write, `2`: UBO | `tex(0)` read, `tex(1)` write, `buf(0)` | `RGBA32F` -> `RGBA32F` |
| `guided_blur_v_solve_ab` | `0`: `rgba32f` read, `1`: `rg32f` write, `2`: UBO | `tex(0)` read, `tex(1)` write, `buf(0)` | `RGBA32F` -> `RG32F` (do not downgrade to FP16) |
| `guided_blur_h_rg` | `0`: `rg32f` read, `1`: `rg32f` write, `2`: UBO | `tex(0)` read, `tex(1)` write, `buf(0)` | `RG32F` -> `RG32F` |
| `guided_blur_v_apply` | `0`: `rg32f` read, `1`: `rgba32f` read, `2`: `r32f` write, `3`: UBO | `tex(0)` read, `tex(1)` read, `tex(2)` write, `buf(0)` | `RG32F` + `RGBA32F` -> `R32F` |
| `guided_pack_rg` *(optional)* | `0`: `sampler2D` refinedFace, `1`: `sampler2D` bodyMask, `2`: `rg16f` write, `3`: UBO (16B) | `tex(0)` sample, `tex(1)` sample, `tex(2)` write, `buf(0)` | Linear clamp-to-edge sampler; bind 1×1 dummy `bodyMask` when `hasBodyMask == 0` |
| `skin_filter_h` | `0`: `sampler2D` src, `1`: `rgba32f` lowH, `2`: `rgba32f` macroH, `3`: UBO (96B) | `tex(0)` sample, `tex(1..2)` write, `buf(0)` | Linear clamp-to-edge sampler; `RGBA32F` intermediate strips |
| `skin_filter_v` | `0..2`: `sampler2D` src/lowH/macroH, `3..4`: `rgba32f` low/macro, `5`: UBO (96B) | `tex(0..2)` sample, `tex(3..4)` write, `buf(0)` | Linear clamp-to-edge sampler; `RGBA32F` tile outputs |
| `skin_retouch` | `0..3`: `sampler2D` src/low/macro/skinMaskRG, `4`: `rgba32f` dst, `5`: UBO (96B), `6`: SSBO anchors | `tex(0..3)` sample, `tex(4)` write, `buf(0)` UBO, `buf(1)` anchors | Linear clamp-to-edge sampler; `RG16F`/`RG8Unorm` mask; `RGBA32F` dst |

**Synchronization (Vulkan)**: Insert a compute-to-compute image memory barrier (`SHADER_WRITE_BIT` -> `SHADER_READ_BIT`, transitioning `GENERAL` -> `SHADER_READ_ONLY_OPTIMAL` for sampled inputs) between each dependent pass. Metal tracks read/write hazards automatically within a serial compute command encoder or across sequential encoders.

## Swift Package Manager Integration (iOS 16+ / macOS 13+)

Add `OpenSkinRetouch` as a package dependency in `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/alfred8huang/OpenSkinRetouch.git", from: "0.1.0"),
],
targets: [
    .target(
        name: "YourApp",
        dependencies: [
            .product(name: "OpenSkinRetouchCore", package: "OpenSkinRetouch"),
            .product(name: "OpenSkinRetouchMetal", package: "OpenSkinRetouch"),
        ]
    ),
]
```

Or add the repository URL directly in Xcode (**File → Add Package Dependencies…**).

### Minimal `OpenSkinRetouchMetalEngine` Usage

```swift
import Metal
import OpenSkinRetouchCore
import OpenSkinRetouchMetal

guard let device = MTLCreateSystemDefaultDevice() else {
    fatalError("Metal device unavailable")
}
let engine = try OpenSkinRetouchMetalEngine(device: device)

// 1. Refine coarse skin mask (e.g. MediaPipe face-skin probability) on a low-res guide
let refinedFaceMask = try engine.refineMask(
    guideTexture: guideTexture,          // RGBA32F / RGBA16F full-frame downscaled guide
    coarseMaskTexture: coarseMaskTex,    // R32F / R16F / R8 coarse face-skin probability
    config: GuidedRefineConfig(
        radius: 6,                       // 6 interactive / 12 export
        eps: 5e-4,
        colorSpace: .linearDisplayP3
    )
)

// 2. Pack R = refinedFaceSkin, G = bodySkinMask (0 when nil)
let skinMaskRG = try engine.packMaskRG(
    refinedFaceSkin: refinedFaceMask,
    bodySkinMask: nil
)

// 3. Run Oklab/Oklch retouching on a full frame (or padded horizontal strip via tileTop / srcTop)
let retouchConfig = SkinRetouchConfig(
    colorSpace: .linearDisplayP3,
    smoothMode: .neutralGray,
    filterRadiusPx: 8.0,
    smoothStrength: 0.6,
    textureKeep: 0.72,
    skinEven: 0.25,
    skinSatEven: 0.2,
    skinShadowLift: 0.15
)

try engine.retouch(
    srcTexture: srcTexture,
    skinMaskRGTexture: skinMaskRG,
    dstTexture: dstTexture,
    config: retouchConfig
)
```

For tiled horizontal-strip exports on large images, allocate each source strip with at least `retouchConfig.requiredVerticalHaloPx` pixels of top and bottom padding, and pass `fullWidth`, `fullHeight`, `tileTop`, and `srcTop` to `engine.retouch(...)`.

## Directory Layout

```text
OpenSkinRetouch/
├── Package.swift
├── LICENSE
├── THIRD_PARTY_NOTICES.md
├── README.md
├── Sources/
│   ├── OpenSkinRetouchCore/
│   │   └── OpenSkinRetouchTypes.swift
│   └── OpenSkinRetouchMetal/
│       ├── OpenSkinRetouchMetalEngine.swift
│       └── Resources/
│           ├── GuidedMaskRefine.metal
│           └── OpenSkinRetouch.metal
├── Tests/
│   └── OpenSkinRetouchTests/
│       └── OpenSkinRetouchTests.swift
├── shaders/
│   ├── glsl/
│   │   ├── guided_prepare_moments.comp
│   │   ├── guided_blur_h_rgba.comp
│   │   ├── guided_blur_v_solve_ab.comp
│   │   ├── guided_blur_h_rg.comp
│   │   ├── guided_blur_v_apply.comp
│   │   ├── guided_pack_rg.comp
│   │   ├── skin_filter_h.comp
│   │   ├── skin_filter_v.comp
│   │   └── skin_retouch.comp
│   └── metal/
│       ├── GuidedMaskRefine.metal
│       └── OpenSkinRetouch.metal
└── scripts/
    ├── build_shaders.sh
    └── convert_mediapipe_skin_seg.py
```

## Building Shaders & Converting Models

```bash
# 1. Verify Swift Package & Metal GPU tests
swift test

# 2. Compile Vulkan GLSL -> SPIR-V (and optionally SPIRV-Cross -> Metal)
bash scripts/build_shaders.sh

# 2. Download & convert Apache-2.0 MediaPipe selfie_multiclass_256x256
# Recommended pinned deps:
#   pip install tf2onnx==1.16.1 onnx==1.16.1 onnxruntime==1.19.2
#   pip install torch==2.4.1 onnx2torch==1.5.15 coremltools==8.0
python3 scripts/convert_mediapipe_skin_seg.py --format both
# Optionally verify SHA-256 against a known-good digest:
# python3 scripts/convert_mediapipe_skin_seg.py --format both --expected-sha256 <sha256>
```

## License & Notices

Licensed under the **Apache License, Version 2.0**. See `LICENSE` and `THIRD_PARTY_NOTICES.md`.
