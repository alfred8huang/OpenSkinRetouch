// SPDX-License-Identifier: Apache-2.0
//
// GuidedMaskRefine.metal
// Fast separable Guided Filter for refining coarse semantic skin masks
// (e.g. MediaPipe selfie_multiclass_256x256 or a host AI person mask)
// against full-resolution 32-bit float images (sRGB / Linear sRGB / Display P3 / AP1).
//
// Pipeline (5 lightweight O(r) separable passes, tile-safe):
//   1. guidedMaskPrepareMoments : (srcColor, coarseMask) -> momentsTex (I, p, I*I, I*p)
//   2. guidedBoxBlurH_RGBA      : momentsTex -> tempMomentsTex
//   3. guidedBoxBlurV_SolveAB   : tempMomentsTex -> abTex (a, b)
//   4. guidedBoxBlurH_RG        : abTex -> tempAbTex
//   5. guidedBoxBlurV_Apply     : (tempAbTex, srcColor) -> outMask (r32Float)
//
// Recommended radius: r >= ceil(tileWidth / 256.0) * 2 (e.g. 8..24 at preview).

#include <metal_stdlib>
using namespace metal;

struct GuidedRefineUniforms {
    uint  width;        // Tile / frame width in pixels
    uint  height;       // Tile / frame height in pixels
    int   radius;       // Box filter half-width in pixels
    float eps;          // Regularization epsilon (recommended: 1e-4 to 1e-3)
    uint  colorSpace;   // 0 = sRGB, 1 = Linear sRGB, 2 = Linear Display P3, 3 = Linear AP1 (ACEScg)
    float maskLowCut;   // Optional soft lower threshold (0.0 disables)
    float maskHighCut;  // Optional soft upper threshold (1.0 disables)
    uint  _pad0;        // 32-byte alignment padding
};

static inline float3 gmrSrgbToLinear(float3 c) {
    c = clamp(c, 0.0f, 1.0f);
    float3 lo = c / 12.92f;
    float3 hi = pow((c + 0.055f) / 1.055f, float3(2.4f));
    return select(hi, lo, c <= 0.04045f);
}

static inline float computePerceptualGuide(float3 rgb, uint colorSpace) {
    float3 c = (colorSpace == 0u) ? gmrSrgbToLinear(rgb) : max(rgb, float3(0.0f));
    float y;
    if (colorSpace == 3u) {
        // Linear AP1 (ACEScg scene-referred) luminance weights
        y = dot(c, float3(0.2722287f, 0.6740818f, 0.0536895f));
    } else if (colorSpace == 2u) {
        // Linear Display P3 luminance weights
        y = dot(c, float3(0.2289746f, 0.6917385f, 0.0792869f));
    } else {
        // Linear sRGB / Rec.709 luminance weights
        y = dot(c, float3(0.2126729f, 0.7151522f, 0.0721750f));
    }
    float l = pow(max(y, 0.0f), 1.0f / 3.0f);
    if (l > 1.0f) {
        l = 1.0f + (l - 1.0f) / (1.0f + (l - 1.0f));
    }
    return l;
}

kernel void guidedMaskPrepareMoments(
    texture2d<float, access::read>   srcColor   [[texture(0)]],
    texture2d<float, access::sample> coarseMask [[texture(1)]],
    texture2d<float, access::write>  momentsOut [[texture(2)]],
    constant GuidedRefineUniforms&   u          [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;

    constexpr sampler linSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));

    float I = computePerceptualGuide(srcColor.read(gid).rgb, u.colorSpace);
    float p = clamp(coarseMask.sample(linSampler, uv).r, 0.0f, 1.0f);

    momentsOut.write(float4(I, p, I * I, I * p), gid);
}

kernel void guidedBoxBlurH_RGBA(
    texture2d<float, access::read>  inTex  [[texture(0)]],
    texture2d<float, access::write> outTex [[texture(1)]],
    constant GuidedRefineUniforms&  u      [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;

    int r = max(u.radius, 1);
    int maxX = int(u.width) - 1;
    int cx = int(gid.x);
    int y = int(gid.y);

    float4 sum = float4(0.0f);
    for (int dx = -r; dx <= r; ++dx) {
        int sx = clamp(cx + dx, 0, maxX);
        sum += inTex.read(uint2(uint(sx), uint(y)));
    }
    outTex.write(sum / float(2 * r + 1), gid);
}

kernel void guidedBoxBlurV_SolveAB(
    texture2d<float, access::read>  inMoments [[texture(0)]],
    texture2d<float, access::write> abOut     [[texture(1)]],
    constant GuidedRefineUniforms&  u         [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;

    int r = max(u.radius, 1);
    int maxY = int(u.height) - 1;
    int x = int(gid.x);
    int cy = int(gid.y);

    float4 sum = float4(0.0f);
    for (int dy = -r; dy <= r; ++dy) {
        int sy = clamp(cy + dy, 0, maxY);
        sum += inMoments.read(uint2(uint(x), uint(sy)));
    }
    float4 mean = sum / float(2 * r + 1);

    float varI  = max(0.0f, mean.z - mean.x * mean.x);
    float covIp = mean.w - mean.x * mean.y;
    float eps   = max(u.eps, 1e-6f);

    float a = covIp / (varI + eps);
    float b = mean.y - a * mean.x;

    abOut.write(float4(a, b, 0.0f, 1.0f), gid);
}

kernel void guidedBoxBlurH_RG(
    texture2d<float, access::read>  inAB  [[texture(0)]],
    texture2d<float, access::write> outAB [[texture(1)]],
    constant GuidedRefineUniforms&  u     [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;

    int r = max(u.radius, 1);
    int maxX = int(u.width) - 1;
    int cx = int(gid.x);
    int y = int(gid.y);

    float2 sum = float2(0.0f);
    for (int dx = -r; dx <= r; ++dx) {
        int sx = clamp(cx + dx, 0, maxX);
        sum += inAB.read(uint2(uint(sx), uint(y))).xy;
    }
    outAB.write(float4(sum / float(2 * r + 1), 0.0f, 1.0f), gid);
}

kernel void guidedBoxBlurV_Apply(
    texture2d<float, access::read>  inAB     [[texture(0)]],
    texture2d<float, access::read>  srcColor [[texture(1)]],
    texture2d<float, access::write> outMask  [[texture(2)]],
    constant GuidedRefineUniforms&  u        [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;

    int r = max(u.radius, 1);
    int maxY = int(u.height) - 1;
    int x = int(gid.x);
    int cy = int(gid.y);

    float2 sum = float2(0.0f);
    for (int dy = -r; dy <= r; ++dy) {
        int sy = clamp(cy + dy, 0, maxY);
        sum += inAB.read(uint2(uint(x), uint(sy))).xy;
    }
    float2 meanAB = sum / float(2 * r + 1);

    float I = computePerceptualGuide(srcColor.read(gid).rgb, u.colorSpace);
    float q = clamp(meanAB.x * I + meanAB.y, 0.0f, 1.0f);

    if (u.maskHighCut > u.maskLowCut && (u.maskLowCut > 0.0f || u.maskHighCut < 1.0f)) {
        q = clamp((q - u.maskLowCut) / (u.maskHighCut - u.maskLowCut), 0.0f, 1.0f);
    }

    outMask.write(float4(q, 0.0f, 0.0f, 1.0f), gid);
}

struct GuidedPackRGUniforms {
    uint width;        // Output RG mask width
    uint height;       // Output RG mask height
    uint hasBodyMask;  // 0 = G defaults to 0.0; 1 = sample bodySkinMask.r into G
    uint _pad0;        // 16-byte alignment padding
};

// Optional lightweight pass: packs R = refinedFaceSkin and G = bodySkinAllow (0 when absent)
// into a 2-channel mask texture consumed by openSkinRetouch without altering R32Float Guided Filter compatibility.
kernel void guidedMaskPackRG(
    texture2d<float, access::sample> refinedFaceSkin [[texture(0)]],
    texture2d<float, access::sample> bodySkinMask    [[texture(1)]],
    texture2d<float, access::write>  outMaskRG       [[texture(2)]],
    constant GuidedPackRGUniforms&   u               [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;

    constexpr sampler linSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));

    float faceSkin = clamp(refinedFaceSkin.sample(linSampler, uv).r, 0.0f, 1.0f);
    float bodySkin = (u.hasBodyMask != 0u)
        ? clamp(bodySkinMask.sample(linSampler, uv).r, 0.0f, 1.0f)
        : 0.0f;

    outMaskRG.write(float4(faceSkin, bodySkin, 0.0f, 1.0f), gid);
}
