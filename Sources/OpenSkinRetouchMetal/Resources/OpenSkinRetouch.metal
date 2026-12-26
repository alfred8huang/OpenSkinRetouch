// SPDX-License-Identifier: Apache-2.0
//
// OpenSkinRetouch.metal
// Standalone Apache-2.0 Metal implementation of 2-pass separable Oklab skin decomposition
// and Oklch hue/saturation/shadow retouching.
// Supports sRGB (0), Linear sRGB (1), Linear Display P3 (2), and Linear AP1 / ACEScg (3).

#include <metal_stdlib>
using namespace metal;

struct OpenFaceSkinAnchor {
    float4 refLch;         // x = Oklch L_ref, y = C_ref, z = h_ref (rad), w = valid (0 or 1)
    float4 centerAndSize;  // x = midX, y = midY, z = max(width, 0.04), w = max(height, 0.04)
};

struct OpenSkinRetouchUniforms {
    uint   tileWidth;
    uint   tileHeight;
    uint   fullWidth;
    uint   fullHeight;
    int    tileTop;
    int    srcTop;
    uint   srcHeight;
    uint   colorSpace;     // 0 = sRGB, 1 = Linear sRGB, 2 = Linear Display P3, 3 = Linear AP1
    uint   smoothMode;     // 0 = neutralGray, 1 = frequencySeparation
    uint   faceAnchorCount;
    float  filterRadiusPx;
    float  hasLowFreq;
    float  smoothStrength;
    float  textureKeep;
    float  skinEven;
    float  skinSatEven;
    float  skinShadowLift;
    float  skinRosy;
    float  skinTone;
    float  _pad0;
    float4 refSkinChroma;
};

static inline float3 osrSrgbToLinear(float3 c) {
    c = clamp(c, 0.0f, 1.0f);
    float3 lo = c / 12.92f;
    float3 hi = pow((c + 0.055f) / 1.055f, float3(2.4f));
    return select(hi, lo, c <= 0.04045f);
}

static inline float3 osrLinearToSrgb(float3 c) {
    c = max(c, float3(0.0f));
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(c, float3(1.0f / 2.4f)) - 0.055f;
    return clamp(select(hi, lo, c <= 0.0031308f), 0.0f, 1.0f);
}

static inline float3 osrToLinearSrgb(float3 c, uint cs) {
    if (cs == 0u) return osrSrgbToLinear(c);
    if (cs == 2u) {
        return float3(
             1.2249402f * c.r - 0.2249402f * c.g,
            -0.0420570f * c.r + 1.0420570f * c.g,
            -0.0196376f * c.r - 0.0786360f * c.g + 1.0982736f * c.b
        );
    }
    if (cs == 3u) {
        return float3(
             1.7050510f * c.r - 0.6217921f * c.g - 0.0832589f * c.b,
            -0.1302564f * c.r + 1.1408047f * c.g - 0.0105483f * c.b,
            -0.0240034f * c.r - 0.1289690f * c.g + 1.1529723f * c.b
        );
    }
    return c;
}

static inline float3 osrFromLinearSrgb(float3 lin, uint cs) {
    if (cs == 0u) return osrLinearToSrgb(lin);
    if (cs == 2u) {
        return float3(
             0.8224620f * lin.r + 0.1775380f * lin.g,
             0.0331942f * lin.r + 0.9668058f * lin.g,
             0.0170826f * lin.r + 0.0723974f * lin.g + 0.9105199f * lin.b
        );
    }
    if (cs == 3u) {
        return float3(
             0.6130974f * lin.r + 0.3395231f * lin.g + 0.0473795f * lin.b,
             0.0701937f * lin.r + 0.9163539f * lin.g + 0.0134524f * lin.b,
             0.0206156f * lin.r + 0.1095698f * lin.g + 0.8698146f * lin.b
        );
    }
    return lin;
}

static inline float osrSignedCbrt(float v) {
    return (v == 0.0f) ? 0.0f : (sign(v) * pow(abs(v), 1.0f / 3.0f));
}

static inline float3 osrLinearSrgbToOklab(float3 lin) {
    float l = 0.4122214708f * lin.r + 0.5363325363f * lin.g + 0.0514459929f * lin.b;
    float m = 0.2119034982f * lin.r + 0.6806995451f * lin.g + 0.1073969566f * lin.b;
    float s = 0.0883024619f * lin.r + 0.2817188376f * lin.g + 0.6299787005f * lin.b;
    float l_ = osrSignedCbrt(l);
    float m_ = osrSignedCbrt(m);
    float s_ = osrSignedCbrt(s);
    return float3(
        0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_,
        1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_,
        0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_
    );
}

static inline float3 osrOklabToLinearSrgb(float3 lab) {
    float l_ = lab.x + 0.3963377774f * lab.y + 0.2158037573f * lab.z;
    float m_ = lab.x - 0.1055613458f * lab.y - 0.0638541728f * lab.z;
    float s_ = lab.x - 0.0894841775f * lab.y - 1.2914855480f * lab.z;
    float l = l_ * l_ * l_;
    float m = m_ * m_ * m_;
    float s = s_ * s_ * s_;
    return float3(
         4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s,
        -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s,
        -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s
    );
}

static inline float3 osrOklabToOutput(float3 lab, uint cs) {
    float3 lin = osrOklabToLinearSrgb(lab);
    if (cs == 3u) {
        // Scene-referred Linear AP1 (ACEScg): preserve legal negative values and HDR (>1.0) headroom.
        return osrFromLinearSrgb(lin, 3u);
    }
    if (cs == 0u) {
        // Bounded gamma sRGB: gamut-compress chroma at constant L/h into [0, 1].
        if (any(lin < 0.0f) || any(lin > 1.0f)) {
            float lo = 0.0f;
            float hi = 1.0f;
            for (int i = 0; i < 8; ++i) {
                float mid = 0.5f * (lo + hi);
                float3 cand = osrOklabToLinearSrgb(float3(lab.x, lab.y * mid, lab.z * mid));
                if (all(cand >= 0.0f) && all(cand <= 1.0f)) lo = mid; else hi = mid;
            }
            lin = osrOklabToLinearSrgb(float3(lab.x, lab.y * lo, lab.z * lo));
        }
        return osrLinearToSrgb(lin);
    }
    // Linear sRGB (1) and Linear Display P3 (2): evaluate gamut in the target space and preserve HDR >1.0.
    float3 target = osrFromLinearSrgb(lin, cs);
    if (any(target < -1e-5f)) {
        float lo = 0.0f;
        float hi = 1.0f;
        for (int i = 0; i < 8; ++i) {
            float mid = 0.5f * (lo + hi);
            float3 candTarget = osrFromLinearSrgb(
                osrOklabToLinearSrgb(float3(lab.x, lab.y * mid, lab.z * mid)),
                cs
            );
            if (all(candTarget >= -1e-5f)) lo = mid; else hi = mid;
        }
        target = osrFromLinearSrgb(
            osrOklabToLinearSrgb(float3(lab.x, lab.y * lo, lab.z * lo)),
            cs
        );
    }
    return max(target, float3(0.0f));
}

static inline float3 osrOklabToOklch(float3 lab) {
    float C = sqrt(lab.y * lab.y + lab.z * lab.z);
    float h = (C > 1e-5f) ? atan2(lab.z, lab.y) : 0.0f;
    return float3(lab.x, C, h);
}

static inline float3 osrOklchToOklab(float3 lch) {
    return float3(lch.x, lch.y * cos(lch.z), lch.y * sin(lch.z));
}

static inline float osrWrapAnglePi(float a) {
    const float PI = 3.14159265f;
    const float TWO_PI = 6.28318531f;
    a = fmod(a + PI, TWO_PI);
    if (a < 0.0f) a += TWO_PI;
    return a - PI;
}

static inline float osrSkinChromaWeightSrgb(float3 rgb) {
    float3 c = clamp(rgb, 0.0f, 1.0f);
    float y  =  0.2990f * c.r + 0.5870f * c.g + 0.1140f * c.b;
    float cb = -0.1687f * c.r - 0.3313f * c.g + 0.5000f * c.b + 0.5f;
    float cr =  0.5000f * c.r - 0.4187f * c.g - 0.0813f * c.b + 0.5f;
    float wY  = smoothstep(0.025f, 0.11f, y) * (1.0f - smoothstep(0.99f, 1.08f, y));
    float wCb = smoothstep(0.30f, 0.37f, cb) * (1.0f - smoothstep(0.52f, 0.58f, cb));
    float wCr = smoothstep(0.49f, 0.535f, cr) * (1.0f - smoothstep(0.73f, 0.80f, cr));
    float specRelax = smoothstep(0.72f, 0.92f, y);
    float warmBias = mix(smoothstep(-0.05f, 0.025f, c.r - c.b), 1.0f, specRelax);
    return clamp(wY * wCb * wCr * warmBias, 0.0f, 1.0f);
}

static inline float osrAdaptiveSkinWeight(float3 col, float4 refLch, uint cs, bool strictBody) {
    float3 linSrgb = osrToLinearSrgb(col, cs);
    float ycbcrW = osrSkinChromaWeightSrgb(osrLinearToSrgb(linSrgb));
    if (refLch.w < 0.5f) return strictBody ? 0.0f : ycbcrW;

    float3 lch = osrOklabToOklch(osrLinearSrgbToOklab(linSrgb));
    float dh = abs(osrWrapAnglePi(lch.z - refLch.z));
    float dC = abs(lch.y - refLch.y);
    float dL = abs(lch.x - refLch.x);

    if (strictBody) {
        float wL = smoothstep(0.18f, 0.30f, lch.x) * (1.0f - smoothstep(0.95f, 1.05f, lch.x))
                 * (1.0f - smoothstep(0.28f, 0.48f, dL));
        float wH = 1.0f - smoothstep(0.18f, 0.42f, dh);
        float wC = smoothstep(0.014f, 0.032f, lch.y) * (1.0f - smoothstep(0.055f, 0.115f, dC));
        return clamp(wL * wH * wC * smoothstep(0.15f, 0.55f, ycbcrW), 0.0f, 1.0f);
    } else {
        float specRelax = smoothstep(0.76f, 0.94f, lch.x);
        float wL = smoothstep(0.08f, 0.20f, lch.x);
        float wH = mix(1.0f - smoothstep(0.32f, 0.72f, dh), 1.0f, specRelax);
        float wC = mix(1.0f - smoothstep(0.085f, 0.175f, dC), 1.0f, specRelax);
        return max(ycbcrW, clamp(wL * wH * wC, 0.0f, 1.0f) * 0.92f);
    }
}

static inline float4 osrResolveSkinAnchor(
    float2 uvFull,
    constant OpenFaceSkinAnchor *anchors,
    uint count,
    float4 fallbackRef
) {
    if (count == 0u) return fallbackRef;
    if (count == 1u) return anchors[0].refLch;
    float bestD2 = 1e9f;
    float4 bestRef = float4(0.0f);
    for (uint i = 0u; i < count; ++i) {
        OpenFaceSkinAnchor a = anchors[i];
        float dx = (uvFull.x - a.centerAndSize.x) / max(a.centerAndSize.z, 0.04f);
        float dy = (uvFull.y - a.centerAndSize.y) / max(a.centerAndSize.w, 0.04f);
        float dyEff = (dy > 0.0f) ? (dy * 0.55f) : dy;
        float d2 = dx * dx + dyEff * dyEff;
        if (d2 < bestD2) {
            bestD2 = d2;
            bestRef = a.refLch;
        }
    }
    return bestRef;
}

kernel void openSkinFilterH(
    texture2d<float, access::sample> srcTex       [[texture(0)]],
    texture2d<float, access::write>  dstLowHTex   [[texture(1)]],
    texture2d<float, access::write>  dstMacroHTex [[texture(2)]],
    constant OpenSkinRetouchUniforms &u           [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= u.tileWidth || gid.y >= u.srcHeight) return;

    constexpr sampler linSamp(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 texel = float2(1.0f / float(u.tileWidth), 1.0f / float(u.srcHeight));
    float2 uv = float2((float(gid.x) + 0.5f) * texel.x, (float(gid.y) + 0.5f) * texel.y);
    float3 center = srcTex.sample(linSamp, uv).rgb;
    float3 centerLab = osrLinearSrgbToOklab(osrToLinearSrgb(center, u.colorSpace));

    float rad = max(1.5f, u.filterRadiusPx);
    float stepLow = rad / 5.0f;
    float invSpaceLow = 1.0f / (2.0f * (rad * 0.55f) * (rad * 0.55f));
    float invLabLow = 1.0f / (2.0f * 0.072f * 0.072f);

    float3 lowAcc = center;
    float lowWSum = 1.0f;
    for (int k = -5; k <= 5; ++k) {
        if (k == 0) continue;
        float dx = float(k) * stepLow;
        float2 sUV = clamp(uv + float2(dx * texel.x, 0.0f), float2(0.0f), float2(1.0f));
        float3 sCol = srcTex.sample(linSamp, sUV).rgb;
        float3 dLab = osrLinearSrgbToOklab(osrToLinearSrgb(sCol, u.colorSpace)) - centerLab;
        float labDist2 = dLab.x * dLab.x + 1.96f * (dLab.y * dLab.y + dLab.z * dLab.z);
        float w = exp(-(dx * dx) * invSpaceLow - labDist2 * invLabLow);
        lowAcc += sCol * w;
        lowWSum += w;
    }
    dstLowHTex.write(float4(lowAcc / max(lowWSum, 1e-5f), 1.0f), gid);

    float macroRad = rad * 2.15f;
    float stepMacro = macroRad / 6.0f;
    float invSpaceMacro = 1.0f / (2.0f * (macroRad * 0.58f) * (macroRad * 0.58f));
    float invLabMacro = 1.0f / (2.0f * 0.135f * 0.135f);

    float3 macroAcc = center;
    float macroWSum = 1.0f;
    for (int k = -6; k <= 6; ++k) {
        if (k == 0) continue;
        float dx = float(k) * stepMacro;
        float2 sUV = clamp(uv + float2(dx * texel.x, 0.0f), float2(0.0f), float2(1.0f));
        float3 sCol = srcTex.sample(linSamp, sUV).rgb;
        float3 dLab = osrLinearSrgbToOklab(osrToLinearSrgb(sCol, u.colorSpace)) - centerLab;
        float labDist2 = dLab.x * dLab.x + 1.96f * (dLab.y * dLab.y + dLab.z * dLab.z);
        float w = exp(-(dx * dx) * invSpaceMacro - labDist2 * invLabMacro);
        macroAcc += sCol * w;
        macroWSum += w;
    }
    dstMacroHTex.write(float4(macroAcc / max(macroWSum, 1e-5f), 1.0f), gid);
}

kernel void openSkinFilterV(
    texture2d<float, access::sample> srcTex      [[texture(0)]],
    texture2d<float, access::sample> lowHTex     [[texture(1)]],
    texture2d<float, access::sample> macroHTex   [[texture(2)]],
    texture2d<float, access::write>  dstLowTex   [[texture(3)]],
    texture2d<float, access::write>  dstMacroTex [[texture(4)]],
    constant OpenSkinRetouchUniforms &u          [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= u.tileWidth || gid.y >= u.tileHeight) return;

    constexpr sampler linSamp(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 texel = float2(1.0f / float(u.tileWidth), 1.0f / float(u.srcHeight));
    float srcY = float((u.tileTop - u.srcTop) + int(gid.y)) + 0.5f;
    float2 uv = float2((float(gid.x) + 0.5f) * texel.x, srcY * texel.y);

    float3 centerLab = osrLinearSrgbToOklab(osrToLinearSrgb(srcTex.sample(linSamp, uv).rgb, u.colorSpace));
    float3 centerLowH = lowHTex.sample(linSamp, uv).rgb;
    float3 centerMacroH = macroHTex.sample(linSamp, uv).rgb;

    float rad = max(1.5f, u.filterRadiusPx);
    float stepLow = rad / 5.0f;
    float invSpaceLow = 1.0f / (2.0f * (rad * 0.55f) * (rad * 0.55f));
    float invLabLow = 1.0f / (2.0f * 0.072f * 0.072f);

    float3 lowAcc = centerLowH;
    float lowWSum = 1.0f;
    for (int k = -5; k <= 5; ++k) {
        if (k == 0) continue;
        float dy = float(k) * stepLow;
        float2 sUV = clamp(uv + float2(0.0f, dy * texel.y), float2(0.0f), float2(1.0f));
        float3 dLab = osrLinearSrgbToOklab(osrToLinearSrgb(srcTex.sample(linSamp, sUV).rgb, u.colorSpace)) - centerLab;
        float labDist2 = dLab.x * dLab.x + 1.96f * (dLab.y * dLab.y + dLab.z * dLab.z);
        float w = exp(-(dy * dy) * invSpaceLow - labDist2 * invLabLow);
        lowAcc += lowHTex.sample(linSamp, sUV).rgb * w;
        lowWSum += w;
    }
    dstLowTex.write(float4(lowAcc / max(lowWSum, 1e-5f), 1.0f), gid);

    float macroRad = rad * 2.15f;
    float stepMacro = macroRad / 6.0f;
    float invSpaceMacro = 1.0f / (2.0f * (macroRad * 0.58f) * (macroRad * 0.58f));
    float invLabMacro = 1.0f / (2.0f * 0.135f * 0.135f);

    float3 macroAcc = centerMacroH;
    float macroWSum = 1.0f;
    for (int k = -6; k <= 6; ++k) {
        if (k == 0) continue;
        float dy = float(k) * stepMacro;
        float2 sUV = clamp(uv + float2(0.0f, dy * texel.y), float2(0.0f), float2(1.0f));
        float3 dLab = osrLinearSrgbToOklab(osrToLinearSrgb(srcTex.sample(linSamp, sUV).rgb, u.colorSpace)) - centerLab;
        float labDist2 = dLab.x * dLab.x + 1.96f * (dLab.y * dLab.y + dLab.z * dLab.z);
        float w = exp(-(dy * dy) * invSpaceMacro - labDist2 * invLabMacro);
        macroAcc += macroHTex.sample(linSamp, sUV).rgb * w;
        macroWSum += w;
    }
    dstMacroTex.write(float4(macroAcc / max(macroWSum, 1e-5f), 1.0f), gid);
}

kernel void openSkinRetouch(
    texture2d<float, access::sample> srcTex      [[texture(0)]],
    texture2d<float, access::sample> lowTex      [[texture(1)]],
    texture2d<float, access::sample> macroTex    [[texture(2)]],
    texture2d<float, access::sample> skinMaskTex [[texture(3)]], // R: refined faceSkin, G: bodySkinAllow
    texture2d<float, access::write>  dstTex      [[texture(4)]],
    constant OpenSkinRetouchUniforms &u          [[buffer(0)]],
    constant OpenFaceSkinAnchor      *anchors    [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= u.tileWidth || gid.y >= u.tileHeight) return;

    constexpr sampler linSamp(coord::normalized, address::clamp_to_edge, filter::linear);
    float globalX = float(gid.x) + 0.5f;
    float globalY = float(u.tileTop + int(gid.y)) + 0.5f;
    float2 uvFull = float2(globalX / float(u.fullWidth), globalY / float(u.fullHeight));

    float srcY = float((u.tileTop - u.srcTop) + int(gid.y)) + 0.5f;
    float2 srcUV = float2(globalX / float(u.tileWidth), srcY / float(u.srcHeight));
    float2 tileUV = float2(globalX / float(u.tileWidth), (float(gid.y) + 0.5f) / float(u.tileHeight));

    float4 origRGBA = srcTex.sample(linSamp, srcUV);
    bool hasAnyEffect = (u.smoothStrength > 0.001f) || (u.skinEven > 0.001f) ||
                        (u.skinSatEven > 0.001f) || (u.skinShadowLift > 0.001f) ||
                        (u.skinRosy > 0.001f) || (abs(u.skinTone) > 0.001f);
    if (!hasAnyEffect) {
        dstTex.write(origRGBA, gid);
        return;
    }

    float3 orig = origRGBA.rgb;
    float2 maskRG = skinMaskTex.sample(linSamp, uvFull).rg;
    float skinMask = maskRG.r;
    float bodySkinAllow = maskRG.g;

    if (max(skinMask, bodySkinAllow) <= 0.001f) {
        dstTex.write(origRGBA, gid);
        return;
    }

    float4 skinRef = osrResolveSkinAnchor(uvFull, anchors, u.faceAnchorCount, u.refSkinChroma);
    float faceSkinW = (skinMask > 0.001f) ? (skinMask * osrAdaptiveSkinWeight(orig, skinRef, u.colorSpace, false)) : 0.0f;
    float bodySkinW = (bodySkinAllow > 0.001f) ? (bodySkinAllow * osrAdaptiveSkinWeight(orig, skinRef, u.colorSpace, true)) : 0.0f;
    float effSkin = max(faceSkinW, bodySkinW);

    if (effSkin <= 0.001f) {
        dstTex.write(origRGBA, gid);
        return;
    }

    float3 color = orig;
    float3 low = (u.hasLowFreq > 0.5f) ? lowTex.sample(linSamp, tileUV).rgb : orig;
    float3 macroLow = (u.hasLowFreq > 0.5f) ? macroTex.sample(linSamp, tileUV).rgb : orig;

    if (effSkin * u.smoothStrength > 0.001f) {
        float amt = clamp(effSkin * u.smoothStrength, 0.0f, 1.0f);
        if (u.smoothMode == 0u) {
            float3 finePores = orig - low;
            float3 midUneven = low - macroLow;
            float poreKeep = mix(0.62f, 1.0f, clamp(u.textureKeep, 0.0f, 1.0f));
            float3 dodgeBurn = macroLow + midUneven * (1.0f - amt * 0.82f) + finePores * poreKeep;
            if (u.colorSpace == 0u) dodgeBurn = clamp(dodgeBurn, 0.0f, 1.0f);
            color = mix(color, dodgeBurn, amt);
        } else {
            float3 high = orig - low;
            float3 recomposed = low + high * clamp(u.textureKeep, 0.0f, 1.0f);
            if (u.colorSpace == 0u) recomposed = clamp(recomposed, 0.0f, 1.0f);
            color = mix(color, recomposed, amt);
        }
    }

    if (effSkin * u.skinEven > 0.001f) {
        float amt = clamp(effSkin * u.skinEven, 0.0f, 1.0f);
        float3 lch = osrOklabToOklch(osrLinearSrgbToOklab(osrToLinearSrgb(color, u.colorSpace)));
        float hRef = (skinRef.w > 0.5f)
            ? skinRef.z
            : osrOklabToOklch(osrLinearSrgbToOklab(osrToLinearSrgb(macroLow, u.colorSpace))).z;
        float dh = osrWrapAnglePi(hRef - lch.z);
        float excess = max(0.0f, abs(dh) - 0.035f);
        if (excess > 1e-4f) {
            float outlierBoost = smoothstep(0.0f, 0.26f, excess);
            float pull = excess * clamp(amt * (0.48f + 0.44f * outlierBoost), 0.0f, 0.94f);
            lch.z += (dh >= 0.0f) ? pull : -pull;
            color = osrOklabToOutput(osrOklchToOklab(lch), u.colorSpace);
        }
    }

    if (effSkin * u.skinSatEven > 0.001f) {
        float amt = clamp(effSkin * u.skinSatEven, 0.0f, 1.0f);
        float3 lch = osrOklabToOklch(osrLinearSrgbToOklab(osrToLinearSrgb(color, u.colorSpace)));
        float3 macroLch = osrOklabToOklch(osrLinearSrgbToOklab(osrToLinearSrgb(macroLow, u.colorSpace)));
        float LRef = (skinRef.w > 0.5f) ? skinRef.x : macroLch.x;
        float CRef = (skinRef.w > 0.5f) ? skinRef.y : macroLch.y;
        float lumaEnv = smoothstep(0.16f, 0.44f, lch.x) * (1.0f - 0.65f * smoothstep(0.76f, 0.96f, lch.x));
        float refEnv = max(0.25f, smoothstep(0.16f, 0.44f, LRef) * (1.0f - 0.65f * smoothstep(0.76f, 0.96f, LRef)));
        float cTarget = CRef * (lumaEnv / refEnv);
        float dC = cTarget - lch.y;
        float excessC = max(0.0f, abs(dC) - 0.006f);
        if (excessC > 1e-4f) {
            if (dC > 0.0f && lch.y < 0.014f && skinRef.w > 0.5f) {
                float grayW = 1.0f - smoothstep(0.003f, 0.014f, lch.y);
                lch.z += osrWrapAnglePi(skinRef.z - lch.z) * grayW * amt;
            }
            float rate = (dC < 0.0f) ? 0.80f : 0.62f;
            float shift = excessC * clamp(amt * rate, 0.0f, 0.88f);
            lch.y = max(0.0f, lch.y + ((dC >= 0.0f) ? shift : -shift));
            color = osrOklabToOutput(osrOklchToOklab(lch), u.colorSpace);
        }
    }

    if (effSkin * u.skinShadowLift > 0.001f) {
        float amt = clamp(effSkin * u.skinShadowLift, 0.0f, 1.0f);
        float macroL = osrLinearSrgbToOklab(osrToLinearSrgb(macroLow, u.colorSpace)).x;
        float refL = (skinRef.w > 0.5f) ? skinRef.x : 0.68f;
        float shadowDeficit = max(0.0f, refL - macroL);
        if (shadowDeficit > 0.01f) {
            float3 lab = osrLinearSrgbToOklab(osrToLinearSrgb(color, u.colorSpace));
            float shadowGate = smoothstep(0.15f, 0.36f, macroL);
            float liftL = clamp(shadowDeficit * 0.42f * amt * shadowGate, 0.0f, 0.14f);
            lab.x += liftL;
            if (u.colorSpace == 0u) lab.x = min(0.98f, lab.x);
            float chromaScale = 1.0f - 0.25f * liftL;
            lab.y *= chromaScale;
            lab.z *= chromaScale;
            color = osrOklabToOutput(lab, u.colorSpace);
        }
    }

    if (effSkin * u.skinRosy > 0.001f || (effSkin > 0.001f && abs(u.skinTone) > 0.001f)) {
        float3 lab = osrLinearSrgbToOklab(osrToLinearSrgb(color, u.colorSpace));
        float midCurve = smoothstep(0.18f, 0.45f, lab.x) * (1.0f - smoothstep(0.78f, 0.98f, lab.x));
        if (u.skinRosy > 0.001f) {
            float amt = clamp(effSkin * u.skinRosy, 0.0f, 1.0f);
            lab.y += 0.022f * amt * (0.35f + 0.65f * midCurve);
            lab.z += 0.004f * amt * (0.35f + 0.65f * midCurve);
        }
        if (abs(u.skinTone) > 0.001f) {
            float amt = effSkin * u.skinTone;
            lab.x = max(0.0f, lab.x + amt * 0.09f * (0.35f + 0.65f * midCurve));
        }
        color = osrOklabToOutput(lab, u.colorSpace);
    }

    if (u.colorSpace == 0u) color = clamp(color, 0.0f, 1.0f);
    dstTex.write(float4(color, origRGBA.a), gid);
}
