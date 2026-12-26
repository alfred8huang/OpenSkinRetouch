#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Compile Vulkan GLSL 450 compute shaders -> SPIR-V (.spv) and optionally transpile -> Metal (.metal).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
GLSL_DIR="$ROOT_DIR/shaders/glsl"
SPV_DIR="$ROOT_DIR/build/spv"
MSL_DIR="$ROOT_DIR/build/msl_generated"

mkdir -p "$SPV_DIR"

if ! command -v glslangValidator >/dev/null 2>&1; then
    echo "[error] glslangValidator not found. Install Vulkan SDK or: brew install glslang spirv-cross" >&2
    exit 1
fi

for src in "$GLSL_DIR"/*.comp; do
    name="$(basename "$src" .comp)"
    echo "[spv] $name.comp -> $name.spv"
    glslangValidator -V --target-env vulkan1.3 "$src" -o "$SPV_DIR/$name.spv"
done

if command -v spirv-cross >/dev/null 2>&1; then
    mkdir -p "$MSL_DIR"
    for spv in "$SPV_DIR"/*.spv; do
        name="$(basename "$spv" .spv)"
        echo "[msl] $name.spv -> $name.metal"
        spirv-cross "$spv" --msl --msl-version 20400 --output "$MSL_DIR/$name.metal"
    done
    echo "[ok] Generated SPIR-V ($SPV_DIR) and Metal ($MSL_DIR)"
else
    echo "[warn] spirv-cross not installed; generated SPIR-V only ($SPV_DIR)."
fi
