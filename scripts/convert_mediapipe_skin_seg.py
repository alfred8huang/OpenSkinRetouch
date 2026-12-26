#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Download and convert Google MediaPipe's Apache-2.0 Selfie Multiclass Segmenter
(selfie_multiclass_256x256.tflite) into:
  - ONNX (.onnx) for cross-platform engines (C++ / Vulkan / ONNX Runtime)
  - Core ML (.mlpackage) for Apple Silicon iOS/macOS apps (Core ML / Metal hosts)

Upstream model license: Apache License 2.0 (Google MediaPipe)
6 output classes:
  0 = background, 1 = hair, 2 = body-skin, 3 = face-skin, 4 = clothes, 5 = others

Recommended pinned conversion dependencies (tested toolchain matrix):
  ONNX export:   tf2onnx==1.16.1 onnx==1.16.1 onnxruntime==1.19.2
  Core ML export: torch==2.4.1 onnx2torch==1.5.15 coremltools==8.0
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

MEDIAPIPE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"
)

CLASS_BACKGROUND = 0
CLASS_HAIR = 1
CLASS_BODY_SKIN = 2
CLASS_FACE_SKIN = 3
CLASS_CLOTHES = 4
CLASS_OTHERS = 5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected_sha256: Optional[str]) -> str:
    actual = sha256_file(path)
    if expected_sha256:
        expected = expected_sha256.strip().lower()
        if actual.lower() != expected:
            raise ValueError(
                f"SHA-256 mismatch for {path}:\n"
                f"  expected: {expected}\n"
                f"  actual:   {actual}"
            )
        print(f"[ok] SHA-256 verified: {actual}")
    else:
        print(f"[info] SHA-256({path.name}) = {actual}")
    return actual


def download_tflite(
    dest: Path,
    url: str = MEDIAPIPE_MODEL_URL,
    expected_sha256: Optional[str] = None,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[cache] Using existing TFLite file: {dest}")
        verify_sha256(dest, expected_sha256)
        return dest

    print(f"[download] Fetching {url} -> {dest}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        urllib.request.urlretrieve(url, tmp_path)
        if tmp_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded empty file from {url}")
        verify_sha256(tmp_path, expected_sha256)
        os.replace(tmp_path, dest)
        print(f"[ok] Downloaded {dest.stat().st_size:,} bytes -> {dest}")
        return dest
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _scores_to_probs(
    logits_or_probs: np.ndarray,
    is_logits: Optional[bool] = None,
) -> np.ndarray:
    """
    Convert [1, H, W, 6] or [H, W, 6] class outputs to probabilities in [0, 1].
    When is_logits is None, auto-detects probabilities (all finite values in [0, 1]
    and per-pixel class sums within 1e-3 of 1.0) vs raw logits.
    """
    arr = np.asarray(logits_or_probs, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[-1] != 6:
        raise ValueError(f"Expected shape [H, W, 6] or [1, H, W, 6], got {logits_or_probs.shape}")

    if is_logits is None:
        in_unit = bool(np.all(np.isfinite(arr)) and np.min(arr) >= -1e-4 and np.max(arr) <= 1.0 + 1e-4)
        sums = np.sum(arr, axis=-1) if in_unit else None
        already_probs = bool(in_unit and sums is not None and np.max(np.abs(sums - 1.0)) <= 1e-3)
        use_softmax = not already_probs
    else:
        use_softmax = is_logits

    if use_softmax:
        shifted = arr - np.max(arr, axis=-1, keepdims=True)
        exp_v = np.exp(shifted)
        probs = exp_v / np.sum(exp_v, axis=-1, keepdims=True)
    else:
        probs = np.clip(arr, 0.0, 1.0)
    return probs.astype(np.float32)


def build_face_body_masks_from_logits(
    logits_or_probs: np.ndarray,
    is_logits: Optional[bool] = None,
    hair_suppression: float = 0.85,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split 6-class MediaPipe output [1, H, W, 6] or [H, W, 6] into separate channels:
      - face_skin:     face-skin probability with hair suppression [H, W] in [0, 1] (maps to RG.r)
      - body_skin:     body-skin probability with hair suppression [H, W] in [0, 1] (maps to RG.g)
      - combined_skin: combined (face + body) probability with hair suppression [H, W] in [0, 1]

    Do NOT feed combined_skin into the faceSkin (R) channel of OpenSkinRetouch; keep
    face_skin in R and body_skin in G so strictBody weighting applies only to body skin.
    """
    probs = _scores_to_probs(logits_or_probs, is_logits=is_logits)
    hair_keep = np.clip(1.0 - hair_suppression * probs[..., CLASS_HAIR], 0.0, 1.0)

    face_skin = np.clip(probs[..., CLASS_FACE_SKIN] * hair_keep, 0.0, 1.0).astype(np.float32)
    body_skin = np.clip(probs[..., CLASS_BODY_SKIN] * hair_keep, 0.0, 1.0).astype(np.float32)
    combined_skin = np.clip((probs[..., CLASS_FACE_SKIN] + probs[..., CLASS_BODY_SKIN]) * hair_keep, 0.0, 1.0).astype(np.float32)
    return face_skin, body_skin, combined_skin


def build_skin_mask_from_logits(
    logits_or_probs: np.ndarray,
    is_logits: Optional[bool] = None,
    hair_suppression: float = 0.85,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Backward-compatible helper returning:
      - combined_skin: combined face-skin + body-skin probability with hair suppression [H, W] in [0, 1]
      - face_only:     raw face-skin probability [H, W] in [0, 1]
    """
    probs = _scores_to_probs(logits_or_probs, is_logits=is_logits)
    face_raw = probs[..., CLASS_FACE_SKIN].astype(np.float32)
    _, _, combined_skin = build_face_body_masks_from_logits(
        probs, is_logits=False, hair_suppression=hair_suppression
    )
    return combined_skin, face_raw


def convert_to_onnx(tflite_path: Path, onnx_path: Path, opset: int = 17) -> Path:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{onnx_path.name}.", suffix=".tmp.onnx", dir=str(onnx_path.parent))
    os.close(fd)
    tmp_onnx = Path(tmp_name)

    cmd = [
        sys.executable,
        "-m",
        "tf2onnx.convert",
        "--tflite",
        str(tflite_path),
        "--output",
        str(tmp_onnx),
        "--opset",
        str(opset),
    ]
    print(f"[onnx] Running: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
        os.replace(tmp_onnx, onnx_path)
    except subprocess.CalledProcessError as exc:
        tmp_onnx.unlink(missing_ok=True)
        raise RuntimeError(
            "tf2onnx conversion failed. Install recommended pinned dependencies with:\n"
            "  pip install tf2onnx==1.16.1 onnx==1.16.1 onnxruntime==1.19.2"
        ) from exc
    except Exception:
        tmp_onnx.unlink(missing_ok=True)
        raise

    print(f"[ok] Exported ONNX: {onnx_path} (SHA-256: {sha256_file(onnx_path)})")

    try:
        import onnxruntime as ort  # type: ignore

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        dummy = np.zeros((1, 256, 256, 3), dtype=np.float32)
        out = sess.run(None, {inp.name: dummy})[0]
        print(f"[verify] ONNX input={inp.name} {inp.shape}, output={out.shape}, finite={np.isfinite(out).all()}")
    except ImportError:
        print("[warn] onnxruntime not installed; skipped live ONNX inference check.")
    return onnx_path


def convert_onnx_to_coreml(
    onnx_path: Path,
    mlpackage_path: Path,
    fp16: bool = True,
    is_upstream_mediapipe: bool = True,
) -> Path:
    try:
        import coremltools as ct  # type: ignore
        import torch  # type: ignore
        from onnx2torch import convert as onnx2torch_convert  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Core ML conversion requires onnx2torch, torch, and coremltools.\n"
            "Install recommended pinned dependencies with:\n"
            "  pip install torch==2.4.1 onnx2torch==1.5.15 coremltools==8.0"
        ) from exc

    class MediaPipeSkinWrapper(torch.nn.Module):
        def __init__(self, core: torch.nn.Module) -> None:
            super().__init__()
            self.core = core

        def forward(self, image_nchw: torch.Tensor) -> torch.Tensor:
            nhwc = image_nchw.permute(0, 2, 3, 1).contiguous()
            return self.core(nhwc)

    print(f"[coreml] Converting {onnx_path} -> {mlpackage_path}")
    torch_model = onnx2torch_convert(str(onnx_path)).eval()
    wrapped = MediaPipeSkinWrapper(torch_model).eval()

    example_input = torch.zeros(1, 3, 256, 256, dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(wrapped, example_input)

    precision = ct.precision.FLOAT16 if fp16 else ct.precision.FLOAT32
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.ImageType(
                name="image",
                shape=(1, 3, 256, 256),
                scale=1.0 / 255.0,
                color_layout=ct.colorlayout.RGB,
            )
        ],
        outputs=[ct.TensorType(name="class_scores")],
        compute_precision=precision,
        minimum_deployment_target=ct.target.iOS16,
    )

    if is_upstream_mediapipe:
        mlmodel.author = "Upstream: Google MediaPipe (Apache-2.0)"
        mlmodel.license = "Apache-2.0"
        mlmodel.short_description = (
            "6-class selfie multiclass segmenter (0=bg, 1=hair, 2=body_skin, "
            "3=face_skin, 4=clothes, 5=others) for Guided-Filter skin mask refinement."
        )
    else:
        mlmodel.short_description = (
            "Converted custom TFLite 6-class skin segmenter (verify upstream model license separately)."
        )

    mlpackage_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{mlpackage_path.name}.", dir=str(mlpackage_path.parent)))
    tmp_pkg = tmp_dir / mlpackage_path.name
    backup_pkg: Optional[Path] = None
    try:
        mlmodel.save(str(tmp_pkg))
        if mlpackage_path.exists():
            backup_pkg = tmp_dir / f"backup_{mlpackage_path.name}"
            shutil.move(str(mlpackage_path), str(backup_pkg))
        shutil.move(str(tmp_pkg), str(mlpackage_path))
        print(f"[ok] Saved Core ML package: {mlpackage_path}")
    except Exception:
        if backup_pkg and backup_pkg.exists() and not mlpackage_path.exists():
            shutil.move(str(backup_pkg), str(mlpackage_path))
        raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return mlpackage_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Convert Apache-2.0 MediaPipe selfie_multiclass_256x256 to ONNX and/or Core ML."
    )
    p.add_argument("--input", type=Path, default=None, help="Optional local path to .tflite.")
    p.add_argument("--out-dir", type=Path, default=Path("./mediapipe_skin_seg"), help="Output directory.")
    p.add_argument("--format", choices=("onnx", "coreml", "both"), default="both", help="Target format(s).")
    p.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17).")
    p.add_argument("--fp32", action="store_true", help="Keep Core ML weights in FP32 instead of FP16.")
    p.add_argument(
        "--expected-sha256",
        type=str,
        default=None,
        help="Optional expected SHA-256 hex digest to verify the input/downloaded .tflite file.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    is_upstream = args.input is None
    if args.input is not None:
        tflite_path = args.input.resolve()
        if not tflite_path.exists():
            raise FileNotFoundError(f"Input TFLite file not found: {tflite_path}")
        verify_sha256(tflite_path, args.expected_sha256)
    else:
        tflite_path = download_tflite(
            out_dir / "selfie_multiclass_256x256.tflite",
            expected_sha256=args.expected_sha256,
        )

    onnx_path = out_dir / "selfie_multiclass_256x256.onnx"
    mlpackage_path = out_dir / "MediaPipeSkinSeg256.mlpackage"

    if args.format == "onnx":
        convert_to_onnx(tflite_path, onnx_path, opset=args.opset)
    elif args.format == "both":
        convert_to_onnx(tflite_path, onnx_path, opset=args.opset)
        convert_onnx_to_coreml(
            onnx_path, mlpackage_path, fp16=not args.fp32, is_upstream_mediapipe=is_upstream
        )
    elif args.format == "coreml":
        # Always convert from the current TFLite into a temporary ONNX so stale ONNX files are never reused.
        with tempfile.TemporaryDirectory(prefix=".osr_onnx_", dir=str(out_dir)) as tmp_dir:
            tmp_onnx = Path(tmp_dir) / "model.onnx"
            convert_to_onnx(tflite_path, tmp_onnx, opset=args.opset)
            convert_onnx_to_coreml(
                tmp_onnx, mlpackage_path, fp16=not args.fp32, is_upstream_mediapipe=is_upstream
            )

    print("[done] All requested conversions completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
