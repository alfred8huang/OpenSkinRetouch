# Third-Party Notices

`OpenSkinRetouch` itself is licensed under the **Apache License, Version 2.0** (see `LICENSE`) and bundles **no** third-party binaries or model weights in this repository.

## Optional External Segmentation Model (Not Bundled)

The helper script `scripts/convert_mediapipe_skin_seg.py` can optionally download and convert Google MediaPipe's `selfie_multiclass_256x256.tflite` segmentation model at user request:

- **Project**: Google MediaPipe — Selfie Multiclass Segmenter (`selfie_multiclass_256x256.tflite`)
- **Upstream Source**: `https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite`
- **License**: Apache License, Version 2.0 (`https://www.apache.org/licenses/LICENSE-2.0`)
- **Distribution Note**: The model weights are **not** included in this repository. Hosts may substitute any compatible 2-channel (`R = faceSkin`, `G = bodySkinAllow`) semantic mask source.

## Explicit Exclusions

This repository does **not** include, link against, or depend on BiSeNet, CelebAMask-HQ weights, or any non-commercial / proprietary portrait retouching models or camera calibration assets.
