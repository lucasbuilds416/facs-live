# Models

| File | What it does | Source | Licence |
|---|---|---|---|
| `face_detector.onnx` | BlazeFace short-range face detector (128x128) | Google MediaPipe Face Landmarker bundle, `face_landmarker.task` v1, converted with tf2onnx by `tools/export_mediapipe_onnx.py` | Apache 2.0 (per Google's MediaPipe model cards) |
| `face_landmarks_detector.onnx` | 478-point face mesh (256x256) | same bundle | Apache 2.0 (per Google's MediaPipe model cards) |
| `LibreFace_AU_Encoder.onnx` | ResNet-18 face encoder shared by both AU heads | LibreFace 2.0.0 NuGet package, downloaded by `scripts/fetch-models.*` | USC research licence |
| `LibreFace_AU_Presence.onnx` | 12 AU occurrence probabilities (BP4D AUs) | same | USC research licence |
| `LibreFace_AU_Intensity.onnx` | 12 AU intensities 0-5 (DISFA AUs) | same | USC research licence |
| `LibreFace_FE.onnx` | 8 basic-expression scores (optional, `--expressions`) | same | USC research licence |

## LibreFace (not stored in this repo)

LibreFace is Copyright (c) 2020 The University of Southern California. Its licence allows use,
copying and modification "for educational, research and non-profit purposes, without fee".
Commercial use needs a licence from the USC Stevens Center for Innovation. The fetch script
saves the full licence next to the models as `LibreFace-LICENSE.txt`.

Because this repository is public and the licence asks for the notice to travel with every
copy, the LibreFace files are downloaded from nuget.org (checksum-verified) instead of being
committed. Paper: Chang et al., "LibreFace: An Open-Source Toolkit for Deep Facial Expression
Analysis", WACV 2024. Code: https://github.com/ihp-lab/LibreFace

## MediaPipe

Google publishes the MediaPipe Face Landmarker models with model cards that list Apache 2.0.
Google has not published a separate licence file for the `.task` bundle itself; if that matters
for your use, delete the two ONNX files and rebuild them yourself with
`tools/export_mediapipe_onnx.py`, which downloads the bundle straight from Google.

## Why not SCRFD

SCRFD (InsightFace) is a good face detector, but InsightFace's pretrained weights are for
non-commercial research only, and the face mesh is needed anyway for alignment, blinks and
head pose. BlazeFace comes in the same Apache bundle as the mesh and is tiny (0.4 MB).
