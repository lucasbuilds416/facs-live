"""Rebuild models/face_detector.onnx and models/face_landmarks_detector.onnx.

The repo already ships these two files; run this only to reproduce or update them.
Downloads Google's MediaPipe Face Landmarker bundle (Apache 2.0), unpacks the
BlazeFace short-range detector and the 478-point face mesh, and converts both
TFLite models to ONNX with tf2onnx.

    python -m venv .venv && .venv/Scripts/pip install tensorflow-cpu tf2onnx   (Windows)
    python tools/export_mediapipe_onnx.py
"""
import hashlib
import io
import os
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
       "face_landmarker/float16/1/face_landmarker.task")
SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")


def main():
    data = urllib.request.urlopen(URL).read()
    got = hashlib.sha256(data).hexdigest()
    if got != SHA256:
        print(f"warning: bundle checksum changed ({got}); Google may have updated the model", file=sys.stderr)
    with tempfile.TemporaryDirectory() as tmp:
        zipfile.ZipFile(io.BytesIO(data)).extractall(tmp)
        os.makedirs(OUT, exist_ok=True)
        for name in ("face_detector", "face_landmarks_detector"):
            subprocess.check_call([
                sys.executable, "-m", "tf2onnx.convert",
                "--tflite", os.path.join(tmp, f"{name}.tflite"),
                "--output", os.path.join(OUT, f"{name}.onnx"),
                "--opset", "17",
            ])
    print("wrote", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
