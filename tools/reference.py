"""Python reference for checking the Rust pipeline (development tool only).

Given a frame and the 478 MediaPipe landmarks the Rust app found for it
(written by `facs-live check --dump`), this script aligns the face with
LibreFace's original Python alignment code (PIL + scipy, copied below under the
USC research licence) and runs the same ONNX models. It prints the AU outputs so
they can be compared with the Rust numbers for the same frame.

Usage:
    python tools/reference.py --dump check-out/frame.json --models models
"""
import argparse
import json
import math

import numpy as np
import onnxruntime as ort
import scipy.ndimage
from PIL import Image

PRESENCE_AUS = [1, 2, 4, 6, 7, 10, 12, 14, 15, 17, 23, 24]
INTENSITY_AUS = [1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26]

FACEMESH_LIPS = [(61, 146), (146, 91), (91, 181), (181, 84), (84, 17), (17, 314), (314, 405), (405, 321),
                 (321, 375), (375, 291), (61, 185), (185, 40), (40, 39), (39, 37), (37, 0), (0, 267),
                 (267, 269), (269, 270), (270, 409), (409, 291), (78, 95), (95, 88), (88, 178), (178, 87),
                 (87, 14), (14, 317), (317, 402), (402, 318), (318, 324), (324, 308), (78, 191), (191, 80),
                 (80, 81), (81, 82), (82, 13), (13, 312), (312, 311), (311, 310), (310, 415), (415, 308)]
FACEMESH_LEFT_EYE = [(263, 249), (249, 390), (390, 373), (373, 374), (374, 380), (380, 381), (381, 382),
                     (382, 362), (263, 466), (466, 388), (388, 387), (387, 386), (386, 385), (385, 384),
                     (384, 398), (398, 362)]
FACEMESH_RIGHT_EYE = [(33, 7), (7, 163), (163, 144), (144, 145), (145, 153), (153, 154), (154, 155),
                      (155, 133), (33, 246), (246, 161), (161, 160), (160, 159), (159, 158), (158, 157),
                      (157, 173), (173, 133)]


def unique(pairs):
    out = []
    for a, b in pairs:
        for v in (a, b):
            if v not in out:
                out.append(v)
    return out


def image_align(img, lm, output_size=256, transform_size=256, enable_padding=True, em_scale=0.1):
    """LibreFace's `image_align` (libreface/detect_mediapipe_image.py), with pixel landmarks.

    transform_size is 256 here, as in LibreFace's own C#/.NET port, instead of the
    Python default of 512 followed by a resize to 256.
    """
    lm = np.asarray(lm, dtype=np.float64)
    lm_eye_right = lm[0:16]
    lm_eye_left = lm[16:32]
    lm_mouth_outer = lm[32:]
    xs = lm_mouth_outer[:, 0].tolist()
    left_index, right_index = xs.index(min(xs)), xs.index(max(xs))
    eye_left = np.mean(lm_eye_left, axis=0)
    eye_right = np.mean(lm_eye_right, axis=0)
    eye_avg = (eye_left + eye_right) * 0.5
    eye_to_eye = eye_right - eye_left
    mouth_avg = (lm_mouth_outer[left_index, :] + lm_mouth_outer[right_index, :]) / 2.0
    eye_to_mouth = mouth_avg - eye_avg
    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y = np.flipud(x) * [-1, 1]
    c = eye_avg + eye_to_mouth * em_scale
    quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
    qsize = np.hypot(*x) * 2

    shrink = int(np.floor(qsize / output_size * 0.5))
    if shrink > 1:
        rsize = (int(np.rint(float(img.size[0]) / shrink)), int(np.rint(float(img.size[1]) / shrink)))
        img = img.resize(rsize, Image.Resampling.LANCZOS)
        quad /= shrink
        qsize /= shrink

    border = max(int(np.rint(qsize * 0.1)), 3)
    crop = (int(np.floor(min(quad[:, 0]))), int(np.floor(min(quad[:, 1]))),
            int(np.ceil(max(quad[:, 0]))), int(np.ceil(max(quad[:, 1]))))
    crop = (max(crop[0] - border, 0), max(crop[1] - border, 0),
            min(crop[2] + border, img.size[0]), min(crop[3] + border, img.size[1]))
    if crop[2] - crop[0] < img.size[0] or crop[3] - crop[1] < img.size[1]:
        img = img.crop(crop)
        quad -= crop[0:2]

    pad = (int(np.floor(min(quad[:, 0]))), int(np.floor(min(quad[:, 1]))),
           int(np.ceil(max(quad[:, 0]))), int(np.ceil(max(quad[:, 1]))))
    pad = (max(-pad[0] + border, 0), max(-pad[1] + border, 0),
           max(pad[2] - img.size[0] + border, 0), max(pad[3] - img.size[1] + border, 0))
    if enable_padding and max(pad) > border - 4:
        pad = np.maximum(pad, int(np.rint(qsize * 0.3)))
        img = np.pad(np.float32(img), ((pad[1], pad[3]), (pad[0], pad[2]), (0, 0)), 'constant')
        h, w, _ = img.shape
        yy, xx, _ = np.ogrid[:h, :w, :1]
        mask = np.maximum(1.0 - np.minimum(np.float32(xx) / pad[0], np.float32(w - 1 - xx) / pad[2]),
                          1.0 - np.minimum(np.float32(yy) / pad[1], np.float32(h - 1 - yy) / pad[3]))
        blur = qsize * 0.02
        img += (scipy.ndimage.gaussian_filter(img, [blur, blur, 0]) - img) * np.clip(mask * 3.0 + 1.0, 0.0, 1.0)
        img += (np.median(img, axis=(0, 1)) - img) * np.clip(mask, 0.0, 1.0)
        img = Image.fromarray(np.uint8(np.clip(np.rint(img), 0, 255)), 'RGB')
        quad += pad[:2]

    img = img.transform((transform_size, transform_size), Image.Transform.QUAD,
                        (quad + 0.5).flatten(), Image.Resampling.BILINEAR)
    if transform_size != output_size:
        img = img.resize((output_size, output_size), Image.Resampling.LANCZOS)
    return img


def to_tensor(img224):
    a = np.asarray(img224, dtype=np.float32) / 255.0
    a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return a.transpose(2, 0, 1)[None].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dump', required=True, help='JSON written by `facs-live check --dump`')
    ap.add_argument('--models', default='models')
    args = ap.parse_args()

    with open(args.dump) as f:
        d = json.load(f)
    frame = Image.open(d['image']).convert('RGB')
    lms = np.asarray(d['landmarks'], dtype=np.float64)[:, :2]
    idx = unique(FACEMESH_LEFT_EYE) + unique(FACEMESH_RIGHT_EYE) + unique(FACEMESH_LIPS)
    aligned = image_align(frame, lms[idx])
    crop = aligned.crop((16, 16, 240, 240))
    crop.save(d['image'] + '.ref_aligned.png')
    x = to_tensor(crop)

    m = args.models
    enc = ort.InferenceSession(f'{m}/LibreFace_AU_Encoder.onnx')
    pres = ort.InferenceSession(f'{m}/LibreFace_AU_Presence.onnx')
    inten = ort.InferenceSession(f'{m}/LibreFace_AU_Intensity.onnx')
    feat = enc.run(None, {'image': x})[0].reshape(1, 512)
    p = pres.run(None, {'feature': feat})[0].ravel()
    i = np.clip(inten.run(None, {'feature': feat})[0].ravel() * 5.0, 0, 5)

    rust_p = d.get('presence_raw')
    rust_i = d.get('intensity_raw')
    print('AU   presence(ref)  presence(rust)')
    for k, au in enumerate(PRESENCE_AUS):
        print(f'AU{au:<3} {p[k]:13.4f}  {rust_p[k] if rust_p else float("nan"):13.4f}')
    print('AU   intensity(ref) intensity(rust)')
    for k, au in enumerate(INTENSITY_AUS):
        print(f'AU{au:<3} {i[k]:13.4f}  {rust_i[k] if rust_i else float("nan"):13.4f}')
    if rust_p and rust_i:
        dp = np.max(np.abs(np.asarray(rust_p) - p))
        di = np.max(np.abs(np.asarray(rust_i) - i))
        print(f'max |diff| presence {dp:.4f}, intensity {di:.4f} (0-5 scale)')


if __name__ == '__main__':
    main()
