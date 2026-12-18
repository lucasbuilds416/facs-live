//! LibreFace face alignment, ported from its Python `image_align` (an FFHQ-style
//! eye/mouth alignment) and its own C# port in OpenSense. The result is the 224x224 RGB
//! crop the AU models were trained on.
//!
//! Differences from the Python reference, both only at the crop's edges:
//! - Areas outside the frame are filled with the nearest edge pixel, not the Python
//!   code's blurred padding. This matters only when the face is at the frame border.
//! - The Python "shrink" step (pre-downscaling for faces over ~1000 px) is skipped;
//!   webcam faces are far smaller than that.

use crate::frame::{Affine, Rgb};

pub const ALIGN_SIZE: usize = 256;
pub const CROP_SIZE: usize = 224;

/// MediaPipe mesh indices LibreFace uses, in the same order as its Python code
/// (unique vertices of FACEMESH_LEFT_EYE, FACEMESH_RIGHT_EYE, FACEMESH_LIPS).
const LEFT_EYE: [usize; 16] = [
    263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398,
];
const RIGHT_EYE: [usize; 16] = [
    33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173,
];
const LIPS: [usize; 40] = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409, 78,
    95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415,
];

/// The oriented square LibreFace crops: corners in PIL QUAD order
/// (upper-left, lower-left, lower-right, upper-right), frame pixels.
pub fn libreface_quad(lm: &[[f32; 3]]) -> [[f32; 2]; 4] {
    let mean = |idx: &[usize]| {
        let (mut x, mut y) = (0f64, 0f64);
        for &i in idx {
            x += lm[i][0] as f64;
            y += lm[i][1] as f64;
        }
        [(x / idx.len() as f64) as f32, (y / idx.len() as f64) as f32]
    };
    // LibreFace's Python names these the other way round ("lm[0:16]" is called the right eye but
    // holds FACEMESH_LEFT_EYE); we follow its arithmetic, which is what the models saw.
    let eye_right = mean(&LEFT_EYE);
    let eye_left = mean(&RIGHT_EYE);
    let (mut lo, mut hi) = (LIPS[0], LIPS[0]);
    for &i in &LIPS {
        if lm[i][0] < lm[lo][0] {
            lo = i;
        }
        if lm[i][0] > lm[hi][0] {
            hi = i;
        }
    }
    let mouth_avg = [(lm[lo][0] + lm[hi][0]) * 0.5, (lm[lo][1] + lm[hi][1]) * 0.5];
    let eye_avg = [
        (eye_left[0] + eye_right[0]) * 0.5,
        (eye_left[1] + eye_right[1]) * 0.5,
    ];
    let eye_to_eye = [eye_right[0] - eye_left[0], eye_right[1] - eye_left[1]];
    let eye_to_mouth = [mouth_avg[0] - eye_avg[0], mouth_avg[1] - eye_avg[1]];
    let hyp = |v: [f32; 2]| (v[0] * v[0] + v[1] * v[1]).sqrt();
    // x = eye_to_eye - flipud(eye_to_mouth) * [-1, 1]
    let mut x = [
        eye_to_eye[0] + eye_to_mouth[1],
        eye_to_eye[1] - eye_to_mouth[0],
    ];
    let n = hyp(x);
    let k = (hyp(eye_to_eye) * 2.0).max(hyp(eye_to_mouth) * 1.8) / n;
    x = [x[0] * k, x[1] * k];
    // y = flipud(x) * [-1, 1]
    let y = [-x[1], x[0]];
    let c = [
        eye_avg[0] + eye_to_mouth[0] * 0.1,
        eye_avg[1] + eye_to_mouth[1] * 0.1,
    ];
    [
        [c[0] - x[0] - y[0], c[1] - x[1] - y[1]],
        [c[0] - x[0] + y[0], c[1] - x[1] + y[1]],
        [c[0] + x[0] + y[0], c[1] + x[1] + y[1]],
        [c[0] + x[0] - y[0], c[1] + x[1] - y[1]],
    ]
}

/// Aligned 224x224 face crop for the AU models.
pub fn libreface_crop(frame: &Rgb, lm: &[[f32; 3]]) -> Rgb {
    let q = libreface_quad(lm);
    // PIL's QUAD transform with data (quad + 0.5): for output point (u, v) in [0,1]^2,
    // src = Q0 + (Q3 - Q0) u + (Q1 - Q0) v (+ a bilinear term that is zero for a square).
    let n = ALIGN_SIZE as f32;
    let q0 = [q[0][0] + 0.5, q[0][1] + 0.5];
    let q1 = [q[1][0] + 0.5, q[1][1] + 0.5];
    let q3 = [q[3][0] + 0.5, q[3][1] + 0.5];
    let m = Affine {
        a: [
            [(q3[0] - q0[0]) / n, (q1[0] - q0[0]) / n],
            [(q3[1] - q0[1]) / n, (q1[1] - q0[1]) / n],
        ],
        b: q0,
    };
    let aligned = m.warp(frame, ALIGN_SIZE, ALIGN_SIZE);
    aligned.center_crop(CROP_SIZE)
}
