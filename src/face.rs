//! Face finding and tracking with MediaPipe's models (converted to ONNX):
//! BlazeFace short-range detector to find a face, then the 478-point face mesh,
//! whose landmarks give next frame's region so the detector only runs when the face is lost.

use anyhow::{Context, Result};
use ndarray::Array4;
use ort::{session::Session, value::TensorRef};

use crate::frame::{normalize_angle, Rgb, RotatedRect};
use crate::models::{self, ModelOptions};

pub const NUM_LANDMARKS: usize = 478;
const DET_SIZE: usize = 128;
const MESH_SIZE: usize = 256;
const DET_SCORE_MIN: f32 = 0.5;
const MESH_PRESENCE_MIN: f32 = 0.5;
const ROI_SCALE: f32 = 1.5;

/// One tracked face.
#[derive(Clone, Debug)]
pub struct Face {
    /// 478 landmarks in frame pixels; z is relative depth in roughly the same pixel scale
    /// (smaller = closer to the camera).
    pub landmarks: Vec<[f32; 3]>,
    /// Mesh model's face-presence confidence, 0 to 1.
    pub presence: f32,
    /// True when this frame needed the detector (face was lost or new).
    pub redetected: bool,
}

pub struct FaceTracker {
    detector: Session,
    mesh: Session,
    anchors: Vec<[f32; 2]>,
    roi: Option<RotatedRect>,
}

impl FaceTracker {
    pub fn new(opts: &ModelOptions) -> Result<Self> {
        Ok(Self {
            detector: models::load(opts, models::FACE_DETECTOR)?,
            mesh: models::load(opts, models::FACE_MESH)?,
            anchors: blazeface_anchors(),
            roi: None,
        })
    }

    pub fn process(&mut self, frame: &Rgb) -> Result<Option<Face>> {
        if let Some(roi) = self.roi {
            if let Some(face) = self.run_mesh(frame, roi, false)? {
                return Ok(Some(face));
            }
        }
        // Lost (or never had) the face: run the detector.
        self.roi = None;
        let Some(roi) = self.detect(frame)? else {
            return Ok(None);
        };
        self.run_mesh(frame, roi, true)
    }

    fn run_mesh(
        &mut self,
        frame: &Rgb,
        roi: RotatedRect,
        redetected: bool,
    ) -> Result<Option<Face>> {
        let m = roi.crop_to_frame(MESH_SIZE as f32);
        let crop = m.warp(frame, MESH_SIZE, MESH_SIZE);
        let mut input = Array4::<f32>::zeros((1, MESH_SIZE, MESH_SIZE, 3));
        for (dst, src) in input
            .as_slice_mut()
            .unwrap()
            .iter_mut()
            .zip(crop.data.iter())
        {
            *dst = *src as f32 / 255.0;
        }
        let outputs = self
            .mesh
            .run(ort::inputs![TensorRef::from_array_view(&input)?])
            .context("face mesh inference")?;
        let lm = outputs[0].try_extract_array::<f32>()?;
        let lm = lm
            .as_slice()
            .context("mesh output not contiguous")?
            .to_vec();
        let presence_logit = outputs[1]
            .try_extract_array::<f32>()?
            .iter()
            .copied()
            .next()
            .unwrap_or(-10.0);
        drop(outputs);
        let presence = sigmoid(presence_logit);
        if presence < MESH_PRESENCE_MIN || lm.len() < NUM_LANDMARKS * 3 {
            self.roi = None;
            return Ok(None);
        }
        let zscale = roi.size / MESH_SIZE as f32;
        let landmarks: Vec<[f32; 3]> = lm
            .chunks_exact(3)
            .take(NUM_LANDMARKS)
            .map(|p| {
                let (x, y) = m.apply(p[0], p[1]);
                [x, y, p[2] * zscale]
            })
            .collect();
        let next = roi_from_landmarks(&landmarks);
        // Light smoothing of the region so the crop does not jitter frame to frame.
        self.roi = Some(match (self.roi, redetected) {
            (Some(prev), false) => smooth_roi(prev, next, 0.5),
            _ => next,
        });
        Ok(Some(Face {
            landmarks,
            presence,
            redetected,
        }))
    }

    fn detect(&mut self, frame: &Rgb) -> Result<Option<RotatedRect>> {
        // Letterbox the frame into 128x128, values in [-1, 1].
        let scale = DET_SIZE as f32 / frame.width.max(frame.height) as f32;
        let nw = (frame.width as f32 * scale).round();
        let nh = (frame.height as f32 * scale).round();
        let px = ((DET_SIZE as f32 - nw) / 2.0).floor();
        let py = ((DET_SIZE as f32 - nh) / 2.0).floor();
        let mut input = Array4::<f32>::from_elem((1, DET_SIZE, DET_SIZE, 3), -1.0);
        {
            let buf = input.as_slice_mut().unwrap();
            for y in 0..DET_SIZE {
                for x in 0..DET_SIZE {
                    let lx = x as f32 - px;
                    let ly = y as f32 - py;
                    if lx < 0.0 || ly < 0.0 || lx >= nw || ly >= nh {
                        continue;
                    }
                    let sx = (lx + 0.5) / scale - 0.5;
                    let sy = (ly + 0.5) / scale - 0.5;
                    let p = frame.sample(sx, sy);
                    let i = (y * DET_SIZE + x) * 3;
                    for c in 0..3 {
                        buf[i + c] = p[c] / 127.5 - 1.0;
                    }
                }
            }
        }
        let outputs = self
            .detector
            .run(ort::inputs![TensorRef::from_array_view(&input)?])
            .context("face detector inference")?;
        let reg = outputs["regressors"].try_extract_array::<f32>()?;
        let cls = outputs["classificators"].try_extract_array::<f32>()?;
        let reg = reg.as_slice().context("detector output")?;
        let cls = cls.as_slice().context("detector output")?;
        // Single-face app: take the best-scoring anchor.
        let (best, logit) =
            cls.iter().enumerate().fold(
                (0usize, f32::MIN),
                |acc, (i, &v)| if v > acc.1 { (i, v) } else { acc },
            );
        if sigmoid(logit.clamp(-100.0, 100.0)) < DET_SCORE_MIN {
            return Ok(None);
        }
        let r = &reg[best * 16..best * 16 + 16];
        let a = self.anchors[best];
        let d = DET_SIZE as f32;
        let back = |x: f32, y: f32| ((x * d - px) / scale, (y * d - py) / scale);
        let (cx, cy) = back(r[0] / d + a[0], r[1] / d + a[1]);
        let w = r[2] / scale;
        let h = r[3] / scale;
        let (rx, ry) = back(r[4] / d + a[0], r[5] / d + a[1]); // keypoint 0: eye on the image's left
        let (lx, ly) = back(r[6] / d + a[0], r[7] / d + a[1]); // keypoint 1: eye on the image's right
        let rotation = normalize_angle(-(-(ly - ry)).atan2(lx - rx));
        Ok(Some(RotatedRect {
            cx,
            cy,
            size: w.max(h) * ROI_SCALE,
            rotation,
        }))
    }
}

/// Region for the next frame from this frame's landmarks: rotation from the outer eye
/// corners (33 -> 263), size from the landmark extent measured in that rotated frame.
pub fn roi_from_landmarks(lm: &[[f32; 3]]) -> RotatedRect {
    let (x0, y0) = (lm[33][0], lm[33][1]);
    let (x1, y1) = (lm[263][0], lm[263][1]);
    let rotation = normalize_angle(-(-(y1 - y0)).atan2(x1 - x0));
    let (s, c) = rotation.sin_cos();
    // Project into the face-aligned frame (rotate by -rotation).
    let (mut minu, mut maxu, mut minv, mut maxv) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    for p in lm {
        let u = c * p[0] + s * p[1];
        let v = -s * p[0] + c * p[1];
        minu = minu.min(u);
        maxu = maxu.max(u);
        minv = minv.min(v);
        maxv = maxv.max(v);
    }
    let (cu, cv) = ((minu + maxu) * 0.5, (minv + maxv) * 0.5);
    let cx = c * cu - s * cv;
    let cy = s * cu + c * cv;
    let size = (maxu - minu).max(maxv - minv) * ROI_SCALE;
    RotatedRect {
        cx,
        cy,
        size,
        rotation,
    }
}

fn smooth_roi(prev: RotatedRect, next: RotatedRect, alpha: f32) -> RotatedRect {
    let lerp = |a: f32, b: f32| a + (b - a) * alpha;
    let dr = normalize_angle(next.rotation - prev.rotation);
    RotatedRect {
        cx: lerp(prev.cx, next.cx),
        cy: lerp(prev.cy, next.cy),
        size: lerp(prev.size, next.size),
        rotation: normalize_angle(prev.rotation + dr * alpha),
    }
}

/// SSD anchors for BlazeFace short range: 128x128 input, strides 8,16,16,16, two anchors
/// per stride per cell, fixed unit size. Strides of equal size share a layer (16x16x2 + 8x8x6 = 896).
fn blazeface_anchors() -> Vec<[f32; 2]> {
    let mut out = Vec::with_capacity(896);
    for (stride, per_cell) in [(8usize, 2usize), (16, 6)] {
        let fm = DET_SIZE / stride;
        for y in 0..fm {
            for x in 0..fm {
                for _ in 0..per_cell {
                    out.push([(x as f32 + 0.5) / fm as f32, (y as f32 + 0.5) / fm as f32]);
                }
            }
        }
    }
    out
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchor_count() {
        assert_eq!(blazeface_anchors().len(), 896);
    }
}
