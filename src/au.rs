//! LibreFace 2.0 action-unit models (ONNX, from LibreFace's official NuGet package).
//!
//! One shared ResNet-18 encoder turns the aligned 224x224 face into a 512-number feature;
//! two small heads read it:
//! - presence: probability (0 to 1) for 12 AUs, trained on BP4D
//! - intensity: 0 to 5 for 12 AUs, trained on DISFA (the raw output is multiplied by 5)
//!
//! The optional expression model is a separate ResNet-18 giving 8 basic-expression scores.

use anyhow::{Context, Result};
use ndarray::{Array2, Array4};
use ort::{session::Session, value::TensorRef};

use crate::align::CROP_SIZE;
use crate::frame::Rgb;
use crate::models::{self, ModelOptions};

#[allow(dead_code)] // used by tests and kept as documentation of the model heads
/// AU order of the presence head (from LibreFace's ActionUnitPresenceOutput).
pub const PRESENCE_AUS: [u8; 12] = [1, 2, 4, 6, 7, 10, 12, 14, 15, 17, 23, 24];
#[allow(dead_code)]
/// AU order of the intensity head (from LibreFace's ActionUnitIntensityOutput).
pub const INTENSITY_AUS: [u8; 12] = [1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26];
/// Expression order of the FE model.
pub const EXPRESSIONS: [&str; 8] = [
    "neutral",
    "happiness",
    "sadness",
    "surprise",
    "fear",
    "disgust",
    "anger",
    "contempt",
];

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct AuRaw {
    pub presence: [f32; 12],
    pub intensity: [f32; 12],
    pub expressions: Option<[f32; 8]>,
}

pub struct AuModels {
    encoder: Session,
    presence: Session,
    intensity: Session,
    expression: Option<Session>,
}

impl AuModels {
    pub fn new(opts: &ModelOptions, with_expressions: bool) -> Result<Self> {
        Ok(Self {
            encoder: models::load(opts, models::AU_ENCODER)?,
            presence: models::load(opts, models::AU_PRESENCE)?,
            intensity: models::load(opts, models::AU_INTENSITY)?,
            expression: if with_expressions {
                Some(models::load(opts, models::EXPRESSION)?)
            } else {
                None
            },
        })
    }

    /// `face` must be the 224x224 aligned crop from [`crate::align::libreface_crop`].
    pub fn run(&mut self, face: &Rgb, run_expressions: bool) -> Result<AuRaw> {
        let input = to_tensor(face);
        let feature: Array2<f32> = {
            let out = self
                .encoder
                .run(ort::inputs![TensorRef::from_array_view(&input)?])
                .context("AU encoder inference")?;
            let f = out[0].try_extract_array::<f32>()?;
            Array2::from_shape_vec((1, 512), f.iter().copied().collect())
                .context("encoder output shape")?
        };
        let mut raw = AuRaw::default();
        {
            let out = self
                .presence
                .run(ort::inputs![TensorRef::from_array_view(&feature)?])?;
            for (d, s) in raw
                .presence
                .iter_mut()
                .zip(out[0].try_extract_array::<f32>()?.iter())
            {
                *d = *s;
            }
        }
        {
            let out = self
                .intensity
                .run(ort::inputs![TensorRef::from_array_view(&feature)?])?;
            for (d, s) in raw
                .intensity
                .iter_mut()
                .zip(out[0].try_extract_array::<f32>()?.iter())
            {
                *d = (s * 5.0).clamp(0.0, 5.0);
            }
        }
        if run_expressions {
            if let Some(fe) = self.expression.as_mut() {
                let out = fe.run(ort::inputs![TensorRef::from_array_view(&input)?])?;
                let logits: Vec<f32> = out["FEs"]
                    .try_extract_array::<f32>()?
                    .iter()
                    .copied()
                    .collect();
                raw.expressions = Some(softmax8(&logits));
            }
        }
        Ok(raw)
    }
}

/// RGB u8 HWC -> ImageNet-normalised f32 NCHW.
pub fn to_tensor(face: &Rgb) -> Array4<f32> {
    assert_eq!((face.width, face.height), (CROP_SIZE, CROP_SIZE));
    let n = CROP_SIZE * CROP_SIZE;
    let mut buf = vec![0f32; 3 * n];
    for (i, px) in face.data.chunks_exact(3).enumerate() {
        for c in 0..3 {
            buf[c * n + i] = (px[c] as f32 / 255.0 - MEAN[c]) / STD[c];
        }
    }
    Array4::from_shape_vec((1, 3, CROP_SIZE, CROP_SIZE), buf).expect("shape")
}

fn softmax8(x: &[f32]) -> [f32; 8] {
    let mut out = [0f32; 8];
    let max = x.iter().copied().fold(f32::MIN, f32::max);
    let mut sum = 0.0;
    for (o, v) in out.iter_mut().zip(x) {
        *o = (v - max).exp();
        sum += *o;
    }
    for o in &mut out {
        *o /= sum;
    }
    out
}
