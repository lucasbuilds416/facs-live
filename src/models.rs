//! ONNX Runtime setup: one place that knows about threads and execution providers.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use ort::session::{builder::GraphOptimizationLevel, Session};

/// Where inference runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Provider {
    /// Plain CPU (default; works everywhere).
    Cpu,
    /// NVIDIA CUDA (build with `--features cuda`; for the RTX 3090 machine).
    Cuda,
    /// DirectML on Windows (build with `--features directml`; any DirectX 12 GPU, including laptop iGPUs).
    Directml,
}

#[derive(Clone, Debug)]
pub struct ModelOptions {
    pub dir: PathBuf,
    pub provider: Provider,
    /// Threads per model. 0 lets ONNX Runtime decide.
    pub threads: usize,
}

/// File names inside the models folder.
pub const FACE_DETECTOR: &str = "face_detector.onnx";
pub const FACE_MESH: &str = "face_landmarks_detector.onnx";
pub const AU_ENCODER: &str = "LibreFace_AU_Encoder.onnx";
pub const AU_PRESENCE: &str = "LibreFace_AU_Presence.onnx";
pub const AU_INTENSITY: &str = "LibreFace_AU_Intensity.onnx";
pub const EXPRESSION: &str = "LibreFace_FE.onnx";

static ENV: std::sync::OnceLock<ort::environment::Environment> = std::sync::OnceLock::new();

/// Initialise the ONNX Runtime environment once per process.
pub fn init_runtime() -> Result<()> {
    #[cfg(feature = "ort-dynamic")]
    {
        // With `ort-dynamic`, ORT_DYLIB_PATH points at onnxruntime.dll / libonnxruntime.so.
        if std::env::var_os("ORT_DYLIB_PATH").is_none() {
            bail!(
                "this build loads ONNX Runtime at run time: set ORT_DYLIB_PATH to the onnxruntime library \
                 (or rebuild with the default `ort-download` feature)"
            );
        }
    }
    if ENV.get().is_none() {
        let env = ort::init()
            .with_name("facs-live")
            .build()
            .map_err(anyhow::Error::from)?;
        let _ = ENV.set(env);
    }
    Ok(())
}

pub fn check_models(opts: &ModelOptions, need_expressions: bool) -> Result<()> {
    let mut missing = Vec::new();
    let mut names = vec![
        FACE_DETECTOR,
        FACE_MESH,
        AU_ENCODER,
        AU_PRESENCE,
        AU_INTENSITY,
    ];
    if need_expressions {
        names.push(EXPRESSION);
    }
    for n in names {
        if !opts.dir.join(n).is_file() {
            missing.push(n);
        }
    }
    if !missing.is_empty() {
        bail!(
            "missing model files in {}: {}.\nRun scripts/fetch-models.ps1 (Windows) or scripts/fetch-models.sh first; see README.",
            opts.dir.display(),
            missing.join(", ")
        );
    }
    Ok(())
}

pub fn load(opts: &ModelOptions, file: &str) -> Result<Session> {
    let path = opts.dir.join(file);
    load_path(opts, &path).with_context(|| format!("loading {}", path.display()))
}

fn load_path(opts: &ModelOptions, path: &Path) -> Result<Session> {
    let env = ENV.get().context("ONNX Runtime not initialised")?;
    let mut b = Session::builder(env)
        .map_err(anyhow::Error::from)?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    if opts.threads > 0 {
        b = b
            .with_intra_threads(opts.threads)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    match opts.provider {
        Provider::Cpu => {}
        Provider::Cuda => {
            #[cfg(feature = "cuda")]
            {
                b = b
                    .with_execution_providers([ort::ep::CUDA::default().build().error_on_failure()])
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            #[cfg(not(feature = "cuda"))]
            bail!("this build has no CUDA support; rebuild with `--features cuda`");
        }
        Provider::Directml => {
            #[cfg(feature = "directml")]
            {
                b = b
                    .with_execution_providers([ort::ep::DirectML::default()
                        .build()
                        .error_on_failure()])
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            #[cfg(not(feature = "directml"))]
            bail!("this build has no DirectML support; rebuild with `--features directml`");
        }
    }
    let s = b.commit_from_file(path).map_err(anyhow::Error::from)?;
    Ok(s)
}
