//! facs-live: live FACS action-unit analyzer.
//!
//! Webcam -> MediaPipe face detector + face mesh -> LibreFace alignment -> LibreFace AU
//! models (ONNX Runtime) -> baseline / bands / blinks -> browser dashboard over WebSocket.
//!
//! It describes facial muscle movements. It does not and cannot tell whether anyone is lying.

mod align;
mod analysis;
mod au;
mod capture;
mod emotions;
mod events;
mod face;
mod facs;
mod frame;
mod models;
mod pipeline;
mod server;
mod session;

use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};

use crate::analysis::AnalyzerConfig;
use crate::models::{ModelOptions, Provider};

#[derive(Parser)]
#[command(
    name = "facs-live",
    version,
    about = "Live FACS action-unit analyzer (research use only)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
    #[command(flatten)]
    run: RunArgs,
}

#[derive(Subcommand)]
enum Cmd {
    /// Analyze the webcam (or an image folder) and serve the live dashboard (default).
    Run(RunArgs),
    /// List cameras.
    Cameras,
    /// Run once on a single image and print the AU scores.
    Check(CheckArgs),
}

#[derive(Args, Clone)]
struct ModelArgs {
    /// Folder with the .onnx models.
    #[arg(long, default_value = "models")]
    models: PathBuf,
    /// Where inference runs.
    #[arg(long, value_enum, default_value_t = Provider::Cpu)]
    provider: Provider,
    /// Threads per model (0 = let ONNX Runtime choose). 2 suits a small laptop.
    #[arg(long, default_value_t = 0)]
    threads: usize,
}

#[derive(Args, Clone)]
struct RunArgs {
    #[command(flatten)]
    model: ModelArgs,
    /// Camera index (see `facs-live cameras`).
    #[arg(long, default_value_t = 0)]
    camera: u32,
    #[arg(long, default_value_t = 640)]
    width: u32,
    #[arg(long, default_value_t = 480)]
    height: u32,
    #[arg(long, default_value_t = 30)]
    fps: u32,
    /// Read frames from an image file or a folder of images instead of the camera.
    #[arg(long)]
    images: Option<PathBuf>,
    /// With --images: start again at the end.
    #[arg(long = "loop")]
    looping: bool,
    /// Also run LibreFace's 8-class expression model (another ~45 MB model; slower).
    #[arg(long)]
    expressions: bool,
    /// Analyzer settings file (TOML); see config/analyzer.toml.
    #[arg(long)]
    config: Option<PathBuf>,
    /// Expression-mapping file (TOML); defaults to the built-in copy of config/emotions.toml.
    #[arg(long)]
    emotions: Option<PathBuf>,
    #[arg(long, default_value = "127.0.0.1")]
    host: IpAddr,
    #[arg(long, default_value_t = 7878)]
    port: u16,
    /// Send the aligned face crop to the dashboard every N frames (0 = off).
    #[arg(long, default_value_t = 3)]
    preview_every: u32,
}

#[derive(Args)]
struct CheckArgs {
    #[command(flatten)]
    model: ModelArgs,
    image: PathBuf,
    /// Write <dir>/frame.json (landmarks + raw scores) and the aligned crop, for tools/reference.py.
    #[arg(long)]
    dump: Option<PathBuf>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Some(Cmd::Cameras) => cameras(),
        Some(Cmd::Check(a)) => check(a),
        Some(Cmd::Run(a)) => run(a),
        None => run(cli.run),
    }
}

fn model_options(a: &ModelArgs) -> Result<ModelOptions> {
    let mut dir = a.models.clone();
    if !dir.is_dir() {
        // Fall back to a models folder next to the executable.
        if let Some(alt) = std::env::current_exe()
            .ok()
            .and_then(|e| e.parent().map(|p| p.join(&a.models)))
        {
            if alt.is_dir() {
                dir = alt;
            }
        }
    }
    Ok(ModelOptions {
        dir,
        provider: a.provider,
        threads: a.threads,
    })
}

fn cameras() -> Result<()> {
    #[cfg(feature = "webcam")]
    {
        for c in capture::list_cameras()? {
            println!("{c}");
        }
        Ok(())
    }
    #[cfg(not(feature = "webcam"))]
    bail!("this build has no webcam support (built without the `webcam` feature)")
}

fn load_config(path: Option<&Path>) -> Result<AnalyzerConfig> {
    match path {
        None => Ok(AnalyzerConfig::default()),
        Some(p) => {
            let s =
                std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
            toml::from_str(&s).with_context(|| format!("parsing {}", p.display()))
        }
    }
}

fn run(a: RunArgs) -> Result<()> {
    let mopts = model_options(&a.model)?;
    models::check_models(&mopts, a.expressions)?;
    models::init_runtime()?;
    let analyzer = load_config(a.config.as_deref())?;
    let mapping = emotions::Mapping::load(a.emotions.as_deref())?;

    let source: Box<dyn capture::FrameSource> = match &a.images {
        Some(p) => Box::new(capture::ImageFolder::new(p, a.fps as f32, a.looping)?),
        None => {
            #[cfg(feature = "webcam")]
            {
                Box::new(capture::Webcam::open(a.camera, a.width, a.height, a.fps)?)
            }
            #[cfg(not(feature = "webcam"))]
            bail!("no webcam support in this build: use --images <folder>")
        }
    };
    let source_desc = source.describe();
    println!("Input: {source_desc}");
    println!("Models: {} ({:?})", mopts.dir.display(), mopts.provider);

    let hello = serde_json::to_string(&serde_json::json!({
        "type": "hello",
        "source": source_desc,
        "provider": format!("{:?}", mopts.provider),
        "expressions": a.expressions,
        "aus": facs::AUS,
        "config": &analyzer,
        "expression_rules": &mapping.rules,
    }))?;
    let recorder: pipeline::SharedRecorder = Arc::new(std::sync::Mutex::new(
        session::Recorder::new(analyzer.events.clone(), mapping),
    ));

    let (results_tx, _) = tokio::sync::broadcast::channel::<Arc<String>>(4);
    let (cmd_tx, cmd_rx) = mpsc::channel();
    let frames = pipeline::spawn_capture(source);
    let popts = pipeline::PipelineOptions {
        models: mopts,
        analyzer,
        expressions: a.expressions,
        preview_every: a.preview_every,
    };
    let tx = results_tx.clone();
    let rec = recorder.clone();
    let worker = std::thread::Builder::new()
        .name("pipeline".into())
        .spawn(move || {
            let r = pipeline::run(popts, frames, cmd_rx, tx, rec);
            if let Err(e) = &r {
                eprintln!("pipeline stopped: {e:#}");
            }
            r
        })?;

    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async move {
        let addr = SocketAddr::new(a.host, a.port);
        let server = tokio::spawn(server::serve(addr, results_tx, cmd_tx, hello, recorder));
        let done = tokio::task::spawn_blocking(move || worker.join());
        tokio::select! {
            r = server => { r??; }
            r = done => {
                match r {
                    Ok(Ok(Ok(()))) => println!("Input finished."),
                    Ok(Ok(Err(e))) => return Err(e),
                    _ => bail!("pipeline thread panicked"),
                }
            }
            _ = tokio::signal::ctrl_c() => {}
        }
        Ok(())
    })
}

fn check(a: CheckArgs) -> Result<()> {
    let mopts = model_options(&a.model)?;
    models::check_models(&mopts, false)?;
    models::init_runtime()?;
    let img = image::open(&a.image)
        .with_context(|| format!("reading {}", a.image.display()))?
        .to_rgb8();
    let frame = frame::Rgb::from_image(img);
    let mut tracker = face::FaceTracker::new(&mopts)?;
    let mut models = au::AuModels::new(&mopts, false)?;
    let t0 = std::time::Instant::now();
    let Some(f) = tracker.process(&frame)? else {
        bail!("no face found in {}", a.image.display())
    };
    let t1 = std::time::Instant::now();
    let crop = align::libreface_crop(&frame, &f.landmarks);
    let raw = models.run(&crop, false)?;
    let t2 = std::time::Instant::now();
    // A second pass from the tracked region, as in live use.
    let f2 = tracker
        .process(&frame)?
        .context("face lost on second pass")?;
    let t3 = std::time::Instant::now();
    let _ = models.run(&align::libreface_crop(&frame, &f2.landmarks), false)?;
    let t4 = std::time::Instant::now();

    let pose = analysis::head_pose(&f.landmarks);
    let (er, el) = analysis::eye_openness(&f.landmarks);
    println!("face confidence {:.3}", f.presence);
    println!(
        "head yaw {:.1} pitch {:.1} roll {:.1} deg; eye openness R {:.3} L {:.3}",
        pose.yaw, pose.pitch, pose.roll, er, el
    );
    println!("brightness {:.0}", crop.mean_luma());
    println!("\nAU  name                    presence  intensity(0-5)  tier");
    for info in facs::AUS.iter() {
        let p = info
            .presence_idx
            .map(|i| format!("{:.3}", raw.presence[i]))
            .unwrap_or_else(|| "-".into());
        let it = info
            .intensity_idx
            .map(|i| format!("{:.2}", raw.intensity[i]))
            .unwrap_or_else(|| "-".into());
        println!(
            "{:<3} {:<23} {:>8}  {:>14}  {:?}",
            info.au, info.name, p, it, info.tier
        );
    }
    println!(
        "\ntiming: detect+mesh {:.0} ms, align+AU {:.0} ms; tracked frame: mesh {:.0} ms, align+AU {:.0} ms",
        (t1 - t0).as_secs_f64() * 1e3,
        (t2 - t1).as_secs_f64() * 1e3,
        (t3 - t2).as_secs_f64() * 1e3,
        (t4 - t3).as_secs_f64() * 1e3
    );

    if let Some(dir) = a.dump {
        std::fs::create_dir_all(&dir)?;
        crop.to_image().save(dir.join("aligned.png"))?;
        let img_path = std::fs::canonicalize(&a.image)?;
        let j = serde_json::json!({
            "image": img_path,
            "landmarks": f.landmarks,
            "presence_raw": raw.presence,
            "intensity_raw": raw.intensity,
        });
        std::fs::write(dir.join("frame.json"), serde_json::to_string(&j)?)?;
        println!("wrote {}", dir.join("frame.json").display());
    }
    Ok(())
}
