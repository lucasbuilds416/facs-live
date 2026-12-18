//! The processing loop: capture thread -> (latest frame only) -> face tracking ->
//! alignment -> AU models -> analysis -> JSON broadcast to browser clients.

use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::time::Instant;

use anyhow::Result;
use base64::Engine;
use serde::Serialize;
use tokio::sync::broadcast;

use crate::align;
use crate::analysis::{Analysis, Analyzer, AnalyzerConfig};
use crate::au::AuModels;
use crate::capture::FrameSource;
use crate::face::FaceTracker;
use crate::frame::Rgb;
use crate::models::ModelOptions;
use crate::session::{FrameEvents, Recorder, Summary};

#[derive(Debug, Clone, Copy, serde::Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum Command {
    Recalibrate,
    ResetSession,
}

pub struct PipelineOptions {
    pub models: ModelOptions,
    pub analyzer: AnalyzerConfig,
    pub expressions: bool,
    /// Send the aligned face crop to the browser every N processed frames (0 = never).
    pub preview_every: u32,
}

pub type SharedRecorder = std::sync::Arc<std::sync::Mutex<Recorder>>;

#[derive(Serialize)]
struct FrameMsg<'a> {
    r#type: &'static str,
    /// Seconds since the session started.
    t: f64,
    fps: f32,
    /// Milliseconds spent on this frame (tracking + models + analysis).
    proc_ms: f32,
    face: bool,
    redetected: bool,
    analysis: Option<&'a Analysis>,
    events: &'a FrameEvents,
    #[serde(skip_serializing_if = "Option::is_none")]
    summary: Option<Summary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    preview: Option<String>,
}

/// Spawn the capture thread. Only the newest frame is kept, so slow inference never
/// builds up a backlog (latency stays low; fps drops instead).
pub fn spawn_capture(mut source: Box<dyn FrameSource>) -> Receiver<Option<Rgb>> {
    let (tx, rx): (SyncSender<Option<Rgb>>, _) = mpsc::sync_channel(1);
    std::thread::Builder::new()
        .name("capture".into())
        .spawn(move || loop {
            match source.next_frame() {
                Ok(Some(f)) => match tx.try_send(Some(f)) {
                    Ok(()) | Err(TrySendError::Full(_)) => {}
                    Err(TrySendError::Disconnected(_)) => return,
                },
                Ok(None) => {
                    let _ = tx.send(None);
                    return;
                }
                Err(e) => {
                    eprintln!("capture error: {e:#}");
                    std::thread::sleep(std::time::Duration::from_millis(200));
                }
            }
        })
        .expect("spawn capture thread");
    rx
}

pub fn run(
    opts: PipelineOptions,
    frames: Receiver<Option<Rgb>>,
    commands: Receiver<Command>,
    out: broadcast::Sender<std::sync::Arc<String>>,
    recorder: SharedRecorder,
) -> Result<()> {
    let mut tracker = FaceTracker::new(&opts.models)?;
    let mut aus = AuModels::new(&opts.models, opts.expressions)?;
    let mut analyzer = Analyzer::new(opts.analyzer.clone());
    let start = Instant::now();
    let mut fps = 0f32;
    let mut last = Instant::now();
    let mut n: u64 = 0;

    while let Ok(Some(frame)) = frames.recv() {
        while let Ok(cmd) = commands.try_recv() {
            match cmd {
                Command::Recalibrate => analyzer.recalibrate(),
                Command::ResetSession => recorder.lock().unwrap().reset(),
            }
        }
        let t0 = Instant::now();
        let t = start.elapsed().as_secs_f64();
        let face = tracker.process(&frame)?;
        let mut analysis = None;
        let mut preview = None;
        let redetected = face.as_ref().is_some_and(|f| f.redetected);
        if let Some(face) = &face {
            let crop = align::libreface_crop(&frame, &face.landmarks);
            let raw = aus.run(&crop, opts.expressions)?;
            analysis =
                Some(analyzer.update(t, &raw, &face.landmarks, crop.mean_luma(), face.presence));
            if opts.preview_every > 0 && n % opts.preview_every as u64 == 0 {
                preview = Some(jpeg_data_url(&crop));
            }
        }
        let (events, summary) = {
            let mut rec = recorder.lock().unwrap();
            let ev = rec.frame(t, analysis.as_ref());
            // The summary is cheap but does not need to go out every frame.
            let summary = (n % 10 == 0 || !ev.finished.is_empty()).then(|| rec.summary());
            (ev, summary)
        };
        n += 1;
        let dt = last.elapsed().as_secs_f32().max(1e-3);
        last = Instant::now();
        fps = if fps == 0.0 {
            1.0 / dt
        } else {
            fps * 0.9 + 0.1 / dt
        };
        let msg = FrameMsg {
            r#type: "frame",
            t,
            fps,
            proc_ms: t0.elapsed().as_secs_f32() * 1000.0,
            face: face.is_some(),
            redetected,
            analysis: analysis.as_ref(),
            events: &events,
            summary,
            preview,
        };
        // No receivers (no browser open) is fine.
        let _ = out.send(std::sync::Arc::new(serde_json::to_string(&msg)?));
    }
    Ok(())
}

fn jpeg_data_url(img: &Rgb) -> String {
    let mut buf = Vec::new();
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, 70);
    if enc
        .encode(
            &img.data,
            img.width as u32,
            img.height as u32,
            image::ExtendedColorType::Rgb8,
        )
        .is_err()
    {
        return String::new();
    }
    format!(
        "data:image/jpeg;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&buf)
    )
}
