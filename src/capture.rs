//! Frame sources: a live webcam (nokhwa) or a folder of still images (for testing,
//! replaying hand-coded clips exported as frames, and checking against the Python reference).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};

use crate::frame::Rgb;

pub trait FrameSource: Send {
    /// Next frame, or `None` when the source is finished.
    fn next_frame(&mut self) -> Result<Option<Rgb>>;
    fn describe(&self) -> String;
}

// ---------------------------------------------------------------- image folder

pub struct ImageFolder {
    files: Vec<PathBuf>,
    pos: usize,
    looping: bool,
    interval: Duration,
    last: Option<Instant>,
}

impl ImageFolder {
    /// `path` may be one image or a folder of .png/.jpg files (sorted by name).
    pub fn new(path: &Path, fps: f32, looping: bool) -> Result<Self> {
        let mut files = Vec::new();
        if path.is_dir() {
            for e in std::fs::read_dir(path)? {
                let p = e?.path();
                let ext = p
                    .extension()
                    .and_then(|x| x.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if matches!(ext.as_str(), "png" | "jpg" | "jpeg") {
                    files.push(p);
                }
            }
            files.sort();
        } else {
            files.push(path.to_path_buf());
        }
        if files.is_empty() {
            bail!("no .png or .jpg images in {}", path.display());
        }
        Ok(Self {
            files,
            pos: 0,
            looping,
            interval: Duration::from_secs_f32(1.0 / fps.max(0.1)),
            last: None,
        })
    }
}

impl FrameSource for ImageFolder {
    fn next_frame(&mut self) -> Result<Option<Rgb>> {
        if self.pos >= self.files.len() {
            if !self.looping {
                return Ok(None);
            }
            self.pos = 0;
        }
        if let Some(last) = self.last {
            let el = last.elapsed();
            if el < self.interval {
                std::thread::sleep(self.interval - el);
            }
        }
        self.last = Some(Instant::now());
        let p = &self.files[self.pos];
        self.pos += 1;
        let img = image::open(p)
            .with_context(|| format!("reading {}", p.display()))?
            .to_rgb8();
        Ok(Some(Rgb::from_image(img)))
    }

    fn describe(&self) -> String {
        format!("{} image(s)", self.files.len())
    }
}

// ---------------------------------------------------------------- webcam

#[cfg(feature = "webcam")]
pub use webcam::{list_cameras, Webcam};

#[cfg(feature = "webcam")]
mod webcam {
    use super::*;
    use nokhwa::pixel_format::RgbFormat;
    use nokhwa::utils::{
        ApiBackend, CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType,
        Resolution,
    };
    use nokhwa::Camera;

    pub fn list_cameras() -> Result<Vec<String>> {
        let backend = nokhwa::native_api_backend().unwrap_or(ApiBackend::Auto);
        let cams = nokhwa::query(backend).context("listing cameras")?;
        Ok(cams
            .iter()
            .map(|c| format!("{}: {} ({})", c.index(), c.human_name(), c.description()))
            .collect())
    }

    pub struct Webcam {
        cam: Camera,
        desc: String,
    }

    // nokhwa's Camera holds OS handles that are only used from the capture thread.
    unsafe impl Send for Webcam {}

    impl Webcam {
        pub fn open(index: u32, width: u32, height: u32, fps: u32) -> Result<Self> {
            let want = CameraFormat::new(Resolution::new(width, height), FrameFormat::MJPEG, fps);
            let req = RequestedFormat::new::<RgbFormat>(RequestedFormatType::Closest(want));
            let mut cam = Camera::new(CameraIndex::Index(index), req).with_context(|| {
                format!("opening camera {index} (try `facs-live cameras` to list them)")
            })?;
            cam.open_stream().context("starting camera stream")?;
            let f = cam.camera_format();
            let desc = format!(
                "camera {index} \"{}\" {}x{} {} @ {} fps",
                cam.info().human_name(),
                f.resolution().width(),
                f.resolution().height(),
                f.format(),
                f.frame_rate()
            );
            Ok(Self { cam, desc })
        }
    }

    impl FrameSource for Webcam {
        fn next_frame(&mut self) -> Result<Option<Rgb>> {
            let buf = self.cam.frame().context("reading camera frame")?;
            let res = buf.resolution();
            let rgb = decode(
                buf.buffer(),
                res.width() as usize,
                res.height() as usize,
                buf.source_frame_format(),
            )?;
            Ok(Some(rgb))
        }

        fn describe(&self) -> String {
            self.desc.clone()
        }
    }

    impl Drop for Webcam {
        fn drop(&mut self) {
            let _ = self.cam.stop_stream();
        }
    }

    fn decode(data: &[u8], w: usize, h: usize, fmt: FrameFormat) -> Result<Rgb> {
        Ok(match fmt {
            FrameFormat::MJPEG => {
                let img = image::load_from_memory_with_format(data, image::ImageFormat::Jpeg)
                    .context("decoding MJPEG frame")?
                    .to_rgb8();
                Rgb::from_image(img)
            }
            FrameFormat::YUYV => super::yuyv_to_rgb(data, w, h)?,
            FrameFormat::NV12 => super::nv12_to_rgb(data, w, h)?,
            FrameFormat::GRAY => {
                let mut out = Rgb::new(w, h);
                for (i, &g) in data.iter().take(w * h).enumerate() {
                    out.data[i * 3..i * 3 + 3].copy_from_slice(&[g, g, g]);
                }
                out
            }
            FrameFormat::RAWRGB => Rgb::from_raw(w, h, data[..w * h * 3].to_vec()),
            FrameFormat::RAWBGR => {
                let mut v = data[..w * h * 3].to_vec();
                for p in v.chunks_exact_mut(3) {
                    p.swap(0, 2);
                }
                Rgb::from_raw(w, h, v)
            }
        })
    }
}

#[inline]
fn yuv_px(y: f32, u: f32, v: f32) -> [u8; 3] {
    // BT.601 limited range, as webcams use.
    let c = (y - 16.0) * 1.164;
    let d = u - 128.0;
    let e = v - 128.0;
    [
        (c + 1.596 * e).round().clamp(0.0, 255.0) as u8,
        (c - 0.392 * d - 0.813 * e).round().clamp(0.0, 255.0) as u8,
        (c + 2.017 * d).round().clamp(0.0, 255.0) as u8,
    ]
}

pub fn yuyv_to_rgb(data: &[u8], w: usize, h: usize) -> Result<Rgb> {
    if data.len() < w * h * 2 {
        bail!("short YUYV frame");
    }
    let mut out = Rgb::new(w, h);
    for (i, q) in data.chunks_exact(4).take(w * h / 2).enumerate() {
        let (y0, u, y1, v) = (q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32);
        out.data[i * 6..i * 6 + 3].copy_from_slice(&yuv_px(y0, u, v));
        out.data[i * 6 + 3..i * 6 + 6].copy_from_slice(&yuv_px(y1, u, v));
    }
    Ok(out)
}

pub fn nv12_to_rgb(data: &[u8], w: usize, h: usize) -> Result<Rgb> {
    if data.len() < w * h * 3 / 2 {
        bail!("short NV12 frame");
    }
    let (ys, uv) = data.split_at(w * h);
    let mut out = Rgb::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let i = (y / 2) * w + (x / 2) * 2;
            let px = yuv_px(ys[y * w + x] as f32, uv[i] as f32, uv[i + 1] as f32);
            out.data[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&px);
        }
    }
    Ok(out)
}
