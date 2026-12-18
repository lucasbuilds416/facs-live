//! Turns raw model outputs into what the dashboard shows: per-person neutral baseline,
//! baseline-relative intensity bands, reliability tiers, blink handling, head pose and
//! lighting checks.

use std::collections::VecDeque;

use serde::Serialize;

use crate::au::AuRaw;
use crate::events::{EventConfig, Smoother};
use crate::facs::{Band, BandThresholds, Region, Tier, AUS};

#[derive(Clone, Debug, Serialize, serde::Deserialize)]
#[serde(default)]
pub struct AnalyzerConfig {
    /// Seconds of usable neutral-face frames to average for the baseline.
    pub calibration_secs: f32,
    pub bands: BandThresholds,
    /// Presence-only AUs count as present when probability >= this ...
    pub presence_threshold: f32,
    /// ... and is at least this much above the person's neutral baseline.
    pub presence_margin: f32,
    /// Frames beyond these head angles (degrees) are marked low confidence (Girard et al. 2014
    /// found errors rise with head turn; their data stayed mostly within 20 degrees).
    pub max_yaw_deg: f32,
    pub max_pitch_deg: f32,
    /// Mean brightness of the face crop (0-255) outside this range is marked low confidence.
    pub min_brightness: f32,
    pub max_brightness: f32,
    /// Smoothing and event settings (Phase 2).
    pub events: EventConfig,
}

impl Default for AnalyzerConfig {
    fn default() -> Self {
        Self {
            calibration_secs: 3.0,
            bands: BandThresholds::default(),
            presence_threshold: 0.5,
            presence_margin: 0.15,
            max_yaw_deg: 20.0,
            max_pitch_deg: 20.0,
            min_brightness: 50.0,
            max_brightness: 215.0,
            events: EventConfig::default(),
        }
    }
}

// ---------------------------------------------------------------- output types

#[derive(Clone, Debug, Serialize)]
pub struct AuReading {
    pub au: u8,
    pub name: &'static str,
    pub region: Region,
    pub tier: Tier,
    pub kappa: f32,
    /// "intensity" (0-5 score available) or "presence" (probability only).
    pub kind: &'static str,
    /// Raw model intensity 0-5, if this AU has one.
    pub intensity: Option<f32>,
    /// Raw presence probability 0-1, if this AU has one.
    pub probability: Option<f32>,
    /// Neutral-baseline value of the main measure (intensity or probability).
    pub baseline: f32,
    /// Main measure minus baseline, floored at 0.
    pub relative: f32,
    /// Display band (intensity AUs only).
    pub band: Option<Band>,
    pub present: bool,
    /// Value held from before an eye closure (eye-region AUs during blinks).
    pub held: bool,
    /// Set when this AU and its usual confusion partner are both present.
    pub maybe_confused_with: Option<u8>,
    /// Level of `relative` at which an event starts (trace level).
    #[serde(skip)]
    pub trace_threshold: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct HeadPose {
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct Quality {
    pub ok: bool,
    pub reasons: Vec<&'static str>,
    pub brightness: f32,
    pub face_confidence: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EyeEventKind {
    /// AU45: both eyes close and reopen within 0.5 s.
    Blink,
    /// Both eyes closed 0.5-2 s.
    SlowClosure,
    /// AU43: both eyes closed 2 s or longer.
    EyesClosed,
    /// AU46: one eye closes while the other stays open, under 2 s.
    Wink,
}

#[derive(Clone, Debug, Serialize)]
pub struct EyeEvent {
    pub kind: EyeEventKind,
    pub au: u8,
    pub start: f64,
    pub duration: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Eyes {
    pub openness_right: f32,
    pub openness_left: f32,
    pub closed_right: bool,
    pub closed_left: bool,
    pub blinks: u32,
    pub blinks_per_min: f32,
    /// Set on the frame an eye event finishes.
    pub event: Option<EyeEvent>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "snake_case", tag = "state")]
pub enum Calibration {
    /// Waiting for a face.
    Waiting,
    Collecting {
        progress: f32,
    },
    Done {
        at: f64,
    },
}

#[derive(Clone, Debug, Serialize)]
pub struct Analysis {
    pub aus: Vec<AuReading>,
    pub head: HeadPose,
    pub quality: Quality,
    pub eyes: Eyes,
    pub calibration: Calibration,
    pub expressions: Option<Vec<(&'static str, f32)>>,
}

// ---------------------------------------------------------------- geometry

/// Eye aspect ratio per eye from mesh landmarks: (right eye = image-left eye).
pub fn eye_openness(lm: &[[f32; 3]]) -> (f32, f32) {
    let d = |a: usize, b: usize| {
        let (dx, dy) = (lm[a][0] - lm[b][0], lm[a][1] - lm[b][1]);
        (dx * dx + dy * dy).sqrt()
    };
    let ear = |p1, p2, p3, p4, p5, p6| (d(p2, p6) + d(p3, p5)) / (2.0 * d(p1, p4)).max(1e-3);
    (
        ear(33, 160, 158, 133, 153, 144),
        ear(362, 385, 387, 263, 373, 380),
    )
}

/// Approximate head angles in degrees from the mesh. Yaw is positive when the face turns
/// toward the image's right, pitch positive when the chin goes up. Rough; for quality gating.
pub fn head_pose(lm: &[[f32; 3]]) -> HeadPose {
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    // Outer eye corners and mouth corners lie close to one plane on most faces.
    let mid = |a: [f32; 3], b: [f32; 3]| {
        [
            (a[0] + b[0]) * 0.5,
            (a[1] + b[1]) * 0.5,
            (a[2] + b[2]) * 0.5,
        ]
    };
    let x = sub(lm[263], lm[33]); // across the eyes, toward image right
    let y = sub(mid(lm[61], lm[291]), mid(lm[33], lm[263])); // eyes to mouth, down
    let z = [
        x[1] * y[2] - x[2] * y[1],
        x[2] * y[0] - x[0] * y[2],
        x[0] * y[1] - x[1] * y[0],
    ];
    let deg = 180.0 / std::f32::consts::PI;
    let yaw = z[0].atan2(z[2]) * deg;
    let pitch = (-z[1]).atan2((z[0] * z[0] + z[2] * z[2]).sqrt()) * deg;
    let roll = x[1].atan2(x[0]) * deg;
    HeadPose {
        yaw: -yaw,
        pitch: -pitch,
        roll,
    }
}

// ---------------------------------------------------------------- blinks

const CLOSE_RATIO: f32 = 0.55;
const OPEN_RATIO: f32 = 0.70;
const HOLD_AFTER_SECS: f64 = 0.10;

#[derive(Default)]
struct BlinkTracker {
    history: VecDeque<(f32, f32)>,
    closed: [bool; 2],
    episode_start: Option<f64>,
    both_closed_ever: bool,
    last_end: f64,
    blink_times: VecDeque<f64>,
    blinks: u32,
}

impl BlinkTracker {
    fn open_reference(&self) -> (f32, f32) {
        // 80th percentile of recent openness: robust to the blinks themselves.
        let pct = |f: fn(&(f32, f32)) -> f32| {
            let mut v: Vec<f32> = self.history.iter().map(f).collect();
            if v.is_empty() {
                return 0.3;
            }
            v.sort_by(|a, b| a.total_cmp(b));
            v[((v.len() - 1) as f32 * 0.8) as usize]
        };
        (pct(|p| p.0), pct(|p| p.1))
    }

    fn update(&mut self, t: f64, open: (f32, f32)) -> (Option<EyeEvent>, bool) {
        self.history.push_back(open);
        if self.history.len() > 150 {
            self.history.pop_front();
        }
        let refs = self.open_reference();
        let vals = [open.0, open.1];
        let r = [refs.0, refs.1];
        for i in 0..2 {
            if self.closed[i] {
                if vals[i] > r[i] * OPEN_RATIO {
                    self.closed[i] = false;
                }
            } else if self.history.len() > 15 && vals[i] < r[i] * CLOSE_RATIO {
                self.closed[i] = true;
            }
        }
        let any = self.closed[0] || self.closed[1];
        if self.closed[0] && self.closed[1] {
            self.both_closed_ever = true;
        }
        let mut event = None;
        match (self.episode_start, any) {
            (None, true) => {
                self.episode_start = Some(t);
                self.both_closed_ever = self.closed[0] && self.closed[1];
            }
            (Some(start), false) => {
                let d = t - start;
                let kind = if self.both_closed_ever {
                    Some(if d < 0.5 {
                        EyeEventKind::Blink
                    } else if d < 2.0 {
                        EyeEventKind::SlowClosure
                    } else {
                        EyeEventKind::EyesClosed
                    })
                } else if (0.1..2.0).contains(&d) {
                    Some(EyeEventKind::Wink)
                } else {
                    None
                };
                if let Some(kind) = kind {
                    if kind == EyeEventKind::Blink {
                        self.blinks += 1;
                        self.blink_times.push_back(t);
                    }
                    let au = match kind {
                        EyeEventKind::Blink | EyeEventKind::SlowClosure => 45,
                        EyeEventKind::EyesClosed => 43,
                        EyeEventKind::Wink => 46,
                    };
                    event = Some(EyeEvent {
                        kind,
                        au,
                        start,
                        duration: d,
                    });
                }
                self.episode_start = None;
                self.last_end = t;
            }
            _ => {}
        }
        while self.blink_times.front().is_some_and(|&b| t - b > 60.0) {
            self.blink_times.pop_front();
        }
        let hold = any || (t - self.last_end) < HOLD_AFTER_SECS;
        (event, hold)
    }

    fn rate(&self, session_secs: f64) -> f32 {
        let window = session_secs.clamp(10.0, 60.0);
        (self.blink_times.len() as f64 * 60.0 / window) as f32
    }
}

// ---------------------------------------------------------------- analyzer

#[derive(Default, Clone)]
struct Baseline {
    n: usize,
    intensity: [f64; 12],
    presence: [f64; 12],
}

pub struct Analyzer {
    pub cfg: AnalyzerConfig,
    baseline: Option<Baseline>,
    collecting: Option<(Baseline, f64)>,
    calibrated_at: Option<f64>,
    blinks: BlinkTracker,
    last_good: Option<AuRaw>,
    last_t: Option<f64>,
    smooth_i: [Smoother; 12],
    smooth_p: [Smoother; 12],
}

/// AUs around the eyes whose scores are unreliable while the eyes are shut.
const EYE_AUS: [u8; 3] = [5, 6, 7];

impl Analyzer {
    pub fn new(cfg: AnalyzerConfig) -> Self {
        Self {
            cfg,
            baseline: None,
            collecting: Some((Baseline::default(), 0.0)),
            calibrated_at: None,
            blinks: BlinkTracker::default(),
            last_good: None,
            last_t: None,
            smooth_i: [Smoother::default(); 12],
            smooth_p: [Smoother::default(); 12],
        }
    }

    /// Start a fresh neutral-face calibration (the old baseline stays in use until it finishes).
    pub fn recalibrate(&mut self) {
        self.collecting = Some((Baseline::default(), 0.0));
    }

    pub fn update(
        &mut self,
        t: f64,
        raw: &AuRaw,
        lm: &[[f32; 3]],
        face_brightness: f32,
        face_confidence: f32,
    ) -> Analysis {
        let dt = self.last_t.map(|p| (t - p).clamp(0.0, 0.5)).unwrap_or(0.0);
        self.last_t = Some(t);

        let head = head_pose(lm);
        let open = eye_openness(lm);
        let (event, eyes_hold) = self.blinks.update(t, open);

        let mut reasons = Vec::new();
        if head.yaw.abs() > self.cfg.max_yaw_deg {
            reasons.push("head turned");
        }
        if head.pitch.abs() > self.cfg.max_pitch_deg {
            reasons.push("head tilted up/down");
        }
        if face_brightness < self.cfg.min_brightness {
            reasons.push("face too dark");
        }
        if face_brightness > self.cfg.max_brightness {
            reasons.push("face too bright");
        }
        let quality_ok = reasons.is_empty();

        // Calibration: average good, eyes-open frames.
        if let Some((acc, secs)) = self.collecting.as_mut() {
            if quality_ok && !eyes_hold {
                acc.n += 1;
                for i in 0..12 {
                    acc.intensity[i] += raw.intensity[i] as f64;
                    acc.presence[i] += raw.presence[i] as f64;
                }
                *secs += dt;
            }
            if *secs >= self.cfg.calibration_secs as f64 && acc.n > 0 {
                let mut b = acc.clone();
                for i in 0..12 {
                    b.intensity[i] /= b.n as f64;
                    b.presence[i] /= b.n as f64;
                }
                self.baseline = Some(b);
                self.calibrated_at = Some(t);
                self.collecting = None;
            }
        }
        let calibration = match (&self.collecting, self.calibrated_at) {
            (Some((_, secs)), _) => Calibration::Collecting {
                progress: (*secs as f32 / self.cfg.calibration_secs).min(1.0),
            },
            (None, Some(at)) => Calibration::Done { at },
            (None, None) => Calibration::Waiting,
        };

        // Temporal smoothing of the scores shown and used for events.
        let tau = self.cfg.events.smoothing_secs;
        let mut smoothed = raw.clone();
        for i in 0..12 {
            smoothed.intensity[i] = self.smooth_i[i].update(raw.intensity[i], dt, tau);
            smoothed.presence[i] = self.smooth_p[i].update(raw.presence[i], dt, tau);
        }
        let raw = &smoothed;

        // During eye closures, hold eye-region AUs at their last open-eye values.
        if !eyes_hold {
            self.last_good = Some(raw.clone());
        }
        let held_src = self.last_good.clone().unwrap_or_else(|| raw.clone());

        let mut aus: Vec<AuReading> = AUS
            .iter()
            .map(|info| {
                let held = eyes_hold && EYE_AUS.contains(&info.au);
                let src = if held { &held_src } else { raw };
                let intensity = info.intensity_idx.map(|i| src.intensity[i]);
                let probability = info.presence_idx.map(|i| src.presence[i]);
                let (kind, baseline, value) = match (info.intensity_idx, info.presence_idx) {
                    (Some(i), _) => (
                        "intensity",
                        self.baseline
                            .as_ref()
                            .map(|b| b.intensity[i] as f32)
                            .unwrap_or(0.0),
                        src.intensity[i],
                    ),
                    (None, Some(p)) => (
                        "presence",
                        self.baseline
                            .as_ref()
                            .map(|b| b.presence[p] as f32)
                            .unwrap_or(0.0),
                        src.presence[p],
                    ),
                    (None, None) => unreachable!("every AU has a model head"),
                };
                let relative = (value - baseline).max(0.0);
                let (band, present) = if kind == "intensity" {
                    let band = self.cfg.bands.band(relative);
                    (Some(band), band >= Band::Low)
                } else {
                    (
                        None,
                        value >= self.cfg.presence_threshold
                            && relative >= self.cfg.presence_margin,
                    )
                };
                AuReading {
                    au: info.au,
                    name: info.name,
                    region: info.region,
                    tier: info.tier,
                    kappa: info.kappa,
                    kind,
                    intensity,
                    probability,
                    baseline,
                    relative,
                    band,
                    present,
                    held,
                    maybe_confused_with: None,
                    trace_threshold: if kind == "intensity" {
                        self.cfg.bands.trace
                    } else {
                        self.cfg.presence_margin * 0.5
                    },
                }
            })
            .collect();

        // Flag confusable pairs (AU6/7, AU9/10, AU23/24) when both fire.
        let present: Vec<u8> = aus.iter().filter(|a| a.present).map(|a| a.au).collect();
        for a in aus.iter_mut() {
            if let Some(other) = crate::facs::info(a.au).and_then(|i| i.confusable_with) {
                if a.present && present.contains(&other) {
                    a.maybe_confused_with = Some(other);
                }
            }
        }

        let session = t;
        Analysis {
            aus,
            head,
            quality: Quality {
                ok: quality_ok,
                reasons,
                brightness: face_brightness,
                face_confidence,
            },
            eyes: Eyes {
                openness_right: open.0,
                openness_left: open.1,
                closed_right: self.blinks.closed[0],
                closed_left: self.blinks.closed[1],
                blinks: self.blinks.blinks,
                blinks_per_min: self.blinks.rate(session),
                event,
            },
            calibration,
            expressions: raw.expressions.map(|e| {
                crate::au::EXPRESSIONS
                    .iter()
                    .copied()
                    .zip(e.iter().copied())
                    .collect()
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blink_is_detected_and_counted() {
        let mut b = BlinkTracker::default();
        let mut t = 0.0;
        let mut events = vec![];
        let mut step = |open: f32, b: &mut BlinkTracker| {
            t += 1.0 / 30.0;
            if let (Some(e), _) = b.update(t, (open, open)) {
                events.push(e.kind);
            }
        };
        for _ in 0..60 {
            step(0.30, &mut b);
        }
        for _ in 0..4 {
            step(0.05, &mut b); // ~0.13 s closed
        }
        for _ in 0..30 {
            step(0.30, &mut b);
        }
        for _ in 0..80 {
            step(0.05, &mut b); // ~2.7 s closed
        }
        for _ in 0..5 {
            step(0.30, &mut b);
        }
        assert_eq!(events, vec![EyeEventKind::Blink, EyeEventKind::EyesClosed]);
        assert_eq!(b.blinks, 1);
    }

    #[test]
    fn wink_is_one_eye() {
        let mut b = BlinkTracker::default();
        let mut t = 0.0;
        let mut kinds = vec![];
        for i in 0..120 {
            t += 1.0 / 30.0;
            let right = if (60..75).contains(&i) { 0.05 } else { 0.3 };
            if let (Some(e), _) = b.update(t, (right, 0.3)) {
                kinds.push(e.kind);
            }
        }
        assert_eq!(kinds, vec![EyeEventKind::Wink]);
    }

    #[test]
    fn bands() {
        let th = BandThresholds::default();
        assert_eq!(th.band(0.2), Band::None);
        assert_eq!(th.band(0.7), Band::Trace);
        assert_eq!(th.band(1.2), Band::Low);
        assert_eq!(th.band(2.0), Band::Medium);
        assert_eq!(th.band(4.0), Band::High);
    }
}
