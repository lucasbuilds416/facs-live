//! Session record: AU events, expression-rule events, eye events, and the running summary
//! that is the dashboard's main view. Kept in memory only; nothing is written to disk.
//! Girard et al. (2014) found automated coding agrees with humans far better at the session
//! level (how often each AU occurs) than frame by frame, so the summary is the headline.

use std::collections::BTreeMap;

use serde::Serialize;

use crate::analysis::{Analysis, EyeEvent};
use crate::emotions::{Mapping, Match};
use crate::events::{Event, EventConfig, EventTracker, Ongoing, Sample};
use crate::facs::{Tier, AUS};

#[derive(Default, Clone, Serialize)]
struct AuStats {
    events: u32,
    brief_events: u32,
    active_secs: f64,
    max_peak: f32,
}

#[derive(Default, Clone, Serialize)]
struct RuleStats {
    family: String,
    events: u32,
    active_secs: f64,
}

#[derive(Serialize)]
pub struct AuSummary {
    pub au: u8,
    pub name: &'static str,
    pub tier: Tier,
    pub events: u32,
    pub per_min: f32,
    /// Share of face-tracked time this AU was in an event, percent.
    pub active_pct: f32,
    pub mean_secs: f32,
    pub brief_events: u32,
    pub max_peak: f32,
}

#[derive(Serialize)]
pub struct RuleSummary {
    pub name: String,
    pub family: String,
    pub events: u32,
    pub active_secs: f32,
}

#[derive(Serialize)]
pub struct Summary {
    pub duration_secs: f32,
    pub face_pct: f32,
    pub quality_ok_pct: f32,
    pub calibrated: bool,
    pub blinks: u32,
    pub blinks_per_min: f32,
    pub aus: Vec<AuSummary>,
    pub expressions: Vec<RuleSummary>,
    /// Expression events per family (positive, negative, rejection, surprise, other).
    pub families: BTreeMap<String, u32>,
}

/// What changed on this frame.
#[derive(Serialize, Default)]
pub struct FrameEvents {
    pub matches: Vec<Match>,
    pub ongoing: Vec<Ongoing>,
    pub finished: Vec<Event>,
}

pub struct Recorder {
    pub cfg: EventConfig,
    mapping: Mapping,
    aus: EventTracker,
    rules: EventTracker,
    start: Option<f64>,
    last_t: f64,
    last_dt: f64,
    frames: u64,
    face_frames: u64,
    ok_frames: u64,
    face_secs: f64,
    calibrated: bool,
    blinks: u32,
    blink_offset: u32,
    au_stats: BTreeMap<u8, AuStats>,
    rule_stats: BTreeMap<String, RuleStats>,
    au_events: Vec<Event>,
    rule_events: Vec<Event>,
    eye_events: Vec<EyeEvent>,
}

impl Recorder {
    pub fn new(cfg: EventConfig, mapping: Mapping) -> Self {
        Self {
            cfg,
            mapping,
            aus: EventTracker::default(),
            rules: EventTracker::default(),
            start: None,
            last_t: 0.0,
            last_dt: 0.0,
            frames: 0,
            face_frames: 0,
            ok_frames: 0,
            face_secs: 0.0,
            calibrated: false,
            blinks: 0,
            blink_offset: 0,
            au_stats: BTreeMap::new(),
            rule_stats: BTreeMap::new(),
            au_events: Vec::new(),
            rule_events: Vec::new(),
            eye_events: Vec::new(),
        }
    }

    /// Start a new session (keeps the neutral baseline).
    pub fn reset(&mut self) {
        let cfg = self.cfg.clone();
        let mapping = std::mem::replace(&mut self.mapping, Mapping { rules: vec![] });
        let blinks_seen = self.blink_offset + self.blinks;
        *self = Self::new(cfg, mapping);
        self.blink_offset = blinks_seen;
    }

    pub fn frame(&mut self, t: f64, analysis: Option<&Analysis>) -> FrameEvents {
        self.start.get_or_insert(t);
        let dt = if self.frames == 0 {
            0.0
        } else {
            (t - self.last_t).clamp(0.0, 0.5)
        };
        self.last_t = t;
        self.last_dt = dt;
        self.frames += 1;
        let mut out = FrameEvents::default();
        let Some(a) = analysis else {
            // Face lost: close everything at the last seen time.
            let mut done = self.aus.flush(&self.cfg);
            done.extend(self.rules.flush(&self.cfg));
            self.record(&mut out, done);
            return out;
        };
        self.face_frames += 1;
        self.face_secs += dt;
        if a.quality.ok {
            self.ok_frames += 1;
        }
        if let Some(e) = &a.eyes.event {
            self.eye_events.push(e.clone());
        }
        self.blinks = a.eyes.blinks.saturating_sub(self.blink_offset);
        self.calibrated = matches!(a.calibration, crate::analysis::Calibration::Done { .. });
        if !self.calibrated {
            // Without a baseline, "above neutral" means nothing yet.
            return out;
        }

        let samples: Vec<(String, Option<u8>, Sample)> = a
            .aus
            .iter()
            .map(|r| {
                let (active, value) = match r.kind {
                    "intensity" => (r.relative >= r.trace_threshold, r.relative),
                    _ => (
                        r.relative >= r.trace_threshold,
                        r.probability.unwrap_or(0.0),
                    ),
                };
                (
                    format!("AU{}", r.au),
                    Some(r.au),
                    Sample {
                        active,
                        present: r.present,
                        value,
                        band: r.band,
                    },
                )
            })
            .collect();
        let mut done = self.aus.update(&self.cfg, t, a.quality.ok, &samples);

        let present: Vec<u8> = a.aus.iter().filter(|r| r.present).map(|r| r.au).collect();
        out.matches = self.mapping.matches(&present);
        let rule_samples: Vec<(String, Option<u8>, Sample)> = self
            .mapping
            .rules
            .iter()
            .map(|r| {
                let on = out.matches.iter().any(|m| m.name == r.name);
                (
                    r.name.clone(),
                    None,
                    Sample {
                        active: on,
                        present: on,
                        value: f32::from(u8::from(on)),
                        band: None,
                    },
                )
            })
            .collect();
        done.extend(self.rules.update(&self.cfg, t, a.quality.ok, &rule_samples));
        self.record(&mut out, done);
        out.ongoing = self.aus.ongoing();
        out.ongoing.extend(self.rules.ongoing());
        out
    }

    fn record(&mut self, out: &mut FrameEvents, done: Vec<Event>) {
        for e in done {
            if let Some(au) = e.au {
                let s = self.au_stats.entry(au).or_default();
                s.events += 1;
                s.brief_events += u32::from(e.brief);
                s.active_secs += e.duration;
                s.max_peak = s.max_peak.max(e.peak);
                self.au_events.push(e.clone());
            } else {
                let family = self
                    .mapping
                    .rules
                    .iter()
                    .find(|r| r.name == e.key)
                    .map(|r| r.family.clone())
                    .unwrap_or_else(|| "other".into());
                let s = self.rule_stats.entry(e.key.clone()).or_default();
                s.family = family;
                s.events += 1;
                s.active_secs += e.duration;
                self.rule_events.push(e.clone());
            }
            out.finished.push(e);
        }
    }

    pub fn summary(&self) -> Summary {
        let duration = (self.last_t - self.start.unwrap_or(self.last_t)) as f32;
        let mins = (self.face_secs as f32 / 60.0).max(1.0 / 60.0);
        let face = self.face_secs.max(1e-6) as f32;
        let aus = AUS
            .iter()
            .map(|i| {
                let s = self.au_stats.get(&i.au).cloned().unwrap_or_default();
                AuSummary {
                    au: i.au,
                    name: i.name,
                    tier: i.tier,
                    events: s.events,
                    per_min: s.events as f32 / mins,
                    active_pct: (s.active_secs as f32 / face * 100.0).min(100.0),
                    mean_secs: if s.events > 0 {
                        s.active_secs as f32 / s.events as f32
                    } else {
                        0.0
                    },
                    brief_events: s.brief_events,
                    max_peak: s.max_peak,
                }
            })
            .collect();
        let mut families: BTreeMap<String, u32> = BTreeMap::new();
        let expressions = self
            .rule_stats
            .iter()
            .map(|(name, s)| {
                *families.entry(s.family.clone()).or_default() += s.events;
                RuleSummary {
                    name: name.clone(),
                    family: s.family.clone(),
                    events: s.events,
                    active_secs: s.active_secs as f32,
                }
            })
            .collect();
        let frames = self.frames.max(1) as f32;
        Summary {
            duration_secs: duration,
            face_pct: self.face_frames as f32 / frames * 100.0,
            quality_ok_pct: self.ok_frames as f32 / self.face_frames.max(1) as f32 * 100.0,
            calibrated: self.calibrated,
            blinks: self.blinks,
            blinks_per_min: self.blinks as f32 / mins,
            aus,
            expressions,
            families,
        }
    }

    /// Everything recorded this session, for the "Download session" button.
    pub fn export(&self) -> serde_json::Value {
        serde_json::json!({
            "app": concat!("facs-live ", env!("CARGO_PKG_VERSION")),
            "note": "Times are seconds since the app started. Values are relative to the neutral baseline.",
            "summary": self.summary(),
            "au_events": self.au_events,
            "expression_events": self.rule_events,
            "eye_events": self.eye_events,
            "event_config": self.cfg,
            "expression_rules": self.mapping.rules,
        })
    }
}
