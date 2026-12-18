//! Turns per-frame activity into events with onset, apex and offset, the way FACS coders
//! score them (Cohn, Ambadar & Ekman 2007; Investigator's Guide timing terms). Events are built
//! after the fact from per-frame values, so the per-frame data stays the primary record.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::facs::Band;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct EventConfig {
    /// Time constant of the per-AU smoothing filter, seconds (0 = off). Bartlett et al. 2006
    /// found smoothing over time improved frame-level agreement with human coders.
    pub smoothing_secs: f32,
    /// Events shorter than this are dropped as noise.
    pub min_event_secs: f32,
    /// A dip below threshold shorter than this does not end an event.
    pub gap_secs: f32,
    /// Events shorter than this are marked `brief` (candidate micro-expression range).
    pub brief_secs: f32,
}

impl Default for EventConfig {
    fn default() -> Self {
        Self {
            smoothing_secs: 0.08,
            min_event_secs: 0.1,
            gap_secs: 0.1,
            brief_secs: 0.5,
        }
    }
}

/// One finished event.
#[derive(Clone, Debug, Serialize)]
pub struct Event {
    /// "AU12", or an expression-rule name.
    pub key: String,
    pub au: Option<u8>,
    /// Session seconds.
    pub onset: f64,
    pub apex: f64,
    pub offset: f64,
    pub duration: f64,
    /// Onset to apex, seconds (how fast it rose).
    pub rise_secs: f64,
    /// Apex to offset, seconds.
    pub fall_secs: f64,
    /// Peak of the tracked value (baseline-relative intensity 0-5, or probability).
    pub peak: f32,
    pub peak_band: Option<Band>,
    /// Shorter than `brief_secs`.
    pub brief: bool,
    /// More than 30% of its frames had a quality warning.
    pub low_confidence: bool,
}

/// An event that is still going on.
#[derive(Clone, Debug, Serialize)]
pub struct Ongoing {
    pub key: String,
    pub onset: f64,
    pub peak: f32,
    pub confirmed: bool,
}

#[derive(Clone, Debug)]
struct Open {
    onset: f64,
    apex: f64,
    peak: f32,
    peak_band: Option<Band>,
    last_active: f64,
    confirmed: bool,
    frames: u32,
    bad_frames: u32,
}

/// Per-frame input for one key.
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    /// Above the start threshold (for intensity AUs: trace level).
    pub active: bool,
    /// Meets the "present" rule; an event must reach this at least once to count.
    pub present: bool,
    pub value: f32,
    pub band: Option<Band>,
}

#[derive(Default)]
pub struct EventTracker {
    open: BTreeMap<String, Open>,
}

impl EventTracker {
    /// Feed one frame's samples (keys not mentioned are treated as inactive).
    /// Returns events that finished on this frame.
    pub fn update(
        &mut self,
        cfg: &EventConfig,
        t: f64,
        quality_ok: bool,
        samples: &[(String, Option<u8>, Sample)],
    ) -> Vec<Event> {
        let mut done = Vec::new();
        for (key, au, s) in samples {
            match self.open.get_mut(key) {
                Some(o) => {
                    o.frames += 1;
                    if !quality_ok {
                        o.bad_frames += 1;
                    }
                    if s.active {
                        o.last_active = t;
                        o.confirmed |= s.present;
                        if s.value > o.peak {
                            o.peak = s.value;
                            o.apex = t;
                            o.peak_band = s.band;
                        }
                    } else if t - o.last_active >= cfg.gap_secs as f64 {
                        let o = self.open.remove(key).unwrap();
                        if let Some(e) = finish(cfg, key, *au, o) {
                            done.push(e);
                        }
                    }
                }
                None if s.active => {
                    self.open.insert(
                        key.clone(),
                        Open {
                            onset: t,
                            apex: t,
                            peak: s.value,
                            peak_band: s.band,
                            last_active: t,
                            confirmed: s.present,
                            frames: 1,
                            bad_frames: u32::from(!quality_ok),
                        },
                    );
                }
                None => {}
            }
        }
        // Keys that vanished from the input (e.g. a rule no longer matching) are inactive.
        let stale: Vec<String> = self
            .open
            .iter()
            .filter(|(k, o)| {
                !samples.iter().any(|(sk, _, _)| sk == *k)
                    && t - o.last_active >= cfg.gap_secs as f64
            })
            .map(|(k, _)| k.clone())
            .collect();
        for k in stale {
            let o = self.open.remove(&k).unwrap();
            let au = k.strip_prefix("AU").and_then(|n| n.parse().ok());
            if let Some(e) = finish(cfg, &k, au, o) {
                done.push(e);
            }
        }
        done
    }

    /// Close everything (face lost, session end).
    pub fn flush(&mut self, cfg: &EventConfig) -> Vec<Event> {
        let open = std::mem::take(&mut self.open);
        open.into_iter()
            .filter_map(|(k, o)| {
                let au = k.strip_prefix("AU").and_then(|n| n.parse().ok());
                finish(cfg, &k, au, o)
            })
            .collect()
    }

    pub fn ongoing(&self) -> Vec<Ongoing> {
        self.open
            .iter()
            .map(|(k, o)| Ongoing {
                key: k.clone(),
                onset: o.onset,
                peak: o.peak,
                confirmed: o.confirmed,
            })
            .collect()
    }
}

fn finish(cfg: &EventConfig, key: &str, au: Option<u8>, o: Open) -> Option<Event> {
    let offset = o.last_active;
    let duration = offset - o.onset;
    if !o.confirmed || duration < cfg.min_event_secs as f64 {
        return None;
    }
    Some(Event {
        key: key.to_string(),
        au,
        onset: o.onset,
        apex: o.apex,
        offset,
        duration,
        rise_secs: o.apex - o.onset,
        fall_secs: offset - o.apex,
        peak: o.peak,
        peak_band: o.peak_band,
        brief: duration < cfg.brief_secs as f64,
        low_confidence: o.frames > 0 && o.bad_frames as f32 / o.frames as f32 > 0.3,
    })
}

/// One-pole low-pass filter that copes with uneven frame times.
#[derive(Clone, Copy, Debug, Default)]
pub struct Smoother {
    value: Option<f32>,
}

impl Smoother {
    pub fn update(&mut self, x: f32, dt: f64, tau: f32) -> f32 {
        let v = match self.value {
            Some(prev) if tau > 0.0 && dt > 0.0 => {
                let a = 1.0 - (-(dt as f32) / tau).exp();
                prev + (x - prev) * a
            }
            _ => x,
        };
        self.value = Some(v);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(value: f32) -> Sample {
        Sample {
            active: value >= 0.5,
            present: value >= 1.0,
            value,
            band: None,
        }
    }

    #[test]
    fn onset_apex_offset() {
        let cfg = EventConfig::default();
        let mut tr = EventTracker::default();
        let curve = [0.0, 0.0, 0.6, 1.2, 2.5, 1.8, 0.9, 0.2, 0.0, 0.0, 0.0, 0.0];
        let mut events = vec![];
        for (i, v) in curve.iter().enumerate() {
            let t = i as f64 / 30.0;
            events.extend(tr.update(&cfg, t, true, &[("AU12".into(), Some(12), s(*v))]));
        }
        assert_eq!(events.len(), 1);
        let e = &events[0];
        assert!((e.onset - 2.0 / 30.0).abs() < 1e-9);
        assert!((e.apex - 4.0 / 30.0).abs() < 1e-9);
        assert!((e.offset - 6.0 / 30.0).abs() < 1e-9);
        assert_eq!(e.peak, 2.5);
        assert!(e.brief);
    }

    #[test]
    fn trace_only_is_not_an_event() {
        let cfg = EventConfig::default();
        let mut tr = EventTracker::default();
        let mut n = 0;
        for i in 0..30 {
            let v = if (5..20).contains(&i) { 0.7 } else { 0.0 };
            n += tr
                .update(
                    &cfg,
                    i as f64 / 30.0,
                    true,
                    &[("AU1".into(), Some(1), s(v))],
                )
                .len();
        }
        assert_eq!(n, 0);
    }

    #[test]
    fn short_dip_does_not_split() {
        let cfg = EventConfig::default();
        let mut tr = EventTracker::default();
        let mut events = vec![];
        for i in 0..40 {
            let v = if (5..30).contains(&i) && i != 15 {
                1.5
            } else {
                0.0
            };
            events.extend(tr.update(
                &cfg,
                i as f64 / 30.0,
                true,
                &[("AU6".into(), Some(6), s(v))],
            ));
        }
        assert_eq!(events.len(), 1);
        assert!(!events[0].brief);
    }

    #[test]
    fn smoother_converges() {
        let mut sm = Smoother::default();
        let mut v = 0.0;
        sm.update(0.0, 0.0, 0.1);
        for _ in 0..30 {
            v = sm.update(1.0, 1.0 / 30.0, 0.1);
        }
        assert!(v > 0.99);
    }
}
