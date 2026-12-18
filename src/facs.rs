//! The action units this app reports, with how much to trust each one.
//!
//! Names are the standard FACS short names; the descriptions are our own words.
//! No FACS Manual text is reproduced here.
//!
//! Reliability tiers come from human coder agreement: Sayette et al. (2001),
//! "A psychometric evaluation of the Facial Action Coding System", J. Nonverbal Behavior 25,
//! Table 1, Cohen's kappa between two certified coders on spontaneous video with a
//! 1/6 s tolerance window. Kappa >= 0.75 is "solid", 0.60-0.75 "moderate", < 0.60 "weak".
//! If trained humans disagree on an AU, software scores for it deserve less trust too.

use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Tier {
    Solid,
    Moderate,
    Weak,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Region {
    Upper,
    Lower,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct AuInfo {
    pub au: u8,
    pub name: &'static str,
    pub description: &'static str,
    pub region: Region,
    /// Sayette 2001 kappa at 1/6 s.
    pub kappa: f32,
    pub tier: Tier,
    /// Index into LibreFace's presence head, if it covers this AU.
    #[serde(skip)]
    pub presence_idx: Option<usize>,
    /// Index into LibreFace's intensity head, if it covers this AU.
    #[serde(skip)]
    pub intensity_idx: Option<usize>,
    /// Another AU that is often confused with this one (shared muscle, co-occurrence).
    pub confusable_with: Option<u8>,
}

const fn tier(k: f32) -> Tier {
    if k >= 0.75 {
        Tier::Solid
    } else if k >= 0.60 {
        Tier::Moderate
    } else {
        Tier::Weak
    }
}

macro_rules! au {
    ($au:expr, $name:expr, $desc:expr, $region:ident, $kappa:expr, $p:expr, $i:expr, $conf:expr) => {
        AuInfo {
            au: $au,
            name: $name,
            description: $desc,
            region: Region::$region,
            kappa: $kappa,
            tier: tier($kappa),
            presence_idx: $p,
            intensity_idx: $i,
            confusable_with: $conf,
        }
    };
}

/// All 17 AUs covered by LibreFace's two heads, in numeric order.
pub const AUS: [AuInfo; 17] = [
    au!(
        1,
        "Inner brow raiser",
        "inner ends of the brows go up",
        Upper,
        0.79,
        Some(0),
        Some(0),
        None
    ),
    au!(
        2,
        "Outer brow raiser",
        "outer ends of the brows go up",
        Upper,
        0.71,
        Some(1),
        Some(1),
        None
    ),
    au!(
        4,
        "Brow lowerer",
        "brows pulled down and together",
        Upper,
        0.64,
        Some(2),
        Some(2),
        None
    ),
    au!(
        5,
        "Upper lid raiser",
        "eyes opened wider",
        Upper,
        0.76,
        None,
        Some(3),
        None
    ),
    au!(
        6,
        "Cheek raiser",
        "outer eye ring tightens, cheeks lift",
        Upper,
        0.78,
        Some(3),
        Some(4),
        Some(7)
    ),
    au!(
        7,
        "Lid tightener",
        "inner eye ring tightens lower lids",
        Upper,
        0.49,
        Some(4),
        None,
        Some(6)
    ),
    au!(
        9,
        "Nose wrinkler",
        "nose skin wrinkles upward",
        Lower,
        0.76,
        None,
        Some(5),
        Some(10)
    ),
    au!(
        10,
        "Upper lip raiser",
        "upper lip lifts",
        Lower,
        0.76,
        Some(5),
        None,
        Some(9)
    ),
    au!(
        12,
        "Lip corner puller",
        "lip corners pulled up and out",
        Lower,
        0.71,
        Some(6),
        Some(6),
        None
    ),
    au!(
        14,
        "Dimpler",
        "lip corners tighten inward",
        Lower,
        0.67,
        Some(7),
        None,
        None
    ),
    au!(
        15,
        "Lip corner depressor",
        "lip corners pulled down",
        Lower,
        0.65,
        Some(8),
        Some(7),
        None
    ),
    au!(
        17,
        "Chin raiser",
        "chin boss pushes up",
        Lower,
        0.63,
        Some(9),
        Some(8),
        None
    ),
    au!(
        20,
        "Lip stretcher",
        "lips stretched sideways",
        Lower,
        0.47,
        None,
        Some(9),
        None
    ),
    au!(
        23,
        "Lip tightener",
        "lips narrowed and tightened",
        Lower,
        0.41,
        Some(10),
        None,
        Some(24)
    ),
    au!(
        24,
        "Lip pressor",
        "lips pressed together",
        Lower,
        0.58,
        Some(11),
        None,
        Some(23)
    ),
    au!(
        25,
        "Lips part",
        "lips separate",
        Lower,
        0.62,
        None,
        Some(10),
        None
    ),
    au!(
        26,
        "Jaw drop",
        "jaw lowers",
        Lower,
        0.72,
        None,
        Some(11),
        None
    ),
];

pub fn info(au: u8) -> Option<&'static AuInfo> {
    AUS.iter().find(|a| a.au == au)
}

/// Intensity display bands. FACS scores intensity A (trace) to E (maximum) with uneven
/// widths: A, B and E are narrow, C and D wide. Following Sayette (coders agree better on a
/// 3-point scale) the dashboard shows three bands plus "trace", which is marked uncertain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Band {
    None,
    /// Roughly FACS A: shown faintly, counted as not present.
    Trace,
    /// Roughly B.
    Low,
    /// Roughly C.
    Medium,
    /// Roughly D and E.
    High,
}

/// Thresholds on the baseline-relative 0-5 score. Starting values, to be calibrated
/// against hand-coded clips (see README, "Validation").
#[derive(Clone, Copy, Debug, Serialize, serde::Deserialize)]
pub struct BandThresholds {
    pub trace: f32,
    pub low: f32,
    pub medium: f32,
    pub high: f32,
}

impl Default for BandThresholds {
    fn default() -> Self {
        // A: 0.5-1.0, B: 1.0-1.5, C: 1.5-3.0, D/E: 3.0+
        Self {
            trace: 0.5,
            low: 1.0,
            medium: 1.5,
            high: 3.0,
        }
    }
}

impl BandThresholds {
    pub fn band(&self, rel: f32) -> Band {
        if rel >= self.high {
            Band::High
        } else if rel >= self.medium {
            Band::Medium
        } else if rel >= self.low {
            Band::Low
        } else if rel >= self.trace {
            Band::Trace
        } else {
            Band::None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::au::{INTENSITY_AUS, PRESENCE_AUS};

    #[test]
    fn indices_match_model_heads() {
        for a in AUS {
            if let Some(i) = a.presence_idx {
                assert_eq!(PRESENCE_AUS[i], a.au);
            }
            if let Some(i) = a.intensity_idx {
                assert_eq!(INTENSITY_AUS[i], a.au);
            }
            assert!(a.presence_idx.is_some() || a.intensity_idx.is_some());
        }
        // Every head output is used exactly once.
        assert_eq!(AUS.iter().filter(|a| a.presence_idx.is_some()).count(), 12);
        assert_eq!(AUS.iter().filter(|a| a.intensity_idx.is_some()).count(), 12);
    }

    #[test]
    fn tiers() {
        assert_eq!(info(1).unwrap().tier, Tier::Solid);
        assert_eq!(info(12).unwrap().tier, Tier::Moderate);
        assert_eq!(info(23).unwrap().tier, Tier::Weak);
    }
}
