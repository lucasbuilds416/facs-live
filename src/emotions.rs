//! Loads the editable expression-mapping file and matches AU sets against it each frame.

use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

/// Built-in copy of config/emotions.toml, used when no file is given.
pub const DEFAULT_RULES: &str = include_str!("../config/emotions.toml");

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Rule {
    pub name: String,
    #[serde(default = "other")]
    pub family: String,
    #[serde(default)]
    pub all: Vec<u8>,
    #[serde(default)]
    pub any: Vec<u8>,
    #[serde(default)]
    pub optional: Vec<u8>,
    #[serde(default)]
    pub only: bool,
    #[serde(default)]
    pub note: Option<String>,
}

fn other() -> String {
    "other".into()
}

#[derive(Debug, Deserialize)]
struct File {
    #[serde(default)]
    rule: Vec<Rule>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Match {
    pub name: String,
    pub family: String,
    /// Optional AUs that are also present.
    pub with: Vec<u8>,
}

pub struct Mapping {
    pub rules: Vec<Rule>,
}

impl Mapping {
    pub fn parse(text: &str) -> Result<Self> {
        let f: File = toml::from_str(text).context("parsing expression mapping")?;
        for r in &f.rule {
            if r.all.is_empty() && r.any.is_empty() {
                bail!("rule \"{}\" needs `all` or `any`", r.name);
            }
            for au in r.all.iter().chain(&r.any).chain(&r.optional) {
                if crate::facs::info(*au).is_none() {
                    eprintln!(
                        "note: rule \"{}\" uses AU{au}, which the models do not detect",
                        r.name
                    );
                }
            }
        }
        Ok(Self { rules: f.rule })
    }

    pub fn load(path: Option<&Path>) -> Result<Self> {
        match path {
            None => Self::parse(DEFAULT_RULES),
            Some(p) => Self::parse(
                &std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?,
            ),
        }
    }

    /// Rules matched by the set of present AUs. Rules whose `all` set is a strict subset of
    /// another matched rule's `all` set are dropped (AU12 alone vs AU6+AU12).
    pub fn matches(&self, present: &[u8]) -> Vec<Match> {
        let has = |a: &u8| present.contains(a);
        let hit: Vec<&Rule> = self
            .rules
            .iter()
            .filter(|r| {
                r.all.iter().all(has)
                    && (r.any.is_empty() || r.any.iter().any(has))
                    && (!r.only
                        || present.iter().all(|p| {
                            r.all.contains(p) || r.any.contains(p) || r.optional.contains(p)
                        }))
            })
            .collect();
        hit.iter()
            .filter(|r| {
                !hit.iter().any(|o| {
                    o.all.len() > r.all.len()
                        && !r.all.is_empty()
                        && r.all.iter().all(|a| o.all.contains(a))
                })
            })
            .map(|r| Match {
                name: r.name.clone(),
                family: r.family.clone(),
                with: r
                    .optional
                    .iter()
                    .copied()
                    .filter(|a| present.contains(a))
                    .collect(),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(m: &Mapping, p: &[u8]) -> Vec<String> {
        m.matches(p).into_iter().map(|x| x.name).collect()
    }

    #[test]
    fn default_file_parses_and_matches() {
        let m = Mapping::load(None).unwrap();
        assert_eq!(names(&m, &[12]), vec!["smile (AU12)"]);
        assert_eq!(names(&m, &[6, 12, 25]), vec!["Duchenne smile (AU6+AU12)"]);
        assert_eq!(names(&m, &[1, 4, 15]), vec!["sadness prototype"]);
        assert_eq!(names(&m, &[1, 2]), vec!["brow movement (no label)"]);
        // Brow movement with a smile is not "brow only".
        assert_eq!(names(&m, &[1, 2, 12]), vec!["smile (AU12)"]);
        assert!(names(&m, &[]).is_empty());
    }
}
