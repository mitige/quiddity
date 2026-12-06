//! Keyword lists, thresholds and gate logits for `route_moe`, read from `config/moe.toml`.
//!
//! The shipped file is embedded at build time, so the harness always has a complete gate. A file
//! at `<root>/config/moe.toml` replaces it on the next launch, without recompiling.

use std::time::{SystemTime, UNIX_EPOCH};

use super::*;

/// The shipped gate, also the fallback when the workspace copy is missing or does not parse.
const EMBEDDED: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../config/moe.toml"));

/// Path of the gate config inside a workspace.
pub(super) const RELATIVE_PATH: &str = "config/moe.toml";

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouterConfig {
    pub keywords: Keywords,
    pub thresholds: Thresholds,
    pub logits: Logits,
    pub repair_hops: RepairHops,
    /// Calendar year the future-year check compares against. It is set on load, not read.
    #[serde(skip, default = "current_year")]
    pub current_year: i32,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Keywords {
    pub code: Vec<String>,
    pub logic: Vec<String>,
    pub marrow_kb: Vec<String>,
    pub epistemic: Vec<String>,
    pub repair: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Thresholds {
    pub future_year_horizon: i32,
    pub code_prob: f32,
    pub refusal_guard_prob: f32,
    pub refusal_boost_prob: f32,
    pub retrieve_prob: f32,
    pub deep_reasoning_words: usize,
    pub rag_pre_score: f32,
    pub rag_pre_min_words: usize,
    pub rag_boost_score: f32,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Logits {
    pub prior: Prior,
    pub probe: ProbeLogits,
    pub code: CodeLogits,
    pub repair: RepairLogits,
    pub reasoning: ReasoningLogits,
    pub marrow_kb: KbLogits,
    pub rag: RagLogits,
    pub mode: ModeLogits,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prior {
    pub z_9b: f32,
    pub z_4b: f32,
    pub z_haec: f32,
    pub z_oracle: f32,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProbeLogits {
    pub code_9b: f32,
    pub retrieve_oracle: f32,
    pub code_oracle: f32,
    pub confidence_haec: f32,
    pub entropy_scale: f32,
    pub refusal_haec: f32,
    pub refusal_4b: f32,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CodeLogits {
    pub base_9b: f32,
    pub per_hit_9b: f32,
    pub hit_cap: usize,
    pub oracle_with_verify: f32,
    pub oracle_without_verify: f32,
    pub penalty_4b: f32,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReasoningLogits {
    pub base_9b: f32,
    pub per_hit_9b: f32,
    pub hit_cap: usize,
}

/// `base + per_hit * min(hits, cap)`: a keyword signal that saturates.
pub(super) fn hit_boost(base: f32, per_hit: f32, hits: usize, cap: usize) -> f32 {
    per_hit.mul_add(hits.min(cap) as f32, base)
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepairLogits {
    pub z_9b: f32,
    pub z_oracle: f32,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KbLogits {
    pub base_oracle: f32,
    pub per_hit_oracle: f32,
    pub hit_cap: usize,
    pub z_haec: f32,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RagLogits {
    pub scale: f32,
    pub cap: f32,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModeLogits {
    pub deep_think_9b: f32,
    pub adaptive_simple_4b: f32,
    pub fast_4b: f32,
    pub fast_9b: f32,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepairHops {
    pub deep_think: usize,
    pub adaptive: usize,
    pub fast: usize,
}

impl RepairHops {
    pub fn for_mode(&self, mode: GenerationMode) -> usize {
        match mode {
            GenerationMode::DeepThink => self.deep_think,
            GenerationMode::Adaptive => self.adaptive,
            GenerationMode::Fast => self.fast,
        }
    }
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self::parse(EMBEDDED).expect("the embedded config/moe.toml is checked by its unit test")
    }
}

impl RouterConfig {
    pub fn parse(text: &str) -> Result<Self> {
        let cfg: Self = toml::from_str(text)?;
        let scale = cfg.logits.probe.entropy_scale;
        if scale.is_nan() || scale <= 0.0 {
            return Err(anyhow!("logits.probe.entropy_scale must be positive"));
        }
        if cfg.thresholds.future_year_horizon < 0 {
            return Err(anyhow!(
                "thresholds.future_year_horizon must not be negative"
            ));
        }
        Ok(cfg)
    }

    /// The workspace's `config/moe.toml`, or the embedded copy when it is missing. A file that
    /// cannot be read or parsed also falls back, and the returned message says why.
    pub fn load(root: &Path) -> (Self, Option<String>) {
        let path = root.join(RELATIVE_PATH);
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return (Self::default(), None);
            }
            Err(err) => {
                let why = format!("{}: {err}; using the built-in MoE gate", path.display());
                return (Self::default(), Some(why));
            }
        };
        match Self::parse(&text) {
            Ok(cfg) => (cfg, None),
            Err(err) => {
                let why = format!("{}: {err:#}; using the built-in MoE gate", path.display());
                (Self::default(), Some(why))
            }
        }
    }

    /// Whether `low` names a year after `current_year`, at most `future_year_horizon` ahead.
    pub fn mentions_future_year(&self, low: &str) -> bool {
        let horizon = self.thresholds.future_year_horizon;
        let first = self.current_year + 1;
        horizon > 0
            && low
                .split(|c: char| !c.is_ascii_digit())
                .filter(|run| run.len() == 4)
                .filter_map(|run| run.parse::<i32>().ok())
                .any(|year| (first..first + horizon).contains(&year))
    }
}

pub(super) fn count_hits(low: &str, needles: &[String]) -> usize {
    needles
        .iter()
        .filter(|n| keyword_matches(low, n.as_str()))
        .count()
}

/// Pure ASCII-alphanumeric single-word keywords (e.g. `"rust"`, `"bit"`, `"sort"`, `"code"`)
/// require word boundaries so ordinary English words like `"trust"`, `"habit"`, `"a bit"` (wait:
/// `"bit"` still needs care only inside substrings like `"habit"`/`"orbit"`/`"frustrated"`/
/// `"resort"`/`"decode"`) do not trigger spurious substring hits. Tokens containing whitespace
/// or punctuation (`"fn "`, `"vec<"`, `"<err>"`, `"o(log"`) keep exact substring matching.
fn keyword_matches(low: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let single_word = needle
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_');
    if !single_word {
        return low.contains(needle);
    }
    let h = low.as_bytes();
    let nlen = needle.len();
    let mut start = 0usize;
    while let Some(rel) = low[start..].find(needle) {
        let pos = start + rel;
        let end = pos + nlen;
        let left_ok = pos == 0 || !(h[pos - 1].is_ascii_alphanumeric() || h[pos - 1] == b'_');
        let right_ok = end == h.len() || !(h[end].is_ascii_alphanumeric() || h[end] == b'_');
        if left_ok && right_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

fn current_year() -> i32 {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    civil_year(i64::try_from(secs / 86_400).unwrap_or(0))
}

/// Gregorian year of a day counted from 1970-01-01 (Howard Hinnant's `civil_from_days`).
fn civil_year(days: i64) -> i32 {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let year = yoe + era * 400 + i64::from(mp >= 10);
    i32::try_from(year).unwrap_or(i32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_file_parses_and_matches_the_embedded_copy() {
        let root = quiddity_paths::WorkspacePaths::resolve(None)
            .expect("tests run inside the checkout")
            .root()
            .to_path_buf();
        let (cfg, warning) = RouterConfig::load(&root);
        assert_eq!(warning, None);
        assert_eq!(cfg, RouterConfig::default());
        assert!(cfg.keywords.code.iter().any(|k| k == "rust"));
        assert_eq!(cfg.repair_hops.for_mode(GenerationMode::Fast), 1);
    }

    #[test]
    fn missing_file_is_silent_but_a_bad_one_says_why() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(RouterConfig::load(dir.path()).1, None);

        fs::create_dir_all(dir.path().join("config")).unwrap();
        let typo = EMBEDDED.replacen("code_prob = ", "code_prb = ", 1);
        fs::write(dir.path().join(RELATIVE_PATH), typo).unwrap();
        let (cfg, warning) = RouterConfig::load(dir.path());
        assert_eq!(cfg, RouterConfig::default());
        let warning = warning.expect("an unknown key is reported");
        assert!(warning.contains("code_prb"), "{warning}");
    }

    #[test]
    fn future_years_are_bounded_by_the_horizon() {
        let cfg = RouterConfig {
            current_year: 2026,
            ..RouterConfig::default()
        };
        assert!(cfg.mentions_future_year("price on march 14, 2029?"));
        assert!(cfg.mentions_future_year("in 2027"));
        assert!(!cfg.mentions_future_year("in 2026, and back in 1999"));
        assert!(!cfg.mentions_future_year("a 4096-byte page, 2048 game, 20290 items"));

        let off = RouterConfig {
            thresholds: Thresholds {
                future_year_horizon: 0,
                ..cfg.thresholds.clone()
            },
            ..cfg
        };
        assert!(!off.mentions_future_year("in 2027"));
    }

    #[test]
    fn civil_year_handles_leap_days_and_year_ends() {
        assert_eq!(civil_year(0), 1970);
        assert_eq!(civil_year(11_016), 2000); // 2000-02-29
        assert_eq!(civil_year(11_017), 2000); // 2000-03-01
        assert_eq!(civil_year(20_088), 2024); // 2024-12-31
        assert_eq!(civil_year(20_089), 2025); // 2025-01-01
        assert_eq!(civil_year(20_790), 2026); // 2026-12-03
    }

    #[test]
    fn word_boundary_keywords_avoid_ordinary_english_false_positives() {
        let needles: Vec<String> = ["rust", "bit", "sort", "code", "fn "]
            .into_iter()
            .map(String::from)
            .collect();
        assert_eq!(count_hits("i trust my frustrated habit at the resort", &needles), 0);
        assert_eq!(count_hits("write rust code to sort an array", &needles), 3);
        assert_eq!(count_hits("pub fn add(a: i32)", &needles), 1);
    }
}
