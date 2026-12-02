use crate::episodic::{cosine_similarity, l2_norm};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailureSignature {
    pub input_summary: String,
    pub error_kind: String,
    pub count: u32,
}

/// Execution-verified procedural skill stored in the DreamCoder-style library (`spec/architecture.md` §3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifiedSkill {
    pub id: u64,
    pub name: String,
    pub family: String,
    pub dsl_source: String,
    pub rust_source: String,
    pub wasm_sha256: String,
    pub task_embedding: Vec<f32>,
    pub property_test_pass_rate: f32,
    pub tests_passed: u32,
    pub tests_total: u32,
    pub failure_signatures: Vec<FailureSignature>,
    /// DreamCoder-style library compression reuse count across derived skills/tasks.
    pub compression_reuse_count: u64,
    pub promoted_at: u64,
    pub verified: bool,
}

impl VerifiedSkill {
    /// Deterministic SHA-256 hex digest helper for wasm bytecode / source artifacts.
    pub fn compute_sha256_hex(bytes: &[u8]) -> String {
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        hex::encode(hasher.finalize())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProceduralStore {
    skills: BTreeMap<u64, VerifiedSkill>,
    next_id: u64,
}

impl ProceduralStore {
    pub fn new() -> Self {
        Self {
            skills: BTreeMap::new(),
            next_id: 1,
        }
    }

    /// Register a verified skill. Requires valid non-empty wasm SHA-256 hash and `tests_total > 0`.
    pub fn register_skill(&mut self, mut skill: VerifiedSkill) -> Result<u64> {
        if skill.wasm_sha256.len() != 64
            || !skill.wasm_sha256.chars().all(|c| c.is_ascii_hexdigit())
        {
            bail!("invalid wasm_sha256 digest: expected 64 hex chars");
        }
        if skill.tests_total == 0 {
            bail!("procedural skill must carry property test results (tests_total > 0)");
        }
        skill.property_test_pass_rate =
            (skill.tests_passed as f32 / skill.tests_total as f32).clamp(0.0, 1.0);
        let id = self.next_id;
        self.next_id += 1;
        skill.id = id;
        self.skills.insert(id, skill);
        Ok(id)
    }

    pub fn get(&self, id: u64) -> Option<&VerifiedSkill> {
        self.skills.get(&id)
    }

    pub fn len(&self) -> usize {
        self.skills.len()
    }

    pub fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }

    pub fn all_skills(&self) -> impl Iterator<Item = &VerifiedSkill> {
        self.skills.values()
    }

    pub fn by_family(&self, family: &str) -> Vec<&VerifiedSkill> {
        self.skills
            .values()
            .filter(|s| s.family == family)
            .collect()
    }

    pub fn query_by_task_embedding(&self, task_vec: &[f32], top_k: usize) -> Vec<(u64, f32)> {
        if task_vec.is_empty() || l2_norm(task_vec) <= 1e-12 || top_k == 0 {
            return Vec::new();
        }
        let mut hits: Vec<(u64, f32)> = self
            .skills
            .values()
            .filter(|s| {
                s.verified
                    && s.task_embedding.len() == task_vec.len()
                    && l2_norm(&s.task_embedding) > 1e-12
            })
            .map(|s| (s.id, cosine_similarity(task_vec, &s.task_embedding)))
            .collect();
        hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        hits.truncate(top_k);
        hits
    }

    pub fn record_reuse(&mut self, skill_id: u64) -> Result<u64> {
        let Some(skill) = self.skills.get_mut(&skill_id) else {
            bail!("unknown skill {skill_id}");
        };
        skill.compression_reuse_count += 1;
        Ok(skill.compression_reuse_count)
    }

    pub fn record_failure(
        &mut self,
        skill_id: u64,
        input_summary: impl Into<String>,
        error_kind: impl Into<String>,
    ) -> Result<()> {
        let Some(skill) = self.skills.get_mut(&skill_id) else {
            bail!("unknown skill {skill_id}");
        };
        let input_summary = input_summary.into();
        let error_kind = error_kind.into();
        if let Some(existing) = skill
            .failure_signatures
            .iter_mut()
            .find(|f| f.input_summary == input_summary && f.error_kind == error_kind)
        {
            existing.count += 1;
        } else {
            skill.failure_signatures.push(FailureSignature {
                input_summary,
                error_kind,
                count: 1,
            });
        }
        Ok(())
    }

    pub fn top_reused(&self, top_k: usize) -> Vec<&VerifiedSkill> {
        let mut list: Vec<&VerifiedSkill> = self.skills.values().collect();
        list.sort_by(|a, b| {
            b.compression_reuse_count
                .cmp(&a.compression_reuse_count)
                .then_with(|| a.id.cmp(&b.id))
        });
        list.truncate(top_k);
        list
    }

    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<()> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }

    pub fn load_json(path: impl AsRef<Path>) -> Result<Self> {
        Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
    }
}
