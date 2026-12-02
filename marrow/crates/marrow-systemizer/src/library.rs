use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use crate::tasks::SkillFamily;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillRecord {
    pub id: String,
    pub task_name: String,
    pub family: SkillFamily,
    pub is_ood_family: bool,
    pub rust_source: String,
    pub wasm_sha256: String,
    pub property_tests_passed: usize,
    pub property_tests_total: usize,
    pub rustc_calls_used: u64,
    pub repair_attempts: usize,
    pub stage: i32,
    pub generation: u64,
    pub failure_signatures: Vec<String>,
}

/// DreamCoder-style procedural library of execution-verified skills (persisted append-only).
pub struct SkillLibrary {
    path: PathBuf,
    records: Vec<SkillRecord>,
}

impl SkillLibrary {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref().to_path_buf();
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut records = Vec::new();
        if p.exists() {
            let f = File::open(&p)?;
            for line in BufReader::new(f).lines() {
                let line = line?;
                if !line.trim().is_empty() {
                    if let Ok(rec) = serde_json::from_str::<SkillRecord>(&line) {
                        records.push(rec);
                    }
                }
            }
        }
        Ok(Self { path: p, records })
    }

    pub fn add_verified(&mut self, rec: SkillRecord) -> Result<()> {
        if self.records.iter().any(|r| r.id == rec.id) {
            return Ok(());
        }
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        writeln!(f, "{}", serde_json::to_string(&rec)?)?;
        self.records.push(rec);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn records(&self) -> &[SkillRecord] {
        &self.records
    }

    pub fn ood_family_count(&self) -> usize {
        self.records.iter().filter(|r| r.is_ood_family).count()
    }

    pub fn id_family_count(&self) -> usize {
        self.records.iter().filter(|r| !r.is_ood_family).count()
    }
}
