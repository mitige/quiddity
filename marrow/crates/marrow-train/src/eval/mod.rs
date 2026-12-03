//! Zero-shortcut frozen evaluators: English (210 tasks), Rust OOD (120 tasks), neural
//! P1-P8 battery, legacy `nursery` retention and held-in validation loss.

pub(crate) mod english;
pub(crate) mod heldin;
pub(crate) mod neural;
pub(crate) mod nursery_retention;
pub(crate) mod rust;
pub(crate) mod rust_verify;

use std::fs::{self, File};
use std::io::BufWriter;
use std::path::Path;

use anyhow::{Context, Result};

pub(crate) fn open_jsonl_writer(path: Option<&Path>) -> Result<Option<BufWriter<File>>> {
    let Some(p) = path else {
        return Ok(None);
    };
    if let Some(parent) = p.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    let file =
        File::create(p).with_context(|| format!("failed to create JSONL file {}", p.display()))?;
    Ok(Some(BufWriter::new(file)))
}
