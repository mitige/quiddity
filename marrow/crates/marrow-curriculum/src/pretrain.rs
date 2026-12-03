//! Contamination-checked prose and code corpus for the Stage A pretraining phase.

use anyhow::Result;
use marrow_memory::KnowledgeDoc;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

pub(crate) fn is_eval_contaminated_path(path: &Path) -> bool {
    for comp in path.components() {
        let s = comp.as_os_str().to_string_lossy().to_ascii_lowercase();
        if s == "marrow-eval"
            || s.contains("marrow-eval")
            || s.starts_with("frozen_")
            || s.contains("frozen_eval")
            || s.contains("frozen-eval")
        {
            return true;
        }
    }
    false
}

pub(crate) fn chunk_text_cleanly(text: &str, min_chunk: usize, max_chunk: usize) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.len() <= max_chunk {
        return vec![trimmed.to_string()];
    }

    let mut chunks: Vec<String> = Vec::new();
    let mut cur = String::with_capacity(max_chunk);

    for line in trimmed.lines() {
        // Handle pathological long single lines safely on UTF-8 char boundaries.
        if line.len() > max_chunk {
            if !cur.trim().is_empty() {
                chunks.push(cur.trim().to_string());
                cur.clear();
            }
            let mut start = 0usize;
            while start < line.len() {
                let mut end = (start + max_chunk).min(line.len());
                while end > start && !line.is_char_boundary(end) {
                    end -= 1;
                }
                if end == start {
                    // Advance at least one char so loop always terminates.
                    end = line[start..]
                        .char_indices()
                        .nth(1)
                        .map(|(i, _)| start + i)
                        .unwrap_or(line.len());
                }
                let piece = line[start..end].trim();
                if !piece.is_empty() {
                    chunks.push(piece.to_string());
                }
                start = end;
            }
            continue;
        }

        let extra = if cur.is_empty() {
            line.len()
        } else {
            line.len() + 1
        };
        if !cur.is_empty() && cur.len() + extra > max_chunk {
            chunks.push(cur.trim().to_string());
            cur.clear();
        }
        if !cur.is_empty() {
            cur.push('\n');
        }
        cur.push_str(line);

        // Prefer flushing at blank paragraph boundaries once we're comfortably inside [min_chunk, max_chunk].
        if line.trim().is_empty() && cur.len() >= min_chunk {
            let flushed = cur.trim();
            if !flushed.is_empty() {
                chunks.push(flushed.to_string());
            }
            cur.clear();
        }
    }

    let rem = cur.trim();
    if !rem.is_empty() {
        if rem.len() < 320
            && let Some(prev) = chunks.last_mut()
            && prev.len() + rem.len() + 2 <= max_chunk + 350
        {
            prev.push_str("\n\n");
            prev.push_str(rem);
        } else {
            chunks.push(rem.to_string());
        }
    }

    chunks
}

pub(crate) fn collect_files_with_ext_recursive(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    if !dir.is_dir() || is_eval_contaminated_path(dir) {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
    entries.sort();
    for p in entries {
        if is_eval_contaminated_path(&p) {
            continue;
        }
        if p.is_dir() {
            collect_files_with_ext_recursive(&p, ext, out);
        } else if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some(ext) {
            out.push(p);
        }
    }
}

/// Collects the deterministic, zero-contamination list of raw prose & Rust source files
/// eligible for Stage A0 causal LM pretraining (strictly EXCLUDING `marrow-eval` and any
/// `frozen_*` evaluation files).
pub fn collect_pretrain_source_paths(repo_root: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = Vec::new();

    // 1. Clean local technical English prose.
    for rel in [
        "00-README.md",
        "charter.md",
        "research/user-axioms.md",
        "research/synthesis.md",
    ] {
        let p = repo_root.join(rel);
        if p.is_file() && !is_eval_contaminated_path(&p) {
            paths.push(p);
        }
    }
    for rel_dir in ["spec", "plan", "research/tracks"] {
        collect_files_with_ext_recursive(&repo_root.join(rel_dir), "md", &mut paths);
    }

    // 2. Clean `marrow/crates/*/src/*.rs` (STRICTLY excluding `marrow-eval`!).
    let crates_dir = repo_root.join("marrow/crates");
    if crates_dir.is_dir()
        && let Ok(rd) = fs::read_dir(&crates_dir)
    {
        let mut crate_dirs: Vec<PathBuf> = rd
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.is_dir())
            .collect();
        crate_dirs.sort();
        for cdir in crate_dirs {
            let cname = cdir.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if cname == "marrow-eval" || is_eval_contaminated_path(&cdir) {
                continue;
            }
            let src_dir = cdir.join("src");
            if src_dir.is_dir() {
                collect_files_with_ext_recursive(&src_dir, "rs", &mut paths);
            }
        }
    }

    paths
}

/// Zero-contamination raw pretraining corpus loader for Stage A0 full-token causal LM
/// pretraining.
///
/// Loads and chunks (1,500–2,500 chars):
/// - Clean local technical English prose (`00-README.md`, `charter.md`, `spec/*.md`,
///   `plan/*.md`, `research/user-axioms.md`, `research/synthesis.md`, `research/tracks/**/*.md`),
/// - `data/local_rust_kb.jsonl` (`title + text` cards, skipping any `marrow-eval` provenance),
/// - `marrow/crates/*/src/**/*.rs` (strictly EXCLUDING `marrow-eval`!).
pub fn load_pretrain_prose_and_code(repo_root: &Path) -> Vec<String> {
    let mut chunks: Vec<String> = Vec::new();

    // 1. Prose markdown & non-eval marrow Rust source files split into 1,500-2,500-char chunks.
    for path in collect_pretrain_source_paths(repo_root) {
        if is_eval_contaminated_path(&path) {
            continue;
        }
        if let Ok(content) = fs::read_to_string(&path) {
            chunks.extend(chunk_text_cleanly(&content, 1500, 2500));
        }
    }

    // 2. Local Rust & marrow KB documentation cards (`title + text`).
    let kb_path = repo_root.join("data/local_rust_kb.jsonl");
    if kb_path.is_file()
        && let Ok(file) = File::open(&kb_path)
    {
        let reader = BufReader::new(file);
        for line in reader.lines().map_while(Result::ok) {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(doc) = serde_json::from_str::<KnowledgeDoc>(trimmed) {
                let contaminated = doc.id.contains("marrow-eval")
                    || doc.id.contains("frozen_")
                    || doc
                        .provenance
                        .as_deref()
                        .is_some_and(|p| p.contains("marrow-eval") || p.contains("frozen_"));
                if contaminated {
                    continue;
                }
                let card = format!("{}\n{}", doc.title.trim(), doc.text.trim());
                chunks.extend(chunk_text_cleanly(&card, 1500, 2500));
            }
        }
    }

    chunks
}
