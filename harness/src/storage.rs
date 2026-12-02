//! Sanitized local JSON session persistence (off the UI frame thread).

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;
use console::ConsoleRenderer;

use crate::state::Session;

pub fn sessions_file_path(workspace_root: &Path) -> PathBuf {
    workspace_root.join("results").join("harness_sessions.json")
}

pub fn load_sessions(workspace_root: &Path) -> Vec<Session> {
    let path = sessions_file_path(workspace_root);
    let Ok(raw) = fs::read_to_string(&path) else {
        return Vec::new();
    };
    let mut sessions: Vec<Session> = serde_json::from_str(&raw).unwrap_or_default();
    for s in &mut sessions {
        s.reparse_all();
    }
    sessions
}

pub fn save_sessions(workspace_root: &Path, sessions: &[Session]) -> Result<()> {
    let path = sessions_file_path(workspace_root);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    let renderer = ConsoleRenderer::new(65_536, 0);
    let sanitized: Vec<Session> = sessions
        .iter()
        .filter(|s| !s.messages.is_empty())
        .take(40)
        .map(|s| {
            let (clean_title, _, _) = renderer.sanitize_text(&s.title);
            let mut copy = s.clone();
            copy.title = clean_title;
            for m in &mut copy.messages {
                let (clean_raw, _, _) = renderer.sanitize_text(&m.raw);
                m.raw = clean_raw;
                m.streaming = false;
            }
            copy
        })
        .collect();

    let tmp_path = path.with_extension("json.tmp");
    let json = serde_json::to_string_pretty(&sanitized)?;
    fs::write(&tmp_path, json)?;
    fs::rename(&tmp_path, &path)?;
    Ok(())
}
