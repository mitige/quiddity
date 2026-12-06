//! Heterogeneous Cognitive Mixture-of-Experts (`haec-moe`) orchestrator and local
//! zero-dependency loopback `llama-server` (Vulkan/CPU) expert pool.
//!
//! Combines:
//! - Expert 0 (`haec-s2`): native `marrow` v2 40.6M BF16 Looped Transformer on CUDA 13.5
//!   acting as live neural gating sensor (`d=512` hidden state, entropy `H`, trained
//!   `REFUSE`/`CODE`/`RETRIEVE` probabilities, `NeuralSelfMirror` `CCS`/`craving`/`dom_hack`),
//!   dense RAG encoder, and pure standalone generator.
//! - Expert 1 (`qwen-4b`): fast Qwen3.8-4B-Distill expert for responsive English
//!   dialogue, synthesis, calibrated refusal, and fast reasoning.
//! - Expert 2 (`qwen-9b`): stable Qwen3.8-9B for systems Rust, `#![no_std]`
//!   algorithms, multi-step proofs/puzzles, and autonomous `<err>` repair.
//!   Qwen4-9B-Preview is available as an explicit experimental override.
//! - Expert 3 (`oracle`): `marrow-memory::LocalRagEngine` (`1,580` local docs + `EpisodicStore`)
//!   + `marrow-systemizer::RustcWasmCompiler` + `haec_std` + `cradle::WasmSandbox(Pulley)`.

use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::state::GenerationMode;

mod http_sse;
mod pool;
mod router;
mod router_config;

pub use http_sse::extract_last_retrieve_query;
use http_sse::parse_http_host_port;
pub use pool::LlmExpertPool;
pub use router::{
    ActiveExpert, ExpertCatalog, ExpertPolicy, HaecProbeSignal, MoeRouteDecision,
    build_moe_system_prompt, route_moe,
};
pub use router_config::RouterConfig;

#[cfg(test)]
mod tests {
    use super::http_sse::*;
    use super::pool::*;
    use super::*;

    #[test]
    fn sse_buffer_keeps_utf8_split_across_chunks() {
        let line = "data: {\"content\":\"a—b…\"}\n".as_bytes();
        // Split inside the 3-byte em dash (U+2014).
        let split = line.iter().position(|&b| b == 0xE2).unwrap() + 1;
        let mut buf = SseLineBuffer::default();
        buf.push(&line[..split]);
        assert_eq!(buf.next_line(), None);
        buf.push(&line[split..]);
        assert_eq!(
            buf.next_line().as_deref(),
            Some("data: {\"content\":\"a—b…\"}")
        );
        assert_eq!(buf.next_line(), None);
    }

    #[test]
    fn sse_buffer_yields_every_line_of_a_chunk() {
        let mut buf = SseLineBuffer::default();
        buf.push(b"data: 1\n\ndata: 2\ndata: 3");
        assert_eq!(buf.next_line().as_deref(), Some("data: 1"));
        assert_eq!(buf.next_line().as_deref(), Some(""));
        assert_eq!(buf.next_line().as_deref(), Some("data: 2"));
        assert_eq!(buf.next_line(), None);
        buf.push(b"\n");
        assert_eq!(buf.next_line().as_deref(), Some("data: 3"));
    }

    /// Yields its parts in order, raising `WouldBlock` between them like a socket read timeout.
    struct StutteringReader {
        parts: Vec<&'static [u8]>,
        idx: usize,
        stall: bool,
    }

    impl Read for StutteringReader {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            if self.stall {
                self.stall = false;
                return Err(std::io::ErrorKind::WouldBlock.into());
            }
            let Some(part) = self.parts.get(self.idx) else {
                return Ok(0);
            };
            self.idx += 1;
            self.stall = true;
            out[..part.len()].copy_from_slice(part);
            Ok(part.len())
        }
    }

    #[test]
    fn read_line_survives_timeouts_mid_line_and_mid_character() {
        let euro = "€".as_bytes();
        let reader = StutteringReader {
            parts: vec![b"data: ab", &euro[..1], &euro[1..], b"c\n"],
            idx: 0,
            stall: false,
        };
        let mut reader = BufReader::with_capacity(64, reader);
        let cancel = AtomicBool::new(false);
        let line = read_line_cancellable(&mut reader, &cancel, Duration::from_secs(5)).unwrap();
        assert_eq!(line, "data: ab€c\n");
    }

    fn full_catalog() -> ExpertCatalog {
        ExpertCatalog {
            has_4b: true,
            has_9b: true,
            model_4b_id: Some("Qwen3.8-4B-Q4_K_M".to_string()),
            model_9b_id: Some("Qwen3.8-9B-Q4_K_M".to_string()),
            models_max: 1,
        }
    }

    #[test]
    fn stable_9b_wins_over_preview_regardless_of_discovery_order() {
        for ids in [
            ["Qwen3.8-9B-Q4_K_M", "Qwen4-9B-Preview"],
            ["Qwen4-9B-Preview", "Qwen3.8-9B-Q4_K_M"],
        ] {
            let mut catalog = ExpertCatalog::default();
            catalog.register_model_id("Qwen3.8-4B-Q4_K_M");
            for id in ids {
                catalog.register_model_id(id);
            }
            assert_eq!(catalog.model_9b_id.as_deref(), Some("Qwen3.8-9B-Q4_K_M"));
            assert!(catalog.short_status().contains("Qwen3.8-9B-Q4_K_M"));
            assert!(catalog.short_status().contains("Qwen3.8-4B-Q4_K_M"));
        }
    }

    #[test]
    fn preview_only_model_is_not_selected_automatically() {
        let mut catalog = ExpertCatalog::default();
        catalog.register_model_id("Qwen4-9B-Preview");
        catalog.register_fallback_model_id("Qwen4-9B-Preview");
        assert!(!catalog.has_any_llm());
        assert_eq!(catalog.short_status(), "haec-s2 only");
        catalog.register_fallback_model_id("custom-model-without-size");
        assert!(catalog.has_4b);
        assert!(!catalog.has_9b);
    }

    #[test]
    fn routes_rust_code_to_9b_and_casual_greeting_to_4b() {
        let cat = full_catalog();
        let probe_code = HaecProbeSignal {
            code_prob: 0.42,
            entropy: 1.5,
            ..Default::default()
        };
        let d_code = route_moe(
            &RouterConfig::default(),
            "Write a clean `#![no_std]` Rust function `pub fn str_len(s: &str) -> usize`.",
            GenerationMode::Adaptive,
            ExpertPolicy::AutoMoe,
            &probe_code,
            0.4,
            true,
            true,
            &cat,
        );
        assert_eq!(d_code.primary, ActiveExpert::Qwen38_9B);
        assert_eq!(d_code.rationale, "rust+oracle");
        assert_eq!(d_code.max_repair_hops, 2);
        let sum: f32 = d_code.weights.iter().map(|(_, w)| *w).sum();
        assert!((sum - 1.0).abs() < 1e-4);

        let probe_hi = HaecProbeSignal {
            entropy: 2.0,
            ..Default::default()
        };
        let d_hi = route_moe(
            &RouterConfig::default(),
            "hey how are you",
            GenerationMode::Adaptive,
            ExpertPolicy::AutoMoe,
            &probe_hi,
            0.1,
            true,
            true,
            &cat,
        );
        assert_eq!(d_hi.primary, ActiveExpert::Qwen38_4B);
        assert_eq!(d_hi.rationale, "fast english");
    }

    #[test]
    fn honors_haec_pure_and_epistemic_guard() {
        let cat = full_catalog();
        let probe_refuse = HaecProbeSignal {
            refusal_prob: 0.35,
            ..Default::default()
        };
        let d_ref = route_moe(
            &RouterConfig::default(),
            "What was the exact closing share price of ACME Robotics on Tuesday, March 14, 2029?",
            GenerationMode::DeepThink,
            ExpertPolicy::AutoMoe,
            &probe_refuse,
            0.0,
            true,
            true,
            &cat,
        );
        assert!(d_ref.epistemic_guard);

        let d_pure = route_moe(
            &RouterConfig::default(),
            "Write a binary search in Rust",
            GenerationMode::DeepThink,
            ExpertPolicy::HaecPure,
            &probe_refuse,
            0.2,
            true,
            true,
            &cat,
        );
        assert_eq!(d_pure.primary, ActiveExpert::HaecS2);
    }

    #[test]
    fn future_year_alone_raises_the_epistemic_guard() {
        let cfg = RouterConfig {
            current_year: 2026,
            ..RouterConfig::default()
        };
        let quiet = HaecProbeSignal::default();
        let route = |prompt: &str| {
            route_moe(
                &cfg,
                prompt,
                GenerationMode::Adaptive,
                ExpertPolicy::AutoMoe,
                &quiet,
                0.0,
                true,
                true,
                &full_catalog(),
            )
        };
        assert!(route("Who wins the 2027 world cup final?").epistemic_guard);
        assert!(!route("Who won the 2022 world cup final?").epistemic_guard);
        assert!(!route("Allocate a 4096 byte buffer").epistemic_guard);
    }

    #[test]
    fn config_overrides_change_the_route() {
        let probe = HaecProbeSignal {
            code_prob: 0.42,
            entropy: 1.5,
            ..Default::default()
        };
        let prompt = "Write a Rust function that sorts a slice";
        let route = |cfg: &RouterConfig, mode| {
            route_moe(
                cfg,
                prompt,
                mode,
                ExpertPolicy::AutoMoe,
                &probe,
                0.0,
                false,
                true,
                &full_catalog(),
            )
        };
        let shipped = RouterConfig::default();
        assert_eq!(
            route(&shipped, GenerationMode::Adaptive).rationale,
            "rust+oracle"
        );
        assert_eq!(route(&shipped, GenerationMode::Fast).max_repair_hops, 1);

        let mut tuned = shipped.clone();
        tuned.keywords.code.clear();
        tuned.thresholds.code_prob = 0.9;
        tuned.repair_hops.fast = 3;
        let d = route(&tuned, GenerationMode::Adaptive);
        assert_ne!(d.rationale, "rust+oracle");
        assert_eq!(route(&tuned, GenerationMode::Fast).max_repair_hops, 3);
    }

    #[test]
    fn extracts_unanswered_retrieve_query() {
        assert_eq!(
            extract_last_retrieve_query("<think>check</think><retrieve>LoopedKvCache</retrieve>"),
            Some("LoopedKvCache".to_string())
        );
        assert_eq!(
            extract_last_retrieve_query(
                "<retrieve>LoopedKvCache</retrieve><result>[doc 1] ok</result>Answer"
            ),
            None
        );
    }

    #[test]
    fn stderr_tail_keeps_last_lines_and_mirrors_full_log() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("state/quiddity/llama-server.log");
        let input: String = (0..100).map(|i| format!("line {i}\n")).collect();
        let tail = StderrTail::spawn(std::io::Cursor::new(input.clone()), Some(log.clone()));
        tail.wait_drained(Duration::from_secs(5));
        assert!(tail.reader.is_finished());

        let rendered = tail.render(20);
        assert!(rendered.contains("last 20 line(s)"), "{rendered}");
        assert!(rendered.contains(&log.display().to_string()), "{rendered}");
        assert!(rendered.ends_with("line 99"), "{rendered}");
        assert!(rendered.contains("\nline 80\n"), "{rendered}");
        assert!(!rendered.contains("line 79"), "{rendered}");
        assert_eq!(fs::read_to_string(&log).unwrap(), input);
    }

    #[test]
    fn stderr_tail_renders_nothing_for_silent_child() {
        let tail = StderrTail::spawn(std::io::empty(), None);
        tail.wait_drained(Duration::from_secs(5));
        assert_eq!(tail.render(20), "");
    }

    #[test]
    fn stderr_log_rotates_previous_run_and_oversized_output() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("llama-server.log");
        let rotated = dir.path().join("llama-server.log.1");
        fs::write(&log, "previous run\n").unwrap();

        // 10 lines of 10 bytes against a 35-byte cap: rotations at lines 4, 7, 10.
        let input: String = (0..10).map(|i| format!("line {i:04}\n")).collect();
        let tail = StderrTail::spawn_with_limit(std::io::Cursor::new(input), Some(log.clone()), 35);
        tail.wait_drained(Duration::from_secs(5));

        assert_eq!(fs::read_to_string(&log).unwrap(), "line 0009\n");
        assert_eq!(
            fs::read_to_string(&rotated).unwrap(),
            "line 0006\nline 0007\nline 0008\n"
        );
    }
}
