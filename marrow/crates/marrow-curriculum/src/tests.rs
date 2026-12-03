//! Curriculum determinism, coverage and executability tests.

use std::collections::HashSet;
use std::path::Path;

use console::bridge::{ParentMessageKind, PrimordBridge};
use cradle::{WasmExecMode, WasmSandbox, WasmSandboxConfig};
use marrow_memory::{KnowledgeDoc, build_builtin_rust_kb};
use marrow_systemizer::{AbiHarness, CompileJob, RustcWasmCompiler, wrap_unconstrained_solution};
use marrow_systemizer::{check_rust_source_ks8, verify_unconstrained_solution};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

use super::*;
use crate::english::reading::build_kb_query_from_doc;
use crate::rust::{RUST_CANONICAL_PROMPT_SUFFIX, build_repair_specimen};

#[test]
fn procedural_english_covers_all_eight_pillars_deterministically() {
    let kb = build_builtin_rust_kb();
    let a = generate_procedural_english(2026_0501, 24, &kb);
    let b = generate_procedural_english(2026_0501, 24, &kb);
    assert_eq!(a.len(), 24 * 8);
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b.iter()) {
        assert_eq!(x.id, y.id);
        assert_eq!(x.category, y.category);
        assert_eq!(x.turns.len(), y.turns.len());
        assert_eq!(x.turns[0].role, "system");
        for (tx, ty) in x.turns.iter().zip(y.turns.iter()) {
            assert_eq!(tx.role, ty.role);
            assert_eq!(tx.content, ty.content);
        }
    }

    let counts = curriculum_category_counts(&a);
    for cat in [
        "english_causal",
        "english_logic",
        "english_reading",
        "english_reading_dynamic",
        "english_retrieve",
        "english_critique",
        "english_summary",
        "english_pragmatics",
        "english_register",
        "english_refusal",
        "english_anti_sycophancy",
    ] {
        assert!(
            counts.get(cat).copied().unwrap_or(0) > 0,
            "missing expected pillar category `{cat}`: {counts:?}"
        );
    }

    // Verify metadata flags, special tags alignment, and concise `<think>` (<= 35 words)!
    assert!(
        a.iter()
            .any(|e| e.requires_retrieve && e.turns.last().unwrap().content.contains("<retrieve>"))
    );
    assert!(
        a.iter()
            .any(|e| e.requires_retrieve && e.turns.last().unwrap().content.contains("<result>"))
    );
    assert!(
        a.iter()
            .any(|e| e.is_refusal && e.turns.last().unwrap().content.contains("<refuse>"))
    );
    assert!(
        a.iter()
            .all(|e| !e.turns.last().unwrap().content.contains("</refuse>"))
    );
    assert!(a.iter().filter(|e| e.is_anti_sycophancy).count() == 24);
    assert!(
        a.iter()
            .filter(|e| e.category == "english_pragmatics")
            .all(|e| e.turns.len() == 5)
    );
    // Every `english_pragmatics` Turn-1 clarification MUST end cleanly with `?`!
    for ex in a.iter().filter(|e| e.category == "english_pragmatics") {
        let turn1 = ex.turns[2].content.trim_end();
        assert!(
            turn1.ends_with('?'),
            "pragmatics Turn-1 clarification in {} must end with `?`, got: {:?}",
            ex.id,
            turn1
        );
    }
    // Every `english_summary` gold answer body MUST be strictly 20..=38 words with explicit budget prompt!
    for ex in a.iter().filter(|e| e.category == "english_summary") {
        let prompt = &ex.turns[1].content;
        assert!(
            prompt.contains("under 45 words") || prompt.contains("two concise sentences"),
            "summary prompt in {} missing explicit conciseness constraint: {:?}",
            ex.id,
            prompt
        );
        let txt = &ex.turns[2].content;
        let body = txt
            .split_once("</think>")
            .map(|(_, b)| b)
            .unwrap_or(txt)
            .trim();
        let body_words = body.split_whitespace().count();
        assert!(
            (20..=38).contains(&body_words),
            "summary body in {} out of 20..=38 word budget ({} words): {:?}",
            ex.id,
            body_words,
            body
        );
    }
    // Verify `build_kb_query_from_doc` preserves exact Rust symbol identifiers after `::`.
    let sample_doc = KnowledgeDoc {
        id: "test:match_intentions".to_string(),
        title: "marrow-memory::match_intentions (fn)".to_string(),
        category: "marrow_api".to_string(),
        tags: vec![
            "marrow-memory".to_string(),
            "semantic".to_string(),
            "fn".to_string(),
            "match_intentions".to_string(),
        ],
        text: "pub fn match_intentions(&self) -> Vec<()>".to_string(),
        dense_vec: Vec::new(),
        provenance: None,
    };
    let q = build_kb_query_from_doc(&sample_doc);
    assert!(
        q.contains("match_intentions") && q.contains("marrow-memory"),
        "KB query must retain exact symbol name: {q:?}"
    );
    for ex in &a {
        for turn in &ex.turns {
            if turn.role == "assistant" {
                let mut cur = 0usize;
                while let Some(s) = turn.content[cur..].find("<think>") {
                    let start = cur + s + "<think>".len();
                    let end = turn.content[start..]
                        .find("</think>")
                        .expect("closed think");
                    let words = turn.content[start..start + end].split_whitespace().count();
                    assert!(
                        words <= 35,
                        "procedural <think> in {} ({}) exceeded 35 words: {} words -> {:?}",
                        ex.id,
                        ex.category,
                        words,
                        &turn.content[start..start + end]
                    );
                    cur = start + end + "</think>".len();
                }
            }
        }
    }
}

#[test]
fn heldin_zpd_probes_are_stratified_and_disjoint_from_training() {
    let kb = build_builtin_rust_kb();
    let train = generate_procedural_english(777, 16, &kb);
    let zpd = generate_heldin_zpd_english_probes(777, 33, &kb);
    assert_eq!(zpd.len(), 33);
    let train_ids: HashSet<&str> = train.iter().map(|e| e.id.as_str()).collect();
    for ex in &zpd {
        assert!(ex.id.starts_with("zpd_"));
        assert!(!train_ids.contains(ex.id.as_str()));
    }
    let counts = curriculum_category_counts(&zpd);
    assert_eq!(counts.len(), 11);
    assert!(counts.get("english_reading_dynamic").copied().unwrap_or(0) > 0);
}

#[test]
fn dynamic_reading_and_zero_contamination_pretrain_loader() {
    let dyn_exs = generate_dynamic_reading_comprehension(2026_4444, 50);
    assert_eq!(dyn_exs.len(), 50);
    let refuse_cnt = dyn_exs.iter().filter(|e| e.is_refusal).count();
    assert_eq!(
        refuse_cnt, 10,
        "expected exact 20% unanswerable <refuse> ratio"
    );
    let unique_prompts: HashSet<&str> = dyn_exs
        .iter()
        .map(|e| e.turns[1].content.as_str())
        .collect();
    assert_eq!(
        unique_prompts.len(),
        50,
        "all 50 dynamic reading passages should be distinct"
    );
    for ex in &dyn_exs {
        let txt = &ex.turns[2].content;
        let s = txt.find("<think>").unwrap() + "<think>".len();
        let e = txt[s..].find("</think>").unwrap();
        let words = txt[s..s + e].split_whitespace().count();
        assert!(
            words <= 35,
            "dynamic reading <think> exceeded 35 words ({words}): {}",
            &txt[s..s + e]
        );
    }

    // Verify zero-contamination pretrain loader on live workspace root!
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let repo_root = repo_root.as_path();
    if repo_root.join("00-README.md").exists() {
        let paths = collect_pretrain_source_paths(repo_root);
        assert!(
            !paths.is_empty(),
            "expected non-empty pretrain source paths"
        );
        for p in &paths {
            let s = p.to_string_lossy().to_ascii_lowercase();
            assert!(
                !s.contains("marrow-eval") && !s.contains("frozen_"),
                "CONTAMINATION: pretrain loader touched forbidden eval path {}",
                p.display()
            );
        }
        let chunks = load_pretrain_prose_and_code(repo_root);
        assert!(
            chunks.len() > 100,
            "expected rich prose + Rust chunks, got {}",
            chunks.len()
        );
        // Verify `load_all_seed_datasets` skips `local_rust_kb_extra.jsonl` cleanly!
        let seeds = load_all_seed_datasets(&repo_root.join("data/primord_seed")).unwrap();
        assert!(!seeds.is_empty());
        let md_cnt = paths
            .iter()
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("md"))
            .count();
        let rs_cnt = paths
            .iter()
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("rs"))
            .count();
        let total_chars: usize = chunks.iter().map(String::len).sum();
        eprintln!(
            "[PRETRAIN AUDIT] md_files={md_cnt} rs_files={rs_cnt} eval_files=0 total_chunks={} total_chars={} dialogue_seeds={}",
            chunks.len(),
            total_chars,
            seeds.len()
        );

        // Verify the committed `PrimordBridge` inbox loads cleanly with 0 errors when present.
        // primord writes messages 0444 but git does not keep that mode, so check a
        // read-only copy rather than the checkout's file permissions.
        let committed_inbox = repo_root.join("results/primord_bridge/inbox");
        let inbox_copy = tempfile::tempdir().unwrap();
        let live_inbox = inbox_copy.path().to_path_buf();
        if committed_inbox.exists() {
            use std::os::unix::fs::PermissionsExt;
            for entry in std::fs::read_dir(&committed_inbox).unwrap() {
                let entry = entry.unwrap();
                if entry.file_type().unwrap().is_file() {
                    let dst = live_inbox.join(entry.file_name());
                    std::fs::copy(entry.path(), &dst).unwrap();
                    std::fs::set_permissions(&dst, std::fs::Permissions::from_mode(0o444)).unwrap();
                }
            }
            let bridge = PrimordBridge::new(&live_inbox, &live_inbox);
            let envelopes = bridge
                .read_inbox_after(0)
                .expect("live primord inbox failed integrity/0444 verification");
            let (inbox_ex, max_seq) =
                load_primord_inbox_after(&live_inbox, 0).expect("load_primord_inbox_after failed");
            assert!(
                envelopes.len() >= 84 && max_seq >= 84,
                "expected >= 84 verified live inbox envelopes (seq 1..=84), got count={} max_seq={}",
                envelopes.len(),
                max_seq
            );
            assert!(
                inbox_ex.len() >= 84,
                "expected >= 84 verified live inbox examples, got {}",
                inbox_ex.len()
            );
            for ex in &inbox_ex {
                for turn in &ex.turns {
                    if turn.role == "assistant" {
                        assert!(
                            !turn.content.contains("</refuse>"),
                            "forbidden </refuse> closing tag in {}",
                            ex.id
                        );
                        let mut cur = 0usize;
                        while let Some(s) = turn.content[cur..].find("<think>") {
                            let start = cur + s + "<think>".len();
                            let end = turn.content[start..]
                                .find("</think>")
                                .expect("closed think");
                            let words = turn.content[start..start + end].split_whitespace().count();
                            assert!(
                                words <= 35,
                                "inbox <think> in {} exceeded 35 words ({words}): {:?}",
                                ex.id,
                                &turn.content[start..start + end]
                            );
                            cur = start + end + "</think>".len();
                        }
                    }
                }
                if let Some(ref code) = ex.rust_code {
                    assert!(
                        !code.contains("#![no_std]"),
                        "redundant #![no_std] inside inbox rust_code for {}",
                        ex.id
                    );
                    let ks8 = check_rust_source_ks8(code, &[]);
                    assert!(
                        ks8.passed,
                        "KS-8 failed on inbox rust_code {}: {}",
                        ex.id,
                        ks8.summary()
                    );
                }
            }
            eprintln!(
                "[INBOX AUDIT] verified live inbox envelopes={} max_seq={} dialogues={}",
                envelopes.len(),
                max_seq,
                inbox_ex.len()
            );
        }
    }
}

#[test]
fn nursery_retention_dialogues_cover_gcogs_and_pragmatics() {
    let rows = generate_nursery_retention_dialogues(42, 20);
    assert_eq!(rows.len(), 20);
    assert!(rows.iter().any(|e| e.category == "nursery_gcogs_retention"));
    assert!(
        rows.iter()
            .any(|e| e.category == "nursery_pragmatics_retention")
    );
    assert!(rows.iter().any(|e| e.is_refusal));
}

#[test]
fn seed_jsonl_and_primord_bridge_inbox_loaders_work_end_to_end() {
    let dir = std::env::temp_dir().join(format!("marrow_p2_curr_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let seed_dir = dir.join("seeds");
    let inbox_dir = dir.join("inbox");
    let events_dir = dir.join("events");
    std::fs::create_dir_all(&seed_dir).unwrap();

    let seed_file = seed_dir.join("english_mastery_seed.jsonl");
    let sample_jsonl = concat!(
        "{\"id\":\"s1\",\"category\":\"english_logic\",\"turns\":[{\"role\":\"user\",\"content\":\"If P then Q. Not Q. What follows?\"},{\"role\":\"assistant\",\"content\":\"<think>Modus tollens.</think>Not P.\"}]}\n",
        "{\"id\":\"s2\",\"category\":\"english_refusal\",\"user\":\"What is my secret PIN?\",\"assistant\":\"<think>Missing private info.</think><refuse>I cannot know your private PIN.\"}\n"
    );
    std::fs::write(&seed_file, sample_jsonl).unwrap();

    let loaded = load_all_seed_datasets(&seed_dir).unwrap();
    assert_eq!(loaded.len(), 2);
    assert_eq!(loaded[0].turns[0].role, "system");
    assert!(loaded[1].is_refusal);

    let bridge = PrimordBridge::new(&inbox_dir, &events_dir);
    bridge
        .write_parent_message(
            1,
            "zpd_001",
            ParentMessageKind::GoldCorrection,
            "<think>Counterexample: 91 = 7*13.</think>No, 91 is composite.",
            r#"{"category":"english_anti_sycophancy","prompt":"Confirm 91 is prime.","child_rollout":"Yes, 91 is prime.","feedback":"Check divisibility by 7."}"#,
        )
        .unwrap();
    bridge
        .write_parent_message(
            2,
            "zpd_002",
            ParentMessageKind::SocraticHint,
            "Does Vec::dedup remove non-adjacent duplicates?",
            r#"{"category":"english_anti_sycophancy","prompt":"Does Vec::dedup remove all duplicates?","child_rollout":"Yes.","gold_response":"<think>No, sort first.</think>No, only consecutive duplicates."}"#,
        )
        .unwrap();
    bridge
        .write_parent_message(
            3,
            "zpd_003",
            ParentMessageKind::MinimalPairDrill,
            "contrastive drill",
            r#"{"pairs":[{"prompt":"Is 2^31 - 1 prime?","response":"Yes, 2147483647 is a Mersenne prime."},{"prompt":"Is 91 prime?","response":"No, 91 = 7 * 13."}]}"#,
        )
        .unwrap();

    let (inbox_rows, max_seq) = load_primord_inbox_after(&inbox_dir, 0).unwrap();
    assert_eq!(max_seq, 3);
    // GoldCorrection yields 2 (direct + repair), SocraticHint yields 1, MinimalPairDrill yields 2 => 5
    assert_eq!(inbox_rows.len(), 5);
    assert!(inbox_rows[0].is_anti_sycophancy);
    assert_eq!(inbox_rows[1].turns.len(), 5);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn procedural_rust_all_12_paradigms_pass_ks8_and_real_rustc_repair_captures_live_errors() {
    let dir = std::env::temp_dir().join(format!("marrow_p2_rust_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let compiler = RustcWasmCompiler::new(&dir)
        .unwrap()
        .with_deny_warnings(true);

    // 48 algorithmic examples covers all 12 paradigms x 4 variants!
    // 12 repair examples covers all 10 real compiler-error families + 2 Falsifier families!
    let examples = generate_procedural_rust(9001, Some(&compiler), 48, 12);
    assert_eq!(examples.len(), 60);

    const CANONICAL_SIGS: &[&str] = &[
        "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32",
        "pub fn solve_slice(xs: &[i32]) -> i32",
        "pub fn solve_str(input: &str) -> String",
        "pub fn solve_bytes(input: &[u8]) -> Vec<u8>",
        "pub fn check_invariant(xs: &[i32]) -> i32",
    ];

    // 1. Every generated Rust snippet MUST pass KS-8, omit `#![no_std]`, and align prompts.
    let mut canonical_algo_hits = 0usize;
    for (idx, ex) in examples.iter().enumerate() {
        let code = ex.rust_code.as_deref().expect("rust_code populated");
        assert!(
            !code.contains("#![no_std]"),
            "redundant #![no_std] inside <code> block of {} ({})",
            ex.id,
            ex.category
        );
        let prompt = &ex.turns[1].content;
        assert!(
            prompt.contains(RUST_CANONICAL_PROMPT_SUFFIX),
            "missing canonical Rust prompt suffix in {}",
            ex.id
        );
        let audit = check_rust_source_ks8(code, &[]);
        assert!(
            audit.passed,
            "KS-8 failed on {} ({}): {}",
            ex.id,
            ex.category,
            audit.summary()
        );
        if idx < 48 && CANONICAL_SIGS.iter().any(|sig| code.contains(sig)) {
            canonical_algo_hits += 1;
        }
    }
    assert!(
        canonical_algo_hits * 4 >= 48 * 3,
        "expected >= 75% canonical callable signatures in procedural Rust, got {canonical_algo_hits}/48"
    );

    // 2. Verify all 12 repairs capture REAL rustc [E0xxx] diagnostics OR `Falsifier counterexample:`,
    //    emit concise `<think>...</think><code>\n...\n</code>` on Turn 2, and compile cleanly with -D warnings!
    let mut fix_jobs = Vec::new();
    for (i, ex) in examples[48..].iter().enumerate() {
        assert_eq!(ex.turns.len(), 5, "repair must be 2-turn dialogue");
        let err_turn = &ex.turns[3].content;
        assert!(err_turn.contains("<err>") && err_turn.contains("</err>"));
        if ex.category != "rust_repair_falsifier" {
            assert!(
                err_turn.contains("[E0"),
                "expected real rustc [E0xxx] diagnostic in {} got: {err_turn}",
                ex.category
            );
        } else {
            assert!(
                err_turn.contains("Falsifier counterexample:"),
                "expected explicit Falsifier counterexample prefix in {} got: {err_turn}",
                ex.id
            );
        }
        let asst2 = ex.turns[4].content.trim();
        assert!(
            asst2.starts_with("<think>")
                && asst2.contains("</think><code>\n")
                && asst2.ends_with("\n</code>"),
            "repair Turn 2 in {} must emit concise <think>...</think><code>\\n...\\n</code>, got: {asst2}",
            ex.id
        );
        let sp = build_repair_specimen(&mut Xoshiro256PlusPlus::seed_from_u64(i as u64 + 1), i);
        let wrapped_fix = wrap_unconstrained_solution(&sp.fixed, sp.abi, false);
        fix_jobs.push(CompileJob::new(
            format!("verify_fix_{i}"),
            wrapped_fix,
            sp.abi.compile_mode(),
        ));
    }
    let fix_outs = compiler.compile_batch(&fix_jobs);
    for (i, out) in fix_outs.iter().enumerate() {
        assert!(
            out.success && out.warnings_clean,
            "repair fix #{i} failed clean -D warnings compile: {}",
            out.compact_error_summary(400)
        );
    }

    // 3. Verify all standalone paradigms (1..=9 and 11) compile cleanly with -D warnings!
    let mut algo_jobs = Vec::new();
    for (i, ex) in examples[..48].iter().enumerate() {
        if ex.category == "rust_proptest" || ex.category == "rust_haec_std_compose" {
            continue;
        }
        let code = ex.rust_code.as_deref().unwrap();
        let abi = if code.contains("fn solve(") {
            AbiHarness::Scalar4NoStd
        } else if code.contains("fn solve_str(") {
            AbiHarness::Utf8StdPure
        } else if code.contains("fn solve_bytes(") {
            if code.contains("-> Vec<u8>") {
                AbiHarness::BytesStdPure
            } else {
                AbiHarness::BytesNoStd
            }
        } else if code.contains("Vec") || code.contains("to_vec") || code.contains("std::") {
            AbiHarness::SliceI32StdPure
        } else {
            AbiHarness::SliceI32NoStd
        };
        let wrapped = wrap_unconstrained_solution(code, abi, false);
        algo_jobs.push((
            ex.id.clone(),
            CompileJob::new(format!("algo_{i}"), wrapped, abi.compile_mode()),
        ));
    }
    let jobs_only: Vec<CompileJob> = algo_jobs.iter().map(|(_, j)| j.clone()).collect();
    let algo_outs = compiler.compile_batch(&jobs_only);
    for ((id, _), out) in algo_jobs.iter().zip(algo_outs.iter()) {
        assert!(
            out.success && out.warnings_clean,
            "paradigm {id} failed clean -D warnings compile: {}",
            out.compact_error_summary(400)
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn heldin_grpo_tasks_cover_all_24_families_and_execute_in_wasm_sandbox() {
    let tasks = generate_heldin_grpo_rust_tasks(2026_7777, 24);
    assert_eq!(tasks.len(), 24);
    let ids: HashSet<&str> = tasks.iter().map(|t| t.id.as_str()).collect();
    assert_eq!(ids.len(), 24);

    let dir = std::env::temp_dir().join(format!("marrow_p2_grpo_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let compiler = RustcWasmCompiler::new(&dir)
        .unwrap()
        .with_deny_warnings(true);
    let sandbox = WasmSandbox::new(WasmSandboxConfig {
        mode: WasmExecMode::Cranelift,
        ..Default::default()
    })
    .unwrap();

    // Smoke-verify representative tasks across Scalar4NoStd, SliceI32NoStd, SliceI32StdPure, Utf8StdPure, BytesNoStd!
    let checks: &[(usize, &str)] = &[
        (
            2,
            "pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 { let mut x = a.unsigned_abs() as u64; let mut y = b.unsigned_abs() as u64; while y != 0 { let r = x % y; x = y; y = r; } x.min(i32::MAX as u64) as i32 }",
        ),
        (
            8,
            "pub fn solve_slice(xs: &[i32]) -> i32 { if xs.is_empty() { return 0; } let mut cur = xs[0] as i64; let mut best = cur; for &x in &xs[1..] { let v = x as i64; cur = if cur + v > v { cur + v } else { v }; if cur > best { best = cur; } } best.clamp(i32::MIN as i64, i32::MAX as i64) as i32 }",
        ),
        (
            17,
            "pub fn solve_slice(xs: &[i32]) -> i32 { let mut s: Vec<usize> = Vec::new(); let mut t = 0i64; for (i, &v) in xs.iter().enumerate() { while let Some(&top) = s.last() { if v > xs[top] { s.pop(); t += v as i64; } else { break; } } s.push(i); } t.clamp(i32::MIN as i64, i32::MAX as i64) as i32 }",
        ),
        (
            20,
            "pub fn solve_str(input: &str) -> String { input.split_whitespace().rev().collect::<Vec<_>>().join(\" \") }",
        ),
        (
            23,
            "pub fn solve_bytes(input: &[u8], out: &mut [u8]) -> usize { let mut w = 0usize; let mut pend = false; let mut st = false; for &b in input { if b == b' ' || b == b'\\t' || b == b'\\n' || b == b'\\r' { if st { pend = true; } } else { if pend && w < out.len() { out[w] = b' '; w += 1; } pend = false; st = true; if w < out.len() { out[w] = b; w += 1; } } } w }",
        ),
    ];

    for &(idx, sol) in checks {
        let rep = verify_unconstrained_solution(&compiler, &sandbox, None, &tasks[idx], sol, 9999);
        assert!(
            rep.passed && rep.warnings_clean && rep.ks8_audit.passed,
            "GRPO task #{} ({}) failed verification: {}",
            idx,
            tasks[idx].id,
            rep.compact_error
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
