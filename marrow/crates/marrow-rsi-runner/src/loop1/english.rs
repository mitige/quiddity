//! Pulley-execution-grounded English code-analysis puzzles and their scoring.

use cradle::WasmSandbox;
use marrow_systemizer::{AbiHarness, CompileMode, RustcWasmCompiler, wrap_unconstrained_solution};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::loop1::EnglishCodePuzzle;

/// Builds an execution-grounded English code-analysis puzzle by compiling a real `#![no_std]` Rust
/// function and executing it LIVE inside `WasmExecMode::PulleyInterpreter` on adversarial inputs!
pub(crate) fn build_execution_grounded_english_puzzle(
    compiler: &RustcWasmCompiler,
    pulley_sandbox: &WasmSandbox,
    gen_idx: usize,
    idx: usize,
    seed: u64,
) -> Option<EnglishCodePuzzle> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(
        seed ^ (gen_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (idx as u64).wrapping_mul(97),
    );
    let kind = (gen_idx + idx) % 4;
    let (snippet, abi, prompt_inputs_desc, complexity, concepts, edge_note, inputs_exec) =
        match kind {
            0 => {
                let k = rng.gen_range(2i32..7);
                let src = format!(
                    "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {{\n\
                     \x20   let s = a.saturating_mul({k}).saturating_add(b);\n\
                     \x20   let lo = if c < d {{ c }} else {{ d }};\n\
                     \x20   let hi = if c < d {{ d }} else {{ c }};\n\
                     \x20   s.clamp(lo, hi)\n\
                     }}"
                );
                let a1 = rng.gen_range(-20i32..25);
                let b1 = rng.gen_range(-15i32..15);
                let c1 = -10;
                let d1 = 25;
                (
                    src,
                    AbiHarness::Scalar4NoStd,
                    format!(
                        "(1) `solve({a1}, {b1}, {c1}, {d1})` and (2) `solve(i32::MAX, 10, 50, -50)`"
                    ),
                    "O(1)",
                    vec![
                        vec![
                            "saturat".to_string(),
                            "overflow".to_string(),
                            "panic".to_string(),
                        ],
                        vec![
                            "clamp".to_string(),
                            "bound".to_string(),
                            "range".to_string(),
                        ],
                        vec!["o(1)".to_string(), "constant".to_string()],
                    ],
                    "Uses saturating arithmetic so i32::MAX never overflows or panics, normalizes [lo, hi] even when c > d, and clamps cleanly in O(1) time.",
                    vec![vec![a1, b1, c1, d1], vec![i32::MAX, 10, 50, -50]],
                )
            }
            1 => {
                let src = "pub fn solve_slice(xs: &[i32]) -> i32 {\n\
                           \x20   if xs.is_empty() { return 0; }\n\
                           \x20   let mut best = xs[0] as i64;\n\
                           \x20   let mut cur = xs[0] as i64;\n\
                           \x20   let mut i = 1usize;\n\
                           \x20   while i < xs.len() {\n\
                           \x20       let v = xs[i] as i64;\n\
                           \x20       cur = if cur + v > v { cur + v } else { v };\n\
                           \x20       if cur > best { best = cur; }\n\
                           \x20       i += 1;\n\
                           \x20   }\n\
                           \x20   best.clamp(i32::MIN as i64, i32::MAX as i64) as i32\n\
                           }"
                .to_string();
                let s1 = vec![
                    rng.gen_range(-5..=5),
                    rng.gen_range(1..=8),
                    rng.gen_range(-10..=-1),
                    rng.gen_range(2..=9),
                    rng.gen_range(1..=6),
                ];
                let s2 = vec![-8, -3, -12];
                (
                    src,
                    AbiHarness::SliceI32NoStd,
                    format!(
                        "(1) `solve_slice(&{s1:?})` and (2) `solve_slice(&{s2:?})` (plus empty slice `&[]`)"
                    ),
                    "O(n)",
                    vec![
                        vec!["empty".to_string(), "0".to_string()],
                        vec![
                            "negative".to_string(),
                            "subarray".to_string(),
                            "kadane".to_string(),
                        ],
                        vec!["o(n)".to_string(), "linear".to_string()],
                    ],
                    "Handles empty slices by returning 0, preserves negative maxima on all-negative inputs, widens sums to i64 to avoid overflow, and runs in O(n) time and O(1) space.",
                    vec![s1, s2, vec![]],
                )
            }
            2 => {
                let src = "pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 {\n\
                           \x20   let mut x = a.unsigned_abs();\n\
                           \x20   let mut y = b.unsigned_abs();\n\
                           \x20   while y != 0 {\n\
                           \x20       let t = x % y;\n\
                           \x20       x = y;\n\
                           \x20       y = t;\n\
                           \x20   }\n\
                           \x20   if x > i32::MAX as u32 { i32::MAX } else { x as i32 }\n\
                           }"
                .to_string();
                let a1 = rng.gen_range(2..=12) * 6;
                let b1 = rng.gen_range(2..=12) * 4;
                (
                    src,
                    AbiHarness::Scalar4NoStd,
                    format!("(1) `solve({a1}, {b1}, 0, 0)` and (2) `solve(i32::MIN, 0, 0, 0)`"),
                    "O(log min(|a|, |b|))",
                    vec![
                        vec![
                            "gcd".to_string(),
                            "divisor".to_string(),
                            "euclid".to_string(),
                        ],
                        vec![
                            "unsigned_abs".to_string(),
                            "i32::min".to_string(),
                            "overflow".to_string(),
                        ],
                        vec!["o(log".to_string(), "logarithmic".to_string()],
                    ],
                    "Uses unsigned_abs() so i32::MIN does not panic on negation, saturates 2^31 to i32::MAX, and terminates in O(log min(|a|, |b|)) time.",
                    vec![vec![a1, b1, 0, 0], vec![i32::MIN, 0, 0, 0]],
                )
            }
            _ => {
                let src = "pub fn solve_slice(xs: &[i32]) -> i32 {\n\
                           \x20   if xs.is_empty() { return 0; }\n\
                           \x20   let mut runs = 1i32;\n\
                           \x20   let mut i = 1usize;\n\
                           \x20   while i < xs.len() {\n\
                           \x20       if xs[i] != xs[i - 1] { runs += 1; }\n\
                           \x20       i += 1;\n\
                           \x20   }\n\
                           \x20   runs\n\
                           }"
                .to_string();
                let s1 = vec![2, 2, 5, 5, 5, 1, 9, 9];
                let s2 = vec![4, 4, 4, 4];
                (
                    src,
                    AbiHarness::SliceI32NoStd,
                    format!(
                        "(1) `solve_slice(&{s1:?})` and (2) `solve_slice(&{s2:?})` (and `&[]`)"
                    ),
                    "O(n)",
                    vec![
                        vec![
                            "run".to_string(),
                            "contiguous".to_string(),
                            "group".to_string(),
                        ],
                        vec!["empty".to_string(), "0".to_string()],
                        vec!["o(n)".to_string(), "linear".to_string()],
                    ],
                    "Counts maximal contiguous runs of equal elements, returns 0 on empty slices without indexing xs[0], and executes in O(n) time and O(1) space.",
                    vec![s1, s2, vec![]],
                )
            }
        };

    let wrapped = wrap_unconstrained_solution(&snippet, abi, false);
    let comp = compiler.compile_with_haec_std(
        &format!("eng_puzzle_g{gen_idx}_i{idx}"),
        &wrapped,
        CompileMode::NoStd,
        None,
    );
    if !comp.success {
        return None;
    }
    let compiled = pulley_sandbox.compile_module(&comp.wasm_bytes).ok()?;
    let mut expected_outputs = Vec::new();
    for inp in &inputs_exec {
        let val = match abi {
            AbiHarness::Scalar4NoStd => {
                pulley_sandbox
                    .run_i32_4_compiled(&compiled, inp[0], inp[1], inp[2], inp[3])
                    .ok()?
                    .value
            }
            _ => {
                pulley_sandbox
                    .run_i32_slice_compiled(&compiled, inp)
                    .ok()?
                    .value
            }
        };
        expected_outputs.push(val.to_string());
    }

    let prompt = format!(
        "Analyze the following pure `#![no_std]` Rust function:\n<code>\n{snippet}\n</code>\n\n\
         State concisely in clear technical English:\n\
         1. Its exact return values for {prompt_inputs_desc}.\n\
         2. How it handles boundary/overflow or empty-input edge cases.\n\
         3. Its time complexity."
    );
    let reference_explanation = format!(
        "The exact verified return values are {} (respectively). {} Time complexity: {complexity}.",
        expected_outputs.join(", "),
        edge_note
    );

    Some(EnglishCodePuzzle {
        id: format!("az_eng_code_g{gen_idx:02}_{idx:02}"),
        prompt,
        rust_snippet: snippet,
        expected_outputs,
        required_concepts: concepts,
        reference_explanation,
    })
}

/// Scores an English code-analysis rollout strictly against live Pulley execution results +
/// technical concept coverage (ZERO external parent/LLM judge!).
pub(crate) fn score_english_code_puzzle(
    puzzle: &EnglishCodePuzzle,
    answer: &str,
    refused: bool,
) -> (f32, bool) {
    let trimmed = answer.trim();
    let word_count = trimmed.split_whitespace().count();
    if refused || word_count < 8 {
        return (0.0, false);
    }
    let lower = trimmed.to_ascii_lowercase();

    // Check exact Pulley-executed numeric outputs.
    let mut exact_hits = 0usize;
    for exp in &puzzle.expected_outputs {
        if contains_token_number(&lower, exp) {
            exact_hits += 1;
        }
    }
    let exec_frac = exact_hits as f32 / puzzle.expected_outputs.len().max(1) as f32;

    // Check required invariant / edge-case / complexity concept groups.
    let mut concept_hits = 0usize;
    for group in &puzzle.required_concepts {
        if group.iter().any(|kw| lower.contains(kw)) {
            concept_hits += 1;
        }
    }
    let concept_frac = concept_hits as f32 / puzzle.required_concepts.len().max(1) as f32;

    let mut reward = 0.60 * exec_frac + 0.35 * concept_frac;
    if word_count <= 140 {
        reward += 0.05;
    }
    let passed = exact_hits == puzzle.expected_outputs.len()
        && concept_hits * 3 >= puzzle.required_concepts.len() * 2;
    (reward.clamp(0.0, 1.0), passed)
}

pub(crate) fn contains_token_number(haystack: &str, num_str: &str) -> bool {
    let bytes = haystack.as_bytes();
    let needle = num_str.as_bytes();
    if needle.is_empty() || needle.len() > bytes.len() {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(num_str) {
        let pos = start + rel;
        let left_ok = pos == 0
            || (!bytes[pos - 1].is_ascii_digit()
                && (needle[0] == b'-' || bytes[pos - 1] != b'-'));
        let end = pos + needle.len();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_digit();
        if left_ok && right_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}
