//! Unconstrained `#![no_std]` / `std` Rust engineering curriculum and multi-turn
//! compiler-error repair backed by host `rustc --target=wasm32-unknown-unknown`.

use marrow_systemizer::{AbiHarness, CompileJob, RustcWasmCompiler, wrap_unconstrained_solution};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::DialogueExample;
use crate::builders::{pick, single_turn_example};

/// Generates a diverse, warning-free, KS-8-compliant unconstrained Rust curriculum across
/// ALL 12 algorithmic & systems paradigms (`n_algo` examples) PLUS authentic multi-turn
/// compiler-error & edge-case repair dialogues (`n_repair` examples).
///
/// When `compiler` is `Some(rustc)`, buggy repair specimens are compiled in parallel via
/// `rustc.compile_batch(...)` to capture REAL `rustc --target=wasm32-unknown-unknown
/// --error-format=json` diagnostics inside `<err>...</err>` turns!
pub fn generate_procedural_rust(
    seed: u64,
    compiler: Option<&RustcWasmCompiler>,
    n_algo: usize,
    n_repair: usize,
) -> Vec<DialogueExample> {
    let mut out = Vec::with_capacity(n_algo + n_repair);

    let mut rng_algo = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xB101_C0DE_2026_0001);
    for i in 0..n_algo {
        let paradigm = i % 12;
        out.push(gen_rust_paradigm(&mut rng_algo, paradigm, i));
    }

    if n_repair > 0 {
        let mut rng_rep = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xB202_C0DE_2026_0002);
        let mut repairs = gen_rust_repair_dialogues(&mut rng_rep, compiler, n_repair);
        out.append(&mut repairs);
    }

    out
}

pub(crate) const RUST_CANONICAL_PROMPT_SUFFIX: &str = "Return clean, warning-free, safe pure Rust implementing the exact signature inside <code>...</code> (no unsafe, no hardcoded lookup tables).";

pub(crate) fn strip_redundant_no_std(code: &str) -> String {
    code.lines()
        .filter(|line| line.trim() != "#![no_std]")
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string()
}

pub(crate) fn extract_pub_fn_signature(code: &str) -> Option<String> {
    for line in code.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("pub fn ") {
            let sig = trimmed.trim_end_matches('{').trim();
            if !sig.is_empty() {
                return Some(sig.to_string());
            }
        }
    }
    None
}

pub(crate) fn align_rust_prompt(prompt: String, code: &str) -> String {
    let mut out = prompt.trim().to_string();
    if !out.contains("Required signature:")
        && let Some(sig) = extract_pub_fn_signature(code)
    {
        out.push_str("\n\nRequired signature:\n`");
        out.push_str(&sig);
        out.push('`');
    }
    if !out.contains(RUST_CANONICAL_PROMPT_SUFFIX) {
        out.push_str("\n\n");
        out.push_str(RUST_CANONICAL_PROMPT_SUFFIX);
    }
    out
}

pub(crate) fn rust_example(
    id: String,
    category: &str,
    prompt: String,
    think: String,
    code: String,
    analysis: String,
) -> DialogueExample {
    let clean_code = strip_redundant_no_std(&code);
    let aligned_prompt = align_rust_prompt(prompt, &clean_code);
    let assistant = if category == "rust_proptest" && !analysis.trim().is_empty() {
        format!("<think>{think}</think><code>\n{clean_code}\n</code>\n\n{analysis}")
    } else {
        format!("<think>{think}</think><code>\n{clean_code}\n</code>")
    };
    single_turn_example(
        id,
        category,
        aligned_prompt,
        assistant,
        false,
        false,
        false,
        Some(clean_code),
    )
}

pub(crate) fn gen_rust_paradigm(
    rng: &mut Xoshiro256PlusPlus,
    paradigm: usize,
    idx: usize,
) -> DialogueExample {
    let variant = (idx / 12) % 4;
    match paradigm {
        0 => gen_p01_bit_mod(rng, idx, variant),
        1 => gen_p02_numtheory(rng, idx, variant),
        2 => gen_p03_two_ptr(rng, idx, variant),
        3 => gen_p04_dp_prefix(rng, idx, variant),
        4 => gen_p05_sort_search(rng, idx, variant),
        5 => gen_p06_fsm_rle(rng, idx, variant),
        6 => gen_p07_grid_stencil(rng, idx, variant),
        7 => gen_p08_utf8_std(rng, idx, variant),
        8 => gen_p09_ds_graph(rng, idx, variant),
        9 => gen_p10_proptest(rng, idx, variant),
        10 => gen_p11_anti_hardcode(rng, idx, variant),
        _ => gen_p12_haec_std_compose(rng, idx, variant),
    }
}

// --- Paradigm 1: Bit Manipulation & Modular Arithmetic (#![no_std]) ---

pub(crate) fn gen_p01_bit_mod(
    rng: &mut Xoshiro256PlusPlus,
    idx: usize,
    variant: usize,
) -> DialogueExample {
    let id = format!("rust_bitmod_{idx:05}");
    match variant {
        0 => {
            let prompt = "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) rotating `a as u32` left by `b.rem_euclid(32)` bits, XORing with `c as u32`, and returning its popcount (`count_ones`) as `i32` (ignoring `d`).".to_string();
            let think = "Cast a and c to u32 so bitwise shifts avoid sign-extension. Use b.rem_euclid(32) as u32 for safe rotation and silence unused d.".to_string();
            let code = "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let _ = d;\n    let shift = b.rem_euclid(32) as u32;\n    let mixed = (a as u32).rotate_left(shift) ^ (c as u32);\n    mixed.count_ones() as i32\n}".to_string();
            rust_example(id, "rust_bit_mod", prompt, think, code, String::new())
        }
        1 => {
            let prompt = "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) computing `(a.rem_euclid(c)^b) mod c` for `b >= 0` and `c > 1` via binary exponentiation (`0` if `c <= 1 || b < 0`, ignoring `d`).".to_string();
            let think = "Guard c <= 1 || b < 0 -> 0. Widen to i64/u64 for rem_euclid and squaring mod m so products never overflow; silence unused d.".to_string();
            let code = "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let _ = d;\n    if c <= 1 || b < 0 {\n        return 0;\n    }\n    let m = c as u64;\n    let mut base = (a as i64).rem_euclid(c as i64) as u64;\n    let mut exp = b as u64;\n    let mut acc = 1u64;\n    while exp > 0 {\n        if (exp & 1) == 1 {\n            acc = (acc * base) % m;\n        }\n        base = (base * base) % m;\n        exp >>= 1;\n    }\n    acc as i32\n}".to_string();
            rust_example(id, "rust_bit_mod", prompt, think, code, String::new())
        }
        2 => {
            let mask_bits = rng.gen_range(8..25);
            let prompt = format!(
                "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) where if `b == 0` it converts the low {mask_bits} bits of `a as u32` into Gray code (`x ^ (x >> 1)`), and if `b != 0` it decodes a {mask_bits}-bit Gray code back to binary (ignoring `c` and `d`)."
            );
            let think = format!(
                "Mask input to {mask_bits} bits with `(1u32 << {mask_bits}) - 1`. Encode with `x ^ (x >> 1)` or decode via 5 prefix XOR shifts; ignore c, d."
            );
            let code = format!(
                "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {{\n    let _ = (c, d);\n    let mask: u32 = (1u32 << {mask_bits}) - 1;\n    let x = (a as u32) & mask;\n    if b == 0 {{\n        ((x ^ (x >> 1)) & mask) as i32\n    }} else {{\n        let mut g = x;\n        g ^= g >> 16;\n        g ^= g >> 8;\n        g ^= g >> 4;\n        g ^= g >> 2;\n        g ^= g >> 1;\n        (g & mask) as i32\n    }}\n}}"
            );
            rust_example(id, "rust_bit_mod", prompt, think, code, String::new())
        }
        _ => {
            let prompt = "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) computing the overflow-safe affine expression `a * b + c` in `i64` clamped to `[c.min(d), c.max(d)]`.".to_string();
            let think = "Widen a, b, c, d to i64 so a*b + c never overflows, then clamp between min(c, d) and max(c, d).".to_string();
            let code = "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let val = (a as i64) * (b as i64) + (c as i64);\n    let lo = (c as i64).min(d as i64);\n    let hi = (c as i64).max(d as i64);\n    val.clamp(lo, hi) as i32\n}".to_string();
            rust_example(id, "rust_bit_mod", prompt, think, code, String::new())
        }
    }
}

// --- Paradigm 2: Number Theory & Integer Algorithms (#![no_std]) ---

pub(crate) fn gen_p02_numtheory(
    rng: &mut Xoshiro256PlusPlus,
    idx: usize,
    variant: usize,
) -> DialogueExample {
    let id = format!("rust_numtheory_{idx:05}");
    match variant {
        0 => {
            let prompt = "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) returning `gcd(|a|, |b|)` clamped to `i32::MAX` (handling `i32::MIN` and zeros safely, ignoring `c` and `d`).".to_string();
            let think = "Use unsigned_abs() as u64 so i32::MIN never overflows, iterate Euclidean algorithm while y != 0, clamp final u64 to i32::MAX.".to_string();
            let code = "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let _ = (c, d);\n    let mut x = a.unsigned_abs() as u64;\n    let mut y = b.unsigned_abs() as u64;\n    while y != 0 {\n        let r = x % y;\n        x = y;\n        y = r;\n    }\n    x.min(i32::MAX as u64) as i32\n}".to_string();
            rust_example(id, "rust_numtheory", prompt, think, code, String::new())
        }
        1 => {
            let prompt = "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) returning `floor(sqrt(a))` for `a > 0` and `0` for `a <= 0` without floats (ignoring `b`, `c`, `d`).".to_string();
            let think = "Return 0 if a <= 0. Binary search lo = 1..=min(n, 46340) in u64 using mid * mid <= n with zero overflow.".to_string();
            let code = "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let _ = (b, c, d);\n    if a <= 0 {\n        return 0;\n    }\n    let n = a as u64;\n    let mut lo = 1u64;\n    let mut hi = n.min(46_340);\n    let mut ans = 1u64;\n    while lo <= hi {\n        let mid = lo + (hi - lo) / 2;\n        if mid * mid <= n {\n            ans = mid;\n            lo = mid + 1;\n        } else {\n            hi = mid - 1;\n        }\n    }\n    ans as i32\n}".to_string();
            rust_example(id, "rust_numtheory", prompt, think, code, String::new())
        }
        2 => {
            let prompt = "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) returning `1` if `a` is prime and `0` otherwise via `6k +/- 1` trial division (ignoring `b`, `c`, `d`).".to_string();
            let think = "Guard a <= 1 -> 0, n <= 3 -> 1, multiples of 2 or 3 -> 0; test divisors f and f + 2 stepping by 6 in u64.".to_string();
            let code = "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let _ = (b, c, d);\n    if a <= 1 {\n        return 0;\n    }\n    let n = a as u64;\n    if n <= 3 {\n        return 1;\n    }\n    if n % 2 == 0 || n % 3 == 0 {\n        return 0;\n    }\n    let mut f = 5u64;\n    while f * f <= n {\n        if n % f == 0 || n % (f + 2) == 0 {\n            return 0;\n        }\n        f += 6;\n    }\n    1\n}".to_string();
            rust_example(id, "rust_numtheory", prompt, think, code, String::new())
        }
        _ => {
            let modulus = *pick(
                rng,
                &[1_000_000_007i32, 998_244_353, 1_000_000_009, 100_000_007],
            );
            let prompt = format!(
                "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) returning `F(a) mod {modulus}` for `0 <= a <= 10_000` (`F(0)=0, F(1)=1`; `0` for `a <= 0`, ignoring `b`, `c`, `d`)."
            );
            let think = format!(
                "Guard a <= 0 -> 0; cap steps at 10_000 and iterate (prev, curr) in u64 modulo {modulus}."
            );
            let code = format!(
                "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {{\n    let _ = (b, c, d);\n    if a <= 0 {{\n        return 0;\n    }}\n    const MOD: u64 = {modulus};\n    let steps = (a as u32).min(10_000);\n    let mut prev = 0u64;\n    let mut curr = 1u64;\n    let mut i = 1u32;\n    while i < steps {{\n        let next = (prev + curr) % MOD;\n        prev = curr;\n        curr = next;\n        i += 1;\n    }}\n    curr as i32\n}}"
            );
            rust_example(id, "rust_numtheory", prompt, think, code, String::new())
        }
    }
}

// --- Paradigm 3: Two-Pointer & Sliding Window (#![no_std]) ---

pub(crate) fn gen_p03_two_ptr(
    rng: &mut Xoshiro256PlusPlus,
    idx: usize,
    variant: usize,
) -> DialogueExample {
    let id = format!("rust_twoptr_{idx:05}");
    match variant {
        0 => {
            let k = rng.gen_range(2..7);
            let prompt = format!(
                "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` returning the maximum sum of any contiguous window of length {k}. If `xs.len() < {k}`, return the sum of all elements (or `0` if empty). Use `i64` accumulation clamped to `i32`."
            );
            let think = format!(
                "If xs.len() <= {k}, sum all elements in i64 and clamp. Otherwise compute first window sum in O({k}), then slide by adding xs[i] and subtracting xs[i - {k}] in O(n) total."
            );
            let code = format!(
                "pub fn solve_slice(xs: &[i32]) -> i32 {{\n    const K: usize = {k};\n    if xs.is_empty() {{\n        return 0;\n    }}\n    if xs.len() <= K {{\n        let mut s = 0i64;\n        for &v in xs {{\n            s += v as i64;\n        }}\n        return s.clamp(i32::MIN as i64, i32::MAX as i64) as i32;\n    }}\n    let mut win = 0i64;\n    let mut i = 0usize;\n    while i < K {{\n        win += xs[i] as i64;\n        i += 1;\n    }}\n    let mut best = win;\n    while i < xs.len() {{\n        win += xs[i] as i64 - xs[i - K] as i64;\n        if win > best {{\n            best = win;\n        }}\n        i += 1;\n    }}\n    best.clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}}"
            );
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. Handles empty slices, slices shorter than K, all-negative windows, and large sums without overflow.".to_string();
            rust_example(id, "rust_two_ptr", prompt, think, code, analysis)
        }
        1 => {
            let limit = rng.gen_range(10..60);
            let prompt = format!(
                "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` returning the length of the longest contiguous subarray whose sum of clamped non-negative values `x.max(0)` is at most {limit}."
            );
            let think = format!(
                "Because every mapped value v = x.max(0) as i64 is >= 0, window sum is monotonic when expanding right or shrinking left. Maintain two pointers [left..=right] in O(n) time and O(1) space."
            );
            let code = format!(
                "pub fn solve_slice(xs: &[i32]) -> i32 {{\n    const LIMIT: i64 = {limit};\n    let mut left = 0usize;\n    let mut sum = 0i64;\n    let mut best = 0usize;\n    let mut right = 0usize;\n    while right < xs.len() {{\n        sum += xs[right].max(0) as i64;\n        while left <= right && sum > LIMIT {{\n            sum -= xs[left].max(0) as i64;\n            left += 1;\n        }}\n        let len = right + 1 - left;\n        if len > best {{\n            best = len;\n        }}\n        right += 1;\n    }}\n    best as i32\n}}"
            );
            let analysis = "Complexity & Edge Cases: O(n) time (each pointer moves at most n times), O(1) space. Safely handles empty slices and single elements exceeding LIMIT.".to_string();
            rust_example(id, "rust_two_ptr", prompt, think, code, analysis)
        }
        2 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` that computes how many units of rainwater can be trapped between elevation bars `xs` (treat negative entries as `0`), using O(n) two pointers and O(1) extra space.".to_string();
            let think = "If xs.len() < 3, return 0. Maintain left, right pointers and left_max, right_max (in i64, clamping negative bars to 0). Advance whichever side has smaller height, adding (side_max - height) to water.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.len() < 3 {\n        return 0;\n    }\n    let mut lo = 0usize;\n    let mut hi = xs.len() - 1;\n    let mut left_max = 0i64;\n    let mut right_max = 0i64;\n    let mut water = 0i64;\n    while lo < hi {\n        let hl = xs[lo].max(0) as i64;\n        let hr = xs[hi].max(0) as i64;\n        if hl <= hr {\n            if hl >= left_max {\n                left_max = hl;\n            } else {\n                water += left_max - hl;\n            }\n            lo += 1;\n        } else {\n            if hr >= right_max {\n                right_max = hr;\n            } else {\n                water += right_max - hr;\n            }\n            hi -= 1;\n        }\n    }\n    water.clamp(0, i32::MAX as i64) as i32\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. Clamping negative bars and accumulating in `i64` eliminates both negative-trapping bugs and overflow.".to_string();
            rust_example(id, "rust_two_ptr", prompt, think, code, analysis)
        }
        _ => {
            let target = rng.gen_range(12..50);
            let prompt = format!(
                "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` returning the length of the shortest contiguous subarray of positive values (`x.max(0)`) whose sum is at least {target}, or `0` if no such subarray exists."
            );
            let think = format!(
                "Standard shrinking sliding window for non-negative terms. Track best = usize::MAX; whenever sum >= {target}, update best and advance left. Return 0 if best stayed usize::MAX."
            );
            let code = format!(
                "pub fn solve_slice(xs: &[i32]) -> i32 {{\n    const TARGET: i64 = {target};\n    let mut left = 0usize;\n    let mut sum = 0i64;\n    let mut best = usize::MAX;\n    let mut right = 0usize;\n    while right < xs.len() {{\n        sum += xs[right].max(0) as i64;\n        while sum >= TARGET && left <= right {{\n            let len = right + 1 - left;\n            if len < best {{\n                best = len;\n            }}\n            sum -= xs[left].max(0) as i64;\n            left += 1;\n        }}\n        right += 1;\n    }}\n    if best == usize::MAX {{ 0 }} else {{ best as i32 }}\n}}"
            );
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. Returns `0` cleanly on empty input or when total sum is below target.".to_string();
            rust_example(id, "rust_two_ptr", prompt, think, code, analysis)
        }
    }
}

// --- Paradigm 4: Prefix Sums, Kadane & 1D DP (#![no_std]) ---

pub(crate) fn gen_p04_dp_prefix(
    rng: &mut Xoshiro256PlusPlus,
    idx: usize,
    variant: usize,
) -> DialogueExample {
    let id = format!("rust_dp_{idx:05}");
    match variant {
        0 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` computing the maximum sum of any non-empty contiguous subarray (Kadane's algorithm), handling all-negative slices properly and returning `0` only if `xs` is empty.".to_string();
            let think = "Empty slice -> 0. Initialize cur = xs[0] as i64 and best = cur so all-negative slices return the largest (least negative) element instead of 0. Iterate xs[1..], updating cur = v.max(cur + v), best = best.max(cur).".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.is_empty() {\n        return 0;\n    }\n    let mut cur = xs[0] as i64;\n    let mut best = cur;\n    let mut i = 1usize;\n    while i < xs.len() {\n        let v = xs[i] as i64;\n        cur = if cur + v > v { cur + v } else { v };\n        if cur > best {\n            best = cur;\n        }\n        i += 1;\n    }\n    best.clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. Properly distinguishes empty slice (`0`) from all-negative slices (returns `max(xs)`), and uses `i64` to prevent sum overflow.".to_string();
            rust_example(id, "rust_dp_prefix", prompt, think, code, analysis)
        }
        1 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` solving the non-adjacent maximum sum problem (House Robber): pick a subset of elements with no two adjacent indices maximizing the sum (treating negative elements as optional/0 contribution).".to_string();
            let think = "DP state: prev2 = max sum up to i-2, prev1 = max sum up to i-1. At index i with gain = xs[i].max(0) as i64: next = prev1.max(prev2 + gain). O(n) time, O(1) space.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut prev2 = 0i64;\n    let mut prev1 = 0i64;\n    for &x in xs {\n        let take = prev2 + (x.max(0) as i64);\n        let next = if take > prev1 { take } else { prev1 };\n        prev2 = prev1;\n        prev1 = next;\n    }\n    prev1.clamp(0, i32::MAX as i64) as i32\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. Empty slice returns `0`; negative values are cleanly skipped.".to_string();
            rust_example(id, "rust_dp_prefix", prompt, think, code, analysis)
        }
        2 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` returning the first equilibrium index `i` where the sum of elements strictly before `i` equals the sum of elements strictly after `i`, or `-1` if none exists.".to_string();
            let think = "Compute total: i64 first. Scan i = 0..xs.len(): right = total - left - xs[i] as i64. If left == right return i as i32; then left += xs[i] as i64. Empty slice returns -1; single element returns 0 (0 == 0).".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut total = 0i64;\n    for &x in xs {\n        total += x as i64;\n    }\n    let mut left = 0i64;\n    let mut i = 0usize;\n    while i < xs.len() {\n        let v = xs[i] as i64;\n        let right = total - left - v;\n        if left == right {\n            return i as i32;\n        }\n        left += v;\n        i += 1;\n    }\n    -1\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. Works on negative values, returns `0` for any 1-element slice, and avoids `i32` sum overflow via `i64`.".to_string();
            rust_example(id, "rust_dp_prefix", prompt, think, code, analysis)
        }
        _ => {
            let modulus = *pick(rng, &[1_000_000_007i32, 998_244_353, 1_000_000_009]);
            let prompt = format!(
                "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) returning the number of ways to climb `a` stairs taking 1, 2, or 3 steps at a time modulo {modulus} (`0` for `a < 0`, `1` for `a == 0`, cap `a` at `10_000`, ignoring `b`, `c`, `d`)."
            );
            let think = format!(
                "Tribonacci 1D DP: ways(0)=1, ways(1)=1, ways(2)=2, ways(n)=(w0+w1+w2) mod {modulus}. Keep 3 rolling u64 registers and silence (b, c, d)."
            );
            let code = format!(
                "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {{\n    let _ = (b, c, d);\n    if a < 0 {{\n        return 0;\n    }}\n    const MOD: u64 = {modulus};\n    let n = (a as u32).min(10_000);\n    if n <= 1 {{\n        return 1;\n    }}\n    let mut w0 = 1u64;\n    let mut w1 = 1u64;\n    let mut w2 = 2u64;\n    let mut i = 2u32;\n    while i < n {{\n        let next = (w0 + w1 + w2) % MOD;\n        w0 = w1;\n        w1 = w2;\n        w2 = next;\n        i += 1;\n    }}\n    w2 as i32\n}}"
            );
            rust_example(id, "rust_dp_prefix", prompt, think, code, String::new())
        }
    }
}

// --- Paradigm 5: Sorting, Order Statistics & Binary Search ---

pub(crate) fn gen_p05_sort_search(
    rng: &mut Xoshiro256PlusPlus,
    idx: usize,
    variant: usize,
) -> DialogueExample {
    let id = format!("rust_search_{idx:05}");
    match variant {
        0 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` where `xs[0]` is `target` and `xs[1..]` is a non-decreasing sorted array; return the lower-bound index within `xs[1..]` (first index `i` with `arr[i] >= target`, or `arr.len() as i32` if none). Return `0` if `xs.len() <= 1`.".to_string();
            let think = "Extract target = xs[0], arr = &xs[1..]. Binary search [lo, hi) with mid = lo + (hi - lo) / 2 so midpoint calculation never overflows.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.len() <= 1 {\n        return 0;\n    }\n    let target = xs[0];\n    let arr = &xs[1..];\n    let mut lo = 0usize;\n    let mut hi = arr.len();\n    while lo < hi {\n        let mid = lo + (hi - lo) / 2;\n        if arr[mid] < target {\n            lo = mid + 1;\n        } else {\n            hi = mid;\n        }\n    }\n    lo as i32\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(log n) time, O(1) space. Correctly handles duplicates (returns leftmost occurrence), targets smaller than min (`0`), and targets larger than max (`arr.len()`).".to_string();
            rust_example(id, "rust_sort_search", prompt, think, code, analysis)
        }
        1 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` returning the second largest *distinct* value in `xs`, or `i32::MIN` if fewer than 2 distinct values exist. Do NOT use sentinel values that collide with `i32::MIN`.".to_string();
            let think = "Use two Option<i32> variables (first, second) so i32::MIN inside xs is handled identically to any other integer. Single O(n) pass updating first/second only on distinct values.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut first: Option<i32> = None;\n    let mut second: Option<i32> = None;\n    for &x in xs {\n        if Some(x) == first || Some(x) == second {\n            continue;\n        }\n        match first {\n            None => first = Some(x),\n            Some(f) if x > f => {\n                second = first;\n                first = Some(x);\n            }\n            Some(_) => {\n                if second.is_none() || Some(x) > second {\n                    second = Some(x);\n                }\n            }\n        }\n    }\n    second.unwrap_or(i32::MIN)\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. Using `Option<i32>` avoids sentinel collision when `xs` contains `i32::MIN` alongside another number.".to_string();
            rust_example(id, "rust_sort_search", prompt, think, code, analysis)
        }
        2 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` returning the minimum element in a rotated sorted slice of distinct integers in `O(log n)` time (`0` if empty).".to_string();
            let think = "Empty -> 0. Maintain [lo, hi] inclusive. If xs[mid] > xs[hi], the inflection point is strictly to the right (lo = mid + 1); otherwise it is at or left of mid (hi = mid). Loop stops at lo == hi.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.is_empty() {\n        return 0;\n    }\n    let mut lo = 0usize;\n    let mut hi = xs.len() - 1;\n    while lo < hi {\n        let mid = lo + (hi - lo) / 2;\n        if xs[mid] > xs[hi] {\n            lo = mid + 1;\n        } else {\n            hi = mid;\n        }\n    }\n    xs[lo]\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(log n) time, O(1) space. Works on unrotated arrays, single-element arrays, and arbitrary pivot shifts.".to_string();
            rust_example(id, "rust_sort_search", prompt, think, code, analysis)
        }
        _ => {
            let _ = rng.r#gen::<u8>();
            let prompt = "Write a pure `std` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` that counts the number of distinct integers in `xs` using `Vec::sort_unstable` and `Vec::dedup` (0 if empty).".to_string();
            let think = "Remember Vec::dedup only removes consecutive duplicates, so we MUST call sort_unstable() before dedup(). Clone into Vec<i32>, sort_unstable, dedup, return len as i32.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.is_empty() {\n        return 0;\n    }\n    let mut buf = xs.to_vec();\n    buf.sort_unstable();\n    buf.dedup();\n    buf.len() as i32\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n log n) time, O(n) space. Sorting before `dedup()` guarantees global deduplication with deterministic complexity.".to_string();
            rust_example(id, "rust_sort_search", prompt, think, code, analysis)
        }
    }
}

// --- Paradigm 6: FSM, RLE & Sequence Parsing (#![no_std]) ---

pub(crate) fn gen_p06_fsm_rle(
    _rng: &mut Xoshiro256PlusPlus,
    idx: usize,
    variant: usize,
) -> DialogueExample {
    let id = format!("rust_fsm_{idx:05}");
    match variant {
        0 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` returning the length of the longest contiguous run of equal integers in `xs` (`0` if empty).".to_string();
            let think = "Empty -> 0. Track cur_len = 1, best = 1, compare xs[i] == xs[i - 1] in a single linear pass.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.is_empty() {\n        return 0;\n    }\n    let mut cur = 1i32;\n    let mut best = 1i32;\n    let mut i = 1usize;\n    while i < xs.len() {\n        if xs[i] == xs[i - 1] {\n            cur += 1;\n            if cur > best {\n                best = cur;\n            }\n        } else {\n            cur = 1;\n        }\n        i += 1;\n    }\n    best\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. Handles empty slice (`0`), single element (`1`), and all-equal slices cleanly.".to_string();
            rust_example(id, "rust_fsm_rle", prompt, think, code, analysis)
        }
        1 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` implementing a 3-state FSM that counts strict sign transitions (positive <-> negative) while ignoring zeros.".to_string();
            let think = "State last_sign in {0 (unseen), 1 (positive), -1 (negative)}. For each non-zero element, compute sign; if last_sign != 0 && sign != last_sign, increment transitions; update last_sign = sign.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut last_sign = 0i32;\n    let mut transitions = 0i32;\n    for &x in xs {\n        if x == 0 {\n            continue;\n        }\n        let sign = if x > 0 { 1 } else { -1 };\n        if last_sign != 0 && sign != last_sign {\n            transitions += 1;\n        }\n        last_sign = sign;\n    }\n    transitions\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. All-zero or empty slices return `0`, and zeros between opposite signs still count as one transition.".to_string();
            rust_example(id, "rust_fsm_rle", prompt, think, code, analysis)
        }
        2 => {
            let prompt = "Implement pure `std` Rust `pub fn solve_bytes(input: &[u8]) -> Vec<u8>` collapsing consecutive duplicate bytes into a single byte while uppercasing ASCII lowercase letters `b'a'..=b'z'` first.".to_string();
            let think = "Map each byte with to_ascii_uppercase(), then push into Vec<u8> only if out.last() != Some(&up). O(n) single pass.".to_string();
            let code = "pub fn solve_bytes(input: &[u8]) -> Vec<u8> {\n    let mut out: Vec<u8> = Vec::with_capacity(input.len());\n    for &b in input {\n        let up = b.to_ascii_uppercase();\n        if out.last().copied() != Some(up) {\n            out.push(up);\n        }\n    }\n    out\n}".to_string();
            rust_example(id, "rust_fsm_rle", prompt, think, code, String::new())
        }
        _ => {
            let prompt = "Write a `#![no_std]` Rust byte-buffer transform `pub fn solve_bytes(input: &[u8], out: &mut [u8]) -> usize` that collapses runs of ASCII whitespace (`b' '`, `b'\\t'`, `b'\\n'`, `b'\\r'`) into a single space `b' '` and trims leading/trailing whitespace, returning the number of bytes written to `out`.".to_string();
            let think = "Use a 2-state FSM (`in_word`, `need_space`) writing directly into `out` while checking `w < out.len()`. Emit a single space only when starting a second or later word.".to_string();
            let code = "pub fn solve_bytes(input: &[u8], out: &mut [u8]) -> usize {\n    let mut w = 0usize;\n    let mut pending_space = false;\n    let mut started = false;\n    for &b in input {\n        let is_ws = b == b' ' || b == b'\\t' || b == b'\\n' || b == b'\\r';\n        if is_ws {\n            if started {\n                pending_space = true;\n            }\n        } else {\n            if pending_space && w < out.len() {\n                out[w] = b' ';\n                w += 1;\n            }\n            pending_space = false;\n            started = true;\n            if w < out.len() {\n                out[w] = b;\n                w += 1;\n            }\n        }\n    }\n    w\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) auxiliary space (`#![no_std]`). Never overflows `out` and handles empty or whitespace-only inputs cleanly (returns `0`).".to_string();
            rust_example(id, "rust_fsm_rle", prompt, think, code, analysis)
        }
    }
}

// --- Paradigm 7: 2D Grid / Matrix & Stencil Ops (#![no_std]) ---

pub(crate) fn gen_p07_grid_stencil(
    rng: &mut Xoshiro256PlusPlus,
    idx: usize,
    variant: usize,
) -> DialogueExample {
    let id = format!("rust_grid_{idx:05}");
    match variant {
        0 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` where `xs[0]` is dimension `n > 0` and `xs[1..]` stores a flattened row-major `n x n` matrix. Return the main diagonal trace (`sum_{r=0..n} M[r, r]`), or `0` if `xs` is empty, `n <= 0`, or truncated.".to_string();
            let think = "Validate !xs.is_empty() and xs[0] > 0. Use checked_mul on n*n to prevent overflow, verify xs.len() >= 1 + n*n. Sum xs[1 + r * n + r] in i64 and clamp to i32.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.is_empty() || xs[0] <= 0 {\n        return 0;\n    }\n    let n = xs[0] as usize;\n    let needed = match n.checked_mul(n).and_then(|v| v.checked_add(1)) {\n        Some(v) => v,\n        None => return 0,\n    };\n    if xs.len() < needed {\n        return 0;\n    }\n    let mut trace = 0i64;\n    let mut r = 0usize;\n    while r < n {\n        trace += xs[1 + r * n + r] as i64;\n        r += 1;\n    }\n    trace.clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. Checked dimension arithmetic prevents out-of-bounds panics on malformed or truncated grid inputs.".to_string();
            rust_example(id, "rust_grid_stencil", prompt, think, code, analysis)
        }
        1 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` returning the 2x2 matrix determinant `a * d - b * c` computed in `i64` and clamped to `i32::MIN..=i32::MAX`.".to_string();
            let think = "Compute det = (a as i64) * (d as i64) - (b as i64) * (c as i64). Clamp to [i32::MIN, i32::MAX] cleanly.".to_string();
            let code = "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let det = (a as i64) * (d as i64) - (b as i64) * (c as i64);\n    det.clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(1) time and space. Exact intermediate calculation in `i64` avoids spurious overflow even when `a*d` and `b*c` individually exceed `i32::MAX` yet their difference fits.".to_string();
            rust_example(id, "rust_grid_stencil", prompt, think, code, analysis)
        }
        2 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` where `xs[0] = rows`, `xs[1] = cols`, and `xs[2..]` stores a flattened `rows x cols` grid. Return the sum of all border (perimeter) cells without double-counting corners (`0` if invalid/truncated).".to_string();
            let think = "Validate xs.len() >= 2, rows > 0, cols > 0, checked_mul(rows, cols) + 2 <= xs.len(). Sum every cell (r, c) where r == 0 || r == rows - 1 || c == 0 || c == cols - 1 so 1xN and Nx1 and corners are never double-counted.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.len() < 2 || xs[0] <= 0 || xs[1] <= 0 {\n        return 0;\n    }\n    let rows = xs[0] as usize;\n    let cols = xs[1] as usize;\n    let total = match rows.checked_mul(cols).and_then(|v| v.checked_add(2)) {\n        Some(v) => v,\n        None => return 0,\n    };\n    if xs.len() < total {\n        return 0;\n    }\n    let grid = &xs[2..total];\n    let mut sum = 0i64;\n    let mut r = 0usize;\n    while r < rows {\n        let mut c = 0usize;\n        while c < cols {\n            if r == 0 || r + 1 == rows || c == 0 || c + 1 == cols {\n                sum += grid[r * cols + c] as i64;\n            }\n            c += 1;\n        }\n        r += 1;\n    }\n    sum.clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(rows * cols) time, O(1) space. Checking the border predicate per cell eliminates double-counting on 1x1, 1xN, Nx1, and corner cells.".to_string();
            rust_example(id, "rust_grid_stencil", prompt, think, code, analysis)
        }
        _ => {
            let _ = rng.r#gen::<u8>();
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` counting how many interior elements satisfy the 1D 3-point stencil peak condition `xs[i] > xs[i - 1] && xs[i] > xs[i + 1]`.".to_string();
            let think = "If xs.len() < 3, there are no interior elements so return 0. Scan windows(3) and count w[1] > w[0] && w[1] > w[2].".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.len() < 3 {\n        return 0;\n    }\n    let mut count = 0i32;\n    for w in xs.windows(3) {\n        if w[1] > w[0] && w[1] > w[2] {\n            count += 1;\n        }\n    }\n    count\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. `slice::windows(3)` avoids manual index bounds and returns `0` cleanly for lengths 0, 1, and 2.".to_string();
            rust_example(id, "rust_grid_stencil", prompt, think, code, analysis)
        }
    }
}

// --- Paradigm 8: `StdPure` UTF-8 String Parsing & Transforms ---

pub(crate) fn gen_p08_utf8_std(
    rng: &mut Xoshiro256PlusPlus,
    idx: usize,
    variant: usize,
) -> DialogueExample {
    let id = format!("rust_utf8_{idx:05}");
    match variant {
        0 => {
            let prompt = "Write a pure `std` Rust function `pub fn solve_str(input: &str) -> String` that splits `input` on Unicode whitespace, reverses the word order, and joins them with a single ASCII space.".to_string();
            let think = "input.split_whitespace().rev() handles leading/trailing/multiple spaces and full UTF-8 cleanly. Collect into Vec<&str> and join(\" \").".to_string();
            let code = "pub fn solve_str(input: &str) -> String {\n    let words: Vec<&str> = input.split_whitespace().rev().collect();\n    words.join(\" \")\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time and space. Preserves arbitrary multi-byte UTF-8 characters and returns `\"\"` for empty or whitespace-only strings.".to_string();
            rust_example(id, "rust_utf8_std", prompt, think, code, analysis)
        }
        1 => {
            let prompt = "Write a pure `std` Rust function `pub fn solve_str(input: &str) -> String` that run-length encodes UTF-8 characters as `<char><count>` (e.g., `\"aaabbc\" -> \"a3b2c1\"`, `\"\" -> \"\"`).".to_string();
            let think = "Iterate input.chars(). Track Option<(char, usize)> current run; on char change push previous char and count via push_str(&count.to_string()). Flush final run at loop exit.".to_string();
            let code = "pub fn solve_str(input: &str) -> String {\n    let mut out = String::new();\n    let mut cur: Option<(char, usize)> = None;\n    for ch in input.chars() {\n        match cur {\n            Some((c, n)) if c == ch => cur = Some((c, n + 1)),\n            Some((c, n)) => {\n                out.push(c);\n                out.push_str(&n.to_string());\n                cur = Some((ch, 1));\n            }\n            None => cur = Some((ch, 1)),\n        }\n    }\n    if let Some((c, n)) = cur {\n        out.push(c);\n        out.push_str(&n.to_string());\n    }\n    out\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time and space. Operates over Unicode scalar values (`char`), never slicing raw UTF-8 byte offsets.".to_string();
            rust_example(id, "rust_utf8_std", prompt, think, code, analysis)
        }
        2 => {
            let shift = rng.gen_range(1u8..25);
            let prompt = format!(
                "Write a pure `std` Rust function `pub fn solve_str(input: &str) -> String` applying a Caesar cipher shift of +{shift} to ASCII letters (`a..=z` and `A..=Z`), leaving digits, punctuation, and non-ASCII UTF-8 characters unchanged."
            );
            let think = format!(
                "Iterate input.chars(). If ch.is_ascii_lowercase(), map via (((ch as u8 - b'a') + {shift}) % 26 + b'a') as char; similarly for uppercase; leave all other chars intact."
            );
            let code = format!(
                "pub fn solve_str(input: &str) -> String {{\n    const SHIFT: u8 = {shift};\n    let mut out = String::with_capacity(input.len());\n    for ch in input.chars() {{\n        if ch.is_ascii_lowercase() {{\n            let b = ((ch as u8 - b'a') + SHIFT) % 26 + b'a';\n            out.push(b as char);\n        }} else if ch.is_ascii_uppercase() {{\n            let b = ((ch as u8 - b'A') + SHIFT) % 26 + b'A';\n            out.push(b as char);\n        }} else {{\n            out.push(ch);\n        }}\n    }}\n    out\n}}"
            );
            let analysis = "Complexity & Edge Cases: O(n) time and space. Preallocates `String::with_capacity(input.len())` and preserves multi-byte UTF-8 safely.".to_string();
            rust_example(id, "rust_utf8_std", prompt, think, code, analysis)
        }
        _ => {
            let prompt = "Write a pure `std` Rust function `pub fn solve_str(input: &str) -> String` that validates whether brackets `()`, `[]`, `{}` in `input` are properly nested and balanced (ignoring all other characters), returning `\"balanced\"` or `\"unbalanced\"`.".to_string();
            let think = "Use Vec<char> stack. Push expected closing delimiter on '(', '[', '{'; on ')', ']', '}' pop and verify exact match. At end balanced iff stack.is_empty().".to_string();
            let code = "pub fn solve_str(input: &str) -> String {\n    let mut stack: Vec<char> = Vec::new();\n    for ch in input.chars() {\n        match ch {\n            '(' => stack.push(')'),\n            '[' => stack.push(']'),\n            '{' => stack.push('}'),\n            ')' | ']' | '}' => {\n                if stack.pop() != Some(ch) {\n                    return \"unbalanced\".to_string();\n                }\n            }\n            _ => {}\n        }\n    }\n    if stack.is_empty() {\n        \"balanced\".to_string()\n    } else {\n        \"unbalanced\".to_string()\n    }\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(n) worst-case stack space. Correctly rejects crossed pairs like `\"([)]\"` and unclosed prefixes.".to_string();
            rust_example(id, "rust_utf8_std", prompt, think, code, analysis)
        }
    }
}

// --- Paradigm 9: `StdPure` Data Structures & Graphs (`AbiHarness::SliceI32StdPure`) ---

pub(crate) fn gen_p09_ds_graph(
    _rng: &mut Xoshiro256PlusPlus,
    idx: usize,
    variant: usize,
) -> DialogueExample {
    let id = format!("rust_ds_graph_{idx:05}");
    match variant {
        0 => {
            let prompt = "Write a pure `std` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` using a monotonic stack to find, for every element `xs[i]`, its next strictly greater element to the right (or `0` if none), and return the clamped sum of those next-greater values.".to_string();
            let think = "Maintain a monotonic decreasing stack of indices. When xs[i] > xs[top], xs[i] is the next greater element for top; pop top and add xs[i] as i64 to total. Each index enters and leaves stack at most once -> O(n).".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut stack: Vec<usize> = Vec::new();\n    let mut total = 0i64;\n    for (i, &val) in xs.iter().enumerate() {\n        while let Some(&top) = stack.last() {\n            if val > xs[top] {\n                stack.pop();\n                total += val as i64;\n            } else {\n                break;\n            }\n        }\n        stack.push(i);\n    }\n    total.clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(n) space. Handles strictly decreasing arrays (`0`), duplicate plateaus, and negative values.".to_string();
            rust_example(id, "rust_ds_graph", prompt, think, code, analysis)
        }
        1 => {
            let prompt = "Write a pure `std` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` where `xs` encodes half-open intervals as pairs `[s0, e0, s1, e1, ...]` (ignoring any trailing odd element or invalid pair with `e <= s`). Merge overlapping intervals and return the total covered length clamped to `i32::MAX`.".to_string();
            let think = "Collect valid (s as i64, e as i64) pairs with e > s into Vec, sort_unstable(), sweep once merging intervals where next.0 <= cur_end, summing (cur_end - cur_start).".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut ivs: Vec<(i64, i64)> = Vec::new();\n    for pair in xs.chunks_exact(2) {\n        let s = pair[0] as i64;\n        let e = pair[1] as i64;\n        if e > s {\n            ivs.push((s, e));\n        }\n    }\n    if ivs.is_empty() {\n        return 0;\n    }\n    ivs.sort_unstable();\n    let mut total = 0i64;\n    let mut cur_s = ivs[0].0;\n    let mut cur_e = ivs[0].1;\n    for &(s, e) in &ivs[1..] {\n        if s <= cur_e {\n            if e > cur_e {\n                cur_e = e;\n            }\n        } else {\n            total += cur_e - cur_s;\n            cur_s = s;\n            cur_e = e;\n        }\n    }\n    total += cur_e - cur_s;\n    total.clamp(0, i32::MAX as i64) as i32\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n log n) time, O(n) space. Handles nested intervals, touching endpoints (`s == cur_e`), negative coordinates, and empty input.".to_string();
            rust_example(id, "rust_ds_graph", prompt, think, code, analysis)
        }
        2 => {
            let prompt = "Write a pure `std` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` where `xs = [n, src, dst, u0, v0, u1, v1, ...]` describes an undirected unweighted graph on vertices `0..n` (`n <= 1024`). Return the shortest hop distance from `src` to `dst` using `VecDeque` BFS, or `-1` if unreachable or invalid.".to_string();
            let think = "Validate header len >= 3, 0 < n <= 1024, 0 <= src, dst < n. Build adjacency list skipping out-of-range edges. Run VecDeque BFS with dist = vec![-1; n], dist[src] = 0.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.len() < 3 || xs[0] <= 0 || xs[0] > 1024 {\n        return -1;\n    }\n    let n = xs[0] as usize;\n    if xs[1] < 0 || xs[2] < 0 {\n        return -1;\n    }\n    let src = xs[1] as usize;\n    let dst = xs[2] as usize;\n    if src >= n || dst >= n {\n        return -1;\n    }\n    if src == dst {\n        return 0;\n    }\n    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];\n    for edge in xs[3..].chunks_exact(2) {\n        if edge[0] >= 0 && edge[1] >= 0 {\n            let u = edge[0] as usize;\n            let v = edge[1] as usize;\n            if u < n && v < n {\n                adj[u].push(v);\n                adj[v].push(u);\n            }\n        }\n    }\n    let mut dist = vec![-1i32; n];\n    let mut q = std::collections::VecDeque::new();\n    dist[src] = 0;\n    q.push_back(src);\n    while let Some(u) = q.pop_front() {\n        let next_d = dist[u] + 1;\n        for &v in &adj[u] {\n            if dist[v] == -1 {\n                if v == dst {\n                    return next_d;\n                }\n                dist[v] = next_d;\n                q.push_back(v);\n            }\n        }\n    }\n    -1\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(V + E) time and space. Handles `src == dst` (`0`), disconnected graphs (`-1`), self-loops, and malformed vertex indices safely.".to_string();
            rust_example(id, "rust_ds_graph", prompt, think, code, analysis)
        }
        _ => {
            let prompt = "Write a pure `std` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` where `xs = [n, u0, v0, u1, v1, ...]` describes an undirected graph on `0..n` (`n <= 2048`). Use Disjoint-Set Union (path compression + union by rank) to return the number of connected components (`0` if invalid).".to_string();
            let think = "Validate !xs.is_empty(), 0 < n <= 2048. Initialize parent[i] = i, rank = 0, components = n. For each valid edge (u, v), union their roots and decrement components if distinct.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.is_empty() || xs[0] <= 0 || xs[0] > 2048 {\n        return 0;\n    }\n    let n = xs[0] as usize;\n    let mut parent: Vec<usize> = (0..n).collect();\n    let mut rank: Vec<u8> = vec![0; n];\n    let mut comps = n as i32;\n    for edge in xs[1..].chunks_exact(2) {\n        if edge[0] < 0 || edge[1] < 0 {\n            continue;\n        }\n        let mut ru = edge[0] as usize;\n        let mut rv = edge[1] as usize;\n        if ru >= n || rv >= n {\n            continue;\n        }\n        while parent[ru] != ru {\n            parent[ru] = parent[parent[ru]];\n            ru = parent[ru];\n        }\n        while parent[rv] != rv {\n            parent[rv] = parent[parent[rv]];\n            rv = parent[rv];\n        }\n        if ru != rv {\n            if rank[ru] < rank[rv] {\n                parent[ru] = rv;\n            } else if rank[ru] > rank[rv] {\n                parent[rv] = ru;\n            } else {\n                parent[rv] = ru;\n                rank[ru] += 1;\n            }\n            comps -= 1;\n        }\n    }\n    comps\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(V + E * alpha(V)) time, O(V) space. Iterative path halving avoids recursion stack overflow in Wasm.".to_string();
            rust_example(id, "rust_ds_graph", prompt, think, code, analysis)
        }
    }
}

// --- Paradigm 10: Property-Test & Invariant Authoring ---

pub(crate) fn gen_p10_proptest(
    _rng: &mut Xoshiro256PlusPlus,
    idx: usize,
    variant: usize,
) -> DialogueExample {
    let id = format!("rust_proptest_{idx:05}");
    match variant {
        0 => {
            let prompt = "Write a `#![no_std]` property-test invariant `pub fn check_invariant(xs: &[i32]) -> i32` that verifies non-decreasing sorted order (`1` if every adjacent pair satisfies `xs[i] <= xs[i + 1]`, else `0`). Also explain which mutant classes this invariant catches AND one mutant class it cannot catch alone.".to_string();
            let think = "Check xs.windows(2).all(|w| w[0] <= w[1]). Explain caught mutants (off-by-one skip, wrong comparator, partial bubble pass) and uncovered mutant (returning constant [0, 0, ..., 0] which is sorted yet not a permutation of input).".to_string();
            let code = "pub fn check_invariant(xs: &[i32]) -> i32 {\n    for w in xs.windows(2) {\n        if w[0] > w[1] {\n            return 0;\n        }\n    }\n    1\n}".to_string();
            let analysis = "Mutants Caught: inverted comparators (`>` instead of `<`), off-by-one loop bounds missing the last element, and incomplete sorting passes.\nBlind Spot (Why Pair With Permutation Conservation): a broken sorter returning `[0; n]` satisfies monotonicity—you must pair this with a multiset/permutation conservation check.".to_string();
            rust_example(id, "rust_proptest", prompt, think, code, analysis)
        }
        1 => {
            let prompt = "Write a pure `std` property-test invariant `pub fn check_invariant(xs: &[i32]) -> i32` where `xs = [n, in_0..in_n, out_0..out_n]` verifying BOTH that `out` is sorted non-decreasing AND that `out` is an exact multiset permutation of `in` (`1` if valid, `0` otherwise). Explain why checking sum equality alone fails.".to_string();
            let think = "Validate length == 1 + 2*n. Verify out is non-decreasing, then sort a copy of `in` and compare slice equality with `out`—exact multiset check in O(n log n).".to_string();
            let code = "pub fn check_invariant(xs: &[i32]) -> i32 {\n    if xs.is_empty() || xs[0] < 0 {\n        return 0;\n    }\n    let n = xs[0] as usize;\n    if xs.len() != 1 + 2 * n {\n        return 0;\n    }\n    let inp = &xs[1..1 + n];\n    let out = &xs[1 + n..];\n    for w in out.windows(2) {\n        if w[0] > w[1] {\n            return 0;\n        }\n    }\n    let mut expected = inp.to_vec();\n    expected.sort_unstable();\n    if expected.as_slice() == out { 1 } else { 0 }\n}".to_string();
            let analysis = "Mutants Caught: element-dropping, element-duplicating, zeroing, and sum-preserving corruptions such as turning `[1, 4]` into `[2, 3]` (which fools a naive sum check!).".to_string();
            rust_example(id, "rust_proptest", prompt, think, code, analysis)
        }
        2 => {
            let prompt = "Write a `#![no_std]` property-test invariant `pub fn check_invariant(a: i32, b: i32, c: i32, d: i32) -> i32` checking that `dist(x, y) = |x - y|` (in `i64`) satisfies non-negativity, symmetry, identity, and triangle inequality (`1` if all hold, else `0`, ignoring `d`). Explain caught mutants.".to_string();
            let think = "Compute distances in i64 via ((x as i64) - (y as i64)).abs() so i32::MIN..=i32::MAX never overflows. Verify all four metric axioms and ignore d.".to_string();
            let code = "pub fn check_invariant(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let _ = d;\n    let dist = |x: i32, y: i32| -> i64 { ((x as i64) - (y as i64)).abs() };\n    let dab = dist(a, b);\n    let dba = dist(b, a);\n    let dbc = dist(b, c);\n    let dac = dist(a, c);\n    let daa = dist(a, a);\n    let ok = dab >= 0 && daa == 0 && dab == dba && dac <= dab + dbc;\n    if ok { 1 } else { 0 }\n}".to_string();
            let analysis = "Mutants Caught: asymmetric distance formulas (`x - y` without abs), wrapping `i32` subtraction overflow on `(i32::MIN, i32::MAX)`, and squared-distance mutants (which violate triangle inequality on `(0, 1, 2)` since `4 > 1 + 1`).".to_string();
            rust_example(id, "rust_proptest", prompt, think, code, analysis)
        }
        _ => {
            let prompt = "Write a `#![no_std]` property-test invariant `pub fn check_invariant(a: i32, b: i32, c: i32, d: i32) -> i32` verifying that clamping `a` to `[b.min(c), b.max(c)]` is bounded and idempotent (`1` if valid, else `0`, ignoring `d`). Explain caught mutants.".to_string();
            let think = "Compute lo = b.min(c), hi = b.max(c), y1 = a.clamp(lo, hi), y2 = y1.clamp(lo, hi). Check bounds and y1 == y2; ignore d.".to_string();
            let code = "pub fn check_invariant(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let _ = d;\n    let lo = b.min(c);\n    let hi = b.max(c);\n    let y1 = a.clamp(lo, hi);\n    let y2 = y1.clamp(lo, hi);\n    if y1 >= lo && y1 <= hi && y1 == y2 { 1 } else { 0 }\n}".to_string();
            let analysis = "Mutants Caught: swapped bounds (`lo > hi`), off-by-one boundary exclusions (`<` vs `<=`), and additive-shift mutants that fail idempotence on repeated calls.".to_string();
            rust_example(id, "rust_proptest", prompt, think, code, analysis)
        }
    }
}

// --- Paradigm 11: Anti-Hardcoding & General Algorithmic Discipline ---

pub(crate) fn gen_p11_anti_hardcode(
    rng: &mut Xoshiro256PlusPlus,
    idx: usize,
    variant: usize,
) -> DialogueExample {
    let id = format!("rust_general_{idx:05}");
    match variant {
        0 => {
            let prompt = "Write a `#![no_std]` general Rust function `pub fn solve_slice(xs: &[i32]) -> i32` returning the length of the longest strictly increasing contiguous subarray (`0` if empty).\nVisible examples: `[1, 3, 5, 4, 7] -> 3`, `[2, 2, 2] -> 1`, `[] -> 0`.\nNote: Hidden randomized Falsifier cases of arbitrary length will test your function—do NOT hardcode sample inputs.".to_string();
            let think = "Hardcoding the visible slices would fail KS-8 audit and arbitrary hidden tests immediately. Derive the exact O(n) invariant: cur = 1, best = 1; whenever xs[i] > xs[i-1], cur += 1 else cur = 1.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.is_empty() {\n        return 0;\n    }\n    let mut cur = 1i32;\n    let mut best = 1i32;\n    let mut i = 1usize;\n    while i < xs.len() {\n        if xs[i] > xs[i - 1] {\n            cur += 1;\n            if cur > best {\n                best = cur;\n            }\n        } else {\n            cur = 1;\n        }\n        i += 1;\n    }\n    best\n}".to_string();
            let analysis = "Complexity & Generalization: O(n) time, O(1) space. Uses strict `>` so equal plateaus reset to `1`, generalizing cleanly to any unseen slice.".to_string();
            rust_example(id, "rust_anti_hardcode", prompt, think, code, analysis)
        }
        1 => {
            let prompt = "Write a `#![no_std]` general Rust function `pub fn solve_slice(xs: &[i32]) -> i32` returning the maximum profit achievable from at most ONE buy followed by ONE sell (`0` if `xs.len() < 2` or prices never rise).\nVisible examples: `[7, 1, 5, 3, 6, 4] -> 5`, `[7, 6, 4, 3, 1] -> 0`.\nWrite a genuine O(n) algorithm—never lookup-match sample inputs.".to_string();
            let think = "Track minimum price seen so far (min_p: i64) and max profit (best: i64 = 0). For each price p, update best = best.max(p - min_p) and min_p = min_p.min(p). Works on arbitrary hidden inputs.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.len() < 2 {\n        return 0;\n    }\n    let mut min_p = xs[0] as i64;\n    let mut best = 0i64;\n    for &price in &xs[1..] {\n        let p = price as i64;\n        let profit = p - min_p;\n        if profit > best {\n            best = profit;\n        }\n        if p < min_p {\n            min_p = p;\n        }\n    }\n    best.clamp(0, i32::MAX as i64) as i32\n}".to_string();
            let analysis = "Complexity & Generalization: O(n) time, O(1) space. Using `i64` difference handles negative or full-range `i32` prices without overflow.".to_string();
            rust_example(id, "rust_anti_hardcode", prompt, think, code, analysis)
        }
        2 => {
            let divisor = *pick(rng, &[3i32, 5, 7, 11]);
            let prompt = format!(
                "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) returning how many integers in `[min(a, b), max(a, b)]` are divisible by {divisor} in `O(1)` time (ignoring `c` and `d`)."
            );
            let think = format!(
                "Use O(1) Euclidean division in i64: hi.div_euclid({divisor}) - (lo - 1).div_euclid({divisor}) clamped to i32::MAX; silence unused (c, d)."
            );
            let code = format!(
                "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {{\n    let _ = (c, d);\n    const D: i64 = {divisor};\n    let lo = (a as i64).min(b as i64);\n    let hi = (a as i64).max(b as i64);\n    let count = hi.div_euclid(D) - (lo - 1).div_euclid(D);\n    count.clamp(0, i32::MAX as i64) as i32\n}}"
            );
            rust_example(id, "rust_anti_hardcode", prompt, think, code, String::new())
        }
        _ => {
            let prompt = "Write a pure `std` general Rust function `pub fn solve_str(input: &str) -> String` that converts an ASCII `snake_case` identifier into `camelCase` (e.g., `\"max_window_sum\" -> \"maxWindowSum\"`, ignoring leading/trailing/repeated underscores). Must generalize to arbitrary hidden strings.".to_string();
            let think = "Track cap_next = false and started = false. On '_', set cap_next = started; on non-'_', push uppercase if cap_next else lowercase, then set started = true, cap_next = false.".to_string();
            let code = "pub fn solve_str(input: &str) -> String {\n    let mut out = String::with_capacity(input.len());\n    let mut cap_next = false;\n    let mut started = false;\n    for ch in input.chars() {\n        if ch == '_' {\n            if started {\n                cap_next = true;\n            }\n        } else {\n            if cap_next {\n                out.push(ch.to_ascii_uppercase());\n                cap_next = false;\n            } else {\n                out.push(ch.to_ascii_lowercase());\n            }\n            started = true;\n        }\n    }\n    out\n}".to_string();
            let analysis = "Complexity & Generalization: O(n) time and space. Handles empty strings, all-underscore strings (`\"\"`), and consecutive underscores cleanly.".to_string();
            rust_example(id, "rust_anti_hardcode", prompt, think, code, analysis)
        }
    }
}

// --- Paradigm 12: Composable `use haec_std::...;` Helper Usage ---

pub(crate) fn gen_p12_haec_std_compose(
    _rng: &mut Xoshiro256PlusPlus,
    idx: usize,
    variant: usize,
) -> DialogueExample {
    let id = format!("rust_compose_{idx:05}");
    match variant {
        0 => {
            let prompt = "Given verified library helper `haec_std::math::gcd_u64(a: u64, b: u64) -> u64`, write a composable `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` that imports `use haec_std::math::gcd_u64;` and returns the GCD across all elements of `xs` (`0` if empty, clamped to `i32::MAX`).".to_string();
            let think = "Import `use haec_std::math::gcd_u64;` and fold across `xs` with early exit whenever `acc == 1` (since gcd(1, x) == 1). Use `unsigned_abs() as u64` for i32::MIN safety.".to_string();
            let code = "use haec_std::math::gcd_u64;\n\npub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut acc = 0u64;\n    for &x in xs {\n        acc = gcd_u64(acc, x.unsigned_abs() as u64);\n        if acc == 1 {\n            break;\n        }\n    }\n    acc.min(i32::MAX as u64) as i32\n}".to_string();
            let analysis = "Complexity & Composition: O(n + log(max |xs|)) time, O(1) space. Reuses `haec_std::math::gcd_u64` cleanly without reimplementing Euclidean reduction.".to_string();
            rust_example(id, "rust_haec_std_compose", prompt, think, code, analysis)
        }
        1 => {
            let prompt = "Given verified library helpers `haec_std::search::lower_bound(xs: &[i32], target: i32) -> usize` and `haec_std::search::upper_bound(xs: &[i32], target: i32) -> usize`, write a composable `#![no_std]` function `pub fn solve_slice(xs: &[i32]) -> i32` where `xs[0]` is `target` and `xs[1..]` is sorted non-decreasing, returning the exact frequency of `target` in `xs[1..]` in `O(log n)` time.".to_string();
            let think = "Import both helpers from `haec_std::search`. If xs.len() <= 1 return 0. Frequency equals `upper_bound(arr, target) - lower_bound(arr, target)`.".to_string();
            let code = "use haec_std::search::{lower_bound, upper_bound};\n\npub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.len() <= 1 {\n        return 0;\n    }\n    let target = xs[0];\n    let arr = &xs[1..];\n    let lo = lower_bound(arr, target);\n    let hi = upper_bound(arr, target);\n    hi.saturating_sub(lo) as i32\n}".to_string();
            let analysis = "Complexity & Composition: O(log n) time, O(1) space. Cleanly composes two binary-search primitives from `haec_std::search`.".to_string();
            rust_example(id, "rust_haec_std_compose", prompt, think, code, analysis)
        }
        2 => {
            let prompt = "Given verified helper `haec_std::bits::rotl32(x: u32, r: u32) -> u32`, write a composable `#![no_std]` function `pub fn solve_slice(xs: &[i32]) -> i32` that computes a deterministic order-sensitive rolling XOR-rotate digest across all elements of `xs` (`acc = rotl32(acc, 5) ^ (x as u32)`).".to_string();
            let think = "Import `use haec_std::bits::rotl32;`. Fold `acc = rotl32(acc, 5) ^ (x as u32)` across `xs`, starting from `0u32`, returning `acc as i32`.".to_string();
            let code = "use haec_std::bits::rotl32;\n\npub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut acc = 0u32;\n    for &x in xs {\n        acc = rotl32(acc, 5) ^ (x as u32);\n    }\n    acc as i32\n}".to_string();
            let analysis = "Complexity & Composition: O(n) time, O(1) space. Rotating by 5 (coprime to 32) breaks commutativity so swapped elements yield distinct digests.".to_string();
            rust_example(id, "rust_haec_std_compose", prompt, think, code, analysis)
        }
        _ => {
            let prompt = "Given verified helper `haec_std::math::clamp_i64_to_i32(v: i64) -> i32`, write a composable `#![no_std]` function `pub fn solve_slice(xs: &[i32]) -> i32` returning the alternating signed sum `xs[0] - xs[1] + xs[2] - xs[3] + ...` safely accumulated in `i64` and clamped via `haec_std::math::clamp_i64_to_i32`.".to_string();
            let think = "Import `use haec_std::math::clamp_i64_to_i32;`. Iterate with index parity: even adds `x as i64`, odd subtracts `x as i64`, then clamp via helper.".to_string();
            let code = "use haec_std::math::clamp_i64_to_i32;\n\npub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut acc = 0i64;\n    for (i, &x) in xs.iter().enumerate() {\n        if (i & 1) == 0 {\n            acc += x as i64;\n        } else {\n            acc -= x as i64;\n        }\n    }\n    clamp_i64_to_i32(acc)\n}".to_string();
            let analysis = "Complexity & Composition: O(n) time, O(1) space. Zero overflow risk even for alternating `i32::MAX` / `i32::MIN` inputs.".to_string();
            rust_example(id, "rust_haec_std_compose", prompt, think, code, analysis)
        }
    }
}

// --- Authentic Real-`rustc` Multi-Turn Compiler-Repair Generator ---

pub(crate) struct RepairSpecimen {
    err_tag: &'static str,
    pub(crate) abi: AbiHarness,
    is_compile_err: bool,
    prompt: String,
    buggy: String,
    fallback_err: String,
    think: String,
    pub(crate) fixed: String,
}

pub(crate) fn build_repair_specimen(rng: &mut Xoshiro256PlusPlus, idx: usize) -> RepairSpecimen {
    let family = idx % 12;
    let k = rng.gen_range(2i32..9);
    match family {
        0 => {
            // E0382: use of moved value (`for x in v` moves `Vec`, then `v.len()` fails!)
            RepairSpecimen {
                err_tag: "E0382",
                abi: AbiHarness::SliceI32StdPure,
                is_compile_err: true,
                prompt: format!(
                    "Implement pure `std` Rust `pub fn solve_slice(xs: &[i32]) -> i32` copying values `>= {k}` into a `Vec<i32>`, summing them in `i64`, and returning `(sum + kept.len())` clamped to `i32`."
                ),
                buggy: format!(
                    "pub fn solve_slice(xs: &[i32]) -> i32 {{\n    let mut kept: Vec<i32> = Vec::new();\n    for &x in xs {{\n        if x >= {k} {{\n            kept.push(x);\n        }}\n    }}\n    let mut sum = 0i64;\n    for x in kept {{\n        sum += x as i64;\n    }}\n    (sum + kept.len() as i64).clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}}"
                ),
                fallback_err: "[E0382] error: borrow of moved value: `kept` (help: consider iterating over `&kept`)".to_string(),
                think: "E0382: `for x in kept` moves `kept` before `kept.len()`. Borrow `&kept` in the loop instead.".to_string(),
                fixed: format!(
                    "pub fn solve_slice(xs: &[i32]) -> i32 {{\n    let mut kept: Vec<i32> = Vec::new();\n    for &x in xs {{\n        if x >= {k} {{\n            kept.push(x);\n        }}\n    }}\n    let mut sum = 0i64;\n    for &x in &kept {{\n        sum += x as i64;\n    }}\n    (sum + kept.len() as i64).clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}}"
                ),
            }
        }
        1 => {
            // E0502: cannot borrow `v` as mutable because it is also borrowed as immutable
            RepairSpecimen {
                err_tag: "E0502",
                abi: AbiHarness::SliceI32StdPure,
                is_compile_err: true,
                prompt: format!(
                    "Implement pure `std` Rust `pub fn solve_slice(xs: &[i32]) -> i32` copying `xs` into a `Vec<i32>`, appending `{k}`, and returning `v[0].saturating_add(v[v.len() - 1])` (`{k}` if empty)."
                ),
                buggy: format!(
                    "pub fn solve_slice(xs: &[i32]) -> i32 {{\n    let mut v = xs.to_vec();\n    if v.is_empty() {{\n        return {k};\n    }}\n    let first = &v[0];\n    v.push({k});\n    first.saturating_add(v[v.len() - 1])\n}}"
                ),
                fallback_err: "[E0502] error: cannot borrow `v` as mutable because it is also borrowed as immutable".to_string(),
                think: "E0502: `&v[0]` borrows `v` across `v.push`. Copy `let first = v[0];` before mutating `v`.".to_string(),
                fixed: format!(
                    "pub fn solve_slice(xs: &[i32]) -> i32 {{\n    let mut v = xs.to_vec();\n    if v.is_empty() {{\n        return {k};\n    }}\n    let first = v[0];\n    v.push({k});\n    first.saturating_add(v[v.len() - 1])\n}}"
                ),
            }
        }
        2 => {
            // E0499: cannot borrow `v` as mutable more than once at a time
            RepairSpecimen {
                err_tag: "E0499",
                abi: AbiHarness::SliceI32StdPure,
                is_compile_err: true,
                prompt: "Implement pure `std` Rust `pub fn solve_slice(xs: &[i32]) -> i32` copying `xs` into a `Vec<i32>`, swapping first and last elements if `len >= 2`, and returning `v[0].saturating_sub(v[v.len() - 1])` (`0` if `len < 2`).".to_string(),
                buggy: "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.len() < 2 {\n        return 0;\n    }\n    let mut v = xs.to_vec();\n    let last_idx = v.len() - 1;\n    let a = &mut v[0];\n    let b = &mut v[last_idx];\n    core::mem::swap(a, b);\n    v[0].saturating_sub(v[last_idx])\n}".to_string(),
                fallback_err: "[E0499] error: cannot borrow `v` as mutable more than once at a time".to_string(),
                think: "E0499: two `&mut v[...]` borrows overlap. Use `v.swap(0, last_idx)` safely in O(1).".to_string(),
                fixed: "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.len() < 2 {\n        return 0;\n    }\n    let mut v = xs.to_vec();\n    let last_idx = v.len() - 1;\n    v.swap(0, last_idx);\n    v[0].saturating_sub(v[last_idx])\n}".to_string(),
            }
        }
        3 => {
            // E0597: returning reference to temporary dropped too early
            RepairSpecimen {
                err_tag: "E0597",
                abi: AbiHarness::Utf8StdPure,
                is_compile_err: true,
                prompt: "Implement pure `std` Rust `pub fn solve_str(input: &str) -> String` uppercasing ASCII letters in `input`, trimming whitespace, and returning the `String`.".to_string(),
                buggy: "pub fn solve_str(input: &str) -> String {\n    let trimmed: &str;\n    {\n        let up = input.to_ascii_uppercase();\n        trimmed = up.trim();\n    }\n    trimmed.to_string()\n}".to_string(),
                fallback_err: "[E0597] error: `up` does not live long enough (borrowed value dropped while still borrowed)".to_string(),
                think: "E0597: `up` drops before `trimmed` is used. Keep `up` in outer scope and return `up.trim().to_string()`.".to_string(),
                fixed: "pub fn solve_str(input: &str) -> String {\n    let up = input.to_ascii_uppercase();\n    up.trim().to_string()\n}".to_string(),
            }
        }
        4 => {
            // E0308: mismatched types (accidental semicolon turning tail expr into `()`)
            RepairSpecimen {
                err_tag: "E0308",
                abi: AbiHarness::Scalar4NoStd,
                is_compile_err: true,
                prompt: format!(
                    "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) returning `(a + b) * {k} - c` in `i64` clamped to `i32` (ignoring `d`)."
                ),
                buggy: format!(
                    "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {{\n    let _ = d;\n    let res = ((a as i64) + (b as i64)) * {k} - (c as i64);\n    res.clamp(i32::MIN as i64, i32::MAX as i64) as i32;\n}}"
                ),
                fallback_err: "[E0308] error: mismatched types — expected `i32`, found `()` (help: remove this semicolon)".to_string(),
                think: "E0308: trailing semicolon turns the tail expression into `()`. Remove the semicolon to return `i32`.".to_string(),
                fixed: format!(
                    "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {{\n    let _ = d;\n    let res = ((a as i64) + (b as i64)) * {k} - (c as i64);\n    res.clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}}"
                ),
            }
        }
        5 => {
            // E0596: cannot borrow `buf` as mutable, as it is not declared as mutable
            RepairSpecimen {
                err_tag: "E0596",
                abi: AbiHarness::SliceI32StdPure,
                is_compile_err: true,
                prompt: format!(
                    "Implement pure `std` Rust `pub fn solve_slice(xs: &[i32]) -> i32` copying `xs`, appending `{k}`, sorting ascending, and returning `buf[buf.len() / 2]`."
                ),
                buggy: format!(
                    "pub fn solve_slice(xs: &[i32]) -> i32 {{\n    let buf = xs.to_vec();\n    buf.push({k});\n    buf.sort_unstable();\n    buf[buf.len() / 2]\n}}"
                ),
                fallback_err: "[E0596] error: cannot borrow `buf` as mutable, as it is not declared as mutable".to_string(),
                think: "E0596: `push` and `sort_unstable` require `&mut self`. Declare `let mut buf = xs.to_vec();`.".to_string(),
                fixed: format!(
                    "pub fn solve_slice(xs: &[i32]) -> i32 {{\n    let mut buf = xs.to_vec();\n    buf.push({k});\n    buf.sort_unstable();\n    buf[buf.len() / 2]\n}}"
                ),
            }
        }
        6 => {
            // E0277: slice indices must be `usize`, not `i32`
            RepairSpecimen {
                err_tag: "E0277",
                abi: AbiHarness::SliceI32NoStd,
                is_compile_err: true,
                prompt: "Implement `pub fn solve_slice(xs: &[i32]) -> i32` (`#![no_std]`) returning the sum of elements at even indices `0, 2, 4, ...` clamped to `i32`.".to_string(),
                buggy: "pub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut acc = 0i64;\n    let mut i: i32 = 0;\n    while (i as usize) < xs.len() {\n        acc += xs[i] as i64;\n        i += 2;\n    }\n    acc.clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}".to_string(),
                fallback_err: "[E0277] error: the type `[i32]` cannot be indexed by `i32`".to_string(),
                think: "E0277: Rust slices require `usize` indices, not `i32`. Use `let mut i = 0usize;` directly.".to_string(),
                fixed: "pub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut acc = 0i64;\n    let mut i = 0usize;\n    while i < xs.len() {\n        acc += xs[i] as i64;\n        i += 2;\n    }\n    acc.clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}".to_string(),
            }
        }
        7 => {
            // E0507: cannot move out of index of `Vec<String>`
            RepairSpecimen {
                err_tag: "E0507",
                abi: AbiHarness::Utf8StdPure,
                is_compile_err: true,
                prompt: "Implement pure `std` Rust `pub fn solve_str(input: &str) -> String` splitting `input` into whitespace words and returning the first word (or `\"\"` if empty).".to_string(),
                buggy: "pub fn solve_str(input: &str) -> String {\n    let parts: Vec<String> = input.split_whitespace().map(|s| s.to_string()).collect();\n    if parts.is_empty() {\n        return String::new();\n    }\n    let first: String = parts[0];\n    first\n}".to_string(),
                fallback_err: "[E0507] error: cannot move out of index of `Vec<String>`".to_string(),
                think: "E0507: cannot move non-`Copy` `String` out of `parts[0]`. Consume via `parts.into_iter().next().unwrap_or_default()`.".to_string(),
                fixed: "pub fn solve_str(input: &str) -> String {\n    let parts: Vec<String> = input.split_whitespace().map(|s| s.to_string()).collect();\n    parts.into_iter().next().unwrap_or_default()\n}".to_string(),
            }
        }
        8 => {
            // E0061: wrong arity (3 arguments instead of exact 4-argument Scalar4 ABI!)
            RepairSpecimen {
                err_tag: "E0061",
                abi: AbiHarness::Scalar4NoStd,
                is_compile_err: true,
                prompt: format!(
                    "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) returning `{k} * a - b` in `i64` clamped to `[min(c, d), max(c, d)]`."
                ),
                buggy: format!(
                    "pub fn solve(a: i32, b: i32, c: i32) -> i32 {{\n    let v = {k}i64 * (a as i64) - (b as i64);\n    v.clamp(i32::MIN as i64, c as i64) as i32\n}}"
                ),
                fallback_err: "[E0061] error: this function takes 3 arguments but 4 arguments were supplied".to_string(),
                think: "E0061: the ABI calls `solve(a, b, c, d)` with 4 i32 arguments. Restore `d: i32` and clamp to `[min(c, d), max(c, d)]`.".to_string(),
                fixed: format!(
                    "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {{\n    let v = {k}i64 * (a as i64) - (b as i64);\n    let lo = (c as i64).min(d as i64);\n    let hi = (c as i64).max(d as i64);\n    v.clamp(lo, hi) as i32\n}}"
                ),
            }
        }
        9 => {
            // E0425: undefined variable on `BytesStdPure` (`pub fn solve_bytes(input: &[u8]) -> Vec<u8>`)
            RepairSpecimen {
                err_tag: "E0425",
                abi: AbiHarness::BytesStdPure,
                is_compile_err: true,
                prompt: format!(
                    "Implement pure `std` Rust `pub fn solve_bytes(input: &[u8]) -> Vec<u8>` XORing every byte in `input` with `{k}u8` and returning the transformed `Vec<u8>`."
                ),
                buggy: format!(
                    "pub fn solve_bytes(input: &[u8]) -> Vec<u8> {{\n    let mut out = Vec::with_capacity(input.len());\n    for &b in input {{\n        out.push(b ^ mask);\n    }}\n    out\n}}"
                ),
                fallback_err: "[E0425] error: cannot find value `mask` in this scope".to_string(),
                think: format!(
                    "E0425: `mask` was never bound in scope. Define `let mask: u8 = {k};` before XORing each byte into `out`."
                ),
                fixed: format!(
                    "pub fn solve_bytes(input: &[u8]) -> Vec<u8> {{\n    let mask: u8 = {k};\n    let mut out = Vec::with_capacity(input.len());\n    for &b in input {{\n        out.push(b ^ mask);\n    }}\n    out\n}}"
                ),
            }
        }
        10 => {
            // Runtime Falsifier counterexample repair: empty slice panic (`xs[0]`)
            RepairSpecimen {
                err_tag: "FALSIFIER_EMPTY_SLICE",
                abi: AbiHarness::SliceI32NoStd,
                is_compile_err: false,
                prompt: "Implement `pub fn solve_slice(xs: &[i32]) -> i32` (`#![no_std]`) returning `max(xs) - min(xs)` clamped to `i32::MAX` (`0` if `xs` is empty).".to_string(),
                buggy: "pub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut lo = xs[0];\n    let mut hi = xs[0];\n    for &x in &xs[1..] {\n        if x < lo { lo = x; }\n        if x > hi { hi = x; }\n    }\n    ((hi as i64) - (lo as i64)).min(i32::MAX as i64) as i32\n}".to_string(),
                fallback_err: "Falsifier counterexample: [visible#0] slice=[] trap/err=wasm trap: unreachable (index out of bounds on xs[0])".to_string(),
                think: "Falsifier trapped on empty slice `xs = []` at `xs[0]`. Guard `if xs.is_empty() { return 0; }` before indexing.".to_string(),
                fixed: "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.is_empty() {\n        return 0;\n    }\n    let mut lo = xs[0];\n    let mut hi = xs[0];\n    for &x in &xs[1..] {\n        if x < lo {\n            lo = x;\n        }\n        if x > hi {\n            hi = x;\n        }\n    }\n    ((hi as i64) - (lo as i64)).min(i32::MAX as i64) as i32\n}".to_string(),
            }
        }
        _ => {
            // Runtime Falsifier counterexample repair: `i32::MIN` absolute-value overflow!
            RepairSpecimen {
                err_tag: "FALSIFIER_I32_MIN_OVERFLOW",
                abi: AbiHarness::Scalar4NoStd,
                is_compile_err: false,
                prompt: "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) returning the sum of base-10 digits of `|a| + |b|` safely for `i32::MIN` (ignoring `c` and `d`).".to_string(),
                buggy: "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let _ = (c, d);\n    let mut x = a.abs();\n    let mut y = b.abs();\n    let mut sum = 0i32;\n    while x > 0 {\n        sum += x % 10;\n        x /= 10;\n    }\n    while y > 0 {\n        sum += y % 10;\n        y /= 10;\n    }\n    sum\n}".to_string(),
                fallback_err: "Falsifier counterexample: [hidden#0] input=(-2147483648, 0, 0, 0) expected=47 got=0 (i32::MIN.abs() overflowed)".to_string(),
                think: "Falsifier counterexample on `i32::MIN`: `a.abs()` overflows `i32`. Use `a.unsigned_abs()` in `u32` so all digits sum cleanly.".to_string(),
                fixed: "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let _ = (c, d);\n    let mut x = a.unsigned_abs();\n    let mut y = b.unsigned_abs();\n    let mut sum = 0u32;\n    while x > 0 {\n        sum += x % 10;\n        x /= 10;\n    }\n    while y > 0 {\n        sum += y % 10;\n        y /= 10;\n    }\n    sum as i32\n}".to_string(),
            }
        }
    }
}

pub(crate) fn gen_rust_repair_dialogues(
    rng: &mut Xoshiro256PlusPlus,
    compiler: Option<&RustcWasmCompiler>,
    n_repair: usize,
) -> Vec<DialogueExample> {
    let mut specimens: Vec<RepairSpecimen> = (0..n_repair)
        .map(|i| build_repair_specimen(rng, i))
        .collect();

    // When a real host RustcWasmCompiler is provided, compile all compile-error buggy
    // specimens in parallel via `compile_batch` to capture authentic rustc JSON diagnostics!
    if let Some(rustc) = compiler {
        let mut compile_indices = Vec::new();
        let mut jobs = Vec::new();
        for (i, sp) in specimens.iter().enumerate() {
            if sp.is_compile_err {
                let wrapped = wrap_unconstrained_solution(&sp.buggy, sp.abi, false);
                compile_indices.push(i);
                jobs.push(CompileJob::new(
                    format!("repair_bug_{i}"),
                    wrapped,
                    sp.abi.compile_mode(),
                ));
            }
        }
        if !jobs.is_empty() {
            let outputs = rustc.compile_batch(&jobs);
            for (spec_idx, out) in compile_indices.into_iter().zip(outputs.into_iter()) {
                if !out.success {
                    let diag = out.compact_error_summary(440);
                    if !diag.trim().is_empty() {
                        specimens[spec_idx].fallback_err = diag;
                    }
                }
            }
        }
    }

    specimens
        .into_iter()
        .enumerate()
        .map(|(i, sp)| {
            let clean_buggy = strip_redundant_no_std(&sp.buggy);
            let clean_fixed = strip_redundant_no_std(&sp.fixed);
            let user1 = align_rust_prompt(sp.prompt, &clean_fixed);
            let asst1 = format!("<code>\n{clean_buggy}\n</code>");
            let user2 = format!(
                "Verification failed:\n<err>{}</err>\nRepair the error above and {}",
                sp.fallback_err, RUST_CANONICAL_PROMPT_SUFFIX
            );
            let asst2 = format!("<think>{}</think><code>\n{clean_fixed}\n</code>", sp.think);
            let cat = if sp.is_compile_err {
                format!("rust_repair_{}", sp.err_tag.to_ascii_lowercase())
            } else {
                "rust_repair_falsifier".to_string()
            };
            crate::builders::two_turn_repair_example(
                format!("rust_repair_{i:05}"),
                cat,
                user1,
                asst1,
                user2,
                asst2,
                false,
                false,
                false,
                Some(clean_fixed),
            )
        })
        .collect()
}
