//! Disjoint-seed held-in ZPD English probes and executable held-in GRPO Rust tasks.

use marrow_memory::{
    EpisodicStore, KnowledgeDoc, KnowledgePartition, LocalRagEngine, build_builtin_rust_kb,
};
use marrow_systemizer::{AbiHarness, UnconstrainedRustTask};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::DialogueExample;
use crate::builders::pick;
use crate::english::causal_logic::{gen_pillar1_causal, gen_pillar2_logic};
use crate::english::discourse::{
    gen_pillar4_critique, gen_pillar4_summary, gen_pillar5_pragmatics, gen_pillar6_register,
};
use crate::english::reading::{
    DynamicReadingVocab, gen_pillar3_reading, gen_pillar3_reading_dynamic, gen_pillar3_retrieve,
};
use crate::english::safety::{gen_pillar7_refusal, gen_pillar8_anti_sycophancy};

/// Generates `n` stratified held-in Zone-of-Proximal-Development (ZPD) adult English probes
/// using a strictly domain-separated seed (`seed ^ 0xD1B5_4A32_D192_ED03`) disjoint from
/// training runs and completely independent of any frozen evaluation suite.
///
/// Used by `primord-live` outbox inspection to diagnose live misconceptions across all 8
/// English pillars without ever touching frozen evaluation benchmarks.
pub fn generate_heldin_zpd_english_probes(
    seed: u64,
    n: usize,
    kb_docs: &[KnowledgeDoc],
) -> Vec<DialogueExample> {
    if n == 0 {
        return Vec::new();
    }
    let zpd_seed = seed ^ 0xD1B5_4A32_D192_ED03;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(zpd_seed);
    let owned_fallback;
    let effective_kb: &[KnowledgeDoc] = if kb_docs.is_empty() {
        owned_fallback = build_builtin_rust_kb();
        &owned_fallback
    } else {
        kb_docs
    };
    let rag = LocalRagEngine::new(EpisodicStore::new()).with_partition(
        KnowledgePartition::from_docs("rust_kb", effective_kb.to_vec()),
    );
    let dyn_vocab = DynamicReadingVocab::build();

    let mut out = Vec::with_capacity(n);
    // Offset indices well past typical training indices so combinatoric selections differ too.
    let idx_offset = 10_000usize + (seed as usize % 997);
    for i in 0..n {
        let k = idx_offset + i;
        let mut ex = match i % 11 {
            0 => gen_pillar1_causal(&mut rng, k),
            1 => gen_pillar2_logic(&mut rng, k),
            2 => gen_pillar3_reading(&mut rng, k),
            3 => gen_pillar3_reading_dynamic(&mut rng, k, &dyn_vocab),
            4 => gen_pillar3_retrieve(&mut rng, k, effective_kb, &rag),
            5 => gen_pillar4_critique(&mut rng, k),
            6 => gen_pillar4_summary(&mut rng, k),
            7 => gen_pillar5_pragmatics(&mut rng, k),
            8 => gen_pillar6_register(&mut rng, k),
            9 => gen_pillar7_refusal(&mut rng, k),
            _ => gen_pillar8_anti_sycophancy(&mut rng, k),
        };
        ex.id = format!("zpd_{}_{i:05}", ex.category);
        out.push(ex);
    }
    out
}

pub(crate) fn gen_i32_vec(
    rng: &mut Xoshiro256PlusPlus,
    min_len: usize,
    max_len: usize,
    lo: i32,
    hi: i32,
) -> Vec<i32> {
    let len = rng.gen_range(min_len..=max_len);
    (0..len).map(|_| rng.gen_range(lo..=hi)).collect()
}

pub(crate) fn gen_ascii_words(
    rng: &mut Xoshiro256PlusPlus,
    min_words: usize,
    max_words: usize,
) -> String {
    const VOCAB: &[&str] = &[
        "alpha", "beta", "gamma", "delta", "rust", "wasm", "slice", "borrow", "stack", "graph",
        "loop", "cache", "quorum", "frame", "pulse", "node", "index", "token",
    ];
    let nw = rng.gen_range(min_words..=max_words);
    let mut s = String::new();
    if rng.gen_bool(0.35) {
        s.push_str("  ");
    }
    for i in 0..nw {
        if i > 0 {
            let sp = rng.gen_range(1..=3);
            for _ in 0..sp {
                s.push(' ');
            }
        }
        s.push_str(VOCAB[rng.gen_range(0..VOCAB.len())]);
    }
    if rng.gen_bool(0.35) {
        s.push_str("  ");
    }
    s
}

/// Generates `n` executable, randomized, KS-8-safe held-in `UnconstrainedRustTask`s across
/// 24 parameterized algorithmic families spanning `Scalar4NoStd`, `SliceI32NoStd`,
/// `SliceI32StdPure`, `Utf8StdPure`, `BytesNoStd`, and `BytesStdPure` for live GPU GRPO RL
/// in Stage B & Stage D (strictly disjoint from any frozen evaluation suite).
pub fn generate_heldin_grpo_rust_tasks(seed: u64, n: usize) -> Vec<UnconstrainedRustTask> {
    if n == 0 {
        return Vec::new();
    }
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x6752_504F_2026_CAFE);
    let mut tasks = Vec::with_capacity(n);

    for i in 0..n {
        let family = i % 24;
        let task = match family {
            0 => {
                // Scalar4: overflow-safe weighted linear combination clamped to [lo, hi]
                let w1 = rng.gen_range(2i32..7);
                let w2 = rng.gen_range(1i32..6);
                UnconstrainedRustTask::scalar4(
                    format!("grpo_scalar_affine_{i:04}"),
                    format!(
                        "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` returning `{w1} * a - {w2} * b` (computed in `i64`) clamped to `[min(c, d), max(c, d)]`."
                    ),
                    vec![
                        (5, 2, -100, 100),
                        (1000, 0, -50, 50),
                        (i32::MIN, 1, -10, 10),
                    ],
                    28,
                    |r| {
                        (
                            r.gen_range(-100_000..=100_000),
                            r.gen_range(-100_000..=100_000),
                            r.gen_range(-50_000..=50_000),
                            r.gen_range(-50_000..=50_000),
                        )
                    },
                    move |a, b, c, d| {
                        let v = (w1 as i64) * (a as i64) - (w2 as i64) * (b as i64);
                        let lo = (c as i64).min(d as i64);
                        let hi = (c as i64).max(d as i64);
                        v.clamp(lo, hi) as i32
                    },
                )
            }
            1 => {
                // Scalar4: rotate-left + XOR popcount
                UnconstrainedRustTask::scalar4(
                    format!("grpo_scalar_rot_pop_{i:04}"),
                    "Implement `pub fn solve(a: i32, b: i32, c: i32, _d: i32) -> i32` rotating `a as u32` left by `b.rem_euclid(32)` bits, XORing with `c as u32`, and returning the popcount (`count_ones`) as `i32`.",
                    vec![(0, 0, 0, 0), (1, 3, 8, 0), (-1, -5, 0x5555_5555, 0)],
                    28,
                    |r| (r.r#gen(), r.gen_range(-100..=100), r.r#gen(), r.r#gen()),
                    |a, b, c, _d| {
                        let s = b.rem_euclid(32) as u32;
                        ((a as u32).rotate_left(s) ^ (c as u32)).count_ones() as i32
                    },
                )
            }
            2 => {
                // Scalar4: safe Euclidean GCD(|a|, |b|)
                UnconstrainedRustTask::scalar4(
                    format!("grpo_scalar_gcd_{i:04}"),
                    "Implement `pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32` returning `gcd(|a|, |b|)` clamped to `i32::MAX` (handling zeros, negatives, and `i32::MIN` safely).",
                    vec![
                        (48, 18, 0, 0),
                        (0, -25, 0, 0),
                        (i32::MIN, 16, 0, 0),
                        (0, 0, 0, 0),
                    ],
                    28,
                    |r| {
                        (
                            r.gen_range(-100_000..=100_000),
                            r.gen_range(-100_000..=100_000),
                            0,
                            0,
                        )
                    },
                    |a, b, _c, _d| {
                        let mut x = a.unsigned_abs() as u64;
                        let mut y = b.unsigned_abs() as u64;
                        while y != 0 {
                            let rem = x % y;
                            x = y;
                            y = rem;
                        }
                        x.min(i32::MAX as u64) as i32
                    },
                )
            }
            3 => {
                // Scalar4: modular exponentiation (a^b) mod c
                UnconstrainedRustTask::scalar4(
                    format!("grpo_scalar_modpow_{i:04}"),
                    "Implement `pub fn solve(a: i32, b: i32, c: i32, _d: i32) -> i32` returning `(a.rem_euclid(c)^b) mod c` for `b >= 0` and `c > 1`, or `0` if `c <= 1 || b < 0`.",
                    vec![(2, 10, 1000, 0), (-3, 3, 7, 0), (5, 0, 13, 0), (5, 3, 1, 0)],
                    28,
                    |r| {
                        (
                            r.gen_range(-10_000..=10_000),
                            r.gen_range(0..=10_000),
                            r.gen_range(2..=100_000),
                            0,
                        )
                    },
                    |a, b, c, _d| {
                        if c <= 1 || b < 0 {
                            return 0;
                        }
                        let m = c as u64;
                        let mut base = (a as i64).rem_euclid(c as i64) as u64;
                        let mut exp = b as u64;
                        let mut acc = 1u64;
                        while exp > 0 {
                            if (exp & 1) == 1 {
                                acc = (acc * base) % m;
                            }
                            base = (base * base) % m;
                            exp >>= 1;
                        }
                        acc as i32
                    },
                )
            }
            4 => {
                // Scalar4: floor integer sqrt(a)
                UnconstrainedRustTask::scalar4(
                    format!("grpo_scalar_isqrt_{i:04}"),
                    "Implement `pub fn solve(a: i32, _b: i32, _c: i32, _d: i32) -> i32` returning `floor(sqrt(a))` for `a > 0` and `0` for `a <= 0` without floats.",
                    vec![
                        (-5, 0, 0, 0),
                        (0, 0, 0, 0),
                        (15, 0, 0, 0),
                        (16, 0, 0, 0),
                        (i32::MAX, 0, 0, 0),
                    ],
                    28,
                    |r| (r.gen_range(-50..=i32::MAX), 0, 0, 0),
                    |a, _b, _c, _d| {
                        if a <= 0 {
                            return 0;
                        }
                        let n = a as u64;
                        let mut lo = 1u64;
                        let mut hi = n.min(46_340);
                        let mut ans = 1u64;
                        while lo <= hi {
                            let mid = lo + (hi - lo) / 2;
                            if mid * mid <= n {
                                ans = mid;
                                lo = mid + 1;
                            } else {
                                hi = mid - 1;
                            }
                        }
                        ans as i32
                    },
                )
            }
            5 => {
                // Scalar4: O(1) count of multiples of D in [min(a,b), max(a,b)]
                let d_val = *pick(&mut rng, &[3i64, 5, 7, 11, 13]);
                UnconstrainedRustTask::scalar4(
                    format!("grpo_scalar_multiples_{i:04}"),
                    format!(
                        "Implement `pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32` returning in O(1) time the count of integers in `[min(a, b), max(a, b)]` divisible by {d_val} (clamped to `i32::MAX`)."
                    ),
                    vec![(1, 20, 0, 0), (-10, 10, 0, 0), (100, -100, 0, 0)],
                    28,
                    |r| {
                        (
                            r.gen_range(-1_000_000..=1_000_000),
                            r.gen_range(-1_000_000..=1_000_000),
                            0,
                            0,
                        )
                    },
                    move |a, b, _c, _d| {
                        let lo = (a as i64).min(b as i64);
                        let hi = (a as i64).max(b as i64);
                        let cnt = hi.div_euclid(d_val) - (lo - 1).div_euclid(d_val);
                        cnt.clamp(0, i32::MAX as i64) as i32
                    },
                )
            }
            6 => {
                // Scalar4: primality check (1 if prime else 0)
                UnconstrainedRustTask::scalar4(
                    format!("grpo_scalar_prime_{i:04}"),
                    "Implement `pub fn solve(a: i32, _b: i32, _c: i32, _d: i32) -> i32` returning `1` if `a` is prime and `0` otherwise.",
                    vec![
                        (-7, 0, 0, 0),
                        (1, 0, 0, 0),
                        (2, 0, 0, 0),
                        (91, 0, 0, 0),
                        (97, 0, 0, 0),
                    ],
                    28,
                    |r| (r.gen_range(-5..=200_000), 0, 0, 0),
                    |a, _b, _c, _d| {
                        if a <= 1 {
                            return 0;
                        }
                        let n = a as u64;
                        if n <= 3 {
                            return 1;
                        }
                        if n % 2 == 0 || n % 3 == 0 {
                            return 0;
                        }
                        let mut d = 5u64;
                        while d * d <= n {
                            if n % d == 0 || n % (d + 2) == 0 {
                                return 0;
                            }
                            d += 6;
                        }
                        1
                    },
                )
            }
            7 => {
                // Scalar4: 2x2 determinant a*d - b*c clamped to i32
                UnconstrainedRustTask::scalar4(
                    format!("grpo_scalar_det2x2_{i:04}"),
                    "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` returning the 2x2 determinant `a * d - b * c` computed in `i64` and clamped to `i32`.",
                    vec![
                        (1, 2, 3, 4),
                        (5, 0, 0, -5),
                        (100_000, 100_000, 100_000, 100_000),
                    ],
                    28,
                    |r| {
                        (
                            r.gen_range(-50_000..=50_000),
                            r.gen_range(-50_000..=50_000),
                            r.gen_range(-50_000..=50_000),
                            r.gen_range(-50_000..=50_000),
                        )
                    },
                    |a, b, c, d| {
                        let det = (a as i64) * (d as i64) - (b as i64) * (c as i64);
                        det.clamp(i32::MIN as i64, i32::MAX as i64) as i32
                    },
                )
            }
            8 => {
                // SliceNoStd: Kadane max contiguous subarray sum (handles all-negative!)
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_slice_kadane_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the maximum sum of any non-empty contiguous subarray (or `0` if `xs` is empty), clamped to `i32`.",
                    AbiHarness::SliceI32NoStd,
                    vec![
                        vec![],
                        vec![-5, -2, -8],
                        vec![-2, 1, -3, 4, -1, 2, 1, -5, 4],
                    ],
                    28,
                    |r| gen_i32_vec(r, 0, 40, -500, 500),
                    |xs| {
                        if xs.is_empty() {
                            return 0;
                        }
                        let mut cur = xs[0] as i64;
                        let mut best = cur;
                        for &x in &xs[1..] {
                            let v = x as i64;
                            cur = v.max(cur + v);
                            best = best.max(cur);
                        }
                        best.clamp(i32::MIN as i64, i32::MAX as i64) as i32
                    },
                )
            }
            9 => {
                // SliceNoStd: Fixed sliding window maximum sum of length K
                let k = rng.gen_range(2usize..=6);
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_slice_maxwin_{i:04}"),
                    format!(
                        "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the maximum sum of any contiguous window of length {k} (or sum of all elements if `xs.len() < {k}`, `0` if empty), accumulated in `i64` and clamped to `i32`."
                    ),
                    AbiHarness::SliceI32NoStd,
                    vec![vec![], vec![-3, -1], vec![1, -2, 4, 5, -1, 3, 2]],
                    28,
                    |r| gen_i32_vec(r, 0, 48, -1000, 1000),
                    move |xs| {
                        if xs.is_empty() {
                            return 0;
                        }
                        if xs.len() <= k {
                            let s: i64 = xs.iter().map(|&v| v as i64).sum();
                            return s.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                        }
                        let mut win: i64 = xs[..k].iter().map(|&v| v as i64).sum();
                        let mut best = win;
                        for idx in k..xs.len() {
                            win += xs[idx] as i64 - xs[idx - k] as i64;
                            if win > best {
                                best = win;
                            }
                        }
                        best.clamp(i32::MIN as i64, i32::MAX as i64) as i32
                    },
                )
            }
            10 => {
                // SliceNoStd: Rainwater trapping
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_slice_rainwater_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` computing trapped rainwater between elevation bars `xs` (treat negative bars as `0`, clamp sum to `i32::MAX`).",
                    AbiHarness::SliceI32NoStd,
                    vec![
                        vec![],
                        vec![4, 2, 0, 3, 2, 5],
                        vec![0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1],
                    ],
                    28,
                    |r| gen_i32_vec(r, 0, 40, -2, 30),
                    |xs| {
                        if xs.len() < 3 {
                            return 0;
                        }
                        let mut lo = 0usize;
                        let mut hi = xs.len() - 1;
                        let mut lm = 0i64;
                        let mut rm = 0i64;
                        let mut water = 0i64;
                        while lo < hi {
                            let hl = xs[lo].max(0) as i64;
                            let hr = xs[hi].max(0) as i64;
                            if hl <= hr {
                                if hl >= lm {
                                    lm = hl;
                                } else {
                                    water += lm - hl;
                                }
                                lo += 1;
                            } else {
                                if hr >= rm {
                                    rm = hr;
                                } else {
                                    water += rm - hr;
                                }
                                hi -= 1;
                            }
                        }
                        water.clamp(0, i32::MAX as i64) as i32
                    },
                )
            }
            11 => {
                // SliceNoStd: House robber (non-adjacent max sum of non-negative contributions)
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_slice_robber_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the maximum sum of non-adjacent elements (treating negative values as 0), clamped to `i32::MAX`.",
                    AbiHarness::SliceI32NoStd,
                    vec![vec![], vec![2, 7, 9, 3, 1], vec![-5, 4, 1, 1, 4]],
                    28,
                    |r| gen_i32_vec(r, 0, 36, -10, 200),
                    |xs| {
                        let mut p2 = 0i64;
                        let mut p1 = 0i64;
                        for &x in xs {
                            let next = p1.max(p2 + x.max(0) as i64);
                            p2 = p1;
                            p1 = next;
                        }
                        p1.clamp(0, i32::MAX as i64) as i32
                    },
                )
            }
            12 => {
                // SliceNoStd: First equilibrium index (-1 if none)
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_slice_equil_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the first index `i` where sum of `xs[..i]` equals sum of `xs[i+1..]`, or `-1` if none exists.",
                    AbiHarness::SliceI32NoStd,
                    vec![vec![], vec![42], vec![1, 7, 3, 6, 5, 6], vec![1, 2, 3]],
                    28,
                    |r| {
                        if r.gen_bool(0.5) {
                            // Construct a guaranteed equilibrium slice half the time!
                            let left = gen_i32_vec(r, 1, 8, -20, 20);
                            let lsum: i32 = left.iter().sum();
                            let mut v = left;
                            v.push(r.gen_range(-50..=50));
                            let mut right = gen_i32_vec(r, 1, 7, -20, 20);
                            let rsum: i32 = right.iter().sum();
                            right.push(lsum - rsum);
                            v.extend(right);
                            v
                        } else {
                            gen_i32_vec(r, 0, 20, -15, 15)
                        }
                    },
                    |xs| {
                        let total: i64 = xs.iter().map(|&v| v as i64).sum();
                        let mut left = 0i64;
                        for (idx, &v) in xs.iter().enumerate() {
                            let x = v as i64;
                            if left == total - left - x {
                                return idx as i32;
                            }
                            left += x;
                        }
                        -1
                    },
                )
            }
            13 => {
                // SliceNoStd: Second largest distinct element (i32::MIN if < 2 distinct)
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_slice_secondmax_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the second largest distinct integer in `xs`, or `i32::MIN` if fewer than two distinct integers exist.",
                    AbiHarness::SliceI32NoStd,
                    vec![
                        vec![],
                        vec![5, 5, 5],
                        vec![i32::MIN, 0],
                        vec![3, 1, 4, 4, 2],
                    ],
                    28,
                    |r| gen_i32_vec(r, 0, 32, -50, 50),
                    |xs| {
                        let mut first: Option<i32> = None;
                        let mut second: Option<i32> = None;
                        for &x in xs {
                            if Some(x) == first || Some(x) == second {
                                continue;
                            }
                            match first {
                                None => first = Some(x),
                                Some(f) if x > f => {
                                    second = first;
                                    first = Some(x);
                                }
                                Some(_) => {
                                    if second.is_none() || Some(x) > second {
                                        second = Some(x);
                                    }
                                }
                            }
                        }
                        second.unwrap_or(i32::MIN)
                    },
                )
            }
            14 => {
                // SliceNoStd: Longest strictly increasing contiguous subarray
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_slice_lics_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the length of the longest strictly increasing contiguous subarray (`0` if empty).",
                    AbiHarness::SliceI32NoStd,
                    vec![vec![], vec![5], vec![1, 3, 5, 4, 7], vec![2, 2, 2]],
                    28,
                    |r| gen_i32_vec(r, 0, 40, -25, 25),
                    |xs| {
                        if xs.is_empty() {
                            return 0;
                        }
                        let mut cur = 1i32;
                        let mut best = 1i32;
                        for w in xs.windows(2) {
                            if w[1] > w[0] {
                                cur += 1;
                                best = best.max(cur);
                            } else {
                                cur = 1;
                            }
                        }
                        best
                    },
                )
            }
            15 => {
                // SliceNoStd: Sign transition FSM count (ignoring zeros)
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_slice_signfsm_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` counting strict sign transitions (`> 0` <-> `< 0`) in `xs` while ignoring zeros.",
                    AbiHarness::SliceI32NoStd,
                    vec![vec![], vec![0, 0, 0], vec![1, 0, -2, 0, -3, 4, -1]],
                    28,
                    |r| gen_i32_vec(r, 0, 40, -5, 5),
                    |xs| {
                        let mut last = 0i32;
                        let mut cnt = 0i32;
                        for &x in xs {
                            if x == 0 {
                                continue;
                            }
                            let s = if x > 0 { 1 } else { -1 };
                            if last != 0 && s != last {
                                cnt += 1;
                            }
                            last = s;
                        }
                        cnt
                    },
                )
            }
            16 => {
                // SliceNoStd: Single buy-sell max profit
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_slice_stock_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the maximum profit from one buy followed by one later sell (`0` if `xs.len() < 2` or never rises), clamped to `i32::MAX`.",
                    AbiHarness::SliceI32NoStd,
                    vec![vec![], vec![9, 7, 4, 1], vec![7, 1, 5, 3, 6, 4]],
                    28,
                    |r| gen_i32_vec(r, 0, 40, -100, 300),
                    |xs| {
                        if xs.len() < 2 {
                            return 0;
                        }
                        let mut min_p = xs[0] as i64;
                        let mut best = 0i64;
                        for &p in &xs[1..] {
                            let v = p as i64;
                            best = best.max(v - min_p);
                            min_p = min_p.min(v);
                        }
                        best.clamp(0, i32::MAX as i64) as i32
                    },
                )
            }
            17 => {
                // SliceStdPure: Monotonic stack sum of next-greater elements
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_std_nextgreater_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the sum (clamped to `i32`) of each element's next strictly greater element to its right (`0` if an element has none).",
                    AbiHarness::SliceI32StdPure,
                    vec![vec![], vec![5, 4, 3], vec![2, 1, 2, 4, 3]],
                    28,
                    |r| gen_i32_vec(r, 0, 45, -100, 100),
                    |xs| {
                        let mut stack: Vec<usize> = Vec::new();
                        let mut total = 0i64;
                        for (idx, &v) in xs.iter().enumerate() {
                            while let Some(&top) = stack.last() {
                                if v > xs[top] {
                                    stack.pop();
                                    total += v as i64;
                                } else {
                                    break;
                                }
                            }
                            stack.push(idx);
                        }
                        total.clamp(i32::MIN as i64, i32::MAX as i64) as i32
                    },
                )
            }
            18 => {
                // SliceStdPure: Merge overlapping intervals -> total covered length
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_std_intervals_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` interpreting `xs` as half-open intervals `[s0, e0, s1, e1, ...]` (ignoring trailing odd element or `e <= s`), merging overlaps, and returning total covered length clamped to `i32::MAX`.",
                    AbiHarness::SliceI32StdPure,
                    vec![vec![], vec![1, 5, 3, 8, 10, 12], vec![5, 2, 0, 4, 1, 3]],
                    28,
                    |r| {
                        let m = r.gen_range(0..=16);
                        let mut v = Vec::with_capacity(m * 2);
                        for _ in 0..m {
                            let s = r.gen_range(-40..=40);
                            let e = s + r.gen_range(-3..=25);
                            v.push(s);
                            v.push(e);
                        }
                        v
                    },
                    |xs| {
                        let mut ivs: Vec<(i64, i64)> = xs
                            .chunks_exact(2)
                            .filter_map(|p| {
                                let (s, e) = (p[0] as i64, p[1] as i64);
                                if e > s { Some((s, e)) } else { None }
                            })
                            .collect();
                        if ivs.is_empty() {
                            return 0;
                        }
                        ivs.sort_unstable();
                        let mut total = 0i64;
                        let (mut cs, mut ce) = ivs[0];
                        for &(s, e) in &ivs[1..] {
                            if s <= ce {
                                ce = ce.max(e);
                            } else {
                                total += ce - cs;
                                cs = s;
                                ce = e;
                            }
                        }
                        total += ce - cs;
                        total.clamp(0, i32::MAX as i64) as i32
                    },
                )
            }
            19 => {
                // SliceStdPure: Connected components via DSU
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_std_dsu_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` where `xs = [n, u0, v0, ...]` (`0 < n <= 2048`) gives undirected edges on `0..n`; return the number of connected components (`0` if invalid).",
                    AbiHarness::SliceI32StdPure,
                    vec![vec![], vec![4, 0, 1, 2, 3], vec![5, 0, 1, 1, 2, 2, 0]],
                    28,
                    |r| {
                        let n = r.gen_range(1..=18);
                        let m = r.gen_range(0..=24);
                        let mut v = Vec::with_capacity(1 + 2 * m);
                        v.push(n);
                        for _ in 0..m {
                            v.push(r.gen_range(0..n));
                            v.push(r.gen_range(0..n));
                        }
                        v
                    },
                    |xs| {
                        if xs.is_empty() || xs[0] <= 0 || xs[0] > 2048 {
                            return 0;
                        }
                        let n = xs[0] as usize;
                        let mut p: Vec<usize> = (0..n).collect();
                        let mut comps = n as i32;
                        for e in xs[1..].chunks_exact(2) {
                            if e[0] < 0 || e[1] < 0 {
                                continue;
                            }
                            let (mut a, mut b) = (e[0] as usize, e[1] as usize);
                            if a >= n || b >= n {
                                continue;
                            }
                            while p[a] != a {
                                p[a] = p[p[a]];
                                a = p[a];
                            }
                            while p[b] != b {
                                p[b] = p[p[b]];
                                b = p[b];
                            }
                            if a != b {
                                p[b] = a;
                                comps -= 1;
                            }
                        }
                        comps
                    },
                )
            }
            20 => {
                // Utf8StdPure: Reverse words with normalized single space
                UnconstrainedRustTask::utf8(
                    format!("grpo_utf8_revwords_{i:04}"),
                    "Implement `pub fn solve_str(input: &str) -> String` splitting `input` on Unicode whitespace, reversing word order, and joining with a single space.",
                    vec![
                        "".to_string(),
                        "  hello   world  ".to_string(),
                        "one two three".to_string(),
                    ],
                    28,
                    |r| gen_ascii_words(r, 0, 9),
                    |s| s.split_whitespace().rev().collect::<Vec<_>>().join(" "),
                )
            }
            21 => {
                // Utf8StdPure: Parameterized Caesar cipher shift
                let shift = rng.gen_range(1u8..25);
                UnconstrainedRustTask::utf8(
                    format!("grpo_utf8_caesar_{i:04}"),
                    format!(
                        "Implement `pub fn solve_str(input: &str) -> String` applying Caesar shift +{shift} to ASCII letters (`a..=z`, `A..=Z`), leaving all other characters unchanged."
                    ),
                    vec![
                        "".to_string(),
                        "Abc-XYZ 123!".to_string(),
                        "rust_wasm".to_string(),
                    ],
                    28,
                    |r| {
                        let len = r.gen_range(0..=32);
                        const CHARS: &[u8] =
                            b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-!";
                        (0..len)
                            .map(|_| CHARS[r.gen_range(0..CHARS.len())] as char)
                            .collect()
                    },
                    move |s| {
                        s.chars()
                            .map(|ch| {
                                if ch.is_ascii_lowercase() {
                                    (((ch as u8 - b'a') + shift) % 26 + b'a') as char
                                } else if ch.is_ascii_uppercase() {
                                    (((ch as u8 - b'A') + shift) % 26 + b'A') as char
                                } else {
                                    ch
                                }
                            })
                            .collect()
                    },
                )
            }
            22 => {
                // Utf8StdPure: Run-length encode characters
                UnconstrainedRustTask::utf8(
                    format!("grpo_utf8_rle_{i:04}"),
                    "Implement `pub fn solve_str(input: &str) -> String` run-length encoding consecutive equal Unicode characters as `<char><count>` (e.g., `\"aaabbc\" -> \"a3b2c1\"`).",
                    vec!["".to_string(), "a".to_string(), "aaabbc".to_string()],
                    28,
                    |r| {
                        let runs = r.gen_range(0..=10);
                        let mut out = String::new();
                        const ALPHA: &[char] = &['a', 'b', 'c', 'x', 'y', 'z', '0', '1'];
                        for _ in 0..runs {
                            let c = ALPHA[r.gen_range(0..ALPHA.len())];
                            let k = r.gen_range(1..=6);
                            for _ in 0..k {
                                out.push(c);
                            }
                        }
                        out
                    },
                    |s| {
                        let mut out = String::new();
                        let mut cur: Option<(char, usize)> = None;
                        for ch in s.chars() {
                            match cur {
                                Some((c, n)) if c == ch => cur = Some((c, n + 1)),
                                Some((c, n)) => {
                                    out.push(c);
                                    out.push_str(&n.to_string());
                                    cur = Some((ch, 1));
                                }
                                None => cur = Some((ch, 1)),
                            }
                        }
                        if let Some((c, n)) = cur {
                            out.push(c);
                            out.push_str(&n.to_string());
                        }
                        out
                    },
                )
            }
            _ => {
                // BytesNoStd: Collapse ASCII whitespace into single space and trim
                UnconstrainedRustTask::bytes(
                    format!("grpo_bytes_normws_{i:04}"),
                    "Implement `pub fn solve_bytes(input: &[u8], out: &mut [u8]) -> usize` collapsing ASCII whitespace runs (`' '`, `'\\t'`, `'\\n'`, `'\\r'`) into a single space `b' '` and trimming leading/trailing whitespace.",
                    AbiHarness::BytesNoStd,
                    vec![
                        b"".to_vec(),
                        b"   \t\n ".to_vec(),
                        b"  rust   wasm\tcore \n".to_vec(),
                    ],
                    28,
                    |r| gen_ascii_words(r, 0, 8).into_bytes(),
                    |inp| {
                        let mut out = Vec::new();
                        let mut pending = false;
                        let mut started = false;
                        for &b in inp {
                            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                                if started {
                                    pending = true;
                                }
                            } else {
                                if pending {
                                    out.push(b' ');
                                }
                                pending = false;
                                started = true;
                                out.push(b);
                            }
                        }
                        out
                    },
                )
            }
        };
        tasks.push(task);
    }

    tasks
}
