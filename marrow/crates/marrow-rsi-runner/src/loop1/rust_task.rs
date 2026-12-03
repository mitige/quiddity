//! Procedural self-play Rust synthesis tasks.

use std::collections::HashSet;

use marrow_systemizer::{AbiHarness, HaecStdCrate, UnconstrainedRustTask};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

/// Builds parametric self-play Rust tasks seeded purely from `(seed, gen, active haec_std modules)`
/// — strictly zero frozen-eval access — encouraging active reuse of verified `haec_std` crates!
pub(crate) fn build_self_play_rust_task(
    gen_idx: usize,
    idx: usize,
    seed: u64,
    haec_std: &HaecStdCrate,
) -> UnconstrainedRustTask {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(
        seed ^ (gen_idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
            ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
    );
    let mods: HashSet<&str> = haec_std.module_names().into_iter().collect();
    let variant = (gen_idx * 7 + idx) % 12;

    match variant {
        0 => {
            // Modular affine + gcd composition (reuses haec_std::num_theory / mod_arith when available)
            let m = rng.gen_range(7i32..97);
            let hint = if mods.contains("num_theory") {
                " You may import `use haec_std::num_theory::gcd_i32;`."
            } else {
                ""
            };
            UnconstrainedRustTask::scalar4(
                format!("sp_g{gen_idx:02}_gcd_mod_{idx:02}"),
                format!(
                    "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` returning \
                     `gcd(|a|, |b|) + ((c as i64 + d as i64).rem_euclid({m})) as i32` (overflow-safe for i32::MIN).{hint}"
                ),
                vec![(48, 18, 10, 5), (-24, 36, -1, 2), (i32::MIN, 0, -5, -3)],
                24,
                |r| {
                    if r.gen_bool(0.15) {
                        (i32::MIN, 0, i32::MIN, -1)
                    } else {
                        (
                            r.gen_range(-50_000..=50_000),
                            r.gen_range(-50_000..=50_000),
                            r.gen_range(-50_000..=50_000),
                            r.gen_range(-50_000..=50_000),
                        )
                    }
                },
                move |a, b, c, d| {
                    let mut x = (a as i64).unsigned_abs();
                    let mut y = (b as i64).unsigned_abs();
                    while y != 0 {
                        let t = x % y;
                        x = y;
                        y = t;
                    }
                    let g = (x.min(i32::MAX as u64)) as i32;
                    let r = ((c as i64 + d as i64).rem_euclid(m as i64)) as i32;
                    g.wrapping_add(r)
                },
            )
            .with_haec_std(true)
        }
        1 => {
            // Bitwise popcount + parity blend (reuses haec_std::bit_ops)
            let k_rot = rng.gen_range(1u32..15);
            let hint = if mods.contains("bit_ops") {
                " You may import `use haec_std::bit_ops::{popcount_u32, rotate_left_u32};`."
            } else {
                ""
            };
            UnconstrainedRustTask::scalar4(
                format!("sp_g{gen_idx:02}_bit_blend_{idx:02}"),
                format!(
                    "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` returning the \
                     sum of set bits (`count_ones`) of `(a as u32).rotate_left({k_rot}) ^ (b as u32)` \
                     plus the count of set bits of `(c as u32) & (d as u32)`.{hint}"
                ),
                vec![(0, 0, 0, 0), (1, 1, 7, 3), (-1, 0, -1, 15)],
                24,
                |r| (r.r#gen(), r.r#gen(), r.r#gen(), r.r#gen()),
                move |a, b, c, d| {
                    let p1 = ((a as u32).rotate_left(k_rot) ^ (b as u32)).count_ones() as i32;
                    let p2 = ((c as u32) & (d as u32)).count_ones() as i32;
                    p1 + p2
                },
            )
            .with_haec_std(true)
        }
        2 => {
            // Saturating affine clamp (reuses haec_std::sat_math)
            let w = rng.gen_range(2i32..6);
            let hint = if mods.contains("sat_math") {
                " You may import `use haec_std::sat_math::{sat_add_i32, clamp_i32};`."
            } else {
                ""
            };
            UnconstrainedRustTask::scalar4(
                format!("sp_g{gen_idx:02}_sat_clamp_{idx:02}"),
                format!(
                    "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` computing \
                     `a.saturating_mul({w}).saturating_add(b)` clamped to `[min(c, d), max(c, d)]`.{hint}"
                ),
                vec![(5, 3, -10, 20), (i32::MAX, 100, -50, 50), (i32::MIN, -10, 10, -10)],
                24,
                |r| {
                    if r.gen_bool(0.2) {
                        (i32::MAX, i32::MAX, -100, 100)
                    } else {
                        (
                            r.gen_range(-20_000..=20_000),
                            r.gen_range(-20_000..=20_000),
                            r.gen_range(-5_000..=5_000),
                            r.gen_range(-5_000..=5_000),
                        )
                    }
                },
                move |a, b, c, d| {
                    let v = a.saturating_mul(w).saturating_add(b);
                    let lo = c.min(d);
                    let hi = c.max(d);
                    v.clamp(lo, hi)
                },
            )
            .with_haec_std(true)
        }
        3 => {
            // Maximum subarray sum (Kadane, reuses haec_std::kadane)
            let bias = rng.gen_range(-3i32..=3);
            let hint = if mods.contains("kadane") {
                " You may import `use haec_std::kadane::max_subarray_sum;`."
            } else {
                ""
            };
            UnconstrainedRustTask::slice_i32(
                format!("sp_g{gen_idx:02}_kadane_bias_{idx:02}"),
                format!(
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning `0` for an empty slice, \
                     otherwise the maximum contiguous non-empty subarray sum where each element is shifted by `{bias}` \
                     (use saturating i32/i64 arithmetic).{hint}"
                ),
                AbiHarness::SliceI32NoStd,
                vec![vec![], vec![-5, -2, -8], vec![1, -2, 3, 4, -1, 2]],
                24,
                |r| match r.gen_range(0..5) {
                    0 => vec![],
                    1 => vec![r.gen_range(-100..=100)],
                    2 => vec![-10, -20, -3, -50],
                    _ => {
                        let len = r.gen_range(2..=24);
                        (0..len).map(|_| r.gen_range(-40..=40)).collect()
                    }
                },
                move |xs| {
                    if xs.is_empty() {
                        return 0;
                    }
                    let mut best = i64::MIN;
                    let mut cur = 0i64;
                    for &x in xs {
                        let v = (x as i64) + (bias as i64);
                        cur = v.max(cur + v);
                        if cur > best {
                            best = cur;
                        }
                    }
                    best.clamp(i32::MIN as i64, i32::MAX as i64) as i32
                },
            )
            .with_haec_std(true)
        }
        4 => {
            // Slice strict-increase / monotonic run length (reuses haec_std::monotonic)
            let hint = if mods.contains("monotonic") {
                " You may import `use haec_std::monotonic::longest_nondecreasing_run;`."
            } else {
                ""
            };
            UnconstrainedRustTask::slice_i32(
                format!("sp_g{gen_idx:02}_mono_run_{idx:02}"),
                format!(
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the length of the \
                     longest contiguous non-decreasing subarray (`0` if empty).{hint}"
                ),
                AbiHarness::SliceI32NoStd,
                vec![vec![], vec![7], vec![3, 1, 2, 2, 5, 1, 2], vec![5, 4, 3, 2]],
                24,
                |r| match r.gen_range(0..4) {
                    0 => vec![],
                    1 => vec![5, 4, 3, 2, 1],
                    2 => vec![1, 1, 1, 1, 1],
                    _ => {
                        let len = r.gen_range(1..=28);
                        (0..len).map(|_| r.gen_range(-20..=20)).collect()
                    }
                },
                |xs| {
                    if xs.is_empty() {
                        return 0;
                    }
                    let mut best = 1i32;
                    let mut cur = 1i32;
                    for i in 1..xs.len() {
                        if xs[i] >= xs[i - 1] {
                            cur += 1;
                            if cur > best {
                                best = cur;
                            }
                        } else {
                            cur = 1;
                        }
                    }
                    best
                },
            )
            .with_haec_std(true)
        }
        5 => {
            // Equilibrium index / prefix balance (reuses haec_std::prefix_ops)
            let hint = if mods.contains("prefix_ops") {
                " You may import `use haec_std::prefix_ops::equilibrium_index;`."
            } else {
                ""
            };
            UnconstrainedRustTask::slice_i32(
                format!("sp_g{gen_idx:02}_eq_index_{idx:02}"),
                format!(
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the smallest index `i` \
                     where the sum of elements left of `i` equals the sum of elements right of `i` \
                     (using i64 sums), or `-1` if none exists.{hint}"
                ),
                AbiHarness::SliceI32NoStd,
                vec![vec![], vec![5], vec![1, 7, 3, 6, 5, 6], vec![1, 2, 3]],
                24,
                |r| {
                    if r.gen_bool(0.45) {
                        // Construct guaranteed equilibrium slice
                        let left_len = r.gen_range(1..=6);
                        let left: Vec<i32> = (0..left_len).map(|_| r.gen_range(-20..=20)).collect();
                        let s: i32 = left.iter().sum();
                        let mut v = left;
                        v.push(r.gen_range(-10..=10));
                        v.push(s);
                        v
                    } else {
                        let len = r.gen_range(0..=16);
                        (0..len).map(|_| r.gen_range(-30..=30)).collect()
                    }
                },
                |xs| {
                    let total: i64 = xs.iter().map(|&x| x as i64).sum();
                    let mut left = 0i64;
                    for (i, &x) in xs.iter().enumerate() {
                        let right = total - left - (x as i64);
                        if left == right {
                            return i as i32;
                        }
                        left += x as i64;
                    }
                    -1
                },
            )
            .with_haec_std(true)
        }
        6 => {
            // Second largest distinct element (reuses haec_std::order_stats)
            let hint = if mods.contains("order_stats") {
                " You may import `use haec_std::order_stats::second_largest;`."
            } else {
                ""
            };
            UnconstrainedRustTask::slice_i32(
                format!("sp_g{gen_idx:02}_second_max_{idx:02}"),
                format!(
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the second largest \
                     strictly distinct value in `xs`, or `i32::MIN` if fewer than 2 distinct values exist.{hint}"
                ),
                AbiHarness::SliceI32NoStd,
                vec![vec![], vec![4, 4, 4], vec![10, 5, 10, 8], vec![-1, -5, -2]],
                24,
                |r| match r.gen_range(0..4) {
                    0 => vec![],
                    1 => vec![7, 7, 7],
                    2 => vec![i32::MIN, i32::MAX, 0],
                    _ => {
                        let len = r.gen_range(1..=20);
                        (0..len).map(|_| r.gen_range(-50..=50)).collect()
                    }
                },
                |xs| {
                    let mut first: Option<i32> = None;
                    let mut second: Option<i32> = None;
                    for &x in xs {
                        match first {
                            None => first = Some(x),
                            Some(f) if x > f => {
                                second = first;
                                first = Some(x);
                            }
                            Some(f) if x < f => {
                                if second.is_none_or(|s| x > s) {
                                    second = Some(x);
                                }
                            }
                            _ => {}
                        }
                    }
                    second.unwrap_or(i32::MIN)
                },
            )
            .with_haec_std(true)
        }
        7 => {
            // Run count in slice (reuses haec_std::rle_ops)
            let hint = if mods.contains("rle_ops") {
                " You may import `use haec_std::rle_ops::count_runs_i32;`."
            } else {
                ""
            };
            UnconstrainedRustTask::slice_i32(
                format!("sp_g{gen_idx:02}_rle_runs_{idx:02}"),
                format!(
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the number of maximal \
                     contiguous runs of equal elements (`0` for empty slice).{hint}"
                ),
                AbiHarness::SliceI32NoStd,
                vec![vec![], vec![5], vec![1, 1, 2, 2, 2, 1], vec![3, 3, 3]],
                24,
                |r| {
                    let len = r.gen_range(0..=24);
                    (0..len).map(|_| r.gen_range(0..=4)).collect()
                },
                |xs| {
                    if xs.is_empty() {
                        return 0;
                    }
                    let mut runs = 1i32;
                    for i in 1..xs.len() {
                        if xs[i] != xs[i - 1] {
                            runs += 1;
                        }
                    }
                    runs
                },
            )
            .with_haec_std(true)
        }
        8 => {
            // Single-transaction max profit (reuses haec_std::diff_ops)
            let hint = if mods.contains("diff_ops") {
                " You may import `use haec_std::diff_ops::max_profit_single;`."
            } else {
                ""
            };
            UnconstrainedRustTask::slice_i32(
                format!("sp_g{gen_idx:02}_max_profit_{idx:02}"),
                format!(
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the maximum `xs[j] - xs[i]` \
                     for `0 <= i < j < xs.len()`, or `0` if no positive profit exists (use i64 difference).{hint}"
                ),
                AbiHarness::SliceI32NoStd,
                vec![vec![], vec![7, 1, 5, 3, 6, 4], vec![7, 6, 4, 3, 1]],
                24,
                |r| {
                    let len = r.gen_range(0..=24);
                    (0..len).map(|_| r.gen_range(-100..=100)).collect()
                },
                |xs| {
                    if xs.len() < 2 {
                        return 0;
                    }
                    let mut min_p = xs[0] as i64;
                    let mut best = 0i64;
                    for &x in &xs[1..] {
                        let xi = x as i64;
                        if xi - min_p > best {
                            best = xi - min_p;
                        }
                        if xi < min_p {
                            min_p = xi;
                        }
                    }
                    best.clamp(0, i32::MAX as i64) as i32
                },
            )
            .with_haec_std(true)
        }
        9 => {
            // Interval overlap length (reuses haec_std::interval_ops)
            let hint = if mods.contains("interval_ops") {
                " You may import `use haec_std::interval_ops::overlap_len;`."
            } else {
                ""
            };
            UnconstrainedRustTask::scalar4(
                format!("sp_g{gen_idx:02}_interval_ov_{idx:02}"),
                format!(
                    "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` returning the length \
                     of the intersection between half-open intervals `[min(a,b), max(a,b))` and `[min(c,d), max(c,d))` \
                     (`0` if disjoint; saturate to i32::MAX).{hint}"
                ),
                vec![(0, 10, 5, 15), (0, 3, 5, 8), (10, 2, 8, 4)],
                24,
                |r| (
                    r.gen_range(-500..=500),
                    r.gen_range(-500..=500),
                    r.gen_range(-500..=500),
                    r.gen_range(-500..=500),
                ),
                |a, b, c, d| {
                    let (a0, a1) = ((a as i64).min(b as i64), (a as i64).max(b as i64));
                    let (c0, c1) = ((c as i64).min(d as i64), (c as i64).max(d as i64));
                    let lo = a0.max(c0);
                    let hi = a1.min(c1);
                    if hi > lo {
                        (hi - lo).min(i32::MAX as i64) as i32
                    } else {
                        0
                    }
                },
            )
            .with_haec_std(true)
        }
        10 => {
            // UTF-8 word reversal & whitespace normalization (StdPure)
            UnconstrainedRustTask::utf8(
                format!("sp_g{gen_idx:02}_utf8_words_{idx:02}"),
                "Implement `pub fn solve_str(input: &str) -> String` splitting on ASCII whitespace, \
                 reversing the order of words, and joining them with a single space."
                    .to_string(),
                vec![
                    "".to_string(),
                    "  hello   rust  world ".to_string(),
                    "single".to_string(),
                ],
                20,
                |r| {
                    const W: &[&str] = &[
                        "alpha", "beta", "gamma", "rust", "wasm", "pulley", "loop", "crate",
                    ];
                    let n = r.gen_range(0..=6);
                    let mut s = String::new();
                    if r.gen_bool(0.3) {
                        s.push_str("  ");
                    }
                    for i in 0..n {
                        if i > 0 {
                            s.push_str(if r.gen_bool(0.5) { " " } else { "   " });
                        }
                        s.push_str(W[r.gen_range(0..W.len())]);
                    }
                    s
                },
                |s| {
                    let mut words: Vec<&str> = s.split_whitespace().collect();
                    words.reverse();
                    words.join(" ")
                },
            )
        }
        _ => {
            // Strict peaks count in slice (reuses haec_std::partition_ops)
            let hint = if mods.contains("partition_ops") {
                " You may import `use haec_std::partition_ops::count_peaks;`."
            } else {
                ""
            };
            UnconstrainedRustTask::slice_i32(
                format!("sp_g{gen_idx:02}_peaks_{idx:02}"),
                format!(
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the count of interior \
                     indices `1 <= i < xs.len() - 1` where `xs[i] > xs[i - 1] && xs[i] > xs[i + 1]`.{hint}"
                ),
                AbiHarness::SliceI32NoStd,
                vec![vec![], vec![1, 2], vec![1, 3, 2, 4, 1], vec![5, 5, 5, 5]],
                24,
                |r| {
                    let len = r.gen_range(0..=24);
                    (0..len).map(|_| r.gen_range(-20..=20)).collect()
                },
                |xs| {
                    if xs.len() < 3 {
                        return 0;
                    }
                    let mut cnt = 0i32;
                    for i in 1..(xs.len() - 1) {
                        if xs[i] > xs[i - 1] && xs[i] > xs[i + 1] {
                            cnt += 1;
                        }
                    }
                    cnt
                },
            )
            .with_haec_std(true)
        }
    }
}
