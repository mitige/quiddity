//! `haec_std` generation 2 module blueprints (6 modules).

use marrow_systemizer::AbiHarness;

use crate::loop2::HaecStdModuleBlueprint;
use crate::loop2::verify_slice_cases;

pub(super) fn generation_2() -> Vec<HaecStdModuleBlueprint> {
    vec![
        HaecStdModuleBlueprint {
            gen_slot: 2,
            mod_name: "slice_fold",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn sum_i32_sat(xs: &[i32]) -> i32`, `pub fn min_i32(xs: &[i32]) -> i32`, `pub fn max_i32(xs: &[i32]) -> i32`, and `pub fn range_span_i32(xs: &[i32]) -> i32`.",
            canonical_src: r#"pub fn sum_i32_sat(xs: &[i32]) -> i32 {
    let mut acc = 0i64;
    let mut i = 0usize;
    while i < xs.len() {
        acc += xs[i] as i64;
        i += 1;
    }
    acc.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

pub fn min_i32(xs: &[i32]) -> i32 {
    if xs.is_empty() {
        return 0;
    }
    let mut m = xs[0];
    let mut i = 1usize;
    while i < xs.len() {
        if xs[i] < m { m = xs[i]; }
        i += 1;
    }
    m
}

pub fn max_i32(xs: &[i32]) -> i32 {
    if xs.is_empty() {
        return 0;
    }
    let mut m = xs[0];
    let mut i = 1usize;
    while i < xs.len() {
        if xs[i] > m { m = xs[i]; }
        i += 1;
    }
    m
}

pub fn range_span_i32(xs: &[i32]) -> i32 {
    if xs.is_empty() {
        return 0;
    }
    let span = (max_i32(xs) as i64) - (min_i32(xs) as i64);
    span.clamp(0, i32::MAX as i64) as i32
}
"#,
            abi: AbiHarness::SliceI32NoStd,
            falsifier_consumer_src: r#"use haec_std::slice_fold::{sum_i32_sat, range_span_i32};
pub fn solve_slice(xs: &[i32]) -> i32 {
    sum_i32_sat(xs).saturating_add(range_span_i32(xs))
}
"#,
            reuse_task_a_id: "reuse_slice_fold_minmax",
            reuse_consumer_a_src: r#"use haec_std::slice_fold::{min_i32, max_i32};
pub fn solve_slice(xs: &[i32]) -> i32 {
    min_i32(xs).saturating_add(max_i32(xs))
}
"#,
            reuse_task_b_id: "reuse_slice_fold_span",
            reuse_consumer_b_src: r#"use haec_std::slice_fold::range_span_i32;
pub fn solve_slice(xs: &[i32]) -> i32 {
    range_span_i32(xs)
}
"#,
            verify_primary: |p, m, s| {
                verify_slice_cases(p, m, s, &[&[], &[7], &[-10, 5, 20]], 20, -200, 200, |xs| {
                    if xs.is_empty() {
                        return 0;
                    }
                    let sum: i64 = xs.iter().map(|&x| x as i64).sum();
                    let span = (*xs.iter().max().unwrap() as i64 - *xs.iter().min().unwrap() as i64)
                        .min(i32::MAX as i64) as i32;
                    (sum.clamp(i32::MIN as i64, i32::MAX as i64) as i32).saturating_add(span)
                })
            },
            verify_reuse_a: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[-5, 10, 2]], 8, -200, 200, |xs| {
                        if xs.is_empty() {
                            0
                        } else {
                            xs.iter()
                                .min()
                                .unwrap()
                                .saturating_add(*xs.iter().max().unwrap())
                        }
                    })?
                    .0,
                )
            },
            verify_reuse_b: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[4, 4], &[-3, 9]], 8, -200, 200, |xs| {
                        if xs.is_empty() {
                            0
                        } else {
                            (*xs.iter().max().unwrap() as i64 - *xs.iter().min().unwrap() as i64)
                                as i32
                        }
                    })?
                    .0,
                )
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 2,
            mod_name: "kadane",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn max_subarray_sum(xs: &[i32]) -> i32` and `pub fn min_subarray_sum(xs: &[i32]) -> i32`.",
            canonical_src: r#"pub fn max_subarray_sum(xs: &[i32]) -> i32 {
    if xs.is_empty() {
        return 0;
    }
    let mut best = xs[0] as i64;
    let mut cur = xs[0] as i64;
    let mut i = 1usize;
    while i < xs.len() {
        let v = xs[i] as i64;
        cur = if cur + v > v { cur + v } else { v };
        if cur > best { best = cur; }
        i += 1;
    }
    best.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

pub fn min_subarray_sum(xs: &[i32]) -> i32 {
    if xs.is_empty() {
        return 0;
    }
    let mut best = xs[0] as i64;
    let mut cur = xs[0] as i64;
    let mut i = 1usize;
    while i < xs.len() {
        let v = xs[i] as i64;
        cur = if cur + v < v { cur + v } else { v };
        if cur < best { best = cur; }
        i += 1;
    }
    best.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}
"#,
            abi: AbiHarness::SliceI32NoStd,
            falsifier_consumer_src: r#"use haec_std::kadane::{max_subarray_sum, min_subarray_sum};
pub fn solve_slice(xs: &[i32]) -> i32 {
    max_subarray_sum(xs).saturating_sub(min_subarray_sum(xs))
}
"#,
            reuse_task_a_id: "reuse_kadane_max",
            reuse_consumer_a_src: r#"use haec_std::kadane::max_subarray_sum;
pub fn solve_slice(xs: &[i32]) -> i32 {
    max_subarray_sum(xs)
}
"#,
            reuse_task_b_id: "reuse_kadane_abs_extreme",
            reuse_consumer_b_src: r#"use haec_std::kadane::{max_subarray_sum, min_subarray_sum};
pub fn solve_slice(xs: &[i32]) -> i32 {
    let hi = max_subarray_sum(xs).unsigned_abs();
    let lo = min_subarray_sum(xs).unsigned_abs();
    let m = if hi > lo { hi } else { lo };
    if m > i32::MAX as u32 { i32::MAX } else { m as i32 }
}
"#,
            verify_primary: |p, m, s| {
                let kmax = |xs: &[i32]| -> i32 {
                    if xs.is_empty() {
                        return 0;
                    }
                    let (mut b, mut c) = (xs[0] as i64, xs[0] as i64);
                    for &x in &xs[1..] {
                        let v = x as i64;
                        c = v.max(c + v);
                        b = b.max(c);
                    }
                    b.clamp(i32::MIN as i64, i32::MAX as i64) as i32
                };
                let kmin = |xs: &[i32]| -> i32 {
                    if xs.is_empty() {
                        return 0;
                    }
                    let (mut b, mut c) = (xs[0] as i64, xs[0] as i64);
                    for &x in &xs[1..] {
                        let v = x as i64;
                        c = v.min(c + v);
                        b = b.min(c);
                    }
                    b.clamp(i32::MIN as i64, i32::MAX as i64) as i32
                };
                verify_slice_cases(
                    p,
                    m,
                    s,
                    &[&[], &[-5, -2, -9], &[2, -4, 3, 5, -1]],
                    20,
                    -40,
                    40,
                    |xs| kmax(xs).saturating_sub(kmin(xs)),
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(verify_slice_cases(
                    p,
                    m,
                    s,
                    &[&[], &[-3, -1], &[1, -2, 4, 2]],
                    8,
                    -30,
                    30,
                    |xs| {
                        if xs.is_empty() {
                            return 0;
                        }
                        let (mut b, mut c) = (xs[0] as i64, xs[0] as i64);
                        for &x in &xs[1..] {
                            let v = x as i64;
                            c = v.max(c + v);
                            b = b.max(c);
                        }
                        b as i32
                    },
                )?
                .0)
            },
            verify_reuse_b: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[-5, -6, 2]], 8, -30, 30, |xs| {
                        if xs.is_empty() {
                            return 0;
                        }
                        let (mut b1, mut c1, mut b2, mut c2) =
                            (xs[0] as i64, xs[0] as i64, xs[0] as i64, xs[0] as i64);
                        for &x in &xs[1..] {
                            let v = x as i64;
                            c1 = v.max(c1 + v);
                            b1 = b1.max(c1);
                            c2 = v.min(c2 + v);
                            b2 = b2.min(c2);
                        }
                        b1.abs().max(b2.abs()) as i32
                    })?
                    .0,
                )
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 2,
            mod_name: "prefix_ops",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn equilibrium_index(xs: &[i32]) -> i32`, `pub fn count_prefix_positive(xs: &[i32]) -> i32`, and `pub fn max_prefix_sum(xs: &[i32]) -> i32`.",
            canonical_src: r#"pub fn equilibrium_index(xs: &[i32]) -> i32 {
    let mut total = 0i64;
    let mut i = 0usize;
    while i < xs.len() {
        total += xs[i] as i64;
        i += 1;
    }
    let mut left = 0i64;
    let mut j = 0usize;
    while j < xs.len() {
        let right = total - left - (xs[j] as i64);
        if left == right {
            return j as i32;
        }
        left += xs[j] as i64;
        j += 1;
    }
    -1
}

pub fn count_prefix_positive(xs: &[i32]) -> i32 {
    let mut acc = 0i64;
    let mut cnt = 0i32;
    let mut i = 0usize;
    while i < xs.len() {
        acc += xs[i] as i64;
        if acc > 0 { cnt += 1; }
        i += 1;
    }
    cnt
}

pub fn max_prefix_sum(xs: &[i32]) -> i32 {
    let mut acc = 0i64;
    let mut best = 0i64;
    let mut i = 0usize;
    while i < xs.len() {
        acc += xs[i] as i64;
        if acc > best { best = acc; }
        i += 1;
    }
    best.clamp(0, i32::MAX as i64) as i32
}
"#,
            abi: AbiHarness::SliceI32NoStd,
            falsifier_consumer_src: r#"use haec_std::prefix_ops::{equilibrium_index, count_prefix_positive, max_prefix_sum};
pub fn solve_slice(xs: &[i32]) -> i32 {
    equilibrium_index(xs)
        .wrapping_add(count_prefix_positive(xs))
        .wrapping_add(max_prefix_sum(xs))
}
"#,
            reuse_task_a_id: "reuse_prefix_ops_eq",
            reuse_consumer_a_src: r#"use haec_std::prefix_ops::equilibrium_index;
pub fn solve_slice(xs: &[i32]) -> i32 { equilibrium_index(xs) }
"#,
            reuse_task_b_id: "reuse_prefix_ops_pos_max",
            reuse_consumer_b_src: r#"use haec_std::prefix_ops::{count_prefix_positive, max_prefix_sum};
pub fn solve_slice(xs: &[i32]) -> i32 { count_prefix_positive(xs).wrapping_add(max_prefix_sum(xs)) }
"#,
            verify_primary: |p, m, s| {
                verify_slice_cases(
                    p,
                    m,
                    s,
                    &[&[], &[1, 7, 3, 6, 5, 6], &[-3, -2, -1]],
                    20,
                    -25,
                    25,
                    |xs| {
                        let total: i64 = xs.iter().map(|&x| x as i64).sum();
                        let mut left = 0i64;
                        let mut eq = -1i32;
                        for (i, &x) in xs.iter().enumerate() {
                            if left == total - left - x as i64 {
                                eq = i as i32;
                                break;
                            }
                            left += x as i64;
                        }
                        let mut acc = 0i64;
                        let mut pos = 0i32;
                        let mut best = 0i64;
                        for &x in xs {
                            acc += x as i64;
                            if acc > 0 {
                                pos += 1;
                            }
                            if acc > best {
                                best = acc;
                            }
                        }
                        eq.wrapping_add(pos).wrapping_add(best as i32)
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(verify_slice_cases(
                    p,
                    m,
                    s,
                    &[&[], &[1, 7, 3, 6, 5, 6], &[2, 3]],
                    8,
                    -20,
                    20,
                    |xs| {
                        let tot: i64 = xs.iter().map(|&x| x as i64).sum();
                        let mut l = 0i64;
                        for (i, &x) in xs.iter().enumerate() {
                            if l == tot - l - x as i64 {
                                return i as i32;
                            }
                            l += x as i64;
                        }
                        -1
                    },
                )?
                .0)
            },
            verify_reuse_b: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[3, -1, 4]], 8, -20, 20, |xs| {
                        let (mut a, mut c, mut b) = (0i64, 0i32, 0i64);
                        for &x in xs {
                            a += x as i64;
                            if a > 0 {
                                c += 1;
                            }
                            if a > b {
                                b = a;
                            }
                        }
                        c.wrapping_add(b as i32)
                    })?
                    .0,
                )
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 2,
            mod_name: "monotonic",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn is_nondecreasing(xs: &[i32]) -> bool`, `pub fn is_strictly_increasing(xs: &[i32]) -> bool`, and `pub fn longest_nondecreasing_run(xs: &[i32]) -> i32`.",
            canonical_src: r#"pub fn is_nondecreasing(xs: &[i32]) -> bool {
    let mut i = 1usize;
    while i < xs.len() {
        if xs[i] < xs[i - 1] { return false; }
        i += 1;
    }
    true
}

pub fn is_strictly_increasing(xs: &[i32]) -> bool {
    let mut i = 1usize;
    while i < xs.len() {
        if xs[i] <= xs[i - 1] { return false; }
        i += 1;
    }
    true
}

pub fn longest_nondecreasing_run(xs: &[i32]) -> i32 {
    if xs.is_empty() {
        return 0;
    }
    let mut best = 1i32;
    let mut cur = 1i32;
    let mut i = 1usize;
    while i < xs.len() {
        if xs[i] >= xs[i - 1] {
            cur += 1;
            if cur > best { best = cur; }
        } else {
            cur = 1;
        }
        i += 1;
    }
    best
}
"#,
            abi: AbiHarness::SliceI32NoStd,
            falsifier_consumer_src: r#"use haec_std::monotonic::{is_nondecreasing, is_strictly_increasing, longest_nondecreasing_run};
pub fn solve_slice(xs: &[i32]) -> i32 {
    longest_nondecreasing_run(xs)
        + if is_nondecreasing(xs) { 10 } else { 0 }
        + if is_strictly_increasing(xs) { 100 } else { 0 }
}
"#,
            reuse_task_a_id: "reuse_monotonic_sorted_flag",
            reuse_consumer_a_src: r#"use haec_std::monotonic::is_nondecreasing;
pub fn solve_slice(xs: &[i32]) -> i32 { if is_nondecreasing(xs) { 1 } else { 0 } }
"#,
            reuse_task_b_id: "reuse_monotonic_run",
            reuse_consumer_b_src: r#"use haec_std::monotonic::longest_nondecreasing_run;
pub fn solve_slice(xs: &[i32]) -> i32 { longest_nondecreasing_run(xs) }
"#,
            verify_primary: |p, m, s| {
                verify_slice_cases(
                    p,
                    m,
                    s,
                    &[&[], &[1], &[1, 2, 3], &[1, 2, 2], &[5, 4, 3]],
                    20,
                    -10,
                    10,
                    |xs| {
                        let nd = xs.windows(2).all(|w| w[0] <= w[1]);
                        let si = xs.windows(2).all(|w| w[0] < w[1]);
                        let run = if xs.is_empty() {
                            0
                        } else {
                            let (mut best, mut cur) = (1, 1);
                            for w in xs.windows(2) {
                                if w[1] >= w[0] {
                                    cur += 1;
                                    best = best.max(cur);
                                } else {
                                    cur = 1;
                                }
                            }
                            best
                        };
                        run + if nd { 10 } else { 0 } + if si { 100 } else { 0 }
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[1, 2, 2], &[2, 1]], 8, -10, 10, |xs| {
                        i32::from(xs.windows(2).all(|w| w[0] <= w[1]))
                    })?
                    .0,
                )
            },
            verify_reuse_b: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[3, 1, 2, 2, 4, 0]], 8, -10, 10, |xs| {
                        if xs.is_empty() {
                            0
                        } else {
                            let (mut b, mut c) = (1, 1);
                            for w in xs.windows(2) {
                                if w[1] >= w[0] {
                                    c += 1;
                                    b = b.max(c);
                                } else {
                                    c = 1;
                                }
                            }
                            b
                        }
                    })?
                    .0,
                )
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 2,
            mod_name: "window_stats",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn max_window_sum(xs: &[i32], k: usize) -> i32` and `pub fn min_window_sum(xs: &[i32], k: usize) -> i32`.",
            canonical_src: r#"pub fn max_window_sum(xs: &[i32], k: usize) -> i32 {
    if k == 0 || xs.len() < k {
        return 0;
    }
    let mut sum = 0i64;
    let mut i = 0usize;
    while i < k {
        sum += xs[i] as i64;
        i += 1;
    }
    let mut best = sum;
    while i < xs.len() {
        sum += (xs[i] as i64) - (xs[i - k] as i64);
        if sum > best { best = sum; }
        i += 1;
    }
    best.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

pub fn min_window_sum(xs: &[i32], k: usize) -> i32 {
    if k == 0 || xs.len() < k {
        return 0;
    }
    let mut sum = 0i64;
    let mut i = 0usize;
    while i < k {
        sum += xs[i] as i64;
        i += 1;
    }
    let mut best = sum;
    while i < xs.len() {
        sum += (xs[i] as i64) - (xs[i - k] as i64);
        if sum < best { best = sum; }
        i += 1;
    }
    best.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}
"#,
            abi: AbiHarness::SliceI32NoStd,
            falsifier_consumer_src: r#"use haec_std::window_stats::{max_window_sum, min_window_sum};
pub fn solve_slice(xs: &[i32]) -> i32 {
    max_window_sum(xs, 3).saturating_sub(min_window_sum(xs, 3))
}
"#,
            reuse_task_a_id: "reuse_window_stats_k2",
            reuse_consumer_a_src: r#"use haec_std::window_stats::max_window_sum;
pub fn solve_slice(xs: &[i32]) -> i32 { max_window_sum(xs, 2) }
"#,
            reuse_task_b_id: "reuse_window_stats_k4",
            reuse_consumer_b_src: r#"use haec_std::window_stats::min_window_sum;
pub fn solve_slice(xs: &[i32]) -> i32 { min_window_sum(xs, 4) }
"#,
            verify_primary: |p, m, s| {
                verify_slice_cases(
                    p,
                    m,
                    s,
                    &[&[], &[1, 2], &[1, 5, -2, 8, -4, 3]],
                    20,
                    -40,
                    40,
                    |xs| {
                        if xs.len() < 3 {
                            return 0;
                        }
                        let mx = xs
                            .windows(3)
                            .map(|w| w.iter().map(|&x| x as i64).sum::<i64>())
                            .max()
                            .unwrap() as i32;
                        let mn = xs
                            .windows(3)
                            .map(|w| w.iter().map(|&x| x as i64).sum::<i64>())
                            .min()
                            .unwrap() as i32;
                        mx.saturating_sub(mn)
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[5], &[1, 9, -2, 7]], 8, -30, 30, |xs| {
                        if xs.len() < 2 {
                            0
                        } else {
                            xs.windows(2).map(|w| w[0] + w[1]).max().unwrap()
                        }
                    })?
                    .0,
                )
            },
            verify_reuse_b: |p, m, s| {
                Ok(verify_slice_cases(
                    p,
                    m,
                    s,
                    &[&[], &[1, 2, 3], &[5, -2, -3, 1, -10]],
                    8,
                    -30,
                    30,
                    |xs| {
                        if xs.len() < 4 {
                            0
                        } else {
                            xs.windows(4).map(|w| w.iter().sum::<i32>()).min().unwrap()
                        }
                    },
                )?
                .0)
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 2,
            mod_name: "diff_ops",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn max_adjacent_diff(xs: &[i32]) -> i32`, `pub fn max_profit_single(xs: &[i32]) -> i32`, and `pub fn max_profit_multi(xs: &[i32]) -> i32`.",
            canonical_src: r#"pub fn max_adjacent_diff(xs: &[i32]) -> i32 {
    if xs.len() < 2 {
        return 0;
    }
    let mut best = 0i64;
    let mut i = 1usize;
    while i < xs.len() {
        let d = (xs[i] as i64 - xs[i - 1] as i64).abs();
        if d > best { best = d; }
        i += 1;
    }
    best.clamp(0, i32::MAX as i64) as i32
}

pub fn max_profit_single(xs: &[i32]) -> i32 {
    if xs.len() < 2 {
        return 0;
    }
    let mut min_p = xs[0] as i64;
    let mut best = 0i64;
    let mut i = 1usize;
    while i < xs.len() {
        let xi = xs[i] as i64;
        if xi - min_p > best { best = xi - min_p; }
        if xi < min_p { min_p = xi; }
        i += 1;
    }
    best.clamp(0, i32::MAX as i64) as i32
}

pub fn max_profit_multi(xs: &[i32]) -> i32 {
    let mut gain = 0i64;
    let mut i = 1usize;
    while i < xs.len() {
        let d = (xs[i] as i64) - (xs[i - 1] as i64);
        if d > 0 { gain += d; }
        i += 1;
    }
    gain.clamp(0, i32::MAX as i64) as i32
}
"#,
            abi: AbiHarness::SliceI32NoStd,
            falsifier_consumer_src: r#"use haec_std::diff_ops::{max_adjacent_diff, max_profit_single, max_profit_multi};
pub fn solve_slice(xs: &[i32]) -> i32 {
    max_adjacent_diff(xs).saturating_add(max_profit_single(xs)).saturating_add(max_profit_multi(xs))
}
"#,
            reuse_task_a_id: "reuse_diff_ops_single_profit",
            reuse_consumer_a_src: r#"use haec_std::diff_ops::max_profit_single;
pub fn solve_slice(xs: &[i32]) -> i32 { max_profit_single(xs) }
"#,
            reuse_task_b_id: "reuse_diff_ops_multi_profit",
            reuse_consumer_b_src: r#"use haec_std::diff_ops::{max_profit_multi, max_adjacent_diff};
pub fn solve_slice(xs: &[i32]) -> i32 { max_profit_multi(xs).saturating_sub(max_adjacent_diff(xs)) }
"#,
            verify_primary: |p, m, s| {
                verify_slice_cases(
                    p,
                    m,
                    s,
                    &[&[], &[5], &[7, 1, 5, 3, 6, 4], &[9, 6, 3]],
                    20,
                    -40,
                    40,
                    |xs| {
                        if xs.len() < 2 {
                            return 0;
                        }
                        let adj = xs
                            .windows(2)
                            .map(|w| (w[1] as i64 - w[0] as i64).abs())
                            .max()
                            .unwrap() as i32;
                        let mut mp = xs[0] as i64;
                        let mut s1 = 0i64;
                        for &x in &xs[1..] {
                            s1 = s1.max(x as i64 - mp);
                            mp = mp.min(x as i64);
                        }
                        let sm: i64 = xs
                            .windows(2)
                            .map(|w| (w[1] as i64 - w[0] as i64).max(0))
                            .sum();
                        adj.saturating_add(s1 as i32).saturating_add(sm as i32)
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[7, 1, 5, 3, 6, 4]], 8, -30, 30, |xs| {
                        if xs.len() < 2 {
                            return 0;
                        }
                        let (mut mp, mut b) = (xs[0] as i64, 0i64);
                        for &x in &xs[1..] {
                            b = b.max(x as i64 - mp);
                            mp = mp.min(x as i64);
                        }
                        b as i32
                    })?
                    .0,
                )
            },
            verify_reuse_b: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[1, 5, 2, 8]], 8, -30, 30, |xs| {
                        if xs.len() < 2 {
                            return 0;
                        }
                        let sm: i64 = xs
                            .windows(2)
                            .map(|w| (w[1] as i64 - w[0] as i64).max(0))
                            .sum();
                        let adj = xs
                            .windows(2)
                            .map(|w| (w[1] as i64 - w[0] as i64).abs())
                            .max()
                            .unwrap();
                        (sm as i32).saturating_sub(adj as i32)
                    })?
                    .0,
                )
            },
        },
    ]
}
