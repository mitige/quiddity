//! `haec_std` generation 3 module blueprints (6 modules).

use marrow_systemizer::AbiHarness;
use rand::Rng;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::loop2::HaecStdModuleBlueprint;
use crate::loop2::{verify_scalar4_cases, verify_slice_cases};

pub(super) fn generation_3() -> Vec<HaecStdModuleBlueprint> {
    vec![
        HaecStdModuleBlueprint {
            gen_slot: 3,
            mod_name: "bin_search",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn lower_bound(xs: &[i32], target: i32) -> usize`, `pub fn upper_bound(xs: &[i32], target: i32) -> usize`, and `pub fn count_occurrences_sorted(xs: &[i32], target: i32) -> i32`.",
            canonical_src: r#"pub fn lower_bound(xs: &[i32], target: i32) -> usize {
    let mut lo = 0usize;
    let mut hi = xs.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if xs[mid] < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

pub fn upper_bound(xs: &[i32], target: i32) -> usize {
    let mut lo = 0usize;
    let mut hi = xs.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if xs[mid] <= target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

pub fn count_occurrences_sorted(xs: &[i32], target: i32) -> i32 {
    (upper_bound(xs, target) - lower_bound(xs, target)) as i32
}
"#,
            abi: AbiHarness::SliceI32NoStd,
            falsifier_consumer_src: r#"use haec_std::bin_search::{lower_bound, count_occurrences_sorted};
pub fn solve_slice(xs: &[i32]) -> i32 {
    if xs.is_empty() { return 0; }
    let target = xs[0];
    let tail = &xs[1..];
    (lower_bound(tail, target) as i32) * 10 + count_occurrences_sorted(tail, target)
}
"#,
            reuse_task_a_id: "reuse_bin_search_count",
            reuse_consumer_a_src: r#"use haec_std::bin_search::count_occurrences_sorted;
pub fn solve_slice(xs: &[i32]) -> i32 {
    if xs.is_empty() { return 0; }
    count_occurrences_sorted(&xs[1..], xs[0])
}
"#,
            reuse_task_b_id: "reuse_bin_search_upper",
            reuse_consumer_b_src: r#"use haec_std::bin_search::upper_bound;
pub fn solve_slice(xs: &[i32]) -> i32 {
    if xs.is_empty() { return 0; }
    upper_bound(&xs[1..], xs[0]) as i32
}
"#,
            verify_primary: |p, m, s| {
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(s);
                let mut cases: Vec<Vec<i32>> = vec![vec![], vec![5], vec![3, 1, 2, 3, 3, 3, 5]];
                for _ in 0..20 {
                    let len = rng.gen_range(0..=14);
                    let mut tail: Vec<i32> = (0..len).map(|_| rng.gen_range(-8..=8)).collect();
                    tail.sort();
                    let target = rng.gen_range(-9..=9);
                    let mut v = Vec::with_capacity(len + 1);
                    v.push(target);
                    v.extend(tail);
                    cases.push(v);
                }
                for xs in &cases {
                    let out = p.run_i32_slice_compiled(m, xs)?;
                    let exp = if xs.is_empty() {
                        0
                    } else {
                        let t = xs[0];
                        let tail = &xs[1..];
                        let lb = tail.partition_point(|&x| x < t) as i32;
                        let ub = tail.partition_point(|&x| x <= t) as i32;
                        lb * 10 + (ub - lb)
                    };
                    if out.value != exp {
                        return Ok((false, cases.len()));
                    }
                }
                Ok((true, cases.len()))
            },
            verify_reuse_a: |p, m, s| {
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(s);
                for _ in 0..10 {
                    let len = rng.gen_range(0..=12);
                    let mut tail: Vec<i32> = (0..len).map(|_| rng.gen_range(-4..=4)).collect();
                    tail.sort();
                    let t = rng.gen_range(-5..=5);
                    let mut v = vec![t];
                    v.extend(&tail);
                    let out = p.run_i32_slice_compiled(m, &v)?;
                    let exp = tail.iter().filter(|&&x| x == t).count() as i32;
                    if out.value != exp {
                        return Ok(false);
                    }
                }
                Ok(true)
            },
            verify_reuse_b: |p, m, s| {
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(s);
                for _ in 0..10 {
                    let len = rng.gen_range(0..=12);
                    let mut tail: Vec<i32> = (0..len).map(|_| rng.gen_range(-4..=4)).collect();
                    tail.sort();
                    let t = rng.gen_range(-5..=5);
                    let mut v = vec![t];
                    v.extend(&tail);
                    let out = p.run_i32_slice_compiled(m, &v)?;
                    let exp = tail.partition_point(|&x| x <= t) as i32;
                    if out.value != exp {
                        return Ok(false);
                    }
                }
                Ok(true)
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 3,
            mod_name: "order_stats",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn second_largest(xs: &[i32]) -> i32`, `pub fn second_smallest(xs: &[i32]) -> i32`, and `pub fn majority_candidate(xs: &[i32]) -> i32`.",
            canonical_src: r#"pub fn second_largest(xs: &[i32]) -> i32 {
    let mut first: Option<i32> = None;
    let mut second: Option<i32> = None;
    let mut i = 0usize;
    while i < xs.len() {
        let x = xs[i];
        match first {
            None => first = Some(x),
            Some(f) if x > f => {
                second = first;
                first = Some(x);
            }
            Some(f) if x < f => {
                if match second { None => true, Some(s) => x > s } {
                    second = Some(x);
                }
            }
            _ => {}
        }
        i += 1;
    }
    match second { Some(s) => s, None => i32::MIN }
}

pub fn second_smallest(xs: &[i32]) -> i32 {
    let mut first: Option<i32> = None;
    let mut second: Option<i32> = None;
    let mut i = 0usize;
    while i < xs.len() {
        let x = xs[i];
        match first {
            None => first = Some(x),
            Some(f) if x < f => {
                second = first;
                first = Some(x);
            }
            Some(f) if x > f => {
                if match second { None => true, Some(s) => x < s } {
                    second = Some(x);
                }
            }
            _ => {}
        }
        i += 1;
    }
    match second { Some(s) => s, None => i32::MAX }
}

pub fn majority_candidate(xs: &[i32]) -> i32 {
    if xs.is_empty() {
        return 0;
    }
    let mut cand = xs[0];
    let mut votes = 1i32;
    let mut i = 1usize;
    while i < xs.len() {
        if votes == 0 {
            cand = xs[i];
            votes = 1;
        } else if xs[i] == cand {
            votes += 1;
        } else {
            votes -= 1;
        }
        i += 1;
    }
    let mut cnt = 0usize;
    let mut j = 0usize;
    while j < xs.len() {
        if xs[j] == cand { cnt += 1; }
        j += 1;
    }
    if cnt * 2 > xs.len() { cand } else { 0 }
}
"#,
            abi: AbiHarness::SliceI32NoStd,
            falsifier_consumer_src: r#"use haec_std::order_stats::{second_largest, majority_candidate};
pub fn solve_slice(xs: &[i32]) -> i32 {
    let sl = second_largest(xs);
    let maj = majority_candidate(xs);
    if sl == i32::MIN { maj } else { sl.wrapping_add(maj) }
}
"#,
            reuse_task_a_id: "reuse_order_stats_second_max",
            reuse_consumer_a_src: r#"use haec_std::order_stats::second_largest;
pub fn solve_slice(xs: &[i32]) -> i32 { second_largest(xs) }
"#,
            reuse_task_b_id: "reuse_order_stats_second_min",
            reuse_consumer_b_src: r#"use haec_std::order_stats::second_smallest;
pub fn solve_slice(xs: &[i32]) -> i32 { second_smallest(xs) }
"#,
            verify_primary: |p, m, s| {
                verify_slice_cases(
                    p,
                    m,
                    s,
                    &[&[], &[4, 4, 4], &[2, 2, 1, 2, 3]],
                    20,
                    -6,
                    6,
                    |xs| {
                        let mut uniq: Vec<i32> = xs.to_vec();
                        uniq.sort();
                        uniq.dedup();
                        let sl = if uniq.len() >= 2 {
                            uniq[uniq.len() - 2]
                        } else {
                            i32::MIN
                        };
                        let maj = uniq
                            .iter()
                            .copied()
                            .find(|&v| xs.iter().filter(|&&x| x == v).count() * 2 > xs.len())
                            .unwrap_or(0);
                        if sl == i32::MIN {
                            maj
                        } else {
                            sl.wrapping_add(maj)
                        }
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(
                    verify_slice_cases(
                        p,
                        m,
                        s,
                        &[&[], &[5, 5], &[1, 9, 4, 9]],
                        8,
                        -20,
                        20,
                        |xs| {
                            let mut u: Vec<i32> = xs.to_vec();
                            u.sort();
                            u.dedup();
                            if u.len() >= 2 {
                                u[u.len() - 2]
                            } else {
                                i32::MIN
                            }
                        },
                    )?
                    .0,
                )
            },
            verify_reuse_b: |p, m, s| {
                Ok(
                    verify_slice_cases(
                        p,
                        m,
                        s,
                        &[&[], &[5, 5], &[1, 9, 4, 1]],
                        8,
                        -20,
                        20,
                        |xs| {
                            let mut u: Vec<i32> = xs.to_vec();
                            u.sort();
                            u.dedup();
                            if u.len() >= 2 { u[1] } else { i32::MAX }
                        },
                    )?
                    .0,
                )
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 3,
            mod_name: "two_ptr",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn max_water_container(xs: &[i32]) -> i32` and `pub fn remove_adjacent_dups_len(xs: &[i32]) -> i32`.",
            canonical_src: r#"pub fn max_water_container(xs: &[i32]) -> i32 {
    if xs.len() < 2 {
        return 0;
    }
    let mut lo = 0usize;
    let mut hi = xs.len() - 1;
    let mut best = 0i64;
    while lo < hi {
        let h_lo = if xs[lo] < 0 { 0i64 } else { xs[lo] as i64 };
        let h_hi = if xs[hi] < 0 { 0i64 } else { xs[hi] as i64 };
        let h = if h_lo < h_hi { h_lo } else { h_hi };
        let area = h * ((hi - lo) as i64);
        if area > best { best = area; }
        if h_lo < h_hi { lo += 1; } else { hi -= 1; }
    }
    best.clamp(0, i32::MAX as i64) as i32
}

pub fn remove_adjacent_dups_len(xs: &[i32]) -> i32 {
    if xs.is_empty() {
        return 0;
    }
    let mut kept = 1i32;
    let mut i = 1usize;
    while i < xs.len() {
        if xs[i] != xs[i - 1] { kept += 1; }
        i += 1;
    }
    kept
}
"#,
            abi: AbiHarness::SliceI32NoStd,
            falsifier_consumer_src: r#"use haec_std::two_ptr::{max_water_container, remove_adjacent_dups_len};
pub fn solve_slice(xs: &[i32]) -> i32 {
    max_water_container(xs).saturating_add(remove_adjacent_dups_len(xs))
}
"#,
            reuse_task_a_id: "reuse_two_ptr_water",
            reuse_consumer_a_src: r#"use haec_std::two_ptr::max_water_container;
pub fn solve_slice(xs: &[i32]) -> i32 { max_water_container(xs) }
"#,
            reuse_task_b_id: "reuse_two_ptr_dedup_len",
            reuse_consumer_b_src: r#"use haec_std::two_ptr::remove_adjacent_dups_len;
pub fn solve_slice(xs: &[i32]) -> i32 { remove_adjacent_dups_len(xs) }
"#,
            verify_primary: |p, m, s| {
                verify_slice_cases(
                    p,
                    m,
                    s,
                    &[&[], &[1, 8, 6, 2, 5, 4, 8, 3, 7]],
                    20,
                    0,
                    20,
                    |xs| {
                        let mut best = 0i64;
                        for i in 0..xs.len() {
                            for j in (i + 1)..xs.len() {
                                best = best.max(
                                    (xs[i].max(0).min(xs[j].max(0)) as i64) * ((j - i) as i64),
                                );
                            }
                        }
                        let ded = if xs.is_empty() {
                            0
                        } else {
                            1 + xs.windows(2).filter(|w| w[0] != w[1]).count() as i32
                        };
                        (best as i32).saturating_add(ded)
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(verify_slice_cases(
                    p,
                    m,
                    s,
                    &[&[], &[1, 8, 6, 2, 5, 4, 8, 3, 7]],
                    8,
                    0,
                    20,
                    |xs| {
                        let mut b = 0i64;
                        for i in 0..xs.len() {
                            for j in (i + 1)..xs.len() {
                                b = b.max((xs[i].min(xs[j]) as i64) * ((j - i) as i64));
                            }
                        }
                        b as i32
                    },
                )?
                .0)
            },
            verify_reuse_b: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[2, 2, 3, 3, 2]], 8, 0, 4, |xs| {
                        if xs.is_empty() {
                            0
                        } else {
                            1 + xs.windows(2).filter(|w| w[0] != w[1]).count() as i32
                        }
                    })?
                    .0,
                )
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 3,
            mod_name: "partition_ops",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn count_peaks(xs: &[i32]) -> i32`, `pub fn count_valleys(xs: &[i32]) -> i32`, and `pub fn pivot_count_lt(xs: &[i32], pivot: i32) -> i32`.",
            canonical_src: r#"pub fn count_peaks(xs: &[i32]) -> i32 {
    if xs.len() < 3 { return 0; }
    let mut cnt = 0i32;
    let mut i = 1usize;
    while i + 1 < xs.len() {
        if xs[i] > xs[i - 1] && xs[i] > xs[i + 1] { cnt += 1; }
        i += 1;
    }
    cnt
}

pub fn count_valleys(xs: &[i32]) -> i32 {
    if xs.len() < 3 { return 0; }
    let mut cnt = 0i32;
    let mut i = 1usize;
    while i + 1 < xs.len() {
        if xs[i] < xs[i - 1] && xs[i] < xs[i + 1] { cnt += 1; }
        i += 1;
    }
    cnt
}

pub fn pivot_count_lt(xs: &[i32], pivot: i32) -> i32 {
    let mut cnt = 0i32;
    let mut i = 0usize;
    while i < xs.len() {
        if xs[i] < pivot { cnt += 1; }
        i += 1;
    }
    cnt
}
"#,
            abi: AbiHarness::SliceI32NoStd,
            falsifier_consumer_src: r#"use haec_std::partition_ops::{count_peaks, count_valleys, pivot_count_lt};
pub fn solve_slice(xs: &[i32]) -> i32 {
    count_peaks(xs) * 10 + count_valleys(xs) + pivot_count_lt(xs, 0)
}
"#,
            reuse_task_a_id: "reuse_partition_ops_extrema",
            reuse_consumer_a_src: r#"use haec_std::partition_ops::{count_peaks, count_valleys};
pub fn solve_slice(xs: &[i32]) -> i32 { count_peaks(xs) + count_valleys(xs) }
"#,
            reuse_task_b_id: "reuse_partition_ops_pivot",
            reuse_consumer_b_src: r#"use haec_std::partition_ops::pivot_count_lt;
pub fn solve_slice(xs: &[i32]) -> i32 {
    if xs.is_empty() { 0 } else { pivot_count_lt(&xs[1..], xs[0]) }
}
"#,
            verify_primary: |p, m, s| {
                verify_slice_cases(p, m, s, &[&[], &[1, 3, 2, 0, 4, 1]], 20, -15, 15, |xs| {
                    let pk = xs.windows(3).filter(|w| w[1] > w[0] && w[1] > w[2]).count() as i32;
                    let vl = xs.windows(3).filter(|w| w[1] < w[0] && w[1] < w[2]).count() as i32;
                    let lt = xs.iter().filter(|&&x| x < 0).count() as i32;
                    pk * 10 + vl + lt
                })
            },
            verify_reuse_a: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[1, 5, 2, 0, 4]], 8, -10, 10, |xs| {
                        xs.windows(3)
                            .filter(|w| {
                                (w[1] > w[0] && w[1] > w[2]) || (w[1] < w[0] && w[1] < w[2])
                            })
                            .count() as i32
                    })?
                    .0,
                )
            },
            verify_reuse_b: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[5, 1, 8, 2, 5]], 8, -10, 10, |xs| {
                        if xs.is_empty() {
                            0
                        } else {
                            xs[1..].iter().filter(|&&x| x < xs[0]).count() as i32
                        }
                    })?
                    .0,
                )
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 3,
            mod_name: "seq_match",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn longest_common_prefix_len(a: &[i32], b: &[i32]) -> i32`, `pub fn hamming_distance_i32(a: &[i32], b: &[i32]) -> i32`, and `pub fn is_subsequence_i32(needle: &[i32], hay: &[i32]) -> bool`.",
            canonical_src: r#"pub fn longest_common_prefix_len(a: &[i32], b: &[i32]) -> i32 {
    let n = if a.len() < b.len() { a.len() } else { b.len() };
    let mut i = 0usize;
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i as i32
}

pub fn hamming_distance_i32(a: &[i32], b: &[i32]) -> i32 {
    let n = if a.len() < b.len() { a.len() } else { b.len() };
    let mut diff = 0i32;
    let mut i = 0usize;
    while i < n {
        if a[i] != b[i] { diff += 1; }
        i += 1;
    }
    diff + ((a.len().abs_diff(b.len())) as i32)
}

pub fn is_subsequence_i32(needle: &[i32], hay: &[i32]) -> bool {
    let mut ni = 0usize;
    let mut hi = 0usize;
    while ni < needle.len() && hi < hay.len() {
        if needle[ni] == hay[hi] { ni += 1; }
        hi += 1;
    }
    ni == needle.len()
}
"#,
            abi: AbiHarness::SliceI32NoStd,
            falsifier_consumer_src: r#"use haec_std::seq_match::{longest_common_prefix_len, hamming_distance_i32, is_subsequence_i32};
pub fn solve_slice(xs: &[i32]) -> i32 {
    let mid = xs.len() / 2;
    let a = &xs[..mid];
    let b = &xs[mid..];
    longest_common_prefix_len(a, b) * 10 + hamming_distance_i32(a, b) + if is_subsequence_i32(a, b) { 100 } else { 0 }
}
"#,
            reuse_task_a_id: "reuse_seq_match_lcp",
            reuse_consumer_a_src: r#"use haec_std::seq_match::longest_common_prefix_len;
pub fn solve_slice(xs: &[i32]) -> i32 {
    let mid = xs.len() / 2;
    longest_common_prefix_len(&xs[..mid], &xs[mid..])
}
"#,
            reuse_task_b_id: "reuse_seq_match_subseq",
            reuse_consumer_b_src: r#"use haec_std::seq_match::is_subsequence_i32;
pub fn solve_slice(xs: &[i32]) -> i32 {
    let mid = xs.len() / 2;
    if is_subsequence_i32(&xs[..mid], &xs[mid..]) { 1 } else { 0 }
}
"#,
            verify_primary: |p, m, s| {
                verify_slice_cases(
                    p,
                    m,
                    s,
                    &[&[], &[1, 2, 1, 2], &[1, 2, 3, 1, 2, 4]],
                    20,
                    0,
                    3,
                    |xs| {
                        let mid = xs.len() / 2;
                        let (a, b) = (&xs[..mid], &xs[mid..]);
                        let lcp = a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count() as i32;
                        let ham = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count() as i32
                            + a.len().abs_diff(b.len()) as i32;
                        let mut ni = 0;
                        for &x in b {
                            if ni < a.len() && a[ni] == x {
                                ni += 1;
                            }
                        }
                        lcp * 10 + ham + if ni == a.len() { 100 } else { 0 }
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[1, 2, 1, 2]], 8, 0, 3, |xs| {
                        let mid = xs.len() / 2;
                        xs[..mid]
                            .iter()
                            .zip(xs[mid..].iter())
                            .take_while(|(x, y)| x == y)
                            .count() as i32
                    })?
                    .0,
                )
            },
            verify_reuse_b: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[1, 2, 0, 1, 2]], 8, 0, 3, |xs| {
                        let mid = xs.len() / 2;
                        let (a, b) = (&xs[..mid], &xs[mid..]);
                        let mut ni = 0;
                        for &x in b {
                            if ni < a.len() && a[ni] == x {
                                ni += 1;
                            }
                        }
                        i32::from(ni == a.len())
                    })?
                    .0,
                )
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 3,
            mod_name: "digit_ops",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn digit_sum_u32(n: u32) -> i32`, `pub fn reverse_digits_u32(n: u32) -> u32`, and `pub fn digital_root_u32(n: u32) -> i32`.",
            canonical_src: r#"pub fn digit_sum_u32(mut n: u32) -> i32 {
    let mut s = 0i32;
    while n > 0 {
        s += (n % 10) as i32;
        n /= 10;
    }
    s
}

pub fn reverse_digits_u32(mut n: u32) -> u32 {
    let mut rev = 0u64;
    while n > 0 {
        rev = rev * 10 + (n % 10) as u64;
        n /= 10;
    }
    if rev > u32::MAX as u64 { u32::MAX } else { rev as u32 }
}

pub fn digital_root_u32(n: u32) -> i32 {
    if n == 0 {
        0
    } else {
        (1 + (n - 1) % 9) as i32
    }
}
"#,
            abi: AbiHarness::Scalar4NoStd,
            falsifier_consumer_src: r#"use haec_std::digit_ops::{digit_sum_u32, reverse_digits_u32, digital_root_u32};
pub fn solve(a: i32, b: i32, c: i32, _d: i32) -> i32 {
    let na = a.unsigned_abs() % 100_000;
    let nb = b.unsigned_abs() % 10_000;
    let nc = c.unsigned_abs();
    digit_sum_u32(na) + (reverse_digits_u32(nb) as i32) + digital_root_u32(nc)
}
"#,
            reuse_task_a_id: "reuse_digit_ops_palindrome",
            reuse_consumer_a_src: r#"use haec_std::digit_ops::reverse_digits_u32;
pub fn solve(a: i32, _b: i32, _c: i32, _d: i32) -> i32 {
    if a < 0 { return 0; }
    let u = (a as u32) % 100_000;
    if reverse_digits_u32(u) == u { 1 } else { 0 }
}
"#,
            reuse_task_b_id: "reuse_digit_ops_root_sum",
            reuse_consumer_b_src: r#"use haec_std::digit_ops::{digit_sum_u32, digital_root_u32};
pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 {
    digit_sum_u32(a.unsigned_abs()) + digital_root_u32(b.unsigned_abs())
}
"#,
            verify_primary: |p, m, s| {
                let dsum = |mut n: u32| {
                    let mut r = 0i32;
                    while n > 0 {
                        r += (n % 10) as i32;
                        n /= 10;
                    }
                    r
                };
                let drev = |mut n: u32| {
                    let mut r = 0u64;
                    while n > 0 {
                        r = r * 10 + (n % 10) as u64;
                        n /= 10;
                    }
                    r as i32
                };
                verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(0, 0, 0, 0), (12345, 1200, 999, 0), (i32::MIN, 5432, -1, 0)],
                    20,
                    -100_000,
                    100_000,
                    |a, b, c, _| {
                        let na = a.unsigned_abs() % 100_000;
                        let nb = b.unsigned_abs() % 10_000;
                        let nc = c.unsigned_abs();
                        let dr = if nc == 0 {
                            0
                        } else {
                            (1 + (nc - 1) % 9) as i32
                        };
                        dsum(na) + drev(nb) + dr
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(-11, 0, 0, 0), (12321, 0, 0, 0), (1234, 0, 0, 0)],
                    8,
                    -50,
                    5000,
                    |a, _, _, _| {
                        if a < 0 {
                            0
                        } else {
                            let u = (a as u32) % 100_000;
                            let mut x = u;
                            let mut r = 0u32;
                            while x > 0 {
                                r = r * 10 + x % 10;
                                x /= 10;
                            }
                            i32::from(r == u)
                        }
                    },
                )?
                .0)
            },
            verify_reuse_b: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(987, 987, 0, 0), (0, 0, 0, 0)],
                    8,
                    -5000,
                    5000,
                    |a, b, _, _| {
                        let mut x = a.unsigned_abs();
                        let mut ds = 0i32;
                        while x > 0 {
                            ds += (x % 10) as i32;
                            x /= 10;
                        }
                        let y = b.unsigned_abs();
                        let dr = if y == 0 { 0 } else { (1 + (y - 1) % 9) as i32 };
                        ds + dr
                    },
                )?
                .0)
            },
        },
    ]
}
