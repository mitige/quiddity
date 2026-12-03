//! `haec_std` generation 5 module blueprints (6 modules).

use marrow_systemizer::AbiHarness;

use crate::loop2::HaecStdModuleBlueprint;
use crate::loop2::verify_scalar4_cases;

pub(super) fn generation_5() -> Vec<HaecStdModuleBlueprint> {
    vec![
        HaecStdModuleBlueprint {
            gen_slot: 5,
            mod_name: "grid_index",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn row_major_idx(r: i32, c: i32, cols: i32) -> i32`, `pub fn manhattan_dist(r1: i32, c1: i32, r2: i32, c2: i32) -> i32`, and `pub fn chebyshev_dist(r1: i32, c1: i32, r2: i32, c2: i32) -> i32`.",
            canonical_src: r#"pub fn row_major_idx(r: i32, c: i32, cols: i32) -> i32 {
    if r < 0 || c < 0 || cols <= 0 || c >= cols {
        return -1;
    }
    let idx = (r as i64) * (cols as i64) + (c as i64);
    if idx > i32::MAX as i64 { -1 } else { idx as i32 }
}

pub fn manhattan_dist(r1: i32, c1: i32, r2: i32, c2: i32) -> i32 {
    let dr = ((r1 as i64) - (r2 as i64)).abs();
    let dc = ((c1 as i64) - (c2 as i64)).abs();
    let s = dr + dc;
    if s > i32::MAX as i64 { i32::MAX } else { s as i32 }
}

pub fn chebyshev_dist(r1: i32, c1: i32, r2: i32, c2: i32) -> i32 {
    let dr = ((r1 as i64) - (r2 as i64)).abs();
    let dc = ((c1 as i64) - (c2 as i64)).abs();
    let m = if dr > dc { dr } else { dc };
    if m > i32::MAX as i64 { i32::MAX } else { m as i32 }
}
"#,
            abi: AbiHarness::Scalar4NoStd,
            falsifier_consumer_src: r#"use haec_std::grid_index::{row_major_idx, manhattan_dist, chebyshev_dist};
pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {
    row_major_idx(a, b, 10)
        .wrapping_add(manhattan_dist(a, b, c, d))
        .wrapping_add(chebyshev_dist(a, b, c, d))
}
"#,
            reuse_task_a_id: "reuse_grid_index_l1",
            reuse_consumer_a_src: r#"use haec_std::grid_index::manhattan_dist;
pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 { manhattan_dist(a, b, c, d) }
"#,
            reuse_task_b_id: "reuse_grid_index_linf",
            reuse_consumer_b_src: r#"use haec_std::grid_index::chebyshev_dist;
pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 { chebyshev_dist(a, b, c, d) }
"#,
            verify_primary: |p, m, s| {
                verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(2, 5, 0, 0), (-1, 3, 4, 5), (0, 12, 1, 1)],
                    20,
                    -20,
                    20,
                    |a, b, c, d| {
                        let idx = if a < 0 || b < 0 || b >= 10 {
                            -1
                        } else {
                            a * 10 + b
                        };
                        let dr = (a as i64 - c as i64).abs();
                        let dc = (b as i64 - d as i64).abs();
                        idx.wrapping_add((dr + dc) as i32)
                            .wrapping_add(dr.max(dc) as i32)
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(
                    verify_scalar4_cases(p, m, s, &[(1, 2, 4, 6)], 8, -50, 50, |a, b, c, d| {
                        ((a as i64 - c as i64).abs() + (b as i64 - d as i64).abs()) as i32
                    })?
                    .0,
                )
            },
            verify_reuse_b: |p, m, s| {
                Ok(
                    verify_scalar4_cases(p, m, s, &[(1, 2, 4, 6)], 8, -50, 50, |a, b, c, d| {
                        (a as i64 - c as i64).abs().max((b as i64 - d as i64).abs()) as i32
                    })?
                    .0,
                )
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 5,
            mod_name: "interval_ops",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn intervals_overlap(a0: i32, a1: i32, b0: i32, b1: i32) -> bool`, `pub fn overlap_len(a0: i32, a1: i32, b0: i32, b1: i32) -> i32`, and `pub fn merged_span_two(a0: i32, a1: i32, b0: i32, b1: i32) -> i32`.",
            canonical_src: r#"pub fn intervals_overlap(a0: i32, a1: i32, b0: i32, b1: i32) -> bool {
    overlap_len(a0, a1, b0, b1) > 0
}

pub fn overlap_len(a0: i32, a1: i32, b0: i32, b1: i32) -> i32 {
    let al = (a0 as i64).min(a1 as i64);
    let ah = (a0 as i64).max(a1 as i64);
    let bl = (b0 as i64).min(b1 as i64);
    let bh = (b0 as i64).max(b1 as i64);
    let lo = al.max(bl);
    let hi = ah.min(bh);
    if hi > lo { (hi - lo).min(i32::MAX as i64) as i32 } else { 0 }
}

pub fn merged_span_two(a0: i32, a1: i32, b0: i32, b1: i32) -> i32 {
    let al = (a0 as i64).min(a1 as i64);
    let ah = (a0 as i64).max(a1 as i64);
    let bl = (b0 as i64).min(b1 as i64);
    let bh = (b0 as i64).max(b1 as i64);
    let union = (ah - al) + (bh - bl) - (overlap_len(a0, a1, b0, b1) as i64);
    union.clamp(0, i32::MAX as i64) as i32
}
"#,
            abi: AbiHarness::Scalar4NoStd,
            falsifier_consumer_src: r#"use haec_std::interval_ops::{intervals_overlap, overlap_len, merged_span_two};
pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {
    overlap_len(a, b, c, d) * 10 + merged_span_two(a, b, c, d) + if intervals_overlap(a, b, c, d) { 1 } else { 0 }
}
"#,
            reuse_task_a_id: "reuse_interval_ops_len",
            reuse_consumer_a_src: r#"use haec_std::interval_ops::overlap_len;
pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 { overlap_len(a, b, c, d) }
"#,
            reuse_task_b_id: "reuse_interval_ops_union",
            reuse_consumer_b_src: r#"use haec_std::interval_ops::merged_span_two;
pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 { merged_span_two(a, b, c, d) }
"#,
            verify_primary: |p, m, s| {
                verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(0, 10, 5, 15), (0, 3, 5, 8), (10, 2, 8, 4)],
                    20,
                    -200,
                    200,
                    |a, b, c, d| {
                        let (al, ah) = ((a as i64).min(b as i64), (a as i64).max(b as i64));
                        let (bl, bh) = ((c as i64).min(d as i64), (c as i64).max(d as i64));
                        let ov = (ah.min(bh) - al.max(bl)).max(0);
                        let un = (ah - al) + (bh - bl) - ov;
                        (ov as i32) * 10 + (un as i32) + i32::from(ov > 0)
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(
                    verify_scalar4_cases(p, m, s, &[(0, 10, 4, 7)], 8, -100, 100, |a, b, c, d| {
                        let (al, ah) = (a.min(b) as i64, a.max(b) as i64);
                        let (bl, bh) = (c.min(d) as i64, c.max(d) as i64);
                        (ah.min(bh) - al.max(bl)).max(0) as i32
                    })?
                    .0,
                )
            },
            verify_reuse_b: |p, m, s| {
                Ok(
                    verify_scalar4_cases(
                        p,
                        m,
                        s,
                        &[(0, 10, 5, 15)],
                        8,
                        -100,
                        100,
                        |a, b, c, d| {
                            let (al, ah) = (a.min(b) as i64, a.max(b) as i64);
                            let (bl, bh) = (c.min(d) as i64, c.max(d) as i64);
                            let ov = (ah.min(bh) - al.max(bl)).max(0);
                            ((ah - al) + (bh - bl) - ov) as i32
                        },
                    )?
                    .0,
                )
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 5,
            mod_name: "rect_geom",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn rect_area_i32(x0: i32, y0: i32, x1: i32, y1: i32) -> i32` and `pub fn point_in_rect(px: i32, py: i32, x0: i32, y0: i32, x1: i32, y1: i32) -> bool`.",
            canonical_src: r#"pub fn rect_area_i32(x0: i32, y0: i32, x1: i32, y1: i32) -> i32 {
    let w = ((x1 as i64) - (x0 as i64)).abs();
    let h = ((y1 as i64) - (y0 as i64)).abs();
    let a = w.saturating_mul(h);
    if a > i32::MAX as i64 { i32::MAX } else { a as i32 }
}

pub fn point_in_rect(px: i32, py: i32, x0: i32, y0: i32, x1: i32, y1: i32) -> bool {
    let xl = if x0 <= x1 { x0 } else { x1 };
    let xh = if x0 <= x1 { x1 } else { x0 };
    let yl = if y0 <= y1 { y0 } else { y1 };
    let yh = if y0 <= y1 { y1 } else { y0 };
    px >= xl && px <= xh && py >= yl && py <= yh
}
"#,
            abi: AbiHarness::Scalar4NoStd,
            falsifier_consumer_src: r#"use haec_std::rect_geom::{rect_area_i32, point_in_rect};
pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {
    rect_area_i32(a, b, c, d).saturating_add(if point_in_rect(0, 0, a, b, c, d) { 1 } else { 0 })
}
"#,
            reuse_task_a_id: "reuse_rect_geom_area",
            reuse_consumer_a_src: r#"use haec_std::rect_geom::rect_area_i32;
pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 { rect_area_i32(a, b, c, d) }
"#,
            reuse_task_b_id: "reuse_rect_geom_origin",
            reuse_consumer_b_src: r#"use haec_std::rect_geom::point_in_rect;
pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 { if point_in_rect(0, 0, a, b, c, d) { 1 } else { 0 } }
"#,
            verify_primary: |p, m, s| {
                verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(-2, -3, 4, 5), (1, 1, 5, 5), (0, 0, 0, 0)],
                    20,
                    -100,
                    100,
                    |a, b, c, d| {
                        let area = ((c as i64 - a as i64).abs() * (d as i64 - b as i64).abs())
                            .min(i32::MAX as i64) as i32;
                        let inside =
                            a.min(c) <= 0 && 0 <= a.max(c) && b.min(d) <= 0 && 0 <= b.max(d);
                        area.saturating_add(i32::from(inside))
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(
                    verify_scalar4_cases(p, m, s, &[(0, 0, 10, 20)], 8, -50, 50, |a, b, c, d| {
                        ((c as i64 - a as i64).abs() * (d as i64 - b as i64).abs()) as i32
                    })?
                    .0,
                )
            },
            verify_reuse_b: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(-1, -1, 1, 1), (1, 1, 2, 2)],
                    8,
                    -20,
                    20,
                    |a, b, c, d| {
                        i32::from(a.min(c) <= 0 && 0 <= a.max(c) && b.min(d) <= 0 && 0 <= b.max(d))
                    },
                )?
                .0)
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 5,
            mod_name: "step_paths",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn fibonacci_mod(n: u32, m: i32) -> i32` and `pub fn tribonacci_mod(n: u32, m: i32) -> i32`.",
            canonical_src: r#"pub fn fibonacci_mod(n: u32, m: i32) -> i32 {
    if m <= 1 { return 0; }
    if n == 0 { return 0; }
    if n == 1 { return 1 % m; }
    let m64 = m as i64;
    let mut a = 0i64;
    let mut b = 1i64;
    let mut i = 1u32;
    while i < n {
        let nxt = (a + b) % m64;
        a = b;
        b = nxt;
        i += 1;
    }
    b as i32
}

pub fn tribonacci_mod(n: u32, m: i32) -> i32 {
    if m <= 1 { return 0; }
    if n == 0 { return 0; }
    if n == 1 || n == 2 { return 1 % m; }
    let m64 = m as i64;
    let mut a = 0i64;
    let mut b = 1i64;
    let mut c = 1i64;
    let mut i = 2u32;
    while i < n {
        let nxt = (a + b + c) % m64;
        a = b;
        b = c;
        c = nxt;
        i += 1;
    }
    c as i32
}
"#,
            abi: AbiHarness::Scalar4NoStd,
            falsifier_consumer_src: r#"use haec_std::step_paths::{fibonacci_mod, tribonacci_mod};
pub fn solve(a: i32, b: i32, c: i32, _d: i32) -> i32 {
    let m = (c.unsigned_abs() % 997) as i32 + 2;
    (fibonacci_mod(a.unsigned_abs() % 64, m) + tribonacci_mod(b.unsigned_abs() % 64, m)) % m
}
"#,
            reuse_task_a_id: "reuse_step_paths_fib",
            reuse_consumer_a_src: r#"use haec_std::step_paths::fibonacci_mod;
pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 {
    let m = (b.unsigned_abs() % 997) as i32 + 2;
    fibonacci_mod(a.unsigned_abs() % 64, m)
}
"#,
            reuse_task_b_id: "reuse_step_paths_trib",
            reuse_consumer_b_src: r#"use haec_std::step_paths::tribonacci_mod;
pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 {
    let m = (b.unsigned_abs() % 997) as i32 + 2;
    tribonacci_mod(a.unsigned_abs() % 64, m)
}
"#,
            verify_primary: |p, m, s| {
                let fib = |n: u32, md: i64| {
                    if n == 0 {
                        return 0;
                    }
                    let (mut a, mut b) = (0i64, 1i64);
                    for _ in 1..n {
                        let t = (a + b) % md;
                        a = b;
                        b = t;
                    }
                    b
                };
                let trib = |n: u32, md: i64| {
                    if n == 0 {
                        return 0;
                    }
                    if n <= 2 {
                        return 1 % md;
                    }
                    let (mut a, mut b, mut c) = (0i64, 1i64, 1i64);
                    for _ in 2..n {
                        let t = (a + b + c) % md;
                        a = b;
                        b = c;
                        c = t;
                    }
                    c
                };
                verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(0, 0, 10, 0), (10, 10, 100, 0)],
                    20,
                    -200,
                    200,
                    |a, b, c, _| {
                        let md = ((c.unsigned_abs() % 997) + 2) as i64;
                        ((fib(a.unsigned_abs() % 64, md) + trib(b.unsigned_abs() % 64, md)) % md)
                            as i32
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(10, 1000, 0, 0), (0, 7, 0, 0)],
                    8,
                    -200,
                    200,
                    |a, b, _, _| {
                        let md = ((b.unsigned_abs() % 997) + 2) as i64;
                        let n = a.unsigned_abs() % 64;
                        if n == 0 {
                            0
                        } else {
                            let (mut x, mut y) = (0i64, 1i64);
                            for _ in 1..n {
                                let t = (x + y) % md;
                                x = y;
                                y = t;
                            }
                            y as i32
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
                    &[(5, 1000, 0, 0), (0, 7, 0, 0)],
                    8,
                    -200,
                    200,
                    |a, b, _, _| {
                        let md = ((b.unsigned_abs() % 997) + 2) as i64;
                        let n = a.unsigned_abs() % 64;
                        if n == 0 {
                            0
                        } else if n <= 2 {
                            (1 % md) as i32
                        } else {
                            let (mut x, mut y, mut z) = (0i64, 1i64, 1i64);
                            for _ in 2..n {
                                let t = (x + y + z) % md;
                                x = y;
                                y = z;
                                z = t;
                            }
                            z as i32
                        }
                    },
                )?
                .0)
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 5,
            mod_name: "combinatorics",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn n_choose_k_u64(n: u32, k: u32) -> u64` and `pub fn catalan_small(n: u32) -> i32`.",
            canonical_src: r#"pub fn n_choose_k_u64(n: u32, k: u32) -> u64 {
    if k > n { return 0; }
    let r = if k < n - k { k } else { n - k };
    let mut num = 1u64;
    let mut i = 1u64;
    while i <= r as u64 {
        num = num.saturating_mul((n as u64) - (r as u64) + i) / i;
        i += 1;
    }
    num
}

pub fn catalan_small(n: u32) -> i32 {
    if n > 15 { return 0; }
    (n_choose_k_u64(2 * n, n) / ((n as u64) + 1)) as i32
}
"#,
            abi: AbiHarness::Scalar4NoStd,
            falsifier_consumer_src: r#"use haec_std::combinatorics::{n_choose_k_u64, catalan_small};
pub fn solve(a: i32, b: i32, c: i32, _d: i32) -> i32 {
    let n = a.unsigned_abs() % 18;
    let k = b.unsigned_abs() % 18;
    let cn = c.unsigned_abs() % 12;
    (n_choose_k_u64(n, k) as i32).wrapping_add(catalan_small(cn))
}
"#,
            reuse_task_a_id: "reuse_combinatorics_binom",
            reuse_consumer_a_src: r#"use haec_std::combinatorics::n_choose_k_u64;
pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 {
    n_choose_k_u64(a.unsigned_abs() % 20, b.unsigned_abs() % 20) as i32
}
"#,
            reuse_task_b_id: "reuse_combinatorics_catalan",
            reuse_consumer_b_src: r#"use haec_std::combinatorics::catalan_small;
pub fn solve(a: i32, _b: i32, _c: i32, _d: i32) -> i32 {
    catalan_small(a.unsigned_abs() % 13)
}
"#,
            verify_primary: |p, m, s| {
                let cnk = |n: u32, k: u32| -> u64 {
                    if k > n {
                        return 0;
                    }
                    let r = k.min(n - k) as u64;
                    let mut acc = 1u64;
                    for i in 1..=r {
                        acc = acc * (n as u64 - r + i) / i;
                    }
                    acc
                };
                verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(5, 2, 4, 0), (0, 0, 0, 0), (3, 7, 5, 0)],
                    20,
                    -100,
                    100,
                    |a, b, c, _| {
                        let (n, k, cn) = (
                            a.unsigned_abs() % 18,
                            b.unsigned_abs() % 18,
                            c.unsigned_abs() % 12,
                        );
                        (cnk(n, k) as i32).wrapping_add((cnk(2 * cn, cn) / (cn as u64 + 1)) as i32)
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                let cnk = |n: u32, k: u32| -> u64 {
                    if k > n {
                        return 0;
                    }
                    let r = k.min(n - k) as u64;
                    let mut acc = 1u64;
                    for i in 1..=r {
                        acc = acc * (n as u64 - r + i) / i;
                    }
                    acc
                };
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(6, 3, 0, 0), (4, 9, 0, 0)],
                    8,
                    -50,
                    50,
                    |a, b, _, _| cnk(a.unsigned_abs() % 20, b.unsigned_abs() % 20) as i32,
                )?
                .0)
            },
            verify_reuse_b: |p, m, s| {
                let cnk = |n: u32, k: u32| -> u64 {
                    let r = k.min(n - k) as u64;
                    let mut acc = 1u64;
                    for i in 1..=r {
                        acc = acc * (n as u64 - r + i) / i;
                    }
                    acc
                };
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(0, 0, 0, 0), (4, 0, 0, 0), (6, 0, 0, 0)],
                    8,
                    -30,
                    30,
                    |a, _, _, _| {
                        let cn = a.unsigned_abs() % 13;
                        (cnk(2 * cn, cn) / (cn as u64 + 1)) as i32
                    },
                )?
                .0)
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 5,
            mod_name: "modular_inv",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn mod_inv_coprime(a: i32, m: i32) -> i32` returning the modular inverse in `[0, m)` or `-1` if not invertible.",
            canonical_src: r#"pub fn mod_inv_coprime(a: i32, m: i32) -> i32 {
    if m <= 1 { return -1; }
    let m64 = m as i64;
    let mut t = 0i64;
    let mut new_t = 1i64;
    let mut r = m64;
    let mut new_r = (a as i64).rem_euclid(m64);
    while new_r != 0 {
        let q = r / new_r;
        let tmp_t = t - q * new_t;
        t = new_t;
        new_t = tmp_t;
        let tmp_r = r - q * new_r;
        r = new_r;
        new_r = tmp_r;
    }
    if r != 1 {
        return -1;
    }
    if t < 0 { t += m64; }
    t as i32
}
"#,
            abi: AbiHarness::Scalar4NoStd,
            falsifier_consumer_src: r#"use haec_std::modular_inv::mod_inv_coprime;
pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 {
    let m = (b.unsigned_abs() % 500) as i32 + 2;
    let inv = mod_inv_coprime(a, m);
    if inv < 0 { -1 } else { (((a as i64).rem_euclid(m as i64) * (inv as i64)) % (m as i64)) as i32 + inv * 10 }
}
"#,
            reuse_task_a_id: "reuse_modular_inv_direct",
            reuse_consumer_a_src: r#"use haec_std::modular_inv::mod_inv_coprime;
pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 {
    let m = (b.unsigned_abs() % 200) as i32 + 2;
    mod_inv_coprime(a, m)
}
"#,
            reuse_task_b_id: "reuse_modular_inv_div",
            reuse_consumer_b_src: r#"use haec_std::modular_inv::mod_inv_coprime;
pub fn solve(a: i32, b: i32, c: i32, _d: i32) -> i32 {
    let m = (c.unsigned_abs() % 197) as i32 + 2;
    let inv = mod_inv_coprime(b, m);
    if inv < 0 { -1 } else { (((a as i64).rem_euclid(m as i64) * (inv as i64)) % (m as i64)) as i32 }
}
"#,
            verify_primary: |p, m, s| {
                let minv = |a: i32, md: i64| -> i32 {
                    let am = (a as i64).rem_euclid(md);
                    (0..md)
                        .find(|&x| (am * x) % md == 1)
                        .map(|x| x as i32)
                        .unwrap_or(-1)
                };
                verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(3, 11, 0, 0), (4, 6, 0, 0), (-5, 17, 0, 0)],
                    20,
                    -1000,
                    1000,
                    |a, b, _, _| {
                        let md = ((b.unsigned_abs() % 500) + 2) as i64;
                        let inv = minv(a, md);
                        if inv < 0 { -1 } else { 1 + inv * 10 }
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(3, 11, 0, 0), (2, 4, 0, 0)],
                    8,
                    -200,
                    200,
                    |a, b, _, _| {
                        let md = ((b.unsigned_abs() % 200) + 2) as i64;
                        let am = (a as i64).rem_euclid(md);
                        (0..md)
                            .find(|&x| (am * x) % md == 1)
                            .map(|x| x as i32)
                            .unwrap_or(-1)
                    },
                )?
                .0)
            },
            verify_reuse_b: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(10, 3, 11, 0), (5, 2, 4, 0)],
                    8,
                    -200,
                    200,
                    |a, b, c, _| {
                        let md = ((c.unsigned_abs() % 197) + 2) as i64;
                        let bm = (b as i64).rem_euclid(md);
                        match (0..md).find(|&x| (bm * x) % md == 1) {
                            Some(inv) => (((a as i64).rem_euclid(md) * inv) % md) as i32,
                            None => -1,
                        }
                    },
                )?
                .0)
            },
        },
    ]
}
