//! `haec_std` generation 6 module blueprints (6 modules).

use marrow_systemizer::AbiHarness;

use crate::loop2::HaecStdModuleBlueprint;
use crate::loop2::{verify_scalar4_cases, verify_slice_cases};

pub(super) fn generation_6() -> Vec<HaecStdModuleBlueprint> {
    vec![
        HaecStdModuleBlueprint {
            gen_slot: 6,
            mod_name: "checksums",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn fnv1a_32(bytes: &[u8]) -> u32`, `pub fn adler32_bytes(bytes: &[u8]) -> u32`, and `pub fn xor_fold_bytes(bytes: &[u8]) -> u8`.",
            canonical_src: r#"pub fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h = 0x811c_9dc5u32;
    let mut i = 0usize;
    while i < bytes.len() {
        h ^= bytes[i] as u32;
        h = h.wrapping_mul(0x0100_0193);
        i += 1;
    }
    h
}

pub fn adler32_bytes(bytes: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    let mut i = 0usize;
    while i < bytes.len() {
        a = (a + bytes[i] as u32) % 65521;
        b = (b + a) % 65521;
        i += 1;
    }
    (b << 16) | a
}

pub fn xor_fold_bytes(bytes: &[u8]) -> u8 {
    let mut acc = 0u8;
    let mut i = 0usize;
    while i < bytes.len() {
        acc ^= bytes[i];
        i += 1;
    }
    acc
}
"#,
            abi: AbiHarness::SliceI32NoStd,
            falsifier_consumer_src: r#"use haec_std::checksums::{fnv1a_32, adler32_bytes, xor_fold_bytes};
pub fn solve_slice(xs: &[i32]) -> i32 {
    let mut buf = [0u8; 64];
    let n = if xs.len() > 64 { 64 } else { xs.len() };
    let mut i = 0usize;
    while i < n { buf[i] = (xs[i] & 0xFF) as u8; i += 1; }
    let s = &buf[..n];
    (fnv1a_32(s) ^ adler32_bytes(s) ^ (xor_fold_bytes(s) as u32)) as i32
}
"#,
            reuse_task_a_id: "reuse_checksums_fnv",
            reuse_consumer_a_src: r#"use haec_std::checksums::fnv1a_32;
pub fn solve_slice(xs: &[i32]) -> i32 {
    let mut buf = [0u8; 64];
    let n = if xs.len() > 64 { 64 } else { xs.len() };
    let mut i = 0usize;
    while i < n { buf[i] = (xs[i] & 0xFF) as u8; i += 1; }
    fnv1a_32(&buf[..n]) as i32
}
"#,
            reuse_task_b_id: "reuse_checksums_adler",
            reuse_consumer_b_src: r#"use haec_std::checksums::adler32_bytes;
pub fn solve_slice(xs: &[i32]) -> i32 {
    let mut buf = [0u8; 64];
    let n = if xs.len() > 64 { 64 } else { xs.len() };
    let mut i = 0usize;
    while i < n { buf[i] = (xs[i] & 0xFF) as u8; i += 1; }
    adler32_bytes(&buf[..n]) as i32
}
"#,
            verify_primary: |p, m, s| {
                verify_slice_cases(
                    p,
                    m,
                    s,
                    &[&[], &[1, 2, 3, 4], &[65, 66, 67]],
                    20,
                    0,
                    255,
                    |xs| {
                        let bs: Vec<u8> = xs.iter().take(64).map(|&x| (x & 0xFF) as u8).collect();
                        let fnv = bs.iter().fold(0x811c_9dc5u32, |h, &b| {
                            (h ^ b as u32).wrapping_mul(0x0100_0193)
                        });
                        let (mut a, mut b) = (1u32, 0u32);
                        for &x in &bs {
                            a = (a + x as u32) % 65521;
                            b = (b + a) % 65521;
                        }
                        let adl = (b << 16) | a;
                        let xr = bs.iter().fold(0u8, |acc, &x| acc ^ x) as u32;
                        (fnv ^ adl ^ xr) as i32
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[97, 98, 99]], 8, 0, 255, |xs| {
                        xs.iter().take(64).fold(0x811c_9dc5u32, |h, &x| {
                            (h ^ (x & 0xFF) as u32).wrapping_mul(0x0100_0193)
                        }) as i32
                    })?
                    .0,
                )
            },
            verify_reuse_b: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[97, 98, 99]], 8, 0, 255, |xs| {
                        let (mut a, mut b) = (1u32, 0u32);
                        for &x in xs.iter().take(64) {
                            a = (a + (x & 0xFF) as u32) % 65521;
                            b = (b + a) % 65521;
                        }
                        ((b << 16) | a) as i32
                    })?
                    .0,
                )
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 6,
            mod_name: "bit_pack",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn pack_u16_pair(hi: u16, lo: u16) -> u32`, `pub fn unpack_hi_u16(v: u32) -> u16`, `pub fn unpack_lo_u16(v: u32) -> u16`, and `pub fn morton_encode_u16(x: u16, y: u16) -> u32`.",
            canonical_src: r#"pub fn pack_u16_pair(hi: u16, lo: u16) -> u32 {
    ((hi as u32) << 16) | (lo as u32)
}

pub fn unpack_hi_u16(v: u32) -> u16 {
    (v >> 16) as u16
}

pub fn unpack_lo_u16(v: u32) -> u16 {
    (v & 0xFFFF) as u16
}

fn part1by1(mut x: u32) -> u32 {
    x &= 0x0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333;
    x = (x | (x << 1)) & 0x5555_5555;
    x
}

pub fn morton_encode_u16(x: u16, y: u16) -> u32 {
    part1by1(x as u32) | (part1by1(y as u32) << 1)
}
"#,
            abi: AbiHarness::Scalar4NoStd,
            falsifier_consumer_src: r#"use haec_std::bit_pack::{pack_u16_pair, unpack_hi_u16, unpack_lo_u16, morton_encode_u16};
pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 {
    let p = pack_u16_pair((a & 0xFFFF) as u16, (b & 0xFFFF) as u16);
    let m = morton_encode_u16(unpack_hi_u16(p), unpack_lo_u16(p));
    m as i32
}
"#,
            reuse_task_a_id: "reuse_bit_pack_roundtrip",
            reuse_consumer_a_src: r#"use haec_std::bit_pack::{pack_u16_pair, unpack_hi_u16, unpack_lo_u16};
pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 {
    let p = pack_u16_pair((a & 0xFFFF) as u16, (b & 0xFFFF) as u16);
    (unpack_hi_u16(p) as i32) + (unpack_lo_u16(p) as i32)
}
"#,
            reuse_task_b_id: "reuse_bit_pack_morton",
            reuse_consumer_b_src: r#"use haec_std::bit_pack::morton_encode_u16;
pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 {
    morton_encode_u16((a & 0xFF) as u16, (b & 0xFF) as u16) as i32
}
"#,
            verify_primary: |p, m, s| {
                let morton = |x: u16, y: u16| -> u32 {
                    let mut out = 0u32;
                    for i in 0..16 {
                        out |= (((x as u32 >> i) & 1) << (2 * i))
                            | (((y as u32 >> i) & 1) << (2 * i + 1));
                    }
                    out
                };
                verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(0, 0, 0, 0), (1, 1, 0, 0), (0xFF, 0xAA, 0, 0)],
                    20,
                    0,
                    65535,
                    |a, b, _, _| morton((a & 0xFFFF) as u16, (b & 0xFFFF) as u16) as i32,
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(100, 200, 0, 0), (65535, 1, 0, 0)],
                    8,
                    0,
                    65535,
                    |a, b, _, _| (a & 0xFFFF) + (b & 0xFFFF),
                )?
                .0)
            },
            verify_reuse_b: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(3, 5, 0, 0), (0, 1, 0, 0)],
                    8,
                    0,
                    255,
                    |a, b, _, _| {
                        let (x, y) = ((a & 0xFF) as u32, (b & 0xFF) as u32);
                        let mut out = 0u32;
                        for i in 0..8 {
                            out |= (((x >> i) & 1) << (2 * i)) | (((y >> i) & 1) << (2 * i + 1));
                        }
                        out as i32
                    },
                )?
                .0)
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 6,
            mod_name: "ring_math",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn wrap_index(idx: i32, len: i32) -> i32` and `pub fn circular_dist(a: i32, b: i32, len: i32) -> i32`.",
            canonical_src: r#"pub fn wrap_index(idx: i32, len: i32) -> i32 {
    if len <= 0 { return 0; }
    let l = len as i64;
    let r = (idx as i64) % l;
    (if r < 0 { r + l } else { r }) as i32
}

pub fn circular_dist(a: i32, b: i32, len: i32) -> i32 {
    if len <= 0 { return 0; }
    let wa = wrap_index(a, len);
    let wb = wrap_index(b, len);
    let d = (wa - wb).abs();
    let alt = len - d;
    if d < alt { d } else { alt }
}
"#,
            abi: AbiHarness::Scalar4NoStd,
            falsifier_consumer_src: r#"use haec_std::ring_math::{wrap_index, circular_dist};
pub fn solve(a: i32, b: i32, c: i32, _d: i32) -> i32 {
    let len = (c.unsigned_abs() % 100) as i32 + 1;
    wrap_index(a, len) * 100 + circular_dist(a, b, len)
}
"#,
            reuse_task_a_id: "reuse_ring_math_wrap",
            reuse_consumer_a_src: r#"use haec_std::ring_math::wrap_index;
pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 { wrap_index(a, b) }
"#,
            reuse_task_b_id: "reuse_ring_math_dist",
            reuse_consumer_b_src: r#"use haec_std::ring_math::circular_dist;
pub fn solve(a: i32, b: i32, c: i32, _d: i32) -> i32 { circular_dist(a, b, c) }
"#,
            verify_primary: |p, m, s| {
                verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(-1, 1, 10, 0), (0, 9, 10, 0), (i32::MIN, 0, 7, 0)],
                    20,
                    -500,
                    500,
                    |a, b, c, _| {
                        let len = ((c.unsigned_abs() % 100) + 1) as i64;
                        let wa = (a as i64).rem_euclid(len);
                        let wb = (b as i64).rem_euclid(len);
                        let d = (wa - wb).abs();
                        (wa as i32) * 100 + (d.min(len - d) as i32)
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(-3, 5, 0, 0), (7, 0, 0, 0)],
                    8,
                    -100,
                    100,
                    |a, b, _, _| {
                        if b <= 0 {
                            0
                        } else {
                            (a as i64).rem_euclid(b as i64) as i32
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
                    &[(0, 9, 10, 0), (2, 4, 10, 0)],
                    8,
                    -50,
                    50,
                    |a, b, c, _| {
                        if c <= 0 {
                            0
                        } else {
                            let l = c as i64;
                            let d = ((a as i64).rem_euclid(l) - (b as i64).rem_euclid(l)).abs();
                            d.min(l - d) as i32
                        }
                    },
                )?
                .0)
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 6,
            mod_name: "rate_clamp",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn lerp_milli(a: i32, b: i32, t_milli: i32) -> i32` and `pub fn deadband_i32(x: i32, band: i32) -> i32`.",
            canonical_src: r#"pub fn lerp_milli(a: i32, b: i32, t_milli: i32) -> i32 {
    let t = t_milli.clamp(0, 1000) as i64;
    let v = (a as i64) * (1000 - t) + (b as i64) * t;
    (v / 1000).clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

pub fn deadband_i32(x: i32, band: i32) -> i32 {
    let b = if band < 0 { 0i64 } else { band as i64 };
    let xi = x as i64;
    if xi > b {
        (xi - b).clamp(i32::MIN as i64, i32::MAX as i64) as i32
    } else if xi < -b {
        (xi + b).clamp(i32::MIN as i64, i32::MAX as i64) as i32
    } else {
        0
    }
}
"#,
            abi: AbiHarness::Scalar4NoStd,
            falsifier_consumer_src: r#"use haec_std::rate_clamp::{lerp_milli, deadband_i32};
pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {
    deadband_i32(lerp_milli(a, b, c), d)
}
"#,
            reuse_task_a_id: "reuse_rate_clamp_lerp",
            reuse_consumer_a_src: r#"use haec_std::rate_clamp::lerp_milli;
pub fn solve(a: i32, b: i32, c: i32, _d: i32) -> i32 { lerp_milli(a, b, c) }
"#,
            reuse_task_b_id: "reuse_rate_clamp_deadband",
            reuse_consumer_b_src: r#"use haec_std::rate_clamp::deadband_i32;
pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 { deadband_i32(a, b) }
"#,
            verify_primary: |p, m, s| {
                verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(0, 100, 500, 10), (-100, 100, 500, 5), (0, 100, 1500, -5)],
                    20,
                    -2000,
                    2000,
                    |a, b, c, d| {
                        let t = c.clamp(0, 1000) as i64;
                        let lv = ((a as i64) * (1000 - t) + (b as i64) * t) / 1000;
                        let bd = d.max(0) as i64;
                        if lv > bd {
                            (lv - bd) as i32
                        } else if lv < -bd {
                            (lv + bd) as i32
                        } else {
                            0
                        }
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(10, 50, 250, 0), (10, 50, -10, 0)],
                    8,
                    -1000,
                    1000,
                    |a, b, c, _| {
                        let t = c.clamp(0, 1000) as i64;
                        (((a as i64) * (1000 - t) + (b as i64) * t) / 1000) as i32
                    },
                )?
                .0)
            },
            verify_reuse_b: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(15, 10, 0, 0), (-15, 10, 0, 0), (5, 10, 0, 0)],
                    8,
                    -200,
                    200,
                    |a, b, _, _| {
                        let bd = b.max(0) as i64;
                        let x = a as i64;
                        if x > bd {
                            (x - bd) as i32
                        } else if x < -bd {
                            (x + bd) as i32
                        } else {
                            0
                        }
                    },
                )?
                .0)
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 6,
            mod_name: "poly_eval",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn horner_eval_mod(coeffs: &[i32], x: i32, m: i32) -> i32` and `pub fn l1_norm_sat(xs: &[i32]) -> i32`.",
            canonical_src: r#"pub fn horner_eval_mod(coeffs: &[i32], x: i32, m: i32) -> i32 {
    if m <= 1 || coeffs.is_empty() {
        return 0;
    }
    let m64 = m as i64;
    let xm = (x as i64).rem_euclid(m64);
    let mut acc = 0i64;
    let mut i = 0usize;
    while i < coeffs.len() {
        let cm = (coeffs[i] as i64).rem_euclid(m64);
        acc = (acc * xm + cm) % m64;
        i += 1;
    }
    acc as i32
}

pub fn l1_norm_sat(xs: &[i32]) -> i32 {
    let mut acc = 0i64;
    let mut i = 0usize;
    while i < xs.len() {
        acc = acc.saturating_add((xs[i] as i64).abs());
        i += 1;
    }
    acc.clamp(0, i32::MAX as i64) as i32
}
"#,
            abi: AbiHarness::SliceI32NoStd,
            falsifier_consumer_src: r#"use haec_std::poly_eval::{horner_eval_mod, l1_norm_sat};
pub fn solve_slice(xs: &[i32]) -> i32 {
    horner_eval_mod(xs, 3, 997).saturating_add(l1_norm_sat(xs))
}
"#,
            reuse_task_a_id: "reuse_poly_eval_horner",
            reuse_consumer_a_src: r#"use haec_std::poly_eval::horner_eval_mod;
pub fn solve_slice(xs: &[i32]) -> i32 {
    if xs.len() < 2 { 0 } else { horner_eval_mod(&xs[1..], xs[0], 1009) }
}
"#,
            reuse_task_b_id: "reuse_poly_eval_l1",
            reuse_consumer_b_src: r#"use haec_std::poly_eval::l1_norm_sat;
pub fn solve_slice(xs: &[i32]) -> i32 { l1_norm_sat(xs) }
"#,
            verify_primary: |p, m, s| {
                verify_slice_cases(
                    p,
                    m,
                    s,
                    &[&[], &[1, 2, 3], &[-5, 2, -4]],
                    20,
                    -40,
                    40,
                    |xs| {
                        let mut acc = 0i64;
                        for &c in xs {
                            acc = (acc * 3 + (c as i64).rem_euclid(997)) % 997;
                        }
                        let l1: i64 = xs.iter().map(|&x| (x as i64).abs()).sum();
                        (acc as i32).saturating_add(l1 as i32)
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[2, 1, 3, 5]], 8, -20, 20, |xs| {
                        if xs.len() < 2 {
                            return 0;
                        }
                        let xm = (xs[0] as i64).rem_euclid(1009);
                        let mut acc = 0i64;
                        for &c in &xs[1..] {
                            acc = (acc * xm + (c as i64).rem_euclid(1009)) % 1009;
                        }
                        acc as i32
                    })?
                    .0,
                )
            },
            verify_reuse_b: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[-3, 4, -5]], 8, -40, 40, |xs| {
                        xs.iter().map(|&x| (x as i64).abs()).sum::<i64>() as i32
                    })?
                    .0,
                )
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 6,
            mod_name: "vote_ops",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn median3_i32(a: i32, b: i32, c: i32) -> i32` and `pub fn trimmed_sum_drop_extremes(xs: &[i32]) -> i32`.",
            canonical_src: r#"pub fn median3_i32(a: i32, b: i32, c: i32) -> i32 {
    if (a >= b && a <= c) || (a >= c && a <= b) {
        a
    } else if (b >= a && b <= c) || (b >= c && b <= a) {
        b
    } else {
        c
    }
}

pub fn trimmed_sum_drop_extremes(xs: &[i32]) -> i32 {
    if xs.len() <= 2 {
        return 0;
    }
    let mut sum = 0i64;
    let mut lo = xs[0] as i64;
    let mut hi = xs[0] as i64;
    let mut i = 0usize;
    while i < xs.len() {
        let v = xs[i] as i64;
        sum += v;
        if v < lo { lo = v; }
        if v > hi { hi = v; }
        i += 1;
    }
    (sum - lo - hi).clamp(i32::MIN as i64, i32::MAX as i64) as i32
}
"#,
            abi: AbiHarness::SliceI32NoStd,
            falsifier_consumer_src: r#"use haec_std::vote_ops::{median3_i32, trimmed_sum_drop_extremes};
pub fn solve_slice(xs: &[i32]) -> i32 {
    let m3 = if xs.len() >= 3 { median3_i32(xs[0], xs[1], xs[2]) } else { 0 };
    m3.saturating_add(trimmed_sum_drop_extremes(xs))
}
"#,
            reuse_task_a_id: "reuse_vote_ops_trimmed",
            reuse_consumer_a_src: r#"use haec_std::vote_ops::trimmed_sum_drop_extremes;
pub fn solve_slice(xs: &[i32]) -> i32 { trimmed_sum_drop_extremes(xs) }
"#,
            reuse_task_b_id: "reuse_vote_ops_med3",
            reuse_consumer_b_src: r#"use haec_std::vote_ops::median3_i32;
pub fn solve_slice(xs: &[i32]) -> i32 {
    if xs.len() < 3 { 0 } else { median3_i32(xs[0], xs[1], xs[2]) }
}
"#,
            verify_primary: |p, m, s| {
                verify_slice_cases(
                    p,
                    m,
                    s,
                    &[&[], &[1, 2], &[9, 2, 5, 1, 7]],
                    20,
                    -40,
                    40,
                    |xs| {
                        if xs.len() < 3 {
                            return 0;
                        }
                        let mut t3 = [xs[0], xs[1], xs[2]];
                        t3.sort();
                        let sum: i64 = xs.iter().map(|&x| x as i64).sum();
                        let lo = *xs.iter().min().unwrap() as i64;
                        let hi = *xs.iter().max().unwrap() as i64;
                        t3[1].saturating_add((sum - lo - hi) as i32)
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(verify_slice_cases(
                    p,
                    m,
                    s,
                    &[&[], &[1, 2], &[10, 2, 5, 1]],
                    8,
                    -40,
                    40,
                    |xs| {
                        if xs.len() <= 2 {
                            0
                        } else {
                            let s: i64 = xs.iter().map(|&x| x as i64).sum();
                            (s - *xs.iter().min().unwrap() as i64
                                - *xs.iter().max().unwrap() as i64)
                                as i32
                        }
                    },
                )?
                .0)
            },
            verify_reuse_b: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[9, 1, 5]], 8, -40, 40, |xs| {
                        if xs.len() < 3 {
                            0
                        } else {
                            let mut a = [xs[0], xs[1], xs[2]];
                            a.sort();
                            a[1]
                        }
                    })?
                    .0,
                )
            },
        },
    ]
}
