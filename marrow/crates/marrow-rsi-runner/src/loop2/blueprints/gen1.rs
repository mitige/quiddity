//! `haec_std` generation 1 module blueprints (6 modules).

use marrow_systemizer::AbiHarness;

use crate::loop2::HaecStdModuleBlueprint;
use crate::loop2::verify_scalar4_cases;

pub(super) fn generation_1() -> Vec<HaecStdModuleBlueprint> {
    vec![
        HaecStdModuleBlueprint {
            gen_slot: 1,
            mod_name: "bit_ops",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn popcount_u32(x: u32) -> i32`, `pub fn parity_u32(x: u32) -> i32`, `pub fn rotate_left_u32(x: u32, k: u32) -> u32`, and `pub fn lowest_set_bit(x: u32) -> u32`.",
            canonical_src: r#"pub fn popcount_u32(x: u32) -> i32 {
    x.count_ones() as i32
}

pub fn parity_u32(x: u32) -> i32 {
    (x.count_ones() & 1) as i32
}

pub fn rotate_left_u32(x: u32, k: u32) -> u32 {
    x.rotate_left(k & 31)
}

pub fn lowest_set_bit(x: u32) -> u32 {
    x & x.wrapping_neg()
}
"#,
            abi: AbiHarness::Scalar4NoStd,
            falsifier_consumer_src: r#"use haec_std::bit_ops::{popcount_u32, parity_u32, rotate_left_u32, lowest_set_bit};
pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {
    let r = rotate_left_u32(a as u32, (b & 31) as u32);
    let lsb = lowest_set_bit(c as u32);
    popcount_u32(r ^ lsb).wrapping_add(parity_u32(d as u32))
}
"#,
            reuse_task_a_id: "reuse_bit_ops_hamming",
            reuse_consumer_a_src: r#"use haec_std::bit_ops::popcount_u32;
pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 {
    popcount_u32((a as u32) ^ (b as u32))
}
"#,
            reuse_task_b_id: "reuse_bit_ops_parity_rot",
            reuse_consumer_b_src: r#"use haec_std::bit_ops::{parity_u32, rotate_left_u32};
pub fn solve(a: i32, b: i32, c: i32, _d: i32) -> i32 {
    parity_u32(rotate_left_u32(a as u32, (b & 31) as u32) ^ (c as u32))
}
"#,
            verify_primary: |p, m, s| {
                verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(0, 0, 0, 0), (-1, 5, 12, 7), (i32::MIN, 1, 8, -1)],
                    20,
                    -100_000,
                    100_000,
                    |a, b, c, d| {
                        let r = (a as u32).rotate_left((b & 31) as u32);
                        let lsb = (c as u32) & (c as u32).wrapping_neg();
                        ((r ^ lsb).count_ones() as i32)
                            .wrapping_add(((d as u32).count_ones() & 1) as i32)
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(0, -1, 0, 0), (5, 3, 0, 0)],
                    8,
                    -5000,
                    5000,
                    |a, b, _, _| ((a as u32) ^ (b as u32)).count_ones() as i32,
                )?
                .0)
            },
            verify_reuse_b: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(1, 3, 8, 0), (-1, 7, 0, 0)],
                    8,
                    -5000,
                    5000,
                    |a, b, c, _| {
                        (((a as u32).rotate_left((b & 31) as u32) ^ (c as u32)).count_ones() & 1)
                            as i32
                    },
                )?
                .0)
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 1,
            mod_name: "sat_math",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn sat_add_i32(a: i32, b: i32) -> i32`, `pub fn sat_sub_i32(a: i32, b: i32) -> i32`, `pub fn clamp_i32(x: i32, lo: i32, hi: i32) -> i32`, and `pub fn abs_diff_i32(a: i32, b: i32) -> i32`.",
            canonical_src: r#"pub fn sat_add_i32(a: i32, b: i32) -> i32 {
    a.saturating_add(b)
}

pub fn sat_sub_i32(a: i32, b: i32) -> i32 {
    a.saturating_sub(b)
}

pub fn clamp_i32(x: i32, lo: i32, hi: i32) -> i32 {
    let a = if lo <= hi { lo } else { hi };
    let b = if lo <= hi { hi } else { lo };
    if x < a { a } else if x > b { b } else { x }
}

pub fn abs_diff_i32(a: i32, b: i32) -> i32 {
    let diff = (a as i64) - (b as i64);
    let mag = if diff < 0 { -diff } else { diff };
    if mag > i32::MAX as i64 { i32::MAX } else { mag as i32 }
}
"#,
            abi: AbiHarness::Scalar4NoStd,
            falsifier_consumer_src: r#"use haec_std::sat_math::{sat_add_i32, clamp_i32, abs_diff_i32};
pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {
    clamp_i32(sat_add_i32(a, b), c, d).saturating_add(abs_diff_i32(c, d) / 2)
}
"#,
            reuse_task_a_id: "reuse_sat_math_clamp_sum",
            reuse_consumer_a_src: r#"use haec_std::sat_math::{sat_add_i32, clamp_i32};
pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {
    clamp_i32(sat_add_i32(a, b), c, d)
}
"#,
            reuse_task_b_id: "reuse_sat_math_gap",
            reuse_consumer_b_src: r#"use haec_std::sat_math::{sat_sub_i32, abs_diff_i32};
pub fn solve(a: i32, b: i32, c: i32, _d: i32) -> i32 {
    sat_sub_i32(abs_diff_i32(a, b), c)
}
"#,
            verify_primary: |p, m, s| {
                verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[
                        (i32::MAX, 10, -5, 5),
                        (i32::MIN, -10, 10, -10),
                        (0, 0, 0, 0),
                    ],
                    20,
                    -50_000,
                    50_000,
                    |a, b, c, d| {
                        let lo = c.min(d);
                        let hi = c.max(d);
                        let cl = a.saturating_add(b).clamp(lo, hi);
                        let gap = ((c as i64 - d as i64).abs().min(i32::MAX as i64)) as i32;
                        cl.saturating_add(gap / 2)
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(i32::MAX, 5, 10, -10)],
                    8,
                    -2000,
                    2000,
                    |a, b, c, d| a.saturating_add(b).clamp(c.min(d), c.max(d)),
                )?
                .0)
            },
            verify_reuse_b: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(i32::MIN, i32::MAX, 100, 0)],
                    8,
                    -2000,
                    2000,
                    |a, b, c, _| {
                        let g = ((a as i64 - b as i64).abs().min(i32::MAX as i64)) as i32;
                        g.saturating_sub(c)
                    },
                )?
                .0)
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 1,
            mod_name: "num_theory",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn gcd_i32(a: i32, b: i32) -> i32`, `pub fn lcm_i32(a: i32, b: i32) -> i32`, `pub fn is_coprime(a: i32, b: i32) -> bool`, and `pub fn div_ceil_i32(a: i32, b: i32) -> i32`.",
            canonical_src: r#"pub fn gcd_i32(a: i32, b: i32) -> i32 {
    let mut x = a.unsigned_abs();
    let mut y = b.unsigned_abs();
    while y != 0 {
        let t = x % y;
        x = y;
        y = t;
    }
    if x > i32::MAX as u32 { i32::MAX } else { x as i32 }
}

pub fn lcm_i32(a: i32, b: i32) -> i32 {
    let x = a.unsigned_abs() as u64;
    let y = b.unsigned_abs() as u64;
    if x == 0 || y == 0 {
        return 0;
    }
    let g = gcd_i32(a, b) as u64;
    let res = (x / g).saturating_mul(y);
    if res > i32::MAX as u64 { i32::MAX } else { res as i32 }
}

pub fn is_coprime(a: i32, b: i32) -> bool {
    gcd_i32(a, b) == 1
}

pub fn div_ceil_i32(a: i32, b: i32) -> i32 {
    if b == 0 {
        return 0;
    }
    let num = a as i64;
    let den = b as i64;
    let q = num / den;
    let r = num % den;
    let ans = if r != 0 && ((num > 0) == (den > 0)) { q + 1 } else { q };
    ans.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}
"#,
            abi: AbiHarness::Scalar4NoStd,
            falsifier_consumer_src: r#"use haec_std::num_theory::{gcd_i32, lcm_i32, is_coprime, div_ceil_i32};
pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {
    let g = gcd_i32(a, b);
    let l = lcm_i32(a % 97, b % 89);
    let cp = if is_coprime(a, b) { 1 } else { 0 };
    g.wrapping_add(l).wrapping_add(cp).wrapping_add(div_ceil_i32(c, d))
}
"#,
            reuse_task_a_id: "reuse_num_theory_gcd3",
            reuse_consumer_a_src: r#"use haec_std::num_theory::gcd_i32;
pub fn solve(a: i32, b: i32, c: i32, _d: i32) -> i32 {
    gcd_i32(gcd_i32(a, b), c)
}
"#,
            reuse_task_b_id: "reuse_num_theory_lcm_coprime",
            reuse_consumer_b_src: r#"use haec_std::num_theory::{lcm_i32, is_coprime};
pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 {
    let base = lcm_i32(a % 100, b % 100);
    if is_coprime(a, b) { base.wrapping_add(1) } else { base }
}
"#,
            verify_primary: |p, m, s| {
                let gcd_f = |a: i32, b: i32| -> i32 {
                    let mut x = a.unsigned_abs();
                    let mut y = b.unsigned_abs();
                    while y != 0 {
                        let t = x % y;
                        x = y;
                        y = t;
                    }
                    x.min(i32::MAX as u32) as i32
                };
                verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(48, 18, 7, 3), (i32::MIN, 0, -7, 3), (13, 17, 10, 0)],
                    20,
                    -2000,
                    2000,
                    |a, b, c, d| {
                        let g = gcd_f(a, b);
                        let x = (a % 97).unsigned_abs() as u64;
                        let y = (b % 89).unsigned_abs() as u64;
                        let l = if x == 0 || y == 0 {
                            0
                        } else {
                            ((x / gcd_f(a % 97, b % 89) as u64) * y).min(i32::MAX as u64) as i32
                        };
                        let cp = i32::from(g == 1);
                        let dc = if d == 0 {
                            0
                        } else {
                            let (num, den) = (c as i64, d as i64);
                            let (q, r) = (num / den, num % den);
                            let ans = if r != 0 && ((num > 0) == (den > 0)) {
                                q + 1
                            } else {
                                q
                            };
                            ans.clamp(i32::MIN as i64, i32::MAX as i64) as i32
                        };
                        g.wrapping_add(l).wrapping_add(cp).wrapping_add(dc)
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                let g = |a: i32, b: i32| -> i32 {
                    let (mut x, mut y) = (a.unsigned_abs(), b.unsigned_abs());
                    while y != 0 {
                        let t = x % y;
                        x = y;
                        y = t;
                    }
                    x.min(i32::MAX as u32) as i32
                };
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(24, 36, 60, 0), (i32::MIN, 0, 0, 0)],
                    8,
                    -1000,
                    1000,
                    |a, b, c, _| g(g(a, b), c),
                )?
                .0)
            },
            verify_reuse_b: |p, m, s| {
                let g = |a: i32, b: i32| -> i32 {
                    let (mut x, mut y) = (a.unsigned_abs(), b.unsigned_abs());
                    while y != 0 {
                        let t = x % y;
                        x = y;
                        y = t;
                    }
                    x.min(i32::MAX as u32) as i32
                };
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(7, 11, 0, 0), (12, 18, 0, 0)],
                    8,
                    -1000,
                    1000,
                    |a, b, _, _| {
                        let (x, y) = (
                            (a % 100).unsigned_abs() as u64,
                            (b % 100).unsigned_abs() as u64,
                        );
                        let l = if x == 0 || y == 0 {
                            0
                        } else {
                            (x / g(a % 100, b % 100) as u64 * y) as i32
                        };
                        if g(a, b) == 1 { l.wrapping_add(1) } else { l }
                    },
                )?
                .0)
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 1,
            mod_name: "mod_arith",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn mod_norm(a: i32, m: i32) -> i32`, `pub fn mod_add(a: i32, b: i32, m: i32) -> i32`, `pub fn mod_mul(a: i32, b: i32, m: i32) -> i32`, and `pub fn mod_pow(base: i32, exp: u32, m: i32) -> i32`.",
            canonical_src: r#"pub fn mod_norm(a: i32, m: i32) -> i32 {
    if m <= 0 {
        return 0;
    }
    let m64 = m as i64;
    let r = (a as i64) % m64;
    (if r < 0 { r + m64 } else { r }) as i32
}

pub fn mod_add(a: i32, b: i32, m: i32) -> i32 {
    if m <= 0 {
        return 0;
    }
    let m64 = m as i64;
    (((mod_norm(a, m) as i64) + (mod_norm(b, m) as i64)) % m64) as i32
}

pub fn mod_mul(a: i32, b: i32, m: i32) -> i32 {
    if m <= 0 {
        return 0;
    }
    let m64 = m as i64;
    (((mod_norm(a, m) as i64) * (mod_norm(b, m) as i64)) % m64) as i32
}

pub fn mod_pow(base: i32, mut exp: u32, m: i32) -> i32 {
    if m <= 1 {
        return 0;
    }
    let m64 = m as i64;
    let mut acc = 1i64;
    let mut b = mod_norm(base, m) as i64;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = (acc * b) % m64;
        }
        b = (b * b) % m64;
        exp >>= 1;
    }
    acc as i32
}
"#,
            abi: AbiHarness::Scalar4NoStd,
            falsifier_consumer_src: r#"use haec_std::mod_arith::{mod_add, mod_mul, mod_pow};
pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {
    let m = (d.unsigned_abs() % 997) as i32 + 2;
    let p = mod_pow(a, (c.unsigned_abs()) & 31, m);
    mod_add(p, mod_mul(a, b, m), m)
}
"#,
            reuse_task_a_id: "reuse_mod_arith_pow",
            reuse_consumer_a_src: r#"use haec_std::mod_arith::mod_pow;
pub fn solve(a: i32, b: i32, c: i32, _d: i32) -> i32 {
    let m = (c.unsigned_abs() % 500) as i32 + 2;
    mod_pow(a, b.unsigned_abs() & 63, m)
}
"#,
            reuse_task_b_id: "reuse_mod_arith_affine",
            reuse_consumer_b_src: r#"use haec_std::mod_arith::{mod_add, mod_mul};
pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {
    let m = (d.unsigned_abs() % 251) as i32 + 2;
    mod_add(mod_mul(a, b, m), c, m)
}
"#,
            verify_primary: |p, m, s| {
                let mnorm = |x: i32, md: i64| (x as i64).rem_euclid(md);
                verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(-3, 5, 4, 17), (i32::MIN, i32::MAX, 0, 100), (2, 3, 10, 0)],
                    20,
                    -10_000,
                    10_000,
                    |a, b, c, d| {
                        let md = ((d.unsigned_abs() % 997) + 2) as i64;
                        let mut exp = c.unsigned_abs() & 31;
                        let mut acc = 1i64;
                        let mut base = mnorm(a, md);
                        while exp > 0 {
                            if exp & 1 != 0 {
                                acc = (acc * base) % md;
                            }
                            base = (base * base) % md;
                            exp >>= 1;
                        }
                        let prod = (mnorm(a, md) * mnorm(b, md)) % md;
                        ((acc + prod) % md) as i32
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(3, 5, 11, 0), (-2, 7, 13, 0)],
                    8,
                    -2000,
                    2000,
                    |a, b, c, _| {
                        let md = ((c.unsigned_abs() % 500) + 2) as i64;
                        let mut exp = b.unsigned_abs() & 63;
                        let mut acc = 1i64;
                        let mut base = (a as i64).rem_euclid(md);
                        while exp > 0 {
                            if exp & 1 != 0 {
                                acc = (acc * base) % md;
                            }
                            base = (base * base) % md;
                            exp >>= 1;
                        }
                        acc as i32
                    },
                )?
                .0)
            },
            verify_reuse_b: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(-7, 9, -4, 17)],
                    8,
                    -2000,
                    2000,
                    |a, b, c, d| {
                        let md = ((d.unsigned_abs() % 251) + 2) as i64;
                        let prod = ((a as i64).rem_euclid(md) * (b as i64).rem_euclid(md)) % md;
                        ((prod + (c as i64).rem_euclid(md)) % md) as i32
                    },
                )?
                .0)
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 1,
            mod_name: "primality",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn is_prime_u32(n: u32) -> bool`, `pub fn smallest_factor_u32(n: u32) -> u32`, and `pub fn count_divisors_u32(n: u32) -> i32`.",
            canonical_src: r#"pub fn is_prime_u32(n: u32) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 {
        return true;
    }
    if n % 2 == 0 || n % 3 == 0 {
        return false;
    }
    let mut i = 5u64;
    let n64 = n as u64;
    while i * i <= n64 {
        if n64 % i == 0 || n64 % (i + 2) == 0 {
            return false;
        }
        i += 6;
    }
    true
}

pub fn smallest_factor_u32(n: u32) -> u32 {
    if n <= 1 {
        return n;
    }
    if n % 2 == 0 {
        return 2;
    }
    let mut i = 3u64;
    let n64 = n as u64;
    while i * i <= n64 {
        if n64 % i == 0 {
            return i as u32;
        }
        i += 2;
    }
    n
}

pub fn count_divisors_u32(mut n: u32) -> i32 {
    if n == 0 {
        return 0;
    }
    let mut ans = 1i32;
    let mut d = 2u32;
    while (d as u64) * (d as u64) <= n as u64 {
        if n % d == 0 {
            let mut e = 0i32;
            while n % d == 0 {
                n /= d;
                e += 1;
            }
            ans = ans.saturating_mul(e + 1);
        }
        d += if d == 2 { 1 } else { 2 };
    }
    if n > 1 {
        ans = ans.saturating_mul(2);
    }
    ans
}
"#,
            abi: AbiHarness::Scalar4NoStd,
            falsifier_consumer_src: r#"use haec_std::primality::{is_prime_u32, smallest_factor_u32, count_divisors_u32};
pub fn solve(a: i32, b: i32, c: i32, _d: i32) -> i32 {
    let na = a.unsigned_abs() % 5000;
    let nb = b.unsigned_abs() % 5000;
    let nc = c.unsigned_abs() % 5000;
    (if is_prime_u32(na) { 100 } else { 0 })
        + (smallest_factor_u32(nb) as i32)
        + count_divisors_u32(nc)
}
"#,
            reuse_task_a_id: "reuse_primality_count_range",
            reuse_consumer_a_src: r#"use haec_std::primality::is_prime_u32;
pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 {
    let lo = (a.unsigned_abs() % 200).min(b.unsigned_abs() % 200);
    let hi = (a.unsigned_abs() % 200).max(b.unsigned_abs() % 200);
    let mut cnt = 0i32;
    let mut x = lo;
    while x <= hi {
        if is_prime_u32(x) { cnt += 1; }
        x += 1;
    }
    cnt
}
"#,
            reuse_task_b_id: "reuse_primality_divs",
            reuse_consumer_b_src: r#"use haec_std::primality::{smallest_factor_u32, count_divisors_u32};
pub fn solve(a: i32, _b: i32, _c: i32, _d: i32) -> i32 {
    let n = a.unsigned_abs() % 2000;
    (smallest_factor_u32(n) as i32) + count_divisors_u32(n)
}
"#,
            verify_primary: |p, m, s| {
                let is_p = |n: u32| -> bool {
                    if n < 2 {
                        return false;
                    }
                    let mut d = 2u32;
                    while (d as u64) * (d as u64) <= n as u64 {
                        if n % d == 0 {
                            return false;
                        }
                        d += 1;
                    }
                    true
                };
                let sf = |n: u32| -> u32 {
                    if n <= 1 {
                        return n;
                    }
                    let mut d = 2u32;
                    while (d as u64) * (d as u64) <= n as u64 {
                        if n % d == 0 {
                            return d;
                        }
                        d += 1;
                    }
                    n
                };
                let cd = |n: u32| -> i32 {
                    if n == 0 {
                        return 0;
                    }
                    (1..=n).filter(|&d| n % d == 0).count() as i32
                };
                verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(0, 0, 0, 0), (1, 1, 1, 0), (2, 9, 12, 0), (97, 49, 36, 0)],
                    18,
                    -2000,
                    2000,
                    |a, b, c, _| {
                        let (na, nb, nc) = (
                            a.unsigned_abs() % 5000,
                            b.unsigned_abs() % 5000,
                            c.unsigned_abs() % 5000,
                        );
                        (if is_p(na) { 100 } else { 0 }) + sf(nb) as i32 + cd(nc)
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                let is_p = |n: u32| n >= 2 && (2..).take_while(|&d| d * d <= n).all(|d| n % d != 0);
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(0, 20, 0, 0), (10, 50, 0, 0)],
                    8,
                    -300,
                    300,
                    |a, b, _, _| {
                        let lo = (a.unsigned_abs() % 200).min(b.unsigned_abs() % 200);
                        let hi = (a.unsigned_abs() % 200).max(b.unsigned_abs() % 200);
                        (lo..=hi).filter(|&x| is_p(x)).count() as i32
                    },
                )?
                .0)
            },
            verify_reuse_b: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(0, 0, 0, 0), (36, 0, 0, 0), (97, 0, 0, 0)],
                    8,
                    -1000,
                    1000,
                    |a, _, _, _| {
                        let n = a.unsigned_abs() % 2000;
                        let sf = if n <= 1 {
                            n
                        } else {
                            (2..=n).find(|&d| n % d == 0).unwrap_or(n)
                        };
                        let cd = if n == 0 {
                            0
                        } else {
                            (1..=n).filter(|&d| n % d == 0).count() as i32
                        };
                        sf as i32 + cd
                    },
                )?
                .0)
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 1,
            mod_name: "int_roots",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn isqrt_u32(n: u32) -> u32`, `pub fn next_pow2_u32(n: u32) -> u32`, and `pub fn ilog2_u32(n: u32) -> i32`.",
            canonical_src: r#"pub fn isqrt_u32(n: u32) -> u32 {
    if n < 2 {
        return n;
    }
    let mut lo = 1u64;
    let mut hi = (n as u64).min(65535);
    let target = n as u64;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let sq = mid * mid;
        if sq == target {
            return mid as u32;
        } else if sq < target {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    hi as u32
}

pub fn next_pow2_u32(n: u32) -> u32 {
    if n <= 1 {
        return 1;
    }
    if n > (1u32 << 31) {
        return 1u32 << 31;
    }
    n.next_power_of_two()
}

pub fn ilog2_u32(n: u32) -> i32 {
    if n == 0 {
        -1
    } else {
        (31 - n.leading_zeros()) as i32
    }
}
"#,
            abi: AbiHarness::Scalar4NoStd,
            falsifier_consumer_src: r#"use haec_std::int_roots::{isqrt_u32, next_pow2_u32, ilog2_u32};
pub fn solve(a: i32, b: i32, c: i32, _d: i32) -> i32 {
    let r = isqrt_u32(a.unsigned_abs()) as i32;
    let p = (next_pow2_u32(b.unsigned_abs() & 0xFFFF) & 0x7FFF_FFFF) as i32;
    r.wrapping_add(p).wrapping_add(ilog2_u32(c.unsigned_abs()))
}
"#,
            reuse_task_a_id: "reuse_int_roots_perfect_sq",
            reuse_consumer_a_src: r#"use haec_std::int_roots::isqrt_u32;
pub fn solve(a: i32, _b: i32, _c: i32, _d: i32) -> i32 {
    if a < 0 { return 0; }
    let r = isqrt_u32(a as u32);
    if r * r == a as u32 { 1 } else { 0 }
}
"#,
            reuse_task_b_id: "reuse_int_roots_pow_log",
            reuse_consumer_b_src: r#"use haec_std::int_roots::{next_pow2_u32, ilog2_u32};
pub fn solve(a: i32, _b: i32, _c: i32, _d: i32) -> i32 {
    let p = next_pow2_u32(a.unsigned_abs() & 0x7FFF);
    ilog2_u32(p)
}
"#,
            verify_primary: |p, m, s| {
                verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[
                        (0, 0, 0, 0),
                        (1, 1, 1, 0),
                        (16, 17, 1024, 0),
                        (i32::MIN, -1, i32::MAX, 0),
                    ],
                    20,
                    -50_000,
                    50_000,
                    |a, b, c, _| {
                        let r = (a.unsigned_abs() as f64).sqrt().floor() as i32;
                        let bv = b.unsigned_abs() & 0xFFFF;
                        let p2 =
                            (if bv <= 1 { 1 } else { bv.next_power_of_two() } & 0x7FFF_FFFF) as i32;
                        let cv = c.unsigned_abs();
                        let lg = if cv == 0 {
                            -1
                        } else {
                            (31 - cv.leading_zeros()) as i32
                        };
                        r.wrapping_add(p2).wrapping_add(lg)
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(-4, 0, 0, 0), (0, 0, 0, 0), (25, 0, 0, 0), (26, 0, 0, 0)],
                    8,
                    -200,
                    1000,
                    |a, _, _, _| {
                        if a < 0 {
                            0
                        } else {
                            let r = (a as f64).sqrt().floor() as i32;
                            i32::from(r * r == a)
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
                    &[(0, 0, 0, 0), (1, 0, 0, 0), (9, 0, 0, 0)],
                    8,
                    -1000,
                    1000,
                    |a, _, _, _| {
                        let av = a.unsigned_abs() & 0x7FFF;
                        let p2 = if av <= 1 { 1 } else { av.next_power_of_two() };
                        (31 - p2.leading_zeros()) as i32
                    },
                )?
                .0)
            },
        },
    ]
}
