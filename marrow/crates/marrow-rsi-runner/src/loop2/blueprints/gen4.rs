//! `haec_std` generation 4 module blueprints (6 modules).

use marrow_systemizer::AbiHarness;

use crate::loop2::HaecStdModuleBlueprint;
use crate::loop2::{verify_scalar4_cases, verify_slice_cases};

pub(super) fn generation_4() -> Vec<HaecStdModuleBlueprint> {
    vec![
        HaecStdModuleBlueprint {
            gen_slot: 4,
            mod_name: "rle_ops",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn count_runs_i32(xs: &[i32]) -> i32` and `pub fn max_run_len_i32(xs: &[i32]) -> i32`.",
            canonical_src: r#"pub fn count_runs_i32(xs: &[i32]) -> i32 {
    if xs.is_empty() { return 0; }
    let mut runs = 1i32;
    let mut i = 1usize;
    while i < xs.len() {
        if xs[i] != xs[i - 1] { runs += 1; }
        i += 1;
    }
    runs
}

pub fn max_run_len_i32(xs: &[i32]) -> i32 {
    if xs.is_empty() { return 0; }
    let mut best = 1i32;
    let mut cur = 1i32;
    let mut i = 1usize;
    while i < xs.len() {
        if xs[i] == xs[i - 1] {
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
            falsifier_consumer_src: r#"use haec_std::rle_ops::{count_runs_i32, max_run_len_i32};
pub fn solve_slice(xs: &[i32]) -> i32 {
    count_runs_i32(xs) * 100 + max_run_len_i32(xs)
}
"#,
            reuse_task_a_id: "reuse_rle_ops_runs",
            reuse_consumer_a_src: r#"use haec_std::rle_ops::count_runs_i32;
pub fn solve_slice(xs: &[i32]) -> i32 { count_runs_i32(xs) }
"#,
            reuse_task_b_id: "reuse_rle_ops_max_run",
            reuse_consumer_b_src: r#"use haec_std::rle_ops::max_run_len_i32;
pub fn solve_slice(xs: &[i32]) -> i32 { max_run_len_i32(xs) }
"#,
            verify_primary: |p, m, s| {
                verify_slice_cases(p, m, s, &[&[], &[7], &[1, 1, 2, 2, 2, 1]], 20, 0, 3, |xs| {
                    if xs.is_empty() {
                        return 0;
                    }
                    let runs = 1 + xs.windows(2).filter(|w| w[0] != w[1]).count() as i32;
                    let (mut b, mut c) = (1, 1);
                    for w in xs.windows(2) {
                        if w[0] == w[1] {
                            c += 1;
                            b = b.max(c);
                        } else {
                            c = 1;
                        }
                    }
                    runs * 100 + b
                })
            },
            verify_reuse_a: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[3, 3, 1, 2, 2]], 8, 0, 3, |xs| {
                        if xs.is_empty() {
                            0
                        } else {
                            1 + xs.windows(2).filter(|w| w[0] != w[1]).count() as i32
                        }
                    })?
                    .0,
                )
            },
            verify_reuse_b: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[3, 3, 3, 1, 2]], 8, 0, 3, |xs| {
                        if xs.is_empty() {
                            0
                        } else {
                            let (mut b, mut c) = (1, 1);
                            for w in xs.windows(2) {
                                if w[0] == w[1] {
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
            gen_slot: 4,
            mod_name: "ascii_ops",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn to_lower_ascii(b: u8) -> u8`, `pub fn is_ascii_vowel(b: u8) -> bool`, and `pub fn count_ascii_words(bytes: &[u8]) -> i32`.",
            canonical_src: r#"pub fn to_lower_ascii(b: u8) -> u8 {
    if b >= b'A' && b <= b'Z' { b + 32 } else { b }
}

pub fn is_ascii_vowel(b: u8) -> bool {
    let c = to_lower_ascii(b);
    c == b'a' || c == b'e' || c == b'i' || c == b'o' || c == b'u'
}

pub fn count_ascii_words(bytes: &[u8]) -> i32 {
    let mut words = 0i32;
    let mut in_word = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let ws = bytes[i] == b' ' || bytes[i] == b'\t' || bytes[i] == b'\n' || bytes[i] == b'\r';
        if !ws && !in_word {
            words += 1;
            in_word = true;
        } else if ws {
            in_word = false;
        }
        i += 1;
    }
    words
}
"#,
            abi: AbiHarness::SliceI32NoStd,
            falsifier_consumer_src: r#"use haec_std::ascii_ops::{is_ascii_vowel, count_ascii_words};
pub fn solve_slice(xs: &[i32]) -> i32 {
    let mut buf = [0u8; 64];
    let n = if xs.len() > 64 { 64 } else { xs.len() };
    let mut vowels = 0i32;
    let mut i = 0usize;
    while i < n {
        let b = (xs[i] & 0x7F) as u8;
        buf[i] = b;
        if is_ascii_vowel(b) { vowels += 1; }
        i += 1;
    }
    vowels * 10 + count_ascii_words(&buf[..n])
}
"#,
            reuse_task_a_id: "reuse_ascii_ops_vowels",
            reuse_consumer_a_src: r#"use haec_std::ascii_ops::is_ascii_vowel;
pub fn solve_slice(xs: &[i32]) -> i32 {
    let mut v = 0i32;
    let mut i = 0usize;
    while i < xs.len() {
        if is_ascii_vowel((xs[i] & 0x7F) as u8) { v += 1; }
        i += 1;
    }
    v
}
"#,
            reuse_task_b_id: "reuse_ascii_ops_lower_sum",
            reuse_consumer_b_src: r#"use haec_std::ascii_ops::to_lower_ascii;
pub fn solve_slice(xs: &[i32]) -> i32 {
    let mut s = 0i32;
    let mut i = 0usize;
    while i < xs.len() {
        s = s.wrapping_add(to_lower_ascii((xs[i] & 0x7F) as u8) as i32);
        i += 1;
    }
    s
}
"#,
            verify_primary: |p, m, s| {
                verify_slice_cases(
                    p,
                    m,
                    s,
                    &[&[], &[65, 32, 69, 98, 32, 111]],
                    20,
                    32,
                    122,
                    |xs| {
                        let n = xs.len().min(64);
                        let bytes: Vec<u8> = xs[..n].iter().map(|&x| (x & 0x7F) as u8).collect();
                        let vowels = bytes
                            .iter()
                            .filter(|&&b| {
                                matches!(b.to_ascii_lowercase(), b'a' | b'e' | b'i' | b'o' | b'u')
                            })
                            .count() as i32;
                        let words = bytes
                            .split(|&b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
                            .filter(|w| !w.is_empty())
                            .count() as i32;
                        vowels * 10 + words
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[65, 66, 101, 79]], 8, 65, 122, |xs| {
                        xs.iter()
                            .filter(|&&x| {
                                matches!(
                                    ((x & 0x7F) as u8).to_ascii_lowercase(),
                                    b'a' | b'e' | b'i' | b'o' | b'u'
                                )
                            })
                            .count() as i32
                    })?
                    .0,
                )
            },
            verify_reuse_b: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[65, 90, 97]], 8, 65, 122, |xs| {
                        xs.iter().fold(0i32, |acc, &x| {
                            acc.wrapping_add(((x & 0x7F) as u8).to_ascii_lowercase() as i32)
                        })
                    })?
                    .0,
                )
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 4,
            mod_name: "bracket_fsm",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn parens_balanced(xs: &[i32]) -> bool` and `pub fn max_paren_depth(xs: &[i32]) -> i32` where `+1` opens and `-1` closes.",
            canonical_src: r#"pub fn parens_balanced(xs: &[i32]) -> bool {
    let mut depth = 0i32;
    let mut i = 0usize;
    while i < xs.len() {
        if xs[i] > 0 {
            depth += 1;
        } else if xs[i] < 0 {
            depth -= 1;
            if depth < 0 { return false; }
        }
        i += 1;
    }
    depth == 0
}

pub fn max_paren_depth(xs: &[i32]) -> i32 {
    let mut depth = 0i32;
    let mut best = 0i32;
    let mut i = 0usize;
    while i < xs.len() {
        if xs[i] > 0 {
            depth += 1;
            if depth > best { best = depth; }
        } else if xs[i] < 0 {
            depth -= 1;
            if depth < 0 { return -1; }
        }
        i += 1;
    }
    if depth == 0 { best } else { -1 }
}
"#,
            abi: AbiHarness::SliceI32NoStd,
            falsifier_consumer_src: r#"use haec_std::bracket_fsm::{parens_balanced, max_paren_depth};
pub fn solve_slice(xs: &[i32]) -> i32 {
    if parens_balanced(xs) { max_paren_depth(xs) + 100 } else { max_paren_depth(xs) }
}
"#,
            reuse_task_a_id: "reuse_bracket_fsm_valid",
            reuse_consumer_a_src: r#"use haec_std::bracket_fsm::parens_balanced;
pub fn solve_slice(xs: &[i32]) -> i32 { if parens_balanced(xs) { 1 } else { 0 } }
"#,
            reuse_task_b_id: "reuse_bracket_fsm_depth",
            reuse_consumer_b_src: r#"use haec_std::bracket_fsm::max_paren_depth;
pub fn solve_slice(xs: &[i32]) -> i32 { max_paren_depth(xs) }
"#,
            verify_primary: |p, m, s| {
                verify_slice_cases(
                    p,
                    m,
                    s,
                    &[&[], &[1, 1, -1, -1], &[1, -1, -1, 1], &[1, 0, -1]],
                    20,
                    -1,
                    1,
                    |xs| {
                        let (mut d, mut b, mut ok) = (0i32, 0i32, true);
                        for &x in xs {
                            if x > 0 {
                                d += 1;
                                b = b.max(d);
                            } else if x < 0 {
                                d -= 1;
                                if d < 0 {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok && d == 0 { b + 100 } else { -1 }
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[1, -1], &[-1, 1]], 8, -1, 1, |xs| {
                        let mut d = 0i32;
                        for &x in xs {
                            if x > 0 {
                                d += 1;
                            } else if x < 0 {
                                d -= 1;
                                if d < 0 {
                                    return 0;
                                }
                            }
                        }
                        i32::from(d == 0)
                    })?
                    .0,
                )
            },
            verify_reuse_b: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[1, 1, -1, 1, -1, -1]], 8, -1, 1, |xs| {
                        let (mut d, mut b) = (0i32, 0i32);
                        for &x in xs {
                            if x > 0 {
                                d += 1;
                                b = b.max(d);
                            } else if x < 0 {
                                d -= 1;
                                if d < 0 {
                                    return -1;
                                }
                            }
                        }
                        if d == 0 { b } else { -1 }
                    })?
                    .0,
                )
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 4,
            mod_name: "byte_scan",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn find_byte(hay: &[u8], needle: u8) -> i32`, `pub fn count_byte(hay: &[u8], needle: u8) -> i32`, and `pub fn is_palindrome_bytes(bs: &[u8]) -> bool`.",
            canonical_src: r#"pub fn find_byte(hay: &[u8], needle: u8) -> i32 {
    let mut i = 0usize;
    while i < hay.len() {
        if hay[i] == needle { return i as i32; }
        i += 1;
    }
    -1
}

pub fn count_byte(hay: &[u8], needle: u8) -> i32 {
    let mut cnt = 0i32;
    let mut i = 0usize;
    while i < hay.len() {
        if hay[i] == needle { cnt += 1; }
        i += 1;
    }
    cnt
}

pub fn is_palindrome_bytes(bs: &[u8]) -> bool {
    if bs.len() < 2 { return true; }
    let mut lo = 0usize;
    let mut hi = bs.len() - 1;
    while lo < hi {
        if bs[lo] != bs[hi] { return false; }
        lo += 1;
        hi -= 1;
    }
    true
}
"#,
            abi: AbiHarness::SliceI32NoStd,
            falsifier_consumer_src: r#"use haec_std::byte_scan::{find_byte, count_byte, is_palindrome_bytes};
pub fn solve_slice(xs: &[i32]) -> i32 {
    let mut buf = [0u8; 64];
    let n = if xs.len() > 64 { 64 } else { xs.len() };
    let mut i = 0usize;
    while i < n { buf[i] = (xs[i] & 0xFF) as u8; i += 1; }
    let s = &buf[..n];
    find_byte(s, 7) + count_byte(s, 7) * 10 + if is_palindrome_bytes(s) { 100 } else { 0 }
}
"#,
            reuse_task_a_id: "reuse_byte_scan_palin",
            reuse_consumer_a_src: r#"use haec_std::byte_scan::is_palindrome_bytes;
pub fn solve_slice(xs: &[i32]) -> i32 {
    let mut buf = [0u8; 64];
    let n = if xs.len() > 64 { 64 } else { xs.len() };
    let mut i = 0usize;
    while i < n { buf[i] = (xs[i] & 0xFF) as u8; i += 1; }
    if is_palindrome_bytes(&buf[..n]) { 1 } else { 0 }
}
"#,
            reuse_task_b_id: "reuse_byte_scan_count",
            reuse_consumer_b_src: r#"use haec_std::byte_scan::count_byte;
pub fn solve_slice(xs: &[i32]) -> i32 {
    if xs.is_empty() { return 0; }
    let mut buf = [0u8; 64];
    let n = if xs.len() - 1 > 64 { 64 } else { xs.len() - 1 };
    let mut i = 0usize;
    while i < n { buf[i] = (xs[i + 1] & 0xFF) as u8; i += 1; }
    count_byte(&buf[..n], (xs[0] & 0xFF) as u8)
}
"#,
            verify_primary: |p, m, s| {
                verify_slice_cases(
                    p,
                    m,
                    s,
                    &[&[], &[7], &[1, 7, 1], &[2, 7, 3]],
                    20,
                    5,
                    9,
                    |xs| {
                        let bs: Vec<u8> = xs.iter().take(64).map(|&x| (x & 0xFF) as u8).collect();
                        let pos = bs
                            .iter()
                            .position(|&b| b == 7)
                            .map(|i| i as i32)
                            .unwrap_or(-1);
                        let cnt = bs.iter().filter(|&&b| b == 7).count() as i32;
                        let pal = bs.iter().eq(bs.iter().rev());
                        pos + cnt * 10 + if pal { 100 } else { 0 }
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[1, 2, 1], &[1, 2, 3]], 8, 1, 3, |xs| {
                        let bs: Vec<u8> = xs.iter().take(64).map(|&x| (x & 0xFF) as u8).collect();
                        i32::from(bs.iter().eq(bs.iter().rev()))
                    })?
                    .0,
                )
            },
            verify_reuse_b: |p, m, s| {
                Ok(
                    verify_slice_cases(p, m, s, &[&[], &[3, 3, 1, 3]], 8, 1, 4, |xs| {
                        if xs.is_empty() {
                            0
                        } else {
                            xs[1..]
                                .iter()
                                .take(64)
                                .filter(|&&x| (x & 0xFF) == (xs[0] & 0xFF))
                                .count() as i32
                        }
                    })?
                    .0,
                )
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 4,
            mod_name: "varint_ops",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn zigzag_encode_i32(x: i32) -> u32`, `pub fn zigzag_decode_u32(z: u32) -> i32`, and `pub fn uleb128_len_u32(n: u32) -> i32`.",
            canonical_src: r#"pub fn zigzag_encode_i32(x: i32) -> u32 {
    ((x << 1) ^ (x >> 31)) as u32
}

pub fn zigzag_decode_u32(z: u32) -> i32 {
    ((z >> 1) as i32) ^ -((z & 1) as i32)
}

pub fn uleb128_len_u32(mut n: u32) -> i32 {
    let mut len = 1i32;
    while n >= 0x80 {
        n >>= 7;
        len += 1;
    }
    len
}
"#,
            abi: AbiHarness::Scalar4NoStd,
            falsifier_consumer_src: r#"use haec_std::varint_ops::{zigzag_encode_i32, zigzag_decode_u32, uleb128_len_u32};
pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 {
    let z = zigzag_encode_i32(a);
    let rt = zigzag_decode_u32(z);
    rt.wrapping_add(uleb128_len_u32(z)).wrapping_add(uleb128_len_u32(b.unsigned_abs()))
}
"#,
            reuse_task_a_id: "reuse_varint_ops_roundtrip",
            reuse_consumer_a_src: r#"use haec_std::varint_ops::{zigzag_encode_i32, zigzag_decode_u32};
pub fn solve(a: i32, _b: i32, _c: i32, _d: i32) -> i32 {
    zigzag_decode_u32(zigzag_encode_i32(a))
}
"#,
            reuse_task_b_id: "reuse_varint_ops_size",
            reuse_consumer_b_src: r#"use haec_std::varint_ops::{zigzag_encode_i32, uleb128_len_u32};
pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 {
    uleb128_len_u32(zigzag_encode_i32(a)) + uleb128_len_u32(zigzag_encode_i32(b))
}
"#,
            verify_primary: |p, m, s| {
                let uleb = |mut n: u32| {
                    let mut l = 1;
                    while n >= 0x80 {
                        n >>= 7;
                        l += 1;
                    }
                    l
                };
                verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(0, 0, 0, 0), (-1, 128, 0, 0), (i32::MIN, i32::MAX, 0, 0)],
                    20,
                    -100_000,
                    100_000,
                    |a, b, _, _| {
                        let z = ((a << 1) ^ (a >> 31)) as u32;
                        a.wrapping_add(uleb(z)).wrapping_add(uleb(b.unsigned_abs()))
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[
                        (0, 0, 0, 0),
                        (-1, 0, 0, 0),
                        (i32::MIN, 0, 0, 0),
                        (i32::MAX, 0, 0, 0),
                    ],
                    8,
                    -1000,
                    1000,
                    |a, _, _, _| a,
                )?
                .0)
            },
            verify_reuse_b: |p, m, s| {
                let uleb = |mut n: u32| {
                    let mut l = 1;
                    while n >= 0x80 {
                        n >>= 7;
                        l += 1;
                    }
                    l
                };
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(0, -1, 0, 0), (1000, -1000, 0, 0)],
                    8,
                    -5000,
                    5000,
                    |a, b, _, _| {
                        uleb(((a << 1) ^ (a >> 31)) as u32) + uleb(((b << 1) ^ (b >> 31)) as u32)
                    },
                )?
                .0)
            },
        },
        HaecStdModuleBlueprint {
            gen_slot: 4,
            mod_name: "gray_code",
            spec_prompt: "Write a `#![no_std]` Rust module defining `pub fn to_gray_u32(n: u32) -> u32`, `pub fn from_gray_u32(g: u32) -> u32`, and `pub fn gray_distance_u32(a: u32, b: u32) -> i32`.",
            canonical_src: r#"pub fn to_gray_u32(n: u32) -> u32 {
    n ^ (n >> 1)
}

pub fn from_gray_u32(mut g: u32) -> u32 {
    g ^= g >> 16;
    g ^= g >> 8;
    g ^= g >> 4;
    g ^= g >> 2;
    g ^= g >> 1;
    g
}

pub fn gray_distance_u32(a: u32, b: u32) -> i32 {
    (to_gray_u32(a) ^ to_gray_u32(b)).count_ones() as i32
}
"#,
            abi: AbiHarness::Scalar4NoStd,
            falsifier_consumer_src: r#"use haec_std::gray_code::{to_gray_u32, from_gray_u32, gray_distance_u32};
pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 {
    let rt = from_gray_u32(to_gray_u32(a as u32)) as i32;
    rt.wrapping_add(gray_distance_u32(a as u32, b as u32))
}
"#,
            reuse_task_a_id: "reuse_gray_code_inv",
            reuse_consumer_a_src: r#"use haec_std::gray_code::{to_gray_u32, from_gray_u32};
pub fn solve(a: i32, _b: i32, _c: i32, _d: i32) -> i32 {
    from_gray_u32(to_gray_u32(a as u32)) as i32
}
"#,
            reuse_task_b_id: "reuse_gray_code_adj",
            reuse_consumer_b_src: r#"use haec_std::gray_code::gray_distance_u32;
pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 {
    gray_distance_u32(a as u32, b as u32)
}
"#,
            verify_primary: |p, m, s| {
                verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(0, 1, 0, 0), (7, 8, 0, 0), (i32::MIN, i32::MAX, 0, 0)],
                    20,
                    -100_000,
                    100_000,
                    |a, b, _, _| {
                        let ga = (a as u32) ^ ((a as u32) >> 1);
                        let gb = (b as u32) ^ ((b as u32) >> 1);
                        a.wrapping_add((ga ^ gb).count_ones() as i32)
                    },
                )
            },
            verify_reuse_a: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(0, 0, 0, 0), (-1, 0, 0, 0), (123456, 0, 0, 0)],
                    8,
                    -5000,
                    5000,
                    |a, _, _, _| a,
                )?
                .0)
            },
            verify_reuse_b: |p, m, s| {
                Ok(verify_scalar4_cases(
                    p,
                    m,
                    s,
                    &[(5, 6, 0, 0), (0, 1, 0, 0)],
                    8,
                    -5000,
                    5000,
                    |a, b, _, _| {
                        let ga = (a as u32) ^ ((a as u32) >> 1);
                        let gb = (b as u32) ^ ((b as u32) >> 1);
                        (ga ^ gb).count_ones() as i32
                    },
                )?
                .0)
            },
        },
    ]
}
