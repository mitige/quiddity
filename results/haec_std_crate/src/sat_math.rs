pub fn sat_add_i32(a: i32, b: i32) -> i32 {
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
