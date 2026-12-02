pub fn intervals_overlap(a0: i32, a1: i32, b0: i32, b1: i32) -> bool {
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
