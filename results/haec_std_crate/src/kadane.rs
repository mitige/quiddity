pub fn max_subarray_sum(xs: &[i32]) -> i32 {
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
