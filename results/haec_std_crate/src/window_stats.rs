pub fn max_window_sum(xs: &[i32], k: usize) -> i32 {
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
