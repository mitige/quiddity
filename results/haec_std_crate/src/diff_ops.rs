pub fn max_adjacent_diff(xs: &[i32]) -> i32 {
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
