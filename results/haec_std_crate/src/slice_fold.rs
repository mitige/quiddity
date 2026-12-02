pub fn sum_i32_sat(xs: &[i32]) -> i32 {
    let mut acc = 0i64;
    let mut i = 0usize;
    while i < xs.len() {
        acc += xs[i] as i64;
        i += 1;
    }
    acc.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

pub fn min_i32(xs: &[i32]) -> i32 {
    if xs.is_empty() {
        return 0;
    }
    let mut m = xs[0];
    let mut i = 1usize;
    while i < xs.len() {
        if xs[i] < m { m = xs[i]; }
        i += 1;
    }
    m
}

pub fn max_i32(xs: &[i32]) -> i32 {
    if xs.is_empty() {
        return 0;
    }
    let mut m = xs[0];
    let mut i = 1usize;
    while i < xs.len() {
        if xs[i] > m { m = xs[i]; }
        i += 1;
    }
    m
}

pub fn range_span_i32(xs: &[i32]) -> i32 {
    if xs.is_empty() {
        return 0;
    }
    let span = (max_i32(xs) as i64) - (min_i32(xs) as i64);
    span.clamp(0, i32::MAX as i64) as i32
}
