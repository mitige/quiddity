pub fn median3_i32(a: i32, b: i32, c: i32) -> i32 {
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
