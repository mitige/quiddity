pub fn equilibrium_index(xs: &[i32]) -> i32 {
    let mut total = 0i64;
    let mut i = 0usize;
    while i < xs.len() {
        total += xs[i] as i64;
        i += 1;
    }
    let mut left = 0i64;
    let mut j = 0usize;
    while j < xs.len() {
        let right = total - left - (xs[j] as i64);
        if left == right {
            return j as i32;
        }
        left += xs[j] as i64;
        j += 1;
    }
    -1
}

pub fn count_prefix_positive(xs: &[i32]) -> i32 {
    let mut acc = 0i64;
    let mut cnt = 0i32;
    let mut i = 0usize;
    while i < xs.len() {
        acc += xs[i] as i64;
        if acc > 0 { cnt += 1; }
        i += 1;
    }
    cnt
}

pub fn max_prefix_sum(xs: &[i32]) -> i32 {
    let mut acc = 0i64;
    let mut best = 0i64;
    let mut i = 0usize;
    while i < xs.len() {
        acc += xs[i] as i64;
        if acc > best { best = acc; }
        i += 1;
    }
    best.clamp(0, i32::MAX as i64) as i32
}
