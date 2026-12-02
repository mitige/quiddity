pub fn is_nondecreasing(xs: &[i32]) -> bool {
    let mut i = 1usize;
    while i < xs.len() {
        if xs[i] < xs[i - 1] { return false; }
        i += 1;
    }
    true
}

pub fn is_strictly_increasing(xs: &[i32]) -> bool {
    let mut i = 1usize;
    while i < xs.len() {
        if xs[i] <= xs[i - 1] { return false; }
        i += 1;
    }
    true
}

pub fn longest_nondecreasing_run(xs: &[i32]) -> i32 {
    if xs.is_empty() {
        return 0;
    }
    let mut best = 1i32;
    let mut cur = 1i32;
    let mut i = 1usize;
    while i < xs.len() {
        if xs[i] >= xs[i - 1] {
            cur += 1;
            if cur > best { best = cur; }
        } else {
            cur = 1;
        }
        i += 1;
    }
    best
}
