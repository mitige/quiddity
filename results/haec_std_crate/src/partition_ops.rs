pub fn count_peaks(xs: &[i32]) -> i32 {
    if xs.len() < 3 { return 0; }
    let mut cnt = 0i32;
    let mut i = 1usize;
    while i + 1 < xs.len() {
        if xs[i] > xs[i - 1] && xs[i] > xs[i + 1] { cnt += 1; }
        i += 1;
    }
    cnt
}

pub fn count_valleys(xs: &[i32]) -> i32 {
    if xs.len() < 3 { return 0; }
    let mut cnt = 0i32;
    let mut i = 1usize;
    while i + 1 < xs.len() {
        if xs[i] < xs[i - 1] && xs[i] < xs[i + 1] { cnt += 1; }
        i += 1;
    }
    cnt
}

pub fn pivot_count_lt(xs: &[i32], pivot: i32) -> i32 {
    let mut cnt = 0i32;
    let mut i = 0usize;
    while i < xs.len() {
        if xs[i] < pivot { cnt += 1; }
        i += 1;
    }
    cnt
}
