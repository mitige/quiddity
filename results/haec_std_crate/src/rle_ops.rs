pub fn count_runs_i32(xs: &[i32]) -> i32 {
    if xs.is_empty() { return 0; }
    let mut runs = 1i32;
    let mut i = 1usize;
    while i < xs.len() {
        if xs[i] != xs[i - 1] { runs += 1; }
        i += 1;
    }
    runs
}

pub fn max_run_len_i32(xs: &[i32]) -> i32 {
    if xs.is_empty() { return 0; }
    let mut best = 1i32;
    let mut cur = 1i32;
    let mut i = 1usize;
    while i < xs.len() {
        if xs[i] == xs[i - 1] {
            cur += 1;
            if cur > best { best = cur; }
        } else {
            cur = 1;
        }
        i += 1;
    }
    best
}
