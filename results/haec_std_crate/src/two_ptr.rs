pub fn max_water_container(xs: &[i32]) -> i32 {
    if xs.len() < 2 {
        return 0;
    }
    let mut lo = 0usize;
    let mut hi = xs.len() - 1;
    let mut best = 0i64;
    while lo < hi {
        let h_lo = if xs[lo] < 0 { 0i64 } else { xs[lo] as i64 };
        let h_hi = if xs[hi] < 0 { 0i64 } else { xs[hi] as i64 };
        let h = if h_lo < h_hi { h_lo } else { h_hi };
        let area = h * ((hi - lo) as i64);
        if area > best { best = area; }
        if h_lo < h_hi { lo += 1; } else { hi -= 1; }
    }
    best.clamp(0, i32::MAX as i64) as i32
}

pub fn remove_adjacent_dups_len(xs: &[i32]) -> i32 {
    if xs.is_empty() {
        return 0;
    }
    let mut kept = 1i32;
    let mut i = 1usize;
    while i < xs.len() {
        if xs[i] != xs[i - 1] { kept += 1; }
        i += 1;
    }
    kept
}
