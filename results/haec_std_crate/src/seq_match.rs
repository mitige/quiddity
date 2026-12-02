pub fn longest_common_prefix_len(a: &[i32], b: &[i32]) -> i32 {
    let n = if a.len() < b.len() { a.len() } else { b.len() };
    let mut i = 0usize;
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i as i32
}

pub fn hamming_distance_i32(a: &[i32], b: &[i32]) -> i32 {
    let n = if a.len() < b.len() { a.len() } else { b.len() };
    let mut diff = 0i32;
    let mut i = 0usize;
    while i < n {
        if a[i] != b[i] { diff += 1; }
        i += 1;
    }
    diff + ((a.len().abs_diff(b.len())) as i32)
}

pub fn is_subsequence_i32(needle: &[i32], hay: &[i32]) -> bool {
    let mut ni = 0usize;
    let mut hi = 0usize;
    while ni < needle.len() && hi < hay.len() {
        if needle[ni] == hay[hi] { ni += 1; }
        hi += 1;
    }
    ni == needle.len()
}
