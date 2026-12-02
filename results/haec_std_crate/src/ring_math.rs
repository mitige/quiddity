pub fn wrap_index(idx: i32, len: i32) -> i32 {
    if len <= 0 { return 0; }
    let l = len as i64;
    let r = (idx as i64) % l;
    (if r < 0 { r + l } else { r }) as i32
}

pub fn circular_dist(a: i32, b: i32, len: i32) -> i32 {
    if len <= 0 { return 0; }
    let wa = wrap_index(a, len);
    let wb = wrap_index(b, len);
    let d = (wa - wb).abs();
    let alt = len - d;
    if d < alt { d } else { alt }
}
