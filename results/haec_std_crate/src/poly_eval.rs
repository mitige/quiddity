pub fn horner_eval_mod(coeffs: &[i32], x: i32, m: i32) -> i32 {
    if m <= 1 || coeffs.is_empty() {
        return 0;
    }
    let m64 = m as i64;
    let xm = (x as i64).rem_euclid(m64);
    let mut acc = 0i64;
    let mut i = 0usize;
    while i < coeffs.len() {
        let cm = (coeffs[i] as i64).rem_euclid(m64);
        acc = (acc * xm + cm) % m64;
        i += 1;
    }
    acc as i32
}

pub fn l1_norm_sat(xs: &[i32]) -> i32 {
    let mut acc = 0i64;
    let mut i = 0usize;
    while i < xs.len() {
        acc = acc.saturating_add((xs[i] as i64).abs());
        i += 1;
    }
    acc.clamp(0, i32::MAX as i64) as i32
}
