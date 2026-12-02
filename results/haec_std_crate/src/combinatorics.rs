pub fn n_choose_k_u64(n: u32, k: u32) -> u64 {
    if k > n { return 0; }
    let r = if k < n - k { k } else { n - k };
    let mut num = 1u64;
    let mut i = 1u64;
    while i <= r as u64 {
        num = num.saturating_mul((n as u64) - (r as u64) + i) / i;
        i += 1;
    }
    num
}

pub fn catalan_small(n: u32) -> i32 {
    if n > 15 { return 0; }
    (n_choose_k_u64(2 * n, n) / ((n as u64) + 1)) as i32
}
