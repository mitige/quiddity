pub fn mod_inv_coprime(a: i32, m: i32) -> i32 {
    if m <= 1 { return -1; }
    let m64 = m as i64;
    let mut t = 0i64;
    let mut new_t = 1i64;
    let mut r = m64;
    let mut new_r = (a as i64).rem_euclid(m64);
    while new_r != 0 {
        let q = r / new_r;
        let tmp_t = t - q * new_t;
        t = new_t;
        new_t = tmp_t;
        let tmp_r = r - q * new_r;
        r = new_r;
        new_r = tmp_r;
    }
    if r != 1 {
        return -1;
    }
    if t < 0 { t += m64; }
    t as i32
}
