pub fn mod_norm(a: i32, m: i32) -> i32 {
    if m <= 0 {
        return 0;
    }
    let m64 = m as i64;
    let r = (a as i64) % m64;
    (if r < 0 { r + m64 } else { r }) as i32
}

pub fn mod_add(a: i32, b: i32, m: i32) -> i32 {
    if m <= 0 {
        return 0;
    }
    let m64 = m as i64;
    (((mod_norm(a, m) as i64) + (mod_norm(b, m) as i64)) % m64) as i32
}

pub fn mod_mul(a: i32, b: i32, m: i32) -> i32 {
    if m <= 0 {
        return 0;
    }
    let m64 = m as i64;
    (((mod_norm(a, m) as i64) * (mod_norm(b, m) as i64)) % m64) as i32
}

pub fn mod_pow(base: i32, mut exp: u32, m: i32) -> i32 {
    if m <= 1 {
        return 0;
    }
    let m64 = m as i64;
    let mut acc = 1i64;
    let mut b = mod_norm(base, m) as i64;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = (acc * b) % m64;
        }
        b = (b * b) % m64;
        exp >>= 1;
    }
    acc as i32
}
