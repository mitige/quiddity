pub fn gcd_i32(a: i32, b: i32) -> i32 {
    let mut x = a.unsigned_abs();
    let mut y = b.unsigned_abs();
    while y != 0 {
        let t = x % y;
        x = y;
        y = t;
    }
    if x > i32::MAX as u32 { i32::MAX } else { x as i32 }
}

pub fn lcm_i32(a: i32, b: i32) -> i32 {
    let x = a.unsigned_abs() as u64;
    let y = b.unsigned_abs() as u64;
    if x == 0 || y == 0 {
        return 0;
    }
    let g = gcd_i32(a, b) as u64;
    let res = (x / g).saturating_mul(y);
    if res > i32::MAX as u64 { i32::MAX } else { res as i32 }
}

pub fn is_coprime(a: i32, b: i32) -> bool {
    gcd_i32(a, b) == 1
}

pub fn div_ceil_i32(a: i32, b: i32) -> i32 {
    if b == 0 {
        return 0;
    }
    let num = a as i64;
    let den = b as i64;
    let q = num / den;
    let r = num % den;
    let ans = if r != 0 && ((num > 0) == (den > 0)) { q + 1 } else { q };
    ans.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}
