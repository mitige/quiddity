pub fn is_prime_u32(n: u32) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 {
        return true;
    }
    if n % 2 == 0 || n % 3 == 0 {
        return false;
    }
    let mut i = 5u64;
    let n64 = n as u64;
    while i * i <= n64 {
        if n64 % i == 0 || n64 % (i + 2) == 0 {
            return false;
        }
        i += 6;
    }
    true
}

pub fn smallest_factor_u32(n: u32) -> u32 {
    if n <= 1 {
        return n;
    }
    if n % 2 == 0 {
        return 2;
    }
    let mut i = 3u64;
    let n64 = n as u64;
    while i * i <= n64 {
        if n64 % i == 0 {
            return i as u32;
        }
        i += 2;
    }
    n
}

pub fn count_divisors_u32(mut n: u32) -> i32 {
    if n == 0 {
        return 0;
    }
    let mut ans = 1i32;
    let mut d = 2u32;
    while (d as u64) * (d as u64) <= n as u64 {
        if n % d == 0 {
            let mut e = 0i32;
            while n % d == 0 {
                n /= d;
                e += 1;
            }
            ans = ans.saturating_mul(e + 1);
        }
        d += if d == 2 { 1 } else { 2 };
    }
    if n > 1 {
        ans = ans.saturating_mul(2);
    }
    ans
}
