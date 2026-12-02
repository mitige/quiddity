pub fn digit_sum_u32(mut n: u32) -> i32 {
    let mut s = 0i32;
    while n > 0 {
        s += (n % 10) as i32;
        n /= 10;
    }
    s
}

pub fn reverse_digits_u32(mut n: u32) -> u32 {
    let mut rev = 0u64;
    while n > 0 {
        rev = rev * 10 + (n % 10) as u64;
        n /= 10;
    }
    if rev > u32::MAX as u64 { u32::MAX } else { rev as u32 }
}

pub fn digital_root_u32(n: u32) -> i32 {
    if n == 0 {
        0
    } else {
        (1 + (n - 1) % 9) as i32
    }
}
