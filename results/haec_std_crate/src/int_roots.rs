pub fn isqrt_u32(n: u32) -> u32 {
    if n < 2 {
        return n;
    }
    let mut lo = 1u64;
    let mut hi = (n as u64).min(65535);
    let target = n as u64;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let sq = mid * mid;
        if sq == target {
            return mid as u32;
        } else if sq < target {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    hi as u32
}

pub fn next_pow2_u32(n: u32) -> u32 {
    if n <= 1 {
        return 1;
    }
    if n > (1u32 << 31) {
        return 1u32 << 31;
    }
    n.next_power_of_two()
}

pub fn ilog2_u32(n: u32) -> i32 {
    if n == 0 {
        -1
    } else {
        (31 - n.leading_zeros()) as i32
    }
}
