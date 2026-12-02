pub fn popcount_u32(x: u32) -> i32 {
    x.count_ones() as i32
}

pub fn parity_u32(x: u32) -> i32 {
    (x.count_ones() & 1) as i32
}

pub fn rotate_left_u32(x: u32, k: u32) -> u32 {
    x.rotate_left(k & 31)
}

pub fn lowest_set_bit(x: u32) -> u32 {
    x & x.wrapping_neg()
}
