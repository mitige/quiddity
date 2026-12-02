pub fn to_gray_u32(n: u32) -> u32 {
    n ^ (n >> 1)
}

pub fn from_gray_u32(mut g: u32) -> u32 {
    g ^= g >> 16;
    g ^= g >> 8;
    g ^= g >> 4;
    g ^= g >> 2;
    g ^= g >> 1;
    g
}

pub fn gray_distance_u32(a: u32, b: u32) -> i32 {
    (to_gray_u32(a) ^ to_gray_u32(b)).count_ones() as i32
}
