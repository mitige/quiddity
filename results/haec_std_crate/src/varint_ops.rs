pub fn zigzag_encode_i32(x: i32) -> u32 {
    ((x << 1) ^ (x >> 31)) as u32
}

pub fn zigzag_decode_u32(z: u32) -> i32 {
    ((z >> 1) as i32) ^ -((z & 1) as i32)
}

pub fn uleb128_len_u32(mut n: u32) -> i32 {
    let mut len = 1i32;
    while n >= 0x80 {
        n >>= 7;
        len += 1;
    }
    len
}
