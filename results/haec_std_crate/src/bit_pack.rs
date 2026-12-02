pub fn pack_u16_pair(hi: u16, lo: u16) -> u32 {
    ((hi as u32) << 16) | (lo as u32)
}

pub fn unpack_hi_u16(v: u32) -> u16 {
    (v >> 16) as u16
}

pub fn unpack_lo_u16(v: u32) -> u16 {
    (v & 0xFFFF) as u16
}

fn part1by1(mut x: u32) -> u32 {
    x &= 0x0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333;
    x = (x | (x << 1)) & 0x5555_5555;
    x
}

pub fn morton_encode_u16(x: u16, y: u16) -> u32 {
    part1by1(x as u32) | (part1by1(y as u32) << 1)
}
