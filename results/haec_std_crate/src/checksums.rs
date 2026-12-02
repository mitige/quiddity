pub fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h = 0x811c_9dc5u32;
    let mut i = 0usize;
    while i < bytes.len() {
        h ^= bytes[i] as u32;
        h = h.wrapping_mul(0x0100_0193);
        i += 1;
    }
    h
}

pub fn adler32_bytes(bytes: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    let mut i = 0usize;
    while i < bytes.len() {
        a = (a + bytes[i] as u32) % 65521;
        b = (b + a) % 65521;
        i += 1;
    }
    (b << 16) | a
}

pub fn xor_fold_bytes(bytes: &[u8]) -> u8 {
    let mut acc = 0u8;
    let mut i = 0usize;
    while i < bytes.len() {
        acc ^= bytes[i];
        i += 1;
    }
    acc
}
