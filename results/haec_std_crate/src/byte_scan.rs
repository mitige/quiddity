pub fn find_byte(hay: &[u8], needle: u8) -> i32 {
    let mut i = 0usize;
    while i < hay.len() {
        if hay[i] == needle { return i as i32; }
        i += 1;
    }
    -1
}

pub fn count_byte(hay: &[u8], needle: u8) -> i32 {
    let mut cnt = 0i32;
    let mut i = 0usize;
    while i < hay.len() {
        if hay[i] == needle { cnt += 1; }
        i += 1;
    }
    cnt
}

pub fn is_palindrome_bytes(bs: &[u8]) -> bool {
    if bs.len() < 2 { return true; }
    let mut lo = 0usize;
    let mut hi = bs.len() - 1;
    while lo < hi {
        if bs[lo] != bs[hi] { return false; }
        lo += 1;
        hi -= 1;
    }
    true
}
