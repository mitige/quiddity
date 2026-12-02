pub fn to_lower_ascii(b: u8) -> u8 {
    if b >= b'A' && b <= b'Z' { b + 32 } else { b }
}

pub fn is_ascii_vowel(b: u8) -> bool {
    let c = to_lower_ascii(b);
    c == b'a' || c == b'e' || c == b'i' || c == b'o' || c == b'u'
}

pub fn count_ascii_words(bytes: &[u8]) -> i32 {
    let mut words = 0i32;
    let mut in_word = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let ws = bytes[i] == b' ' || bytes[i] == b'\t' || bytes[i] == b'\n' || bytes[i] == b'\r';
        if !ws && !in_word {
            words += 1;
            in_word = true;
        } else if ws {
            in_word = false;
        }
        i += 1;
    }
    words
}
