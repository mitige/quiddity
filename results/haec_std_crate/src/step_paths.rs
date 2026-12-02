pub fn fibonacci_mod(n: u32, m: i32) -> i32 {
    if m <= 1 { return 0; }
    if n == 0 { return 0; }
    if n == 1 { return 1 % m; }
    let m64 = m as i64;
    let mut a = 0i64;
    let mut b = 1i64;
    let mut i = 1u32;
    while i < n {
        let nxt = (a + b) % m64;
        a = b;
        b = nxt;
        i += 1;
    }
    b as i32
}

pub fn tribonacci_mod(n: u32, m: i32) -> i32 {
    if m <= 1 { return 0; }
    if n == 0 { return 0; }
    if n == 1 || n == 2 { return 1 % m; }
    let m64 = m as i64;
    let mut a = 0i64;
    let mut b = 1i64;
    let mut c = 1i64;
    let mut i = 2u32;
    while i < n {
        let nxt = (a + b + c) % m64;
        a = b;
        b = c;
        c = nxt;
        i += 1;
    }
    c as i32
}
