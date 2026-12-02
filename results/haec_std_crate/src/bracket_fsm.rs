pub fn parens_balanced(xs: &[i32]) -> bool {
    let mut depth = 0i32;
    let mut i = 0usize;
    while i < xs.len() {
        if xs[i] > 0 {
            depth += 1;
        } else if xs[i] < 0 {
            depth -= 1;
            if depth < 0 { return false; }
        }
        i += 1;
    }
    depth == 0
}

pub fn max_paren_depth(xs: &[i32]) -> i32 {
    let mut depth = 0i32;
    let mut best = 0i32;
    let mut i = 0usize;
    while i < xs.len() {
        if xs[i] > 0 {
            depth += 1;
            if depth > best { best = depth; }
        } else if xs[i] < 0 {
            depth -= 1;
            if depth < 0 { return -1; }
        }
        i += 1;
    }
    if depth == 0 { best } else { -1 }
}
