pub fn row_major_idx(r: i32, c: i32, cols: i32) -> i32 {
    if r < 0 || c < 0 || cols <= 0 || c >= cols {
        return -1;
    }
    let idx = (r as i64) * (cols as i64) + (c as i64);
    if idx > i32::MAX as i64 { -1 } else { idx as i32 }
}

pub fn manhattan_dist(r1: i32, c1: i32, r2: i32, c2: i32) -> i32 {
    let dr = ((r1 as i64) - (r2 as i64)).abs();
    let dc = ((c1 as i64) - (c2 as i64)).abs();
    let s = dr + dc;
    if s > i32::MAX as i64 { i32::MAX } else { s as i32 }
}

pub fn chebyshev_dist(r1: i32, c1: i32, r2: i32, c2: i32) -> i32 {
    let dr = ((r1 as i64) - (r2 as i64)).abs();
    let dc = ((c1 as i64) - (c2 as i64)).abs();
    let m = if dr > dc { dr } else { dc };
    if m > i32::MAX as i64 { i32::MAX } else { m as i32 }
}
