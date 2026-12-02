pub fn rect_area_i32(x0: i32, y0: i32, x1: i32, y1: i32) -> i32 {
    let w = ((x1 as i64) - (x0 as i64)).abs();
    let h = ((y1 as i64) - (y0 as i64)).abs();
    let a = w.saturating_mul(h);
    if a > i32::MAX as i64 { i32::MAX } else { a as i32 }
}

pub fn point_in_rect(px: i32, py: i32, x0: i32, y0: i32, x1: i32, y1: i32) -> bool {
    let xl = if x0 <= x1 { x0 } else { x1 };
    let xh = if x0 <= x1 { x1 } else { x0 };
    let yl = if y0 <= y1 { y0 } else { y1 };
    let yh = if y0 <= y1 { y1 } else { y0 };
    px >= xl && px <= xh && py >= yl && py <= yh
}
