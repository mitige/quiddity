pub fn lerp_milli(a: i32, b: i32, t_milli: i32) -> i32 {
    let t = t_milli.clamp(0, 1000) as i64;
    let v = (a as i64) * (1000 - t) + (b as i64) * t;
    (v / 1000).clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

pub fn deadband_i32(x: i32, band: i32) -> i32 {
    let b = if band < 0 { 0i64 } else { band as i64 };
    let xi = x as i64;
    if xi > b {
        (xi - b).clamp(i32::MIN as i64, i32::MAX as i64) as i32
    } else if xi < -b {
        (xi + b).clamp(i32::MIN as i64, i32::MAX as i64) as i32
    } else {
        0
    }
}
