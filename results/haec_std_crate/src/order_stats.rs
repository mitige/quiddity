pub fn second_largest(xs: &[i32]) -> i32 {
    let mut first: Option<i32> = None;
    let mut second: Option<i32> = None;
    let mut i = 0usize;
    while i < xs.len() {
        let x = xs[i];
        match first {
            None => first = Some(x),
            Some(f) if x > f => {
                second = first;
                first = Some(x);
            }
            Some(f) if x < f => {
                if match second { None => true, Some(s) => x > s } {
                    second = Some(x);
                }
            }
            _ => {}
        }
        i += 1;
    }
    match second { Some(s) => s, None => i32::MIN }
}

pub fn second_smallest(xs: &[i32]) -> i32 {
    let mut first: Option<i32> = None;
    let mut second: Option<i32> = None;
    let mut i = 0usize;
    while i < xs.len() {
        let x = xs[i];
        match first {
            None => first = Some(x),
            Some(f) if x < f => {
                second = first;
                first = Some(x);
            }
            Some(f) if x > f => {
                if match second { None => true, Some(s) => x < s } {
                    second = Some(x);
                }
            }
            _ => {}
        }
        i += 1;
    }
    match second { Some(s) => s, None => i32::MAX }
}

pub fn majority_candidate(xs: &[i32]) -> i32 {
    if xs.is_empty() {
        return 0;
    }
    let mut cand = xs[0];
    let mut votes = 1i32;
    let mut i = 1usize;
    while i < xs.len() {
        if votes == 0 {
            cand = xs[i];
            votes = 1;
        } else if xs[i] == cand {
            votes += 1;
        } else {
            votes -= 1;
        }
        i += 1;
    }
    let mut cnt = 0usize;
    let mut j = 0usize;
    while j < xs.len() {
        if xs[j] == cand { cnt += 1; }
        j += 1;
    }
    if cnt * 2 > xs.len() { cand } else { 0 }
}
