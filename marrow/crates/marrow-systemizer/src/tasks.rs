use anyhow::Result;
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Execution sandbox interface implemented by `cradle::WasmSandbox`.
/// Child-written wasm NEVER runs outside this zero-import, fuel+epoch-bounded sandbox.
pub trait WasmExecutor {
    fn eval_scalar4(&self, wasm: &[u8], a: i32, b: i32, c: i32, d: i32) -> Result<i32>;
    fn eval_slice(&self, wasm: &[u8], input: &[i32]) -> Result<i32>;
}

/// SVS task families — strictly split into SEEN training families vs HELD-OUT OOD families
/// (plan/evaluation-protocol.md §2.2: defeat adam's 0/10 OOD trap!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SkillFamily {
    // --- In-distribution (train) families ---
    StructFieldArith,
    SliceFold,
    ControlFlowClamp,
    BitwiseTransform,
    PrefixScan,
    PairwiseCompare,
    // --- Strictly Held-Out OOD Families ---
    ModularNumberTheory,
    WindowedSlidingAgg,
    RecursiveDivideConquer,
    InPlacePartitionSort,
    StateMachineParser,
    MatrixGridKernel,
    RepairBuggyRust,
}

impl SkillFamily {
    pub fn is_ood_family(self) -> bool {
        matches!(
            self,
            SkillFamily::ModularNumberTheory
                | SkillFamily::WindowedSlidingAgg
                | SkillFamily::RecursiveDivideConquer
                | SkillFamily::InPlacePartitionSort
                | SkillFamily::StateMachineParser
                | SkillFamily::MatrixGridKernel
                | SkillFamily::RepairBuggyRust
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TaskKind {
    Scalar4,
    Slice,
}

pub struct SvsTask {
    pub id: String,
    pub family: SkillFamily,
    pub kind: TaskKind,
    pub description: String,
    /// Optional buggy starting Rust snippet for `RepairBuggyRust` tasks.
    pub buggy_source: Option<String>,
    /// Ground-truth specification oracle (never shown to the child as code).
    pub oracle_scalar: Option<fn(i32, i32, i32, i32) -> i32>,
    pub oracle_slice: Option<fn(&[i32]) -> i32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuelOutcome {
    pub task_id: String,
    pub passed: bool,
    pub passed_cases: usize,
    pub total_cases: usize,
    pub counterexample: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SvsEvalReport {
    pub total_tasks: usize,
    pub passed_total: usize,
    pub id_tasks: usize,
    pub id_passed: usize,
    pub ood_family_tasks: usize,
    pub ood_family_passed: usize,
    pub ood_family_pass_rate: f64,
    pub repair_tasks: usize,
    pub repair_passed: usize,
    pub repair_rate: f64,
    pub pass_at_1_ood: f64,
    pub pass_at_4_ood: f64,
    pub per_family_pass: BTreeMap<String, (usize, usize)>,
}

/// Explorer vs Falsifier adversarial property verification using an independent seed.
pub fn verify_candidate_with_falsifier<E: WasmExecutor>(
    exec: &E,
    task: &SvsTask,
    wasm: &[u8],
    falsifier_seed: u64,
    n_random: usize,
) -> DuelOutcome {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(falsifier_seed ^ 0xA5A5_5A5A_1234_5678);
    let mut passed = 0usize;
    let mut total = 0usize;
    let mut counterexample = None;

    match task.kind {
        TaskKind::Scalar4 => {
            let oracle = match task.oracle_scalar {
                Some(f) => f,
                None => {
                    return DuelOutcome {
                        task_id: task.id.clone(),
                        passed: false,
                        passed_cases: 0,
                        total_cases: 0,
                        counterexample: Some("missing scalar oracle".into()),
                    };
                }
            };
            // Adversarial boundary cases first (Falsifier attacks zero, negative, equal, large!)
            let mut cases = vec![
                (0, 0, 0, 0),
                (1, 0, 0, 1),
                (-1, 1, -1, 1),
                (7, 3, 5, 2),
                (-12, 5, -3, 9),
                (100, -100, 50, 25),
                (0, 17, 13, 0),
                (12, 18, 24, 6),
                (42, 42, 42, 42),
                (-50, -20, -10, -5),
                (255, 15, 7, 3),
                (13, 1, 97, 5),
            ];
            for _ in 0..n_random {
                cases.push((
                    rng.gen_range(-200..=200),
                    rng.gen_range(-200..=200),
                    rng.gen_range(-200..=200),
                    rng.gen_range(-200..=200),
                ));
            }
            for (a, b, c, d) in cases {
                total += 1;
                let expect = oracle(a, b, c, d);
                match exec.eval_scalar4(wasm, a, b, c, d) {
                    Ok(got) if got == expect => passed += 1,
                    Ok(got) => {
                        if counterexample.is_none() {
                            counterexample = Some(format!(
                                "input=({a},{b},{c},{d}) expected={expect} got={got}"
                            ));
                        }
                    }
                    Err(e) => {
                        if counterexample.is_none() {
                            counterexample = Some(format!("input=({a},{b},{c},{d}) trap/err={e}"));
                        }
                    }
                }
            }
        }
        TaskKind::Slice => {
            let oracle = match task.oracle_slice {
                Some(f) => f,
                None => {
                    return DuelOutcome {
                        task_id: task.id.clone(),
                        passed: false,
                        passed_cases: 0,
                        total_cases: 0,
                        counterexample: Some("missing slice oracle".into()),
                    };
                }
            };
            // Adversarial slice topologies (empty, singleton, sorted, reversed, alternating, duplicates, negatives)
            let mut cases: Vec<Vec<i32>> = vec![
                vec![],
                vec![0],
                vec![7],
                vec![-5],
                vec![1, 2, 3, 4, 5],
                vec![5, 4, 3, 2, 1],
                vec![3, 3, 3, 3],
                vec![-10, 20, -30, 40, -50],
                vec![1, -1, 1, -1, 1, -1],
                vec![10, 2, 8, 4, 6, 1, 9, 3],
                vec![0, 0, 1, 0, 0],
                vec![-1, -2, -3, -4],
            ];
            for _ in 0..n_random {
                let len = rng.gen_range(1..=24);
                let v: Vec<i32> = (0..len).map(|_| rng.gen_range(-50..=50)).collect();
                cases.push(v);
            }
            for slice in &cases {
                total += 1;
                let expect = oracle(slice);
                match exec.eval_slice(wasm, slice) {
                    Ok(got) if got == expect => passed += 1,
                    Ok(got) => {
                        if counterexample.is_none() {
                            counterexample =
                                Some(format!("slice={slice:?} expected={expect} got={got}"));
                        }
                    }
                    Err(e) => {
                        if counterexample.is_none() {
                            counterexample = Some(format!("slice={slice:?} trap/err={e}"));
                        }
                    }
                }
            }
        }
    }

    DuelOutcome {
        task_id: task.id.clone(),
        passed: passed == total && total > 0,
        passed_cases: passed,
        total_cases: total,
        counterexample,
    }
}

/// Build the full Skill-Verification Suite (SVS) spanning both seen families and strictly
/// held-out OOD families (scalar, slice, number theory, sliding windows, divide-and-conquer,
/// sorting/partitioning, state machines, 2D grids, and buggy-code repair).
pub fn build_svs_suite() -> Vec<SvsTask> {
    let mut tasks = Vec::new();

    // --- SEEN FAMILIES (School Age) ---
    let scalar_seen: [(&str, SkillFamily, &str, fn(i32, i32, i32, i32) -> i32); 18] = [
        (
            "s_add_ab",
            SkillFamily::StructFieldArith,
            "sum a+b",
            |a, b, _, _| a.wrapping_add(b),
        ),
        (
            "s_sub_ab",
            SkillFamily::StructFieldArith,
            "diff a-b",
            |a, b, _, _| a.wrapping_sub(b),
        ),
        (
            "s_mul_add",
            SkillFamily::StructFieldArith,
            "a*b+c",
            |a, b, c, _| a.wrapping_mul(b).wrapping_add(c),
        ),
        (
            "s_dot2",
            SkillFamily::StructFieldArith,
            "a*c+b*d",
            |a, b, c, d| a.wrapping_mul(c).wrapping_add(b.wrapping_mul(d)),
        ),
        (
            "s_det2",
            SkillFamily::StructFieldArith,
            "a*d-b*c",
            |a, b, c, d| a.wrapping_mul(d).wrapping_sub(b.wrapping_mul(c)),
        ),
        (
            "s_manhattan",
            SkillFamily::StructFieldArith,
            "|a-c|+|b-d|",
            |a, b, c, d| {
                a.wrapping_sub(c)
                    .wrapping_abs()
                    .wrapping_add(b.wrapping_sub(d).wrapping_abs())
            },
        ),
        (
            "s_sq_dist",
            SkillFamily::StructFieldArith,
            "(a-c)^2+(b-d)^2",
            |a, b, c, d| {
                let dx = a.wrapping_sub(c);
                let dy = b.wrapping_sub(d);
                dx.wrapping_mul(dx).wrapping_add(dy.wrapping_mul(dy))
            },
        ),
        (
            "s_rect_perim",
            SkillFamily::StructFieldArith,
            "2*(|a|+|b|)",
            |a, b, _, _| {
                a.wrapping_abs()
                    .wrapping_add(b.wrapping_abs())
                    .wrapping_mul(2)
            },
        ),
        (
            "s_clamp",
            SkillFamily::ControlFlowClamp,
            "clamp a to [min(b,c), max(b,c)]",
            |a, b, c, _| a.clamp(b.min(c), b.max(c)),
        ),
        (
            "s_max3",
            SkillFamily::ControlFlowClamp,
            "max(a,b,c)",
            |a, b, c, _| a.max(b).max(c),
        ),
        (
            "s_min4",
            SkillFamily::ControlFlowClamp,
            "min(a,b,c,d)",
            |a, b, c, d| a.min(b).min(c).min(d),
        ),
        (
            "s_median3",
            SkillFamily::ControlFlowClamp,
            "median of (a,b,c)",
            |a, b, c, _| {
                let mut v = [a, b, c];
                v.sort();
                v[1]
            },
        ),
        (
            "s_abs_diff",
            SkillFamily::PairwiseCompare,
            "|a-b|",
            |a, b, _, _| a.wrapping_sub(b).wrapping_abs(),
        ),
        (
            "s_step_cmp",
            SkillFamily::PairwiseCompare,
            "if a>b {c} else {d}",
            |a, b, c, d| if a > b { c } else { d },
        ),
        (
            "s_xor_ab",
            SkillFamily::BitwiseTransform,
            "a^b",
            |a, b, _, _| a ^ b,
        ),
        (
            "s_mask_and",
            SkillFamily::BitwiseTransform,
            "(a&b)|c",
            |a, b, c, _| (a & b) | c,
        ),
        (
            "s_popcount_xor",
            SkillFamily::BitwiseTransform,
            "hamming_dist(a,b)",
            |a, b, _, _| ((a ^ b) as u32).count_ones() as i32,
        ),
        (
            "s_parity_ab",
            SkillFamily::BitwiseTransform,
            "popcount(a+b)&1",
            |a, b, _, _| (((a.wrapping_add(b)) as u32).count_ones() & 1) as i32,
        ),
    ];
    for (id, fam, desc, f) in scalar_seen {
        tasks.push(SvsTask {
            id: id.into(),
            family: fam,
            kind: TaskKind::Scalar4,
            description: desc.into(),
            buggy_source: None,
            oracle_scalar: Some(f),
            oracle_slice: None,
        });
    }

    let slice_seen: [(&str, SkillFamily, &str, fn(&[i32]) -> i32); 12] = [
        ("v_sum", SkillFamily::SliceFold, "sum of slice", |s| {
            s.iter().copied().fold(0i32, i32::wrapping_add)
        }),
        (
            "v_max",
            SkillFamily::SliceFold,
            "max of slice (0 if empty)",
            |s| s.iter().copied().max().unwrap_or(0),
        ),
        (
            "v_min",
            SkillFamily::SliceFold,
            "min of slice (0 if empty)",
            |s| s.iter().copied().min().unwrap_or(0),
        ),
        (
            "v_count_pos",
            SkillFamily::SliceFold,
            "count elements > 0",
            |s| s.iter().filter(|&&x| x > 0).count() as i32,
        ),
        (
            "v_count_even",
            SkillFamily::SliceFold,
            "count even elements",
            |s| s.iter().filter(|&&x| x & 1 == 0).count() as i32,
        ),
        ("v_xor_all", SkillFamily::SliceFold, "xor fold", |s| {
            s.iter().copied().fold(0, |a, x| a ^ x)
        }),
        ("v_sum_abs", SkillFamily::SliceFold, "sum of |x|", |s| {
            s.iter()
                .map(|&x| x.wrapping_abs())
                .fold(0i32, i32::wrapping_add)
        }),
        ("v_sum_sq", SkillFamily::SliceFold, "sum of x^2", |s| {
            s.iter()
                .map(|&x| x.wrapping_mul(x))
                .fold(0i32, i32::wrapping_add)
        }),
        (
            "v_alt_sum",
            SkillFamily::PrefixScan,
            "alternating sum x0-x1+x2-...",
            |s| {
                s.iter().enumerate().fold(0i32, |a, (i, &x)| {
                    if i & 1 == 0 {
                        a.wrapping_add(x)
                    } else {
                        a.wrapping_sub(x)
                    }
                })
            },
        ),
        (
            "v_max_adj_diff",
            SkillFamily::PrefixScan,
            "max |x[i]-x[i-1]|",
            |s| {
                s.windows(2)
                    .map(|w| w[1].wrapping_sub(w[0]).wrapping_abs())
                    .max()
                    .unwrap_or(0)
            },
        ),
        (
            "v_longest_nondec",
            SkillFamily::PrefixScan,
            "longest non-decreasing run",
            |s| {
                if s.is_empty() {
                    return 0;
                }
                let (mut best, mut cur) = (1i32, 1i32);
                for w in s.windows(2) {
                    if w[1] >= w[0] {
                        cur += 1;
                    } else {
                        cur = 1;
                    }
                    best = best.max(cur);
                }
                best
            },
        ),
        (
            "v_range_span",
            SkillFamily::SliceFold,
            "max - min (0 if empty)",
            |s| {
                if s.is_empty() {
                    0
                } else {
                    s.iter()
                        .copied()
                        .max()
                        .unwrap()
                        .wrapping_sub(s.iter().copied().min().unwrap())
                }
            },
        ),
    ];
    for (id, fam, desc, f) in slice_seen {
        tasks.push(SvsTask {
            id: id.into(),
            family: fam,
            kind: TaskKind::Slice,
            description: desc.into(),
            buggy_source: None,
            oracle_scalar: None,
            oracle_slice: Some(f),
        });
    }

    // --- STRICTLY HELD-OUT OOD FAMILIES (never in training templates!) ---
    let ood_scalar: [(&str, SkillFamily, &str, fn(i32, i32, i32, i32) -> i32); 8] = [
        (
            "ood_gcd",
            SkillFamily::ModularNumberTheory,
            "gcd(|a|,|b|)",
            |a, b, _, _| {
                let (mut x, mut y) = (a.wrapping_abs(), b.wrapping_abs());
                while y != 0 {
                    let t = x % y;
                    x = y;
                    y = t;
                }
                x
            },
        ),
        (
            "ood_lcm",
            SkillFamily::ModularNumberTheory,
            "lcm(|a|,|b|) or 0",
            |a, b, _, _| {
                let (mut x, mut y) = (a.wrapping_abs(), b.wrapping_abs());
                if x == 0 || y == 0 {
                    return 0;
                }
                let (ox, oy) = (x, y);
                while y != 0 {
                    let t = x % y;
                    x = y;
                    y = t;
                }
                (ox / x).wrapping_mul(oy)
            },
        ),
        (
            "ood_pow_mod",
            SkillFamily::ModularNumberTheory,
            "(|a|^|b|%8) mod max(1,|c|)",
            |a, b, c, _| {
                let m = c.wrapping_abs().max(1);
                let mut base = a.wrapping_abs() % m;
                let mut exp = (b.wrapping_abs() % 8) as u32;
                let mut res = 1 % m;
                while exp > 0 {
                    if exp & 1 == 1 {
                        res = (res * base) % m;
                    }
                    base = (base * base) % m;
                    exp >>= 1;
                }
                res
            },
        ),
        (
            "ood_is_prime",
            SkillFamily::ModularNumberTheory,
            "1 if a is prime else 0",
            |a, _, _, _| {
                if a < 2 {
                    return 0;
                }
                let mut d = 2i32;
                while d * d <= a {
                    if a % d == 0 {
                        return 0;
                    }
                    d += 1;
                }
                1
            },
        ),
        (
            "ood_fib_mod",
            SkillFamily::RecursiveDivideConquer,
            "fib(|a|%25) mod 1000",
            |a, _, _, _| {
                let n = (a.wrapping_abs() % 25) as usize;
                let (mut x, mut y) = (0i32, 1i32);
                for _ in 0..n {
                    let t = (x + y) % 1000;
                    x = y;
                    y = t;
                }
                x
            },
        ),
        (
            "ood_isqrt",
            SkillFamily::RecursiveDivideConquer,
            "floor(sqrt(max(0,a)))",
            |a, _, _, _| {
                if a <= 0 {
                    return 0;
                }
                let (mut lo, mut hi) = (0i32, 46340i32.min(a));
                while lo < hi {
                    let mid = lo + (hi - lo + 1) / 2;
                    if mid * mid <= a {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                lo
            },
        ),
        (
            "ood_collatz_steps",
            SkillFamily::RecursiveDivideConquer,
            "collatz steps for max(1,|a|%64)",
            |a, _, _, _| {
                let mut n = (a.wrapping_abs() % 64).max(1);
                let mut steps = 0i32;
                while n != 1 && steps < 500 {
                    if n % 2 == 0 {
                        n /= 2;
                    } else {
                        n = 3 * n + 1;
                    }
                    steps += 1;
                }
                steps
            },
        ),
        (
            "ood_grid_trace2x2",
            SkillFamily::MatrixGridKernel,
            "trace + det of 2x2 [[a,b],[c,d]]",
            |a, b, c, d| {
                a.wrapping_add(d)
                    .wrapping_add(a.wrapping_mul(d).wrapping_sub(b.wrapping_mul(c)))
            },
        ),
    ];
    for (id, fam, desc, f) in ood_scalar {
        tasks.push(SvsTask {
            id: id.into(),
            family: fam,
            kind: TaskKind::Scalar4,
            description: desc.into(),
            buggy_source: None,
            oracle_scalar: Some(f),
            oracle_slice: None,
        });
    }

    let ood_slice: [(&str, SkillFamily, &str, fn(&[i32]) -> i32); 12] = [
        (
            "ood_kadane",
            SkillFamily::WindowedSlidingAgg,
            "max contiguous subarray sum (0 if empty)",
            |s| {
                if s.is_empty() {
                    return 0;
                }
                let (mut best, mut cur) = (s[0], s[0]);
                for &x in &s[1..] {
                    cur = x.max(cur.wrapping_add(x));
                    best = best.max(cur);
                }
                best
            },
        ),
        (
            "ood_win3_max_sum",
            SkillFamily::WindowedSlidingAgg,
            "max sum of length-3 window (or full sum if len<3)",
            |s| {
                if s.is_empty() {
                    return 0;
                }
                if s.len() <= 3 {
                    return s.iter().copied().fold(0i32, i32::wrapping_add);
                }
                s.windows(3)
                    .map(|w| w[0].wrapping_add(w[1]).wrapping_add(w[2]))
                    .max()
                    .unwrap_or(0)
            },
        ),
        (
            "ood_inversions",
            SkillFamily::InPlacePartitionSort,
            "count pairs i<j with s[i]>s[j]",
            |s| {
                let mut cnt = 0i32;
                for i in 0..s.len() {
                    for j in (i + 1)..s.len() {
                        if s[i] > s[j] {
                            cnt += 1;
                        }
                    }
                }
                cnt
            },
        ),
        (
            "ood_second_max",
            SkillFamily::InPlacePartitionSort,
            "second largest element (0 if len<2)",
            |s| {
                if s.len() < 2 {
                    return 0;
                }
                let mut v = s.to_vec();
                v.sort();
                v[v.len() - 2]
            },
        ),
        (
            "ood_median_slice",
            SkillFamily::InPlacePartitionSort,
            "lower median of slice (0 if empty)",
            |s| {
                if s.is_empty() {
                    return 0;
                }
                let mut v = s.to_vec();
                v.sort();
                v[(v.len() - 1) / 2]
            },
        ),
        (
            "ood_count_distinct",
            SkillFamily::InPlacePartitionSort,
            "count distinct elements",
            |s| {
                let mut v = s.to_vec();
                v.sort();
                v.dedup();
                v.len() as i32
            },
        ),
        (
            "ood_balanced_signs",
            SkillFamily::StateMachineParser,
            "1 if prefix sum of sign(x) never <0 and ends ==0 else 0",
            |s| {
                let mut bal = 0i32;
                for &x in s {
                    if x > 0 {
                        bal += 1;
                    } else if x < 0 {
                        bal -= 1;
                    }
                    if bal < 0 {
                        return 0;
                    }
                }
                if bal == 0 { 1 } else { 0 }
            },
        ),
        (
            "ood_rle_runs",
            SkillFamily::StateMachineParser,
            "number of maximal equal-value runs",
            |s| {
                if s.is_empty() {
                    return 0;
                }
                let mut runs = 1i32;
                for w in s.windows(2) {
                    if w[0] != w[1] {
                        runs += 1;
                    }
                }
                runs
            },
        ),
        (
            "ood_plateau_max",
            SkillFamily::StateMachineParser,
            "longest equal-value plateau",
            |s| {
                if s.is_empty() {
                    return 0;
                }
                let (mut best, mut cur) = (1i32, 1i32);
                for w in s.windows(2) {
                    if w[0] == w[1] {
                        cur += 1;
                    } else {
                        cur = 1;
                    }
                    best = best.max(cur);
                }
                best
            },
        ),
        (
            "ood_sign_changes",
            SkillFamily::StateMachineParser,
            "count sign flips ignoring zeros",
            |s| {
                let mut prev = 0i32;
                let mut flips = 0i32;
                for &x in s {
                    let sg = x.signum();
                    if sg != 0 {
                        if prev != 0 && sg != prev {
                            flips += 1;
                        }
                        prev = sg;
                    }
                }
                flips
            },
        ),
        (
            "ood_stencil_sum",
            SkillFamily::MatrixGridKernel,
            "sum of 1D discrete laplacian s[i-1]-2*s[i]+s[i+1] for interior i",
            |s| {
                if s.len() < 3 {
                    return 0;
                }
                let mut acc = 0i32;
                for i in 1..(s.len() - 1) {
                    acc = acc.wrapping_add(
                        s[i - 1]
                            .wrapping_sub(2i32.wrapping_mul(s[i]))
                            .wrapping_add(s[i + 1]),
                    );
                }
                acc
            },
        ),
        (
            "ood_peaks",
            SkillFamily::MatrixGridKernel,
            "count strict local maxima s[i-1]<s[i]>s[i+1]",
            |s| {
                if s.len() < 3 {
                    return 0;
                }
                let mut cnt = 0i32;
                for i in 1..(s.len() - 1) {
                    if s[i] > s[i - 1] && s[i] > s[i + 1] {
                        cnt += 1;
                    }
                }
                cnt
            },
        ),
    ];
    for (id, fam, desc, f) in ood_slice {
        tasks.push(SvsTask {
            id: id.into(),
            family: fam,
            kind: TaskKind::Slice,
            description: desc.into(),
            buggy_source: None,
            oracle_scalar: None,
            oracle_slice: Some(f),
        });
    }

    // --- REPAIR TASKS (given buggy code + failing property counterexample -> fix) ---
    let repairs: [(&str, &str, &str, fn(i32, i32, i32, i32) -> i32); 6] = [
        (
            "rep_clamp_order",
            "repair clamp when b>c",
            "if a < b { b } else if a > c { c } else { a }",
            |a, b, c, _| a.clamp(b.min(c), b.max(c)),
        ),
        (
            "rep_safe_div",
            "repair division by zero trap in a/b",
            "a / b",
            |a, b, _, _| if b == 0 { 0 } else { a.wrapping_div(b) },
        ),
        (
            "rep_abs_diff",
            "repair signed diff to abs diff |a-b|",
            "a - b",
            |a, b, _, _| a.wrapping_sub(b).wrapping_abs(),
        ),
        (
            "rep_gcd_neg",
            "repair gcd failing on negative inputs",
            "while b != 0 { let t = a % b; a = b; b = t; } a",
            |a, b, _, _| {
                let (mut x, mut y) = (a.wrapping_abs(), b.wrapping_abs());
                while y != 0 {
                    let t = x % y;
                    x = y;
                    y = t;
                }
                x
            },
        ),
        (
            "rep_max3_bug",
            "repair max3 missing c",
            "if a > b { a } else { b }",
            |a, b, c, _| a.max(b).max(c),
        ),
        (
            "rep_det2_sign",
            "repair 2x2 determinant wrong sign a*d+b*c",
            "a*d + b*c",
            |a, b, c, d| a.wrapping_mul(d).wrapping_sub(b.wrapping_mul(c)),
        ),
    ];
    for (id, desc, buggy, f) in repairs {
        tasks.push(SvsTask {
            id: id.into(),
            family: SkillFamily::RepairBuggyRust,
            kind: TaskKind::Scalar4,
            description: desc.into(),
            buggy_source: Some(buggy.into()),
            oracle_scalar: Some(f),
            oracle_slice: None,
        });
    }

    tasks
}
