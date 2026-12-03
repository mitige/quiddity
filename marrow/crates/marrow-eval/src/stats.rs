use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BootstrapCi {
    pub n: usize,
    pub mean: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    pub resamples: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McNemarResult {
    /// Both models succeeded.
    pub both_pass: usize,
    /// Model A passed, Model B failed.
    pub a_only: usize,
    /// Model B passed, Model A failed.
    pub b_only: usize,
    /// Both models failed.
    pub both_fail: usize,
    /// Exact two-sided binomial p-value on discordant pairs `(a_only, b_only)`.
    pub p_value: f64,
    pub a_rate: f64,
    pub b_rate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationStats {
    pub auroc: f64,
    pub ece: f64,
    pub n: usize,
}

/// 10,000-resample percentile bootstrap 95% CI over cluster/episode means (deterministic seed).
pub fn bootstrap_ci_mean(values: &[f64], resamples: usize, seed: u64) -> BootstrapCi {
    if values.is_empty() {
        return BootstrapCi {
            n: 0,
            mean: 0.0,
            ci_low: 0.0,
            ci_high: 0.0,
            resamples,
        };
    }
    let n = values.len();
    let mean = values.iter().sum::<f64>() / n as f64;
    let r = resamples.max(100);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut dist = Vec::with_capacity(r);
    for _ in 0..r {
        let mut s = 0.0f64;
        for _ in 0..n {
            let idx = rng.gen_range(0..n);
            s += values[idx];
        }
        dist.push(s / n as f64);
    }
    dist.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lo_idx = ((0.025 * r as f64).floor() as usize).min(r - 1);
    let hi_idx = ((0.975 * r as f64).ceil() as usize).min(r - 1);
    BootstrapCi {
        n,
        mean,
        ci_low: dist[lo_idx],
        ci_high: dist[hi_idx],
        resamples: r,
    }
}

/// Paired bootstrap 95% CI of `(a_i - b_i)`. Returns `(BootstrapCi, excludes_null_positively)`.
pub fn bootstrap_diff_excludes_zero(
    a: &[f64],
    b: &[f64],
    resamples: usize,
    seed: u64,
) -> (BootstrapCi, bool) {
    let n = a.len().min(b.len());
    let diffs: Vec<f64> = (0..n).map(|i| a[i] - b[i]).collect();
    let ci = bootstrap_ci_mean(&diffs, resamples, seed);
    let sig = ci.ci_low > 0.0;
    (ci, sig)
}

/// Exact two-sided McNemar test using the exact binomial distribution on discordant pairs.
pub fn exact_mcnemar(a_ok: &[bool], b_ok: &[bool]) -> McNemarResult {
    let n = a_ok.len().min(b_ok.len());
    let mut both_pass = 0usize;
    let mut a_only = 0usize;
    let mut b_only = 0usize;
    let mut both_fail = 0usize;
    for i in 0..n {
        match (a_ok[i], b_ok[i]) {
            (true, true) => both_pass += 1,
            (true, false) => a_only += 1,
            (false, true) => b_only += 1,
            (false, false) => both_fail += 1,
        }
    }
    let m = a_only + b_only;
    let p_value = if m == 0 {
        1.0
    } else {
        let k = a_only.min(b_only);
        // P(Bin(m, 0.5) <= k) * 2, computed in log-space for numerical stability up to large m.
        let mut tail = 0.0f64;
        for j in 0..=k {
            tail += log_binom_pmf_half(m, j).exp();
        }
        (2.0 * tail).min(1.0)
    };
    McNemarResult {
        both_pass,
        a_only,
        b_only,
        both_fail,
        p_value,
        a_rate: (both_pass + a_only) as f64 / n.max(1) as f64,
        b_rate: (both_pass + b_only) as f64 / n.max(1) as f64,
    }
}

fn log_binom_pmf_half(n: usize, k: usize) -> f64 {
    lgamma(n as f64 + 1.0)
        - lgamma(k as f64 + 1.0)
        - lgamma((n - k) as f64 + 1.0)
        - (n as f64) * std::f64::consts::LN_2
}

fn lgamma(x: f64) -> f64 {
    // Lanczos approximation (accurate to ~1e-12 for x > 0)
    const COEFFS: [f64; 9] = [
        0.9999999999998099,
        676.5203681218851,
        -1259.1392167224028,
        771.3234287776531,
        -176.6150291621406,
        12.507343278686905,
        -0.13857109526572012,
        9.984369578019572e-6,
        1.5056327351493116e-7,
    ];
    let x = x - 1.0;
    let mut a = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    let t = x + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// Exact Mann-Whitney U AUROC for `(score, label)` pairs (ties receive 0.5).
pub fn auroc(scores: &[f64], labels: &[bool]) -> f64 {
    let n = scores.len().min(labels.len());
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    for i in 0..n {
        if labels[i] {
            pos.push(scores[i]);
        } else {
            neg.push(scores[i]);
        }
    }
    if pos.is_empty() || neg.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0f64;
    for &p in &pos {
        for &q in &neg {
            if p > q {
                wins += 1.0;
            } else if (p - q).abs() < 1e-12 {
                wins += 0.5;
            }
        }
    }
    wins / ((pos.len() * neg.len()) as f64)
}

/// Expected Calibration Error across `n_bins` equal-width confidence bins in `[0, 1]`.
pub fn ece(confidences: &[f64], correct: &[bool], n_bins: usize) -> f64 {
    let n = confidences.len().min(correct.len());
    if n == 0 || n_bins == 0 {
        return 0.0;
    }
    let mut bin_cnt = vec![0usize; n_bins];
    let mut bin_conf = vec![0.0f64; n_bins];
    let mut bin_acc = vec![0.0f64; n_bins];
    for i in 0..n {
        let c = confidences[i].clamp(0.0, 1.0);
        let b = ((c * n_bins as f64).floor() as usize).min(n_bins - 1);
        bin_cnt[b] += 1;
        bin_conf[b] += c;
        if correct[i] {
            bin_acc[b] += 1.0;
        }
    }
    let mut err = 0.0f64;
    for b in 0..n_bins {
        if bin_cnt[b] > 0 {
            let avg_c = bin_conf[b] / bin_cnt[b] as f64;
            let avg_a = bin_acc[b] / bin_cnt[b] as f64;
            err += (bin_cnt[b] as f64 / n as f64) * (avg_c - avg_a).abs();
        }
    }
    err
}

/// Frozen canonical evaluator hash pin (binds protocol definitions, thresholds, and stats version).
pub fn evaluator_spec_sha256() -> String {
    let mut h = Sha256::new();
    h.update(b"quiddity-canonical-evaluator-v1.0.0\n");
    h.update(b"bootstrap_resamples=10000;alpha=0.05;mcnemar=exact_two_sided\n");
    h.update(b"gates:G-1,G1,G2,G3,G4,G5;ks:KS-1..KS-7\n");
    h.update(b"protocols:P1,P2,P3,P4,P5,P6;ablations:Full,A1,A2,A3,A4,A5\n");
    h.update(b"thresholds:G1(x=0.85,w=50,2w=0.05,auc=0.80,ret=0.03);");
    h.update(b"G2(iid=0.90,gen=0.70,voc=1500,mlu=3.0,fm=0.70,auc=0.85,ccs=0.20);");
    h.update(b"G3(gen=0.85,skills=30,ood_fam=0.50,mir=0.70,ccs=0.35);");
    h.update(
        b"G4(seeds=4/5,rec=0.80,ccs=0.60,skills=150,ood_fam=0.65,rep=0.50,gen=0.90,tech=0.75);",
    );
    h.update(b"G5(deltas=10,gens=5,esc=0,days=30)\n");
    let digest = h.finalize();
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stats_bootstrap_mcnemar_auroc() {
        let vals = vec![0.85, 0.90, 0.88, 0.92, 0.87];
        let ci = bootstrap_ci_mean(&vals, 10_000, 42);
        assert!(ci.ci_low > 0.84 && ci.ci_high < 0.93);

        let a = vec![true; 20];
        let mut b = vec![false; 20];
        b[0] = true;
        let mc = exact_mcnemar(&a, &b);
        assert!(
            mc.p_value < 1e-4,
            "expected tiny p-value, got {}",
            mc.p_value
        );

        let auc = crate::stats::auroc(&[0.9, 0.8, 0.2, 0.1], &[true, true, false, false]);
        assert!((auc - 1.0).abs() < 1e-9);
    }
}
