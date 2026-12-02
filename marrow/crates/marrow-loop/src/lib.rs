/// Loop scheduling, log-normal-Poisson K sampling (Geiping et al. 2025),
/// truncated BPTT windowing, Loop-muP 1/N residual scaling, and KL-exit adaptive depth.

use rand::Rng;
use rand_xoshiro::Xoshiro256PlusPlus;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LoopMode {
    /// GLM-5.4 style: residual state chains through per-token write gate; no read-gate message.
    ChainOnly,
    /// Inkling 2 Mini style: every pass restarts from prelude and blends pass message via read gates.
    MessageOnly,
    /// quiddity default: chained residual with GLM write gate AND explicit Inkling read-gate message.
    Both,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LoopScheduleConfig {
    /// Target mean loop count K_bar (stage-dependent: infancy 2-3, childhood 4, school 4-6, adol 6-8, adult 8).
    pub k_mean: f64,
    /// Log-normal spread sigma (Geiping 2025: 0.5).
    pub sigma: f64,
    /// Minimum passes per step.
    pub k_min: usize,
    /// Maximum passes per step (default 16).
    pub k_max: usize,
    /// Truncated BPTT window (backprop through last k_bptt passes; default 4).
    pub k_bptt: usize,
    /// Zero-shot KL divergence threshold for adaptive early exit (Geiping 2025: 5e-4).
    pub kl_exit_threshold: f32,
}

impl Default for LoopScheduleConfig {
    fn default() -> Self {
        Self {
            k_mean: 4.0,
            sigma: 0.5,
            k_min: 1,
            k_max: 16,
            k_bptt: 4,
            kl_exit_threshold: 5e-4,
        }
    }
}

impl LoopScheduleConfig {
    pub fn for_stage(stage: i32) -> Self {
        let k_mean = match stage {
            0 => 2.0,
            1 => 2.5,
            2 => 4.0,
            3 => 5.0,
            4 => 7.0,
            _ => 8.0,
        };
        Self {
            k_mean,
            ..Default::default()
        }
    }

    /// Loop-muP 1/N residual scaling factor for a loop block of `n_block_layers` repeated `k_ref` times.
    pub fn loop_mup_residual_scale(n_block_layers: usize, k_ref: usize) -> f32 {
        let n_eff = (n_block_layers.max(1) * k_ref.max(1)) as f32;
        1.0 / n_eff.sqrt().max(1.0)
    }

    /// Direct 1/N pass-count scaling per Loop-muP (Wang et al. 2026): residual branch multiplied by 1/K_ref.
    pub fn pass_residual_scale(k_ref: usize) -> f32 {
        1.0 / (k_ref.max(1) as f32)
    }
}

/// Deterministic log-normal-Poisson sampler for loop count K (Geiping et al. 2025).
pub struct LoopCountSampler {
    cfg: LoopScheduleConfig,
    rng: Xoshiro256PlusPlus,
}

impl LoopCountSampler {
    pub fn new(cfg: LoopScheduleConfig, seed: u64) -> Self {
        Self {
            cfg,
            rng: Xoshiro256PlusPlus::seed_from_u64(seed),
        }
    }

    fn standard_normal(&mut self) -> f64 {
        // Box-Muller transform
        let u1 = (self.rng.r#gen::<f64>()).clamp(1e-12, 1.0 - 1e-12);
        let u2 = self.rng.r#gen::<f64>();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    fn sample_poisson(&mut self, lambda: f64) -> usize {
        if lambda <= 0.0 {
            return 0;
        }
        if lambda < 30.0 {
            let l = (-lambda).exp();
            let mut k = 0usize;
            let mut p = 1.0;
            loop {
                k += 1;
                p *= self.rng.r#gen::<f64>();
                if p <= l {
                    return k - 1;
                }
            }
        } else {
            // Normal approximation for large lambda
            let z = self.standard_normal();
            (lambda + lambda.sqrt() * z).round().max(0.0) as usize
        }
    }

    /// Samples K ~ 1 + Poisson(tau), where log(tau) ~ N(log(k_mean - 1) - 0.5*sigma^2, sigma^2).
    pub fn sample_k(&mut self) -> usize {
        if self.cfg.k_min >= self.cfg.k_max {
            return self.cfg.k_min;
        }
        let target_poisson = (self.cfg.k_mean - 1.0).max(0.1);
        let mu = target_poisson.ln() - 0.5 * self.cfg.sigma * self.cfg.sigma;
        let z = self.standard_normal();
        let tau = (mu + self.cfg.sigma * z).exp();
        let k = 1 + self.sample_poisson(tau);
        k.clamp(self.cfg.k_min, self.cfg.k_max)
    }

    /// Compute the pass index where BPTT gradient tracking starts (truncated BPTT through last k_bptt passes).
    pub fn bptt_start(&self, k: usize) -> usize {
        k.saturating_sub(self.cfg.k_bptt)
    }
}

/// Adaptive exit decision based on mean KL divergence between successive pass readouts.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PonderTrace {
    pub pass_kls: Vec<f32>,
    #[serde(default)]
    pub pass_entropies: Vec<f32>,
    pub exited_at: usize,
    pub hit_k_max_without_change: bool,
}

impl PonderTrace {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn should_exit(pass_idx_1based: usize, mean_kl: f32, cfg: &LoopScheduleConfig) -> bool {
        pass_idx_1based >= cfg.k_min && mean_kl < cfg.kl_exit_threshold
    }

    /// Record a completed pass's mean KL and optional readout entropy, returning `true`
    /// if the standard KL-exit rule triggers early termination at `pass_idx_1based`.
    pub fn record_pass(
        &mut self,
        pass_idx_1based: usize,
        mean_kl: f32,
        mean_entropy: f32,
        cfg: &LoopScheduleConfig,
    ) -> bool {
        self.pass_kls.push(mean_kl);
        self.pass_entropies.push(mean_entropy);
        if Self::should_exit(pass_idx_1based, mean_kl, cfg) {
            self.exited_at = pass_idx_1based;
            self.hit_k_max_without_change = false;
            true
        } else {
            false
        }
    }

    /// Finalize trace when loop reaches `k_max` without an early exit.
    pub fn finalize_at_k_max(&mut self, k_max: usize, cfg: &LoopScheduleConfig) {
        if self.exited_at == 0 {
            self.exited_at = k_max;
            self.hit_k_max_without_change = self
                .pass_kls
                .last()
                .map(|&kl| kl < cfg.kl_exit_threshold)
                .unwrap_or(false);
        }
    }
}

/// Pluggable Loop 4 adaptive-depth controller interface.
/// Receives 1-based `pass_k`, `kl_milli = (kl * 1000.0).round() as u32`,
/// `entropy_milli = (entropy * 1000.0).round() as u32`, and `budget` (`k_max`).
/// Returns `true` to continue to pass `pass_k + 1`, or `false` to exit now.
pub trait PassContinuePolicy {
    fn should_continue_pass(
        &mut self,
        pass_k: usize,
        kl_milli: u32,
        entropy_milli: u32,
        budget: usize,
    ) -> bool;
}

impl<F> PassContinuePolicy for F
where
    F: FnMut(usize, u32, u32, usize) -> bool,
{
    fn should_continue_pass(
        &mut self,
        pass_k: usize,
        kl_milli: u32,
        entropy_milli: u32,
        budget: usize,
    ) -> bool {
        self(pass_k, kl_milli, entropy_milli, budget)
    }
}

/// Default Geiping-style KL-exit policy implementing [`PassContinuePolicy`].
#[derive(Debug, Clone, Copy)]
pub struct KlExitPolicy {
    pub k_min: usize,
    pub kl_exit_threshold: f32,
}

impl KlExitPolicy {
    pub fn new(k_min: usize, kl_exit_threshold: f32) -> Self {
        Self {
            k_min: k_min.max(1),
            kl_exit_threshold,
        }
    }

    pub fn from_schedule(cfg: &LoopScheduleConfig) -> Self {
        Self::new(cfg.k_min, cfg.kl_exit_threshold)
    }
}

impl PassContinuePolicy for KlExitPolicy {
    fn should_continue_pass(
        &mut self,
        pass_k: usize,
        kl_milli: u32,
        _entropy_milli: u32,
        budget: usize,
    ) -> bool {
        if pass_k >= budget {
            return false;
        }
        if pass_k < self.k_min {
            return true;
        }
        let kl = (kl_milli as f32) * 1e-3;
        kl >= self.kl_exit_threshold
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_log_normal_poisson_mean_and_bounds() {
        let cfg = LoopScheduleConfig {
            k_mean: 4.0,
            sigma: 0.5,
            k_min: 1,
            k_max: 16,
            k_bptt: 4,
            kl_exit_threshold: 5e-4,
        };
        let mut s = LoopCountSampler::new(cfg, 42);
        let n = 10_000;
        let mut sum = 0usize;
        let mut distinct = std::collections::HashSet::new();
        for _ in 0..n {
            let k = s.sample_k();
            assert!(k >= cfg.k_min && k <= cfg.k_max);
            sum += k;
            distinct.insert(k);
        }
        let mean = sum as f64 / n as f64;
        assert!((mean - 4.0).abs() < 0.25, "mean={mean}");
        assert!(distinct.len() >= 8, "should span a distribution of K");
        assert_eq!(s.bptt_start(8), 4);
        assert_eq!(s.bptt_start(3), 0);
    }
}
