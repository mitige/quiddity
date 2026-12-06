use marrow_loop::LoopMode;
use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

fn default_task_lora_alpha() -> f32 {
    16.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub name: String,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_ff: usize,
    pub vocab_size: usize,
    pub n_prelude: usize,
    pub n_loop: usize,
    pub n_coda: usize,
    pub max_lora_passes: usize,
    pub lora_rank: usize,
    pub lora_alpha: f32,
    pub loop_mode: LoopMode,
    pub k_ref_mup: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub ce_chunk_size: usize,
    pub strict_fp32: bool,
    pub use_write_gate: bool,
    pub world_latent_dim: usize,
    pub drive_dim: usize,
    pub memory_dim: usize,
    pub n_actions: usize,
    /// Enable BF16 mixed-precision SM 8.6 Tensor-Core training + FlashAttention-2 (default false for v1 compat).
    #[serde(default)]
    pub use_bf16: bool,
    /// Persistent task LoRA rank across prelude, loop, and coda layers (separate from per-pass LoRA).
    #[serde(default)]
    pub task_lora_rank: usize,
    /// Scaling alpha for task LoRA (`task_lora_alpha / task_lora_rank`).
    #[serde(default = "default_task_lora_alpha")]
    pub task_lora_alpha: f32,
    /// Store only pass entry states `(h_prev, ma_in, mb_in)` per BPTT pass and recompute layer inputs in backward.
    #[serde(default)]
    pub pass_level_checkpoint: bool,
    /// Allocate legacy `world_proj` projection (default true in v1, false in v2 so no dead weights are allocated/decayed).
    #[serde(default = "default_true")]
    pub use_world_proj: bool,
}

impl ModelConfig {
    /// S core (~35M params): d=512, 2+4+2 unique layers, V=8192 tied, GQA 8/4, LoRA r=16.
    pub fn s_35m() -> Self {
        Self {
            name: "haec-S-35M".to_string(),
            d_model: 512,
            n_heads: 8,
            n_kv_heads: 4,
            d_ff: 1792,
            vocab_size: 8192,
            n_prelude: 2,
            n_loop: 4,
            n_coda: 2,
            max_lora_passes: 16,
            lora_rank: 16,
            lora_alpha: 16.0,
            loop_mode: LoopMode::Both,
            k_ref_mup: 4,
            rope_theta: 50_000.0,
            rms_eps: 1e-6,
            ce_chunk_size: 256,
            strict_fp32: false,
            use_write_gate: true,
            world_latent_dim: 256,
            drive_dim: 16,
            memory_dim: 256,
            n_actions: 16,
            use_bf16: false,
            task_lora_rank: 0,
            task_lora_alpha: 16.0,
            pass_level_checkpoint: false,
            use_world_proj: true,
        }
    }

    /// M flagship core (~75M params): d=768, 2+4+2 unique layers, V=8192 tied, GQA 12/4, LoRA r=16.
    pub fn m_80m() -> Self {
        Self {
            name: "haec-M-80M".to_string(),
            d_model: 768,
            n_heads: 12,
            n_kv_heads: 4,
            d_ff: 2560,
            vocab_size: 8192,
            n_prelude: 2,
            n_loop: 4,
            n_coda: 2,
            max_lora_passes: 16,
            lora_rank: 16,
            lora_alpha: 16.0,
            loop_mode: LoopMode::Both,
            k_ref_mup: 8,
            rope_theta: 50_000.0,
            rms_eps: 1e-6,
            ce_chunk_size: 256,
            strict_fp32: false,
            use_write_gate: true,
            world_latent_dim: 256,
            drive_dim: 16,
            memory_dim: 256,
            n_actions: 16,
            use_bf16: false,
            task_lora_rank: 0,
            task_lora_alpha: 16.0,
            pass_level_checkpoint: false,
            use_world_proj: true,
        }
    }

    /// v2 S core (`haec-S2`, ~40.6M total / ~11.2M PEFT): d=512, 8/4 GQA (Dh=64), d_ff=1536,
    /// V=8192 tied, 2+4+2 unique layers, pass LoRA r=16 + task LoRA r=16, BF16 Tensor-Core + FlashAttn-2.
    pub fn haec_s2() -> Self {
        Self {
            name: "haec-S2".to_string(),
            d_model: 512,
            n_heads: 8,
            n_kv_heads: 4,
            d_ff: 1536,
            vocab_size: 8192,
            n_prelude: 2,
            n_loop: 4,
            n_coda: 2,
            max_lora_passes: 16,
            lora_rank: 16,
            lora_alpha: 16.0,
            loop_mode: LoopMode::Both,
            k_ref_mup: 4,
            rope_theta: 50_000.0,
            rms_eps: 1e-6,
            ce_chunk_size: 1024,
            strict_fp32: false,
            use_write_gate: true,
            world_latent_dim: 256,
            drive_dim: 16,
            memory_dim: 256,
            n_actions: 16,
            use_bf16: true,
            task_lora_rank: 16,
            task_lora_alpha: 16.0,
            pass_level_checkpoint: false,
            use_world_proj: false,
        }
    }

    /// v2 M flagship core (`haec-M2`, ~72.3M total / ~15.7M PEFT): d=768, 12/4 GQA (Dh=64), d_ff=2048,
    /// V=8192 tied, 2+4+2 unique layers, pass LoRA r=16 + task LoRA r=16, BF16 Tensor-Core + FlashAttn-2.
    pub fn haec_m2() -> Self {
        Self {
            name: "haec-M2".to_string(),
            d_model: 768,
            n_heads: 12,
            n_kv_heads: 4,
            d_ff: 2048,
            vocab_size: 8192,
            n_prelude: 2,
            n_loop: 4,
            n_coda: 2,
            max_lora_passes: 16,
            lora_rank: 16,
            lora_alpha: 16.0,
            loop_mode: LoopMode::Both,
            k_ref_mup: 8,
            rope_theta: 50_000.0,
            rms_eps: 1e-6,
            ce_chunk_size: 1024,
            strict_fp32: false,
            use_write_gate: true,
            world_latent_dim: 256,
            drive_dim: 16,
            memory_dim: 256,
            n_actions: 16,
            use_bf16: true,
            task_lora_rank: 16,
            task_lora_alpha: 16.0,
            pass_level_checkpoint: false,
            use_world_proj: false,
        }
    }

    /// v3 L cloud core (`haec-L2`, ~129M total / ~21.7M PEFT): d=1024, 16/4 GQA (Dh=64), d_ff=2816,
    /// V=8192 tied, 2+4+2 unique layers (18–68 effective layers at K=4..16), pass LoRA r=16 + task
    /// LoRA r=16, BF16 Tensor-Core + FlashAttn-2. Sized for RTX 5090 (32 GB) / H100 (80 GB).
    pub fn haec_l2() -> Self {
        Self {
            name: "haec-L2".to_string(),
            d_model: 1024,
            n_heads: 16,
            n_kv_heads: 4,
            d_ff: 2816,
            vocab_size: 8192,
            n_prelude: 2,
            n_loop: 4,
            n_coda: 2,
            max_lora_passes: 16,
            lora_rank: 16,
            lora_alpha: 16.0,
            loop_mode: LoopMode::Both,
            k_ref_mup: 8,
            rope_theta: 50_000.0,
            rms_eps: 1e-6,
            ce_chunk_size: 1024,
            strict_fp32: false,
            use_write_gate: true,
            world_latent_dim: 256,
            drive_dim: 16,
            memory_dim: 256,
            n_actions: 16,
            use_bf16: true,
            task_lora_rank: 16,
            task_lora_alpha: 16.0,
            pass_level_checkpoint: true,
            use_world_proj: false,
        }
    }

    /// Compact model for rapid R04 loop ablations (~1.2M params, d=128, 1+2+1).
    pub fn ablation_tiny(vocab_size: usize, loop_mode: LoopMode, lora_rank: usize) -> Self {
        Self {
            name: format!("ablation-{loop_mode:?}-r{lora_rank}"),
            d_model: 128,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 384,
            vocab_size,
            n_prelude: 1,
            n_loop: 2,
            n_coda: 1,
            max_lora_passes: 16,
            lora_rank,
            lora_alpha: lora_rank.max(1) as f32,
            loop_mode,
            k_ref_mup: 4,
            rope_theta: 10_000.0,
            rms_eps: 1e-6,
            ce_chunk_size: 256,
            strict_fp32: false,
            use_write_gate: true,
            world_latent_dim: 64,
            drive_dim: 16,
            memory_dim: 64,
            n_actions: 16,
            use_bf16: false,
            task_lora_rank: 0,
            task_lora_alpha: 16.0,
            pass_level_checkpoint: false,
            use_world_proj: true,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim()
    }

    pub fn lora_scale(&self) -> f32 {
        if self.lora_rank == 0 {
            0.0
        } else {
            self.lora_alpha / (self.lora_rank as f32)
        }
    }

    pub fn task_lora_scale(&self) -> f32 {
        if self.task_lora_rank == 0 {
            0.0
        } else {
            self.task_lora_alpha / (self.task_lora_rank as f32)
        }
    }
}
