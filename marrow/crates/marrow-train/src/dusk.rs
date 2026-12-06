//! Real GPU `DuskEngine` consolidation target (`GpuDuskConsolidator`).

use anyhow::Result;
use marrow_cuda::CudaEnv;
use marrow_curriculum::{DialogueExample, encode_dialogue_with_mask, pack_encoded_sequences};
use marrow_dusk::{ConsolidationTarget, ReplayItem};
use marrow_kernels::KernelBank;
use marrow_nn::{LoopedTransformer, TrainableSnapshot};
use marrow_token::{
    ASSISTANT_ID, BOS_ID, ByteBpeTokenizer, EOS_ID, EOT_ID, ERR_END_ID, ERR_START_ID,
    RESULT_END_ID, RESULT_START_ID, SYSTEM_ID, USER_ID,
};

/// Live GPU implementation of [`marrow_dusk::ConsolidationTarget`] operating directly on a
/// `&mut LoopedTransformer` (zero `ToyContinualMlp`!).
///
/// - Uses [`LoopedTransformer::snapshot_trainable`] / [`LoopedTransformer::restore_trainable`] for
///   exact bit-identical KS-1 rollback.
/// - Resets AdamW first/second moments via [`LoopedTransformer::reset_optimizer_state`] before the
///   first dusk consolidation step so high-K ripple replay starts with clean momentum.
/// - Runs real BF16 masked LM forward/backward + AdamW steps mixing `batch: &[ReplayItem]` texts
///   with anchor replay dialogues/texts.
pub struct GpuDuskConsolidator<'a> {
    pub env: &'a CudaEnv,
    pub kb: &'a KernelBank,
    pub model: &'a mut LoopedTransformer,
    pub tok: &'a ByteBpeTokenizer,
    pub anchor_dialogues: Vec<DialogueExample>,
    pub anchor_texts: Vec<String>,
    pub lr: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub seq_len: usize,
    pub batch_size: usize,
    pub max_k_passes: usize,
    pub k_bptt: usize,
    pub seed: u64,
    pub step_counter: usize,
    optimizer_reset_done: bool,
    cached_anchors: Option<Vec<(Vec<u32>, Vec<f32>)>>,
}

impl<'a> GpuDuskConsolidator<'a> {
    pub fn new(
        env: &'a CudaEnv,
        kb: &'a KernelBank,
        model: &'a mut LoopedTransformer,
        tok: &'a ByteBpeTokenizer,
    ) -> Self {
        let max_k = model.cfg.max_lora_passes.clamp(1, 8);
        Self {
            env,
            kb,
            model,
            tok,
            anchor_dialogues: Vec::new(),
            anchor_texts: Vec::new(),
            lr: 5e-5,
            weight_decay: 0.01,
            grad_clip: 1.0,
            seq_len: 512,
            batch_size: 4,
            max_k_passes: max_k,
            k_bptt: 4,
            seed: 2026_0201,
            step_counter: 0,
            optimizer_reset_done: false,
            cached_anchors: None,
        }
    }

    pub fn with_lr(mut self, lr: f32) -> Self {
        self.lr = lr;
        self
    }

    pub fn with_anchor_dialogues(mut self, anchors: Vec<DialogueExample>) -> Self {
        self.anchor_dialogues = anchors;
        self.cached_anchors = None;
        self
    }

    #[allow(dead_code)]
    pub fn with_anchor_texts(mut self, anchor_texts: Vec<String>) -> Self {
        self.anchor_texts = anchor_texts;
        self.cached_anchors = None;
        self
    }

    pub fn with_batch_shape(mut self, batch_size: usize, seq_len: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self.seq_len = seq_len.max(16);
        self
    }

    pub fn with_max_k(mut self, max_k_passes: usize, k_bptt: usize) -> Self {
        self.max_k_passes = max_k_passes.max(1);
        self.k_bptt = k_bptt.max(1);
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

pub(crate) fn encode_replay_text_with_mask(
    tok: &ByteBpeTokenizer,
    raw: &str,
) -> Option<(Vec<u32>, Vec<f32>)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let raw_ids = tok.encode_with_specials(trimmed);
    if raw_ids.is_empty() {
        return None;
    }
    let mut ids = Vec::with_capacity(raw_ids.len() + 2);
    let mut ws = Vec::with_capacity(raw_ids.len() + 2);
    if raw_ids[0] != BOS_ID {
        ids.push(BOS_ID);
        ws.push(0.0);
    }

    let has_assistant_tag = raw_ids.contains(&ASSISTANT_ID);
    let mut active_role = !has_assistant_tag;
    let mut in_result = false;
    let mut in_err = false;

    for id in raw_ids {
        if id == BOS_ID {
            ids.push(id);
            ws.push(0.0);
        } else if id == SYSTEM_ID || id == USER_ID {
            active_role = false;
            ids.push(id);
            ws.push(0.0);
        } else if id == ASSISTANT_ID {
            active_role = true;
            ids.push(id);
            ws.push(0.0);
        } else if id == RESULT_START_ID {
            in_result = true;
            ids.push(id);
            ws.push(0.0);
        } else if id == RESULT_END_ID {
            in_result = false;
            ids.push(id);
            ws.push(0.0);
        } else if id == ERR_START_ID {
            in_err = true;
            ids.push(id);
            ws.push(0.0);
        } else if id == ERR_END_ID {
            in_err = false;
            ids.push(id);
            ws.push(0.0);
        } else {
            ids.push(id);
            ws.push(if active_role && !in_result && !in_err {
                1.0
            } else {
                0.0
            });
            if id == EOT_ID && has_assistant_tag {
                active_role = false;
            }
        }
    }

    if ids.last().copied() != Some(EOT_ID) && ids.last().copied() != Some(EOS_ID) {
        ids.push(EOT_ID);
        ws.push(if active_role && !in_result && !in_err {
            1.0
        } else {
            0.0
        });
    }

    if ids.len() < 2 || !ws[1..].iter().any(|&w| w > 0.0) {
        None
    } else {
        Some((ids, ws))
    }
}

impl<'a> ConsolidationTarget for GpuDuskConsolidator<'a> {
    type Snapshot = TrainableSnapshot;

    fn snapshot(&self) -> Self::Snapshot {
        self.model
            .snapshot_trainable(self.env)
            .expect("GpuDuskConsolidator::snapshot_trainable failed")
    }

    fn restore(&mut self, snapshot: Self::Snapshot) {
        self.model
            .restore_trainable(self.env, self.kb, &snapshot)
            .expect("GpuDuskConsolidator::restore_trainable failed");
        self.optimizer_reset_done = false;
    }

    fn consolidation_step(&mut self, batch: &[ReplayItem], k_passes: usize) -> Result<f32> {
        if !self.optimizer_reset_done {
            self.model.reset_optimizer_state(self.env)?;
            self.optimizer_reset_done = true;
        }

        let max_raw = self.seq_len + 1;
        let mut encoded: Vec<(Vec<u32>, Vec<f32>)> = Vec::new();

        // 1. Tokenize replay items from DuskEngine priority + generative replay batch.
        for item in batch {
            if let Some((mut ids, mut ws)) = encode_replay_text_with_mask(self.tok, &item.text) {
                if ids.len() > max_raw {
                    ids.truncate(max_raw);
                    ws.truncate(max_raw);
                }
                if ws[1..].iter().any(|&w| w > 0.0) {
                    encoded.push((ids, ws));
                }
            }
        }

        // 2. Lazily pre-tokenize anchor dialogues/texts once (avoid redundant BPE every step).
        if self.cached_anchors.is_none() {
            let mut anchors_enc = Vec::with_capacity(
                self.anchor_dialogues.len() + self.anchor_texts.len(),
            );
            for ex in &self.anchor_dialogues {
                let (mut ids, mut ws) = encode_dialogue_with_mask(self.tok, &ex.turns);
                if ids.first().copied() != Some(BOS_ID) {
                    ids.insert(0, BOS_ID);
                    ws.insert(0, 0.0);
                }
                if ids.len() > max_raw {
                    ids.truncate(max_raw);
                    ws.truncate(max_raw);
                }
                if ids.len() >= 2 && ws[1..].iter().any(|&w| w > 0.0) {
                    anchors_enc.push((ids, ws));
                }
            }
            for txt in &self.anchor_texts {
                if let Some((mut ids, mut ws)) = encode_replay_text_with_mask(self.tok, txt) {
                    if ids.len() > max_raw {
                        ids.truncate(max_raw);
                        ws.truncate(max_raw);
                    }
                    if ws[1..].iter().any(|&w| w > 0.0) {
                        anchors_enc.push((ids, ws));
                    }
                }
            }
            self.cached_anchors = Some(anchors_enc);
        }
        if let Some(ref anchors_enc) = self.cached_anchors {
            encoded.extend(anchors_enc.iter().cloned());
        }

        if encoded.is_empty() {
            return Ok(0.0);
        }

        let step_seed = self
            .seed
            .wrapping_add((self.step_counter as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let packed = pack_encoded_sequences(encoded, self.batch_size, self.seq_len, step_seed);
        let Some(pb) = packed.first() else {
            return Ok(0.0);
        };

        let k_cap = self
            .max_k_passes
            .min(self.model.cfg.max_lora_passes.max(1))
            .max(1);
        let k_eff = k_passes.clamp(1, k_cap);
        let k_bptt = self.k_bptt.clamp(1, k_eff);

        self.model.zero_grads(self.env)?;
        let met = if self.model.cfg.use_bf16 {
            self.model.forward_backward_lm_bf16(
                self.env,
                self.kb,
                &pb.input_ids,
                &pb.targets,
                Some(&pb.weights),
                pb.b,
                pb.t,
                k_eff,
                k_bptt,
                1.0,
                0,
            )?
        } else {
            let masked_targets: Vec<i32> = pb
                .targets
                .iter()
                .zip(pb.weights.iter())
                .map(|(&tg, &w)| if w > 0.0 { tg } else { -1 })
                .collect();
            self.model.forward_backward_lm(
                self.env,
                self.kb,
                &pb.input_ids,
                &masked_targets,
                pb.b,
                pb.t,
                k_eff,
                k_bptt,
                1.0,
                0,
            )?
        };
        if !met.loss.is_finite() {
            anyhow::bail!("GpuDuskConsolidator: non-finite loss ({})", met.loss);
        }
        let gnorm = self.model.adamw_step(
            self.env,
            self.kb,
            self.lr,
            self.weight_decay,
            self.grad_clip,
        )?;
        if gnorm.is_finite() {
            self.step_counter += 1;
        }

        Ok(met.loss as f32)
    }
}
