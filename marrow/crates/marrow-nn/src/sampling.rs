//! Repetition / n-gram penalties and BF16 logit sampling shared by every host-side decoder
//! (`marrow-train` RAG / pass@k decoding and the `haec-harness` chat engine).

use std::collections::{HashMap, HashSet};

use half::bf16;
use marrow_token::{CODE_END_ID, EOS_ID, EOT_ID, PAD_ID, RETRIEVE_END_ID, THINK_END_ID};
use rand::Rng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Applies gentle Keskar-style sign-aware repetition penalty over the last 48 generated tokens
/// AND a 4-gram repetition loop guard over the last 32 generated tokens (softly suppressing any
/// continuation token whose 4-gram would repeat `>= 3` times in the last 32 tokens).
///
/// Exempts closing/stop control tags (`<eot>`, `<eos>`, `</think>`, `</code>`, `</retrieve>`)
/// so repetition control never blocks clean turn or tag termination.
pub fn apply_repetition_and_ngram_penalty(
    logits: &mut [f32],
    recent_tokens: &[u32],
    repetition_penalty: f32,
) {
    let v = logits.len();
    if v == 0 || recent_tokens.is_empty() {
        return;
    }

    // 1. Keskar sign-aware repetition penalty over the last 48 generated tokens.
    if repetition_penalty > 1.0 && repetition_penalty.is_finite() {
        let rep_start = recent_tokens.len().saturating_sub(48);
        let mut seen = HashSet::with_capacity(48);
        for &tok in &recent_tokens[rep_start..] {
            if matches!(
                tok,
                EOT_ID | EOS_ID | PAD_ID | THINK_END_ID | CODE_END_ID | RETRIEVE_END_ID
            ) {
                continue;
            }
            let tid = tok as usize;
            if tid < v && seen.insert(tid) {
                if logits[tid] > 0.0 {
                    logits[tid] /= repetition_penalty;
                } else {
                    logits[tid] *= repetition_penalty;
                }
            }
        }
    }

    // 2. 4-gram repetition loop guard over the last 32 generated tokens.
    // If `[a, b, c, d]` has already occurred >= 2 times in the last 32 tokens and the current
    // trailing 3-gram is `[a, b, c]`, emitting `d` creates a >= 3rd repeat — softly suppress `d`!
    let ngram_start = recent_tokens.len().saturating_sub(32);
    let win = &recent_tokens[ngram_start..];
    if win.len() >= 4 {
        let tail = &win[win.len() - 3..];
        let mut cont_counts: HashMap<u32, usize> = HashMap::new();
        for gram in win.windows(4) {
            if &gram[..3] == tail {
                *cont_counts.entry(gram[3]).or_insert(0) += 1;
            }
        }
        for (cont_tok, cnt) in cont_counts {
            if cnt >= 2 && !matches!(cont_tok, EOT_ID | EOS_ID) {
                let tid = cont_tok as usize;
                if tid < v {
                    let penalty = if cnt >= 3 { 10.0f32 } else { 6.0f32 };
                    logits[tid] -= penalty;
                }
            }
        }
    }
}

/// Samples one token from a single BF16 logit row `[V]` with gentle repetition penalty and
/// 4-gram loop guard, returning `(token_id, raw_logprob, raw_entropy)`.
///
/// Calibration statistics (`raw_logprob`, `raw_entropy`) are always computed against the
/// unpenalized model distribution while token selection uses the repetition-guarded logits.
pub fn sample_from_bf16_logits(
    row_bf16: &[bf16],
    recent_tokens: &[u32],
    repetition_penalty: f32,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut Xoshiro256PlusPlus,
) -> (u32, f32, f32) {
    let v = row_bf16.len();
    let mut raw = Vec::with_capacity(v);
    let mut max_raw = f32::NEG_INFINITY;
    for &x in row_bf16 {
        let xf = x.to_f32();
        if xf.is_finite() && xf > max_raw {
            max_raw = xf;
        }
        raw.push(if xf.is_finite() { xf } else { f32::NEG_INFINITY });
    }
    if !max_raw.is_finite() {
        // Guard against all-NaN / -Inf logits instead of silently emitting PAD_ID (0).
        return (marrow_token::EOT_ID, f32::NEG_INFINITY, 0.0);
    }

    let mut sum_raw = 0.0f64;
    for &xf in &raw {
        if xf.is_finite() {
            sum_raw += ((xf - max_raw) as f64).exp();
        }
    }
    if !(sum_raw > 0.0 && sum_raw.is_finite()) {
        return (marrow_token::EOT_ID, f32::NEG_INFINITY, 0.0);
    }
    let log_z_raw = max_raw as f64 + sum_raw.ln();
    let mut entropy = 0.0f64;
    for &xf in &raw {
        let lp = xf as f64 - log_z_raw;
        let p = lp.exp();
        if p > 1e-12 {
            entropy -= p * lp;
        }
    }

    let mut penalized = raw.clone();
    apply_repetition_and_ngram_penalty(&mut penalized, recent_tokens, repetition_penalty);

    if temperature <= 0.0 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &xf) in penalized.iter().enumerate() {
            if xf > best_v {
                best_v = xf;
                best_i = i;
            }
        }
        let lp = (raw[best_i] as f64 - log_z_raw) as f32;
        return (best_i as u32, lp, entropy as f32);
    }

    let inv_temp = 1.0f64 / (temperature as f64);
    let mut scored: Vec<(usize, f64)> = penalized
        .iter()
        .enumerate()
        .map(|(i, &xf)| (i, (xf as f64) * inv_temp))
        .collect();

    if top_k > 0 && top_k < v {
        scored.select_nth_unstable_by(top_k - 1, |a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(top_k);
    }
    scored.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mx = scored[0].1;
    let mut probs: Vec<(usize, f64)> = scored.iter().map(|&(i, s)| (i, (s - mx).exp())).collect();
    let sum_p: f64 = probs.iter().map(|(_, p)| *p).sum::<f64>().max(1e-12);
    for (_, p) in &mut probs {
        *p /= sum_p;
    }

    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            cum += p;
            keep += 1;
            if cum >= top_p as f64 {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let renorm: f64 = probs.iter().map(|(_, p)| *p).sum::<f64>().max(1e-12);
        for (_, p) in &mut probs {
            *p /= renorm;
        }
    }

    let u: f64 = rng.r#gen::<f64>();
    let mut acc = 0.0f64;
    let mut chosen = probs[0].0;
    for &(idx, p) in &probs {
        acc += p;
        if u <= acc {
            chosen = idx;
            break;
        }
    }
    let lp = (raw[chosen] as f64 - log_z_raw) as f32;
    (chosen as u32, lp, entropy as f32)
}

/// Applies **LoopCD-Logits** (Apple/UIUC, *Decoding Looped Transformers Better for (Almost) Free*,
/// `arXiv:2610.02185`, Oct 2026) with adaptive plausibility truncation `beta_plausibility`.
///
/// Contrasts the strong final loop pass logits `final_bf16` against a weaker earlier loop pass
/// `early_bf16`:
/// `score(y) = (1 + alpha) * log p_final(y) - alpha * log p_early(y)`
/// for plausible tokens satisfying `p_final(y) >= beta_plausibility * max_y' p_final(y')`
/// (masking implausible tail tokens to `-1e4` so dividing by tiny `p_early` never boosts noise).
/// When `alpha <= 0.0`, returns a clone of `final_bf16` unchanged.
pub fn apply_loopcd_logits(
    final_bf16: &[bf16],
    early_bf16: &[bf16],
    alpha: f32,
    beta_plausibility: f32,
) -> Vec<bf16> {
    let v = final_bf16.len();
    if alpha <= 0.0 || v == 0 || early_bf16.len() != v {
        return final_bf16.to_vec();
    }
    let log_softmax = |slice: &[bf16]| -> Option<(Vec<f64>, f64)> {
        let mut mx = f64::NEG_INFINITY;
        for &x in slice {
            let xf = x.to_f64();
            if xf.is_finite() && xf > mx {
                mx = xf;
            }
        }
        if !mx.is_finite() {
            return None;
        }
        let mut sum = 0.0f64;
        for &x in slice {
            let xf = x.to_f64();
            if xf.is_finite() {
                sum += (xf - mx).exp();
            }
        }
        if !(sum > 0.0 && sum.is_finite()) {
            return None;
        }
        let lz = mx + sum.ln();
        let mut lp = Vec::with_capacity(slice.len());
        let mut max_lp = f64::NEG_INFINITY;
        for &x in slice {
            let xf = x.to_f64();
            let val = if xf.is_finite() { xf - lz } else { -1e4 };
            if val > max_lp {
                max_lp = val;
            }
            lp.push(val);
        }
        Some((lp, max_lp))
    };

    let (Some((lp_f, max_lp_f)), Some((lp_e, _))) =
        (log_softmax(final_bf16), log_softmax(early_bf16))
    else {
        return final_bf16.to_vec();
    };

    let beta = (beta_plausibility as f64).clamp(1e-6, 1.0);
    let cutoff = max_lp_f + beta.ln();
    let a = alpha as f64;
    let mut out = Vec::with_capacity(v);
    for i in 0..v {
        if lp_f[i] >= cutoff {
            let guided = (1.0 + a) * lp_f[i] - a * lp_e[i];
            out.push(bf16::from_f32(guided.clamp(-1e4, 1e4) as f32));
        } else {
            out.push(bf16::from_f32(-1e4));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_loopcd_logits_amplifies_late_pass_gain_and_masks_tail() {
        // Token 0: high in early pass (naive/shallow guess), slightly lower in final pass.
        // Token 1: low in early pass, rises sharply in final pass (reasoned answer).
        // Token 2: implausible noise in final pass, very tiny in early pass (must stay masked!).
        let early: Vec<bf16> = [3.0f32, 0.5, -9.0, 0.0]
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let final_l: Vec<bf16> = [2.2f32, 2.0, -5.0, 0.0]
            .into_iter()
            .map(bf16::from_f32)
            .collect();

        let guided = apply_loopcd_logits(&final_l, &early, 0.5, 0.1);
        assert!(
            guided[1].to_f32() > guided[0].to_f32(),
            "LoopCD must promote token sharpened by deeper loop passes: {:?}",
            guided.iter().map(|x| x.to_f32()).collect::<Vec<_>>()
        );
        assert!(
            guided[2].to_f32() <= -1e3,
            "implausible tail token must be masked by beta cutoff"
        );
    }
}
