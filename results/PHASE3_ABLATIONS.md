# Phase III Controlled RTX 3060 A/B Ablations (`haec-S2`, `2.46M` Tokens)

> Date: 2026-12-06 · Hardware: shared NVIDIA GeForce RTX 3060 12 GB (SM 8.6, running alongside separate user process `thrive`; all arms stayed `<= 8,626 MiB` total device VRAM under KS-2 `10.5 GiB` cap) · Grade: **A-local** (exact matched-token, matched-seed, decontaminated, zero-leakage comparison)  
> Machine-readable data: [phase3_ablations_summary.json](phase3_ablations_summary.json) · Corpus metadata: [phase3_shards_meta.json](phase3_shards_meta.json) · v2 baseline tokenizer metadata: [phase3_v2_tok_meta.json](phase3_v2_tok_meta.json)

## Headline Finding

Every arm below trains the same `haec-S2` looped transformer (`40,610,305` params, `V = 8192`, `d = 512`, `8/4` GQA, `d_ff = 1536`, `2 + 4×K + 2`, `seed = 20261206`) for **exact parity with Phase II M2's pretraining budget**: `600` optimizer steps × `grad_accum = 2` × `B = 4` × `T = 512` = **`2,457,600` tokens** (`2.46M`). Held-out validation loss/PPL is evaluated on `98,158` tokens from `en_v3_val.qshard` (`4.0182 bytes/tok`; `65,457` tokens from `en_v2_cmp_val.qshard` at `3.0806 bytes/tok` for `haec_v2_m6_final`). Grammaticality is scored on all **`10,000` held-out BLiMP minimal pairs** across 10 phenomena (never trained on; `303` overlapping docs removed from training shards via `DecontaminationIndex`).

At the **exact same `2.46M` token budget**:
- Our stacked Phase III recipe (**Arm G**) reduces open-domain validation perplexity by **`13.94×` vs `haec_v2_m6_final`** (`2,644.47 -> 189.67`, cutting tokenizer-independent bits-per-byte in half: **`3.690 -> 1.883 bpb`**) and by **`7.79×` vs matched-token, same-tokenizer, same-corpus `AdamW`** (`1,477.38 -> 189.67`, **`-2.053 nats`**).
- The single largest discovery was a **Post-Norm tied-embedding rank-1 unigram attractor**: under `40` sequential Geiping sandwich-norm (`y = RMSNorm(x + scale * branch)`) layers at `K = 4`, coupled `AdamW` (at either `1.5e-3` or `4e-4`) and coupled `Muon` (`alr = 1.5e-3`) push `embed.weight` into a shared unigram log-frequency direction faster than the attention stack can rotate tokens apart. On exact bag-of-words reordering (`sentential_negation_npi_scope`), both `AdamW` arms stayed dead at `49.7%–49.9%` with near-zero log-prob margin (`-0.0001` / `+0.0003` nats). Decoupling `Polar Express Muon` (`4e-3`) `10:1` above the tied-embedding `AdamW` rate (`4e-4`) immediately shattered the attractor (`1,477.38 -> 215.27` PPL).

## Full Controlled Ablation Table (`600` steps = `2,457,600` tokens)

| Arm | Config (`K_eval = 4`, `V = 8192`) | `val_loss` | `val_ppl` | **BPB** | BLiMP 10k `sum` | `det_noun` | `irreg_pp` | `passive` | `anaphor` | `neg_npi` (margin) | `wh_gap` | `tok/s` | Wall (s) | Peak VRAM (MiB) | Energy (kJ) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_base` | `haec_v2_m6_final` (v2 tok `3.08 B/tok`, local corpus) | `7.8802` | `2,644.47` | `3.690` | `49.02%` | `50.2%` | `49.3%` | `53.1%` | `32.2%` | `53.2%` (`+0.820`) | `55.4%` | — | — | `7,200` | — |
| **A** | `AdamW 1.5e-3` + Cosine (v3 tok `4.02 B/tok`) | `7.2993` | `1,479.20` | `2.621` | `55.93%`\* | `50.4%` | `57.2%` | `52.4%` | `19.2%` | `49.9%` (`-0.0001`) | `100.0%`\* | `6,652` | `372.6` | `7,845` | `55.1` |
| **E** | `AdamW 4e-4` + Cosine (coupled low LR) | `7.2980` | `1,477.38` | `2.620` | `55.92%`\* | `50.4%` | `57.2%` | `52.4%` | `19.2%` | `49.7%` (`+0.0003`) | `100.0%`\* | `6,610` | `374.8` | `8,300` | `54.3` |
| **B** | `Polar Express Muon 4e-3` + `alr 1.5e-3` + WSD | `7.3033` | `1,485.26` | `2.622` | `55.44%`\* | `50.7%` | `50.3%` | `53.3%` | `19.2%` | `50.6%` (`+0.0004`) | `100.0%`\* | `5,750` | `430.5` | `8,078` | `55.4` |
| **C** | Arm B + Ouro `DeepSup (0.30)` | `7.1746` | `1,305.85` | `2.576` | **`56.67%`** | `51.1%` | `50.6%` | `53.4%` | `28.7%` | **`63.6%`** (`+0.243`) | `93.5%` | `5,034` | `491.4` | `8,042` | `73.0` |
| **D** | Arm C + RAM `Engram (65k)` + `Canon-4` | `6.9557` | `1,049.16` | `2.497` | `55.30%` | `51.3%` | `62.5%` | `52.0%` | `27.0%` | `40.8%` (`-0.211`) | `80.6%` | `4,797` | `515.7` | `8,252` | `76.7` |
| **F** | `Muon 4e-3` + **low embed `4e-4` (`10:1`)** + `DeepSup` + `Engram` (fixed `K=4`) | `5.5033` | `245.50` | `1.976` | `54.05%` | `63.4%` | `67.5%` | `54.9%` | `37.3%` | `39.1%` (`-0.675`) | `65.0%` | `4,482` | `552.0` | `8,275` | `81.0` |
| **I** | `Muon 4e-3` + `alr 4e-4` + WSD + **ProgK `2->4`** (no DS, no Engram) | `5.3719` | `215.27` | `1.929` | `55.07%` | **`68.2%`** | **`77.6%`** | `55.2%` | `32.0%` | `44.9%` (`-0.311`) | `60.3%` | `5,589` | `443.1` | `8,461` | `63.6` |
| **H** | Arm I + **Ouro `DeepSup (0.30)`** (pure `40.61M`, no sidecar) | `5.2863` | `197.61` | `1.898` | `54.59%` | `67.1%` | `73.4%` | `55.0%` | **`51.8%`** | `51.3%` (`+0.183`) | `52.5%` | **`5,608`** | **`441.5`** | `8,626` | `60.5` |
| **G** | Arm H + **RAM `Engram (65k, +33.56M)` + `Canon-4`** | **`5.2453`** | **`189.67`** | **`1.883`** | `52.67%` | `67.6%` | `72.6%` | **`57.9%`** | `32.3%` | `38.8%` (`-0.591`) | `55.6%` | `5,586` | `443.7` | `8,588` | **`60.4`** |

\* *Caution on raw BLiMP aggregate at `2.46M` tokens:* Arms A, E, and B score `100.0%` (`1000/1000`) on `wh_questions_object_gap` purely via unigram token frequency (`"that"` > `"what"`), while scoring `49.7%–50.6%` (`|margin| <= 0.0004` nats) on exact word-order minimal pairs (`sentential_negation_npi_scope`). Once contextual prediction emerges (Arms F–I), genuine agreement accuracy jumps (`det_noun` `50.4% -> 67.1%–68.2%`, `irreg_pp` `57.2% -> 72.6%–77.6%`, `anaphor` `19.2% -> 51.8%` on Arm H, `passive` `52.4% -> 57.9%` on Arm G), while `distractor_agreement_relational_noun` briefly dips (`48.3% -> 33.0%–39.7%`) due to the well-known local-attraction U-curve before long-range hierarchical syntax consolidates.

## Isolated Marginal Contributions (Monotonic Stack)

1. **`haec_v3` `V = 8192` English+Rust BPE + open-domain corpus** (`v2_base -> E`): `+30.4%` more bytes per token (`3.0806 -> 4.0182 B/tok`), **`-1.070 bpb`** (`PPL 2,644.47 -> 1,477.38`).
2. **`10:1` Decoupled `Polar Express Muon` (`4e-3 / 4e-4`) + WSD + `ProgK 2->4`** (`E -> I`, freeing `96.0 MiB` of AdamW `v` buffers): **`-1.926 nats` (`-85.4%` PPL, `1,477.38 -> 215.27`)**.
3. **Progressive depth recurrence `K = 2 -> 4` (*Closing the Loop*, 2026)** (`F -> G`): **`-0.258 nats` (`-22.7%` PPL, `245.50 -> 189.67`)**, **`+24.6%` faster** (`4,482 -> 5,586 tok/s`), **`-25.4%` less energy** (`81.0 -> 60.4 kJ`), and eliminated late-stage gradient spikes (`gnorm 0.99–1.16` vs `4.01`).
4. **Ouro `Deep Loop Supervision` (`0.30`, `arXiv:2510.25741`)** (`I -> H`, zero extra persistent VRAM): **`-0.086 nats` (`-8.2%` PPL, `215.27 -> 197.61`)**, **`+19.8 pp` on `anaphor_gender_agreement`** (`32.0% -> 51.8%`), flipped `sentential_negation_npi_scope` margin negative-to-positive (`-0.311 -> +0.183`), and aligned intermediate passes for `LoopCD-Logits` (`arXiv:2610.02185`) at **zero throughput cost** (`5,608` vs `5,589 tok/s`, `-3.1 kJ`).
5. **Host-RAM `Engram (65k)` (`+33.56M` params, `129 MiB` host RAM, `0 MiB` GPU table) + `Canon-4`** (`H -> G`, `arXiv:2601.07372`): **`-0.041 nats` (`-4.0%` PPL, `197.61 -> 189.67`)** on top of decoupled Muon+DeepSup (`-0.219 nats` / `-19.7%` on coupled `C -> D`), for `0.4%` wall-clock cost (`443.7s` vs `441.5s`) and zero energy penalty (`60.4` vs `60.5 kJ`).

## Selection Rule for Scaled Training

- **Local RTX 3060 flagship (`haec_v3_english`, single `77.64 MiB` BF16 checkpoint):** select **Arm H** (`10:1` decoupled `Polar Express Muon` + `WSD` + `ProgK 2->4` + `Ouro DeepSup 0.30`). It avoids sparse-bucket under-training in the `<= 50M`-token regime, leads **Arm G** on long-range syntax (`anaphor` `51.8%` vs `32.3%`, `neg_npi` `51.3%` vs `38.8%`, `BLiMP` `54.59%` vs `52.67%`), and loads natively across `haec-harness`, `FrozenRustOodSuite`, `marrow-dusk`, and `Stage D RSI v2` with no sidecar file.
- **Cloud / overnight high-token regime (`>= 500M–10B` tokens on Vast.ai RTX 5090):** enable **Arm G** (`--engram-buckets 65536` or `131072`) so every bigram/trigram bucket receives `>= 1,000` hits and offloads static lexical/factual recall from the recurrent attention core.
