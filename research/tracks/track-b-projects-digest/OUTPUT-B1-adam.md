# OUTPUT-B1 — Digest of MEANING-BIO-RSI ("ADAM") for "What Makes Us Us"

Source: `/home/yes/New Folder/` (read-only). Read in full: README.md; science/science_grounding_report.md; science/bio_priors.json; include/bio_priors.hpp; results/{adam_emergent_audit,adam_emergent_lexicon,adam_neural_audit,adam_audit,adam_eval_only,meaning_bio_rsi_audit}.json, ablation_12seeds.csv, adam_rust_heldout.csv, human_noninferiority_protocol_48adults.md; agents/adam_manifest.json; include/{adam_neural_core,adam_emergent,adam_rlvr}.hpp. Source skimmed: src/adam_neural_core.cu (tokenizer, kernels, init, generate), src/adam_rlvr.cpp (task generators, OOD probe, verifier, GRPO loop), src/adam_emergent.cpp (lexicon discovery, eval/TopSim, bootstrap, recursive loop, plateau stop). **Not skimmed (stop order):** src/eve_language.cpp and src/tier3_csre.cpp — README/audit-level knowledge only, flagged in §3 and §7. All numbers below are copied from the cited file; nothing is estimated except where marked "≈".

## 1. Architecture in one page

**Substrate.** C++20 + CUDA SM 8.6 + cuBLAS; zero Python, zero pretrained weights, zero external corpus; live `rustc 1.99.1` as verifier; a `#![no_std]` Rust reference crate. Single RTX 3060 12 GB (README.md).

**Transformer** (src/adam_neural_core.cu; include/adam_neural_core.hpp). Pre-norm decoder-only: RMSNorm → RoPE (base 10000) → MHA (hand-written kernel, grid (B·H, T), 256 threads, T ≤ 512) → residual → RMSNorm → SwiGLU FFN → residual; final RMSNorm + untied LM head. AdamW (wd 0.01, no decay on RMSNorm gammas), cosine LR with warmup, grad-clip 1.0 (SFT) / 0.5–0.8 (RL). Tokenizer: byte-level UTF-8 (0–255) + 8 structural tags (BOS, EOS, PAD, PROMPT, THINK, CODE, ANS, SEP) + 16 opaque proto-language tokens `<E0>..<E15>` (ids 264–279) + 4 channel tags (SPEAK, LISTEN, MSG, PROPOSE) → V = 288. Init: residual-scaled normal via Philox4x32-10 Box–Muller (deterministic).

**Presets.** small D=256, L=6, H=8, FF=688, T=256 → 4,893,952 params; medium D=384, L=8, H=8, FF=1024, T=384 → audit reports 14,365,056 (the current header formula gives 14,383,488 — small mismatch, header likely edited after the run); large D=512, L=12, H=8, FF=1360, T=384 → 37,958,144 (exact: V·D + L·(2D + 4D² + 3·FF·D) + D + V·D).

**Memory.** Large (adam_emergent_audit.json): allocated 4,068.68 MiB, NVML peak 4,192 MiB — flat params/grads/m/v + 1-byte wd-mask, plus one activation slab sized for max_batch 16 × T 384 including B·H·T² attention probs. Medium (adam_neural_audit.json): 2,198.74 MiB allocated, 4,532 MiB NVML peak. Hard cap constant VRAM_HARD_CAP_GIB = 10.5 (bio_priors.hpp).

**Inference.** Batched greedy or top-p, but **no KV-cache**: a full forward every step, and the entire B×T×V logits tensor is copied to host for sampling (adam_neural_core.cu L1037–1157). "Hard channel lock" = logit range restricted to [264, 279] for the Speaker; EOS is suppressed in channel mode.

**Verification loop** (adam_rlvr.cpp L636–695). Generate → extract code (≤1024 B, must contain `fn `) → `rustc --edition=2021 --crate-type=lib -O` → link a test binary with a nix gcc wrapper → `timeout 3s` run. Reward 0 / 0.25 (compiles) / 1.0 (tests pass). Up to 8 parallel rustc threads. Every call is logged to a ProvenanceCostLedger (gpu_env_steps, gpu_wall_seconds, gpu_energy_joules, rustc_tool_calls, rustc_cpu_seconds).

**Integrity.** Finite-difference gradient check over 21 parameter blocks before any training (large: max_rel_err 9.37e-3, worst L0.wgate; medium: 8.44e-3, worst L1.wq). FIPS SHA-256 over checkpoint (params + full AdamW m,v + ledger); double reload + params_sha256 equality → `params_bit_exact = true` in all three neural audits. Symbolic tier: three static VRAM slabs (OracleArena/MailboxArena/AgentArena, 2,624 MiB), SHA-256 spine lock, Philox replay, "negative 1-scalar leak caught" canary (meaning_bio_rsi_audit.json).

## 2. Biological priors (science/bio_priors.json; include/bio_priors.hpp)

| Gene | Mechanism in code | gnomAD pLI / oe_lof / LOEUF | Rent = 1/LOEUF | GTEx TPM BA9 / Hippo / Cereb | Derived constants |
|---|---|---|---|---|---|
| GRIN2B | Stage 1–2 plasticity gate | 1.000 / 0.0437 / 0.0918 | 10.8957 | 6.459 / 2.588 / 0.578 | hippo frac 0.3536; BA9 frac 0.278525; cereb 0.043358 |
| GRIN2A | Stage 3–4 stability anchor | 1.000 / 0.1940 / 0.2771 | 3.6092 | 16.731 / 4.731 / 12.753 | BA9 stability 0.721475; cereb 0.956642 |
| CAMK2A | residual anchor h_{t+1} = h_t + g_t ⊙ Δ_t | 1.000 / 0.0884 / 0.1660 | 6.0228 | 482.131 / 313.303 / 10.777 | anchor ratio 1.538865; STRING GRIN2B↔CAMK2A exp 0.978 (GRIN2A↔CAMK2A 0.154) |
| CREB1 | sleep-replay consolidation | 1.000 / 0.0476 / 0.1498 | 6.6741 | 4.85 / 3.52 / 9.541 | CREB1↔CAMK2A 0.887; CONSOLIDATE_EVERY_STEPS 256 |
| ADORA1 ↔ DRD1 | fatigue dampens exploration: w_I(t) = w_I0·(1 − 0.702·P_sleep) | 0.871 / 0.301 / 0.595 ; 0.9998 / 0.0842 / 0.2649 | 1.6808 ; 3.7750 | ADORA1 40.519 / 28.812 / 27.471 | antagonism 0.702 (exp 0.328); cortical gain 1.406324; ATP/adenosine MW 1.897845; sleep trigger 0.721475 |
| FOXP2 | grounded language projection (EVE) | 1.000 / 0.1037 / 0.1680 | 5.9539 | 0.937 / 0.122 / 0.191 | BA9/hippo enrichment 7.680328 |
| BDNF / NTRK2 | organ split / branching | 0.9996 / 0.0514 / 0.2439 ; 1.000 / 0.1376 / 0.2188 | 4.1003 ; 4.5702 | BDNF 1.914 / 1.663 / 3.512; NTRK2 59.759 / 33.541 / 16.323 | STRING NTRK2↔BDNF 0.999 |
| CHRNA7 | epistemic precision weight | 0.9207 / 0.3540 / 0.5310 | 1.8833 | — | MPC_W_EPISTEMIC_IG 0.4989 (= CHRNA7/DRD1) |
| PRKAA1 | AMPK compute rent | 0.3872 / 0.4039 / 0.5723 | 1.7474 | 9.184 / 7.561 / 18.008 | MPC_W_COMPUTE_RENT 0.1604 (= PRKAA1/GRIN2B) |
| ARC | transient tagging / pruning | 0.0495 / 0.4994 / 0.8471 | 1.1805 | 22.783 / 22.87 / 3.4 | — |

**Ontogenetic stages** (`stage_plasticity`, bio_priors.hpp L100–108): Stage1 Birth **0.7072** (2× adult hippocampal fraction) → Stage2 Childhood **0.3536** → Stage3 Adolescence **0.278525** → Stage4 Adult **0.043358**; mapped onto Tier 0/1 → Tier 1/2 (EVE language) → Tier 3 (CSRE duels) → Tier 4 (NVRTC-compiled organs). Other hard constants: EPROCESS_ALPHA_GATE 0.05, RETENTION_MAX_DROP_PTS 3.0, RSI_MIN_GAMMA_MARGIN 0.05, CSRE_DUEL_EVERY_STEPS 1024, EXPLORE_GRAPH_TICKS 64, DIALOGUE_GRAPH_TICKS 16, MPC_W_CVAR_RISK 0.5528, LAMBDA_{MDL,SCOPE,OP,SIGREG,METABOLIC} = 0.12/0.25/0.20/0.15/0.08. Structural: PDB 7UJT at 2.10 Å; AlphaFold Q9UQM7 pLDDT 85.81, domains 8–308 / 339–471.

**Honest note.** These priors parameterise the *symbolic* tier (organ LR, MPC weights, sleep cadence, rent weights). The neural RLVR/emergent runs do not consume any of them; plasticity values never touch the transformer's learning rate.

## 3. Training protocols exactly as implemented

**(a) SFT** (adam_rlvr.cpp L1046–1083). B = 16; each batch 25% Rust-synthesis / Rust-algorithms / Rust-repair / bilingual CoT, procedurally generated per step. Prompt tokens masked (weight 0), response tokens weight 1/N. Warmup 80 steps, then cosine with 8% floor; sft_lr 8e-4; wd 0.01; clip 1.0. Sequences packed to a multiple of 16 up to T.

**(b) RLVR ("GRPO")** (adam_rlvr.cpp L1125–1236). 16 rounds × 12 prompts × K = 4 rollouts; gen_len = min(200, T/2 + 24); temperature 0.72, top-p 0.92; 50% of prompts on algorithms. Reward 0 / 0.25 / 1.0. Advantage = clamp((r − mean)/std, −0.30, +1.50), applied as the per-token weight on the *sampled* tokens through the same CE loss. That is REINFORCE with a group baseline — **no importance ratio, no clipping, no KL term** (on-policy, so unbiased, but not GRPO in the clipped sense). Groups with std ≈ 0 get no gradient unless the rollout passed, in which case it gets +0.30 (expert-iteration fallback). After each round: Verified Skill Replay (buffer ≤ 512, SFT at 0.5× lr on passed rollouts). Monotonic gate: RLVR weights adopted only if post pass@1 ≥ pre − 0.1 pp, else rollback to the SFT checkpoint.

**(c) Task families** (`make_rust_algorithm_task`, L321–527). Eight templates: sum ≥ th, max/min, reverse, insertion sort asc/desc, binary-search index / lower-bound, gcd, fib / factorial, pow / sum 1..=n; plus struct synthesis, error-code repair, and arithmetic CoT. Variation is surface only: function/variable names, EN vs FR prompt, constants. "Held-out" benchmark = the *same generators* with seeds 900001 + i·7919 etc. **OOD probe** (`build_ood_hard_rust_probe`, L900–955): is_prime, palindrome, kadane, is_sorted, two_sum, dot_product, popcount, digital_root, second_max, rotate_left1 — never trained.

**(d) Emergent protocol** (adam_emergent.cpp). Phase 1: SFT 3000 steps with zero E-token exposure. Phase 2 `discover_zero_label_lexicon` (L517–586): the SFT'd speaker — whose E-token embeddings and LM-head rows have **never received a gradient** — samples K = 32 messages per concept at T = 1.15 / top-p 0.98 under the channel lock; the most frequent message with Hamming ≥ 2 to already-claimed codes is chosen; the codebook is frozen. Then 700 "iterated learning" steps of *supervised* CE: 5 speaker slots (weight 2.2) + 6 listener slots (1.1) + 5 four-domain anchor slots; lr 0.35× cosine. This is self-distilled SFT of an arbitrary codebook, not RL emergence.

**(e) Recursive epochs** (L1238–1648). (A) 4 rounds × 8 prompts × K = 4 closed-loop Speaker → Listener GRPO; R = 1.0 (pass + cycle-consistent), 0.85 (pass), 0.20 (compile), 0; advantage clamp [−0.12, 1.5]; speaker weight ×1.8. (B) Self-proposer: 16 proposals = an observed message + a random new signature (half with one mutated token) → Listener → rustc **compile-only** (empty unit tests, code ≥ 45 bytes) → Speaker reflection == proposal → "fixed-point cycle" harvested into replay. (C) Weakness-targeted RLVR on the lowest-scoring natural domain (2 rounds × 8 × 4). (D) 48 replay-consolidation steps, then eval. Plateau rule: stop after 3 epochs without ≥ 0.25 pp composite gain, or at ceiling (composite ≥ 99.5% and cycle ≥ 95%).

*(Not read: eve_language.cpp — README describes a Top-16 chart parser with bitemporal SoA workspace and machine-checkable explanation certificates; tier3_csre.cpp — Explorer vs Falsifier-Consolidator duels under an anytime e-process gate, α = 0.05, driving rustc on E0382/E0596/E0502/E0499.)*

## 4. Exact results

**Flagship emergent run** (large, 37,958,144 params; results/adam_emergent_audit.json). stop_reason EMPIRICAL_PLATEAU; best_epoch 1; best_composite_heldout 99.1667. Epoch composite 0–4: 98.75 / 99.1667 / 98.75 / 98.75 / 98.75. Final 4-domain held-out (same-generator seeds): synth 24/24, alg 24/24, repair 16/16, CoT 24/24 → pass@1 100.00%, pass@4 100.00%. **OOD unseen probe: compile@1 9/10, pass@1 0/10, pass@4 0/10 — identical in all five epochs.**

**Emergent communication** (48 held-out tasks; adam_emergent_audit.json + adam_emergent_lexicon.json). Listener compile 46, unit pass 46, cycle-consistent 46 → comm pass@1 95.83%, cycle 95.83%. unique_messages_used 16; **message_entropy_bits 4.0000; topographic_similarity −0.1282**; compression 28.43×; random-chance ceiling 31.25%. Lexicon: 16 concepts → 16 distinct 4-token codes; sort_asc and slice_sum_gt at 2/3 (66.67%), all others 3/3. Self-proposer per epoch: self_verified 0/16/16/16/16, cycles 0/9/9/10/8 → total_self_cycles_harvested 36. **Provenance ledger: gpu_env_steps 17,048,640; gpu_wall_seconds 3,374.9754; gpu_energy_joules 236,997.98 (≈70 W); rustc_tool_calls 10,760; rustc_cpu_seconds 1,278.26.**

**Medium RLVR run** (14,365,056 params, resumed; adam_neural_audit.json). sft_steps 2000, loss 0.01991 → 0.00049, 21,372 tok/s; RLVR 16 rounds, 731 verified discoveries, mean reward 0.96458 → 1.00000. Held-out after SFT **identical** to after RLVR: synth 24/24, alg 24/24, repair 7/16 (compile 9/16), CoT 24/24 → 89.77% pass@1 and pass@4. **OOD: compile 8/10, pass@1 0/10, pass@4 0/10.** Ledger: 17,568,896 tokens; 1,192.02 s; 124,078.42 J (≈104 W); 3,384 rustc calls; 338.45 s.

**Symbolic agent `adam`** (adam_audit.json; adam_manifest.json; adam_rust_heldout.csv). 16 GPU physics organs, 18 Rust coding organs, 22 EN / 22 FR grounded labels (55 lexemes), ontogenetic_stage Stage4_Adult after 4 epochs; CSRE params probe_amp 0.55/2.30, ivf_sigma 0.48, attribution gate 0.025, organ_lr 0.24, warm_probe_ticks 4. Rust repair: train 18/18; held-out single-bug 18/18 vs baseline 14/18; multi-bug 8/8 vs 6/8; OOD 4/4 refused cleanly, 0 false edits; rustc calls 68 vs 119 (−42.86%), paired sign-flip p = 0.00391. World transfer: GenA warm 94.87%, GenB held-out 90.87%, GenC 92.33%; CSRE γ 1.3098, e-process adopted; Tier-4 PTX 65,956 Gexp/s bit-exact; 1,000 Rust invariants. EVE: EN/FR single-clause, 3-clause, coreference all 100%; clarify 100%; refusal F1 1.0; certificate validity 100%; 0.053 ms/turn over 148 turns. Ledger: 14,942,208 env steps; 0.459 s GPU wall; 18.88 J; 429 rustc calls; 23.78 s; 210 human utterances (735 s).

**Full Sprint 0–5 suite** (meaning_bio_rsi_audit.json). 12 seeds × 3 generators: full transfer 89.33% (GenA 91.80 / GenB 85.88 / GenC 90.32); warm retrieval 91.28%; false recall 0%. Ablations: no organs 25.00% (diff 64.33, CI [63.59, 65.10], perm/McNemar p = 0.00049, wins 12–0); passive 64.03%; scripted 77.59%; warm-vs-cold cost 31.25%; frozen γ 1.000 vs CSRE 1.284; no-falsifier retention drop 10.33 pp vs 0.39. Ledger: 427,819,008 env steps; 12.25 s; 960.39 J (78.55 W); 49 rustc calls; 1.91 s. Claim rung: `transferred`; 48-adult non-inferiority protocol `READY_FOR_EXECUTION`, not run.

## 5. Sharp diagnosis

**Why 100% in-distribution became 0/10 OOD.**

1. *The "held-out" set is not held out at the level that matters.* Train and eval draw from the same ~11 template generators; only names, language and constants vary. Pass@1 = 100% measures template completion under surface perturbation, not algorithm induction.
2. *Memorisation by construction.* SFT loss 0.00049 after 2k steps on 17.6M tokens with a 14–38M byte-level model; T = 384 holds exactly one template. No data or loss term pressures loops/conditions to become composable primitives.
3. *RLVR had nothing to optimise.* Mean reward at round 0 was 0.965 → group std ≈ 0 → advantage ≈ 0 for nearly every group; post-RLVR eval is byte-identical to post-SFT. 768 rollouts cannot discover a new algorithm family even in principle. RLVR sharpened a saturated policy; it did not widen it.
4. *The OOD probe needs primitives absent from every template*: modulo/primality, nested loops (two_sum), running-max tracking (kadane, second_max), shifts/masks (popcount), in-place rotation. The model has the *grammar* (9/10 compile) but no semantic substrate — syntax generalised, meaning did not.
5. *Sampling adds nothing*: pass@4 = pass@1 everywhere; the distribution has collapsed to one template per prompt family.

**Why the emergent code is a non-compositional lookup (one-to-one hash).**

1. The codebook was fixed by `discover_zero_label_lexicon` from a speaker whose E-token embeddings and LM-head rows had never been trained. Codes are random projections of the hidden state; the only constraint applied was uniqueness (Hamming ≥ 2) — an injective map by fiat.
2. It was then taught by supervised CE as a 1-to-1 mapping and frozen. Nothing in bootstrap, GRPO (R ∈ {0, 0.2, 0.85, 1.0}) or cycle-consistency rewards *recombination*; every signal rewards being a reliable key.
3. *The numbers are tautological.* 16 concepts × 3 held-out tasks, one dominant code each, uniform use → H = log2(16) = 4.0000 bits exactly. "4 bits" is the entropy of a 16-way uniform enum; the channel carries log2(16) bits — an index. "Compression 28.43×" counts bytes of code the *listener* already memorised (reference implementations), not information in the channel.
4. *TopSim −0.128* (Pearson over 120 pairs; semantic distance = Hamming over 4 hand-coded integer features) is indistinguishable from zero and slightly negative. Related pairs share no positional structure: sort_asc `<E5><E10><E7><E3>` vs sort_desc `<E8><E6><E14><E2>`; bsearch_idx `<E6><E9><E4><E9>` vs bsearch_lb `<E0><E3><E13><E8>`; rec_fib `<E15><E8><E1><E6>` vs rec_fact `<E8><E2><E8><E10>` — zero same-position overlap. Tokens are reused across unrelated codes (E0 in codes 0, 8, 13; E8 in 6, 10, 11) at random positions — the signature of a hash over a 16-symbol alphabet.
5. *The listener's job is small.* The signature narrows candidates to a 3–4 member family (hence the 31.25% ceiling); the message only picks within the family. 95.83% is a memorised family-internal ID lookup; the two failures are the concepts with a near-twin.
6. *Cycle consistency* (Speaker(anonymise(listener output)) == m) is a fixed point of the same memorised map — it certifies determinism, not grounding.
7. *The "self-recursive" RSI component verified with empty unit tests* (compile-only, ≥ 45 bytes): 16/16 "verified", 9/16 cycles. That is a reward-farmable metric — any syntactically valid function passes it.

**What this says about small transformers + RLVR without grounded compositional structure.** A binary verifier can only redistribute probability mass inside the policy's existing support. When SFT has saturated the in-distribution reward, group-relative updates have zero advantage variance and act as a no-op; when they do act, they sharpen the template. Emergent-communication protocols produce hashes whenever (i) the codebook is arbitrary and frozen and (ii) every message is scored only as a whole. Compositionality requires pressure to encode *novel combinations* of known factors — held-out meanings, not held-out seeds — and a listener that cannot solve the task from the signature alone.

## 6. Keep / discard / fix for "What Makes Us Us"

**Keep.**
- Engineering spine: hand-written CUDA kernels with a mandatory 21-block finite-difference gradient check before training; FIPS SHA-256 checkpoint of params + AdamW state + cost ledger; double-reload bit-exactness; NVML Joules telemetry; Philox deterministic seeding; separate Oracle/Agent translation units with an opaque `ObservationSlice` (a ready-made zero-escape information barrier).
- Verifier harness: rustc pipeline, 0/0.25/1.0 shaping, 8-thread parallel verification, 3 s timeout, per-call cost ledger.
- Honesty scaffolding: a family-level OOD probe reported every epoch; `agi_claimed=false` / `near_human_claim_permitted=false` in every artifact; monotonic adoption gate with rollback; plateau early stopping (patience 3, min_delta 0.25 pp) with best-checkpoint selection.
- Ontogenetic plasticity schedule as a curriculum prior (0.707 → 0.354 → 0.279 → 0.043) — a natural fit for phase-wise LR/plasticity decay in a looped core.
- The compute calibration points in §7.

**Discard.**
- Template-procedural generators as the training distribution; "held-out = other seeds" evaluation.
- Untrained-speaker lexicon seeding + freeze + CE (guaranteed hash).
- TopSim over 4 integer features on 16 concepts; message-level entropy as an "information" metric.
- EN/FR surface variation as a generalisation axis; compile-only self-verification as "RSI".
- Symbolic "GPU physics organs" / bit-sliced DAG tiers — unrelated to a neural agent (0.36–0.46 s GPU wall for 12–15 M env steps shows it is not GPU-bound learning).

**Fix.**
- Hold out at *structure* level (family, primitive composition); treat in-distribution pass@1 as a sanity check only.
- Ground in execution: put input/output test cases in the prompt so the policy must infer the algorithm; reward = held-out test pass rate with a template-similarity penalty.
- Make RLVR informative: curriculum so that reward sits well below 0.9 (measured here: 0.965 at start → no change); larger K; true clipped ratios if rollouts are reused.
- Reward-farming detection (directly relevant to the new project): flag (a) metric-proxy gaming (compile-only self-verify), (b) eval leakage — an ID–OOD gap of 100% vs 0% should auto-trigger an audit, (c) replay over-fit (48 consolidation steps per epoch on ≤ 512 items).
- For a looped-transformer core: KV-cache is absent and sampling is host-side with full B×T×V logit copies per step; a looped core multiplies forward passes, so this must be rebuilt (device-side sampling, KV cache). Budget: 37.96M params + AdamW + activations = 4.07 GiB allocated (4.19 GiB peak), leaving ≈7 GiB on the 3060 for loop state / KV.
- Byte-level tokenizer at T = 384 fits one short Rust function; an English-speaking coder agent needs longer context or sub-word tokens.

## 7. Compute budgets actually used on the RTX 3060

| Run | Params | VRAM alloc / NVML peak | GPU tokens (env steps) | GPU wall | Energy | Avg W | rustc calls | rustc CPU s | Source |
|---|---|---|---|---|---|---|---|---|---|
| adam_emergent (large) | 37,958,144 | 4,068.68 / 4,192 MiB | 17,048,640 | 3,374.98 s (56.2 min) | 236,997.98 J | ≈70.2 | 10,760 | 1,278.26 | adam_emergent_audit.json |
| adam_neural (medium, resume) | 14,365,056 | 2,198.74 / 4,532 MiB | 17,568,896 | 1,192.02 s (19.9 min) | 124,078.42 J | ≈104.1 | 3,384 | 338.45 | adam_neural_audit.json |
| adam (symbolic, audit) | — | 2,624 static / 2,736 MiB | 14,942,208 | 0.459 s | 18.88 J | — | 429 | 23.78 | adam_audit.json |
| adam (manifest) | — | — | 11,796,480 | 0.357 s | 13.95 J | — | 126 | 8.17 | adam_manifest.json |
| Full Sprint 0–5 suite | — | 2,624 / 2,736 MiB | 427,819,008 | 12.25 s | 960.39 J | 78.55 | 49 | 1.91 | meaning_bio_rsi_audit.json |

Throughput: SFT 21,372 tok/s (medium, B = 16, T ≤ 384); end-to-end 17.57M tokens / 1,192 s ≈ 14.7k tok/s. Caveat on the ledger: `gpu_wall_seconds` is a phase timer that *includes* rustc verification, and energy = NVML power sampled at phase boundaries × that wall, so CPU verification time is billed as GPU time — fix the ledger design before reusing it. Emergent run shape: 3,000 SFT + 700 bootstrap + 5 epochs × (16 comm rounds + 32 RLVR rollouts + 48 consolidation steps); 10,760 rustc calls at ≈0.12 s CPU each. The whole flagship experiment is a ≈56-minute job on one 3060.

Config actually used (README command line): `--train-adam-emergent --scale large --sft-steps 3000 --bootstrap-steps 700 --max-epochs 10 --patience 3 --batch 16 --best-ckpt agents/adam_best.ckpt`; medium: `--scale medium --sft-steps 2000 --rlvr-rounds 16 --batch 16 --resume`. Checkpoints present: agents/adam_best.ckpt (SHA-256 25052f50…), adam_neural.ckpt (0697f303…), adam_neural_small.ckpt, adam.adamckpt (42,064 B, 1f5cd1c4…). Total tree 662 MB, source 14,175 lines.
