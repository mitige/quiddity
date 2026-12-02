# Track B — adam (MEANING-BIO-RSI), magi, faith, despair (lead-authored)

## B1. MEANING-BIO-RSI / `adam` (`~/New Folder`)

**Thesis:** biologically grounded general intelligence + bounded RSI on one RTX 3060; "every biological control law parameterised from live human databases" (gnomAD v4, GTEx v2, STRING v12, Reactome, UniProtKB, HPA, QuickGO, PubChem, PDB 7UJT, AlphaFold Q9UQM7). C++20 + CUDA SM 8.6 + `#![no_std]` Rust. Zero Python in the hot loop, zero pretrained LLMs, zero external text corpus.

**Biological priors actually compiled in (`include/bio_priors.hpp`):**

| Constant | Value | Source → mechanism |
|---|---|---|
| STAGE1_BIRTH_PLASTICITY | 0.7072 | 2× adult hippocampal GRIN2B fraction |
| STAGE2_CHILDHOOD_PLASTICITY | 0.3536 | GTEx hippocampus GRIN2B/(2A+2B) |
| STAGE3_ADOLESCENCE_PLASTICITY | 0.2785 | GTEx BA9 GRIN2B/(2A+2B) |
| STAGE4_ADULT_PLASTICITY | 0.0434 | GTEx cerebellum GRIN2B/(2A+2B) |
| STAGE4_COMPILED_STABILITY | 0.9566 | cerebellar GRIN2A fraction |
| CAMK2A_GLUN2B_EXP_COUPLING | 0.978 | STRING experimental binding (vs 0.154 for GRIN2A) |
| ADORA1_DRD1_ANTAGONISM | 0.702 | fatigue dampens dopaminergic drive |
| CREB1_CAMK2A_CONSOLIDATION | 0.887 | sleep locks residual anchors |
| RENT_* (1/LOEUF) | GRIN2B 10.90, CREB1 6.67, CAMK2A 6.02, FOXP2 5.95, NTRK2 4.57, BDNF 4.10, DRD1 3.78, GRIN2A 3.61, CHRNA7 1.88, PRKAA1 1.75, ADORA1 1.68, ARC 1.18 | gnomAD constraint → "metabolic rent" weights |
| MPC weights | task 1.0, epistemic IG 0.4989 (CHRNA7/DRD1), reuse 0.625, human cost 0.45, compute rent 0.1604 (PRKAA1/GRIN2B), CVaR 0.5528 | derived by ratio of rents |
| Kill-switches | RETENTION_MAX_DROP 3 pts, RSI_MIN_GAMMA_MARGIN 0.05, VRAM_HARD_CAP 10.5 GiB, consolidate every 256 steps, duel every 1024 | engineering |

**Architecture:** Tier-0 immutable spine (3 VRAM slabs, SHA-256 lock, NVML telemetry); Oracle arena (3 GPU world generators hidden from agent); Agent arena (CUDA graphs, K-Means++ "organ discovery", LeJEPA/SIGReg K=16 Q=8, active-inference MPC); EVE grounded bilingual EN/FR chart parser; CSRE duels (Explorer vs Falsifier, anytime e-process gate) on real `rustc`; PTX organ compiler; AST/token Rust repair engine; persistent `adam` checkpoints; **bare-metal CUDA transformer** (RMSNorm+RoPE+MHA T≤512+SwiGLU+AdamW, byte-level UTF-8 + 16 opaque `<E0..E15>` tokens, V=288) at 4.9M / 14.37M / 37.96M; GRPO RLVR with real rustc unit-test verification.

**Emergent-language protocol (`src/adam_emergent.cpp`):** 16 executable Rust behaviours across 5 signature families; Speaker sees anonymised code (`pub fn _x`) and emits a 4-token opaque message from a 16-token alphabet (zero ASCII); blind Listener gets signature + message and synthesises Rust; `rustc` + unit tests verify; cycle consistency Speaker(Listener) = m. Random ceiling 31.25 %. Self-recursive loop harvests verified speaker/listener pairs; automatic plateau stop.

**Exact results (`results/adam_emergent_audit.json`, 37.96M, `large`, T=384):**
- stop_reason **EMPIRICAL_PLATEAU**, best epoch 1, composite held-out 99.17 %.
- In-distribution: synth 24/24, alg 24/24, repair 16/16, CoT 24/24 (pass@1 = pass@4 = 100 %).
- **OOD unseen probe: compile 9/10, pass@1 0/10, pass@4 0/10.**
- Emergent comm 46/48 = 95.83 %, **16 unique messages, entropy 4.000 bits, topographic similarity −0.128, compression 28.4×**.
- Provenance: 17.0M GPU env steps, **3,375 GPU-s**, 237 kJ, 10,760 rustc calls, 1,278 rustc CPU-s; VRAM allocated 4,069 MiB, NVML peak 4,192 MiB.
- `adam_manifest.json`: 16 GPU physics organs, 18 Rust coding organs, 55 EVE lexemes, 210 human utterances; honest flags `agi_claimed:false`, `near_human_claim_permitted:false`, highest rung `transferred`; a pre-registered 48-adult non-inferiority protocol exists but was never run.

**Diagnosis (blunt):**
1. **OOD 0/10** is the signature of a 38M model + RLVR on 16 fixed behaviours: GRPO rewards pass@1 on a tiny finite task set, so it memorises (pass@4 = pass@1 means no diversity → no search, pure lookup). The "self-recursive loop" harvested 36 cycles, i.e. it fed its own outputs back — a closed loop that cannot create OOD structure.
2. **Topographic similarity −0.13 with exactly 16 unique messages for 16 concepts = a one-to-one hash table**, not a language. The lexicon file confirms: every concept has a distinct 4-token code with no shared structure (`<E0><E2><E6><E0>` for slice_max vs `<E1><E14><E13><E14>` for slice_min). Nothing compositional was ever *pressured* to emerge: the channel had no need to reuse parts because the task never required novel combinations.
3. The biology is real but used as **scalar weights in an MPC** — the genes did not constrain the learning dynamics in any way that would change the OOD outcome. Plasticity stages were not the bottleneck.
4. What *was* valuable: SHA-256-locked checkpoints with full AdamW state, finite-difference gradient checks across 21 sub-blocks, NVML energy accounting, honest flags, pre-registered protocols. Keep all of that.

## B2. magi (`~/WindowsBackup/Projects/ai/magi`)

A native Rust/egui navigator for the founder's DSH memory + Obsidian vault. Each memory gets a **4-coordinate** `[moment, meaning, method, motive]` as normalised shares on a simplex in ℝ⁴, with weighted Euclidean distance and 6-plane rotations, projected r⁴→r³→r² for display (results computed *before* projection). Retrieval = bm25 ⊕ spatial ⊕ activation propagation (`parent × decay × weight`, bounded), with explicit channel weights. **Symbolic world model:** typed `Observation{s, p, o, weight, confidence, valid_from/to, recorded_at}`, monotone replayable JSONL event log, `simulate_stale` on a clone, Adamic–Adar link hypotheses kept separate from facts. The research doc is exemplary in honesty: "no proof of general superiority (13 notes/7 queries smoke test)", "no learned geometry", "no neural world model".
**Import for quiddity:** (a) **time-stamped, replayable episodic memory** with valid_from/valid_to (bitemporal) — exactly what a long-lived child needs; (b) the four-way *tag* (moment/meaning/method/motive) is a cheap, explicit schema for episodic indexing; (c) the rule "absent channel ≠ hidden prior" is a good anti-hallucination principle for memory fusion.

## B3. faith (`~/WindowsBackup/Projects/ai/face/faith`)

**Not** the baby-brain: `faith 5.0` is a Minecraft PvP combat console (Rust, Rune UI, ONNX transformer `minecraft-combat-transformer`, Polar action checks), with a "human motor" (log-normal ~130 ms acquisition delay, 8–12 Hz tremor, minimum-jerk flicks) and verified win rates (95.8 % Boxing, 100 % Pots, 93.8 % UHC). Engineering lessons for quiddity's *motor* layer only: tick-accurate scheduling, identity-checked targets, "never write an input without a current verified target", hard caps per second, and explicit `why=` provenance on every emitted action. The "baby brain" JSONs belong to FACE (`src/baby_language.cpp`; see Track A §4).

## B4. despair / Nyx / rlrust — pure-Rust inference at 120 Hz

`rlrust` ("despair"): clean-room Rocket League in Rust with `RequV7` (`DiscreteFF 167 → 2048×4 → 2048×4 → 90`, LayerNorm+LeakyReLU, 90-action lookup head with softmax) running at the trained 15 Hz (8 ticks @120 Hz) or 30 Hz fast mode, latency-compensated kinematic lookahead, 4-way parallel GEMV, temporal analog steering equaliser, zero pickle execution + pickle threat scanner, isolated worker process over framed stdin/stdout IPC. GPU path (`crates/despair-ai/src/gpu_ai.rs`) is **wgpu compute shaders** (WGSL, `vec4<f32>` coalesced loads, fused LayerNorm+ReLU, 167→168 padding), persistent VRAM-resident weights — *not* CUDA. Lesson: Rust can drive a GPU fast without nvcc (wgpu), but for a transformer we need cuBLAS-class GEMM → CUDA via `cudarc` (Track G).

## Cross-project lessons for quiddity
1. **Language:** every prior attempt either scripted it (FACE/EVE, baby talk) or let it collapse to a hash (adam). The missing ingredient is **compositional pressure** + **grounding** + a learner that *re-reads the world* (looped core) — not more rounds of decoding tricks.
2. **Verification:** `rustc` + unit tests as judge works and is cheap (1,278 CPU-s for 10,760 calls); bit-sliced pre-filters (41.7 Gexp/s) make exhaustive search over small programs nearly free. Keep as the *training signal for the coding savant*, not as the language teacher.
3. **Throughput:** prior CUDA C++ hit 0.9–1.3 effective TFLOPS on the 3060 (7–10 % MFU). A cuBLAS-backed Rust stack should target 3–5 TFLOPS effective (fp32/TF32) — a 3–5× budget increase for free.
4. **Budget reality:** adam's flagship used 4.2 GiB peak and 56 min of GPU for a 38M model; FACE's 98.6M model fitted with 1.47 GiB weights+grads+Adam + ~0.7 GiB logits/activations at batch 8×256. On 10.4 GiB free, a 60–120M looped model with checkpointing is comfortable.
5. **Honesty machinery** (SHA-256 checkpoints, gradient checks, pre-registration, honest flags, kill-switches like 3-pt retention drop) is the most reusable asset of all.
