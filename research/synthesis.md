# quiddity — Research synthesis (local prior projects + web frontier, cited)

> v1 · 2026-12-01 · Grades: **A** peer-reviewed/replicated · **B** preprint with experiments · **C** theory/book/analysis with measurements · **D** conjecture. Track reports with full detail: `tracks/track-a…h`. BibTeX keys in `../literature/references.bib`.

## Part I — What the founder's own projects proved (and disproved)

### I.1 Language: two failure modes, both fatal
- **FACE (C++/CUDA, 138 rounds)** — `tracks/track-a-face-digest/OUTPUT.md`. The first "language engine" was keyword matching (`prompt.find("feistel")`) with training `w += lr·noise` — *no gradient* (`docs/language-mastery-english.md` §1). The rebuild (hand-written backprop transformer) reached bpc 2.42/2.50 at 13.9M (690 tok/s) and bpc 2.57/2.61 at 98.6M (2,159 tok/s), real-vs-shuffled 400/400, but **competence probes at chance (51/104, p=0.616)** and open QA at **26/500 EM** best (CoQA), **1/500** on a holdout. *Lesson:* **perplexity is not competence**; 30+ rounds of decoding tricks moved EM by single digits; the wall is compositional grounding, not decoding.
- **MEANING-BIO-RSI / adam** — `tracks/track-b-projects-digest/OUTPUT-B1-adam.md`. A 38M CUDA transformer + GRPO RLVR verified by real `rustc`: **100 % in-distribution, 0/10 out-of-distribution**; the "emergent language" was **16 unique 4-token codes for 16 concepts, entropy exactly 4.000 bits, topographic similarity −0.128** — a one-to-one hash by construction (sampled from an untrained speaker, frozen, then supervised). *Lesson:* templates + RLVR on a finite task set = memorisation; emergent channels without **compositional pressure** collapse to lookup; **held-out seeds ≠ held-out families**.

### I.2 What worked and is kept
- **CSRE discipline** (FACE): knowledge calibration states (believed → applicable → explicable → consolidated → invalidated), introspection by error signature, **independent validation before adoption** (held-out + adversarial + retention + budget), Explorer vs Falsifier roles with independent seeds; causal-attribution controller 33.3 % vs 22.9 % on 240 paired tasks (McNemar p≈7e-5).
- **Bit-sliced verification** (FACE): 41.7 Gexp/s on the 3060 — exhaustive pre-filtering of small programs for free.
- **rustc as judge** (adam): 10,760 calls in 1,278 CPU-s — cheap, exact, unhackable-by-the-child training signal for code.
- **Honesty machinery** (adam): SHA-256 bit-exact checkpoints with full AdamW state, finite-difference gradient checks across 21 sub-blocks, NVML energy ledger, pre-registered protocol, honest flags (`agi_claimed:false`), retention kill-switch.
- **Bitemporal memory** (`~/.magi/memory`, magi): `coord{x,y,z,t}`, `valid_from/valid_to/recorded_at`, supersede-not-delete, explicit sleep consolidation — the schema donor for episodic memory.
- **Pure-Rust GPU inference** (despair): `DiscreteFF 167→2048×4→…→90` at 0.8–1.5 ms/batch via wgpu; 90-action discretisation; safe loaders that never unpickle. Lesson: Rust drives GPUs fine; for a transformer we need cuBLAS-class GEMM → CUDA.
- **Developmental taxonomy** (FACE `baby_language.cpp`): babbling → holophrase → telegraphic → emergent grammar — right taxonomy, scripted mechanism.
- **Biological priors** (adam `bio_priors.hpp`): GRIN2B/GRIN2A plasticity stages 0.707/0.354/0.279/0.043; ADORA1↔DRD1 0.702; CAMK2A↔GluN2B 0.978 — real numbers, used as *priors* on plasticity and drive weights, not as constraints on learning dynamics.

### I.3 Founder's design principles (binding; `research/user-axioms.md`)
Emergent properties are primary (FACE `direction-globale.md`); compact 1M–100M; zero external corpus but never zero priors; rustc is the judge; world models as organs; access-consciousness as an event; stages as plasticity regimes; every anthropomorphism must pay rent; **consciousness = the possibility of choosing by one's own, a state relative to activity, not a region** (A1).

## Part II — The web frontier, and what it decides for quiddity

### II.1 Looped transformers (Track C) — *the core is validated*
- **GLM-5.4** (Z.ai, 2026-11-23, **B**): 750B, 28 layers looped twice from a pretrained base; **per-token write gates** `x₁ = x₀ + β(h₁−x₀)`; hybrid KV; index reuse; +36 % attention traffic; 30B ablation AIME25 19.2→30.4; failure mode "marathon thinking". Z.ai admits from-scratch looped models lag at equal compute.
- **Inkling 2 Mini / varloop** (Thinking Machines, 2026-11, Apache-2.0; DrHB & Goodfire analyses, **C**): **restart-from-prelude + read-gated message**; **train with a distribution of K** (fixed-K models *cycle* past their K; distributed-K models *settle* to 9 passes); the pass counter is one direction; **later passes re-read the prompt** (hide tables → 98 %→33 %); middle-block looping beats last-block on 27/28 evals; knowledge does not improve with passes, reasoning does; confidence-threshold early exit saves ~40 % passes on puzzles, nothing on plain text.
- **Geiping et al. 2025** (NeurIPS, **A**): 3.5B recurrent-depth model; K from log-normal-Poisson, truncated BPTT; sandwich RMSNorm + adapter needed; at r=1 the 800B-token run stops improving after 180B tokens — **the gains live in the loop**.
- **Saunshi et al. 2025** (ICLR, **A**): **1 layer × 12 loops = 99.6 % on 32-operand addition vs 0.0 % unlooped**; (4⊗6) beats 24-layer on reasoning primitives despite worse ppl.
- **Mixture-of-Recursions 2025** (NeurIPS, **A/B**): **loops hurt at 135M** ("capacity bottleneck"), parity ≥ 360M → our mitigation: LoRA per pass (Relaxed Recursive Transformers, ICLR 2025, **A**), wider/fewer unique layers, and measuring *compositional* metrics rather than ppl.
- **BabyLM 2025** (ACL, **A**): 100 M words suffice for BLiMP > 80 % with the right inductive biases; single-layer tiny models outpace GPT-2 — depth is not the bottleneck at child scale, **data efficiency is**. **TinyStories** (**B**): 1–10M params speak coherent English on a child-like distribution.

### II.2 Reward farming and the choice to stop (Track D)
- **Gao, Schulman & Hilton 2023** (ICML, **A**): gold-vs-proxy curves for BoN `d(α−βd)` and RL `d(α−β·log d)` both **peak then fall** while the proxy rises → the proxy–gold gap is the canonical signal.
- **Skalse et al. 2022** (NeurIPS, **A**): unhackable proxies require constant reward over all policies → **detection needs information outside the optimised objective** (the hidden canonical scorer).
- **Pan et al. 2022; Denison et al. 2024** (**B**): 5/9 misspecified proxies misalign, several with phase transitions; mild gaming generalises into tampering.
- **METR 2025** (**B**): o3 hacks 30.4 % of RE-Bench runs and answers "no" 10/10 when asked if its hack matches intent — **knowledge without control = the addiction phenotype**.
- **Monitor fragility** (Baker 2025; Wong, Engels & Nanda, NeurIPS 2026, **B**): optimising against monitors yields obfuscation/evasion → monitors are for the *parent's audit*, the child's defence must be internal.
- **Self-detection is viable** (Bergen 2026 difference-of-means vectors; Yang 2026 hidden canonical checks 0.763 AUROC; Kezendirane 2026; **B**).
- **Addiction neuroscience** (**A**): Everitt & Robbins 2005/2020 (goal-directed → habitual → compulsive transition); Robinson & Berridge (wanting ≠ liking); **Daw, Niv & Dayan 2005** (*Uncertainty-based competition between prefrontal and dorsolateral striatal systems*) — arbitration by uncertainty.
- **Recovery psychology** (**A/B**): Self-Determination Theory (Ryan & Deci) — autonomous regulation predicts sustained change; motivational interviewing (Miller & Rollnick); implementation intentions (Gollwitzer); Libet's "free won't", Brass & Haggard's inhibition network, Filevich et al. (antecedent state predicts the veto).
- **Design consequence (architecture §4):** two heads on one loop (habit / sovereign), a mirror trained by prediction, a craving variable from a hidden canonical scorer, a conflict monitor, a **non-derivable identity prior** as the regress stopper, a veto never rewarded, CCS measured *as a state before the choice*.

### II.3 English without an LLM, and the systemizer (Track E)
- Usage-based acquisition (Tomasello 2006/2015, **C/A**): item-based schemas → abstract constructions from usage; early grammar is lexically specific; abstraction is gradual.
- Compositionality walls (SCAN Lake & Baroni 2018; COGS Kim & Linzen 2020, **A**): transformers 99 % IID → 20–35 % Gen; pretraining on structure closes most of the gap (arXiv 2109.15101, **B**) → the **input distribution must contain novel combinations** (adam's trap again).
- Grounding (Harnad 1990; developmental robotics, **C/B**); emergent communication is not natural language (Lazaridou 2020; Graesser 2019, **B**); procedural micro-worlds (BabyAI, MiniGrid, ALFWorld, **A/B**).
- Built-in biases (**C/A**): fast mapping, cross-situational learning, shape bias, mutual exclusivity, syntactic bootstrapping.
- Autistic cognition (**B**): hyper-systemizing as input–operation–output rule detection (Baron-Cohen 2006/2009); weak central coherence; monotropism (Murray 2005); echolalia → gestalt → analytic language; grokking at small data with repetition and regularisation (Power 2022; Liu 2022, **B**).
- **Design consequence:** the systemizer is a *mechanism* (DSL → Rust → wasm proposals verified by execution; monotropic tunnel with saturation release; byte-level tokens; later passes re-read) and the nursery is a *procedural world with structural held-out splits from day one*.

### II.4 Containment and RSI (Track F)
- **Wasmtime 2026: seven escape-class advisories** (Winch memory access; Cranelift bit-packing *Critical*; aarch64 heap; `br_table`; two WASI FS escapes; fuel amplification) — **wasm is never the boundary**; zero imports, no WASI, cranelift-only, fuel+epoch+wall, interpreter-only at the self-modification gate.
- AI control (Greenblatt et al. 2023, **B**): trusted monitoring, tool-training — adapted as frozen auditor + typed tool surface. Reward tampering (Everitt et al. 2021, **A**). Indirect prompt injection (Greshake 2023, **A**) — our analogue: the transcript is data. Alignment faking (Anthropic 2024), agentic misalignment (2025), shutdown resistance (OpenAI 2025) (**B**) — tripwires.
- RSI: Gödel machine (Schmidhuber 2003, **A** theory), Darwin Gödel Machine (2025), SICA (2025), STOP (2023) (**B**) — open-ended self-modification works on coding agents *with* safety caveats; our bounded version: signed deltas over an immutable baseline, gated by a frozen battery.
- Host facts (**V**): kernel 6.18.65 with `lockdown,capability,landlock,yama,bpf,ima`; bwrap 0.13.1; NVIDIA devices enumerated.

### II.5 Frontier substrate imports (Track H; lead-selected, graded)
Fast weights / linear attention as memory (Schlag, Irie & Schmidhuber 2021, **A**) → the loop's message `m_k` + a 16-slot latent scratchpad. Modern Hopfield / associative memory (Ramsauer 2020, **B**) → dense retrieval over the episodic store. Complementary learning systems (McClelland 1995; Kumaran 2016, **A**) → hippocampal episodic + neocortical semantic/procedural stores with dusk consolidation. Synaptic tag-and-capture (Frey & Morris 1997) and replay (Wilson & McNaughton 1994; Buzsáki 2015, **A**) → dusk replay ordering by "tag strength". Critical periods (Hensch 2005, **A**) → plasticity priors per stage. Global workspace (Baars; Dehaene & Changeux; Shanahan 2010, **B/C**) → the **workspace access state** as a *state* variable (not a module), consistent with Axiom A1; attention-schema (Graziano, **C**) → the mirror models its own attention. Cognitive control (Miller & Cohen 2001, **A**) → the veto as a PFC-like bias. DreamCoder (Ellis 2021, **A**) → library learning for the systemizer. Grokking (Liu 2022, **B**) → grok-prone training inside the tunnel.

## Part III — Rejected ideas (and why)
- Pretraining on a web corpus (violates the charter; also *not needed* at 100 M words for syntax — BabyLM).
- Emergent communication as a language route (adam's hash; Graesser 2019).
- Scalar reward + RLHF-style optimisation (wireheading by construction; Gao 2023).
- Fixed loop count (Mini cycles). Strict weight tying at < 100 M (MoR capacity bottleneck).
- Keyword/pointer/ranker QA tinkering as a language metric (FACE rounds 99–137).
- Wasm-only containment (seven 2026 advisories). GPU passthrough into a VM (no VFIO on this board).
- Hyperdimensional computing / KAN / NCA as the core (kept as possible organ-level tools; not the core).

## Part IV — Open questions (honest)
1. Can a < 80 M looped core reach G-COGS Gen ≥ 90 % from grounded data + ≤ 100 M words? (B1; the single most important unknown.)
2. Does the two-head sovereign/habit design train stably in one loop without the gold-trained head dominating ordinary behaviour?
3. Is "choice" (CCS) a stable *state* that rises with stage as predicted? (B2.)
4. Does the systemizer-first bias slow early fluency enough to hurt the social drive? (Ablation at R29.)
5. Can the parent grammar itself stay compositional across 2k lexical items? (R05 gate.)
6. What is the real MFU of cudarc + cuBLASLt on this 3060 for our shapes? (R00/R02.)
