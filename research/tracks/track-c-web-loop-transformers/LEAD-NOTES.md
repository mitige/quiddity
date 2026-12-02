# Track C — Looped / Latent-Recurrent-Depth Transformers (lead's verified findings)

> Status: lead-authored after direct fetch of primary/secondary sources (2026-12-01). Track-C subagent may append `OUTPUT.md`. Evidence grades: **A** peer-reviewed / replicated, **B** preprint with experiments, **C** analysis/blog with measurements on open weights, **D** speculation.

## C.0 The founder's reference is real: GLM-5.4 is a Loop Transformer

- **Source (primary):** Z.ai, *GLM-5.4: Toward Generalized Coding with Our First Loop Transformer*, 2026-11-23 — https://z.ai/blog/glm-5.4 (fetched; body returned empty to our fetcher, content reconstructed from two independent technical analyses below). Grade **B** (vendor blog with ablations; no weights/config yet).
- **Source (analysis 1):** Anpoo Sivanadi, *GLM-5.4's Loop Transformer: A Second Pass Over 28 Layers for One 128-Token Window of KV*, 2026-11-23 — https://asivanadi0.github.io/glm-5-4-loop-transformer-shared-kv-sliding-window.html. Grade **C** (careful reading of the architecture figure against the open GLM-5.3 config).
- **Source (analysis 2):** DrHB, *What a looped transformer actually does inside its loop*, 2026-11 — https://drhb.github.io/blog/posts/looped-transformers/ (experiments on open Inkling 2 Mini and varloop weights). Grade **C** (small test sets, but direct measurements).

### GLM-5.4 architecture (as published)
| Fact | Value |
|---|---|
| Scale | ~750B (GLM-5.3 checkpoint listed at 753.3B); "comparable to 2T–3T models" is a *vendor claim with no flagship numbers published* |
| Layout | 26-layer **prelude** (L1–L26) → 28-layer **loop block** (L27–L54) run **twice with shared weights** → 24-layer **coda** (L55–L78) → LM head. 78 stored layers (same count as GLM-5.3). |
| Base | Converted 28 layers of a *pre-trained* GLM-5 base to run twice (not trained from scratch). |
| Attention | MLA (kv_lora_rank 512, 64-dim RoPE part), 64 heads, sparse "DSA" indexer picking top-2,048 tokens; 1M context. |
| MoE | 256 routed experts, top-8, 1 shared expert. |
| **Gated updates (write gates)** | Overwriting hidden states in a looped middle blows up activation norms across iterations. Each pass ends in a *damp gate*: **x1 = x0 + β ⊙ (h1 − x0)**, β computed **per token** from RMSNorm → linear → sigmoid. After training: pass 1 writes small updates, pass 2 opens the gate. |
| **Hybrid KV cache** | Pass 2 reads two banks: pass-1's KV latents at pass-1's top-k positions + its own fresh KV for the **last 128 tokens only**. Single softmax over sparse prefix + local window. Extra KV = constant ≈ 2.24 MiB/request instead of +34–35 %. |
| **Index reuse** | Pass 2 runs no indexer; reuses pass-1's top-k indices — "performs nearly identically to recomputing". |
| Compute cost | Not free: ≈ +36 % attention traffic / layer visits (106 vs 78 sparse reads per decoded token). Kernel fusion needed to tame "fragmented overhead amplified by looping". |
| Controlled ablation (30B clone, +~10 % training compute, 200K long-context SFT w/ thinking) | AIME25 19.17 → **30.42**; GPQA-Diamond 47.58 → **56.26**; AA-LCR 40.33 → 47.67; MMLU-Pro 71.65 → 75.05; IFBench 50.20 → 53.47; avg output length −2 % to 14.9 %. |
| Failure mode | "tends to get caught in overly long 'marathon thinking' loops" (one outside run: ~1.04M reasoning tokens vs ~70K for a competitor on the same suite). |

### The *other* loop family — "read gates" (Thinking Machines, Inkling 2 Mini & varloop, 2026-11)
Open weights: `thinkingmachines/Inkling-2-Mini` (always 3 passes) and `TML-d24-varloop-research` (trained 1–5 passes, mostly 3). 24 layers = 4 blocks of 6: **prelude (1–6) runs once, loop (7–18) runs K times, coda (19–24) runs once**. 26.4B MoE, width 2,304, 128 experts (8 active).

| Mechanism | Detail |
|---|---|
| **Restart-from-prelude** | Every pass restarts from the prelude's output; the previous pass's result enters each looped layer as a **message** (two vectors/token: block-2 and block-3 outputs of the prior pass). Message never crosses tokens (token *t* only sees token *t*'s prior pass). |
| **Read gates (4 per layer)** | Message blends into Q, K, V of attention and into the expert input; each spot has its own learned blend + a small gate; **gates start closed in training** so the model first learns to ignore the message, then learns to use it. |
| Measured behaviour | Later passes read mostly block 3 (69–80 %); pass-specific expert routing in layer 18 (50–70 % of expert choices change between passes 1→2→3 in Mini). |
| Fixed-K pathology | Mini (trained at exactly 3) **cycles** past 3 passes (good at 3, 6, 9; broken at 4, 5). varloop (trained on a *distribution* of K) **settles** — perplexity flat from 3 to 9 passes. |
| Pass counter | Lives along **one direction** in block-3 output, spread over ~1,000 coordinates; adding/subtracting that single vector steers Mini to stop at 2 (ppl 18.0→11.1) or to a working 4th pass (4-table lookup 34 %→74 %). |
| What passes do | **Later passes re-read the prompt** (hide tables in passes 2–3: 98 %→33 %). They re-solve using the message as a hint; the last lookup is redone from the prompt every time. |
| Adaptive depth | Confidence-threshold early stopping (95 %) on lookup puzzles: 84.4 % accuracy in **2.9 passes** avg vs 84.8 % at 5 fixed. On ordinary text early stopping saves nothing. Probe/state-change rules do worse. |
| Which layers carry the loop | For text: layer 18 (last looped). For multi-step lookup: **layers 7 and 12**. Message into attention **values** carries lookup; message into **experts** carries arithmetic chains. |

### Design imports for quiddity (binding)
1. **Loop = prelude → shared block ×K → coda.** Copy the three-part layout; it is now validated at 750B (GLM-5.4) and at 26B (Inkling).
2. **Train with a distribution over K, never a fixed K** (varloop settles; Mini cycles). Curriculum over K.
3. **Write gates** (GLM-5.4 style, x₁ = x₀ + β⊙(h₁−x₀), β per token) **and** read gates (message blending with gates initialised closed). At our scale we can afford both; ablate.
4. **Persistent latent message, never overwritten** — pass K+1 restarts from the prelude and *reads* pass K. This is the natural home for a **working memory** (see architecture: the "latent scratchpad").
5. **Adaptive depth by read-out confidence** works for puzzle-like inputs (code!) and not for plain text — matches a systemizer: spend loops on hard structure, not on chat.
6. **Later passes re-read the input** → the loop is a *re-grounding* device: pass 2+ attends again to the world/utterance. This is exactly what grounded language needs.
7. **KV: second pass gets only a short fresh window + reuses pass-1 KV** — at our context lengths (≤1–2K) this is a nicety; the principle (don't multiply KV by K) is binding.
8. **"Marathon thinking" is the loop's reward-farming analogue** — unbounded iteration is a failure mode; the loop count needs a **homeostatic budget**, which is the first place our reward-farming detector will look (loop-count inflation without read-out gain).

### Foundational literature (CORRECTED after Track C subagent's full-text verification — see OUTPUT.md)
- Universal Transformers (Dehghani et al., ICLR 2019) — arxiv 1807.03819. **A**
- Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*, NeurIPS 2025 — arxiv 2502.05171. **A**. **Huginn-0125 is 3.5B (not 3.5M):** (2,4,2) unique layers, d=5280, r̄=32; loop count per micro-batch from log-normal-Poisson (σ=½), truncated backprop k=8; **no ponder token** — adaptivity is a zero-shot KL exit (5e-4). Sandwich RMSNorm + learned concat-adapter needed at scale; peak LR 4e-5 after two failed runs ("ignore-the-state" minimum where ppl is identical at r=1 and r=32). At r=1 the 800B-token run stops improving after 180B tokens — **the gains live in the loop**. Saturation task-dependent (HellaSwag ~8 iters, ARC-C 8–32).
- Saunshi et al., *Reasoning with Latent Thoughts: On the Benefits of Intermediate Layer Distillation*, ICLR 2025. **A**: **1 unique layer × 12 loops = 99.6 % on 32-operand addition vs 0.0 % unlooped**; (4 layers ⊗ 6 loops) beats a 24-layer baseline on reasoning primitives despite worse ppl (8.79 vs 7.40).
- *Mixture-of-Recursions* (Du et al.), NeurIPS 2025 — arxiv 2507.10524. **A/B**: **loops HURT at 135M params ("capacity bottleneck"), parity from ≥360M**; Middle-Cycle weight sharing best. → Risk for a <100M core on LM loss; mitigations: wider/fewer unique layers, per-loop LoRA adapters (relaxed tying).
- *Relaxed Recursive Transformers* (Bae et al.), ICLR 2025. **A**: Stepwise init for strict tying; Average + SVD-LoRA for relaxed tying.
- Giannou, Yang, Rajput, Papailiopoulos, *Looped Transformers as Programmable Computers*, ICML 2023 (arxiv 2301.13196). **A**
- Fan et al. 2024 — loops for length generalisation (NOT Mohtashami 2023, which is Landmark Attention without looping). **B**
- *Loop-µP* (2026) — 1/N residual scaling for looped models (µP for loops). **B** (to verify)
- Graves, *Adaptive Computation Time for Neural Networks*, 2016 (arxiv 1603.08983). **B**; Banino et al., *PonderNet*, NeurIPS 2021 (arxiv 2107.05407). **A**
- Schlag, Irie, Schmidhuber, *Linear Transformers Are Secretly Fast Weight Programmers*, ICML 2021 (arxiv 2102.11174). **A** (Katharopoulos 2020 is the linear-attention precursor.)
- Inkling 2 Mini / varloop — Thinking Machines, 2026-11 (Apache-2.0): **middle-block looping beats last-block looping on 27/28 evals; knowledge does not improve with passes, reasoning does.** Goodfire, *Interpreting Inkling 2 Mini*, 2026-11. **C**
- GLM-5.4 — Z.ai docs (docs.z.ai/guides/llm/glm-5.4, 2026-11-23): converted from a pretrained GLM-5 base via continued training; **Z.ai admits from-scratch looped models lag at equal compute**; fixed 2 passes. GLM-4.5 (arxiv 2508.06471) is a conventional MoE — no looping in GLM ≤ 5.3. **B**; "2T–3T comparable" **C**.
