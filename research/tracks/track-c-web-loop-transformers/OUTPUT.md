# Track C — Looped / Weight-Tied / Latent-Recurrent-Depth Transformers (2018 → 2026-12-01)

*Research digest for a 20–80M-parameter looped transformer core on a single RTX 3060 12 GB, for an agent that learns language from grounded experience (not an LLM). All numbers below were read from the cited primary source unless marked otherwise. Preprints are marked. Grades: **A** = peer-reviewed or strong empirical with released artifacts; **B** = preprint with experiments / vendor release with open weights; **C** = vendor or press claims without disclosed methodology, blogs.*

---

## 1. Executive summary

1. **GLM-5.4 is publicly confirmed as a loop transformer** — Z.ai's own developer docs state it "reuses 28 layers of the GLM-5 base model across two iterations" at the 750B scale, converted from a pre-trained base by continued training. **GLM-4.5 / 4.6 and earlier GLM-5 models are conventional MoE transformers; no public source describes them as looped** (Z.ai docs, 2026; GLM-4.5 tech report, arXiv 2508.06471).
2. **Depth, not parameters, is what many reasoning problems need.** A 1-layer block looped 12× solves 32-operand addition at 99.6% vs 0.0% for the unlooped 1-layer model; at 1B scale a (4⊗6) model beats the 24-layer baseline on reasoning primitives despite worse perplexity (Saunshi et al., ICLR 2025). Grade A.
3. **The one large-scale from-scratch looped LM (Huginn-0125, 3.5B, 800B tokens)** beats its own fixed-depth twin on hard tasks at equal tokens, but at r=1 stops learning entirely between 180B and 800B tokens — the gains live *inside* the loop (Geiping et al., NeurIPS 2025). Grade A. Note: the model is **3.5B**, not 3.5M.
4. **Training with a distribution over loop counts is standard and cheap**: log-normal-Poisson sampling around r̄=32 with truncated back-prop through the last k=8 iterations makes memory independent of loop count (Geiping 2025). There is **no "ponder token"** in Huginn; adaptivity is a zero-shot KL-divergence exit between successive states (threshold 5×10⁻⁴).
5. **Stability at scale is non-trivial and has two documented failure modes**: token-correlation collapse (parameter-free norms + additive adapter) and an "ignore-the-state" local minimum (pre-norm; perplexity identical at r=1 and r=32). Fixes: 4-norm sandwich blocks, learned concat-adapter, peak LR dropped 10× to 4×10⁻⁵ (Geiping 2025). Grade A.
6. **Loops are not just extra depth for initialization**: a shared layer's residual increments are positively correlated so they grow *linearly* in N (vs √L for distinct layers); multiplying the loop's residual branch by 1/N keeps the forward pass stable and lets a base LR transfer to N=8 (Loop-μP, arXiv 2606.18524, preprint). Grade B.
7. **The sweet spot is "middle blocks looped, first/last blocks unique".** Middle looping beat last-layer looping on 27/28 evaluations (compute-equivalent gain 1.51–1.91× vs 1.24–1.36×) in Inkling 2 Mini; MoR finds Middle-Cycle the "safest" sharing strategy; Saunshi finds middle looping gives better perplexity and more uniform gains. Grades A/B.
8. **Below ~135M parameters, looping can hurt perplexity** ("recursive capacity bottleneck" in MoR); the gap closes by 360M. For a 20–80M core, expect loops to help *reasoning/algorithmic* metrics more than raw perplexity, and budget for this. Grade A (MoR, NeurIPS 2025).
9. **Adaptive loop count that is cheap and robust**: a fixed cap plus a convergence exit (KL or max-confidence), trained with randomized r. Learned halting (ACT/PonderNet) exists but adds a ponder cost and router losses; GLM-5.4 and Inkling 2 Mini both ship *fixed* pass counts and list adaptivity as future work. Grade A/B.
10. **2026 produced the first production looped LMs** (Inkling 2 Mini, Apache-2.0, middle 12 of 24 layers ×3; GLM-5.4, 28 layers ×2) and first scaling/mechanistic laws (loop scaling for MoE ~2× total-parameter efficiency; "budget law" v ≈ n_train/T_train; loops converge to per-layer cyclic fixed points). Grades B/A. Vendor headline claims for GLM-5.4 ("comparable to 2T–3T") remain grade C.

---

## 2. Evidence table

| Claim | Source | Year | Grade |
|---|---|---|---|
| Universal Transformer: weight-shared depth + per-position ACT halting; Turing-complete; +0.9 BLEU WMT14 En-De | Dehghani et al., arXiv 1807.03819, ICLR 2019 | 2018 | A |
| A 13-layer looped transformer can be *programmed* as a general computer (calculator, linear algebra, in-context backprop) | Giannou et al., arXiv 2301.13196, ICML 2023 | 2023 | A |
| Landmark Attention (Mohtashami & Jaggi) is about block-retrieval tokens, **not** looping | arXiv 2305.16300, NeurIPS 2023 | 2023 | A |
| Looped transformers with adaptive steps length-generalize (parity 40+ digits from ≤20 training) with step supervision + input injection; pause tokens underperform | Fan et al., arXiv 2409.15647, ICLR 2025 | 2024 | A |
| Looped TF learns in-context learning algorithms with <10% of params | Yang et al., arXiv 2311.12424, ICLR 2024 | 2023 | A |
| Huginn-0125: (2,4,2) layers, h=5280, r̄=32, 3.5B params, 800B tokens; beats fixed-depth twin; task-dependent saturation (HellaSwag ~8 iters, ARC-C 8–32) | Geiping et al., arXiv 2502.05171, NeurIPS 2025 | 2025 | A |
| (k⊗L) looped ≈ (kL⊗1) on reasoning; Acc = α·log(effective depth)+β; loops cover 34–50% of ppl gap but 77–282% of math gap | Saunshi et al., arXiv 2502.17416, ICLR 2025 | 2025 | A |
| Re-applying the model mimics CoT; token-wise variable depth gives budget-adaptive compute | CoTFormer, arXiv 2310.10845, ICLR 2025 | 2023 | A |
| Feeding last hidden state back as "continuous thought" enables BFS-like reasoning (Coconut) | Hao et al., arXiv 2412.06769, COLM 2025 | 2024 | A |
| ACT: differentiable halting; big gains on parity/logic/sort, none on char-LM but compute concentrates at word boundaries | Graves, arXiv 1603.08983 | 2016 | A |
| PonderNet: learned halting distribution, extrapolates where standard nets fail | Banino et al., arXiv 2107.05407 | 2021 | B (workshop) |
| MoR 135M–1.7B: Middle-Cycle best; expert-choice routing + recursion-wise caching; **underperforms vanilla at 135M**, matches/exceeds ≥360M; 25% less memory | Bae et al., arXiv 2507.10524, NeurIPS 2025 | 2025 | A |
| Relaxed Recursive: pretrained→looped (B=2); Stepwise init best for strict, Average+SVD-LoRA for relaxed; rank-512 ≈ full Gemma 2B after 60B uptrain | Bae et al., arXiv 2410.20672, ICLR 2025 | 2024 | A |
| Recurrent nets trained on easy problems solve hard ones by "thinking longer" | Schwarzschild et al., arXiv 2106.04537, NeurIPS 2021 | 2021 | A |
| Attention update rule ≡ modern Hopfield network (exponential storage, one-step retrieval) | Ramsauer et al., arXiv 2008.02217 | 2020 | B (wide citation; ICLR-era preprint) |
| Linear attention ≡ fast-weight programmer; delta-rule improves capacity | Schlag, Irie, Schmidhuber, arXiv 2102.11174, ICML 2021 | 2021 | A |
| Single linear attention layer ≡ one GD step; trained TFs become mesa-optimizers | von Oswald et al., arXiv 2212.07677, ICML 2023 | 2022 | A |
| **GLM-5.4 = loop transformer**: 28 GLM-5 layers × 2 iterations at 750B, from pretrained base; gated per-token updates, hybrid KV, sparse-index reuse; 30B iso-param ablation ~10% more compute | Z.ai developer docs (docs.z.ai/guides/llm/glm-5.4) | 2026 | B (arch) / C ("2T–3T" headline) |
| GLM-4.5 is a standard MoE (355B-A32B, 3 dense + 89 MoE + 1 MTP layers, QK-Norm); no looping | GLM-4.5 Team, arXiv 2508.06471 | 2025 | A |
| **Inkling 2 Mini** = looped MoE (26.4B/3.4B active); middle 2 of 4 blocks ×3 = 48 layer-apps; middle-loop > last-loop on 27/28 evals; looped model >50% more compute-efficient; no-CoT horizon 16s→37s (1→3 passes), flat beyond; knowledge does not improve with passes | Thinking Machines Lab blog + model card, Apache-2.0 weights | 2026 | B |
| **Loop-μP**: residual branch × 1/N; LR transfers for N ≤ 8, executed depth ≤ 384 | Wang et al., arXiv 2606.18524 (preprint) | 2026 | B |
| **Budget law**: loop solves v ≈ n_train/T_train positions/loop (exp 0.98, R²=0.99); halting rule T* = ⌈n/v̂⌉; weight tying selects serial algorithm, untied extrapolates worst | Zhang et al., arXiv 2607.20594 (preprint) | 2026 | B |
| **Loop scaling laws for MoE**: recurrence ≈ 2× total-param efficiency on reasoning; looped MoE matches ~2× larger non-looped MoE at matched compute | Chen, Goyal, Krishnamoorthi, arXiv 2609.40316 (preprint) | 2026 | B |
| Each layer in the cycle converges to a distinct fixed point; "stages of inference" repeat per iteration | Blayney et al., arXiv 2604.11791, NeurIPS 2026 | 2026 | A |
| 4-layer block ×8 solves permutation traversal in every seed; untied same-depth model never does at the same LR | Sesodia et al., arXiv 2610.24135, NeurIPS 2026 | 2026 | A |
| Looped and memory-augmented dense nets both cross the OOD grokking barrier; *edit propagation* needs an addressable memory (Loop 0.04–0.30 vs Loop+Mem 0.78–0.92) | Niu, arXiv 2606.20737 (preprint) | 2026 | B |
| Token-level elastic loop depth with dynamic routing + recursion-wise KV cache | T-LoopFormer, arXiv 2609.15160 (preprint) | 2026 | B |

---

## 3. GLM verification result

**Verdict: the user's statement is correct for GLM-5.4 only, and only as of 2026-11-23.**

- **GLM-5.4** — Z.ai's developer documentation (primary source, fetched in full) states: "GLM-5.4 is Z.ai's latest flagship model and the first built on the Loop Transformer architecture… reuses 28 layers of the GLM-5 base model across two iterations, enabling deeper reasoning without increasing parameter count." The same page says: "while weight sharing improves parameter efficiency, looped models trained from scratch still lag behind unshared models under the same pre-training compute budget. Instead of pre-training from scratch, we adapted an already pre-trained base model into a Loop Transformer through continued training." Three engineering changes at 750B: (i) **gated progressive updates** — per-token, per-iteration gates write candidate updates into the residual stream because "directly overwriting hidden states causes activation norms to blow up across iterations"; after training the first pass writes conservatively and the second opens the gates; (ii) **hybrid KV cache** — second pass reuses first-pass sparse KV plus its own sliding window; (iii) **sparse attention index reuse**. Validated across 1B, 4B, 30B and 750B bases; a 30B iso-parameter ablation shows gains in math/science/long-context with ~10% more compute and 10–14% shorter outputs. Stated limitation: "marathon thinking" loops. **Adaptive per-token loop count is explicitly future work.** Open weights "after safety hardening", no date. The blog headline "comparable to 2T–3T parameter models" has no disclosed methodology (VentureBeat, 2026-11-23, also flags this) → grade C.
- **GLM-5.3 and earlier** — the GLM-5.4 page itself refers to GLM-5.4 as the *first* flagship on the Loop Transformer and cites a GLM-5.3 technical blog about "more parameters vs. more effective compute", implying GLM-5.3 was not looped. I did not fetch the GLM-5.3 blog directly.
- **GLM-4.5 / GLM-4.6** — the GLM-4.5 technical report (arXiv 2508.06471, fetched) describes a standard MoE: 355B total / 32B active, 3 dense + 89 MoE + 1 MTP layer, hidden 5120, 96 heads / 8 KV heads, partial RoPE, QK-Norm, loss-free balance routing; "deeper models exhibited better reasoning capacity" was addressed by *increasing height*, not by looping. A full-text search of the report found no "loop", "recurren-", or "weight shar-/tied" language. I found **no public document stating GLM-4.6 uses a looped architecture**; no GLM-4.6 architecture paper surfaced in searches.

Implication for our project: the only production looped LMs (GLM-5.4, Inkling 2 Mini) are **conversions or mid-training additions on already-trained bases with fixed 2–3 passes**, not from-scratch adaptive-depth models. The from-scratch adaptive-depth evidence at scale is Huginn (academic, 3.5B).

---

## 4. Detailed findings per research question

### RQ1 — Core papers (what was actually shown)

**2018–2023.** Universal Transformers (Dehghani 2018) introduced weight-shared depth in time with a dynamic per-position halting unit and showed Turing-completeness plus gains on algorithmic tasks, LAMBADA and WMT14. Giannou et al. (2023) showed a looped 13-layer transformer can be *hand-programmed* (input as punchcard) to run a calculator, a linear-algebra library, and in-context backprop — proof that constant depth + iteration is computationally universal. Yang et al. (2024) showed looped transformers match standard ones on in-context learning-algorithm tasks with <10% of the parameters. Schwarzschild et al. (2021) showed recurrent nets trained on easy instances solve harder ones by adding recurrences at test time — the "deep thinking" line Geiping builds on.

**Misattribution corrected.** The brief lists "Mohtashami 2023 (loops for length generalization)". The 2023 Mohtashami & Jaggi paper (arXiv 2305.16300, NeurIPS 2023) is **Landmark Attention** — landmark tokens for random-access block retrieval; I fetched the full text and it contains no looping. The loops-for-length-generalization paper is **Fan et al. 2024** (arXiv 2409.15647, ICLR 2025), and Mohtashami's looped paper is **CoTFormer** (2023/ICLR 2025). Also: the "fast weight programmers" paper is **Schlag, Irie & Schmidhuber 2021** (arXiv 2102.11174, ICML 2021), not Katharopoulos 2020 (whose 2006.16236 is "Transformers are RNNs", linear attention).

**Fan et al. 2024 (ICLR 2025).** Define n-RASP-L problems: solvable by T(n) iterations of a fixed, length-generalizable RASP-L program. Train a decoder-only block looped T_i times per example with **input injection** (additive), NoPE, **full-output prediction** (not next-token), and **step supervision** (cross-entropy only after the ground-truth number of steps). Key insight: without intermediate supervision, the same block is supervised at T−1, T−2, … via *other* examples of shorter length, so it learns reusable steps. Curriculum from short to long lengths. Results: parity generalizes to 40+ digits (trained ≤20); addition/copy "almost perfectly" at train-length+10; beats NTP with 20× depth, pause tokens, and fixed-depth weight-tying. Input injection matters most on Addition, Binary Sum, Unique Set. Adaptive inference via oracle or **max-confidence** (arg-min over t of CE of decoded output) both work; models "somehow learn to converge" after solving without being trained to.

**Geiping et al. 2025 (NeurIPS 2025, Huginn-0125).** Architecture: prelude P / recurrent core R / coda C with (l_P, l_R, l_C) = (2, 4, 2) for the 3.5B model (h=5280, 55 heads×96, MLP 17920, RMSNorm ε=10⁻⁶, RoPE base 50000, biases on Q/K only). Parameter split: 1.5B prelude+head, 1.5B core, 0.5B tied embedding. Small test models used (1,4,1), h=1024. **Loops:** mean recurrence r̄=32 at train; r drawn per micro-batch from a log-normal-Poisson (σ=½) so most samples are below r̄ with a heavy tail. **Truncated back-prop through the last k=8 iterations** → memory independent of r. State s₀ ~ N(0, σ²I) with σ²=2/5; input injected **every** step via concatenation + learned adapter A: ℝ^{2h}→ℝ^h (addition works at small scale, concat best at scale). Effective depth at r=32 is 2+4·32+2 = 132 layers. **Results:** vs. a fixed-depth twin trained on the same data for 180B tokens, the recurrent model wins on hard tasks (ARC-C 29.18 vs 26.96; HellaSwag 48.80 vs 37.34; GSM8K-CoT 9.02 vs 1.82) and is roughly equal on recall tasks (SciQ). Evaluated at r=1, the 800B model scores the same as the 180B model — "further improvements … are encoded entirely into the iterations of the recurrent block." **Saturation is task-dependent:** HellaSwag near-peak at ~8 iterations; ARC-C saturates at 8–12 with no few-shot, ~20 with one example, ~32 with 25–50 examples; GSM8K/HumanEval keep improving with more compute. Perplexity improves monotonically with r at every checkpoint. FLOPs at pretraining ≈ a 32B dense model; test-time scaling up to ≈50B-equivalent compute.

**Saunshi et al. 2025 (ICLR 2025).** Notation (k⊗L) = k-layer block looped L times. Addition (n operands): (1⊗1) 0.0–0.1%; **(1⊗12) 99.6% at n=32**; (2⊗6) 99.5%; (12⊗1) 100%. 1B-parameter LM on the Pile: 24-layer baseline ppl 7.40; (12⊗2) ppl 7.90 but math word problems 34.3 > 29.3 and reasoning primitives 51.2 > 47.5; (4⊗6) ppl 8.79 yet primitives 56.9. Loops close 34–50% of the perplexity gap but 77–282% of the math gap. **Middle looping** (4⊗1,4,1) gives better ppl (7.81) and more uniform gains. Downstream accuracy fits Acc = α·log(D_eff) + β; α_loop/α_base = 1.19 for primitives. A cosine-similarity regularizer between consecutive k-layer blocks (λ=10) inherits the reasoning bias without hurting perplexity. Theory: looped models can simulate non-looped ones and T steps of CoT with T loops.

**Coconut (Hao et al., COLM 2025)** — feeds the last hidden state back as the next input embedding ("continuous thought"); enables BFS-like exploration of multiple next steps. **CoTFormer (ICLR 2025)** — re-applies the whole model per token with a key attention subtlety so later passes see earlier passes' deeper states; supports token-wise variable depth for budget-adaptive inference.

**MoR (Bae et al., NeurIPS 2025).** Shared stack + lightweight router assigns per-token recursion depth. Expert-choice routing (top-k tokens continue at each step; hierarchical filtering) with an auxiliary loss and linear router is best; token-choice is leakage-free but worse. KV: recursion-wise caching (best quality, ~ (N_r+1)/2N_r memory) vs. recursive sharing (1/N_r memory, slightly worse). **Middle-Cycle** sharing is "consistently the safest choice". Results at iso-FLOP 16.5e18: MoR N_r=2 with 167M params beats a 315M vanilla on few-shot avg (43.1 vs 42.3) and processes more tokens; at fixed 20B tokens it uses 25% fewer FLOPs, 19% less wall-clock, 25% less peak memory. **At 135M it underperforms vanilla ("recursive capacity bottleneck"); for >360M it matches or exceeds.** Routing depth tracks next-token predictability; deeper recursion at test time scales performance; N_r=4 gives up to 2.06× decoding throughput with depth-wise batching.

**Relaxed Recursive Transformers (Bae et al., ICLR 2025).** Convert a pretrained N-layer model into one K-layer block looped B=2–3 times. Initialization: **Stepwise** (pick layers at intervals, keep first/last) best for strict tying; **Average** + truncated-SVD LoRA (rank 64–512) best for the relaxed variant. Recursive Gemma 1B uptrained on 15B tokens beats a from-scratch reduced model by 13.5 points (51.7 vs 38.2) and beats full TinyLlama/Pythia 1B; relaxed rank-512 after 60B tokens + KD ≈ full Gemma 2B (58.4 vs 58.6). Enables continuous depth-wise batching with early exits (theoretical 2–3×).

**2026 work (all fetched).** *Inkling 2 Mini* (Thinking Machines Lab, 2026-11-20, Apache-2.0): 24 layers in 4 blocks of 6; the two middle blocks run 3× (48 layer-apps/token). Prelude output feeds every pass; passes 2–3 also receive the previous pass's "message" through a **learned gate initialized to fully block it**, so training starts as a non-looped model. Middle-loop beat last-loop on 27/28 evals (compute-equivalent 1.51–1.91× vs 1.24–1.36×). The non-looping twin cost 7.5% less to train but needed >1.5× compute to match the looped model's loss. A variable-loop research model (1–5 passes, mostly 3): no-CoT time horizon 16 s → 37 s from 1→3 passes, roughly flat beyond; N-Hop Lookup improves out to 10 passes (never trained); **knowledge benchmarks do not improve with passes**; CoT stays legible. *T-LoopFormer* (2609.15160, preprint): token-level elastic depth + recursion-wise KV. *Mechanistic analysis* (2604.11791, NeurIPS 2026): each layer in the cycle converges to a distinct fixed point, yielding a consistent cyclic trajectory and repeated "stages of inference". *Inside the Loop* (2610.24135, NeurIPS 2026): on permutation traversal, a 4-layer block ×8 solves in every seed; an untied model of the same effective depth never does at the same LR (needs lower LR or intermediate supervision); probing shows a "staircase" that advances one hop per iteration and adapts to the iteration budget. *Loop scaling laws for MoE* (2609.40316, preprint): recurrence ≈2× total-parameter efficiency on reasoning; looped MoE matches ~2× larger non-looped MoE at matched compute. *Niu 2026* (2606.20737, preprint): both looping and shared memory independently cross the OOD grokking barrier on a synthetic knowledge-graph QA task, but propagating a single factual edit requires an addressable memory (Loop alone 0.04–0.30; Loop+Mem 0.78–0.92).

### RQ2 — Theory: what loops compute and why they generalize

- **Iterative refinement = in-context gradient descent.** Von Oswald et al. (ICML 2023) give an explicit weight construction where one linear self-attention layer equals one GD step on a regression loss, and show trained attention-only transformers converge to this construction ("mesa-optimizers"). A looped block is therefore the natural way to take *many* GD steps with one set of weights; Geiping motivate the architecture exactly this way and prove the core cannot be a monotone operator unless it sees the data **e** every step (hence input injection each iteration; s₀ = e alone is unstable).
- **Fast weights.** Schlag et al. (ICML 2021) show linearised attention is formally a fast-weight programmer: keys/values are outer-product "writing instructions" into a memory matrix read on the next pass; they derive a capacity limit of purely additive writes and add a delta-rule instruction that *overwrites*. A looped block with a persistent latent state is the nonlinear, softmax-attention version of this: each iteration reads and edits a working memory.
- **Universality with constant parameters.** Universal Transformers are Turing-complete under assumptions; Giannou et al. show a 13-layer loop can emulate an instruction-set computer. Fan et al. make this practical: if a task is n-RASP-L (T(n) iterations of a fixed length-generalizable step), a looped block trained with step supervision learns the *step* and length-generalizes by adding iterations.
- **Why loops generalize in length/depth.** Three converging explanations: (i) the loop implements one step of an algorithm whose description length is constant, so more iterations = longer inputs handled (Fan 2024; Schwarzschild 2021); (ii) weight tying *selects* the serial algorithm — Zhang et al. 2026 (2607.20594) find untied models learn parallel scans and "extrapolate worst", while tying installs a "linear computation frontier" of v positions per loop with v ≈ n_train/T_train (exponent 0.98, R² 0.99); (iii) the "budget law": granting more test-time loops than trained rescues later positions at fixed length, giving a halting rule T* = ⌈n/v̂⌉. Sesodia et al. 2026 confirm mechanistically that looped models advance one algorithm step per iteration.
- **Per-iteration computation vs. depth.** Loops trade parameters for FLOPs at fixed *width*. Huginn spends ≈32B-model FLOPs with 3.5B params; Inkling reports the non-looped twin needs >1.5× compute to match loss; MoR and Chen et al. 2026 find the trade favourable at ≥135–360M and ~2× on reasoning. The cost is memorization: Saunshi (closed-book QA tracks perplexity, loops cover only 34–50% of the ppl gap) and Inkling (knowledge benchmarks flat in passes) both show loops buy reasoning, not facts.
- **Training with a loop-count distribution.** Three workable recipes: (a) **random truncation** — sample r from log-normal-Poisson around r̄, backprop only through the last k iterations (Geiping); (b) **step supervision** — supervise the output only after the ground-truth T for that example (Fan); (c) **routed depth** — a router decides per token which pass is last, with an auxiliary/balancing loss (MoR). **Consistency losses across iterations are not used** in Geiping, Fan, or Saunshi; convergence to fixed points emerges (Fan §6.4; Blayney 2026). Inkling instead uses a zero-initialized gate so early training is identical to a non-looped model. "Ponder" costs (ACT/PonderNet) are only needed if halting is *learned*.

### RQ3 — Training stability and scaling

- **Is there a parameter sweet spot?** Evidence points to a floor, not a peak: MoR is below vanilla at 135M and at parity above 360M (iso-FLOP, N_r=3). Saunshi's (4⊗6) at 1B still beats the baseline on primitives with 6× fewer params, so the floor is *task-dependent*: algorithmic/reasoning tasks benefit at tiny scale (Fan's models are GPT-2-small-class; Giannou's is 13 layers), while perplexity and recall lag. For 20–80M, expect loops to pay off on grounded multi-step tasks and to cost some LM loss.
- **Grokking and iteration counts.** Niu (2026, preprint) shows repeated shared access — via loops *or* repeated memory reads — crosses the OOD grokking barrier that dense models fail, at comparable step counts (e.g., shared-FFN memory control 80k–105k steps vs dense+mem 60k–85k). Zhang et al. 2026 show the *training contract* prices iteration speed (T = n ⇒ v = 1 exactly) and that an operator-first curriculum dissolves a wall (S5 group composition) that joint learning deadlocks.
- **Initialization.** From scratch (Geiping): truncated normal σ² = 2/(5h) for all parameters except **out-projections σ² = 1/(5·h·l)** with l = *effective* layers (132 for Huginn) — very small out-projections, following Goyal et al. 2018; embedding scaled by √h; s₀ variance 2/5. Loop-μP (2026, preprint) generalizes this: multiply the looped residual branch by **1/N** (combined with depth-μP's L^{-1/2}) so a base LR transfers across loop counts up to 8. Converting a pretrained model: Stepwise init for strict tying; Average init + SVD-initialized LoRA for relaxed tying (Bae 2024). Adding loops mid-training: zero-init a gate that blocks the previous pass's message (Inkling).
- **Normalization.** Geiping's "sandwich" block — x̂ = n₂(x + Attn(n₁(x))); x = n₄(x̂ + MLP(n₃(x̂))) — is "required to train the recurrence at scale"; at small scale "all normalization strategies worked". They also RMSNorm the core output (n_c). Two failed runs are instructive: (1) parameter-free RMSNorm + additive adapter + LR 4×10⁻⁴ → token-correlation → 1.0 (every token gets the same hidden state); (2) pre-norm + learned adapter + embedding scale → recovers from the spike but **learns to ignore the state** (val ppl identical at r=1 and r=32). GLM-5.4 reports the same blow-up ("activation norms to blow up across iterations") and fixes it with per-token gates. Sesodia 2026 note untied deep models need a lower LR where looped ones do not.
- **Learning rate.** Huginn's successful run used peak 4×10⁻⁵ (10× below the first attempt), AdamW β=(0.9, 0.95), warmup 4096 steps, constant LR, grad clip 1.0, update clipping. Loop-μP's point is that without 1/N scaling the best LR *shifts with N*. Practical diagnostic from Geiping: **track validation perplexity at r=1 and r=r̄ during training; if they coincide, the model is ignoring the recurrence.**

### RQ4 — Inference-time adaptivity for a 3060

- **Cheapest robust option: fixed cap + convergence exit, trained with randomized r.** Geiping stop when KL(p_t ‖ p_{t+1}) < 5×10⁻⁴ between successive states, zero-shot, and attend to the deepest available KV entries for early-exited tokens; MTBench drops only 5.63→5.56. Fan's max-confidence rule (choose t minimizing CE of the decoded sequence) also picks the right exit. Zhang et al. 2026 give a principled cap: T* = ⌈n/v̂⌉ where v̂ is measured in-distribution.
- **Learned halting (ACT/PonderNet)** adds a halting unit, a ponder-cost term, and (for PonderNet) a geometric prior and RL-free gradient; ACT gave no LM gain on char-level Wikipedia. MoR's expert-choice router is the modern equivalent and needs an auxiliary loss; it costs ~25% memory savings and 2× throughput in return.
- **What production did:** GLM-5.4 and Inkling 2 Mini both ship *fixed* pass counts (2 and 3) and name adaptivity as open future work — a signal that learned per-token depth is still not "free" at scale.
- **Budget note:** Inkling's no-CoT horizon is flat beyond 3 passes and Huginn saturates on easy tasks at ~8 iterations; for a small grounded agent, cap r at 8–16 with an exit, and spend saved compute on more training tokens.

### RQ5 — Memory attention, fast weights, and a working memory

- **Attention is an associative memory update.** Ramsauer et al. (2020) show the modern Hopfield update rule with continuous states is *equivalent* to transformer attention: exponential storage in dimension, one-step retrieval, three kinds of fixed points (global average, metastable subset, single pattern). A looped attention block therefore performs *iterative retrieval/refinement* over the same associative memory, and Blayney et al. 2026 observe exactly such cyclic fixed-point dynamics.
- **Fast weights make the memory explicit.** Schlag et al. formalize linear attention as writing outer products into a fast-weight matrix; a looped block that carries a persistent latent s (Geiping) or a "message" (Inkling) plus input injection is a fast-weight memory with a read every pass. Geiping's zero-shot "continuous CoT" (warm-start s₀ from the previous token's s_r) is a literal cross-token working memory.
- **But loops alone are a partial memory.** Niu (2026) shows looping and addressable memory are dissociable: both grok, but only an addressable store propagates edits. For a grounded agent this argues for a looped core *plus* an explicit, writable slot/KV memory that the loop re-reads each iteration — the Geiping adapter (concat s ‖ e) is the minimal version; a small set of persistent memory tokens read every pass is a natural extension.
- **KV sharing** (Geiping budget-16 cache; MoR recursive sharing at 1/N_r memory; GLM-5.4 hybrid cache) shows the memory can be shared across passes with little loss — useful on 12 GB.

### RQ6 — Recommended recipe for a 20–80M looped core on an RTX 3060 12 GB

*Items marked (E) are extrapolations from larger-scale evidence, not directly measured at this size.*

**Shape (follows Geiping's small (1,4,1) and Inkling/Saunshi/MoR "middle-loop" consensus):**
- d_model = 512, 8 heads × 64, SwiGLU d_ff = 2048, RMSNorm, RoPE.
- Unique layers: prelude 2, core **4**, coda 2 → 8 unique; tie input/output embeddings.
- Vocab 8 192 (grounded agent, not web LLM), context 1 024 (E).
- Core input: concat(s, e) → learned adapter (1 024→512); s₀ ~ N(0, 0.4·I); sandwich RMSNorm (4 per layer) + RMSNorm at core output.
- Params: ≈4.2 M/layer × 8 = 33.5 M + adapter 0.5 M + embedding 4.2 M ≈ **38 M**. (Raise d to 576 and core to 6 layers for ≈60 M.)
- Optional relaxation: depth-wise LoRA rank 16–32 per pass (Relaxed Recursive), SVD-init if converting; otherwise skip at this size (E).

**Loops:** train r ~ log-normal-Poisson, r̄ = 8, σ = ½, locked-step per micro-batch; truncated backprop **k = 4** (E: Huginn used 8 at 3.5B; 4 halves boundary-state memory). Test: r = 8 default, sweep to 16; KL exit threshold 5×10⁻⁴. If the grounded task gives a step count, add Fan-style step supervision on that subset.

**Loss:** next-token CE at the final iteration only (as Huginn). No consistency loss (not needed; emerges). If using a router later: add MoR's auxiliary loss. Optionally a small ponder cost only if learning to halt.

**Init / LR / stability:** σ² = 2/(5h), out-proj σ² = 1/(5·h·l_eff) with l_eff = 4 + 4·r̄ = 36; embedding × √h; residual branch of the core × 1/N (Loop-μP) *or* be ready to re-tune LR when changing N. AdamW β=(0.9, 0.95), peak LR 1×10⁻³ → 3×10⁻³ (E; small models tolerate far more than Huginn's 4×10⁻⁵, but watch the failure modes), warmup 2 000 steps, cosine or constant, grad clip 1.0. **Monitor token-correlation (should stay ≪ 1) and val ppl at r=1 vs r=8 (must diverge).**

**Curriculum:** (1) train non-looped (r=1) for ~0.5 B tokens or use a zero-init gate on s so the first pass is a plain transformer (Inkling); (2) turn on sampled r; (3) if length-generalization matters, curriculum from short to long episodes (Fan).

**VRAM budget (fp32 params + Adam ≈ 16 B/param; bf16 autocast for activations; per-iteration checkpointing of the core):**

| Component | Formula | b=8, s=1024, r̄=8, k=4 |
|---|---|---|
| Params + Adam m,v + grads | 16 B × 38 M | **0.61 GB** |
| Stored activations (prelude 2 + coda 2 + one core pass 4 ≈ 8 layer-equivalents, bf16, flash-attn) | b·s·8·(34·d) B | **1.14 GB** |
| Loop-boundary states for k-step backprop (state + grad, fp32) | b·s·d·4 B·(k+1)·2 | **0.17 GB** |
| CUDA context / cuDNN workspaces / fragmentation | — | **0.7–1.0 GB** |
| **Total** | | **≈ 2.6–2.9 GB** |
| Without core checkpointing at r=8 (36 effective layers, bf16) | b·s·36·(34·d) B | 5.1 GB (10.2 GB fp32) |

Headroom allows b=32, s=2048, or k=8 / r̄=16 within 12 GB. Flash/SDPA attention is mandatory above s≈2048 (naive attention alone would be b·h·s²·4 B ≈ 0.27 GB per layer-equivalent).

**Throughput (E, rough):** FLOPs/token ≈ 6·N_eff with N_eff ≈ 34 M × (36/8) ≈ 153 M ⇒ ~0.9–1.1 GFLOP/token incl. attention. At ~30% utilisation of the 3060's ~13 TFLOPS FP32 (≈25 TFLOPS FP16 dense; verify with `torch.cuda.get_device_properties`), expect ~4–8 k tokens/s ⇒ ~1 B tokens in 1.5–3 days. Halving r̄ to 4 roughly doubles this.

**Failure modes to watch:** state ignored (ppl equal at r=1 and r̄) → raise gate/adapter influence, lower LR; token collapse → use sandwich norms + learned adapter; perplexity regression vs. a same-FLOP unlooped baseline is *expected* at this size (MoR 135M) — judge on multi-step grounded tasks, not LM loss alone.

---

## 5. Open questions

1. **Does GLM-5.4's "2T–3T comparable" hold up?** No methodology disclosed; the only controlled ablation is at 30B with ~10% extra compute. Open weights are pending.
2. **From-scratch vs. convert.** Both production looped LMs were conversions/mid-training on existing bases; Z.ai states from-scratch looped models lag at equal compute. Is Huginn's advantage over its twin (one run, untested data mix, no LR cooldown) robust?
3. **Why does the "ignore the state" minimum occur, and does 1/N residual scaling (Loop-μP) prevent it?** Loop-μP is a 2026 preprint validated to N=8; interaction with truncated backprop and randomized r is untested.
4. **Minimum size for loops to help perplexity** sits somewhere between 135M (hurts) and 360M (parity) in MoR's setting; the reasoning benefit appears much earlier (Saunshi's synthetic tasks). Where is the floor for *grounded* multi-step tasks at 20–80M?
5. **Adaptive depth at scale** remains future work at both Z.ai and TML; MoR's router and the budget-law halting rule are candidates but untested below 100M.
6. **Persistent working memory vs. looped state.** Niu 2026 suggests loops need an addressable store for edits; the best minimal design (memory tokens? slot memory? adapter concat?) for a grounded agent is open.
7. **Monitorability** of latent reasoning (TML raises it; not studied here).
8. Not read directly (pointers only): Raschka's "Looped Transformer" architecture-gallery page; "Attention Residuals" (Kimi, arXiv 2603.15031) and "Think Fast" (arXiv 2606.07157), both cited by the Inkling post; Anil et al. 2022 path-independent equilibrium models (cited by Geiping; title/venue verified via search only); GLM-5.3 technical blog.

---

## 6. References (BibTeX-ready)

```bibtex
@inproceedings{dehghani2019universal,
  title     = {Universal Transformers},
  author    = {Dehghani, Mostafa and Gouws, Stephan and Vinyals, Oriol and Uszkoreit, Jakob and Kaiser, {\L}ukasz},
  booktitle = {ICLR},
  year      = {2019},
  eprint    = {1807.03819},
  url       = {https://arxiv.org/abs/1807.03819}
}

@inproceedings{giannou2023looped,
  title     = {Looped Transformers as Programmable Computers},
  author    = {Giannou, Angeliki and Rajput, Shashank and Sohn, Jy-yong and Lee, Kangwook and Lee, Jason D. and Papailiopoulos, Dimitris},
  booktitle = {ICML},
  year      = {2023},
  eprint    = {2301.13196},
  url       = {https://arxiv.org/abs/2301.13196}
}

@inproceedings{mohtashami2023landmark,
  title     = {Landmark Attention: Random-Access Infinite Context Length for Transformers},
  author    = {Mohtashami, Amirkeivan and Jaggi, Martin},
  booktitle = {NeurIPS},
  year      = {2023},
  eprint    = {2305.16300},
  url       = {https://arxiv.org/abs/2305.16300}
}

@inproceedings{yang2024looped,
  title     = {Looped Transformers are Better at Learning Learning Algorithms},
  author    = {Yang, Liu and Lee, Kangwook and Nowak, Robert and Papailiopoulos, Dimitris},
  booktitle = {ICLR},
  year      = {2024},
  eprint    = {2311.12424},
  url       = {https://arxiv.org/abs/2311.12424}
}

@inproceedings{fan2025looped,
  title     = {Looped Transformers for Length Generalization},
  author    = {Fan, Ying and Du, Yilun and Ramchandran, Kannan and Lee, Kangwook},
  booktitle = {ICLR},
  year      = {2025},
  eprint    = {2409.15647},
  url       = {https://arxiv.org/abs/2409.15647}
}

@inproceedings{geiping2025scaling,
  title     = {Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach},
  author    = {Geiping, Jonas and McLeish, Sean and Jain, Neel and Kirchenbauer, John and Singh, Siddharth and Bartoldson, Brian R. and Kailkhura, Bhavya and Bhatele, Abhinav and Goldstein, Tom},
  booktitle = {NeurIPS},
  year      = {2025},
  eprint    = {2502.05171},
  url       = {https://arxiv.org/abs/2502.05171},
  note      = {Model: huggingface.co/tomg-group-umd/huginn-0125}
}

@inproceedings{saunshi2025reasoning,
  title     = {Reasoning with Latent Thoughts: On the Power of Looped Transformers},
  author    = {Saunshi, Nikunj and Dikkala, Nishanth and Li, Zhiyuan and Kumar, Sanjiv and Reddi, Sashank J.},
  booktitle = {ICLR},
  year      = {2025},
  eprint    = {2502.17416},
  url       = {https://arxiv.org/abs/2502.17416}
}

@inproceedings{mohtashami2025cotformer,
  title     = {CoTFormer: A Chain-of-Thought Driven Architecture with Budget-Adaptive Computation Cost at Inference},
  author    = {Mohtashami, Amirkeivan and Pagliardini, Matteo and Jaggi, Martin},
  booktitle = {ICLR},
  year      = {2025},
  eprint    = {2310.10845},
  url       = {https://arxiv.org/abs/2310.10845}
}

@inproceedings{hao2025coconut,
  title     = {Training Large Language Models to Reason in a Continuous Latent Space},
  author    = {Hao, Shibo and Sukhbaatar, Sainbayar and Su, DiJia and Li, Xian and Hu, Zhiting and Weston, Jason and Tian, Yuandong},
  booktitle = {COLM},
  year      = {2025},
  eprint    = {2412.06769},
  url       = {https://arxiv.org/abs/2412.06769}
}

@article{graves2016act,
  title   = {Adaptive Computation Time for Recurrent Neural Networks},
  author  = {Graves, Alex},
  journal = {arXiv preprint arXiv:1603.08983},
  year    = {2016},
  url     = {https://arxiv.org/abs/1603.08983}
}

@article{banino2021pondernet,
  title   = {PonderNet: Learning to Ponder},
  author  = {Banino, Andrea and Balaguer, Jan and Blundell, Charles},
  journal = {arXiv preprint arXiv:2107.05407},
  year    = {2021},
  note    = {8th ICML Workshop on AutoML},
  url     = {https://arxiv.org/abs/2107.05407}
}

@inproceedings{bae2025mor,
  title     = {Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation},
  author    = {Bae, Sangmin and Kim, Yujin and Bayat, Reza and Kim, Sungnyun and Ha, Jiyoun and Schuster, Tal and Fisch, Adam and Harutyunyan, Hrayr and Ji, Ziwei and Courville, Aaron and Yun, Se-Young},
  booktitle = {NeurIPS},
  year      = {2025},
  eprint    = {2507.10524},
  url       = {https://arxiv.org/abs/2507.10524}
}

@inproceedings{bae2025relaxed,
  title     = {Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA},
  author    = {Bae, Sangmin and Fisch, Adam and Harutyunyan, Hrayr and Ji, Ziwei and Kim, Seungyeon and Schuster, Tal},
  booktitle = {ICLR},
  year      = {2025},
  eprint    = {2410.20672},
  url       = {https://arxiv.org/abs/2410.20672}
}

@inproceedings{schwarzschild2021algorithm,
  title     = {Can You Learn an Algorithm? Generalizing from Easy to Hard Problems with Recurrent Networks},
  author    = {Schwarzschild, Avi and Borgnia, Eitan and Gupta, Arjun and Huang, Furong and Vishkin, Uzi and Goldblum, Micah and Goldstein, Tom},
  booktitle = {NeurIPS},
  year      = {2021},
  eprint    = {2106.04537},
  url       = {https://arxiv.org/abs/2106.04537}
}

@article{ramsauer2020hopfield,
  title   = {Hopfield Networks is All You Need},
  author  = {Ramsauer, Hubert and Sch{\"a}fl, Bernhard and Lehner, Johannes and Seidl, Philipp and Widrich, Michael and Adler, Thomas and Gruber, Lukas and Holzleitner, Markus and Pavlovi{\'c}, Milena and Sandve, Geir Kjetil and Greiff, Victor and Kreil, David and Kopp, Michael and Klambauer, G{\"u}nter and Brandstetter, Johannes and Hochreiter, Sepp},
  journal = {arXiv preprint arXiv:2008.02217},
  year    = {2020},
  url     = {https://arxiv.org/abs/2008.02217}
}

@inproceedings{schlag2021fastweight,
  title     = {Linear Transformers Are Secretly Fast Weight Programmers},
  author    = {Schlag, Imanol and Irie, Kazuki and Schmidhuber, J{\"u}rgen},
  booktitle = {ICML},
  year      = {2021},
  eprint    = {2102.11174},
  url       = {https://arxiv.org/abs/2102.11174}
}

@inproceedings{katharopoulos2020rnn,
  title     = {Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention},
  author    = {Katharopoulos, Angelos and Vyas, Apoorv and Pappas, Nikolaos and Fleuret, Fran{\c{c}}ois},
  booktitle = {ICML},
  year      = {2020},
  eprint    = {2006.16236},
  url       = {https://arxiv.org/abs/2006.16236}
}

@inproceedings{vonoswald2023gd,
  title     = {Transformers Learn In-Context by Gradient Descent},
  author    = {von Oswald, Johannes and Niklasson, Eyvind and Randazzo, Ettore and Sacramento, Joao and Mordvintsev, Alexander and Zhmoginov, Andrey and Vladymyrov, Max},
  booktitle = {ICML},
  year      = {2023},
  eprint    = {2212.07677},
  url       = {https://arxiv.org/abs/2212.07677}
}

@techreport{glm45team2025,
  title  = {GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models},
  author = {{GLM-4.5 Team}},
  institution = {Zhipu AI \& Tsinghua University},
  year   = {2025},
  eprint = {2508.06471},
  url    = {https://arxiv.org/abs/2508.06471}
}

@misc{zai2026glm54,
  title  = {GLM-5.4 --- Overview (Z.AI Developer Documentation)},
  author = {{Z.ai}},
  year   = {2026},
  note   = {Released 2026-11-23; fetched 2026-12-01},
  url    = {https://docs.z.ai/guides/llm/glm-5.4}
}

@misc{kerner2026glm54,
  title  = {Z.ai's GLM-5.4 aims to match models up to four times its size by running 28 layers twice},
  author = {Kerner, Sean Michael},
  year   = {2026},
  howpublished = {VentureBeat, 2026-11-23},
  url    = {https://venturebeat.com/technology/z-ais-glm-5-4-aims-to-match-models-up-to-four-times-its-size-by-running-28-layers-twice}
}

@misc{tml2026inkling,
  title  = {Introducing Inkling 2 Mini},
  author = {{Thinking Machines Lab}},
  year   = {2026},
  note   = {Released 2026-11-20; Apache-2.0 weights; model card at /model-card/inkling-2-mini/},
  url    = {https://thinkingmachines.ai/news/inkling-2-mini}
}

@article{wang2026loopmup,
  title   = {Loop-$\mu$P: Residual Scaling and Hyperparameter Transfer in Looped Transformers},
  author  = {Wang, Shaowen and Li, Bingrui and Zhu, Tansheng and Zhang, Ge and Huang, Wenhao and Yan, Shen and Li, Jian},
  journal = {arXiv preprint arXiv:2606.18524},
  year    = {2026},
  url     = {https://arxiv.org/abs/2606.18524}
}

@article{zhang2026recurrence,
  title   = {When Does Recurrence Become an Algorithm? Convergence Selection in Weight-Tied Looped Transformers},
  author  = {Zhang, Tong and Hu, Junhao and Peng, Yun and Xie, Tao},
  journal = {arXiv preprint arXiv:2607.20594},
  year    = {2026},
  url     = {https://arxiv.org/abs/2607.20594}
}

@article{chen2026loopscaling,
  title   = {Scaling Laws for Looped Mixture of Experts},
  author  = {Chen, Yanbei and Goyal, Anirudh and Krishnamoorthi, Raghuraman},
  journal = {arXiv preprint arXiv:2609.40316},
  year    = {2026},
  url     = {https://arxiv.org/abs/2609.40316}
}

@inproceedings{blayney2026mechanistic,
  title     = {A Mechanistic Analysis of Looped Reasoning Language Models},
  author    = {Blayney, Hugh and Arroyo, {\'A}lvaro and Obando-Ceron, Johan and Castro, Pablo Samuel and Courville, Aaron and Bronstein, Michael M. and Dong, Xiaowen},
  booktitle = {NeurIPS},
  year      = {2026},
  eprint    = {2604.11791},
  url       = {https://arxiv.org/abs/2604.11791}
}

@inproceedings{sesodia2026insidetheloop,
  title     = {Inside the Loop: A Mechanistic Study of Looped Transformers on Permutation Traversal},
  author    = {Sesodia, Magnus and Sock, Juil and Torr, Philip and Schroeder de Witt, Christian},
  booktitle = {NeurIPS},
  year      = {2026},
  eprint    = {2610.24135},
  url       = {https://arxiv.org/abs/2610.24135}
}

@article{niu2026grokking,
  title   = {Repeated Shared Access Enables Grokking, but Edit Propagation Depends on an Addressable Memory},
  author  = {Niu, Yanan},
  journal = {arXiv preprint arXiv:2606.20737},
  year    = {2026},
  url     = {https://arxiv.org/abs/2606.20737}
}

@article{yu2026tloopformer,
  title   = {T-LoopFormer: Token-Level Elastic-Depth Looped Transformers with Dynamic Routing},
  author  = {Yu, Mingqian and Zhang, Wenpeng and Cui, Shaobo and Zhao, Peilin},
  journal = {arXiv preprint arXiv:2609.15160},
  year    = {2026},
  url     = {https://arxiv.org/abs/2609.15160}
}
```
