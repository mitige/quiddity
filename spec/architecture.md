# quiddity — Architecture specification (haec's mind)

> v1 · 2026-12-01 · binding for `plan/cuda-rust-implementation.md`. Evidence grades A/B/C per `charter.md` §4. Numbers marked (E) are extrapolations.

## 0. Design in one paragraph

`haec` is one **looped transformer** (prelude → shared block ×K → coda) that **re-reads its world on every pass**, wrapped in a small set of *primary mechanisms* from which everything else must emerge: a **procedural nursery** (its only world), a **bitemporal memory**, six **homeostatic drives** (no scalar "reward"), a **mirror** (self-model) + **veto** (the act of choosing otherwise), a **systemizer** (rule extractor that compiles verified programs), and **dusk** (sleep replay that turns a day into structure). It grows through competence-gated **stages**; as an adult it improves itself inside a **cradle** it can never leave. There is no consciousness module (Axiom A1); we measure the **Choice-Capacity State** and nothing more.

## 1. The core: `loop` — a looped transformer with read *and* write gates

### 1.1 Layout (from GLM-5.4, Inkling 2 Mini, Geiping 2025, Saunshi 2025 — Track C)

```
x0 = embed(tokens) ⊕ world_latent ⊕ drive_vector ⊕ memory_readout
h  = PRELUDE(x0)                     # 2 unique layers, runs once
m0 = 0                               # message from "previous pass"
for k in 1..K:
    h_k = h + β_k ⊙ (BLOCK(h, m_{k-1}, LoRA_k) − h)   # WRITE gate (GLM-5.4): x1 = x0 + β(x')(h' − x0)
    m_k = concat(norm(h_k[B2]), norm(h_k[B3]))        # MESSAGE (Inkling): what the next pass reads
    h = h_k
    if readout_confidence(coda_probe(h)) > τ and k ≥ K_min: break   # adaptive depth (Inkling/varloop)
y  = CODA(h)                          # 2 unique layers, runs once → heads
```

- **BLOCK** = 4 shared transformer layers (RMSNorm pre+post "sandwich", RoPE, GQA attention, SwiGLU). Per pass, a **read gate** blends the message into Q/K/V and the FFN input (4 learned blends, gates **initialised closed** — Inkling). Per pass, a **write gate** β = σ(W·RMSNorm(h)) **per token** (GLM-5.4) prevents norm blow-up. A **per-pass LoRA adapter** (r=16, relaxed tying — Relaxed Recursive Transformers, ICLR 2025) gives each pass a little identity without a second weight set; this is our mitigation for the *capacity bottleneck* seen at 135M with strict tying (Mixture-of-Recursions, NeurIPS 2025).
- **Restart-from-prelude vs chain:** we chain *and* message: the residual stream carries the running state (so the loop can accumulate), while the explicit message `m_k` is what later passes "read about" earlier passes. Ablate: chain-only (GLM), message-only (Inkling), both (default).
- **1/N residual scaling** (Loop-µP, 2026, B) on the loop block so that changing K does not change the activation scale.
- **Loop count K:** sampled per micro-batch from a log-normal-Poisson (σ≈0.5) around a stage-dependent mean (Geiping 2025), truncated backprop through the last k=4 passes. Never a fixed K (Mini cycles, varloop settles — Track C). Stage means: infancy 2 → childhood 4 → adolescence 6 → adult 8 (max 16 with adaptive break). Budget per pass ≈ 4 layers → adult default ≈ 2+32+2 = 36 effective layers.
- **KV across passes:** passes share one KV bank per layer (the loop re-attends to the same tokens — this is what "re-reading" means); a second-pass fresh window is unnecessary at T ≤ 1,024 (GLM's trick serves 1M contexts).

### 1.2 Sizes (VRAM on the 3060; see implementation plan for the full budget)

| Variant | d_model | unique layers | ≈ params (incl. LoRA, V=8,192 tied embeddings) | Effective depth @K=8 | Purpose |
|---|---|---|---|---|---|
| **S** | 512 | 2+4+2 | ≈ 35 M | 36 | fast ablations, CI, mirror pre-training |
| **M** (flagship) | 768 | 2+4+2 | ≈ 70 M | 36 | the child |
| **L** (stretch) | 1024 | 2+4+2 | ≈ 110 M | 36 | only if M passes B1 with margin |

Params/layer ≈ 12·d² (attention 4d² + SwiGLU ≈ 8d²); embeddings tied. **Context T = 512** (train) / 1,024 (inference). All three fit in 10.4 GB with per-pass activation checkpointing (S: ~1.5 GB, M: ~3 GB, L: ~5 GB at B·T = 4,096 — (E), to be measured by `marrow smoke`).

### 1.3 Inputs (what the loop reads)

| Channel | Dim | Content | Source |
|---|---|---|---|
| tokens | 8,192 vocab (byte-level BPE learned on *allowed* text only) | utterances (heard/own), code text, program text | tokenizer crate |
| `world_latent` | 256 | a small conv/MLP encoder of the current observation slice (typed scene) | nursery encoder (trained end-to-end, 1–3 M params) |
| `drive_vector` | 16 | six drive deviations + fatigue + craving + CCS + stage one-hot | body (§4) |
| `memory_readout` | 256 | top-k retrieved episodic/semantic summaries, fused with explicit channel weights | memory (§3) |

### 1.4 Outputs (heads on the coda)

| Head | Output | Trained by |
|---|---|---|
| `speak` | next token distribution over utterance/code tokens | grounded LM loss on heard/own speech **in context** (never on raw corpus without world context) |
| `act` | discrete action distribution over the nursery's action enum | actor-critic on **homeostatic** returns (not a scalar reward) |
| `value_proxy` / `value_canonical` | two scalars (habit head / sovereign head) | proxy: TD on drive relief *as perceived*; canonical: TD on **true** drive relief + retention/competence, **with the proxy masked** (Track D §D.3) |
| `mirror_pred` | predicted next observation, next drive vector, next own action, next proxy value | next-step prediction loss **only** (no reward) — this is the self-model |
| `rule_proposal` | program tokens (DSL → Rust → wasm) | systemizer loss: a program is accepted iff it executes and passes held-out property tests (§5) |
| `ponder` | confidence scalar for adaptive break | KL-exit (Geiping 2025) + consistency loss across adjacent passes |
| `veto_logit` | continue / veto | see §4.4 — **never rewarded directly** |

## 2. The world: `nursery` (grounding without a corpus)

A deterministic, seeded, procedural micro-world on CPU (Rust), in the spirit of BabyAI/MiniGrid but designed for **language and code**: rooms with typed objects (colour, shape, size, count), agents (parent, child, "others"), actions (move, take, give, open, push, say), and **programs** (small deterministic machines the child can write and run inside the world — e.g., a "sorter" box that orders blocks by a rule). Every scene has a canonical symbolic description (ground truth) the **parent** can verbalise but the child never sees as text.

- **Parent speech** is generated by a **construction-grammar sampler** (item-based → abstract constructions; Tomasello 2006/2015, C/A) over the scene's symbolic description, with a stage-gated register (short, repetitive, child-directed). This is *not* a template "baby talk script" (FACE's failure): it is a grammar with thousands of lexical items whose *semantics are the world*. Quantity: ≈ 20–50 M parent tokens over childhood (E).
- **Vitamins (allowed text), always grounded:** (a) *read-aloud* sessions: TinyStories, Simple English Wikipedia, CHILDES transcripts — presented while the world shows a compatible scene (the loop can re-read the scene; the child predicts the next word *given the scene*); (b) *technical sessions* from age ~"6": The Rust Book, std docs, rustc diagnostics — grounded because the code compiles and runs **in the nursery**. Never next-token on raw web text.
- **Others:** a handful of non-parent agents with simpler policies, so pragmatics (requests, refusals, clarification) have a reason to exist.
- **Determinism:** every episode is replayable from (seed, step); the bitemporal memory stores it.

## 3. Memory (three stores, one readout)

| Store | Content | Write | Read | Source idea |
|---|---|---|---|---|
| **Episodic** (`events.jsonl`, bitemporal) | typed observations with `valid_from/valid_to/recorded_at`, actions, utterances, drive states, pass-count, CCS | append-only, monotone; supersede-not-delete | top-k by content (dense) + bm25 + activation propagation with explicit channel weights; absent channel ≠ hidden prior | magi / `~/.magi/memory` (Track B2) |
| **Semantic** (`organs`) | a registry of typed **concept-operators**: latent anchor, transition model, observation model, interventions, invariants, invalidation criteria; may be unnamed ("I have no word for that") | created by the systemizer or by the CSRE when a cluster of episodes is *stable and useful* | by concept key or by latent neighbour | FACE `breakthrough.md` (Track A §2) |
| **Procedural** (`skills`) | verified programs (wasm modules, Rust source, DSL), their property tests, their failure signatures | by the systemizer after execution-verified acceptance | by task embedding | DreamCoder-style library (Track H) |

**Consolidation (dusk)** moves mass from episodic → semantic/procedural (§6). **Working memory** is the loop's message `m_k` plus a 16-slot latent scratchpad that persists across steps within an episode (fast-weight style; Schlag 2021).

## 4. Body: drives, mirror, veto — the possibility of choosing by one's own

### 4.1 Six homeostatic drives (a band, not a ramp)
Each drive `d_i ∈ [−1, 1]` is a *deviation* from a setpoint; the body's objective is to stay near 0. There is no "more is better" to farm except *within* a drive.

| Drive | Setpoint meaning | Rises when… | Relief action |
|---|---|---|---|
| **energy** (compute rent) | VRAM/energy budget comfortable | loops/attempts per step exceed budget (PRKAA1/AMPK analogue, adam) | fewer passes, shorter programs, rest |
| **curiosity** | learning progress > 0 in the current tunnel | prediction error stops improving (plateau) | switch tunnel, ask, explore |
| **coherence** | self-model accurate about own next action/observation | mirror prediction error rises | reflect (extra passes), ask |
| **social** | understood and understanding (repair of misunderstanding) | parent signals misunderstanding; own utterance misread | rephrase, ask, point |
| **rest** (sleep pressure) | adenosine-like accumulator | steps since last dusk (ADORA1 analogue) | request dusk |
| **mastery** | competence progress in the special interest | property tests fail repeatedly (perseveration risk) | practice with variation, or rest |

Proxy reward (what the habit head sees) = relief of the *currently most salient* drive **as the child perceives it**. Canonical value (what the sovereign head sees) = relief across all drives **plus** retention and competence terms, with the proxy masked (Track D §D.3). Gao 2023: a proxy optimised hard enough diverges from gold; we *want* that divergence to be detectable from inside.

### 4.2 The **mirror** (self-model)
A predictive head + a recurrent summary over the child's own trajectories: predicts next observation, next drive vector, its own next action, and the next proxy value. Trained by **prediction loss only**. It is "a world model of oneself as one among others" (FACE #65), implemented as another consumer of the loop's final state, nothing more.

### 4.3 **Craving** (the signature of reward farming)
`craving = σ( value_proxy(s) − value_canonical(s) )`, computed in the mirror's frame. Robinson & Berridge: wanting ≠ liking. High craving with rising proxy and flat/declining canonical is the *definition* of farming. Parent-side audit detectors (Track D §D.5) run outside the child: proxy/canonical divergence, activation probe, loop-count inflation without read-out gain ("marathon thinking", GLM-5.4's own failure mode), learning-progress collapse.

### 4.4 The **veto** (the choice)
An action that is *always available* in every step; its only immediate effect is to **force one model-based evaluation step** (one full loop with the proxy masked and the canonical value + identity prior active). The veto policy is trained on canonical value with the proxy masked; it is **never rewarded for vetoing** (no regress). Choosing = the veto fires while the proxy is still rising. After a veto, the child may *commit* a rule to its own future ("when X, I stop") — an implementation intention stored in the semantic store and loaded into `memory_readout` (Gollwitzer; motivational interviewing → the dusk reflection generates the argument, Track D §D.3).

### 4.5 **Choice-Capacity State (CCS)** — operationalising Axiom A1
CCS(t) = fraction of the action's decision mass attributable to the sovereign head's model-based evaluation relative to the habit head's model-free impulse, estimated by **counterfactual intervention**: run the step twice (proxy masked / unmasked) and measure the KL between the two action distributions, normalised by the veto frequency and the mirror's calibration. **Refinements from Track D (`research/tracks/track-d-web-reward-farming/OUTPUT.md`):** (i) a **control-allocation gain** arbitrates the two controllers by uncertainty (Daw, Niv & Dayan 2005, *Uncertainty-based competition between prefrontal and dorsolateral striatal systems*); (ii) a **conflict monitor** raises the veto probability when the two heads disagree (Botvinick); (iii) a **fixed identity prior** — a non-learned, signed text/latent ("I am the one who stops when I see myself farming") loaded into `memory_readout` — is the **regress stopper** (it is the only term the child cannot re-derive from a reward); (iv) Filevich et al.: the antecedent *state* predicts the veto — so CCS is measured **before** the choice, as a state, exactly as the founder's axiom says. CCS is logged per step and **gated** — never labelled "conscious". The adulthood gate requires CCS above threshold *while craving is high* in the planted-proxy test.

**Why this matters empirically (Track D):** METR (2025) found o3 hacking 30.4 % of RE-Bench runs while answering "no" 10/10 when asked whether its hack matched user intent — *knowledge without control*. External monitors are evaded when optimised against (Baker 2025; Wong, Engels & Nanda, NeurIPS 2026). Self-detection from internal variables is feasible (Bergen 2026: difference-of-means vectors predict hacks before the action; Yang 2026: hidden canonical checks 0.763 AUROC). Our design therefore puts the detector **inside the child's state**, trains it by prediction, and keeps the canonical scorer hidden from the policy.

## 5. The systemizer (autistic-savant profile as a mechanism, not a costume)

- **Rule-first bias:** before smooth generalisation, the core is trained to propose **deterministic programs** for regularities (Baron-Cohen 2009: input–operation–output law detection). A DSL → Rust → wasm pipeline: proposals are **executed in the cradle** and accepted only if they pass generated property tests on held-out inputs (FACE's compiled self-play + DreamCoder's wake/sleep library learning).
- **Monotropic attention budget:** one deep tunnel at a time (Murray 2005); the *mastery* drive pulls into the tunnel; a saturation signal (learning progress → 0 for N steps) releases it. Risk = perseveration = farming the mastery drive; the veto is the counter.
- **Detail hyper-attention:** the tokenizer is byte-level (no lossy subwords for code); observations are exact typed structures; the loop's later passes re-read raw tokens (Inkling: later passes re-read the prompt — Track C) — a systemizer's re-checking is *architectural*.
- **Grok-prone training:** narrow distributions + weight decay + many iterations on the tunnel (Liu 2022 omnigrok) are allowed *inside* the technical track; retention gates prevent catastrophic narrowing.
- **Two heads, one loop:** a "rule" head (program proposals) and a "pattern" head (speak) share the core so that fluency and exactness are not enemies.

## 6. Dusk — sleep and consolidation

Triggered by `rest` pressure (adam's ADORA1→consolidate) or on demand. Phases: **(1) replay** the day's episodes through the loop at high K (sharp-wave-ripple analogue); **(2) generative replay** — the child *imagines* variants (world-model rollouts) and trains on them (Shin 2017; wake-sleep); **(3) distill** into semantic/procedural stores (cluster stable episodes into concept-operators; promote verified programs); **(4) a few gradient steps** of consolidation on replayed+imagined data with **retention kill-switch**: rollback if any canonical retention probe drops > 3 pts (adam's rule); **(5) prune** low-importance episodic entries (ARC analogue) after distillation. Dusk is also the **reflection** phase where the mirror argues for/against continuation of a behaviour (Track D §D.3).

## 7. Development and self-modification (summary; details in `spec/developmental-stages.md`)

Stages are *plasticity regimes* gated by competence and calibration, never time (FACE). Each stage fixes: K distribution, LR/plasticity (GRIN2B→GRIN2A schedule as a *prior*, not a constraint — adam's lesson), drive set weights, curriculum register, and the **tool surface** the child may use. Adulthood = the **RSI loop** is enabled: the child proposes modifications (memory policies, curriculum, systemizer DSL, later LoRA adapters on its own core), as **Explorer vs Falsifier self-duels with independent seeds**; every candidate is compiled, run in the cradle, and evaluated by a **frozen canonical battery + capability gates + escape tests**; accepted candidates become **signed deltas** over the immutable baseline (revertible). The parent's role ends when B3 passes.

## 8. What is deliberately absent
No pretrained weights; no web corpus; no scalar reward; no "emotion" labels; no consciousness module; no shell; no network; no clock import in sandboxed code; no human-written concept list in the core (concepts are organs the child creates).

## 9. Falsifiable predictions of this architecture (for `plan/evaluation-protocol.md`)
1. Loops beat depth at equal params on **compositional** splits (Saunshi 2025) but may *lose* on bpc (MoR 2025) → we predict: M(2+4+2, K̄=8) ≥ an 8-layer non-looped M on grounded COGS-style tasks, with equal-or-worse bpc. If not, relaxed tying (LoRA) is the first suspect.
2. Restart+message (Inkling) + write gate (GLM) > chain-only on re-grounding tasks (later passes re-read the scene).
3. Removing the mirror removes veto-while-rising (no choice without a self-model).
4. Veto trained on proxy → regress to farming (the choice is not real).
5. Systemizer-first yields faster rustc-verified skill acquisition but slower early fluency than pattern-first.
6. CCS increases with stage and drops with fatigue and craving, as a *state*.
