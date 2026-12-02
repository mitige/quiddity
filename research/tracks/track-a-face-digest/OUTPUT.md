# Track A — FACE / CSRE digest (lead-authored)

> Sources: `~/WindowsBackup/Projects/ai/face/README.md`, `docs/language-mastery-english.md`, `docs/direction-globale.md`, `docs/breakthrough.md`, `docs/questions-100.md`, `docs/round-138-report.md` (latest), `docs/round-137-report.md`, `src/baby_language.cpp`. 138 round reports exist (`docs/round-02 … round-138`); only the latest and the diagnosis were read in full.

## 1. What FACE is

**FACE — Cognitive Self-Restructuring Engine.** C++20 + CUDA (RTX 3060 12 GB, CUDA 12.9). Substrate: **bit-sliced boolean DAG programs** — each bit of a `uint64_t` is one independent experience, so 64 experiences per machine word; batches are SoA. Measured **25.8 ms for 2^30 experiments** (≈ **41.7 Gexp/s**, PCIe round-trips included) vs 4.8–6.3× slower CPU reference, bit-exact checksum (`README.md`). 260/260 unit tests.

Three levels of change (`README.md`): *learning* (what the agent knows) → *adaptation* (how it solves) → *cognitive evolution* (the mechanisms that let it learn/adapt). The **CSRE** is the component that rewrites the mechanisms.

**Learning loop ("compiled self-play", `README.md`):** generative environment = hidden boolean circuits on 8 variables become Rust `fn synth(x0..x7: bool) -> bool`. Zero external corpus. Pre-filter bit-sliced (64 exps/word), only zero-train-error candidates go to real `rustc`, then validated on 128 independent experiences (64 held-out + 64 adversarial). Escalation: mutation → counterfactual intervention → recombination → restart when introspection detects a plateau of repeated failures.

**Verified numbers (`README.md`):** on 240 novel paired tasks, causal-attribution controller reaches **33.3 % vs 22.9 %** for fixed intervention (32 vs 7; exact McNemar p ≈ 7e-5); neutral on homogeneous arithmetic (avoids regression, no gain).

## 2. CSRE mechanisms (keep)

| Mechanism | What it does | Status |
|---|---|---|
| **Knowledge calibration states** | non-conceptualised → believed → applicable → explicable → consolidated → invalidated. Consolidation requires retention evidence; invalidation on one contradiction. | implemented, tested |
| **Introspection by error signature** | limitations grouped by family / strategy / error signature; a repeated high-confidence error yields a *functional priority*, not an emotion. | implemented |
| **Inter-domain discovery** | structural similarity ignoring labels. | implemented |
| **Independent validation before adoption** | held-out gain + adversarial tolerance + retention protection + budget (params/compute). | implemented |
| **Explorer vs Falsifier-consolidator "parents"** | two roles, same instruction set; reproduction combines algorithms not weight averages; independent validation seeds prevent collusion. | specified (`breakthrough.md`), partially implemented |

## 3. The honest failure: "language" was not language

`docs/language-mastery-english.md` §1 (verbatim facts):
- §1.1 "Aucun apprentissage n'avait lieu": training was `for (auto& w : weight_q_) w += lr * noise(rng);` — random noise. No `gradient/backward/backprop` anywhere.
- §1.2 evaluation = presence of a keyword: `pass = res.utterance.find(item.expected_keyword) != npos`.
- §1.3 the "ADAM & EVE" engine was `if (prompt.find("feistel")) … else if (prompt.find("somme")) …` branches (confirmed in `src/language_mastery_engine.cpp`: hardcoded triplets such as "conscience est une propriete emergente de l autoreference causale").

**Reconstruction (rounds ~98–138):** BPE tokenizer learned on corpus; hand-written backprop transformer (pre-LN, GELU, AdamW, clipping) with finite-difference gradient check; real English corpus split by document. Bugs found & fixed while doing it: uninitialised gradient buffers (OOB), LayerNorm backward given the wrong tensor (rel. error 1.0), lost bias gradient, unused `grad_clip` (diverged 2.59→3.26).

**Measured language results:**

| Model | Params | Config | Throughput (3060) | bpc valid / test | Notes |
|---|---|---|---|---|---|
| v43-era | 13.87M | d384, 6 heads, 6 layers, ctx 192 | **690 tok/s** | **2.42 / 2.50** (unigram 3.33, uniform 3.56) | real-vs-shuffled 400/400; grammaticality 42/50 (p=5.8e-7) |
| round-138 small | 13.90M | d384/6/6/ff1536, batch 8×256 | **10,730 tok/s** | 2.749 / 2.748 (500 steps only) | |
| round-138 large | **98.64M** | d768/13/12/ff3072, batch 8×256 | **2,159 tok/s** | **2.569 / 2.612** (500 steps) | real-vs-shuffled 400/400 (1.75 nats); **competence probes 51/104 = 49 %, p=0.616 (chance)** |

**Open-generation QA (the wall):** best CoQA `v50` **26/500 EM, 6.33 % F1**; SQuAD `v53` **4/500 EM, 3.44 % F1**; extraction pointer + ranker `v43` 30/500 EM (6.0 %) on SQuAD but **1/500 EM on a CoQA holdout** — no robust out-of-domain generalisation. 138 rounds of decoding/ranking/windowing variants moved EM by single digits. Round 138's own verdict: *"le résultat reste un pilote de scaling, pas une maîtrise de l'anglais"*.

**Throughput lesson (derived):** effective FLOPs at round-138 = 6·N·tok/s ≈ 13.9M×6×10,730 ≈ **0.9 TFLOPS**; 98.6M×6×2,159 ≈ **1.3 TFLOPS** — i.e. **~7–10 % of the 3060's fp32 peak** in their hand-rolled C++/CUDA. A cuBLAS-backed Rust stack at 30–40 % MFU would be **3–5× faster** at equal model size — a free multiplier before any algorithmic change.

## 4. The "baby language" developmental engine (FACE `src/baby_language.cpp`)

Stages: `babbling` ("babil — imitation syllabique") → `one_word_holophrase` → `two_word_telegraphic` ("paires conceptuelles") → `emergent_grammar` ("composition causale"). Vocabulary with frequencies, `semantic_links` {subj, rel, obj, strength}. Behaviour was **template-generated** (`"ba... ba... ma ?"`, `focal_word + " " + assoc`), and stage transitions were heuristic (`update_developmental_stage`). The persisted JSON (`test_language_mastery_brain.json`) shows a French vocabulary of ~200 words dominated by function words ("la" ×121, "le" ×69). **Verdict:** the *stage taxonomy is right* (it mirrors the child-language literature); the *mechanism was a script*. Keep the taxonomy, replace the mechanism with a learned looped core + grounded curriculum.

## 5. Founder's design principles (verbatim-grade)

From `direction-globale.md`, `breakthrough.md`, `questions-100.md`:
- FACE does not imitate the human; its fundamental properties (individuality, curiosity, error, self-protection) *emerge* from a **source mechanism**. "Take the mechanism from which all others derive."
- Intelligence = interacting independent mechanisms **and** a single latent thing.
- Compact: **1M–100M params** (≤ ~1B tolerated). Minimise data first. "Zero data" = zero external corpus, never zero priors (rustc, operators, generators carry knowledge — measured separately).
- Proof of understanding = a capability that could not exist without first learning something that precedes it. *Learning ≠ understanding ≠ generalisation: three separate measures.*
- Individuality is primordial because it enables **self-determination** ("détecter son propre reward-farming, agir par-dessus").
- Treat the AI as a human (rights, refusal), also for the commercial narrative. Horizon ~2 years. Rustc is the main judge. Agent executes its own Rust (compiled self-play).
- World models per concept + a shared world, nested → "organs". Concepts can be unnamed (ineffable).
- Access-consciousness as an *event* (falsifiable engineering hypothesis), measured by broadcast cost / planning quality / transfer.
- Stages = plasticity regimes (birth → childhood → adolescence → adult), gated by competence and calibration, never by time alone.
- "Leçon polémique": every anthropomorphism must pay rent in data, transfer, retention or compute — or be deleted.

## 6. Security ideas present
`security-architecture.md` / `production-architecture.md` exist (not read in full here); README mentions no silent fallback (CUDA required fails loudly), SHA-256 artifact validation, strict retention policy (7 reference checkpoints, 125 obsolete deleted). The containment spec for quiddity is written from scratch in `spec/containment-zero-escape.md` (Track F).

## 7. Keep / discard / fix for quiddity

**Keep:** CSRE calibration states; introspection by error signature; independent validation before adoption (held-out + adversarial + retention + budget); Explorer/Falsifier roles; bit-sliced DAG verifier as a *cheap pre-filter* for candidate programs; the discipline of evidence→finding→path in every round report; "learning ≠ understanding ≠ generalisation".

**Discard:** keyword-matching "language"; template-generated baby talk; QA-EM as the target metric (it rewarded pointer/ranker tinkering for 30+ rounds); hand-rolled matmul kernels.

**Fix:** language must be *grounded and compositional* from day one (the loop re-reads the world); the substrate must be a looped transformer with cuBLAS-class throughput; evaluation must separate perplexity, competence, and transfer — and stop optimising perplexity.
