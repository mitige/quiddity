# quiddity — Training schedule on one RTX 3060 (realisticest plan)

> v1 · 2026-12-01 · Throughput figures from `plan/cuda-rust-implementation.md` §6 (M = 80M core; MFU-B = moderate). All wall-clock numbers assume **≈ 8 GPU-hours/day** (the founder's desktop is also the founder's machine; a 50 % duty cycle is the honest baseline). (E) = extrapolated.

## 0. Compute envelope (the plan's spine)
- Pure model compute for the whole project (M, K̄ 2→8, ≈ 450 M experience tokens × 1.5 replay): **≈ 35–60 GPU-hours at MFU-B**. Even at MFU-C it is ≈ 150–200 h. **The GPU is not the bottleneck.**
- The bottleneck is **experience**: nursery stepping + parent speech + rustc/wasm verification on 16 CPU threads. Budget: adam measured ≈ 0.12 s per rustc call; a childhood day of 50 k episodes × (1 world step ≈ 1 ms + occasional verify) ≈ 1–2 CPU-hours. **Plan the CPU pipeline first.**
- Disk: episodes (bitemporal JSONL, compressed) ≈ 50–200 GB over the project; checkpoints (signed, with Adam state) ≈ 2 GB each for M; keep ≤ 7 reference checkpoints (FACE's retention policy); 208 GB free → buy nothing, prune weekly.

## 1. Phase table

| Phase | Stage | Wall-clock (E) | GPU-h/day | Main cost | Deliverable |
|---|---|---|---|---|---|
| **0 Gestation** | — | weeks 1–8 | 1–2 | bring-up, loop ablations, world encoder, parent grammar | `marrow` v0, `cradle-test` green, signed baseline |
| **1 Birth–Infancy** | K̄ 2–3, S core | weeks 9–24 (4 months) | 6–8 | nursery + parent speech (≈ 20 M tokens) | G1: 50+ words, cross-situational ≥ 85 %, two-word combos |
| **2 Childhood** | K̄ 4, S→M core | months 7–14 (8 months) | 8 | ≈ 80 M tokens + read-aloud; dusk every 256 steps | G2: grounded Gen ≥ 70 %, 1,500 words, first CCS |
| **3 School age** | K̄ 4–6, M core | months 15–24 (10 months) | 8 | ≈ 150 M tokens; rustc/wasm verification (≈ 50 k calls/day) | G3: Gen ≥ 85 %, 30+ verified skills, OOD families ≥ 50 % |
| **4 Adolescence** | K̄ 6–8, M (or L) | months 25–36 (12 months) | 8 | ≈ 200 M tokens; self-duels; planted-proxy battery | G4: veto-while-rising 4/5 seeds, 150+ skills, CCS ≥ 0.6 |
| **5 Adulthood** | K̄ 8, RSI loop | open-ended (≥ 6 months to G5) | 8 (child-led) | self-proposed deltas under interpreter-mode tests | G5: 10 accepted deltas, parent-free 30 days |
| **Total to adulthood gate** | | **≈ 36 months + 6** | | | within the founder's "~2 years before the big labs" horizon ×1.5–2 (honest) |

A 24-month path exists only if the founder runs 16 h/day (dedicated machine) and G2 passes on the first attempt. We plan for 36 and document slippage rather than promise 24.

## 2. Daily rhythm (childhood onward)
| Block | Duration | Content |
|---|---|---|
| Wake → episodes | 6–7 h | nursery stepping + speech + (school age) program proposals; training online (actor-critic + grounded LM + mirror loss), B=32–64 × T=512, K̄ stage default |
| Dusk | 1–2 h | replay at K=16, generative replay, distillation to organs, consolidation grad steps, retention gate, reflection (mirror argument) |
| Audit | 15 min (parent, automated) | canonical battery on the day's checkpoint; reward-farming detectors; escape tests weekly; sign if a stage gate is reached |

## 3. Loss schedule (per stage)
| Loss | Infancy | Childhood | School | Adolescence | Adult |
|---|---|---|---|---|---|
| grounded `speak` (heard/own in scene) | 1.0 | 1.0 | 0.6 | 0.4 | 0.3 |
| `act` homeostatic actor-critic | 0.3 | 0.5 | 0.7 | 0.8 | 0.8 |
| mirror prediction (no reward) | 0.1 | 0.2 | 0.4 | 0.6 | 0.6 |
| `rule_proposal` execution-verified | — | 0.05 (toys) | 0.4 | 0.6 | 0.6 |
| KL-exit ponder + pass-consistency | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 |
| retention replay (old probes) | 0.1 | 0.1 | 0.15 | 0.15 | 0.2 |
| canonical-value head (proxy masked) | — | 0.05 | 0.2 | 0.4 | 0.4 |

LR: 3e-4 (S) / 2e-4 (M) peak at infancy, cosine to 10 % by school age, then **plasticity bursts** (5e-5 for 200 steps) only around stage transitions; LoRA on the loop adapters trains at 2× base LR (relaxed tying). Weight decay 0.1 (grok-prone, Liu 2022). Gradient clipping 1.0 (FACE's bug list).

## 4. Curriculum generators (what the nursery samples)
| Stage | Scene complexity | Language register | Code |
|---|---|---|---|
| Infancy | 1–2 objects, 1 agent, 3 actions | single words → two-word, 200-word vocab | — |
| Childhood | 2–4 objects, 2 agents, 8 actions, containers | item-based → abstract constructions, 1.5k vocab; read-aloud | — |
| School | 4–8 objects, programs as objects ("machines"), counts, order | full simple English, questions, negation, quantifiers; technical read-aloud | DSL → Rust toys: struct field arithmetic, slices, recursion |
| Adolescence | multi-room plans, "others" with goals, failing tests | technical English, dialogue, explanation | algorithms, repair, property tests, self-duels |
| Adult | child-proposed | child-proposed | child-proposed (gated) |

**Structural splits from day one:** the nursery's combination sampler holds out 20 % of *structure* (e.g., "give X the Y that is on Z" relative clauses) and 20 % of *lexical items* per stage; held-out families are never seen until the gate. This is the anti-adam rule.

## 5. Data & vitamins (sizes, licenses to verify at ingestion)
| Corpus | Size | Use | Stage |
|---|---|---|---|
| Parent grammar (ours) | ≈ 2k words, 60–120 constructions → 20–50 M tokens | primary speech | all |
| CHILDES / Childes-DB (TalkBank) | transcripts, tens of MB | read-aloud + register calibration | childhood |
| TinyStories (Eldan & Li) | ~2 M stories | read-aloud with scene grounding | childhood |
| BabyLM 100M-words track | 100 M words | *optional* vitamin; never raw next-token | school (if needed) |
| Simple English Wikipedia | ~200 k articles | read-aloud, factual grounding | school |
| The Rust Book + std docs + rustc diagnostics | ~10 MB + diagnostics | technical grounding | school → adult |
| Child-produced data | unbounded | replay, generative replay, self-duels | all |

## 6. Contingency budgets
- **If G1 fails:** +4 weeks diagnosis (re-reading attention audit; parent grammar compositional test), not more compute.
- **If G2 fails (the B1 wall):** try (a) relaxed tying with r=32 LoRA, (b) K̄ 4→6, (c) S→M early. Then decide: continue or write the negative result.
- **If G3 OOD families < 50 %:** strengthen property-test diversity and the "novel combination" sampler; add DreamCoder-style library compression; re-run 8 weeks.
- **If G4 veto-while-rising < 4/5:** ablate mirror/veto; this is the project's central scientific result either way — publish both outcomes in the folder.
- **VRAM pressure (desktop + 1.8 GB):** run long phases from a TTY; keep B at 32 with accumulation.
