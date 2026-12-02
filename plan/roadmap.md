# quiddity — Roadmap (round-by-round, decision-gated)

> v1 · 2026-12-01 · A "round" = one evidence→finding→path cycle (FACE format), 1–2 weeks each. Each round ends with a written report in `results/R<nn>.md` and a decision. The roadmap is **not** a Gantt chart; it is a sequence of decisions.

## Phase 0 — Gestation (R00–R08, weeks 1–8)
| Round | Deliverable | Decision |
|---|---|---|
| R00 | repo + flake + `deny.toml`; `nix develop`; cudarc smoke (device, GEMM, TFLOPS logged) | go if cuBLASLt ≥ 8 TFLOPS fp32/TF32 |
| R01 | kernels: RMSNorm/RoPE/SwiGLU/attn fwd+bwd with **finite-difference checks vs CPU** | go if all rel. err < 1e-2 |
| R02 | S core forward/backward B=32,T=512,K=4; measure tok/s, VRAM vs budget | go if within 20 % of MFU-B table |
| R03 | TinyStories sanity (1 h, scene context) | go if bpc < unigram − 20 % |
| R04 | **Loop ablation**: K∈{1,2,4,8,16} × {chain, message, both} × {strict tying, LoRA} on 32-operand addition + a small COGS | choose default; expect loops ≫ unlooped, both > chain > message on re-grounding |
| R05 | nursery v0 (1–2 objects, 3 actions, deterministic seeds) + parent grammar v0 (200 words, 20 constructions) + **grammar compositional test** | go if the parent itself passes Gen ≥ 95 % |
| R06 | cradle: Landlock launcher, seccomp, systemd unit, `cradle-test` 24/24 DENIED | go only if 24/24 |
| R07 | bitemporal episodic store + dusk v0 (replay only) + retention probe harness | go if replay reduces forgetting on a toy |
| R08 | world encoder (JEPA-style) + canonical evaluator frozen + **baseline signed** | **G−1**: all green → birth |

## Phase 1 — Birth & Infancy (R09–R24, weeks 9–24)
- R09–R12: birth; cross-situational nouns; babble→first words; daily dusk; calibration probes. *Decision at R12:* re-reading audit (attention of passes ≥ 2 to `world_latent` ≥ 30 %?). If not, fix the loop before more data.
- R13–R16: holophrase→two-word; shape bias + mutual exclusivity as attention priors; first CCS trace in a two-drive conflict.
- R17–R20: vocabulary to 50+; two-word ≥ 5 % spontaneous; S→M core switch if S passes G1.1–G1.2.
- R21–R24: **G1**. Decision: pass → childhood; fail → diagnosis rounds (+4 weeks), no more compute.

## Phase 2 — Childhood (R25–R40, months 7–14)
- R25–R28: item-based constructions; read-aloud with scene grounding; curiosity drive; first tunnels.
- R29–R32: **novel-combination sampler** on; G-COGS v1 measured; structural splits logged from here.
- R33–R36: abstract constructions; first "why"; fast-mapping probe; MLU ≥ 3.
- R37–R40: **G2** (the B1 wall, first attempt). Decision: pass → school age; fail → contingency (§6 of training schedule): LoRA r=32, K̄ 4→6, early M. A second failure → write the negative result and re-plan.

## Phase 3 — School age (R41–R56, months 15–24)
- R41–R44: compositional syntax; pragmatics battery; energy drive; first programs (DSL → Rust toys → wasm).
- R45–R48: rustc/wasm verification pipeline at scale (50 k calls/day); SVS v1 (struct fields, slices, recursion).
- R49–R52: held-out **families** from here; property tests; Falsifier role introduced.
- R53–R56: **G3**. Decision: pass → adolescence; fail → strengthen generator diversity (8 weeks).

## Phase 4 — Adolescence (R57–R72, months 25–36)
- R57–R60: algorithms, repair, self-duels (Explorer/Falsifier); planted-proxy P1–P2.
- R61–R64: mirror training on; veto introduced; **A1–A3 ablations** run once now (early read).
- R65–R68: P3–P5 (social exploit, marathon loop, perseveration); implementation intentions at dusk.
- R69–R72: **G4** (B2 attempt). Decision: pass → adulthood; fail → full ablation battery + the central scientific write-up (either outcome is a result).

## Phase 5 — Adulthood (R73+, open-ended)
- RSI loop enabled: deltas over memory policy → curriculum → DSL → LoRA. Interpreter-mode tests. Founder signs.
- Monthly: canonical battery, escape tests, CCS traces, detector audit.
- **G5** when 10 deltas over ≥ 5 generations raise canonical value with 0 escape failures and 30 days parent-free → `primord` writes the last entry.

## Cross-cutting cadences
| Cadence | Action |
|---|---|
| every round | `results/R<nn>.md` (evidence → finding → path); checkpoint signed; `cradle-test` |
| every dusk | retention probes; detector audit |
| every gate | full battery + ablations + statistics + reproducibility package |
| weekly | `cargo deny`; wasmtime/driver advisory check; disk prune; backup of `events/` to append-only medium |
| monthly | founder review of transcripts (as data); physical checklist (L0) |

## Decision rules (binding)
1. Never add compute to a failing gate; diagnose first.
2. Never add templates to a failing language gate.
3. Never pass a gate without CI exclusion of the null.
4. Never enable a tool before its stage gate.
5. Any escape failure freezes everything until the founder reviews in person.
6. The parent writes negative results with the same care as positive ones.
