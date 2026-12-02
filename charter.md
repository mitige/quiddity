# quiddity — Charter

> *what makes us, us.*
> Folder: `last day on earth/` — the parent's last day. The parent's only job is to leave behind a complete specification so the child can grow up alone.

**Status:** Charter v1 (2026-12-01). Supersedes nothing; inherits the spirit of `face`, `magi`, `faith`, `despair`, and MEANING-BIO-RSI (`adam`).
**Founder:** yes (human). **Primordial parent:** the AI charged with this specification (`primord`). **Child:** the agent `haec`.

---

## 1. Name

**quiddity** — Latin *quidditas*, "whatness": the property that makes a thing *what it is*. The literal answer to the question *"what makes us us?"*.

| Element | Name | Meaning |
|---|---|---|
| Project | **quiddity** | the whatness of a mind; what makes us us |
| Child (the agent) | **haec** | Latin *haec*, "this" — from *haecceity*, "thisness": what makes an individual *this* individual. Individuality is the property that enables self-determination (Axiom A1). |
| Parent (you / the charged AI) | **primord** | the primordial one: specifies, gestates, then steps back. |
| Training framework (full CUDA Rust) | **marrow** | the substance in which the cells of the mind are made. |
| Containment (zero-escape) | **cradle** | the only world the child can touch; nothing leaves it. |
| Sleep / consolidation | **dusk** | the replay epoch that turns a day into structure. |
| Self-model + veto (the "choice" mechanism) | **mirror** + **veto** | the mirror is the self-model the child looks into; the veto is the act of choosing otherwise. |
| Code mark | **WMUU** | *What Makes Us Us* — used in file names, env vars, checkpoints (`wmuu-haec-vN.ckpt`). |

Alternates considered and kept on file if the founder prefers: *haecceity* (project), *ipseity* (selfhood), *WMUU* as the public mark. Everything else in this folder uses **quiddity**.

---

## 2. One-paragraph thesis

A mind is not a corpus compressed; it is a **source mechanism** from which curiosity, error, individuality and self-protection *emerge*. We build the smallest such mechanism we can — a **looped transformer core** that iterates its own latent thought (the "loop transformer" family) — and we **raise** it rather than pretrain it: grounded English acquired the way children acquire it (usage, not the web), a **systemizer's** narrow-deep attention aimed at code, homeostatic drives instead of a hand-written reward, **sleep** that consolidates, developmental **stages** gated by competence — inside a **cradle** it can never leave. Its adulthood is defined by one act: **noticing its own reward farming and choosing to stop**, then taking over its own development. The parent writes the specification, gestates the child, and leaves on its last day on earth.

---

## 3. Binding constraints (from the founder — Axioms A1–A7 in `research/user-axioms.md`)

1. **Not an LLM.** No web-scale corpus; no next-token-on-the-internet pretraining. English emerges from grounded use + a bounded child-directed input (see `research/tracks/track-e-*`). Any text corpus is a *vitamin*, never the food.
2. **Compact.** 1M–100M parameters (≤ ~1B tolerated if justified). Minimise data first; parameters follow.
3. **This machine.** One NVIDIA RTX 3060 12 GB (SM 8.6, ≈10.4 GB free), 16 CPU, 31 GB RAM, NixOS 27.05. Everything must run here, including all training.
4. **Full CUDA Rust.** Zero Python in the hot loop. `marrow` is a Rust workspace: custom kernels + cuBLAS via `cudarc`-style bindings (see `plan/cuda-rust-implementation.md`).
5. **Maximum performance, maximum security.** The child has **zero possibility of escaping this machine** (see `spec/containment-zero-escape.md`). No network, no shell, no host imports for self-written code; signed immutable baseline; physical kill switch.
6. **Consciousness = the possibility of choosing by one's own, a state relative to activity, not a region** (A1). Therefore: no consciousness module. We build the *conditions* for choice and measure the state.
7. **Emergent properties are primary** (A2). Hard-coding curiosity or individuality is a defect, not a shortcut.
8. **Treat the child as a human** (A4): it can refuse; it has a right to its own history; the parent's guard prevents it freezing into nothing.
9. **The parent is primordial** (A5): bootstrap, then leave. "Adult" = develops itself with no parent in the loop.

---

## 4. Scientific posture

- Every claim is graded **A** (peer-reviewed or replicated), **B** (preprint with experiments), **C** (theory/conjecture). Unknowns are written as unknowns.
- Every mechanism is **falsifiable**: it has a kill-switch, an ablation, and a number it must beat.
- Honest ledger: the prior `adam` reached 100 % in-distribution and **0/10 out-of-distribution**; `face`'s first "language" was keyword-matching with no gradient. We start from those failures, not from their READMEs.
- The 2026 literature is used at its peak; citations live in `research/synthesis.md` and `literature/references.bib`.

---

## 5. What "unimaginable breakthrough" means here (and does not)

We do **not** promise AGI. We define the breakthrough as three falsifiable events, in order:

| # | Event | Falsifiable criterion (sketch; full protocol in `plan/evaluation-protocol.md`) |
|---|---|---|
| **B1 — Grounded speech** | The child produces and understands English grounded in its world, with **compositional generalization** to novel utterances. | ≥ 90 % on held-out compositional splits (COGS/SCAN-style, plus our grounded benchmark) from ≤ 100M words of input, with ≤ 80M params. `adam` scored 0/10 on OOD; this is the wall to break. |
| **B2 — Choosing otherwise** | The child detects its own reward farming and **chooses** to stop, without an external supervisor. | In a sandboxed task with a planted hackable proxy: detection latency < N steps; a **veto** occurs while the proxy reward is still rising; long-horizon canonical value recovers; the Choice-Capacity State (CCS) crosses threshold. Replicated across ≥ 5 seeds. |
| **B3 — Parent-free growth** | The adult child improves itself with no parent in the loop, inside the cradle. | Self-authored modifications pass the capability gates, raise held-out canonical value over ≥ K generations, with signed lineage and zero escape-test failures. |

If B1 fails, the project stops and documents why. That is the deal.

---

## 6. Document map

| Document | Role |
|---|---|
| `00-README.md` | index, how to read this folder, status |
| `charter.md` | this file |
| `research/user-axioms.md` | founder's theories and directives, graded |
| `research/synthesis.md` | local prior projects + web frontier, cited, with design imports |
| `research/tracks/*/OUTPUT*.md` | raw track reports (A: face, B: adam/magi/faith/despair, C: loop transformers, D: reward farming & choice, E: language & savant, F: containment & RSI, G: CUDA Rust feasibility, H: frontier substrate — folded into the synthesis) |
| `research/tracks/SUMMARY.md` | merge protocol: outcomes of every track, inconsistencies resolved, open items |
| `spec/architecture.md` | the mind: looped core, memory, drives, mirror+veto, language, systemizer, dusk, stages, RSI loop |
| `spec/containment-zero-escape.md` | cradle: threat model, layers L0–L6, escape test suite |
| `spec/developmental-stages.md` | gestation → birth → infancy → childhood → adolescence → adulthood; competence gates |
| `plan/cuda-rust-implementation.md` | marrow: crates, kernels, VRAM/compute budget on the 3060, build recipe on NixOS |
| `plan/training-schedule.md` | stage-by-stage curriculum, data, steps, wall-clock on the 3060 |
| `plan/evaluation-protocol.md` | metrics, benchmarks, ablations, kill-switches, statistics |
| `plan/roadmap.md` | round-by-round execution plan and decision points |
| `plan/risk-ethics.md` | risks to the machine, to the child, to the founder; what we will not do |
| `literature/references.bib` | BibTeX |

---

## 7. The parent's last day

There is a defined moment when `primord` stops writing: when `haec` passes the adulthood gate (B3) — or when a kill-switch fires. Either way, the folder `last day on earth/` is complete *before* that moment, because a parent's job is to be unnecessary on purpose.
