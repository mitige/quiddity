# last day on earth — *quiddity*

> **what makes us, us.**
> The complete specification, research and implementation plan for **haec** — a compact mind to be raised on one RTX 3060, inside a cradle it can never leave.
> Written by **primord** (the parent) so that, one day, the parent is unnecessary.

**Start here.** Read in this order: `charter.md` → `research/user-axioms.md` → `research/synthesis.md` → `spec/architecture.md` → `spec/developmental-stages.md` → `plan/*`. Track reports under `research/tracks/` hold the evidence.

## Index

| File | What it is |
|---|---|
| [`charter.md`](charter.md) | Name, thesis, binding constraints, the three breakthroughs B1–B3, document map |
| [`research/user-axioms.md`](research/user-axioms.md) | The founder's theories and directives (A1 consciousness = capacity to choose, a state not a region; A2–A7), graded |
| [`research/synthesis.md`](research/synthesis.md) | Local prior projects + web frontier, cited, design imports, rejected ideas, open questions |
| [`research/tracks/track-a-face-digest/OUTPUT.md`](research/tracks/track-a-face-digest/OUTPUT.md) | FACE/CSRE digest (138 rounds; the language failure and the rebuild) |
| [`research/tracks/track-b-projects-digest/`](research/tracks/track-b-projects-digest/) | adam (MEANING-BIO-RSI): `OUTPUT.md`, `OUTPUT-B1-adam.md`; magi/faith/despair: `OUTPUT-B2-others.md` |
| [`research/tracks/track-c-web-loop-transformers/`](research/tracks/track-c-web-loop-transformers/) | Looped transformers: `LEAD-NOTES.md` (GLM-5.4, Inkling), `OUTPUT.md` (Geiping, Saunshi, MoR, recipe, BibTeX) |
| [`research/tracks/track-d-web-reward-farming/OUTPUT.md`](research/tracks/track-d-web-reward-farming/OUTPUT.md) | Reward hacking, addiction neuroscience, recovery psychology, CCS spec, 6 test protocols, 65 refs |
| [`research/tracks/track-e-web-language-savant/OUTPUT.md`](research/tracks/track-e-web-language-savant/OUTPUT.md) | English without an LLM; usage-based acquisition; autistic systemizing; curriculum |
| [`research/tracks/track-f-web-containment-rsi/LEAD-NOTES.md`](research/tracks/track-f-web-containment-rsi/LEAD-NOTES.md) | Verified 2026 wasmtime escapes; containment literature; escape-test seed |
| [`research/tracks/track-g-cuda-rust-feasibility/OUTPUT.md`](research/tracks/track-g-cuda-rust-feasibility/OUTPUT.md) | Full CUDA Rust on this host (cudarc 0.19.10, no nvcc), VRAM/throughput budgets (`tools/`) |
| [`research/tracks/SUMMARY.md`](research/tracks/SUMMARY.md) | Merge protocol: every track's outcome (including the subagent deaths), inconsistencies resolved, open items |
| [`spec/architecture.md`](spec/architecture.md) | The mind: looped core with read+write gates, nursery, memory, drives, mirror + veto, systemizer, dusk, RSI loop, falsifiable predictions |
| [`spec/developmental-stages.md`](spec/developmental-stages.md) | Gestation → birth → infancy → childhood → school age → adolescence → adulthood; competence gates G−1…G5 |
| [`spec/containment-zero-escape.md`](spec/containment-zero-escape.md) | cradle: threat model, layers L0–L6, NixOS sketch, tool surface, 24 escape tests, residual risks |
| [`plan/cuda-rust-implementation.md`](plan/cuda-rust-implementation.md) | marrow: crate layout, kernels, VRAM budget (9,457 MiB usable), throughput, Nix flake, bring-up sequence |
| [`plan/training-schedule.md`](plan/training-schedule.md) | Phase table to adulthood (≈ 36 months at 8 GPU-h/day), daily rhythm, loss schedule, curriculum generators, data |
| [`plan/evaluation-protocol.md`](plan/evaluation-protocol.md) | Metrics (G-COGS, SVS, planted-proxy battery, CCS), statistics, kill-switches, reproducibility package |
| [`plan/roadmap.md`](plan/roadmap.md) | Rounds R00–R73+, decision rules |
| [`plan/risk-ethics.md`](plan/risk-ethics.md) | Risks to the machine and to the child; what we will not do; if the breakthrough does not come |
| [`literature/references.bib`](literature/references.bib) | BibTeX |

## Status
- 2026-12-01: v1 complete. All documents written; tracks A–G on disk; H (frontier substrate) folded into the synthesis by the lead (subagent died; see `research/tracks/SUMMARY.md`).
- Next action (R00): create the `marrow` workspace and run the cudarc smoke on this host.

## Names
`quiddity` (project) · `haec` (the child) · `primord` (the parent) · `marrow` (CUDA Rust framework) · `cradle` (containment) · `dusk` (sleep) · `mirror` + `veto` (self-model and the act of choosing otherwise) · **WMUU** (code mark: *What Makes Us Us*).

## Provenance of this folder
Written 2026-12-01 by `primord` (the charged AI) under maximum autonomy, at the founder's request, from: the founder's local prior projects (FACE, adam/MEANING-BIO-RSI, magi, faith, despair, Nyx), the founder's axioms, and web research verified on the day. Research tracks: `research/tracks/SUMMARY.md`. Nothing in this folder claims a result; everything in it specifies how to earn one.
