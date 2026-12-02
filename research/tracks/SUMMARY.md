# Research tracks — SUMMARY (merge protocol)

> 2026-12-01 · Parallel-delegation protocol: 8 tracks launched, 3 kept running after the founder asked for ≤ 3 subagents; several died mid-run; the lead completed the gaps directly. **No failure is hidden.**

| Track | Agent | Outcome | Artifact(s) | Quality |
|---|---|---|---|---|
| A — FACE/CSRE digest | subagent died mid-run (closing note: McNemar 32 vs 7 confirmed; fold replication 35 vs 7, p=1.5e-5) | **lead-authored** from README, `language-mastery-english.md` §0/§3, `direction-globale.md`, `breakthrough.md`, `questions-100.md`, round-137/138 reports, `baby_language.cpp` | `track-a-face-digest/OUTPUT.md` (1.2k w) | solid on the decisive facts; 138 round reports not all read (stated) |
| B — adam / magi / faith / despair | original died; relaunch as B1 (adam) + B2 (others) | **both finished** (B1 ≈2.4k w; B2 ≈3.2k w) before the STOP arrived; lead added `OUTPUT.md` digest | `track-b-projects-digest/OUTPUT.md`, `OUTPUT-B1-adam.md`, `OUTPUT-B2-others.md` | high; exact numbers from JSON/CSV and source |
| C — looped transformers | finished (427 lines, ~6.6k w, ~30 primary sources fetched); lead's `LEAD-NOTES.md` corrected by its findings (Huginn 3.5B; Mohtashami≠loops; Schlag 2021) | complete | `track-c-web-loop-transformers/OUTPUT.md`, `LEAD-NOTES.md` | high; GLM-5.4 verified against Z.ai docs |
| D — reward farming & choice | finished (48.5 KB, 34-row evidence table, 65 refs); reconciled with the lead's concurrent draft (preserved as `OUTPUT-lead-draft.md`) and corrected 3 points (Gao BoN form; Daw 2005 title; Skalse = unhackability) | complete | `track-d-web-reward-farming/OUTPUT.md`, `OUTPUT-lead-draft.md` | high |
| E — English w/o LLM + savant | original + relaunch (E1) died, no output | **lead-authored** from verified search metadata (BabyLM 2025, TinyStories, COGS, Tomasello, Baron-Cohen) + lead's knowledge | `track-e-web-language-savant/OUTPUT.md` | adequate; E2 (savant/code curriculum) folded into the same file and `spec/architecture.md` §5 |
| F — containment & RSI | died mid-run; closing note reported 2026 wasm escape classes | **lead verified** the seven 2026 wasmtime advisories and wrote `LEAD-NOTES.md` (threat model seed, 24 escape tests, literature anchors); full spec in `spec/containment-zero-escape.md` | `track-f-web-containment-rsi/LEAD-NOTES.md` | adequate; NixOS option names to be verified by the implementer (marked) |
| G — CUDA Rust feasibility | **finished** (3.5k w; budget script + raw output) | complete; verified on this host (cudarc 0.19.10, nix attrs, store already holds CUDA 13.5 libs, 3060 peaks) | `track-g-cuda-rust-feasibility/OUTPUT.md`, `tools/` | high |
| H — frontier substrate | died, no output; **not relaunched** (founder: ≤ 3 subagents) | **folded by the lead** into `research/synthesis.md` §II.5 (design imports with grades) | — | adequate; fewer verified URLs than other tracks (stated) |

## Inconsistencies found and resolved
1. Huginn-0125 is **3.5B** (Track C), not 3.5M (lead's first note) — corrected in `LEAD-NOTES.md`.
2. "Mohtashami 2023 = loops for length generalisation" was wrong (that is Landmark Attention); the loops-for-length paper is Fan et al. 2024 — corrected.
3. Gao 2023: *both* BoN and RL gold curves peak then decline (Track D), not "BoN saturates" — the architecture uses the corrected reading.
4. `faith` is a Minecraft PvP bot, not the baby-brain project; the developmental stages are in FACE `baby_language.cpp` — recorded in Track B2 and Track A.
5. despair's GPU path is wgpu (WGSL), not CUDA — recorded.

## Open items carried to the roadmap
- R00/R02: measure real cudarc + cuBLASLt MFU on this 3060 (budget table is a model).
- R05: prove the *parent grammar* is compositional before birth.
- Implementer to confirm NixOS 27.05 option names in the cradle sketch (`spec/containment-zero-escape.md` §3).
- Track H's ideas (fast weights, modern Hopfield, CLS, workspace-as-state) are imported but their URLs were not all re-fetched; verify before any manuscript.

## Implementation-phase subagent audit (2026-12-01 – 2026-12-02)
- Maximum concurrent subagents respected (`≤ 2` at any time).
- Subagent 1 (`R05/R07 Nursery, Memory & Dusk Builder`): **succeeded** (0 failures; delivered `nursery`, `marrow-memory`, `marrow-dusk` passing all tests and R05/R07 verification).
- Subagent 2 (`R06 Cradle Containment & Console Builder`): **succeeded** (0 failures; delivered `cradle`, `console`, `cradle-test` passing 24/24 escape tests DENIED and 51/51 NixOS audit).
- Total implementation-phase subagent failures: **0**.
