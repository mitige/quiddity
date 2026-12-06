# quiddity

> **What makes us, us.**  
> quiddity is three pieces: a full-CUDA Rust developmental intelligence framework (**`marrow` v2**), zero-escape execution containment (**`cradle`**), and a minimalistic desktop Heterogeneous Cognitive Mixture-of-Experts harness (**`haec-harness`** / **`human`**). All three are engineered to train, verify, and run on a single desktop GPU (**NVIDIA RTX 3060 12 GB**, SM 8.6).

**Zero Python in the hot loop. Zero `nvcc` required (runtime NVRTC JIT). `#![forbid(unsafe_code)]` in the desktop harness. Strictly graded, falsifiable science.**

---

## Team & Roles

| Contributor | Ownership |
|---|---|
| **Evan** | AI Engineering & Research (cognitive architecture, looped transformer core, training curricula, RSI v2, evaluation & scientific grounding) |
| **Yanis** | Software Development & Refactoring (architecture cleanup, portability, modularity, harness & systems engineering — see [`REFACTORING.md`](REFACTORING.md)) |

---

## Start Here (For Developers)

If you are onboarding to this codebase, read these documents in order:

1. **[`REFACTORING.md`](REFACTORING.md)** — **Read this first if you are taking over or refactoring.** Prioritized backlog (`P0` security/soundness → `P4` Phase III scaling) with exact file paths, line numbers, root causes, and concrete target designs.
2. **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — Deep technical guide to all 20 crates in [`marrow/`](marrow/), the pure-CUDA Rust engine (BF16 SM 8.6 FlashAttention-2, looped `KvCache`, PEFT LoRA, GRPO), zero-escape containment (`cradle`), and every `marrow-cli` subcommand.
3. **[`docs/HARNESS.md`](docs/HARNESS.md)** — Deep technical guide to [`harness/`](harness/) (`haec-harness` / `human`): the native Rust Rune UI, the 4-expert Heterogeneous Cognitive MoE (`haec-s2` CUDA + `Qwen3.8-4B`/`9B` Vulkan `llama-server` + `marrow` RAG/`rustc`/Pulley oracle), streaming protocols, and GPU VRAM management.
4. **[`docs/MODELS.md`](docs/MODELS.md)** — Inventory of every custom checkpoint (`haec_v2_*`, Phase I baselines) and external GGUF expert model, including SHA-256 checksums, Ed25519 verification keys, and how to fetch them.
5. **[`results/PHASE2_SUMMARY.md`](results/PHASE2_SUMMARY.md)** — Honest, uninflated Phase II (`N00 → N10`) empirical scorecard with exact gate outcomes and kill-switch activations.
6. **[`00-README.md`](00-README.md)** & **[`charter.md`](charter.md)** — Original scientific charter, Axioms `A1–A7`, research tracks (`research/`), formal specs (`spec/`), and implementation plans (`plan/`).

---

## System Architecture at a Glance

```mermaid
flowchart TB
    subgraph UI["haec-harness (`human` Desktop App — unified Rune UI, #![forbid(unsafe_code)])"]
        Shell["shell.rs + quiddity-ui crate\nThrive-identical 12-panel monochrome OKLab shell (5 workspaces)\nchat column in ws1 center + train/eval/research panels"]
        Views["views/{chat,composer}.rs\nStreaming <think>/<retrieve>/<code>/<err>/<refuse>"]
        State["state.rs + parser.rs + storage.rs\nSession state & incremental tag parser"]
        Jobs["engine/jobs.rs (option B subprocess runner)\nSpawns `marrow` CLI + `cradle-test`; VRAM gate; report polling"]
    end

    subgraph MoE["Heterogeneous Cognitive MoE Worker (harness/src/engine/ + moe/)"]
        Probe["Expert 0: haec-s2 (40.6M BF16 Looped Transformer)\nLive CUDA prefill probe -> d=512 hidden state, entropy H, REFUSE/CODE/RETRIEVE priors"]
        Router["route_moe() Softmax Gate\nAutoMoe | Fast4B | Deep9B | HaecPure"]
        Llama["Expert 1 & 2: Loopback Vulkan llama-server b12973\nQwen3.8-4B-Q4_K_M (~61 tok/s) + Qwen3.8-9B-Q4_K_M (~35 tok/s)"]
        Oracle["Expert 3: marrow Oracle\nLocalRagEngine (1,580 KB docs + EpisodicStore) +\nKS-8 + rustc 1.99.1 -> wasm32 + haec_std + cradle Pulley sandbox"]
    end

    subgraph Core["marrow v2 Framework (20 Rust Crates, 106.8k LOC)"]
        CUDA["marrow-cuda + marrow-kernels + marrow-nn\nNVRTC SM 8.6 PTX, BF16 FlashAttention-2, LoopedKvCache, PEFT LoRA, GRPO"]
        Mind["marrow-loop + marrow-token + marrow-memory + marrow-dusk + marrow-body + marrow-mirror"]
        Verify["cradle (Landlock + seccomp + Wasmtime Pulley) + console + marrow-systemizer + marrow-rsi + marrow-eval"]
    end

    Views <--> State
    Shell <--> Views
    Shell <-->|"BoundedLatestSlot + UiIntentQueue"| Jobs
    Jobs -->|"spawn marrow / cradle-test"| Core
    State <-->|"mpsc + rune::Waker"| Probe
    Probe --> Router
    Router --> Llama
    Router --> Oracle
    Llama <-->|"mid-stream <retrieve> & multi-hop <err> repair"| Oracle
    Probe --> CUDA
    Oracle --> Verify
    CUDA --- Mind
```

---

## Repository Structure

| Path | Size / Scope | Description |
|---|---|---|
| [`marrow/`](marrow/) | 21 crates | Pure-CUDA Rust developmental intelligence framework (`marrow-cuda`, `marrow-kernels`, `marrow-nn`, `cradle`, `nursery`, `marrow-cli`, etc.) + the CUDA-free `quiddity-ui` Rune UI crate + Nix flake |
| [`harness/`](harness/) | Native Rust Rune desktop harness | Unified thrive-identical 12-panel UI (`haec-harness` / `human`) + Heterogeneous Cognitive MoE + option-B subprocess job runner + Nix flake |
| [`docs/`](docs/) | Technical docs | In-depth English developer references: [`ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`HARNESS.md`](docs/HARNESS.md), [`MODELS.md`](docs/MODELS.md) |
| [`REFACTORING.md`](REFACTORING.md) | Engineering backlog | Concrete, line-referenced refactoring roadmap for onboarding developers |
| [`scripts/`](scripts/) | Tooling | [`fetch-models.sh`](scripts/fetch-models.sh) — downloads & SHA-256 verifies Hugging Face GGUFs and private GitHub Release checkpoints |
| [`models/`](models/) | External GGUF weights | Target directory for stable `Qwen3.8-4B-Q4_K_M.gguf` / `Qwen3.8-9B-Q4_K_M.gguf` and optional `Qwen4-9B-Preview.gguf` (gitignored; fetched via `scripts/fetch-models.sh`) |
| [`results/`](results/) | Checkpoints & audits | Active signed `haec_v2_m6_final` BF16 checkpoint (committed), manifests, `haec_std_crate` (36 verified `#![no_std]` modules), provenance & eval reports |
| [`data/`](data/) | Local offline KB | `local_rust_kb.jsonl` (1,580 local Rust/`marrow` docs) and `primord_seed/` synthetic training seeds |
| [`spec/`](spec/) | Formal specs | Mind architecture, zero-escape `cradle` containment (L0–L6), developmental stages (G−1..G5) |
| [`plan/`](plan/) | Implementation plans | CUDA-Rust engineering plan, training schedule, evaluation protocol, roadmap, risk/ethics |
| [`research/`](research/) | Literature & tracks | Founder axioms (`A1–A7`), research synthesis, raw Tracks A–G, BibTeX ([`literature/references.bib`](literature/references.bib)) |
| [`run-harness.sh`](run-harness.sh) | Launcher | Convenience NixOS launcher that builds and runs `haec-harness` |

---

## Quick Start

### Hardware & OS Prerequisites

- **Tested host:** x86_64 Linux (NixOS 27.05, Linux 6.18.65), **NVIDIA RTX 3060 12 GB** (SM 8.6), NVIDIA CUDA driver 13.5, NVIDIA Vulkan ICD, `rustc 1.99.1`, `lld 21.1.8`, `wasm32-unknown-unknown` stdlib target.
- **Note on other GPUs / non-NixOS Linux:** NVRTC targets the detected GPU (any SM ≥ 8.0, override with `MARROW_CUDA_ARCH`), the KS-2 VRAM cap scales to the card (override with `MARROW_VRAM_CAP_MIB`), and NixOS-only driver paths are used only when present. The workspace root is auto-detected (or set with `--repo-root` / `QUIDDITY_ROOT`).

### 1. Clone & Fetch Models

The active signed `haec-s2` production checkpoint (`results/checkpoints/haec_v2_m6_final/`, 77.6 MiB) is committed directly in Git, so standalone `haec-s2` works immediately after cloning. The verified Vast RSI selection is byte-identical and is packaged as `haec_v2_rsi_vast_verified`; [the run report](docs/RSI_VAST_2026-12-06.md) explains why no experimental candidate replaced it.

To enable the full **Heterogeneous Cognitive MoE** (`Qwen3.8-4B` + `Qwen3.8-9B`) and/or download historical Phase I/II checkpoints from the private GitHub Release (`v0.1.0-checkpoints`):

```bash
# Download & SHA-256 verify stable Qwen3.8-4B (2.59 GiB) + Qwen3.8-9B (5.38 GiB) GGUFs
./scripts/fetch-models.sh --gguf

# (Optional) Download all 10 historical/stage custom checkpoints (~1.375 GiB) from GitHub Release v0.1.0-checkpoints
# Requires authenticated `gh` CLI with access to mitige/quiddity
./scripts/fetch-models.sh --checkpoints

# Or fetch the stable GGUFs and historical checkpoints
./scripts/fetch-models.sh --all

# Experimental alternative: Qwen4-9B-Preview (3.05 GiB), explicitly opt in
./scripts/fetch-models.sh --qwen4-preview
HAEC_DEEP_MODEL=Qwen4-9B-Preview ./run-harness.sh
```

### 2. Build & Test `marrow` v2 (Framework)

The repository root is a single Cargo workspace (`marrow/crates/*` + `harness`, one `Cargo.lock`,
one `target/`) and a single flake. On **NixOS**, `nix develop` enters the pinned CUDA 13.5 + Rust +
`libseccomp` + Rune UI shell (`nix develop .#headless` skips the UI / `llama-server` parts):

```bash
nix develop --command bash -lc '
  cargo test --release --workspace
  cargo build --release -p marrow-cli
  cargo run --release -p cradle --bin cradle-test
'
```

Quick GPU hardware smoke & kernel gradient check:

```bash
nix develop --command bash -lc '
  ./target/release/marrow smoke
  ./target/release/marrow gradcheck
'
```

### 3. Build, Test & Launch `haec-harness` (`human` Desktop App)

```bash
# Run all harness release tests with warnings denied
nix develop --command bash -lc '
  RUSTFLAGS="-D warnings" cargo test --release -p haec-harness -- --nocapture
'

# Build and launch the desktop Rune UI (automatically sets HAEC_ROOT)
./run-harness.sh --build

# Select another discovered signed BF16 checkpoint explicitly
HAEC_CHECKPOINT=haec_v2_rsi_vast_verified ./run-harness.sh

# Live release gate: signed native generation AND Qwen MoE + Rust verification
HAEC_CHECKPOINT=haec_v2_rsi_vast_verified nix develop --command \
  cargo test --locked --release -p haec-harness \
  boots_selected_signed_checkpoint_and_streams_pure_and_moe \
  -- --ignored --nocapture --test-threads=1
```

> **`llama-server` and preview status:** The root flake pins official build `b12973` (`59b716523f1ba73be12a9f0f51eb4c072b7fa523`) with Vulkan support and NixOS library patching. Qwen4-9B-Preview requires that `qwen4exp` runtime and receives its model-card sampling settings. It failed the 2026-12-06 live Rust verification and a direct signature probe, so stable Qwen3.8-9B remains the default deep expert; `HAEC_DEEP_MODEL=Qwen4-9B-Preview` is an explicit experiment, not a quality upgrade claim. For stable Qwen3.8 Gated DeltaNet on `llama-cpp` Vulkan, retain the prior warning against `-ctk q8_0 -ctv q8_0 --flash-attn on`; `harness/src/moe/pool.rs` uses `--parallel 1 --flash-attn auto --fit on --reasoning-format deepseek`.

---

## Release v1.1.0

The [v1.1.0 release notes](docs/RELEASE_v1.1.0.md) describe the verified model selection, measured native/MoE results, and exact artifact contents. The release provides `quiddity-v1.1.0-x86_64-nixos.tar.gz` for the three binaries and runtime, plus `quiddity-v1.1.0-haec_v2_rsi_vast_verified.tar.gz` for the signed model. The binary launchers require Nix and a compatible NVIDIA driver; they are not distribution-independent static executables. External Qwen GGUFs remain checksum-pinned Hugging Face downloads.

---

## Unified UI (thrive-identical chrome, ML/research drivable)

`human` now launches a **single unified Rune UI** ported from `thrive-ui` (frozen `104e92e`): the
same sober zero-chroma `OKLab` monochrome chrome, tokens, floating-panel mechanics, shortcuts, and
transport, with every panel's data rebound to `marrow` v2. The new pure-presentation crate
[`marrow/crates/quiddity-ui/`](marrow/crates/quiddity-ui/) (`#![forbid(unsafe_code)]`, zero CUDA)
holds `tokens`/`state`/`telemetry`/`view`/`host`/`adapter`; the harness embeds it via
[`harness/src/shell.rs`](harness/src/shell.rs).

**Twelve panels across five workspaces** (thrive's exact nine default rects are preserved):

| Workspace | Panels | marrow binding |
|---|---|---|
| 1 `live` | arena, choice, population, mind (+ chat column in the open center) | live generation trace canvas (tok/s, k, entropy, elapsed); CCS/choice/craving/`ImplementationIntention`/DomHack; checkpoint registry + RSI generations (pareto rust×english); `DrivesState` 6 drives + loop histogram + MoE/RAG attention + dusk |
| 2 `analytics` | league, system | frozen-suite/expert ladder + KS-8 quarantine + experts bridge; `NvmlMonitor` + `KillSwitchV2` KS-1..10 + `verify_strict` (SHA-256 + Ed25519) |
| 3 `sandbox` | sandbox, events, view | `cradle` verify/escape-tests/fuel presets/execution modes; `EngineEvent`/provenance ring (7 kinds); UI-local view controls |
| 4 `ml` | **train**, **eval** | job selector + hyperparameters + start/stop + live progress; eval suite launcher + results tables + gate badges |
| 5 `research` | **research** | read-only file tree + sanitized text viewer (`literature/`, `research/`, `spec/`, `results/*.md`) |

**All ML/research is drivable from the UI** via the option-B subprocess job runner
([`harness/src/engine/jobs.rs`](harness/src/engine/jobs.rs), zero marrow changes): it spawns the
`marrow` CLI (or `cradle-test`) with the exact subcommand + flags, one GPU job at a time (queue +
cancel), captures stdout into the event ring, mtime-polls `results/*.json` reports into the
snapshot, and gates GPU starts on free VRAM (KS-2). `btn-train` → StartJob/StopJob, `btn-dusk` →
RunDusk (real replay consolidation over the episodic store), population rows → LoadCheckpoint,
`btn-ckpt-verify` → `verify_strict`, sandbox probes → `cradle`, eval suites → `marrow phase2-stage-*
--eval-only`. Coverage-matrix + intent→argv tests prove every `JobKind` maps to its CLI argv.

```bash
# GPU-free law tests + ergonomics audit for the unified UI crate (31 tests)
cargo test -p quiddity-ui
# Harness a11y goldens (12-panel UI) + engine/parser/moe tests; re-bless with RUNE_BLESS=1
cargo test -p haec-harness
# Headless snapshots of any registered scene (release tooling feature)
./target/release/haec-harness --scene turn --snap /tmp/turn.png
```

Sober laws enforced by tests: strict zero-chroma `OKLab` (a=b=0) in dark+light, full lowercase via
`lc()`, zero `·`, header exactly 2 children, no double titles, dock auto-hide, zero pairwise panel
overlap, ws1 center opening ≥500 px, drag/clamp/Escape/z-order, Super+Alt+Arrow workspace carry,
slider drag/wheel, keyboard map, events filter/clear, optimistic handshake (no fakes for host-owned
flags), layout roundtrip+garbage rejection, intent coalescing, and an ergonomics audit (every control
reachable/labeled/effective; disabled chips never act).

---

## Current Project Status (Honest Scientific Ledger)

Following Founder Axiom **A7** (*zero inflation, zero hidden shortcuts*), every milestone has been audited rigorously:

| Subsystem | Verification Status | Measured Highlights |
|---|---|---|
| **`marrow` v2 Pure-CUDA Rust Engine** | **PASS (M0 / M0.5 / M1)** | 105/105 workspace tests; `cargo deny check` clean; SM 8.6 PTX BF16 FlashAttention-2 **7.07×** faster (`0.00 MiB` O(T²) VRAM); `haec-S2` (40.6M, 11.25M PEFT) **15,685 tok/s PEFT**, **724 tok/s** `B=8` KV-decode; `haec-M2` (72.3M) **10,259 tok/s PEFT** (`5.90 GiB` VRAM); exact `LoopedKvCache` (<1 BF16 ULP). |
| **Zero-Escape Containment (`cradle`)** | **PASS (L0–L6)** | **24/24** live `cradle-test` escape vectors DENIED on Linux 6.18.65 (Landlock ABI 7, seccomp-BPF, Wasmtime 51.0.0 Cranelift & zero-JIT Pulley interpreter, Ed25519 hash-chained ledgers, ANSI/BiDi/symlink sanitization). |
| **Continuous From-Scratch `haec-S2` (Phase II Stages A–D)** | **Partial / Honest Data Floor (M2–M6)** | Eliminated all 6 Phase I shortcuts. GRPO lifted held-in `rustc` compile rate **30×** (`2.1% → 65%`), unseen `FrozenRustOodSuite` partial passes **0/120 (Flat K=1) → 67/120 (Looped)**, weaning **PDR = 0.0123 < 0.05**, **36/36** verified `#![no_std]` `libhaec_std.rlib` modules, **4** live Pulley software tools (**1,374** calls, 0 traps). However, ~3M from-scratch tokens hit the lexical pretraining floor (`4.8%` strict unseen open-domain English, `0/120` strict 20/20 unseen Rust), and live kill-switches (`KS-1`, `KS-8`, `KS-9`, `KS-10`) + `CCS >= 0.60` **honestly blocked every unsound RSI v2 weight delta** (`0` corrupted weights admitted). See [`results/PHASE2_SUMMARY.md`](results/PHASE2_SUMMARY.md). |
| **Vast.ai RSI run (2026-12-06)** | **No accepted new delta; signed fallback retained** | Six standard generations plus one K=32/B=512 scaled generation completed their 36-Rust/48-English evaluations. No candidate produced an accepted generation checkpoint. The scaled candidate scored Rust `0/36`, English `2/48` versus control `1/48`, so it was not promoted. The selected 40.6M BF16 checkpoint has model SHA `b38c3fca…41213`; its Ed25519 signature and final local backup were verified, and the VPS stopped with `$0.2483` remaining. [Full run report](docs/RSI_VAST_2026-12-06.md). |
| **`haec-harness` (`human` Cognitive MoE)** | **PASS (53 unit/integration + deterministic live gate)** | The deterministic no-RAG code gate passed with exact stable `Qwen3.8-9B-Q4_K_M` selection, signed `haec-s2` native generation, MoE routing, and `rustc`/Pulley verification. A separate stochastic RAG/repair attempt failed and is preserved in the validation logs, so this is not a reliability guarantee. Prior Vulkan measurements were ~31–62 tok/s; the new gate checked correctness rather than throughput. Qwen4 Preview also loaded and routed, but produced no Rust code block and is opt-in only. Zero `unsafe`, zero extra Cargo dependencies, NVML-adaptive VRAM fit, clean process teardown. |

---

## License & Provenance

- Workspace crates carry `MIT OR Apache-2.0` metadata (see [`Cargo.toml`](Cargo.toml) and [`deny.toml`](deny.toml)).
- Private repository — do **not** commit `results/founder_private/` (Ed25519 signing keys) or local session logs; both are excluded via [`.gitignore`](.gitignore).
