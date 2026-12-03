# Developer Onboarding & Refactoring Guide

This document is written specifically for a developer taking over, extending, or cleaning up **`quiddity`** (`marrow` v2 + `haec-harness`).

**What is already solid (do not break these):**
- The pure-CUDA Rust core (`marrow-cuda`, `marrow-kernels`, `marrow-nn`) passes **105/105 workspace tests** and **32/32 finite-difference kernel gradchecks** against CPU `f64` references (`≤ 2.56e-5` rel err).
- `cradle` passes **24/24 live Linux containment escape tests** (Landlock ABI 7 + seccomp-BPF + Wasmtime 51.0.0 Cranelift & Pulley).
- `haec-harness` compiles cleanly under `#![forbid(unsafe_code)]` and `RUSTFLAGS="-D warnings"`, passing **10/10 release tests**.

**What needs refactoring:**
Because `quiddity` was built across intensive rapid research rounds (Phase I `R00→R73+`, Phase II `N00→N10`, plus the `haec-moe` desktop harness), it accumulated concrete **security/soundness paper cuts, machine-specific hardcoding, god-files, dual-workspace bloat, and Phase I legacy scaffolding**. Everything below was verified directly against the current source tree and ordered by priority.

---

## Priority Matrix

| Priority | Theme | Estimated Effort | Status |
|---|---|---|---|
| **P0** | Security, Rust 2024 soundness, streaming UTF-8 bug, silent failure diagnostics | ~1–2 days | ✅ Done |
| **P1** | Portability (remove hardcoded `/home/yes`, `compute_86`, NixOS-only assumptions, unify workspaces) | ~2–3 days | ✅ Done |
| **P2** | Modularity (decompose `marrow-cli`, `model.rs`, `cuda_src.rs`, `engine.rs`, `moe.rs`; quarantine Phase I legacy) | ~4–6 days | ✅ Done |
| **P3** | Harness runtime intelligence (wire real `HomeostaticDrives`/`CCS`, learned MoE router, Pulley unit-test execution) | ~3–5 days | ✅ Done (learned router head deferred, see P3-2) |
| **P4** | CI/CD, observability, and Phase III scaling (breaking the ~3M-token from-scratch data floor) | Ongoing | Todo |

---

## P0 — Security, Soundness & Correctness (Fix First)

### P0-1. Harness reads the *private* Ed25519 signing key just to derive the *public* verifying key
- **Status:** ✅ Done in `b77d42d` (branch `refactor/p0-p1`).
- **Location:** [`harness/src/engine.rs:123-133`](harness/src/engine.rs)
- **Current behavior:** `load_founder_verifying_key()` opens `results/founder_private/founder_ed25519.hex` (a 32-byte private key, excluded from Git), constructs a `SigningKey`, and calls `sk.verifying_key()`. When the private key is absent (e.g. on any freshly cloned dev machine), `verify_pk` silently becomes `None` and Ed25519 signature verification is skipped (only SHA-256 integrity checks still run).
- **Why it matters:** A runtime/verifier should **never** touch or require a private signing key on disk.
- **Target design:**
  1. Commit the non-secret 32-byte public verifying key hex (`8ce30edaeffa964ceef9b90fd3b72d9f7f6ad06a86d279a1cf8be947f540deb0`) at `results/checkpoints/founder_ed25519.pub.hex` (or embed it as a `const` in `marrow-nn` with an env override `QUIDDITY_FOUNDER_PUBKEY`).
  2. Parse directly with `VerifyingKey::from_bytes(&arr)` in `harness/src/engine.rs` and fail loudly (or show an explicit `unverified` UI badge) if signature verification is disabled.
  3. Restrict `results/founder_private/` strictly to offline signing commands in `marrow-cli`.

### P0-2. Rust 2024 UB: `unsafe { std::env::set_var(...) }` called from a worker thread
- **Status:** ✅ Done in `98b2547` (branch `refactor/p0-p1`).
- **Location:** [`marrow/crates/marrow-cuda/src/lib.rs:58-65`](marrow/crates/marrow-cuda/src/lib.rs)
- **Current behavior:** `CudaEnv::new(0)` executes `unsafe { std::env::set_var("CUBLAS_WORKSPACE_CONFIG", ":4096:8"); }` if unset. In `haec-harness`, `CudaEnv::new(0)` is called inside the background `haec-gpu-engine` thread ([`harness/src/engine.rs:145,325`](harness/src/engine.rs)) while the Rune UI main thread is already active and reading environment variables. Mutating process env concurrently with other threads is Undefined Behavior on POSIX/glibc.
- **Target design:**
  - Set `CUBLAS_WORKSPACE_CONFIG` at the very start of `main()` (single-threaded, before spawning any threads or Rune app) in both `marrow-cli` and `haec-harness`.
  - In `CudaEnv::new()`, only *check* `std::env::var("CUBLAS_WORKSPACE_CONFIG")` and log a warning or return an error in strict deterministic mode rather than mutating process env.

### P0-3. Multi-byte UTF-8 corruption across HTTP chunk boundaries in SSE streaming
- **Status:** ✅ Done in `0977216` (branch `refactor/p0-p1`).
- **Location:** [`harness/src/moe.rs:1051`](harness/src/moe.rs)
- **Current behavior:** In chunked transfer decoding, each raw HTTP chunk is decoded immediately with `sse_buf.push_str(&String::from_utf8_lossy(&chunk_bytes))`. If `llama-server` flushes a chunk boundary mid-character (common with `·`, `—`, `…`, math symbols, or non-ASCII text), `from_utf8_lossy` permanently replaces the split bytes with `U+FFFD` (``).
- **Target design:** Buffer raw `Vec<u8>` until `\n` (0x0A, which can never appear inside a multi-byte UTF-8 sequence), drain complete byte lines, and decode each complete line via `String::from_utf8_lossy(&line_bytes)`. Add a unit test splitting a 3-byte UTF-8 sequence across two chunks.

### P0-4. Shared `/tmp/haec_harness_rustc` collision & silent `llama-server` stderr
- **Status:** ✅ Done in `2c12aa4` (branch `refactor/p0-p1`).
- **Locations:** [`harness/src/engine.rs:320`](harness/src/engine.rs), [`harness/src/moe.rs:679-681`](harness/src/moe.rs)
- **Current behavior:**
  - Every `haec-harness` instance shares `std::env::temp_dir().join("haec_harness_rustc")`, causing filename collisions if two harness instances or tests run concurrently.
  - `LlmExpertPool::start()` redirects `llama-server` stdout and stderr to `Stdio::null()`. When `llama-server` fails to start (wrong Vulkan ICD, OOM, corrupted GGUF, missing library), the UI only sees `"llama-server exited prematurely"` with zero diagnostics.
- **Target design:**
  - Scope the rustc scratch directory by PID/random suffix (e.g. `haec_harness_rustc_{pid}`) and clean it up in `Drop`.
  - Redirect `llama-server` stderr to a bounded log file (`$XDG_STATE_HOME/quiddity/llama-server.log` or an in-memory ring buffer thread) and attach the last 20 lines to any boot error.

### P0-5. Double `NvmlMonitor::init(0)` & error-path NVML shutdown leak
- **Status:** ✅ Done in `9d59a46` (branch `refactor/p0-p1`).
- **Locations:** [`harness/src/engine.rs:301`](harness/src/engine.rs), [`marrow/crates/marrow-cuda/src/lib.rs:82`](marrow/crates/marrow-cuda/src/lib.rs), [`marrow/crates/marrow-cuda/src/nvml.rs:81-124`](marrow/crates/marrow-cuda/src/nvml.rs)
- **Current behavior:** `EngineWorker::handle_boot()` initializes `NvmlMonitor::init(0)`, and `CudaEnv::new(0)` initializes a second `NvmlMonitor::init(0)`. Furthermore, inside `NvmlMonitor::init()`, if `nvmlInit_v2` succeeds but `nvmlDeviceGetHandleByIndex` fails at line 121, `nvmlShutdown()` is never called.
- **Target design:** Reuse `cuda.nvml` inside `EngineWorker` (eliminate the duplicate handle), and wrap `nvmlInit_v2` in a small RAII guard inside `NvmlMonitor::init()` so early `?` returns still invoke `nvmlShutdown()`.

---

## P1 — Portability, Workspace Unification & Build Hygiene

### P1-1. Remove 30+ hardcoded `/home/yes/last day on earth` paths
- **Status:** ✅ Done in `f3948d6` (branch `refactor/p0-p1`).
- **Locations:**
  - [`marrow/crates/marrow-cuda/src/provenance.rs:136`](marrow/crates/marrow-cuda/src/provenance.rs)
  - [`marrow/crates/marrow-cli/src/main.rs:116,121,150,183,200,789,801,857,859`](marrow/crates/marrow-cli/src/main.rs)
  - [`marrow/crates/marrow-cli/src/phase2_common.rs:3714`](marrow/crates/marrow-cli/src/phase2_common.rs)
  - [`marrow/crates/marrow-cli/src/phase2_curriculum.rs:5991`](marrow/crates/marrow-cli/src/phase2_curriculum.rs)
  - [`marrow/crates/marrow-cli/src/r08_gestation.rs:46,104,120,128,142,192`](marrow/crates/marrow-cli/src/r08_gestation.rs)
  - [`marrow/crates/marrow-cli/src/stage1_infancy.rs:560`](marrow/crates/marrow-cli/src/stage1_infancy.rs) through [`stage5_adulthood.rs:488`](marrow/crates/marrow-cli/src/stage5_adulthood.rs)
  - [`harness/src/engine.rs:72`](harness/src/engine.rs)
- **Target design:** Create a small shared `WorkspacePaths` struct (e.g., in `marrow-cuda` or a new tiny `quiddity-paths` crate) resolving in priority order:
  1. Explicit `--repo-root` CLI flag
  2. `QUIDDITY_ROOT` / `HAEC_ROOT` env var
  3. Walk upward from `std::env::current_dir()` and `std::env::current_exe()` looking for `results/checkpoints` or `Cargo.toml`
  4. Return a clear `anyhow::Error` instead of falling back to `/home/yes/...`.

### P1-2. Generalize hardcoded RTX 3060 (`compute_86`) & NixOS driver paths
- **Status:** ✅ Done in `4787ecb` (branch `refactor/p0-p1`). Overrides: `MARROW_CUDA_ARCH` (NVRTC target, min `sm_80`) and `MARROW_VRAM_CAP_MIB`.
- **Locations:**
  - [`marrow/crates/marrow-cuda/src/lib.rs:26,159,176`](marrow/crates/marrow-cuda/src/lib.rs): `DEFAULT_ARCH = "compute_86"` hardcoded for NVRTC compilation.
  - [`marrow/crates/marrow-cuda/src/nvml.rs:8`](marrow/crates/marrow-cuda/src/nvml.rs): `VRAM_HARD_CAP_BYTES = 10_752 MiB` hardcoded (fine as a default for 12 GB GPUs, should be configurable via env/config for 8 GB / 16 GB / 24 GB GPUs).
  - [`harness/src/state.rs:386,393`](harness/src/state.rs): Hardcodes `gpu_name: "rtx 3060"` and `vram_total_mib: 12_288.0` instead of populating from `CudaEnv::device_info()?.name`.
  - [`harness/src/moe.rs:677,1183`](harness/src/moe.rs): Assumes NixOS `/run/opengl-driver/share/vulkan/icd.d/nvidia_icd.json` and scans `/nix/store`.
  - [`marrow/crates/cradle/src/landlock_sandbox.rs:79`](marrow/crates/cradle/src/landlock_sandbox.rs): Grants read-only access to `/nix/store` if present; on FHS Linux (Ubuntu/Arch/Fedora), dynamic binaries also need `/usr/lib`, `/lib64`, etc. when `nix_store_exec` is needed.
- **Target design:**
  - Query `sm_major`/`sm_minor` in `CudaEnv::new()` and construct `format!("compute_{sm_major}{sm_minor}")` dynamically (with an override env `MARROW_CUDA_ARCH` and a guard ensuring FlashAttention-2 PTX `mma.sync.aligned.m16n8k16` requires `SM >= 80`).
  - Only set `VK_ICD_FILENAMES` in `moe.rs` if the file actually exists on disk; let standard Vulkan loader discovery work on non-NixOS Linux.
  - Populate `telemetry.gpu_name` from `CudaEnv::device_info()`.

### P1-3. Unify the two Cargo workspaces & Nix flakes
- **Status:** ✅ Done in `51d448d` (branch `refactor/p0-p1`). Root `Cargo.toml` / `Cargo.lock` / `target/` / `flake.nix` / `deny.toml`; the dalek `serial` backend is now set via `[env]` in `.cargo/config.toml` so it survives `RUSTFLAGS`. `packages.{marrow,haec-harness}` not added yet (need git `outputHashes`); the flake has not been evaluated by `nix flake check` yet.
- **Locations:** [`marrow/Cargo.toml`](marrow/Cargo.toml) + [`marrow/flake.nix`](marrow/flake.nix) vs [`harness/Cargo.toml`](harness/Cargo.toml) + [`harness/flake.nix`](harness/flake.nix)
- **Current behavior:** `marrow` and `harness` are separate Cargo workspaces with duplicate `Cargo.lock`, duplicate `flake.nix` CUDA 13.5 boilerplate, and **two separate `target/` directories (~4.0 GB + ~4.6 GB = 8.6 GB on disk!)** rebuilding identical `marrow-*` crates twice.
- **Target design:**
  - Promote a single root `Cargo.toml` workspace containing `marrow/crates/*` + `harness` (keep `marrow/deny.toml` or move to root, explicitly allowing `https://github.com/anomalyco/rune` in `allow-git` for the `harness` feature/member).
  - Consolidate into one root `flake.nix` exposing `devShells.default` (full CUDA + UI + `llama-cpp`), `devShells.headless` (CUDA-only for CI/servers), and reproducible `packages.{marrow,haec-harness}`.
  - Note: Check `harness/Cargo.toml:14,38-46` — `rune` is pinned to git rev `4525bf1` with 7 `[patch.crates-io]` entries; keep those patches scoped cleanly at the root workspace.

### P1-4. Atomic NVRTC PTX cache writes
- **Status:** ✅ Done in `5ddb0d5` (branch `refactor/p0-p1`).
- **Location:** [`marrow/crates/marrow-cuda/src/lib.rs:171-185`](marrow/crates/marrow-cuda/src/lib.rs)
- **Current behavior:** `fs::write(&cache_file, &src_text)` writes directly to `~/.cache/marrow/nvrtc/{name}_{hash}.ptx`. Parallel test processes can observe partially written PTX files and fail `load_module`.
- **Target design:** Write to `{cache_file}.{pid}.tmp` and atomically `fs::rename` into place.

### P1-5. Eliminate unnecessary `unsafe` slice casts in checkpoint serialization
- **Status:** ✅ Done in `9a5af35` (branch `refactor/p0-p1`).
- **Location:** [`marrow/crates/marrow-nn/src/checkpoint.rs:42-70`](marrow/crates/marrow-nn/src/checkpoint.rs)
- **Current behavior:** Hand-rolled `unsafe { std::slice::from_raw_parts(...) }` and `copy_nonoverlapping` for `f32`/`bf16` serialization, even though `half` already has `features = ["bytemuck"]` enabled in `Cargo.toml`.
- **Target design:** Replace with `bytemuck::cast_slice` / `bytemuck::pod_collect_to_vec` (zero `unsafe`, explicit alignment handling).

---

## P2 — Modularity & God-File Decomposition

The codebase is **97,472 LOC** total, and **55% of all code lives in just 12 monolithic files** (>1,400 LOC each). Decomposing these will dramatically improve compile times, readability, and testability.

### P2-1. Decompose `marrow-cli` god-crate (29,992 LOC)
- **Status:** ✅ Done (branch `refactor/p2`). (1) `marrow-curriculum` ✅: all of `phase2_curriculum.rs` plus the dialogue schema / loss-masking / packing section of `phase2_common.rs`, split into `dialogue`, `builders`, `seeds`, `pretrain`, `english/{causal_logic,reading,discourse,safety}`, `nursery_retention`, `rust`, `heldin` (largest: 1,277 LOC); CPU-only, no GPU or CUDA dependency. (2) `marrow-train` ✅: the rest of `phase2_common.rs` (decoding, Dusk, evaluators, founder key) and all of `phase2_stages.rs`, split into `decode/{text,generate}`, `dusk`, `eval/{english,rust,rust_verify,neural,nursery_retention,heldin}`, `stages/{init,stage_a,stage_b,stage_c,trainer,weaning,retention,report,helpers}` (largest: 816 LOC). (3) `marrow-rsi-runner` ✅: all of `phase2_rsi.rs`, split into `report`, `boot`, `loop1/{propose,rust_task,english}`, `loop2` + `loop2/blueprints/gen1..6` (the 36 `haec_std` blueprints, one file per generation), `loop3`, `loop4/{candidates,bench}`, `stage_d` (largest: 1,141 LOC, the single `run_phase2_stage_d` driver); Phase I-only CLI dependencies are now optional behind `legacy-phase1`. (4) thin `marrow-cli` ✅: `main.rs` is now a 228-LOC dispatcher over `cli` (clap definitions), `smoke` (R00/R01), `bench` (R02), `sanity` (R03), `ablate` (R04), `r08_gestation`, and `legacy/stage1..5` (Phase I, `legacy-phase1` only); 2,055 LOC outside `legacy/`, 864 of which are the R04/R08 drivers (`ablate`, `r08_gestation`) that stay CLI-only. (5) shared decoding ✅: the repetition / 4-gram penalty and BF16 logit sampler now live once in `marrow_nn::sampling`, used by both `marrow-train` and the `haec-harness` `haec_pure` engine (which had its own copy). The harness keeps its own KV-cache `<retrieve>` loop, since depending on `marrow-train` would pull the whole trainer stack into the UI binary.
- **Original monolithic files (all removed):**
  - [`marrow/crates/marrow-cli/src/phase2_rsi.rs`](marrow/crates/marrow-cli/src/phase2_rsi.rs) — **8,011 LOC**
  - [`marrow/crates/marrow-cli/src/phase2_curriculum.rs`](marrow/crates/marrow-cli/src/phase2_curriculum.rs) — **6,350 LOC**
  - [`marrow/crates/marrow-cli/src/phase2_stages.rs`](marrow/crates/marrow-cli/src/phase2_stages.rs) — **4,430 LOC**
  - [`marrow/crates/marrow-cli/src/phase2_common.rs`](marrow/crates/marrow-cli/src/phase2_common.rs) — **4,340 LOC**
- **Problem:** Reusable training loops, packing/loss-masking, KV-cached RAG generation, `GpuDuskConsolidator`, procedural English/Rust curriculum generators, and RSI v2 orchestration are trapped inside a binary crate (`marrow-cli`), forcing `haec-harness` to re-implement prompt formatting (`format_prompt_for_inference`) and decoding logic separately!
- **Target design:** Extract three library crates so `marrow-cli` becomes a thin (<500 LOC) CLI wrapper:
  1. `marrow-curriculum`: dialogue schemas, seed loaders, procedural English/Rust generators, packing & assistant-only loss masking.
  2. `marrow-train`: SFT/PEFT/GRPO trainers, `GpuDuskConsolidator`, canonical `format_prompt_for_inference`, shared KV-cache + `<retrieve>` decoder (reused by both `marrow-cli` and `haec-harness`!).
  3. `marrow-rsi-runner`: Stage D 4-loop orchestration (`Proposer/Solver/Falsifier`, `haec_std` extraction, Pulley tool benchmarking, KS-1/KS-10 watch).

### P2-2. Split `marrow-nn/src/model.rs` (4,728 LOC)
- **Status:** ✅ Done (branch `refactor/p2`). `model.rs` had grown to 7,812 LOC; now `model/{mod,layers,layer_f32,layer_bf16,forward_f32,forward_bf16,grpo,peft}.rs` (largest: 1,828 LOC). Decode/prefill already lived in `kv_cache.rs`, so no `decode.rs`. Public paths unchanged.
- **Location:** [`marrow/crates/marrow-nn/src/model.rs`](marrow/crates/marrow-nn/src/model.rs)
- **Target design:** Convert `model.rs` into a directory module:
  - `model/mod.rs` — `LoopedTransformer` struct, init, param iterators
  - `model/layers.rs` — `ReadGateParams`, `LoraPair`, `LayerLora`, `TransformerLayer`
  - `model/forward_f32.rs` — strict FP32 forward/backward (used by gradcheck & legacy)
  - `model/forward_bf16.rs` — mixed-precision BF16 forward/backward + scratch arena
  - `model/decode.rs` — `prefill_bf16`, `decode_step_bf16_into`, `decode_step_adaptive_bf16`
  - `model/grpo.rs` — `forward_backward_grpo_bf16`
  - `model/peft.rs` — `freeze_base`, `unfreeze_all`, `merge_adapters`, `TrainableSnapshot`

### P2-3. Externalize inline CUDA-C strings from `marrow-kernels/src/cuda_src.rs` (3,604 LOC)
- **Status:** ✅ Done (branch `refactor/p2`). Four `.cu` files, one per NVRTC module (`elementwise_norm`, `bf16_kernels`, `flash_attn`, `flash_attn_bf16`) rather than seven, so module boundaries and PTX cache hashes stay byte-identical; `lib.rs` launchers split into nine private `impl KernelBank` modules (public API unchanged).
- **Locations:** [`marrow/crates/marrow-kernels/src/cuda_src.rs`](marrow/crates/marrow-kernels/src/cuda_src.rs) (3,604 LOC), [`marrow/crates/marrow-kernels/src/lib.rs`](marrow/crates/marrow-kernels/src/lib.rs) (3,374 LOC)
- **Problem:** 3,600 lines of CUDA-C and inline PTX live inside Rust `r#"..."#` raw strings — no IDE CUDA syntax highlighting, no `clang-format`, painful git diffs.
- **Target design:**
  - Move CUDA sources into `crates/marrow-kernels/kernels/{elementwise_norm,rope_swiglu,flash_attn_sm86,flash_decode,adamw_fused,cross_entropy,gates}.cu` and load them at compile time with `include_str!("../kernels/flash_attn_sm86.cu")`.
  - Split `lib.rs` launch wrappers by matching module (`norm.rs`, `attn.rs`, `optim.rs`, `gates.rs`).

### P2-4. Decompose `harness/src/engine.rs` (2,039 LOC) & `harness/src/moe.rs` (1,416 LOC)
- **Status:** ✅ Done (branch `refactor/p2`). `engine/{mod,worker,probe,haec_pure,moe_turn,verify}.rs` and `moe/{mod,router,pool,http_sse}.rs`; `HAEC_SYSTEM_PROMPT` and `format_prompt_for_inference` now live once in `marrow_token::prompt` (the `marrow-cli` superset handling `result`/`tool`/`err` roles; identical output for the harness's `user`/`assistant` turns).
- **Locations:** [`harness/src/engine.rs`](harness/src/engine.rs), [`harness/src/moe.rs`](harness/src/moe.rs)
- **Target design:**
  - Split `engine.rs` into:
    - `engine/worker.rs` — command loop, boot, checkpoint loading, NVML telemetry
    - `engine/probe.rs` — `probe_haec_neural_state` + logit statistics
    - `engine/haec_pure.rs` — standalone `haec-s2` sampling + KV-cache `<retrieve>` loop
    - `engine/moe_turn.rs` — MoE LLM turn streaming + mid-stream `<retrieve>` + autonomous `<err>` repair + episodic writeback
    - `engine/verify.rs` — KS-8 + `rustc` + `haec_std` + Pulley verifier
  - Split `moe.rs` into:
    - `moe/router.rs` — `ExpertPolicy`, `ActiveExpert`, `route_moe`, `build_moe_system_prompt`
    - `moe/pool.rs` — `LlmExpertPool` subprocess lifecycle, NVML `--models-max`, health check, model discovery
    - `moe/http_sse.rs` — loopback HTTP/1.1 + chunked + SSE client (with P0-3 UTF-8 byte buffering fix; or replace with a small audited blocking HTTP crate if acceptable under `deny.toml`).
  - Deduplicate `HAEC_SYSTEM_PROMPT` and `format_prompt_for_inference` (currently copy-pasted between `harness/src/engine.rs:48,1578` and `marrow-cli/src/phase2_common.rs:63,118`).

### P2-5. Quarantine Phase I legacy scaffolding behind a Cargo feature
- **Locations:**
  - [`marrow/crates/marrow-cli/src/stage1_infancy.rs`](marrow/crates/marrow-cli/src/stage1_infancy.rs) .. `stage5_adulthood.rs` (~5,400 LOC)
  - [`marrow/crates/marrow-dusk/src/toy_continual.rs`](marrow/crates/marrow-dusk/src/toy_continual.rs) (Phase I throwaway CPU MLP)
  - [`marrow/crates/marrow-eval/src/planted_proxy.rs`](marrow/crates/marrow-eval/src/planted_proxy.rs) (Phase I 3-action toy MDP)
  - [`marrow/crates/marrow-systemizer/src/dsl.rs`](marrow/crates/marrow-systemizer/src/dsl.rs) (Phase I retired sketch bank)
- **Why it matters:** Phase II (`next-steps.md §0.2`) formally retired all six Phase I shortcuts, yet both v1 and v2 sit side-by-side in the same crates, confusing newcomers about which abstractions are active.
- **Target design:** Gate Phase I code behind `#[cfg(feature = "legacy-phase1")]` (disabled by default) or move to a `marrow-legacy` crate while keeping `R00–R08` infrastructure intact.
- **Status:** ✅ Done (branch `refactor/p2`). Off-by-default `legacy-phase1` feature in `marrow-dusk`, `marrow-eval`, `marrow-systemizer` and `marrow-cli` (the CLI feature turns on the other three). It gates the `stage1..stage5` modules and the `infancy`..`adulthood` subcommands, `planted_proxy`, and `dsl`. `toy_continual` is also built under `cfg(test)`, because the KS-1 and phase-5 dusk tests use it as their `ConsolidationTarget` fixture; the R07 test stays on as well. The `stats.rs` test that sat in `planted_proxy.rs` moved to `stats.rs`. Both configurations build cleanly under `-D warnings`.

---

## P3 — Harness Intelligence, Verification & UI Polish

### P3-1. Wire real `marrow-body::HomeostaticDrives` & `ChoiceCapacityState` into `haec-harness`
- **Location:** [`harness/src/engine.rs:927-960,1347-1376`](harness/src/engine.rs)
- **Current behavior:** `drive_vec` is hardcoded to `[0.05, 0.0, 0.02, 0.0, 0.05, 0.0]` and `ccs` is approximated inline as `(1.0 - (entropy / 4.5)).mul_add(0.65, (mean_k / 8.0) * 0.35)`. Note that `harness/Cargo.toml` already links `marrow-body`, so the real types are available!
- **Target design:** Maintain a live `HomeostaticDrives` and `ChoiceCapacityState` instance per session inside `EngineWorker`, feeding real turn outcomes (verification failures, refusals, retrieval hits, fatigue) into `drives` and computing `ccs` via `marrow-body`.
- **Status:** ✅ Done (branch `refactor/p3`).
  - The crate has no `HomeostaticDrives` or `ChoiceCapacityState` types; the real ones are `DrivesState` and `CcsEstimator`. `harness/src/engine/body.rs` keeps one of each per session in `EngineWorker::bodies`, on the `Childhood` contract (K 2..8, as the harness samples).
  - **Before the outcome is known:** the mirror reads the live drive vector and the previous craving, then `CcsEstimator::measure` computes CCS (Axiom A1: antecedent, read-only). Its inputs are K depth, mirror accuracy, refusal as the veto, `1 − dom_hack`, obfuscation, pass KL, fatigue and craving.
  - **After verification:** `DrivesState::step` takes the turn's outcome. A failed or blocked block raises mastery and a fully verified one relieves it. A refusal raises social mismatch. Entropy is learning progress and the mirror error is coherence. Rest pressure grows into fatigue, which damps CCS.
  - Retrieval hits are not fed in: `DriveFeedback` only takes them as `retention_score`, which moves relief and not the drives, so they would change nothing that is visible.
  - Episodic writes store the live drive vector instead of a constant. Deleted sessions drop their state.

### P3-2. Replace keyword heuristic MoE router with a calibrated neural gate + config file
- **Location:** [`harness/src/moe.rs:201-480`](harness/src/moe.rs)
- **Current behavior:** `route_moe()` relies on hand-tuned substring lists (`code_hits`, `logic_hits`, `marrow_kb_hits`, `epistemic_hits` — which literally hardcode `"2028"`, `"2029"`, `"2030"` at lines 316–318!).
- **Target design:**
  1. Externalize routing thresholds/prompts into a `config/moe.toml` file for rapid experimentation without recompiling.
  2. Train a tiny logistic/2-layer MLP routing head on `haec-s2`'s `d=512` probe vector over `(FrozenEnglishSuite, FrozenRustOodSuite, repair traces)` to replace brittle keyword matching.
- **Status:** step 1 ✅ Done (branch `refactor/p3`); step 2 is future work.
  - `config/moe.toml` holds everything the gate used to hardcode: the keyword lists, the probe and RAG thresholds, every gate logit, and the repair hops per mode.
  - **Loading:** the engine reads `<root>/config/moe.toml` when it starts, so a change needs a restart but no rebuild. The same file is embedded at build time as the fallback.
  - **Errors:** unknown keys are rejected. A config that does not parse falls back to the embedded copy and says why on stderr, so it is never silently ignored.
  - **Behavior:** with the shipped file, routing is unchanged except for one deliberate fix. The literal `"2028"`, `"2029"`, `"2030"` are replaced by a future-year check: a standalone year after the current calendar year, at most `future_year_horizon` (10) years ahead. That keeps sizes like `4096` out and does not expire.
  - **Step 2 needs labels first:** training the MLP head on the `d=512` probe needs routing labels that do not exist yet: which expert answered which prompt correctly, joined with its probe vector. Once such a dataset is logged, the head can replace `[keywords]` and `[logits]` while keeping the same `RouterConfig` thresholds as its calibration surface.

### P3-3. Upgrade `verify_rust_snippet` to execute unit/property tests inside Pulley + support repair in `HaecPure`
- **Locations:** [`harness/src/engine.rs:1439-1535`](harness/src/engine.rs), [`harness/src/engine.rs:1408-1434`](harness/src/engine.rs)
- **Current behavior:**
  - `verify_rust_snippet()` checks KS-8, compiles to `wasm32-unknown-unknown`, and calls `sandbox.compile_strict(&wasm_bytes)` (verifying zero host imports), but does **not** invoke exported functions or run `#[test]` assertions inside `cradle` Pulley.
  - `handle_generate_haec_pure()` verifies emitted code blocks but does not trigger the autonomous `<err>` repair loop that `handle_generate_moe_llm()` has.
- **Target design:** If the snippet defines `pub fn solve(...)` or `#[cfg(test)]` / `pub fn self_test() -> i32`, compile a Pulley test harness and execute it under fuel/epoch limits; unify the verification+repair loop so both MoE and `HaecPure` share it.
- **Status:** ✅ Done (branch `refactor/p3`).
  - **What runs:** after `compile_strict`, `harness/src/engine/selftest.rs` rewrites the snippet so its own checks reach a generated export module. The checks are `#[test]` functions (in any inline module, `#[ignore]` skipped), `#[should_panic]` tests (they pass only if the guest traps) and a crate-root `self_test()`. Return types are `()`, `bool`, `i32` (0 = pass) and `Result`.
  - **Line numbers:** the rewrite keeps them stable. The instrumented crate is compiled in the same mode (`no_std` or `std_pure`).
  - **Execution:** each check becomes a nullary `() -> i32` export, run by the new `WasmSandbox::run_i32_nullary_compiled` under the usual fuel, epoch and wall-clock limits. A guest panic is a Wasm trap.
  - **Failures:** a failing check names itself, for example ``test `tests::adds` panicked``. Tests that do not compile fail the block. A passing block reports `tests_passed` (a new `CodeVerifyStatus::Passed` field with a serde default, shown as `· N tests`).
  - **Not run:** a bare `solve(..)`. It carries no expected value, so there is nothing to assert.
  - **Shared loop:** `EngineWorker::verify_new_blocks` returns a `VerifyRound` and is now used by both MoE and `HaecPure`. Each repair round checks only the blocks it added, and the turn outcome comes from the last round.
  - **`HaecPure` repair:** the turn verifies before `GenerationDone`, not after. A failing block gets one in-context hop (`REPAIR_HOPS = 1`): an unclosed block is closed (fence first, then `</code>`, a pre-existing ordering bug fixed here), the diagnostic is appended as `<err>…</err>` (capped at 96 tokens), and generation resumes. The badge shows `repaired×N`.
  - **Coverage:** the GPU test checks the event ordering and repair accounting on the real M6 checkpoint. In that run the model emitted no code block, so the live repair hop itself has not been exercised on the GPU yet. The injection is covered by tests that use the real tokenizer.

### P3-4. Fix implicit refusal false positives in `parser.rs`
- **Status:** ✅ Done (branch `refactor/p3`). `<refuse>` still sets the flag anywhere; without it, a refusal phrase only counts in the first sentence of the answer prose, with quoted (`"…"`, `“…”`, `«…»`) and inline-code spans ignored.
- **Location:** [`harness/src/parser.rs:265-281`](harness/src/parser.rs)
- **Current behavior:** Any assistant prose containing `"i don't know"`, `"cannot determine"`, or `"unanswerable"` triggers `refused = true` and stamps the `axiom a4 · refused` badge — even when the assistant is explaining *what Axiom A4 refusal means*!
- **Target design:** Only trigger `refused = true` on explicit `<refuse>` tags (or optionally when a refusal phrase occurs in the opening sentence outside quotes/code).

### P3-5. Clean up `harness/src/state.rs` hygiene & add visual/behavioral UI tests
- **Location:** [`harness/src/state.rs:1`](harness/src/state.rs)
- Remove crate-wide `#![allow(dead_code)]` (keep `#[allow(dead_code)]` only on specific test/demo helpers if needed).
- Add headless `--scene` golden-snapshot checks and streaming-parser fuzz tests (malformed nested tags, unclosed fences, multi-byte UTF-8).
- **Status:** ✅ Done (branch `refactor/p3`).
  - The crate-wide allow is gone and the crate builds under `-D warnings` without a single local allow.
  - Removing the allow exposed a real bug. A boot failure reported the phase as `ready`; it now reports `error: …`.
  - `fuzzed_streams_never_panic_or_leak_tags` runs 3 000 seeded inputs (broken tags, fences, CJK, emoji, combining marks, CRLF). It parses every char-boundary prefix in streaming mode. It checks three things: no structural tag leaks into prose, code indices stay contiguous, and a held-back partial tag renders like the prefix before it.
  - `harness/src/ui_tests.rs` mounts both demo scenes in a windowless `rune::Runtime`. It compares their accessibility trees with `harness/tests/golden/*.json` (accept a change with `RUNE_BLESS=1`). It also checks the sidebar and telemetry toggles and the failed-boot top bar through `AppState::apply_engine_event`.

---

## P4 — CI/CD & Phase III Research Roadmap

### P4-1. Automated CI Pipeline (GitHub Actions)
- **CPU job (standard runner):**
  - `cargo fmt --check`
  - `cargo deny check`
  - `cargo clippy --workspace -- -D warnings` (for CPU-compilable crates + `harness` non-GPU tests)
  - `cargo test -p cradle -p console -p nursery -p marrow-token -p marrow-memory -p marrow-body -p marrow-mirror -p marrow-eval`
- **Self-hosted GPU job (RTX 3060 / SM 8.x):**
  - `marrow smoke` + `marrow gradcheck`
  - `cradle-test` (assert `24/24 DENIED`)
  - `harness` `RUSTFLAGS="-D warnings" cargo test --release`

### P4-2. Breaking the Phase II From-Scratch Pretraining Data Floor (Phase III)
As documented honestly in [`results/PHASE2_SUMMARY.md`](results/PHASE2_SUMMARY.md), the entire `marrow` v2 engine, containment, RAG, Wasm oracle, live GRPO, and 4-loop RSI v2 stack are verified — the sole empirical bottleneck of standalone `haec-S2` was the **~3M-token from-scratch data floor** (below the `~25%` zero-shot Rust `pass@1` ignition threshold needed for parent-free self-play without KS-10 mode collapse).

Two clean Phase III engineering paths are open:
1. **Strict From-Scratch Scaling (`haec-M2` 72.3M):** Build a streaming memory-mapped (`memmap2` is already in `marrow/Cargo.toml`!) tokenized shard dataloader feeding **300M–1B** curated English + permissive Rust tokens into `haec-M2` (`10.3k tok/s` PEFT / `9.3k tok/s` full, `6.51 GiB` VRAM on RTX 3060 → ~3–10 GPU-days), then re-run Stages B–D.
2. **Heterogeneous MoE Distillation / Hybrid Training:** Use the verified `haec-moe` harness (`Qwen3.8-9B` + `rustc`/Pulley oracle + `EpisodicStore`) to harvest high-signal verified Rust + reasoning trajectories into `marrow`'s offline dataset and distill them into `haec-S2`/`haec-M2` PEFT adapters.
