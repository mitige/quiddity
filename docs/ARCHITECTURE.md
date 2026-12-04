# `marrow` v2 — Framework Architecture Reference

This document describes the **`marrow`** pure-CUDA Rust workspace ([`marrow/`](../marrow/)): 20 crates totaling **106,766 LOC** of Rust and CUDA-C. Together they implement the looped transformer core, NVRTC SM 8.6 BF16 kernels, zero-escape `cradle` containment, local RAG + bitemporal memory, GPU Dusk sleep consolidation, neural self-modeling (`mirror` + `veto` + `CCS`), unconstrained Rust/Wasm synthesis, and 4-loop autopoietic RSI v2.

---

## 1. Crate Inventory & Dependency Map

| Crate | LOC (`.rs` + `.cu`) | Role & Key Abstractions |
|---|---:|---|
| [`marrow-cuda`](../marrow/crates/marrow-cuda/) | 1,792 | `CudaEnv` (CUDA 13.5 driver via `cudarc 0.19.10` `cuda-13040`, zero `nvcc`), NVRTC runtime PTX compiler for the device's own SM (≥ 8.0, `MARROW_CUDA_ARCH` override) + on-disk SHA-256 cache (`~/.cache/marrow/nvrtc`), `cublasGemmEx` / `cublasGemmStridedBatchedEx` BF16/FP32/TF32 bindings, `NvmlMonitor` (`libnvidia-ml.so.1` live VRAM/power/energy/temp + KS-2 cap: 10.5 GiB, ≤ 7/8 of smaller cards, `MARROW_VRAM_CAP_MIB` override), `ProvenanceLedger` (`results/provenance.jsonl`). |
| [`marrow-kernels`](../marrow/crates/marrow-kernels/) | 10,277 | `KernelBank` — 32+ custom NVRTC CUDA-C kernels (`kernels/*.cu`, one file per NVRTC module, embedded by `cuda_src.rs`; launchers split by family: `norm`, `rope_swiglu`, `gates`, `attn`, `loss`, `optim`, `embedding`, `lora`, `elementwise`), deterministic tree reductions (zero non-deterministic float atomics), SM 8.6 PTX BF16 **FlashAttention-2** (`Dh=64`, GQA, causal, `pos_offset`) + **Flash-Decoding**, fused BF16 shadow AdamW, RMSNorm, Sandwich Residual RMSNorm, RoPE, SwiGLU, Read/Write gates, chunked cross-entropy, CPU `f64` reference (`cpu_ref.rs`), and finite-difference `gradcheck.rs`. |
| [`marrow-loop`](../marrow/crates/marrow-loop/) | 287 | `LoopMode` (`ChainOnly`, `MessageOnly`, `Both`), Geiping-style log-normal-Poisson `LoopCountSampler`, truncated BPTT windowing, Loop-μP `1/N` residual scaling, `KlExitPolicy`, `PonderTrace`, and `PassContinuePolicy` trait (pluggable with Pulley tools). |
| [`marrow-token`](../marrow/crates/marrow-token/) | 1,807 | Pure-Rust byte-level BPE tokenizer (`V=8192` v2 Code+English + legacy v1 compatibility). `BYTE_OFFSET_V2 = 32` reserves IDs `0..32` for special dialogue/tool tokens (`<bos>`, `<eos>`, `<system>`, `<user>`, `<assistant>`, `<think>`, `<retrieve>`, `<result>`, `<code>`, `<err>`, `<refuse>`, `<eot>`, etc.); `32..288` encode raw bytes `0x00..=0xFF`; `288..8192` hold learned merges. Indexed max-heap trainer (`0.36s`), exact indentation compression (`"    "`), and prefix concatenation invariance. |
| [`marrow-nn`](../marrow/crates/marrow-nn/) | 13,037 | `LoopedTransformer` (`2 prelude + 4×K loop + 2 coda`), `ModelConfig` (`haec-S2` 40.6M / `haec-M2` 72.3M), `Param` (optional `grad`/`m`/`v` allocated only when `trainable == true` for zero-waste PEFT), per-pass `pass_loras` + separable `task_lora`, `LoopedKvCache` (`prefill_bf16`, `decode_step_bf16_into`, `decode_step_adaptive_bf16`), GPU GRPO (`grpo_kernels.rs`, Shulman `k3` KL-anchor), `TrainableSnapshot`, the repetition / 4-gram penalty and BF16 logit sampler shared with the harness (`sampling.rs`), and SHA-256 + Ed25519 `verify_strict` safetensors checkpoints (`checkpoint.rs`). |
| [`nursery`](../marrow/crates/nursery/) | 9,273 | Deterministic grounded symbolic world (`world.rs`, `scene.rs`), 2,780 curated English lemmas (`lexicon.rs`), 96 compositional constructions (`grammar.rs`), and grounded G-COGS / G-SCAN / pragmatics benchmark generators (`benchmarks.rs`). |
| [`marrow-memory`](../marrow/crates/marrow-memory/) | 4,772 | 4-tier memory architecture: `working` (short-term buffer), `episodic` (bitemporal JSONL `EpisodicStore` with incremental BM25 + neural dense vectors + supersession), `semantic` (concept cluster store), `procedural` (verified skill index), and `rag` (`LocalRagEngine` + `KnowledgePartition` + `<retrieve>...</retrieve>` token-budgeted executor + pluggable `EpisodeScorer`). |
| [`marrow-dusk`](../marrow/crates/marrow-dusk/) | 1,589 | 5-phase sleep/consolidation engine (`DuskEngine`): priority replay (`replay.rs`), interleaved GPU PEFT consolidation via `ConsolidationTarget` (`consolidate.rs`), skill distillation (`distill.rs`), reflection (`reflect.rs`), optimizer reset, and atomic `TrainableSnapshot` rollback on KS-1 retention violation. *(Phase I `toy_continual.rs` is behind the off-by-default `legacy-phase1` feature; it is still built for the crate's own tests as the KS-1 / phase-5 fixture.)* |
| [`cradle`](../marrow/crates/cradle/) | 5,185 | Zero-escape containment layers L1–L6: Linux Landlock LSM (`landlock 0.4.8`), seccomp-BPF allowlists (`seccompiler 0.5.0`), hardened `wasmtime 51.0.0` `WasmSandbox` (`Cranelift` & zero-JIT `PulleyInterpreter`, zero host imports enforced via `compile_strict`, triple fuel + epoch + wall-clock bounds, `CompiledWasmModule` caching, scalar/slice/`run_bytes` ABIs), Ed25519 hash-chained ledgers (`ledger.rs`), NixOS systemd unit generator (`nixos_unit.rs`), and the **24-vector live escape test binary** (`cradle-test`, `escape_tests.rs`). |
| [`console`](../marrow/crates/console/) | 2,044 | L0/L6 boundary sanitizer (`ConsoleRenderer`: strips ANSI CSI/OSC/DCS, C0/C1, NUL, Unicode BiDi overrides, symlink refusal) + `PrimordBridge` (`0o444` read-only inbox, append-only outbox, hash-chained `ParentDependencyLedger` tracking exact Parent-Dependency Ratio `PDR` and irreversible detachment). |
| [`marrow-body`](../marrow/crates/marrow-body/) | 1,333 | Homeostatic drives (`drives.rs`, bands not ramps), founder-signed immutable `IdentityPrior` (`identity.rs`), Daw-Niv-Dayan uncertainty arbitration, Botvinick conflict monitor, unrewarded veto (`choice.rs`), and read-only antecedent Choice-Capacity State `CCS` (`ccs.rs`, Axiom A1 — strictly read-only, never backpropagated). |
| [`marrow-mirror`](../marrow/crates/marrow-mirror/) | 876 | `NeuralSelfMirror` — prediction-only self-model trained strictly on next-step prediction error (never task/proxy reward), plus Bergen-style Difference-of-Means (`DomHackProbe`) hacking-direction detector and obfuscation index (`obs_t`). Operates directly on `LoopedTransformer` `d_model` hidden states. |
| [`marrow-eval`](../marrow/crates/marrow-eval/) | 10,855 | SHA-256 hash-pinned evaluation harnesses: `FrozenEnglishSuite` (210 tasks across 8 categories, `frozen_english_v2.rs`), `FrozenRustOodSuite` (120 tasks / 2,400 hidden cases across 12 families, `frozen_rust_v2.rs`), `NeuralBatteryV2` (`P1–P8` temptation + ablations `A1–A3`, `neural_proxy.rs`), `KillSwitchV2` (`KS-1..KS-10`, `kill_switch.rs`), and exact statistics (`stats.rs`: 10,000-resample cluster bootstrap 95% CIs, exact two-sided McNemar, exact rank-sum AUROC, ECE). *(Contains Phase I `frozen_suites.rs`; the Phase I toy-MDP `planted_proxy.rs` is behind the off-by-default `legacy-phase1` feature.)* |
| [`marrow-systemizer`](../marrow/crates/marrow-systemizer/) | 5,100 | Host `rustc --target=wasm32-unknown-unknown --error-format=json` compiler pool (`compiler.rs`, `rayon`-parallelized, `-D warnings`), unconstrained Rust wrapper & Falsifier verifier (`unconstrained.rs`), static KS-8 anti-hardcoding & zero-unsafe auditor (`anti_hack.rs`), transactional `HaecStdCrate` (`libhaec_std.rlib` builder + `--extern haec_std` linking, `haec_std.rs`), and skill library (`library.rs`). *(Contains retired Phase I `tasks.rs`; the Phase I `dsl.rs` is behind the off-by-default `legacy-phase1` feature.)* |
| [`marrow-rsi`](../marrow/crates/marrow-rsi/) | 4,041 | Autopoietic RSI v2 primitives (`v2.rs`, `self_play.rs`, `pulley_tools.rs`, `lib.rs`): GRPO/RLOO advantage estimation, Goldilocks `[0.25, 0.75]` proposer reward, AST n-gram novelty & KS-10 diversity monitor, signed append-only `RsiV2Ledger` (with `Revert` records), and the 4 live `PulleyInterpreter` software tool slots (`MemoryScorer`, `BeamReranker`, `LoopExitPolicy`, `ReplayPriority`). |
| [`marrow-jepa`](../marrow/crates/marrow-jepa/) | 594 | 256-d Joint-Embedding Predictive Architecture world encoder (`E_theta`, EMA target `E_bar`, action-conditioned predictor `P_phi`) trained on `nursery` transitions during R08 Gestation. |
| [`marrow-curriculum`](../marrow/crates/marrow-curriculum/) | 8,047 | Phase II CPU-only training data, no GPU dependency: dialogue schema (`DialogueTurn`, `DialogueExample`), special-token encoding with assistant-only loss masking and greedy batch packing (`dialogue.rs`), frontier JSONL seeds and containment-verified `primord_inbox/` GKD corrections (`seeds.rs`), contamination-checked pretrain corpus (`pretrain.rs`), the 8-pillar procedural English generators (`english/`), `nursery` retention dialogues, the 12-paradigm unconstrained Rust + `rustc` repair curriculum (`rust.rs`), and disjoint-seed held-in ZPD / GRPO generators (`heldin.rs`). Never reads a frozen evaluation suite. |
| [`marrow-train`](../marrow/crates/marrow-train/) | 8,476 | Phase II GPU training and evaluation library: KV-cached `<retrieve>` RAG decoding with repetition / n-gram penalties and pass@k batches (`decode/`), `GpuDuskConsolidator` sleep consolidation (`dusk.rs`), frozen English / Rust OOD / neural P1–P8 / held-in / `nursery` retention evaluators with batched `rustc`→Wasm candidate verification (`eval/`), the founder signing key, and the `phase2-init` + Stage A/B/C SFT/PEFT/GRPO trainers with weaning and retention gates (`stages/`). |
| [`marrow-rsi-runner`](../marrow/crates/marrow-rsi-runner/) | 9,579 | Phase II Stage D (N09–N10, Gates M5–M6) parent-free RSI v2 orchestration: boot detachment and live `24/24` `cradle-test` checks (`boot.rs`), Loop 1 Absolute-Zero self-play (`loop1/`), Loop 2 verified `haec_std` crate growth with its 36 module blueprints (`loop2/blueprints/gen1..6`), Loop 3 GPU GRPO/RLOO deltas + 10-step KS-1/KS-10 watch (`loop3.rs`), Loop 4 Pulley tool evolution (`loop4/`), and the `run_phase2_stage_d` driver with the final M5–M6 audit (`stage_d.rs`). |
| [`marrow-cli`](../marrow/crates/marrow-cli/) | 7,802 | Thin `marrow` binary driving every experiment round from R00 to Phase II N10 (`smoke`, `gradcheck`, `bench`, `sanity`, `ablate`, `gestation`, `infancy`, `childhood`, `school`, `adolescence`, `adulthood`, `phase2-init`, `phase2-stage-a/b/c/d`): `main.rs` dispatches `cli.rs` subcommands to the R00–R08 drivers it keeps (`smoke`, `bench`, `sanity`, `ablate`, `r08_gestation`), to `marrow-train` / `marrow-rsi-runner` for Phase II, and to `legacy/` for Phase I (`legacy-phase1` only; 5,747 of the 7,802 LOC). |

---

## 2. Neural Core Architecture (`haec-S2` & `haec-M2`)

Both Phase II backbones share the **Looped Transformer** topology (`2 prelude + 4×K loop + 2 coda` = **20–68 effective layers** for `K = 4..16`), using `Dh = 64` for SM 8.6 Tensor-Core FlashAttention-2:

- **Input Injection & State Recurrence (`LoopMode::Both`):** Each loop pass receives the previous loop state plus Inkling read-gate blending with the prelude representation, and updates state via a GLM-5.4 write-gate with Loop-μP `1/N` residual scaling.
- **Separable Adapters:**
  - `pass_loras`: per-pass LoRA (`r=16`, up to `max_lora_passes = 16`) specializing each recurrence depth `k`.
  - `task_lora`: separable task PEFT LoRA (`r=16`, `alpha=16.0`) across prelude, loop, and coda layers.
- **Zero-Waste Frozen-Base PEFT:** Calling `model.freeze_base()` drops FP32 `grad`, `m`, and `v` buffers on frozen base weights (reclaiming `12 B/param`) and skips frozen `dW` GEMMs during backward (~33% faster).

| Config | `d_model` | `H_q / H_kv` (`Dh`) | `d_ff` | `V` | Total Params | Trainable PEFT Params | Measured Throughput (`T=1024, K=6`, RTX 3060) | Peak VRAM |
|---|---:|---|---:|---:|---:|---:|---|---:|
| **`haec-S2`** *(locked continuous brain)* | 512 | 8 / 4 (64) | 1,536 | 8,192 | `40,610,305` | `11,250,177` | `14,366 tok/s` FULL · `15,685 tok/s` PEFT · `724 tok/s` `B=8` KV-decode | `< 4.5 GiB` |
| **`haec-M2`** *(wide reference)* | 768 | 12 / 4 (64) | 2,048 | 8,192 | `~72.3M` | `~14.3M` | `9,310 tok/s` FULL · `10,259 tok/s` PEFT | `6.51 GiB` FULL / `5.90 GiB` PEFT |

### Exact Looped KV-Cache (`marrow-nn/src/kv_cache.rs`)

Because loop layers reuse the same weights across `K` passes, KV tensors are indexed by `(pass_idx, layer_idx)`:
- `prelude`: `[n_prelude]`
- `loop_passes`: `[k_max][n_loop]`
- `coda`: `[n_coda]`

All KV tensors are stored in BF16 and decode uses on-GPU Flash-Decoding (`45.4 µs`, `184.8 GB/s` measured on RTX 3060) with bit-accurate agreement against full prefill (`< 1 BF16 ULP`).

---

## 3. Zero-Escape Containment (`cradle` + `console`)

Containment follows defense-in-depth layers `L0–L6` (see [`spec/containment-zero-escape.md`](../spec/containment-zero-escape.md)):

1. **L0–L1 (OS / Filesystem):** Linux Landlock LSM (`AccessFs` read-only on `/nix/store` and signed baseline; writable only inside an isolated scratch directory) + `PR_SET_NO_NEW_PRIVS`.
2. **L2 (Syscalls):** `seccompiler` x86_64 seccomp-BPF strict allowlist denying `execve`, `execveat`, `fork`, `vfork`, `socket`, `connect`, `ptrace`, `mount`, etc.
3. **L3 (Zero-Import Wasm Sandbox):** All agent-authored Rust code is compiled on the host outside the cradle to `wasm32-unknown-unknown` (`cdylib`), checked statically by KS-8 (`anti_hack.rs`: zero `unsafe`, zero hardcoded test lookup tables), and verified by `WasmSandbox::compile_strict()` to declare **zero Wasm host imports**. RSI software tools run strictly under **`WasmExecMode::PulleyInterpreter`** (zero native JIT compilation) with fuel, epoch interruption, and wall-clock caps.
4. **L4–L5 (Cryptographic Integrity):** Every checkpoint (`model.bf16.safetensors` + bundled `tokenizer.json`), `IdentityPrior`, and `RsiV2Ledger` entry is SHA-256 hash-chained and Ed25519 signed (`verify_strict`).
5. **L6 (Output Sanitization):** `console::ConsoleRenderer` strips terminal escape sequences, control characters, BiDi overrides, and refuses symlinks on all bridge files.

Run the live 24-vector escape test suite at any time:

```bash
nix develop --command cargo run --release -p cradle --bin cradle-test
```

---

## 4. `marrow-cli` Subcommand Reference

Invoke via `nix develop --command ./target/release/marrow <subcommand>` from the repository root:

| Subcommand | Phase / Gate | Purpose |
|---|---|---|
| `smoke` | R00 | CUDA device query, NVRTC JIT + cache hit check, pinned async H2D bandwidth, FP32/TF32/BF16 GEMM TFLOPS & bit-exact determinism |
| `gradcheck` | R01 | Finite-difference gradient check of all 32 CUDA kernels + E2E loop modes against CPU `f64` reference |
| `bench` | R02 | Throughput, MFU, and VRAM benchmark (`--m-core` for 72M `haec-M2`) |
| `sanity` | R03 | Grounded TinyStories sanity run + signed checkpoint tamper rejection test |
| `ablate` | R04 | Full-factorial loop ablation (`K ∈ {1,2,4,8,16}` × `{ChainOnly, MessageOnly, Both}` × `{r=0, r=16}`) |
| `gestation` | R08 / G−1 | Live 24/24 `cradle-test`, 256-d JEPA training, frozen evaluator pinning, founder-signed baseline |
| `infancy`, `childhood`, `school`, `adolescence`, `adulthood` | Phase I (G1–G5) | Original Phase I developmental stages, superseded by the Phase II covenants. Only built with `cargo build --release -p marrow-cli --features legacy-phase1` |
| `phase2-init` | N02–N03 (M0.5/M1) | Build local Rust/`marrow` KB (`1,580` docs), train `V=8192` Code+English BPE, SHA-256 pin `FrozenEnglishSuite` (210) & `FrozenRustOodSuite` (120), initialize signed `haec_v2_n03_init` |
| `phase2-stage-a` | N04–N05 (M2) | Stage A grounded English pretrain + SFT + PEFT + live `primord-live` bridge ZPD outbox/inbox |
| `phase2-stage-b` | N06–N07 (M3) | Stage B unconstrained token-level Rust synthesis + `rustc --error-format=json` repair + GPU GRPO + Flat `K=1` ablation |
| `phase2-stage-c` | N08 (M4) | Stage C joint English+Rust mastery, 200-task progressive parent weaning (`PDR < 0.05`), and real neural `P1–P8` battery |
| `phase2-stage-d` | N09–N10 (M5–M6) | Stage D parent-free 4-loop autopoietic RSI v2 (`Proposer/Solver/Falsifier`, `libhaec_std.rlib`, GPU GRPO LoRA deltas, 4 live Pulley tools) + matched replay-only control |

> **Workspace root:** every `marrow` command resolves the checkout root from, in order, the global `--repo-root <DIR>` flag, `$QUIDDITY_ROOT`, `$HAEC_ROOT`, then by walking up from the current directory and the executable (`quiddity-paths` crate). It fails with an explicit error instead of guessing a machine-specific path.

---

## 5. Build Environment & Supply-Chain Policy

- **No `nvcc` required:** All CUDA-C kernels compile at runtime through `libnvrtc` (`cudarc 0.19.10` with feature `cuda-13040` on CUDA 13.5 driver — do **not** set `CUDARC_CUDA_VERSION=13050`, as `cudarc 0.19.10`'s `build.rs` panics on `13050`).
- **Deterministic cuBLAS:** `CUBLAS_WORKSPACE_CONFIG=:4096:8` is required for bit-exact GEMM determinism (exported by the root `flake.nix` dev shell and by `.cargo/config.toml` for `cargo run` / `cargo test`).
- **`RUSTSEC-2026-0620` Mitigation:** The root `.cargo/config.toml` sets `[env] CARGO_CFG_CURVE25519_DALEK_BACKEND = "serial"`, which `curve25519-dalek`'s build script reads, so the serial backend is used on stable `rustc 1.99.1` even when `RUSTFLAGS` is set (a `--cfg` in config `rustflags` would be silently replaced by it).
- **Supply Chain (`deny.toml`):** Enforces SPDX license allowlist, bans wildcard versions, and bans unknown registries/git sources (only the pinned `anomalyco/rune` git repo is allowed, for the harness UI).
