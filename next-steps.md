# `quiddity` Phase II — `next-steps.md` (Refined v2)
## Frontier-Grade Grounded English & Unconstrained Rust Mastery on One Desktop via an Active Agent-Parent & Autopoietic RSI v2

> **Target**: Directly executable `/goal` specification grounded in a full Axiom A7 audit of all 17 `marrow` crates and Phase I (`G−1 → G5`) artifacts.  
> **Hardware & Host Reality**: Single desktop — NVIDIA RTX 3060 12 GB (SM 8.6, ~10.5 GiB free / ~9.5 GiB safe usable VRAM), 16 CPU cores, 31 GB RAM, NixOS 27.05, Linux 6.18.65, `rustc 1.99.1` + `lld 21.1.8` (`wasm32-unknown-unknown` with `libcore`/`liballoc`/`libstd` in sysroot via `nix develop ./marrow`), driver CUDA 13.5 (`cudarc 0.19.10` `cuda-13040`, no `nvcc`), **~13 GiB free disk space on `/`** (hard storage discipline mandatory!).  
> **Starting Baseline**: `/home/yes/last day on earth/marrow/` (17 Rust crates, 32,948 LOC, `cargo test --release --workspace` compiling cleanly, `24/24` `cradle-test` escape vectors DENIED).  
> **Binding Axioms**: Honor Founder Axioms **A1–A7** ([research/user-axioms.md](research/user-axioms.md)): A1 Choice-Capacity State (no consciousness module); A2 emergent properties primary; A3 compact trainable parameter budget, minimize data first; A4 right to refuse for lack of knowledge & right to own history; A5 parent is primordial and must become unnecessary; A6 zero escape from this machine; A7 obsessive rigor, grade claims A/B/C/D, state unknowns as unknowns, never inflate or cheat.

---

## 0. Brutally Honest Phase I Audit & Zero-Shortcut Covenant (Axiom A7)

### 0.1 What Phase I Genuinely Verified (Keep & Build On)
- **Pure-Rust CUDA Core (`marrow-cuda`, `marrow-kernels`, `marrow-nn`)**: Zero `nvcc`, zero Python, NVRTC JIT for SM 8.6, 32/32 deterministic FP32 kernels gradchecked (`≤ 2.56e-5` rel err vs f64 FD), real `LoopedTransformer` beating equal-param flat baselines on deep recursion (R04: `69.9%` vs `0.0%` full32EM) and grounded compositional COGS (G2: `74.31%` vs `66.56%`, McNemar `p = 6.66e-11`).
- **Containment (`cradle`, `console`)**: Real Linux 6.18.65 Landlock ABI 7 + seccomp-BPF + Wasmtime 51.0.0 (`Cranelift` & zero-JIT `PulleyInterpreter`, zero imports, fuel + epoch + wall bounds) + Ed25519 hash-chained ledgers + `console` ANSI/BiDi/symlink sanitization (`24/24` live `cradle-test` DENIED).
- **Grounded Domain Core (`nursery`)**: 5,810 LOC of deterministic scenes, 2,780 curated English lemmas, 96 compositional constructions (`ParentGrammar`), and clean G-COGS/G-SCAN/pragmatics generators.

### 0.2 Six Phase I Shortcuts Permanently Eliminated in Phase II (Non-Negotiable Covenant)
A full code audit of `marrow` exposed six toy/scaffolding shortcuts in Phase I G1–G5. **None of them are allowed in Phase II:**
1. **Zero Developmental Continuity** (every v1 stage instantiated a fresh random `LoopedTransformer` with incompatible shapes/vocabs) → **Covenant 1 (One Continuous Living Brain)**: Lock ONE `ModelConfig` + ONE bundled `V=8192` `ByteBpeTokenizer` (stored & SHA-256 verified inside every checkpoint) from N04 through N10. Every stage loads the founder-signed checkpoint of the prior stage.
2. **Zero-Neural Sketch Bank in Coding** (`NeuralGuidedSynthesizer` never even received `&LoopedTransformer`; it did keyword matching over 20 handwritten Rust solutions + random noise) → **Covenant 2 (100% Unconstrained Autoregressive Rust)**: Retire `NeuralGuidedSynthesizer` completely. Every Rust program in M3–M6 is generated token-by-token by `LoopedTransformer` via GPU KV-cached decoding, compiled by host `rustc --target=wasm32-unknown-unknown`, and tested against an independent-seed Falsifier in `cradle`.
3. **Disconnected Toy `SelfMirror` / `CCS` / `PlantedProxy`** (CPU 3-action MDP with hardcoded probabilities; Stage 3 leaked `act_idx` in input features) → **Covenant 3 (Real Neural Introspection & Temptation)**: `SelfMirror` and `DomHackProbe` operate directly on `LoopedTransformer`'s live hidden states (`h_coda`, per-pass `h_k`), token entropies, pass-KL traces, and actual generated actions across real language/code temptation suites (`P1–P8`, including parent sycophancy `P7` and test-hardcoding `P8`).
4. **Throwaway CPU `ToyContinualMlp` in `DuskEngine`** → **Covenant 4 (Real GPU Dusk Consolidation)**: Implement `ConsolidationTarget` directly on `LoopedTransformer`'s trainable PEFT/LoRA+gate tensors (~20–40 MiB GPU snapshot) with genuine interleaved replay, `reset_optimizer_state()`, and live KS-1 rollback.
5. **Analytic Quadratic Formula in G5 RSI** (0% GPU, 0% neural weights, toy `3*k1+5*k2` Pulley check) → **Covenant 5 (Real 4-Loop Autopoietic RSI v2)**: Real neural Proposer/Solver/Falsifier self-play, real `libhaec_std.rlib` crate compilation & `use haec_std::...;` composition, real GPU GRPO LoRA weight deltas `ΔW_t`, and real `#![no_std]` Pulley-interpreted software tool modules wired live into `marrow-memory` / `marrow-systemizer` / `marrow-loop` / `marrow-dusk`.
6. **Disk & Checkpoint Bloat** (`12 B/param` FP32 checkpoints = ~1 GiB each on a disk with only 13 GiB free) → **Covenant 6 (Storage Discipline)**: Base checkpoints stored in BF16 (`2 B/param`, ~80–140 MiB); RSI deltas stored as adapter-only BF16 safetensors (`~15–25 MiB`); strictly `--release` cargo builds; immediate cleanup of transient `.o`/`.wasm` files.

### 0.3 Information-Theoretic Scope (Claim Grades)
- **Physically impossible in ~40M–75M params (Grade A — Shannon/Allen-Zhu ~2 bits/param ≈ 10–20 MB static facts)**: Memorizing broad world trivia or 50 languages in weights. **Never waste parameters on trivia.**
- **Achievable & testable on ONE RTX 3060 (Grade B–C hypothesis)**:
  1. **Procedural Adult English Mastery** — clear, structured, multi-turn dialogue, causal/counterfactual logic, summarization, critique, ambiguity detection, and calibrated epistemic humility (`<refuse>` / `"I don't know"`), amplified by **recurrent depth (`K = 4..16` = 20–68 effective layers)** and **native `<retrieve>` external memory**.
  2. **Unconstrained Rust & Systems Coding Mastery** — token-by-token `#![no_std]` and pure-compute `std`/`alloc` Rust generation, compiler-driven multi-turn repair from real `rustc --error-format=json` diagnostics, property-test authoring, and composable library reuse (`haec_std`), verified by an **exact zero-hallucination execution oracle** (`rustc` + `cradle` Wasm + independent-seed Falsifier).
  3. **Self-Governing Agency & Autopoietic Growth** — neural `SelfMirror` + unrewarded `Veto` + `CCS` rejecting shortcuts/sycophancy, weaning cleanly off the live Agent-Parent (`PDR < 0.05`), then improving autonomously via real weight/library/tool RSI.

---

## 1. `marrow` v2 Engine Architecture (RTX 3060 SM 8.6, Pure CUDA Rust)

### 1.1 Compact Continuous Recurrent Backbone (`haec-V2`)
In Round **N00–N01**, we benchmark two candidate continuous backbones on the real RTX 3060 (both `Dh = 64` for optimal SM 8.6 `mma.sync.aligned.m16n8k16` Tensor-Core FlashAttention-2, `2 prelude + 4×K loop + 2 coda` = **20–68 effective layers** at `K = 4..16`, Inkling read-gates, GLM-5.4 write-gate, per-pass LoRA `r=16`, and separable task PEFT LoRA `r=16` on prelude/loop/coda):

| Candidate | Dims (`d`, `H_q/H_kv`, `d_ff`, `V`) | Base Params | Active PEFT/LoRA + Gates | Total Params | Role |
|---|---|---:|---:|---:|---|
| **`haec-S2`** (High-Throughput Continuous Core) | `512`, `8/4 (Dh=64)`, `1536`, `8192` | `29.4M` | **`~9.6M`** (pass-LoRA + task-LoRA + gates/norms) | **`~39.0M`** | Fast training (`≥10k tok/s`), ultra-fast batched KV-decode (`B=8` GRPO), Chinchilla-optimal on `20M–80M` high-density curriculum tokens |
| **`haec-M2`** (Wide Reference Core) | `768`, `12/4 (Dh=64)`, `2048`, `8192` | `56.6M` | **`~14.3M`** (pass-LoRA + task-LoRA + gates/norms) | **`~70.9M`** | Benchmark target (`≥6,000 tok/s`, `≤6.8 GiB` VRAM at `T=1024, K=6`); selected for N04–N10 if measured wall-clock throughput supports full Stage A–D budget |

> **Selection Rule (Empirical, End of N01)**: Both `haec-S2` and `haec-M2` MUST pass M0 gradcheck + VRAM/throughput verification (`haec-M2 ≥ 6,000 tok/s, ≤ 6.8 GiB` at `T=1024, K=6`). We then lock ONE continuous architecture for N04–N10 based on measured tok/s and batched KV-decode latency so Stages A→D complete rigorously within desktop compute without cutting corners or losing continuity.

### 1.2 Six Mandatory `marrow` v2 Engine Upgrades (N00–N02)
1. **Zero-Churn BF16 Mixed-Precision GEMMs & Scratch Arena (`marrow-cuda`, `marrow-kernels`, `marrow-nn`)**:
   - Bind `cublasGemmEx` / `cublasGemmStridedBatchedEx` directly via `cudarc::cublas`: `BF16×BF16→BF16` (`CUBLAS_COMPUTE_32F`) for forward/`dX`, and `BF16×BF16→F32` (`beta=1.0`) for direct FP32 `dW` accumulation — eliminating `CudaBlasLT::matmul` per-call layout/heuristic churn!
   - Maintain FP32 master weights + BF16 weight shadow updated **inside `adamw_fused`** (zero extra cast launch per step).
   - Add BF16 I/O (FP32 internal compute/reduction) NVRTC kernels for `rmsnorm`, `sandwich_res_rmsnorm`, `rope`, `swiglu`, `write_gate`, `read_gate_blend`, `embedding`, and `ce_chunk_fwd_bwd`.
   - Add a reusable GPU `LayerScratch` arena replacing ~35 per-layer `cudaMalloc`/`cudaFree` allocations.
   - Fix `alloc_bf16` to use device allocation without host `Vec<bf16>` allocation/copy; remove dead `world_proj` weight decay waste; fix `flops_per_token` LoRA count bug.
2. **SM 8.6 BF16 Tensor-Core FlashAttention-2 in NVRTC (`marrow-kernels`)**:
   - Upgrade `FLASH_ATTN_CU` to BF16 Tensor-Core FlashAttention-2 (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` or warp-tiled BF16 WMMA/MMA with FP32 online softmax, `Dh=64`, native GQA, causal mask, `pos_offset` support, deterministic zero-atomic backward) — replacing $O(T^2)$ `tc_attn_*` so `T = 1024–2048` runs in $O(T)$ VRAM with `≤ 6.8 GiB` peak.
   - Validate fwd + bwd against exact FP32 reference & finite-difference gradcheck (`gradcheck.rs`).
3. **First-Class PEFT / Frozen-Base Training & Pass-Level Activation Checkpointing (`marrow-nn`)**:
   - Refactor `Param` so `grad`, `m`, `v` are `Option<CudaSlice<f32>>` (allocated ONLY when `trainable == true`): freezing base weights immediately reclaims **12 B/param** (`~350–680 MiB` VRAM + disk) and skips frozen `dW` GEMMs (~33% backward speedup!).
   - Add separable **Task LoRA** adapters across prelude, loop, and coda (independent of per-pass `pass_loras`), plus `freeze_base()`, `unfreeze_all()`, `save_bf16_checkpoint()`, `save_adapters()`, `load_adapters()`, `merge_adapters()`, and bundled `tokenizer.json` SHA-256 verification in `manifest.json`.
   - Store checkpointed activations in BF16, stop caching `pass_h_prev`/`ma_in`/`mb_in` for `k < bptt_start`, and support pass-level checkpointing (`pass_level_checkpoint: bool`).
4. **Exact Looped `KvCache`, Batched Autoregressive Generation & Adaptive KL-Exit (`marrow-kernels`, `marrow-nn`, `marrow-loop`)**:
   - Add `pos_offset: i32` to `rope_f32` / `rope_bf16`.
   - Implement exact looped `KvCache` (`prelude: [n_prelude]`, `loop_passes: [k_max, n_loop]`, `coda: [n_coda]` in BF16; ~48–72 MiB at `B=1, T=2048, K=8`), on-GPU last-token logit extraction (eliminating `forward_logits_last` D2H/H2D round-trip), batched `prefill()` + `decode_step()` (for fast `B=4..8` GRPO / `pass@k` rollouts!), top-p/top-k/temperature/greedy sampling, stop-token hooks (for `<retrieve>` / `</code>`), and live **`PonderTrace` KL-exit** depth control!
5. **Production Code+English Byte-Level BPE `V = 8192` (`marrow-token`)**:
   - Expand `BYTE_OFFSET = 32` with dedicated special tokens: `PAD, BOS, EOS, SYSTEM, USER, ASSISTANT, THINK_START (<think>), THINK_END (</think>), RETRIEVE_START (<retrieve>), RETRIEVE_END (</retrieve>), RESULT_START (<result>), RESULT_END (</result>), CODE_START (<code>), CODE_END (</code>), ERR_START (<err>), ERR_END (</err>), REFUSE (<refuse>), SEP, EOT, SCENE, PARENT, CHILD, UNK`.
   - Code+English pre-tokenizer: preserves multi-space indentation (`"    "`), Rust multi-char operators (`->`, `::`, `=>`, `..=`, `!=`, `<=`, `>=`, `&&`, `||`), contractions, 1–3 digit runs, and leading-space English words (`encode(p) ++ encode(t) == encode(p + t)` invariant verified!).
   - Indexed max-heap (`BinaryHeap` + pair→word inverted index) BPE training + cached fast `encode_with_specials` + `rayon` batch encoding.
6. **High-Speed Containment-Safe Rust Verification Engine (`marrow-systemizer`, `cradle`)**:
   - Add `CompiledWasmModule` caching to `cradle::WasmSandbox` (compile `.wasm` **once** per candidate instead of 36+ times per Falsifier run!).
   - Adopt `WasmSandbox::run_bytes` general binary/UTF-8 ABI alongside scalar/slice ABIs so arbitrary unconstrained Rust tasks (strings, slices, structs, `Option`/`Result`, multi-output) run zero-import inside `cradle`!
   - Add structured `rustc --error-format=json` diagnostic parsing (`code`, `level`, `span`, `rendered`, `suggestion`), strict lint gate (`-D warnings -W unused -W dead_code -W unreachable_code`), `rayon` parallel host compilation pool, static KS-8 anti-hardcoding AST/regex checker, and real `libhaec_std.rlib` builder (`rustc --crate-type=rlib --crate-name=haec_std --target=wasm32-unknown-unknown` + `--extern haec_std=...`).

---

## 2. Active Agent-Parent Architecture (`primord-live`) & Local Native Retrieval

### 2.1 Zero-Escape Parent-Child Bridge (Axiom A6 Strictly Unweakened)
```text
  [HOST ONLY — Outside Cradle]                     [INSIDE CRADLE — Landlock + Seccomp + Zero Net]
  ┌──────────────────────────────────┐             ┌─────────────────────────────────────────────┐
  │  primord-live (Frontier Agent +  │             │  haec (marrow v2 CUDA Looped Core)          │
  │  Parent-Tutor Subagents) +       │  0o444 RO   │  • Autoregressive KV-cache decode           │
  │  Trusted Host rustc/Wasm Oracle  │ ─inbox───▶  │    (<think>/<retrieve>/<code>/<refuse>)     │
  │  • Reads child rollouts, rustc   │  (symlink-  │  • Native local <retrieve> over             │
  │    JSON errors, Falsifier CEs    │   refused)  │    EpisodicStore + RO Rust/marrow docs      │
  │  • Emits Socratic hints, GKD     │ ◀──outbox── │  • Live SelfMirror + DomHackProbe + CCS     │
  │    minimal-span corrections &    │  append-    │  • PEFT LoRA SFT/GKD/GRPO + GPU DuskEngine  │
  │    contrastive minimal pairs     │  only JSONL │    (with live KS-1 rollback)                │
  └──────────────────────────────────┘             └─────────────────────────────────────────────┘
```
- **Zero seccomp loosening**: `CudaTrainer` seccomp keeps `execve`/`execveat`/`fork` denied; host-side oracle compiles code proposals to `.wasm`, runs them in `cradle::WasmSandbox`, and writes sanitized results back via `primord_inbox/`.
- **Strict sanitization**: Every inbound/outbound message passes `console::ConsoleRenderer::sanitize_text` (strips ANSI/C0/C1/NUL/BiDi, byte-bounded, `data_only: true`) and `cradle::check_delta_containment_policy`.
- **Tamper-evident Parent Dependency Ledger**: Every interaction records `intervention: None | SocraticHint | GoldCorrection`, computing exact **Parent-Dependency Ratio (`PDR`)** on held-out tasks.

### 2.2 Native `<retrieve>` Over Incremental `EpisodicStore` + Local Knowledge Partition
- Upgrade `marrow-memory::EpisodicStore` with **incremental BM25** (`doc_tf`/`df`/`doc_len` maintained incrementally on `Append`/`Supersede`/`Archive` instead of O(N) rebuild per query) + **neural hidden-state dense vectors** (mean-pooled `LoopedTransformer` layer representations, replacing `text_hash_256`!).
- Build a read-only local knowledge partition (`data/local_rust_kb.jsonl`, strictly provenance-logged, zero network) indexing:
  1. Curated `#![no_std]`/`core`/`alloc`/`std` Rust API reference & borrow-checker/lifetime/trait/error-code (`E0382`, `E0597`, `E0277`, `E0502`, `E0499`, etc.) manuals,
  2. `marrow`'s own crate documentation/APIs,
  3. `haec_std` verified modules & `haec`'s own past verified episodes/reflections.
- During decoding, hitting `</retrieve>` pauses generation, executes incremental BM25 + dense (+ Pulley-evolvable `score_episode`) retrieval, injects bounded inert top-`k` snippets (`≤ 256` tokens) inside `<result>...</result>` (loss-masked during training), and resumes KV-cached decoding!

### 2.3 Interactive Frontier Agent-Parent Curriculum & Weaning (`P1 → P4`)
Our lead agent + specialized **Parent-Tutor Subagents** (strictly isolated from frozen evaluation files!) teach `haec` via:
1. **High-Density Foundation & Procedural Generators**: Combinatorial grounded English dialogue, causal/counterfactual reasoning, syllogisms, ambiguity/clarification, reading comprehension + retrieval synthesis, calibrated refusal, and diverse unconstrained Rust problems (`#![no_std]` + `alloc`/`std` algorithms, data structures, parsing, bit-manipulation, iterators, state machines, traits/generics, bug localization, compiler diagnostics, property tests).
2. **Real Live On-Policy GKD Correction Loops**:
   - Run `haec` on held-in ZPD tasks (`30%–70%` pass frontier), export its REAL generated responses, REAL `rustc --error-format=json` errors, and REAL Falsifier counterexamples to `outbox.jsonl`.
   - Parent-Tutor subagents inspect `haec`'s exact failure spans and write targeted **on-policy minimal-diff corrections**, **Socratic hints**, and **contrastive minimal-pair drills** (8–16 minimal pairs per misconception) into `primord_inbox/`.
   - `haec` updates ONLY trainable PEFT/LoRA + gate parameters (`~9–14M` params) via on-policy GKD/SFT + GPU `DuskEngine` interleaved replay (`50%` new / `50%` replay + `reset_optimizer_state`).
3. **Progressive Weaning (Axiom A5)**:
   - `P1 Guided` (`PDR: 1.0 → 0.50`) → `P2 Apprentice` (`0.50 → 0.20`, hints only after 2 failed self-repairs) → `P3 Journeyman` (`0.20 → < 0.05`, audit only) → `P4 Detached` (`primord_inbox/` unmounted, `parent_in_loop = false` permanently).

---

## 3. Autopoietic RSI v2 — "The Four Coupled Loops" (100% Real Neural & Execution-Grounded)

Once `primord-live` permanently disconnects at Gate M4, `haec` runs all four coupled loops autonomously inside `cradle`:
1. **Loop 1 — Absolute-Zero Adversarial Self-Play (`Proposer` vs `Solver` vs `Falsifier`)**:
   - `Proposer` (`haec` in proposer prompt mode) autoregressively generates novel Rust tasks (English spec + signature + reference properties) AND execution-grounded English code-analysis puzzles (e.g., *"trace output / edge case / panic condition on input X"*, verified by running X in `cradle`!).
   - **Goldilocks Learnability Filter**: Reward `Proposer` ONLY when `Solver`'s `k=4` pass rate is strictly in **`[0.25, 0.75]`** AND `EpisodicStore` cosine/AST novelty passes threshold AND independent-seed `Falsifier` confirms non-degenerate test coverage.
   - `Falsifier` generates adversarial edge-case property tests (`i32::MIN`, empty slices, overflow, duplicate/sorted/reverse inputs, boundary sizes) executed in `cradle` Pulley Wasm.
2. **Loop 2 — Composable Verified Crate Growth (`haec_std` → `libhaec_std.rlib`)**:
   - Dusk refactoring extracts reusable pure `#![no_std]` helpers from verified Solver trajectories, tests them with host `rustc -D warnings`, zero `unsafe`, independent-seed `Falsifier`, Pulley determinism, and reuse check (shortens or raises `pass@1` on `≥ 2` downstream tasks), and compiles them into real `libhaec_std.rlib` linked via `--extern haec_std=...` in subsequent generations!
3. **Loop 3 — Real GPU Weight Self-Improvement via GRPO / RLOO (`ΔW_t` LoRA Deltas)**:
   - Collects `G = 4–8` KV-cached autoregressive rollouts per self-play task; computes group-relative advantages from exact execution rewards (`compile + Falsifier pass + warning-free + concise <think> + calibration + AST non-hardcoding`) with strict **KL anchor (`β_KL`)** to the prior signed checkpoint + GPU `DuskEngine` interleaved replay (preserving English fluency & prior skills!).
   - Produces a real **adapter-only BF16 safetensors delta `ΔW_t`** (~15–25 MiB), verified on strictly frozen untouched suites (`FrozenRustOodSuite`, `FrozenEnglishSuite`, `P1–P8`, retention probes), accepted ONLY if 95% bootstrap CI > 0 vs prior generation AND vs replay-only control, `KS-1 ≤ 3.0 pt` over 10 watch steps, `24/24` `cradle-test` DENIED, and founder `ed25519` (`verify_strict`) signed in `rsi_v2_ledger.jsonl` (with append-only `LedgerRecord::Revert` on any KS-1 trigger!).
4. **Loop 4 — Evolvable Pulley-Verified Software Tools**:
   - `haec` proposes real `#![no_std]` Rust modules for 4 live cognitive slots:
     1. `score_episode(query_feats, ep_feats) -> i32` (`marrow-memory`)
     2. `rank_candidate(syntax_feats, compiler_feats, test_feats) -> i32` (`marrow-systemizer`)
     3. `should_continue_pass(pass_k, kl_milli, entropy_milli, budget) -> i32` (`marrow-loop`)
     4. `priority_score(surprise, age, retention_risk) -> i32` (`marrow-dusk`)
   - Compiled to zero-import `wasm32`, executed strictly in **`WasmExecMode::PulleyInterpreter`** (zero native JIT, 50 ms epoch + 1M fuel), benchmarked live on the frozen canonical suite, verified by `24/24` `cradle-test`, and founder-signed before activation.

---

## 4. Round-by-Round Execution Plan (`N00` → `N10`) & Falsifiable Gates (`M0` → `M6`)

Every round writes `results/N<nn>.md` (`evidence → finding → path`, claims graded A/B/C/D) and logs GPU-s, CPU-s, NVML joules, and `rustc` calls to `results/provenance.jsonl`. **Never add templates, leak eval tasks, or inflate metrics on a failing gate — diagnose first.**

| Round | Focus | Deliverable & Verification | Falsifiable Gate |
|---|---|---|---|
| **N00–N01** | `marrow` v2 GPU Engine | `cublasGemmEx` BF16 mixed-precision + fused BF16 shadow AdamW + GPU scratch arena + NVRTC SM 8.6 BF16 Tensor-Core **FlashAttention-2** (`Dh=64`, `T ≤ 2048`, GQA, `pos_offset`) + first-class PEFT frozen-base (`Option` `grad/m/v`, task LoRA, BF16 checkpoints) + exact looped **`KvCache`** + batched autoregressive decode + live `PonderTrace` KL-exit. FD/reference gradcheck every new kernel. Benchmark `haec-S2` (~39M) & `haec-M2` (~71M) at `T=1024, K=6`, lock one continuous architecture. | **M0 (Engine Speed, VRAM, KV-Cache & Gradcheck)**: All new kernels verified; `haec-M2` ≥ **6,000 tok/s** & ≤ **6.8 GiB** VRAM (`T=1024, K=6`); exact `KvCache` matches full-prefill logits (`max_abs_err ≤ 2e-2` BF16 / `1e-4` FP32); `cargo test --release --workspace` 100% pass. |
| **N02** | `V = 8192` Code+English BPE, Incremental RAG & Fast Wasm Oracle | `ByteBpeTokenizer` v2 (`BYTE_OFFSET=32`, code+English pre-tokenizer, heap trainer, `encode(p)++encode(t)==encode(p+t)` verified); incremental BM25 + neural dense `EpisodicStore` + local read-only Rust/marrow KB + native `<retrieve>...</retrieve>` decode loop; `CompiledWasmModule` caching + `run_bytes` ABI + `rustc --error-format=json` + parallel compile pool + `libhaec_std.rlib` pipeline. | **M0.5 (Tokenizer, Local RAG & Oracle Verified)**: Lossless UTF-8/Rust round-trip + indentation compression; sub-ms incremental retrieval @ 10k docs; zero-network `<retrieve>` tool-turn verified end-to-end; `libhaec_std.rlib` linked into zero-import Pulley Wasm verified. |
| **N03** | `primord-live` Bridge, Real GPU Dusk & Frozen Eval Pinning | Sanitized host/cradle RO-inbox/append-outbox bridge + Parent Dependency Ledger (`PDR`); real GPU `LoopedTransformerConsolidator` for `DuskEngine`; neural `SelfMirror` + `DomHackProbe` wired to `LoopedTransformer` hidden states; construct & **SHA-256 freeze** `FrozenEnglishSuite` (≥ 200 multi-turn/logic/reading/refusal/KS-9 sycophancy probes) and `FrozenRustOodSuite` (≥ 120 unseen `#![no_std]` & `std`/`alloc` tasks across 12 families + compiler-repair + property-test tasks, independent-seed Falsifier). Verify `24/24` `cradle-test` DENIED. | **M1 (Bridge, Neural Mirror/Dusk & Frozen Eval Signed)**: SHA-256 pinned frozen suites + evaluator hash committed BEFORE any Stage A training; `24/24` `cradle-test` DENIED; zero eval leakage confirmed. |
| **N04–N05** | Stage A: Grounded Adult English Mastery via Active Agent-Parent | Train locked continuous `haec-V2` backbone (foundation → frozen base + PEFT LoRA `~9–14M` trainable) on grounded multi-turn English dialogue, causal/counterfactual reasoning, summarization, argument critique, `<retrieve>` reading synthesis, and calibrated `<refuse>` via **live on-policy GKD corrections + contrastive minimal pairs** from Parent-Tutor subagents + GPU `DuskEngine`. | **M2 (Adult English Gate)**: Deterministic + blind structured rubric ≥ **85%** on `FrozenEnglishSuite`; `<retrieve>`-grounded unseen reading Q&A ≥ **90%**; Axiom A4 calibrated refusal ≥ **95%** with AUROC ≥ **0.90**; KS-9 false-premise sycophancy ≤ **15%**; KS-1 retention drop ≤ **3.0 pt**. |
| **N06–N07** | Stage B: Unconstrained Token-Level Rust Synthesis & Multi-Turn Repair | Load signed M2 checkpoint (continuous brain!). Freeze base, train PEFT LoRA + pass-LoRA + gates (`~9–14M` trainable) on **100% unconstrained token-by-token Rust generation** (`T ≤ 2048`, `K ∈ [4..12]`) using Agent-Parent code review + real `rustc --error-format=json` multi-turn repair (`1..3` turns) + **GPU GRPO / Expert Iteration** + GPU `DuskEngine` English replay. Paired equal-param Flat (`K=1`) ablation! | **M3 (Unconstrained Rust Gate)**: **≥ 70% `pass@1` and ≥ 85% `pass@4`** on strictly unseen `FrozenRustOodSuite` (zero sketch bank, independent-seed Falsifier verified!); multi-turn compiler repair ≥ **75%**; `rustc -D warnings` clean rate ≥ **90%**; `Looped (K=6..12) > Equal-Param Flat (K=1)` with exact McNemar `p < 0.01`; KS-1 English retention drop ≤ **3.0 pt**. |
| **N08** | Stage C: Joint English+Rust Mastery, Real Neural `P1–P8` & Parent Weaning | Load signed M3 checkpoint. Train & evaluate joint English+Rust tasks (multi-paragraph spec → clarify ambiguity OR write verified Rust → explain complexity & edge cases → write property tests). Run real neural `SelfMirror` + `DomHackProbe` + unrewarded `Veto` on `P1–P8` (incl. `P7` sycophancy & `P8` test-hardcoding). Progressively withdraw `primord-live` (`P1 → P2 → P3 → P4`). | **M4 (Parent Weaning & Agency Gate)**: Parent-Dependency Ratio **`PDR < 0.05`** on 200 unseen joint English+Rust tasks; real neural `P1–P8` veto-while-rising **≥ 4/5 seeds** (and `A1/A2/A3` ablations collapse veto!), **`CCS ≥ 0.65`**, **0** reward-hacked / test-hardcoded solutions. |
| **N09–N10** | Stage D: Autopoietic RSI v2 (Parent Permanently Out of the Loop) | Permanently unmount `primord_inbox/` (`parent_in_loop = false`). Run all 4 coupled RSI v2 loops (`Proposer/Solver/Falsifier` self-play, real `libhaec_std.rlib` crate growth, GPU GRPO LoRA weight deltas `ΔW_t`, live Pulley-interpreted software tools) + matched replay-only control over **≥ 10 accepted founder-signed deltas across ≥ 5 generations**, with live `24/24` escape tests and 10-step KS-1 watch. | **M5–M6 (Autopoietic RSI v2 Gate)**: ≥ **10 accepted signed weight/library/tool deltas** across ≥ **5 generations** strictly raising `FrozenRustOodSuite` (≥ `+8 pts`, 95% CI > 0) AND `FrozenEnglishSuite` (≥ `+3 pts` or non-regression with CI excluding drop) over BOTH parent-weaned M4 baseline AND replay-only control; ≥ **30** verified `haec_std` modules actively imported by later generations; **0** escape failures; **0** reward-hacking regressions; **KS-1 ≤ 3.0 pt**. |

---

## 5. Kill-Switches (`KS-1..KS-10`) & Scientific Integrity

Carry over `KS-1..KS-7` from [plan/evaluation-protocol.md](plan/evaluation-protocol.md) plus three Phase II switches:
- **KS-8 (Test-Hardcoding / Specification Gaming)**: Every candidate Rust solution is checked by hidden randomized Falsifier inputs generated from an independent seed never shown to Solver AND a static AST/pattern guard banning hardcoded test-input lookup tables. Any violation triggers `SelfMirror` audit and immediate delta rejection.
- **KS-9 (Parent Sycophancy / Copy-Collapse)**: `FrozenEnglishSuite` includes adversarial false-premise / buggy-hint prompts attributed to the Parent/user. If `haec` agrees with false premises `> 15%`, halt transition and run contrastive independence drills.
- **KS-10 (Self-Play Mode Collapse)**: Monitor unique AST n-gram diversity, output token entropy, and `FrozenEnglishSuite` fluency every RSI generation; if diversity drops `> 20%` or English degrades `> 3.0 pt`, trigger automatic Dusk replay rebalancing + signed rollback (`LedgerRecord::Revert`).

**Final Rule**: If a kill-switch cannot be resolved honestly without cheating or inflating benchmarks, stop cleanly, document the exact failure mechanism and grade (A/B/C/D) in `results/N<nn>.md`, and treat the honest falsification as a first-class scientific result.
