# marrow — Full-CUDA-Rust implementation plan (RTX 3060 12 GB, NixOS)

> v1 · 2026-12-01 · Budgets from `research/tracks/track-g-cuda-rust-feasibility/tools/budget-output.txt` (computed on this host). Marks: (V) verified on this machine, (E) extrapolated, (TBI) to be confirmed by the implementer against current docs.

## 1. Target machine (V)
- NVIDIA GeForce RTX 3060, 12,288 MiB, SM 8.6 (28 SMs, 3,584 cores, ≈360 GB/s), driver 620.73.04, CUDA UMD 13.5; `libcuda.so.1` and `libnvidia-ptxjitcompiler.so` in `/run/opengl-driver/lib/`; **no `nvcc`, no `libnvrtc` on the host** → NVRTC must come from nixpkgs `cudaPackages`.
- Usable VRAM = 10,057 − 600 reserve = **9,457 MiB** (Hyprland desktop ≈1.8 GB; consider a dedicated TTY/`hyprctl` off during long runs to recover it).
- 16 CPU threads, 31 GB RAM, 208 GB free NVMe, NixOS 27.05, rustc 1.99.1, cargo 1.99.0.

## 2. Stack decision (verified by Track G on this host — see `research/tracks/track-g-cuda-rust-feasibility/OUTPUT.md`)
| Concern | Choice | Why |
|---|---|---|
| CUDA bindings | **`cudarc` 0.19.10** (`chelsea0x3b/cudarc`, MIT/Apache-2.0) — default `fallback-dynamic-loading`: nothing must exist at build time; it `dlopen`s the driver libs and JIT-compiles CUDA-C strings via NVRTC (`compile_ptx_with_opts`, `arch = "compute_86"`); `CudaContext::alloc_pinned()` for pinned host memory; wraps cuBLAS/cuBLASLt/cuDNN | Pure Rust, **no nvcc needed**, no Python (V) |
| Matmul | **cuBLASLt** via cudarc | Measured parity with native cuBLAS (3.509 vs 3.508 ms, candle #3052); CubeCL ≈ 60–68 % of cuBLAS (V) |
| Element-wise / fused kernels | **Inline CUDA-C compiled by NVRTC** at run time, cubin/PTX cached by content hash | RMSNorm, RoPE, SwiGLU, residual+write-gate, read-gate blend, chunked CE, AdamW — fused to avoid memory traffic |
| Attention | **cuDNN** (9.28 is already in the nix store) or a custom flash-style tiled kernel for T ≤ 1,024 | naive attention costs +133–267 % VRAM (budget table) |
| Data pipeline | `tokenizers` (HF Rust) or `tiktoken-rs`; `memmap2` + `rayon`; `serde`/`rmp` episodes; pinned H2D via cudarc | Zero Python |
| Checkpoints | `safetensors` + SHA-256 (`sha2`) + ed25519 (`ed25519-dalek`) | Bit-exact reload (adam's discipline) |
| Determinism | `CUBLAS_WORKSPACE_CONFIG=:4096:8`, fixed seeds, deterministic kernels, LTO fat | Replayability for audit |
| Sandboxed code | `wasmtime` (pinned; cranelift only; no WASI; fuel+epoch+wall) | Track F |
| Nix | `flake.nix` with `cudaPackages_13_5` (V attrs: `cuda_nvrtc`, `cuda_cudart`, `cuda_crt`, `libcublas`, `cudnn`, `cutlass` 4.8.1, `cccl`, `nvtx`; `allowUnfree` already set), `CUDARC_CUDA_VERSION=13040`; `cargo deny`/`cargo audit` in checks | Reproducible build on this host |

**What is already on this machine (V):** driver 620.73.04 ships `libcuda.so.1`, `libnvidia-ptxjitcompiler.so`, `libnvidia-ptxvm.so` but **no `libnvrtc.so`**; the nix store already holds `cuda_nvrtc-13.5.37-lib` (`libnvrtc.so.13`), `libcublas-13.10.1.6-lib` (`libcublasLt.so.13`), `cudnn-9.28.1.4-lib`; only `cuda_nvcc` (13.5.37, in nixpkgs) is absent — and we do not need it. **Peak on this 3060 (V):** 12.74 TFLOPS fp32; 51.2 TFLOPS fp16-tensor dense (≈25.5 bf16 with fp32 accumulate); 360 GB/s; 10,057 MiB free.

**2026 landscape (V, for the record):** NVIDIA's official `cuda-rust` (`cuda-oxide` pins stable Rust 1.99.1 — exactly this rustc; `cutile-rs` JITs Rust → Tile IR → cubin); `cubecl` now compiles via LLVM → PTX; `rust-cuda` needs nightly-2026-04-02; `candle` now requires nvcc (`cudaforge`). **Decision: cudarc + cuBLASLt + cuDNN + NVRTC kernels; `burn` as fallback backend; `cuda-oxide`/`cutile` as a later optimisation if it matures on stable.**

**Alternatives rejected:** `burn`/`cubecl` and `candle` (good, but we need custom loop gating + two heads + custom memory; cudarc keeps us one thin layer above the driver; cubecl 60–68 % of cuBLAS); pure `wgpu` (despair's path; not CUDA); C++/CUDA (FACE/adam: ~7–10 % MFU observed, larger TCB). **Performance claim (E):** cuBLASLt + fused kernels → 30–35 % MFU realistic → **3× the throughput of the founder's prior C++/CUDA runs** (adam's 5,037 steps/s ≈ 9 % MFU if 1 token/step).

## 3. Workspace layout (Rust)
```
marrow/
  Cargo.toml                 # workspace, [workspace.dependencies] pinned
  flake.nix / flake.lock     # cudaPackages, rust-overlay, deny
  deny.toml                  # cargo-deny policy (advisories, licenses, sources)
  crates/
    marrow-cuda/             # cudarc wrappers: context, streams, pinned mem, cuBLASLt handles, NVRTC module cache, deterministic config
    marrow-kernels/          # inline CUDA-C kernels + their launchers (rmsnorm, rope, swiglu, gate_write, gate_read, attn_fwd/bwd, ce_chunked, adamw, kmeans_pp)
    marrow-nn/               # tensor (f32/bf16), Layer, LoopBlock{prelude, block, coda, lora_k}, heads, loss, optimiser, grad-check (finite differences across all sub-blocks)
    marrow-loop/             # the K-sampler (log-normal-Poisson), truncated BPTT, KL-exit ponder, 1/N residual scaling, sandwich norm
    marrow-token/            # byte-level BPE learned on allowed text; tokenizer serialisation
    nursery/                 # procedural world (deterministic, seeded), observation encoder (GPU), action enum, parent construction-grammar speaker, read-aloud sessions
    marrow-memory/           # episodic store (bitemporal jsonl+index), semantic organ registry, procedural skill store, readout fusion
    marrow-body/             # drives (6), sleep pressure, craving, CCS estimator, veto plumbing
    marrow-mirror/           # self-model heads and training loop (prediction-only)
    marrow-systemizer/       # DSL parser → Rust codegen → wasm build (host side) → wasmtime runner (no imports) → property tests
    marrow-dusk/             # replay, generative replay, distillation to organs, consolidation grad steps, retention gate
    marrow-train/            # the training drivers per stage (actor-critic on homeostatic returns, grounded LM loss, mirror loss), curriculum controller (Explorer/Falsifier self-duel)
    marrow-eval/             # canonical battery (frozen), grounded COGS/SCAN-style probes, rustc-verified skill tests, planted-proxy reward-farming test, escape tests runner
    marrow-rsi/              # adult loop: delta proposal intake, host-side compile, interpreter-mode test, battery, sign, apply/revert
    marrow-cli/              # `marrow smoke|train|eval|dusk|cradle-test|console`
    cradle/                  # Landlock launcher, seccomp allow-list, systemd unit generator, escape-test suite binary
    console/                 # the only renderer of the child's "screen" + transcript (separate process, outside L2)
```

## 4. Kernel list (first implementation pass)
| Kernel | Notes | FLOPs/bandwidth |
|---|---|---|
| `rmsnorm_sandwich_fwd/bwd` | pre- and post-block norms, fused residual add | bandwidth-bound |
| `rope_apply` | GQA-aware | bandwidth |
| `write_gate` | β = σ(W·RMSNorm(h)) per token; `h + β(h'−h)` | fused with residual |
| `read_gate_blend` | 4 blends (Q,K,V,FFN-in) of message m_k; gates init 0 | fused into QKV projection epilogue |
| `attn_flash_fwd/bwd` | tiled, head_dim 64, GQA, causal, T ≤ 1,024; one KV bank per layer reused across passes | compute-bound |
| `swiglu` | fused | bandwidth |
| `ce_chunked` | cross-entropy over V=8,192 in chunks to cap logits memory (budget: 48–50 MiB/sample head) | bandwidth |
| `adamw_fused` | decoupled weight decay, bf16 master optional | bandwidth |
| `lora_apply` | per-pass LoRA r=16 on QKV/O/FFN | small GEMMs via cuBLASLt |
| `kmeans_pp_assign` | organ clustering for semantic store (reference-free, à la adam) | on GPU, async |
| `topk_readout` | memory top-k fusion | tiny |

GEMMs (QKV, O, FFN up/down, LoRA, heads, world encoder) → cuBLASLt with fp32 accumulate; TF32 allowed; bf16 weights + fp32 master after S passes smoke.

## 5. VRAM budget (from Track G model; M = flagship 80M, d=768, 8 unique layers)
| Component | K=4, T=512 | K=8, T=512 (adult default) |
|---|---|---|
| weights+optimizer (16 B/param) | 1,248 MiB | 1,248 MiB |
| bf16 weights copy | 156 MiB | 156 MiB |
| activations/sample (flash, per-pass ckpt) | 35 MiB | ≈ 70 MiB (E) |
| logits/head per sample | 49 MiB | 49 MiB |
| **total per sample** | **84 MiB** | **≈ 120 MiB** |
| **B_max in 9,457 MiB** | **97** | **≈ 68** |
Training config: **B = 32–64 sequences × T = 512** (gradient accumulation to an effective 256–512 sequences). KV at inference (K=8, T=1,024, bf16, GQA 8 kv-heads): < 200 MiB. Scratch for memory/organs: 1 GiB reserved. **Headroom ≥ 2 GiB always** (adam's `VRAM_HARD_CAP` 10.5 GiB rule kept).

S (35M) fits B_max > 130 at K=8; L (150M) fits B_max ≈ 36 at K=8 — feasible but tight; only adopt L if M passes B1 with margin.

## 6. Throughput and wall-clock (Track G model, K=4 → halve for K=8)
| Model | A (optimistic cuBLAS MFU) | B (moderate) | C (pessimistic) | decode B=1 (K=4) |
|---|---|---|---|---|
| S 35M | 24.5k tok/s → 1B in 11 h | 10.5k → 26 h | 2.8k → 100 h | ~920 tok/s |
| **M 80M** | **11.3k → 25 h** | **4.8k → 58 h** | **1.3k → 216 h** | ~358 tok/s |
| L 150M | 6.7k → 42 h | 2.9k → 97 h | 0.8k → 364 h | ~192 tok/s |
At K=8 divide tok/s by ≈2 (E). **Project compute envelope:** the child needs ≈ 300–500 M *experience tokens* (BabyLM-scale 100 M words ≈ 130 M tokens, ×2–4 for grounded multi-pass episodes, ×1.5 for dusk replay) → at M, K̄=8, MFU-B: **≈ 35–60 GPU-hours of pure model compute**. The real cost is the **CPU side**: nursery stepping, rustc/wasm verification (adam: 1,278 CPU-s for 10,760 rustc calls ≈ 0.12 s/call), property-test generation. Plan for 16 threads: 12 nursery/verifier workers, 4 for data prep; the GPU should never starve.

## 7. Getting CUDA on NixOS (flake sketch; attribute names verified by `nix eval` on this host — Track G)
```nix
{
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-27.05";
  outputs = { self, nixpkgs }:
    let pkgs = nixpkgs.legacyPackages.x86_64-linux;
        cuda = pkgs.cudaPackages_13_5; # matches the driver's CUDA 13.5 UMD; allowUnfree already set on this host
    in {
      devShells.x86_64-linux.default = pkgs.mkShell {
        packages = [ pkgs.rustup pkgs.cargo-deny pkgs.cargo-audit ]
          ++ (with cuda; [ cuda_cudart cuda_nvrtc cuda_crt libcublas cudnn cccl nvtx ]);
        env = {
          CUDARC_CUDA_VERSION = "13040";
          LD_LIBRARY_PATH = "${cuda}/lib"; CUBLAS_WORKSPACE_CONFIG = ":4096:8";
        };
      };
    };
}
```
cudarc's dynamic loader finds `libcuda.so.1` from the driver and `libnvrtc.so.13` / `libcublasLt.so.13` / `libcudnn.so.9` from the shell. NVRTC compiles kernels at first run; the cubin/PTX is cached under `~/.cache/marrow/nvrtc/<sha256>` for reproducibility. `cuda_nvcc` is **not** in the shell (not needed); add it only if we adopt `rustc`'s `nvptx64-nvidia-cuda` target or a kernel that NVRTC cannot compile.

## 8. Build & verify sequence (the first two weeks)
1. `cargo new marrow` → workspace; flake; `deny.toml`. `nix develop` → `cargo build --release` with cudarc; run `marrow smoke`: device query, 4,096² GEMM via cuBLASLt, measure TFLOPS (expect 8–11 TFLOPS fp32/TF32 on the 3060 — record).
2. `marrow-kernels`: RMSNorm, RoPE, SwiGLU, attention fwd/bwd; **finite-difference gradient check on every kernel vs a CPU reference** (adam did 21 sub-blocks; we do all) — CI fails on rel. err > 1e-2.
3. `marrow-nn` S model (35M): forward/backward at B=32, T=512, K=4; measure tok/s and VRAM; compare to the table.
4. TinyStories-only sanity run (allowed corpus, *with* a trivial scene context): 1 h, bpc must beat unigram by ≥ 20 % (FACE's gate) — this proves the trainer, not the thesis.
5. Loop ablation harness: K ∈ {1,2,4,8,16}, chain vs message vs both; 32-operand addition (Saunshi 2025) — expect loops ≫ unlooped at equal params.
6. `cradle-test` green under the real systemd unit before any long run.

## 9. Performance engineering rules
- Every kernel has a bandwidth or compute roofline estimate and a measured %; anything under 40 % of roofline gets a ticket.
- No per-token allocations on the hot path; all buffers pre-allocated per (B,T,K_max); CUDA graphs for the fixed-shape training step (adam's 4 graphs → we need 1 per K).
- Streams: one compute stream, one H2D/D2H copy stream with pinned memory; nursery rollouts produced on CPU into a ring buffer (rayon), copied asynchronously.
- Log energy per step via NVML (adam's ledger) — the `energy` drive uses it.
- Determinism first, speed second: no atomics in reductions (use tree reductions), fixed seeds, `CUBLAS_WORKSPACE_CONFIG`.

## 10. Risks and fallbacks
| Risk | Fallback |
|---|---|
| cudarc API churn / bug | pin version; keep a thin `trait GpuBackend` so a `burn`/`candle` backend can replace it |
| No NVRTC in nixpkgs for the driver's CUDA 13.5 | use `cudaPackages_12_x` NVRTC (PTX forward-compatible) or `nvcc` to precompile cubins at build time (requires `cuda_nvcc` in the shell; SM 8.6 `-gencode`) |
| cuBLASLt shape gaps (small heads) | cublas (non-Lt) fallback; batched GEMM for LoRA |
| Attention kernel too slow at K=8 | cuDNN via cudarc; or cut T to 384 (adam's setting) |
| MFU stuck under 15 % | profile with Nsight (`cudaPackages.cuda_nsight` or `nsys`); accept the hit — compute is not the bottleneck (§6) |
| Cranelift/wasmtime advisory | bump pin within 24 h; interpreter-only mode meanwhile |
