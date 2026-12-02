# Track G — Full-CUDA-Rust deep-learning framework on this machine: feasibility, build recipe, VRAM & compute budgets

Date: 2026-12-01 · Machine: NixOS 27.05 (27.05.20261127.78cc855), kernel 6.18.65, nix 2.35.6, rustc 1.99.1 (LLVM 23.1.5), cargo 1.99.0, 16 threads, 31 GB RAM, 206 GB free.
Everything marked *(verified)* was checked on this box (read-only) or read from the cited page on 2026-12-01. Budget script: `tools/budget.py`, raw output: `tools/budget-output.txt`.

## 1. Executive summary

1. **It is feasible, and no `nvcc` is required for the core path.** `cudarc` 0.19.10 defaults to `fallback-dynamic-loading`: "will not require any libraries to be present at build time" ([cudarc README/Cargo.toml](https://github.com/chelsea0x3b/cudarc)). It `dlopen()`s `libcuda.so.1`, `libnvrtc.so.13`, `libcublas.so.13`/`libcublasLt.so.13` at run time and JIT-compiles CUDA-C strings with NVRTC.
2. **The driver alone is not enough.** `/run/opengl-driver/lib/` (nvidia-x11-620.73.04) ships `libcuda.so.1`, `libnvidia-ptxjitcompiler.so`, `libnvidia-nvvm.so(.4)` and `libnvidia-nvvm70.so`, but **no `libnvrtc.so`**, no cuBLAS, no cuDNN *(verified by `ls`)*. NVRTC must come from nixpkgs `cudaPackages.cuda_nvrtc`.
3. **The CUDA 13.5 runtime libs are already in this nix store**: `cuda13.5-cuda_nvrtc-13.5.37-lib` (`libnvrtc.so.13`), `cuda13.5-libcublas-13.10.1.6-lib` (`libcublasLt.so.13`), `cuda13.5-cudnn-9.28.1.4-lib`, `cuda_cudart`, `cuda_crt`, `cccl`, `libcurand`, `libcufft`, `libnvjitlink` *(verified)*. Only `cuda_nvcc` (13.5.37 in nixpkgs, not built locally) is missing — and it is only needed for candle / CUTLASS-style C++ kernels.
4. **Exact nixpkgs attribute names** (evaluated against the system's locked nixpkgs): `cudaPackages` (= 13.5: `cuda_nvrtc`, `cuda_nvcc`, `cuda_cudart`, `cuda_crt`, `libcublas`, `libcurand`, `cudnn`, `cudnn-frontend`, `libnvjitlink`, `libnvptxcompiler`, `libnvvm`, `cccl`, `nvtx`, `cutlass`, `cuda_tileiras`, `cuda_compat`, `nccl`, `cuda_cuobjdump`, `cuda_nvdisasm`, …) plus versioned sets `cudaPackages_12_0…12_9` and `cudaPackages_13_0…13_5` at top level *(verified with `nix eval`)*. `allowUnfree = true` is already set in `/etc/nixos/configuration.nix` *(verified)*.
5. **Performance reality**: cudarc's cuBLAS path is at parity with native C++ cuBLAS — 3.5092 ms vs 3.5075 ms for a bf16 16384×4096×4096 GEMM on a 4090D (candle issue [#3052](https://github.com/huggingface/candle/issues/3052), Nov 2025). CubeCL's tensor-core matmul was 1.5–1.7× slower than cuBLAS on that shape (5.2–5.9 ms), though Tracel reports parity on an RTX 3070-Laptop and wins on an RTX 4080 for tuned shapes ([Tracel matmul blog](https://tracel.ai/blog/sota-multiplatform-matmul/)). Hand-written non-tensor-core kernels cannot compete with tensor cores ("quite futile" per Tracel).
6. **RTX 3060 12 GB peaks** *(verified: [Wikipedia RTX 30 series](https://en.wikipedia.org/wiki/GeForce_30_series), [Ampere tuning guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/))*: 3584 FP32 cores, 28 SMs (CC 8.6), 1777 MHz boost, **12.74 TFLOPS FP32**, **51.2 TFLOPS FP16 tensor dense (102.4 sparse)** → ≈25.5 TFLOPS for bf16/fp16 with fp32 accumulate (derived, 2:1 ratio), TF32 ≈ 12.7 dense; 360 GB/s, 12 GB, 170 W. nvidia-smi: 12,288 MiB total, **10,057 MiB free** with the desktop running *(verified)*.
7. **VRAM**: with mixed-precision AdamW (16 B/param) weights+state are tiny (300 MiB @20M, 544 MiB @40M, 1.2 GiB @80M, 2.2 GiB @150M). Activations dominate and scale with K (loop iterations). With flash-style attention + per-layer checkpointing, a 40M model at K=4, T=1024 fits **B≈101**; without checkpointing B≈21; with naive attention at T=1024 activations are 3.7× larger (flash attention is mandatory).
8. **Throughput**: at 30–35 % MFU a 40M looped model trains at ~10–25k tokens/s → **1B tokens in 11–27 GPU-hours**; the pessimistic hand-written-fp32 scenario still gives 2.8k tok/s (≈100 h/1B). The user's 38M run (17M steps in 3375 s = 5,037 steps/s) corresponds to 9 % MFU if one step = one token — consistent with the fp32/no-tensor-core scenario.
9. **The "1B-token cap" is too pessimistic by 1–2 orders of magnitude**: at cuBLAS-level throughput the 3060 can process 10–100B tokens per year at an 8 h/day duty cycle. The binding constraint is engineering time, not the GPU.
10. **Recommended stack**: `cudarc` (driver + nvrtc + cublas + cublaslt [+ cudnn]) + NVRTC-JIT'd CUDA-C kernels written as Rust strings + cuBLASLt for every GEMM (bf16 in / fp32 accumulate) + cuDNN fused attention or a hand-written flash kernel; `burn`/CubeCL (no nvcc either) as the fallback framework; candle only if `cuda_nvcc` is added to the devShell. NVIDIA's new official [`cuda-rust`](https://github.com/NVIDIA/cuda-rust) (cuda-oxide pins **stable Rust 1.99.1 = this machine's rustc**; cutile-rs) is worth watching but self-describes as an "early-stage research project".

## 2. Crate landscape (2025–2026 state of the art)

| Crate | Version (crates.io, 2026-12-01) | License | Needs nvcc? | Matmul path | Maturity | Source |
|---|---|---|---|---|---|---|
| **cudarc** (now `chelsea0x3b/cudarc`) | 0.19.10 (13.05M downloads, updated 2026-09-24) | MIT OR Apache-2.0 (Cargo.toml) | **No** — default `fallback-dynamic-loading`; `nvrtc`, `cublas`, `cublaslt`, `curand`, `driver`, `runtime` in default features; optional `cudnn` (= `cudnn-09021`), `nccl`, `cusparse`, `cusolver`, `cufft`, `cutensor`, `nvtx`, `cupti`; CUDA bindings `cuda-11040`…`cuda-13040` | cuBLAS / cuBLASLt via `cudarc::cublas{,lt}` safe wrappers | High; used by candle and CubeCL | [crates.io](https://crates.io/crates/cudarc), [Cargo.toml](https://github.com/chelsea0x3b/cudarc/blob/main/Cargo.toml) |
| **cust** | 0.3.2 (2022) | (Rust-GPU, MIT/Apache per repo) | No | none (driver API only) | Stale (predecessor of cudarc) | [crates.io](https://crates.io/crates/cust) |
| **rust-cuda** (`cuda_std`, `cuda_builder`, `rustc_codegen_nvvm`) | crates.io 0.2.2 / 0.3.0 / 0.3.0 (all 2022); repo tracks **nightly-2026-04-02** (rustc-dev, rust-src) | MIT OR Apache-2.0 | No nvcc; needs `libnvvm` + a pinned nightly with a custom codegen backend | none | Experimental: README says "still in early development. Expect bugs, safety issues" (rebooted 2025) | [GitHub](https://github.com/Rust-GPU/rust-cuda), [Aug-2025 update](https://rust-gpu.github.io/blog/2025/08/11/rust-cuda-update/) |
| **rustc `nvptx64-nvidia-cuda` target** | rustc 1.99.1 (LLVM 23.1.5) | — | No | none | Limited (no_std/core only); nixpkgs rustc has the NVPTX backend *(verified: `LLVMInitializeNVPTXTarget` in libLLVM.so.23.1)* but ships no `core` for it; the official 1.99.1 rustup dist lists `rust-std-nvptx64-nvidia-cuda` *(verified)* | local checks |
| **NVIDIA cuda-rust** (`cuda-oxide` SIMT, `cutile-rs`) | `cutile` 0.5.0 on crates.io (0.6.0 in repo); repo created 2026-04-22, 4,128 stars | Apache-2.0 | cutile: no nvcc but needs CUDA 13.5 toolkit `tileiras` (`CUDA_TOOLKIT_PATH`/`CUDA_HOME`); cuda-oxide: stable Rust 1.99.1 + rustc-dev/llvm-tools, CUDA 13.0+ | none (kernels) | Alpha: "early-stage research project. Expect bugs" | [GitHub](https://github.com/NVIDIA/cuda-rust) |
| **burn** / **cubecl** | burn 0.22.1 (0.23.0-pre.3), cubecl 0.11.4 (0.12.0-pre.3); 16.4k stars | Apache-2.0 | **No** — `cubecl-cuda` compiles CubeCL IR → PTX via `cubecl-llvm` (`LlvmTarget::Nvptx`) and loads through cudarc 0.19.6 (features `driver,nvrtc,nccl,fallback-dynamic-loading`) | Burn's CUDA backend: cuBLAS (≤4096³) / CUTLASS; CubeCL matmul engine with tensor-core algorithms; flash attention exposed in Burn (PR #4089, Dec 2025: "kernel selection is still very rudimentary") | Production-grade framework | [crates.io](https://crates.io/crates/burn), [compiler.rs](https://github.com/tracel-ai/cubecl/blob/main/crates/cubecl-cuda/src/compiler.rs), [PR 4089](https://github.com/tracel-ai/burn/pull/4089) |
| **candle-core** (HF) | 0.11.1 (12.9M downloads) | Apache-2.0 (kernels MIT OR Apache-2.0) | **Yes at build time**: `candle-kernels/build.rs` uses `cudaforge` `build_ptx()`/`build_lib()` which locate `nvcc` (`NVCC`, PATH, `CUDA_HOME/bin/nvcc`) and link `cudart` + `stdc++` | cudarc cuBLAS/cuBLASLt (`cudnn` feature = `cudarc/cudnn`) | Mature; flash-attn `.cu` no longer in kernel list; open issue #2725 asks why SDPA is unsupported on CUDA | [Cargo.toml](https://github.com/huggingface/candle/blob/main/candle-core/Cargo.toml), [build.rs](https://github.com/huggingface/candle/blob/main/candle-kernels/build.rs), [cudaforge](https://github.com/guoqingbao/cudaforge) |
| **ironaccelerator-cuda** | 3.1.0 (243 downloads, 2026-12-01) | n/v | No (libloading, CUDA 13.2) | self-described "faster, drop-in replacement for cudarc" | Brand new | [crates.io](https://crates.io/api/v1/crates/ironaccelerator-cuda) |
| **cudnn-sys** | 0.0.3 (2016) | n/v | — | — | Dead | [crates.io](https://crates.io/crates/cudnn-sys) |
| **cutlass** | nixpkgs `cudaPackages.cutlass` 4.8.1 (C++ headers) | BSD-3 (NVIDIA) | Yes (header templates compiled by nvcc) | GEMM/conv templates | Mature C++; no maintained Rust binding checked | nix eval |
| **gemm** / **matrixmultiply** | 0.19.0 / 0.3.11 | n/v | n/a (CPU) | CPU GEMM | Mature; fallback for tests only | crates.io |
| **wgpu** (not CUDA) | — | — | n/a | CubeCL-Vulkan: no tensor cores, line size 4 | Fallback for portability | Tracel blog |

Notes: cudarc moved from `coreylowman/cudarc` to `chelsea0x3b/cudarc` (the `RW-HPC/cudarc` URL in the brief returns 404 — the org is `Rust-GPU/rust-cuda`). `cudaPackages.cuda_cccl` → `cccl` and `cuda_nvtx` → `nvtx` are deprecated names in this nixpkgs *(verified warnings)*.

## 3. Recommended stack

- **Core**: `cudarc = { version = "0.19", features = ["cuda-13040", "f16", "cudnn"] }` (default features already give driver/nvrtc/cublas/cublaslt/runtime). `CUDARC_CUDA_VERSION=13040` is the newest binding set; it works against the 13.5 libs (ABI-stable within a major). Build.rs only runs `nvcc --version` if you enable `cuda-version-from-build-system` — don't.
- **GEMMs** (all linears, lm_head): cuBLASLt through `cudarc::cublaslt`, bf16 inputs / fp32 accumulate / fp32 output, bias epilogue. Use one handle+workspace per stream (determinism).
- **Attention**: cuDNN 9.28 fused flash attention via `cudarc::cudnn` (the lib is already in the store), or port Burn's CubeCL flash-attention kernel to CUDA-C and JIT it with NVRTC (`cudarc::nvrtc::safe::compile_ptx_with_opts`, `arch = "compute_86"`). Naive attention is not an option at T≥512 (3.7× activation memory).
- **Custom NVRTC kernels** (CUDA-C strings in `include_str!`d `.cu` files, compiled at startup and PTX-cached on disk): RMSNorm/LayerNorm fwd+bwd, RoPE, fused residual-add, GELU fwd+bwd, AdamW multi-tensor update, chunked cross-entropy (256-token chunks), bf16⇄fp32 casts, embedding scatter-add.
- **Autograd**: hand-written reverse-mode on a small tensor graph (the framework's own); or adopt **burn** if you want a ready trainer — it runs on this box without nvcc.
- **Watchlist**: `cuda-rust` cutile-rs (Rust → Tile IR → cubin via `tileiras`, stable Rust 1.89+) for tile kernels; `rust-cuda` only if you accept a pinned nightly.

## 4. Getting CUDA on NixOS (flake.nix sketch)

Verified facts used below: attrs/versions via `nix eval nixpkgs#cudaPackages.<attr>.version`; the driver is 620.73.04 with CUDA UMD 13.5 (≥ toolkit 13.5, so no forward-compat package needed); `allowUnfree` is required because NVIDIA packages are unfree and "cache.nixos.org does not normally provide pre-built store paths for them" ([NixOS wiki CUDA](https://wiki.nixos.org/wiki/CUDA), which also documents the `cache.nixos-cuda.org` and Flox binary caches). The nixpkgs manual exposes `config.cudaSupport`, `cudaCapabilities` (e.g. `["8.9"]`), `cudaForwardCompat`, `enableCudaDriverCompat` ([nixpkgs manual](https://nixos.org/manual/nixpkgs/unstable/#sec-cuda)).

```nix
# flake.nix — `nix develop` then `cargo build --release`
{
  description = "Pure-Rust CUDA DL framework (RTX 3060 sm_86, CUDA 13.5, driver 620.73.04)";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-27.05";   # pin; same rev as system: 27.05.20261127.78cc855

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; config.allowUnfree = true; };
      cp = pkgs.cudaPackages_13_5;                       # == pkgs.cudaPackages here (cudaMajorMinorVersion = "13.5")
      # Runtime .so dirs that cudarc dlopen()s (libnvrtc.so.13, libcublas.so.13, libcublasLt.so.13)
      cudarcRuntime = [ cp.cuda_nvrtc cp.libcublas cp.cuda_cudart cp.libcurand ];
    in {
      devShells.${system}.default = pkgs.mkShell {
        packages = [
          pkgs.rustc pkgs.cargo pkgs.rust-analyzer       # 1.99.1 / 1.99.0 from nixpkgs
          # Optional: only for candle-kernels / CUTLASS / cutile (nvcc 13.5.37 needs a host g++)
          cp.cuda_nvcc cp.cuda_crt cp.cuda_cudart cp.libnvjitlink cp.cutlass cp.cuda_tileiras
          cp.libcublas cp.libcurand cp.cudnn cp.cccl      # cccl replaces deprecated cuda_cccl
          pkgs.stdenv.cc pkgs.llvmPackages.clang          # g++ for nvcc; clang headers for bindgen/cuda-oxide
        ];
        env = {
          CUDA_PATH = "${cp.cuda_nvcc}";                 # cudaforge/cutile look here
          CUDARC_CUDA_VERSION = "13040";                  # or features = ["cuda-13040"]
          LD_LIBRARY_PATH = pkgs.lib.strings.makeLibraryPath cudarcRuntime;  # cudarc dynamic loading
          CUBLAS_WORKSPACE_CONFIG = ":4096:8";           # deterministic cuBLAS across streams (+~24 MiB)
          TOKENIZERS_PARALLELISM = "false";
        };
        shellHook = ''
          nvcc --version | tail -1
          nvidia-smi --query-gpu=name,compute_cap,memory.free,driver_version --format=csv
          cargo build --release && ./target/release/smoke  # allocate, cuBLASLt GEMM, NVRTC kernel launch
        '';
      };
    };
}
```

Hermetic build (later): `nix flake lock` + `cargo build --locked` + `pkgs.rustPlatform.importCargoLock` (or crane) and a `nixpkgs.config.cudaCapabilities = [ "8.6" ]` for anything built with nvcc. Check: `nix develop -c bash -c 'nvcc --version && echo $LD_LIBRARY_PATH'`.

## 5. VRAM budget (formulas + table)

Model family (one shared block of `L_u` unique pre-LN layers applied `K` times, tied embeddings `V=32768`, head_dim 64, FFN 4d): unique params `N = 12·d²·L_u + V·d`.

| label | d | L_u | unique N | weights+opt (16 B/param) | bf16 weights | fp32 weights | KV/token, K=4 (bf16) | latent 4096×d fp32 |
|---|---|---|---|---|---|---|---|---|
| 20M | 384 | 4 | 19.7M | 300 MiB | 38 MiB | 75 MiB | 24 KiB (24 MiB @T=1024) | 6 MiB |
| 40M | 512 | 6 | 35.7M | 544 MiB | 68 MiB | 136 MiB | 48 KiB (48 MiB) | 8 MiB |
| 80M | 768 | 8 | 81.8M | 1,248 MiB | 156 MiB | 312 MiB | 96 KiB (96 MiB) | 12 MiB |
| 150M | 1024 | 9 | 146.8M | 2,240 MiB | 280 MiB | 560 MiB | 144 KiB (144 MiB) | 16 MiB |

Formulas: AdamW mixed precision = bf16 weights 2N + fp32 master 4N + m 4N + v 4N + bf16 grads 2N = **16 B/param** (pure fp32 is also 16 B/param). Activations per token per layer (bf16 stored, flash attention): LN1-out 2d + Q,K,V 6d + attn-out 2d + LN2-in 2d + LN2-out 2d + GELU-in 8d + GELU-out 8d = **30·d bytes**; × `K·L_u`. Naive attention adds `5·(d/64)·T` bytes per token per layer (scores, softmax, dropout mask) — the standard 34sbh+5as²b style accounting of [Korthikanti et al. 2022](https://arxiv.org/abs/2205.05198). Per-layer checkpointing stores only each layer input (`2d`) plus one transient layer (30d). Head: `T·2d` + chunked CE `6·V·256` (bf16 logits + fp32 softmax + bf16 grad) ≈ 48 MiB per sample; **non-chunked** CE would cost `6·V·T` = 192 MiB per 1024-token sample. Usable VRAM = 10,057 − 600 (context, cuBLAS workspaces, allocator slack) = **9,457 MiB**.

| N | K | T | act/sample no-ckpt | act/sample ckpt | total/sample (ckpt) | **B_max no-ckpt** | **B_max ckpt** |
|---|---|---|---|---|---|---|---|
| 20M | 2 | 256 / 512 / 1024 | 22.5 / 45 / 90 MiB | 4.3 / 8.6 / 17.2 | 52 / 57 / 66 | 129 / 98 / 65 | 174 / 160 / 138 |
| 20M | 4 | 256 / 512 / 1024 | 45 / 90 / 180 | 5.8 / 11.6 / 23.2 | 54 / 60 / 72 | 98 / 66 / 40 | 169 / 152 / 127 |
| 40M | 2 | 256 / 512 / 1024 | 45 / 90 / 180 | 6.8 / 13.5 / 27 | 55 / 62 / 76 | 95 / 64 / 38 | 162 / 143 / 117 |
| 40M | 4 | 256 / 512 / 1024 | 90 / 180 / 360 | 9.8 / 19.5 / 39 | 58 / 68 / 88 | 64 / 39 / 21 | 153 / 131 / 101 |
| 80M | 2 | 256 / 512 / 1024 | 90 / 180 / 360 | 11.6 / 23.2 / 46.5 | 60 / 72 / 96 | 59 / 35 / 20 | 136 / 114 / 85 |
| 80M | 4 | 256 / 512 / 1024 | 180 / 360 / 720 | 17.6 / 35.2 / 70.5 | 66 / 84 / 120 | 35 / 20 / 10 | 124 / 97 / 68 |
| 150M | 2 | 256 / 512 / 1024 | 135 / 270 / 540 | 16.5 / 33 / 66 | 65 / 82 / 116 | 39 / 22 / 12 | 111 / 88 / 62 |
| 150M | 4 | 256 / 512 / 1024 | 270 / 540 / 1080 | 25.5 / 51 / 102 | 74 / 100 / 152 | 22 / 12 / 6 | 97 / 72 / 47 |

Naive-attention penalty (B=1, K=4, no ckpt): at T=1024 activations are 660 / 1320 / 2640 / 3960 MiB for 20/40/80/150M vs 180 / 360 / 720 / 1080 MiB with flash (+267 %). KV-cache for inference and a persistent latent are negligible (≤ 144 MiB + 16 MiB at T=1024, K=4).

## 6. Throughput and wall-clock projections

FLOPs/token (training, fwd+bwd) = `6·N` for the dense block + attention quadratic term `12·T·d·K·L_u` (noticeable for small d: +65–70 % at T=1024, K=4). Scenarios: **A** cuBLAS bf16 + fused kernels, 35 % of 25.5 TFLOPS (8.9 TFLOPS); **B** cuBLAS fp32/TF32 + decent kernels, 30 % of 12.74 TFLOPS (3.8 TFLOPS); **C** hand-written fp32 kernels without tensor cores, 8 % of 12.74 (1.0 TFLOPS). Decode is memory-bound: `tokens/s ≈ 0.6·360 GB/s ÷ bytes read per token` (shared block read K times, bf16).

| N | FLOPs/token (K=4, T=1024) | A tok/s → 1B tokens | B tok/s → 1B | C tok/s → 1B | decode B=1 (bf16, K=4) | prefill bf16 |
|---|---|---|---|---|---|---|
| 20M | 193M | 46k → 6.0 h | 19.8k → 14.1 h | 5.3k → 53 h | ~2,020 tok/s | ~99k tok/s |
| 40M | 365M | 24.5k → 11.4 h | 10.5k → 26.5 h | 2.8k → 100 h | ~920 tok/s | ~52k tok/s |
| 80M | 793M | 11.3k → 24.7 h | 4.8k → 57.6 h | 1.3k → 216 h | ~360 tok/s | ~24k tok/s |
| 150M | 1334M | 6.7k → 41.5 h | 2.9k → 96.9 h | 0.8k → 363 h | ~190 tok/s | ~14k tok/s |

**Sanity check (MEANING-BIO-RSI)**: 38M params, 17M env steps in 3375 GPU-s = 5,037 steps/s. If one step = one token, that is 5.0k tok/s = 9.0 % of FP32 peak — squarely in scenario C/early-B, and 1B tokens would take **55 h** at that rate. If a step were a 4- or 8-token sequence the implied MFU would be 36 % / 72 % of FP32 peak (the latter implausible for a non-cuBLAS fp32 path), so the run is consistent with ~1–4 tokens per step. **Projections**: at 5k tok/s, 10B tokens ≈ 23 days; at 25k tok/s, 10B ≈ 4.6 days. At an 8 h/day duty cycle (~2,900 GPU-h/yr) the 3060 delivers ~50B (scenario B, 40M) to ~130B (A) tokens per year — a 1–2 year project is bounded by data and engineering, not by this GPU.

## 7. Data pipeline in pure Rust

- **Tokenization**: HF `tokenizers` 0.23.2 (stable; 1.0.0-rc.5 is current pre-release), `tiktoken-rs` 0.12.1 (BPE/o200k/cl100k), or a hand-rolled BPE; all return `Vec<u32>`/`Vec<u64>` ids with `rayon` parallelism (`TOKENIZERS_PARALLELISM`).
- **Storage**: `parquet`/`arrow` 60.2.0 (columnar tokenized corpora, predicate pushdown, row-group reads), JSONL via `serde_json` + `memmap2` 0.9.12, WebDataset-style `.tar` shards (pure-Rust `tar`), `polars` 0.55.2 for preprocessing at scale.
- **Loader**: `rayon` 1.12.0 (16 threads) decode → pack into fixed `T` sequences → shuffle in a bounded ring buffer → copy into `cudarc::driver::safe::PinnedHostSlice<T>` (`CudaContext::alloc_pinned()`) → `cudaMemcpyAsync` on a side `CudaStream` (double-buffered) so H2D overlaps compute. CPU tokenization of 20–50k tok/s per thread is far above the GPU's 5–50k tok/s consumption, so the pipeline is never the bottleneck.
- **Deterministic sampling**: shard index + per-sample hash with a seeded PRNG (`rand`/`rand_xoshiro`), record shard/offset in the checkpoint.

## 8. Reproducibility

- **cuBLAS**: "all cuBLAS API routines from a given toolkit version generate the same bit-wise results at every run when executed on GPUs with the same architecture and the same number of SMs", but not across toolkit versions; with multiple streams set `CUBLAS_WORKSPACE_CONFIG=:16:8` (may limit perf) or `:4096:8` (+~24 MiB), or one handle/workspace per stream; atomics-based routines (e.g. `symv`/`hemv`) are not bit-reproducible ([cuBLAS 13.5 docs §2.1.4](https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility)). Pin the exact nixpkgs rev so the cuBLAS 13.10.1.6 binary never changes.
- **Kernels**: write reductions with fixed-order accumulation (no atomics) where bit-exactness matters; keep `CUBLAS_TF32_TENSOR_OP_MATH` off if you want fp32 GEMMs to stay true fp32 (`NVIDIA_TF32_OVERRIDE=0` also exists). Avoid `cublasGemmAlgo` tuning — it has no effect on sm_80+.
- **Seeds**: single root seed recorded in the run manifest; all dropout/shuffling derived via counted RNG streams.
- **Checkpoints**: `safetensors` 0.8.0 (HF) for bit-exact tensors (no fp conversions), store bf16 weights + fp32 master/m/v as separate tensors plus the manifest (Nix flake lock hash, git rev, CUDA/lib versions, env vars).
- **Environment**: `flake.lock` + `Cargo.lock --locked`; the devShell fixes nvcc/NVRTC/cuBLAS versions; PTX JIT cache keyed by (source hash, NVRTC version, arch).

## 9. Risks and fallbacks

1. **cudarc maintainership moved** (coreylowman → chelsea0x3b; 0.19.10 is 2 months old). Mitigation: vendor/fork is small (libloading + bindgen bindings); `ironaccelerator-cuda` claims drop-in compatibility but is unproven (243 downloads).
2. **cudarc bindings stop at `cuda-13040`** while the driver/toolkit are 13.5 — fine (same major), but do not set `CUDARC_CUDA_VERSION=13050` (build.rs panics on unsupported versions).
3. **No nvcc ⇒ no candle (cudaforge), no CUTLASS C++**. If needed, add `cudaPackages.cuda_nvcc` (13.5.37) to the devShell; expect a long build unless the `cache.nixos-cuda.org`/Flox caches are configured (unfree packages are not on cache.nixos.org).
4. **rustc→PTX** needs the `nvptx64-nvidia-cuda` std (not in nixpkgs rustc; `rustc.override { targets }` is rejected as `no-targets-arg`) — use rustup/rust-overlay (`rustup` 1.29.3 is in nixpkgs; the 1.99.1 dist lists the target), `#![no_std]`, `opt-level=3`, `panic=abort`; the output is PTX loaded with `cuModuleLoadData`. `rust-cuda` (NVVM codegen) requires `nightly-2026-04-02` and git dependencies (crates.io versions are from 2022).
5. **Attention**: naive attention triples VRAM at T=1024; cuDNN fused attention (9.28 already in the store) or a flash kernel is required. Burn's flash kernel "don't expect peak performance yet".
6. **Determinism vs speed**: per-stream workspaces cost ~24 MiB; chunked CE and fixed-order reductions cost a little throughput.
7. **Throughput risk**: if only scenario C is achieved, 1B tokens for a 40M model takes ~100 h — still feasible for a 1–2 year project; GPU time is not the limiting factor.
8. **Fallbacks**: (a) burn/CubeCL as the framework (no nvcc, Apache-2.0, autodiff included); (b) wgpu/Vulkan path for portability without tensor cores; (c) `rayon`+`matrixmultiply` for unit tests; (d) as a last resort, PyTorch from nixpkgs — contrary to the zero-Python goal but trivially available on this nixpkgs.

## 10. References

- cudarc: https://crates.io/crates/cudarc · https://github.com/chelsea0x3b/cudarc (Cargo.toml, build.rs, src/lib.rs, src/driver/safe/core.rs, src/nvrtc/safe.rs, examples/)
- NVIDIA cuda-rust: https://github.com/NVIDIA/cuda-rust · cutile-rs README/flake.nix (same repo, `cutile-rs/`)
- rust-cuda: https://github.com/Rust-GPU/rust-cuda · https://rust-gpu.github.io/blog/2025/08/11/rust-cuda-update/
- Burn / CubeCL: https://github.com/tracel-ai/cubecl (crates/cubecl-cuda/src/compiler.rs, Cargo.toml) · https://github.com/tracel-ai/burn/pull/4089 · https://tracel.ai/blog/sota-multiplatform-matmul/
- candle: https://github.com/huggingface/candle (candle-core/Cargo.toml, candle-kernels/build.rs) · https://github.com/huggingface/candle/issues/3052 · https://github.com/huggingface/candle/issues/2725 · cudaforge https://github.com/guoqingbao/cudaforge
- crates.io API (versions/downloads): https://crates.io/api/v1/crates/{cudarc,burn,cubecl,candle-core,tokenizers,tiktoken-rs,safetensors,parquet,arrow,memmap2,rayon,half,gemm,matrixmultiply,polars,ironaccelerator-cuda,cutile,cudaforge,cudnn-sys,cust,cuda_std,cuda_builder,rustc_codegen_nvvm}
- GPU: https://en.wikipedia.org/wiki/GeForce_30_series · https://docs.nvidia.com/cuda/ampere-tuning-guide/ · https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/
- Nix: nixpkgs manual CUDA https://nixos.org/manual/nixpkgs/unstable/#sec-cuda · https://wiki.nixos.org/wiki/CUDA · local `nix eval nixpkgs#cudaPackages.*`
- cuBLAS reproducibility: https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility · NVRTC: https://docs.nvidia.com/cuda/nvrtc/
- Activation memory: https://arxiv.org/abs/2205.05198
