# `haec-harness` (`human`) — Desktop UI & Cognitive MoE Reference

[`harness/`](../harness/) is a standalone full-Rust desktop application (**6,783 LOC**, `#![forbid(unsafe_code)]`) built with the native **Rune** GPU UI framework and coupled directly in-process to `marrow` v2 (zero Python, zero external HTTP dependencies).

In the UI and launcher, the application identifies itself as **`human`** (window title & app ID `"human"`, binary `haec-harness`).

---

## 1. Module Layout (`harness/src/`)

| File | LOC | Responsibility |
|---|---:|---|
| [`main.rs`](../harness/src/main.rs) | 257 | Rune `AppSpec` entry point, top status bar, global keyboard shortcuts (`Ctrl+N`, `Ctrl+B`, `Ctrl+I`, `Esc`), headless demo scenes (`empty`, `conversation`), and UI poll loop draining `EngineEvent`s. |
| [`engine.rs`](../harness/src/engine.rs) | 2,039 | Background worker thread (`haec-gpu-engine`): workspace/checkpoint discovery, CUDA + `KernelBank` + `NvmlMonitor` boot, `haec-s2` CUDA looped probing (`probe_haec_neural_state`), pure `haec-s2` autoregressive decoding (`handle_generate_haec_pure`), MoE orchestration (`handle_generate_moe_llm`), mid-stream `<retrieve>` tool turns, multi-hop autonomous Rust verification & `<err>` repair, `NeuralSelfMirror` telemetry, and `EpisodicStore` recording. |
| [`moe.rs`](../harness/src/moe.rs) | 1,416 | `ExpertPolicy` (`AutoMoe`, `Fast4B`, `Deep9B`, `HaecPure`), 4-expert softmax router (`route_moe`), role-tuned system prompt builder (`build_moe_system_prompt`), loopback Vulkan `llama-server` subprocess lifecycle (`LlmExpertPool` with NVML-adaptive `--models-max` and clean `Drop` teardown), and zero-dependency raw `TcpStream` HTTP/1.1 + chunked + SSE streaming client. |
| [`state.rs`](../harness/src/state.rs) | 1,221 | `AppState`, `Session`, `Message`, `MessageSegment`, `GenerationMode` (`DeepThink`, `Adaptive`, `Fast`), `CodeVerifyStatus`, `MindTelemetry`, `EngineCmd` / `EngineEvent` channel protocol, starter prompts, and demo scene builders. |
| [`parser.rs`](../harness/src/parser.rs) | 483 | Streaming-safe incremental parser for `<think>`, `<retrieve>`, `<result>`, `<code>`, ```` ``` ````, `<err>`, and `<refuse>` tags, holding back partial trailing tag prefixes (`</thi`) so raw markers never flicker during streaming. |
| [`storage.rs`](../harness/src/storage.rs) | 56 | Atomic (`*.json.tmp` → rename) persistence of up to 40 chat sessions to `results/harness_sessions.json`, sanitized through `console::ConsoleRenderer`. |
| [`theme.rs`](../harness/src/theme.rs) | 81 | Zero-chroma monochrome OKLab palette (`oklch(L, 0.0, 0.0)`) and typography constants. |
| [`views/chat.rs`](../harness/src/views/chat.rs) | 722 | Empty hero + 4 starter prompt cards, scrolling chat thread (`stick_bottom`), right-aligned user bubbles, collapsible `<think>` drawer, expandable `<retrieve>` knowledge cards, and verified `<code>` cards with `verify`, `auto-repair`, and `copy` controls. |
| [`views/composer.rs`](../harness/src/views/composer.rs) | 202 | Floating auto-grow prompt composer (`Enter` sends, `Shift+Enter` newline) + toggle pills (`moe`/`qwen 4b`/`qwen 9b`/`haec`, `adaptive`/`deepthink`/`fast`, `rag`, `verify`) + live tok/s & send/stop control. |
| [`views/sidebar.rs`](../harness/src/views/sidebar.rs) | 233 | Collapsible left sidebar with session history, delete controls, and live founder-signed BF16 checkpoint switcher (`haec_v2_*`). |
| [`views/inspector.rs`](../harness/src/views/inspector.rs) | 69 | Optional read-only telemetry strip (`k`, `tok/s`, entropy `H`, `ccs`, `crav`, NVML `vram`, GPU power/temp, KB doc count, episodic count, `haec_std` module count, MoE status). |

---

## 2. Heterogeneous Cognitive Mixture-of-Experts (`haec-moe`)

Every prompt submitted to `haec-harness` flows through a 4-stage pipeline:

### Stage 1 — Live `haec-s2` CUDA Looped Neural Probe (~15–35 ms)
`EngineWorker::probe_haec_neural_state` runs a real CUDA BF16 prefill pass through the active signed `haec-s2` (`40.6M`) `LoopedTransformer` (window capped at 768 tokens) and extracts:
- `hidden_state`: live `d = 512` final coda representation (also reused as the dense vector for `LocalRagEngine` and `EpisodicStore`!),
- `entropy`: next-token Shannon entropy `H`,
- Trained special-token probabilities: `refusal_prob` (`REFUSE_ID`), `code_prob` (`CODE_START_ID`), and `retrieve_prob` (`RETRIEVE_START_ID`).

### Stage 2 — Hybrid Local RAG Pre-Probe
If `rag` is enabled, `marrow-memory::LocalRagEngine` executes a hybrid incremental BM25 + `d=512` dense cosine probe over:
- `data/local_rust_kb.jsonl` (`1,580` offline Rust / `marrow` architecture & error-code docs), and
- `results/harness_episodic.jsonl` (previously verified Rust solutions & episodes).

### Stage 3 — Softmax Routing (`route_moe`)
Combines `haec-s2`'s neural probe, top RAG score, prompt structure, `GenerationMode`, and `ExpertPolicy` into normalized weights across four logical experts:

| Expert | Implementation | Primary Role | Typical Speed (RTX 3060) |
|---|---|---|---|
| **Expert 0 (`haec-s2`)** | In-process `marrow-nn` CUDA BF16 (40.6M) | Neural gating sensor, dense RAG encoder, `NeuralSelfMirror` introspection, and standalone `HaecPure` generator | ~15–35 ms probe |
| **Expert 1 (`qwen3.8-4b`)** | Loopback Vulkan `llama-server` (`Qwen3.8-4B-Q4_K_M.gguf`, 2.59 GiB) | Fast English dialogue, synthesis, calibrated refusal | ~61.6 tok/s |
| **Expert 2 (`qwen3.8-9b`)** | Loopback Vulkan `llama-server` (`Qwen3.8-9B-Q4_K_M.gguf`, 5.38 GiB) | Rust systems code, `#![no_std]` algorithms, deep logic, `<err>` self-repair | ~31–38 tok/s |
| **Expert 3 (`oracle`)** | In-process `LocalRagEngine` + `RustcWasmCompiler` + `haec_std` + `cradle::WasmSandbox(Pulley)` | Offline retrieval, KS-8 static audit, `rustc` compilation, zero-import Pulley Wasm check | Sub-ms RAG, ~150–400 ms verify |

If no GGUF models or `llama-server` binary are installed, `haec-harness` degrades gracefully to standalone `haec-s2` CUDA generation with zero crash.

### Stage 4 — Closed-Loop Tool Execution & Multi-Hop Autonomous Repair
1. **Mid-stream `<retrieve>...</retrieve>`:** When an expert emits `</retrieve>` (configured as a stop sequence up to 2 hops), the harness pauses streaming, executes `LocalRagEngine`, injects `<result>...</result>` into the transcript and continuation context, and resumes streaming seamlessly.
2. **Closed-loop Rust Verification (`auto_verify`):** Every extracted `rust` code block runs through:
   - `check_rust_source_ks8()` (bans `unsafe` and hardcoded lookup tables),
   - Host `rustc --target=wasm32-unknown-unknown` linked against `results/haec_std_crate` (tries `#![no_std]` first, falls back to pure `StdPure`),
   - `cradle::WasmSandbox(PulleyInterpreter)::compile_strict()` (rejects any Wasm module importing host functions).
3. **Autonomous `<err>` Escalation:** If a block fails KS-8, `rustc`, or Pulley zero-import checks, the harness closes any unclosed code fences (`close_unclosed_code_blocks`), appends `<err>diagnostic</err>`, and automatically escalates to **`Qwen3.8-9B`** (up to 2 repair hops in `Adaptive`/`DeepThink`, 1 in `Fast`).
4. **Verified Episodic Memory:** Passing Rust solutions are persisted into `EpisodicStore` tagged with `haec-s2`'s `d=512` dense hidden state so future `<retrieve>` turns can recall proven implementations.

---

## 3. Managed `llama-server` Subprocess & Critical Vulkan Notes

`LlmExpertPool::start` ([`harness/src/moe.rs:618`](../harness/src/moe.rs)) binds an ephemeral loopback port (`127.0.0.1:<port>`) and spawns `llama-server` in multi-model router mode (`--models-dir <root>/models`).

- **NVML-Adaptive VRAM Policy:**
  - If NVML reports `>= 9,400 MiB` free VRAM → `--models-max 2` (both 4B and 9B stay hot).
  - Otherwise → `--models-max 1` with `--fit on --fit-target 512` (zero-OOM LRU swapping even when sharing the RTX 3060 with other GPU workloads).
- **Critical Gated DeltaNet Vulkan Rule:**
  - Qwen3.8 uses a hybrid **Gated DeltaNet** architecture. Passing `-ctk q8_0 -ctv q8_0 --flash-attn on` on Vulkan0 forces CPU attention fallback and cuts throughput by ~3×. Always keep `--parallel 1 --flash-attn auto`.
- **External Server Override:**
  - Set `HAEC_LLM_URL=http://127.0.0.1:8080` to attach `haec-harness` to an already-running OpenAI-compatible server instead of spawning a managed child process.
- **Clean Teardown:** `Drop for LlmExpertPool` kills and reaps the child process on exit so no orphan `llama-server` processes linger.

---

## 4. Building, Testing & Environment Variables

### Environment Variables
| Variable | Default / Fallback | Purpose |
|---|---|---|
| `QUIDDITY_ROOT` / `HAEC_ROOT` | Auto-detected by walking up from `cwd`, then from the executable; error if not found | Path to repository root containing `results/`, `data/`, and `models/` (`QUIDDITY_ROOT` wins over `HAEC_ROOT`) |
| `LLAMA_SERVER_BIN` | Set by `harness/flake.nix`; else `PATH` or `/nix/store/*-llama-cpp-*` | Path to Vulkan-enabled `llama-server` binary |
| `HAEC_LLM_URL` | Unset (spawns managed `llama-server`) | Optional URL of an external local OpenAI-compatible server |
| `VK_ICD_FILENAMES` | Inherited if set; else the NixOS `/run/opengl-driver/share/vulkan/icd.d/nvidia_icd.json` when it exists; else the Vulkan loader's own discovery | Vulkan ICD manifest seen by `llama-server` |
| `MARROW_CUDA_ARCH` | The device's own SM (`compute_86` on SM 8.6) | NVRTC target override (`compute_XY` / `sm_XY`); SM < 8.0 is rejected (kernels need `mma.sync` BF16) |
| `MARROW_VRAM_CAP_MIB` | 10.5 GiB, capped at 7/8 of the card's VRAM | KS-2 VRAM hard cap; a malformed value is an error, not a silent default |
| `CUDARC_CUDA_VERSION` | `13040` (set by `flake.nix`) | Required for `cudarc 0.19.10` build |

### Commands
```bash
# Build & launch desktop UI
./run-harness.sh --build

# Run full release unit + integration test suite (10/10 tests, warnings denied)
nix develop ./harness --command bash -lc '
  cd harness
  RUSTFLAGS="-D warnings" cargo test --release -- --nocapture
'

# Headless UI snapshot verification (no GPU inference spawned)
nix develop ./harness --command bash -lc '
  cd harness
  ./target/release/haec-harness --scene empty --snap /tmp/human_empty.png
  ./target/release/haec-harness --scene conversation --snap /tmp/human_conv.png
'
```

### Keyboard Shortcuts
- `Enter` — Send prompt (`Shift+Enter` inserts newline)
- `Esc` — Cancel active generation / repair stream
- `Ctrl+N` — New chat
- `Ctrl+B` — Toggle sidebar
- `Ctrl+I` — Toggle live telemetry bar
