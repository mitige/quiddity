# `haec-harness` (`human`) — Desktop UI & Cognitive MoE Reference

[`harness/`](../harness/) is a standalone full-Rust desktop application (**6,783 LOC**, `#![forbid(unsafe_code)]`) built with the native **Rune** GPU UI framework and coupled directly in-process to `marrow` v2 (zero Python, zero external HTTP dependencies).

In the UI and launcher, the application identifies itself as **`human`** (window title & app ID `"human"`, binary `haec-harness`).

---

## 1. Module Layout (`harness/src/`)

| File | LOC | Responsibility |
|---|---:|---|
| [`main.rs`](../harness/src/main.rs) | ~100 | Rune `AppSpec` entry point for the **unified shell** (`view_for_state::<HarnessShell>`), app id `human`, headless demo scenes (`empty`, `conversation`, `idle`, `turn`, `verify`, `rsi`, `dusk`, `workspace`, `minimized`, `dark`, `light`), engine spawn on `setup`, `Boot` on ready, poll + key delegation to the shell. |
| [`shell.rs`](../harness/src/shell.rs) | ~430 | `HarnessShell`: embeds `QuiddityUiState` (thrive-identical chrome) + chat `AppState` + `UiAdapter` + `JobRunner`. Folds engine/job/NVML/body inputs into a `UiSnapshot` published into the `BoundedLatestSlot` (~30 Hz), routes `UiIntent`s to the engine / job runner, hosts the chat column in workspace 1's center, and persists layout (800 ms debounce). |
| [`engine/`](../harness/src/engine/) | 2,080+ | Background worker thread (`haec-gpu-engine`). `mod.rs`: checkpoint discovery, `spawn_engine`, worker state. `worker.rs`: command loop, CUDA + `KernelBank` + `NvmlMonitor` boot, checkpoint loading, generation dispatch, telemetry. `probe.rs`: `haec-s2` looped probing. `haec_pure.rs`: pure `haec-s2` KV-cached decoding. `moe_turn.rs`: MoE turn streaming, mid-stream `<retrieve>`, autonomous `<err>` repair, `EpisodicStore` writeback. `verify.rs`: KS-8 `rustc` + `haec_std` + Pulley verifier. **`jobs.rs`**: option-B subprocess job runner (see §5). |
| [`moe/`](../harness/src/moe/) | 1,780 | `router.rs`: `ExpertPolicy` (`AutoMoe`, `Fast4B`, `Deep9B`, `HaecPure`), 4-expert softmax router (`route_moe`). `pool.rs`: loopback Vulkan `llama-server` subprocess lifecycle (`LlmExpertPool`, NVML-adaptive `--models-max`, clean `Drop`). `http_sse.rs`: zero-dependency raw `TcpStream` HTTP/1.1 + chunked + UTF-8-safe SSE client. |
| [`state.rs`](../harness/src/state.rs) | 1,250 | `AppState`, `Session`, `Message`, `MessageSegment`, `GenerationMode`, `CodeVerifyStatus`, `MindTelemetry`, `EngineCmd` / `EngineEvent` channel protocol, starter prompts, demo scene builders. |
| [`parser.rs`](../harness/src/parser.rs) | 685 | Streaming-safe incremental parser for `<think>`, `<retrieve>`, `<result>`, `<code>`, fences, `<err>`, `<refuse>`, holding back partial trailing tag prefixes; seeded fuzz. |
| [`storage.rs`](../harness/src/storage.rs) | 56 | Atomic (`*.json.tmp` → rename) persistence of up to 40 chat sessions to `results/harness_sessions.json`, sanitized through `console::ConsoleRenderer`. |
| [`theme.rs`](../harness/src/theme.rs) | ~110 | Thin compatibility shim: maps the chat `Palette` onto `quiddity_ui::tokens::MonoTheme` (thrive-identical zero-chroma `OKLab`) and re-exports the unified type scale. The old dark-only `oklch` palette is retired. |
| [`views/chat.rs`](../harness/src/views/chat.rs) | ~470 | Monochrome chat thread (generic over `ChatHost`): compact empty state (composer + starter chip rows, zero hero), scrolling thread (`stick_bottom`), user bubbles, collapsible `<think>` drawer, `<retrieve>` cards, verified `<code>` cards with `verify`/`auto-repair`/`copy`. `chat_center` wraps it with a session strip for the unified shell's workspace-1 center. |
| [`views/composer.rs`](../harness/src/views/composer.rs) | ~160 | Auto-grow prompt composer (`Enter` sends, `Shift+Enter` newline) + capability pills + live tok/s & send/stop, re-skinned with thrive tokens. |
| [`ui_tests.rs`](../harness/src/ui_tests.rs) | ~230 | Headless a11y-JSON goldens for the unified 12-panel UI (`empty`, `conversation`, `live-ws1`, `analytics-ws2`, `sandbox-ws3`, `ml-ws4`, `research-ws5`) + behavior checks; `RUNE_BLESS=1` re-blesses. |

The unified chrome itself lives in the CUDA-free crate
[`marrow/crates/quiddity-ui/`](../marrow/crates/quiddity-ui/) (`tokens`, `state`, `telemetry`,
`view`, `host`, `adapter`, `tests`), a verbatim port of `thrive-ui` (frozen `104e92e`) with panel
payloads rebound to marrow. See §5.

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

`Qwen4-9B-Preview.gguf` can replace the deep 9B slot explicitly with `HAEC_DEEP_MODEL=Qwen4-9B-Preview`. It requires llama.cpp b12973+ and is not the default: on 2026-12-06 it failed live Rust verification and a direct signature probe, while stable Qwen3.8-9B passed the complete live test. When both are installed, stable 9B wins independently of discovery order. Preview weights are never registered automatically, including when Qwen4 is the only 9B-class file; only the explicit override enables them.

The native and MoE paths share one signed BF16 checkpoint. `run-harness.sh` selects `haec_v2_rsi_vast_verified` when that directory is installed; otherwise it retains `haec_v2_m6_final`, which has identical verified weights. Set `HAEC_CHECKPOINT` to another discovered directory name to override either default. An unknown name is an error rather than a silent fallback.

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

`LlmExpertPool::start` ([`harness/src/moe/pool.rs`](../harness/src/moe/pool.rs)) binds an ephemeral loopback port (`127.0.0.1:<port>`) and spawns `llama-server` in multi-model router mode (`--models-dir <root>/models`). The root flake pins official b12973 (`59b716523f1ba73be12a9f0f51eb4c072b7fa523`) with Vulkan support and NixOS dependency patching; this is required for the optional Qwen4 `qwen4exp` model.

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
| `HAEC_CHECKPOINT` | `haec_v2_rsi_vast_verified` when installed by `run-harness.sh`; otherwise `haec_v2_m6_final` | Exact discovered signed `bf16_full` directory used for both native generation and the MoE neural probe |
| `HAEC_DEEP_MODEL` | Stable non-preview 9B model reported by llama-server | Exact model ID override for the deep slot, including optional `Qwen4-9B-Preview`; unknown IDs fail with the available IDs listed |
| `LLAMA_SERVER_BIN` | Set by the root `flake.nix` dev shell; else `PATH` or `/nix/store/*-llama-cpp-*` | Path to Vulkan-enabled `llama-server` binary |
| `HAEC_LLM_URL` | Unset (spawns managed `llama-server`) | Optional URL of an external local OpenAI-compatible server |
| `VK_ICD_FILENAMES` | Inherited if set; else the NixOS `/run/opengl-driver/share/vulkan/icd.d/nvidia_icd.json` when it exists; else the Vulkan loader's own discovery | Vulkan ICD manifest seen by `llama-server` |
| `MARROW_CUDA_ARCH` | The device's own SM (`compute_86` on SM 8.6) | NVRTC target override (`compute_XY` / `sm_XY`); SM < 8.0 is rejected (kernels need `mma.sync` BF16) |
| `MARROW_VRAM_CAP_MIB` | 10.5 GiB, capped at 7/8 of the card's VRAM | KS-2 VRAM hard cap; a malformed value is an error, not a silent default |
| `CUDARC_CUDA_VERSION` | `13040` (set by `flake.nix`) | Required for `cudarc 0.19.10` build |

### Commands
```bash
# Build & launch desktop UI
./run-harness.sh --build

# Run release unit + integration tests (53 passed, one live GPU test ignored)
nix develop --command bash -lc '
  RUSTFLAGS="-D warnings" cargo test --release -p haec-harness -- --nocapture
'

# Required live native + MoE gate: signed checkpoint, Qwen route, rustc/Pulley pass
HAEC_CHECKPOINT=haec_v2_rsi_vast_verified nix develop --command \
  cargo test --locked --release -p haec-harness \
  boots_selected_signed_checkpoint_and_streams_pure_and_moe \
  -- --ignored --nocapture --test-threads=1

# Headless UI snapshot verification (no GPU inference spawned)
nix develop --command bash -lc '
  ./target/release/haec-harness --scene empty --snap /tmp/human_empty.png
  ./target/release/haec-harness --scene conversation --snap /tmp/human_conv.png
'
```

### Keyboard Shortcuts
- `Enter` — Send prompt (`Shift+Enter` inserts newline)
- `Esc` — Cancel active generation / repair stream, or roll back an in-flight panel drag/resize
- `Ctrl+N` — New chat
- `Tab` — Cycle panel focus; `Ctrl+1..9` — switch workspace
- `Super+Alt+Arrow` (fallback `Ctrl+Alt+Shift+Arrow`) — carry the focused panel to another workspace (creates one dynamically)
- `space` play/pause trace, `.` step, `r` new turn, `Shift+R` new chat, `[`/`]` trace speed
- `c` next view preset, `f` follow next lane, `0` reset orbit, `h` hide panels, `t` theme, `m` trace mono/invert, `1`/`2`/`3` think/retrieve/attention overlays
- Drag a panel header to move (double-click to maximize), drag the bottom-right grip to resize, drag the trace viewport to pan, wheel to zoom

---

## 5. Unified UI & Job Runner (thrive-identical, ML/research drivable)

`human` is now a **single unified Rune UI** ported from `thrive-ui` (frozen `104e92e`). The pure
presentation crate [`quiddity-ui`](../marrow/crates/quiddity-ui/) (`#![forbid(unsafe_code)]`, zero
CUDA) provides thrive's verbatim tokens, panel/workspace/drag/resize/clamp/Escape/maximize/minimize/
dock/keyboard/layout machinery, `BoundedLatestSlot` + `UiIntentQueue` transport, widget kit, and
floating-panel/top-bar/dock chrome. Panel payloads are rebound to marrow (spec §4); the full-bleed
viewport is a 2D monochrome generation **trace canvas** (`rune::Shape`), not a 3D stadium.

**Twelve panels / five workspaces:** thrive's nine exact rects are preserved (arena, choice,
population, mind on ws1; league, system on ws2; sandbox, events, view on ws3), plus **train** +
**eval** on ws4 `ml` and **research** on ws5. The chat column occupies ws1's open center.

**Job runner (option B, zero marrow changes)** — [`harness/src/engine/jobs.rs`](../harness/src/engine/jobs.rs):
- Spawns the `marrow` CLI binary (or `cradle-test`) as a child process with the exact subcommand +
  flags from `JobKind::argv` (spec §3.2). `JobKind`: Smoke, Gradcheck, Bench, Sanity, Ablate,
  Gestation, Phase2Init, StageA, StageB, StageC, StageD, EscapeTests.
- **One GPU job at a time** (queue + cancel via child kill); stdout/stderr lines → bounded event
  ring + progress parsing; mtime-polls `results/*.json` reports → snapshot (scores, gates, KS-1..10,
  RSI generations).
- **VRAM gate (KS-2):** refuses a GPU start when free VRAM < 2048 MiB, emitting a visible event.
- CPU side-jobs in-process: cradle **probe** verification (KS-8 → rustc → Pulley/Cranelift),
  **`verify_strict`** checkpoint hashing (SHA-256 + Ed25519 via `marrow_nn::verify_bf16_checkpoint`),
  and **dusk** replay consolidation (phases 1–2 over `results/harness_episodic.jsonl`; the GPU
  distill/consolidate phases require the trainer and are reported honestly).
- The bridge ([`shell.rs`](../harness/src/shell.rs)) folds `EngineEvent` + NVML + a bridge-side
  `DrivesState` mirror into the snapshot and routes intents: `btn-train`→StartJob/StopJob,
  `btn-dusk`→RunDusk, population row→LoadCheckpoint, `btn-ckpt-verify`→verify_strict, sandbox
  probes→cradle, eval suites→`marrow phase2-stage-* --eval-only`, trap chips→neural-proxy eval.

**Binary resolution:** the runner resolves `marrow`/`cradle-test` next to the running executable,
then `target/release/`, then `harness/target/release/`. Build them with
`cargo build --release -p marrow-cli -p cradle` (same `CARGO_TARGET_DIR` as the harness).

**Tests:** `cargo test -p quiddity-ui` runs 31 GPU-free law tests + the ergonomics audit +
coverage-matrix (every `JobKind`→argv) + intent→job-start planning. `cargo test -p haec-harness`
runs the a11y goldens (re-bless with `RUNE_BLESS=1`) + engine/parser/moe tests; the live CUDA
boot/stream test is `#[ignore]` (run with `--ignored` when the GPU is free).
