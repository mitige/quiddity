# Models & Checkpoints Inventory

This document catalogs every custom `marrow` / `haec` checkpoint and external GGUF expert model used by **`quiddity`** and **`haec-harness`**, along with exact file sizes, parameter counts, SHA-256 checksums, cryptographic verification keys, and download instructions.

---

## 1. Distribution Strategy (Why Models Are Split Across Git, GitHub Releases & Hugging Face)

GitHub enforces strict per-file size limits (**100 MiB** hard cap per Git blob; **2 GiB** per GitHub Release asset; **2–5 GiB** per Git LFS file depending on plan). To keep `git clone` fast while preserving 100% reproducibility:

| Tier | Hosted Where | Included Files | How to Obtain |
|---|---|---|---|
| **Active runtime core (`haec-s2`)** | **Directly in Git** | `results/checkpoints/haec_v2_m6_final/` (`77.64 MiB` BF16 weights + `manifest.json` + `tokenizer.json`), `haec_v2_tokenizer.json`, `r08_jepa.json` (`6.9 MiB`), all checkpoint `manifest.json` & `.sha256` metadata | Automatically present after `git clone` |
| **Historical & Phase I/II checkpoints** | **Private GitHub Release `v0.1.0-checkpoints`** (`mitige/quiddity`) | All 10 remaining `.safetensors` checkpoints (`21.6 MiB`–`497.3 MiB`, total `~1.375 GiB`) | `./scripts/fetch-models.sh --checkpoints` |
| **Stable MoE LLM Experts (`Qwen3.8-4B` & `9B`)** | **Hugging Face** (`empero-ai/*`) | `Qwen3.8-4B-Q4_K_M.gguf` (`2.59 GiB`) & `Qwen3.8-9B-Q4_K_M.gguf` (`5.38 GiB`) | `./scripts/fetch-models.sh --gguf` |
| **Experimental Qwen4 preview** | **Hugging Face** (`AGofficial/*`) | `Qwen4-9B-Preview.gguf` (`3.05 GiB`); opt in after reviewing the measured limitations | `./scripts/fetch-models.sh --qwen4-preview` |

To fetch everything and verify all SHA-256 checksums in one command:

```bash
./scripts/fetch-models.sh --all
```

---

## 2. Custom `haec` Checkpoints (`results/checkpoints/`)

### Phase II Continuous Living Brain (`haec-S2`, `40,610,305` total / `11,250,177` PEFT trainable)

All Phase II checkpoints share ONE locked architecture (`d=512`, `H_q/H_kv=8/4`, `d_ff=1536`, `V=8192`, `2 prelude + 4×K loop + 2 coda`, `LoopMode::Both`, `pass_lora r=16`, `task_lora r=16`, `BF16`) and ONE bundled `V=8192` Code+English `ByteBpeTokenizer` (`tokenizer_sha256 = 39b4ce7a2bdaec0f845b9db241ab00998aded0f8aa30e039c86f3657027d39d9`).

| Checkpoint Dir | File | Size | Format | Params | Hosting | SHA-256 | Stage / Notes |
|---|---|---:|---|---:|---|---|---|
| `haec_v2_m6_final` | `model.bf16.safetensors` | `77.64 MiB` | `bf16_full` | 40,610,305 | **In Git** | `b38c3fcadfca4a080a485f4acc4ba4cee26bf203463a7cbaed967fe62ab41213` | **Active default in `haec-harness`.** Identical weights to `m4_weaned` because Stage D kill-switches (`KS-1/8/9/10` + `CCS`) honestly blocked every unsound RSI weight delta (`0` corrupted weights admitted); Stage D gains live in `results/haec_std_crate/` (`36` modules) and Pulley tools. |
| `haec_v2_rsi_vast_verified` | `model.bf16.safetensors` | `77.64 MiB` | `bf16_full` | 40,610,305 | Release `v1.1.0` + source alias | `b38c3fcadfca4a080a485f4acc4ba4cee26bf203463a7cbaed967fe62ab41213` | Selected signed fallback from the 2026-12-06 Vast RSI run; byte-identical to `haec_v2_m6_final`. No candidate passed the gates. See [run report](RSI_VAST_2026-12-06.md). |
| `haec_v2_n03_init` | `model.bf16.safetensors` | `77.64 MiB` | `bf16_full` | 40,610,305 | Release `v0.1.0-checkpoints` | `ab281b6f7ce0606d7910d293cdc878f6e4231811b010ce1ebe19d9df0f17831b` | Round N03 founder-signed initialization before Stage A training. |
| `haec_v2_m2_english` | `model.bf16.safetensors` | `77.64 MiB` | `bf16_full` | 40,610,305 | Release `v0.1.0-checkpoints` | `1c03cd2889090a0d810677a589838437476a6e612ef6a9cd2d98e8a971bce425` | Post-Stage A (N04–N05) grounded English + live `primord-live` GKD. |
| `haec_v2_m2_english_adapter` | `adapter.bf16.safetensors` | `21.64 MiB` | `bf16_adapter` | 11,250,177 | Release `v0.1.0-checkpoints` | `908405af191b0558753854e6cf64e53b36ef60a6f23eda607244650ef3a31b87` | Stage A PEFT adapter delta only. |
| `haec_v2_m3_rust` | `model.bf16.safetensors` | `77.64 MiB` | `bf16_full` | 40,610,305 | Release `v0.1.0-checkpoints` | `fa78db255739c14839fccc30949b794096f8d252fc83ae97e69287e915ac484c` | Post-Stage B (N06–N07) unconstrained Rust + real `rustc` repair + GPU GRPO. |
| `haec_v2_m3_rust_adapter` | `adapter.bf16.safetensors` | `21.64 MiB` | `bf16_adapter` | 11,250,177 | Release `v0.1.0-checkpoints` | `6e1cab132bf268bc682bcbe7c0f8253dbddbb2c15aa85c3ef8bf9aed0d6b03fb` | Stage B PEFT adapter delta only. |
| `haec_v2_m4_weaned` | `model.bf16.safetensors` | `77.64 MiB` | `bf16_full` | 40,610,305 | Release `v0.1.0-checkpoints` | `b38c3fcadfca4a080a485f4acc4ba4cee26bf203463a7cbaed967fe62ab41213` | Post-Stage C (N08) parent-weaned (`PDR = 0.0123 < 0.05`, irreversible detachment). |
| `haec_v2_m4_weaned_adapter` | `adapter.bf16.safetensors` | `21.64 MiB` | `bf16_adapter` | 11,250,177 | Release `v0.1.0-checkpoints` | `606ccb91c755ed8a54143551d009d2c1e2d2dd76d39c9fc307ab619198dece7b` | Stage C PEFT adapter delta only. |

### Phase I Historical Checkpoints & World Encoder

| Checkpoint Dir / File | File | Size | Format | Params | Hosting | SHA-256 | Notes |
|---|---|---:|---|---:|---|---|---|
| `r03_sanity` | `wmuu-haec.safetensors` | `456.02 MiB` | `f32_full` | 39,823,872 | Release `v0.1.0-checkpoints` | `2e009bcb95581245d1d80bd769a342312f53c972a1d321e53f47985c576388c4` | Round R03 FP32 sanity checkpoint (includes AdamW `m`/`v`). |
| `g_minus_1_baseline` | `wmuu-haec.safetensors` | `497.27 MiB` | `f32_full` | 43,428,353 | Release `v0.1.0-checkpoints` | `cd11ac2f12cfc44812183c0eae362b1fb14c8f1ff393f86566966b2cf84d7519` | Gate G−1 signed baseline (`evaluator_spec.sha256` & `jepa_weights.sha256` in Git). |
| `g2_pre_dusk_s2001` | `wmuu-haec.safetensors` | `79.60 MiB` | `f32_full` | 6,948,929 | Release `v0.1.0-checkpoints` | `a29e42df25c901e9096aade3672ee4c1fcd2ba511fc279892786d777dd55b2c7` | Gate G2 Childhood pre-Dusk checkpoint (seed 2001). |
| `r08_jepa.json` | `r08_jepa.json` | `6.9 MiB` | JSON | — | **In Git** | Recorded in `g_minus_1_baseline/jepa_weights.sha256` | R08 256-d JEPA world encoder (`val_cos = 0.9490`). |

---

## 3. External MoE Expert Models (`models/*.gguf`)

Used by `haec-harness` (`human`) via local loopback Vulkan `llama-server`:

| File | Size | Quantization | Source (Hugging Face) | Verified SHA-256 | Role in `haec-moe` |
|---|---:|---|---|---|---|
| `models/Qwen3.8-4B-Q4_K_M.gguf` | `2.59 GiB` (`2,783,446,304` B) | `Q4_K_M` | [`empero-ai/Qwen3.8-4B-Distill-GGUF`](https://huggingface.co/empero-ai/Qwen3.8-4B-Distill-GGUF/resolve/main/Qwen3.8-4B-Q4_K_M.gguf) | `dec96e8cf2e11b613bb46513dec485377f9ca5a351e71712ee0e244f287c6790` | Expert 1 — Fast English, dialogue, synthesis (~61.6 tok/s Vulkan0) |
| `models/Qwen3.8-9B-Q4_K_M.gguf` | `5.38 GiB` (`5,780,090,176` B) | `Q4_K_M` | [`empero-ai/Qwen3.8-9B-Distill-GGUF`](https://huggingface.co/empero-ai/Qwen3.8-9B-Distill-GGUF/resolve/main/Qwen3.8-9B-Q4_K_M.gguf) | `df13d66021cef676f82be74053220fd75af6bf2a6a7fb77f5222ab9e50744a7a` | Expert 2 — Stable systems Rust, `#![no_std]` algorithms, deep logic, autonomous `<err>` repair (~31–38 tok/s Vulkan0 in prior measurements) |
| `models/Qwen4-9B-Preview.gguf` | `3.05 GiB` (`3,270,983,104` B) | `IQ1_S`, `qwen4exp` | [`AGofficial/Qwen4-9b-Preview`](https://huggingface.co/AGofficial/Qwen4-9b-Preview/resolve/main/Qwen4-9B-Preview.gguf) | `56f1e966d69d2a57fc72c82b6246a3e7f6630d195622f639340c00d67c1baf63` | Optional preview; requires llama.cpp b12973+. Failed the 2026-12-06 live Rust verification and a direct signature probe, so it is not the default |

---

## 4. Cryptographic Signing & Verification Keys

- **Founder Public Verifying Key (Ed25519, hex):**
  ```text
  8ce30edaeffa964ceef9b90fd3b72d9f7f6ad06a86d279a1cf8be947f540deb0
  ```
  This public key is embedded in `public_key_hex` of every Phase II `manifest.json` (`haec_v2_*`) and `results/checkpoints/identity_prior.signed.json`.
- **Private Signing Key (`results/founder_private/founder_ed25519.hex`):**
  **Intentionally excluded from Git (`.gitignore`).**
  - On a freshly cloned repo without `results/founder_private/founder_ed25519.hex`, `haec-harness` still loads `haec_v2_m6_final` and enforces full SHA-256 verification of both `model.bf16.safetensors` and `tokenizer.json`.
  - If you want to run new training/signing rounds (`marrow phase2-stage-*` or `marrow gestation`) locally, generate a fresh local 32-byte random Ed25519 key:
    ```bash
    mkdir -p results/founder_private
    chmod 700 results/founder_private
    head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > results/founder_private/founder_ed25519.hex
    chmod 600 results/founder_private/founder_ed25519.hex
    ```
  - **Key-handling refactor (done):** [`REFACTORING.md#p0-1`](../REFACTORING.md#p0-1-harness-reads-the-private-ed25519-signing-key-just-to-derive-the-public-verifying-key) decoupled runtime verification from the private key file; the harness now resolves the public verifying key directly.
