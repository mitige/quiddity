# quiddity v1.1.0

This release packages the verified Quiddity native checkpoint, a measured stable MoE configuration, the Vast RSI scaling changes, and NixOS x86_64 binaries. It does not claim a validated RSI improvement or Gemini/Mythos-equivalent capability.

## Model selection

`haec_v2_rsi_vast_verified` contains the signed 40,610,305-parameter `haec-S2` BF16 checkpoint selected after the 2026-12-06 Vast.ai run. Six standard generations and one K=32/B=512 generation produced no accepted candidate checkpoint. The scaled candidate recorded Rust `0/36`, English `2/48` versus control `1/48`, so the preserved signed fallback remains the selected model.

- Model SHA-256: `b38c3fcadfca4a080a485f4acc4ba4cee26bf203463a7cbaed967fe62ab41213`
- Tokenizer SHA-256: `39b4ce7a2bdaec0f845b9db241ab00998aded0f8aa30e039c86f3657027d39d9`
- Local Ed25519 verification: passed
- Final remote/local backup hash comparison: passed
- Vast.ai instance: stopped with `$0.2482652610000038` remaining; remote disk preserved

See [the complete RSI run report](RSI_VAST_2026-12-06.md) for the generation table and audit limits.

## Native and MoE runtime

Both native generation and the MoE neural probe load the same signed BF16 checkpoint. `run-harness.sh` selects the release alias when installed and retains the byte-identical `haec_v2_m6_final` default otherwise. `HAEC_CHECKPOINT` can select another discovered checkpoint and rejects unknown names.

The stable MoE pair is Qwen3.8-4B plus Qwen3.8-9B. Verification on the release host:

- 53 harness unit/integration tests passed with warnings denied; one live GPU test was ignored in that run.
- The deterministic live gate passed with exact `Qwen3.8-9B-Q4_K_M` status asserted: signed native generation, MoE routing, and rustc/Pulley Rust verification. The code gate uses greedy decoding, no RAG for that turn, 256 output tokens, and Adaptive repair.
- A separate stochastic RAG-augmented stable-expert attempt failed verification. Its log is included; the deterministic pass is not a reliability guarantee.
- Qwen4-9B-Preview produced no Rust code block under the same deterministic gate and also failed a direct `llama-cli` signature probe. It is never selected automatically: `HAEC_DEEP_MODEL=Qwen4-9B-Preview` is required, even when it is the only 9B-class file.

The root flake pins llama.cpp b12973 at commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523` for optional `qwen4exp` support. The Qwen GGUFs are not bundled; `./scripts/fetch-models.sh` downloads them from Hugging Face with pinned SHA-256 values.

## Assets

- `quiddity-v1.1.0-x86_64-nixos.tar.gz`: `marrow`, `haec-harness`, `cradle-test`, the selected checkpoint, runtime data, launchers, and the pinned flake. The launchers use `nix develop` to materialize the exact runtime before executing the bundled binaries. Nix and a compatible NVIDIA driver are required; these are not distribution-independent static binaries.
- `quiddity-v1.1.0-haec_v2_rsi_vast_verified.tar.gz`: the signed checkpoint trio and its verification notes.
- `quiddity-v1.1.0-validation.tar.gz`: raw unit, stable-live, Qwen4-live, direct-probe, and stochastic-RAG logs with commands and observed exit statuses.
- `SHA256SUMS`: hashes for the release assets.

No founder signing key, personal chat session, episodic memory, transient Rust build tree, or experimental rejected checkpoint is included.

## Run the NixOS binary bundle

```bash
sha256sum -c SHA256SUMS
tar -xzf quiddity-v1.1.0-x86_64-nixos.tar.gz
cd quiddity-v1.1.0-x86_64-nixos
nix-shell -p curl --run './scripts/fetch-models.sh --gguf'  # optional stable MoE experts
./run-harness.sh                       # materializes the pinned runtime, then starts human
# Other entry points: ./run-marrow.sh --help and ./run-cradle-test.sh
```

To install the model-only archive into a source checkout, extract it and copy `haec_v2_rsi_vast_verified/` into `results/checkpoints/` without overwriting another checkpoint. The source checkout already contains byte-identical weights at `haec_v2_m6_final`.

Reproduce both archives from a clean commit with `./scripts/package-release.sh v1.1.0`.

## Source build

```bash
nix develop --command bash -lc '
  cargo test --locked --release -p haec-harness
  cargo build --locked --release -p marrow-cli -p cradle -p haec-harness
'

nix-shell -p curl --run './scripts/fetch-models.sh --gguf'
./run-harness.sh
```

The live native+MoE gate is:

```bash
HAEC_CHECKPOINT=haec_v2_rsi_vast_verified nix develop --command \
  cargo test --locked --release -p haec-harness \
  boots_selected_signed_checkpoint_and_streams_pure_and_moe \
  -- --ignored --nocapture --test-threads=1
```
