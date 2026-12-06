# External GGUF Expert Models (`models/`)

`haec-harness` serves these local files through its loopback Vulkan `llama-server` router. The default pair is:

- `Qwen3.8-4B-Q4_K_M.gguf` (`2.59 GiB`) — fast English and reasoning expert.
- `Qwen3.8-9B-Q4_K_M.gguf` (`5.38 GiB`) — stable deep Rust, systems, logic, and `<err>` repair expert.

Fetch and SHA-256 verify them from the repository root:

```bash
./scripts/fetch-models.sh --gguf
```

## Optional Qwen4 preview

`Qwen4-9B-Preview.gguf` (`3.05 GiB`, 3,270,983,104 bytes) is available as an experimental alternative:

```bash
./scripts/fetch-models.sh --qwen4-preview
HAEC_DEEP_MODEL=Qwen4-9B-Preview ./run-harness.sh
```

It requires llama.cpp **b12973+** (`qwen4exp`). The root flake pins official build `b12973` (`59b716523f1ba73be12a9f0f51eb4c072b7fa523`). When stable and preview 9B files are both present, the stable model wins by default; `HAEC_DEEP_MODEL` selects a reported model ID explicitly.

On 2026-12-06, Qwen4 Preview loaded and routed successfully but produced no Rust code block under the deterministic live gate and failed an earlier malformed-Rust verification attempt. A direct `llama-cli` probe also produced an incorrect Rust signature. It therefore remains opt-in rather than replacing the stable expert. This is a measured result for the tested prompts, not a general benchmark ranking.

If this directory is empty, `haec-harness` boots without the external experts and uses standalone `haec-s2` (40.6M CUDA BF16). See [`docs/MODELS.md`](../docs/MODELS.md) for exact checksums and the custom checkpoint inventory.
