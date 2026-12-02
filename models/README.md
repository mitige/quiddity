# External GGUF Expert Models (`models/`)

This directory stores the local GGUF expert models served by `haec-harness`'s loopback Vulkan `llama-server` router:

- `Qwen3.8-4B-Q4_K_M.gguf` (`2.59 GiB`) — Fast English & reasoning expert
- `Qwen3.8-9B-Q4_K_M.gguf` (`5.38 GiB`) — Deep Rust, systems, logic & `<err>` repair expert

These multi-gigabyte binary files are excluded from Git (`.gitignore`). Fetch and SHA-256 verify them automatically from Hugging Face by running from the repository root:

```bash
./scripts/fetch-models.sh --gguf
```

If this directory is empty, `haec-harness` still boots cleanly and falls back to standalone `haec-s2` (40.6M CUDA BF16).

See [`docs/MODELS.md`](../docs/MODELS.md) for the complete model & custom checkpoint inventory, checksums, and VRAM guidance.
