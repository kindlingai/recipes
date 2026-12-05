# Agent Notes
- Native Tessera (`tesserax`) CUDA binary recipe (requires `kindlingai/tessera` `main` `6a831ab6+` / `v0.5.11+`, including PRs #1682, #1683, #1684, #1686, #1687, #1688, #1691).
- Zero environment variables required: `int4_512` NoPE MLA KV, register-tiled KDA `fast_delta_rows`, `GroupIndex` tensor-core scorer, host-backed landmark prefix checkpoints, and adaptive `DFlash2` speculation are all built in.
- Keep EXLR8 `bit201-k4sh` + `head_dtype = mxfp8` + `bf16` compute/activations + `1M` INT4 KV (`--kv-cache-tokens 1000000 --max-model-len 262144 --slots 4`) + `DFlash2` (`--spec-adaptive`) synchronized with `kindling.json` and `recipe.toml`.
- Higher-bpw manifests (`bit248-opt`, `k3-k4sh`) exceed 96 GB resident VRAM and require host weight streaming.
