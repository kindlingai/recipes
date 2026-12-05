# Agent Notes
- Native Tessera (`tesserax`) CUDA binary recipe (requires `kindlingai/tessera` `main` `723f6c7+` / `v0.5.11+`, including PRs #1682, #1683, #1684, #1686, #1687, #1688, #1691).
- Zero environment variables required: `int4_512` NoPE MLA KV, register-tiled KDA `fast_delta_rows`, `GroupIndex` tensor-core scorer, host-backed landmark prefix checkpoints, and adaptive `DFlash2` speculation are all built in.
- Keep EXLR8 `bit201-k4sh` + `head_dtype = mxfp8` + `bf16` compute/activations + full `1M` per-chat context (`--max-model-len 1048576`) + `1.31M` resident INT4 KV (`--kv-cache-tokens 1310720 --slots 4`) + `DFlash2` (`--spec-adaptive`) synchronized with `kindling.json` and `recipe.toml`.
- Keep default `max_batch_rows = 2048` and `allow_weight_streaming = false`: halving `max_batch_rows` to `1024` drops cold prefill ~13–15%, and enabling `allow_weight_streaming` for a `2M` pool drops decode/concurrency/prefill ~8–14%.
