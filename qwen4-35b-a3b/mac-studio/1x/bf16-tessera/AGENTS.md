# Agent Notes
- Native Tessera (`tesserax`) Metal 4 binary recipe for 128–256 GB Mac Studio (Apple M2/M3/M4/M5 Ultra or 128 GB Max); no Docker image required. Requires `kindlingai/tessera` with Metal 4 `tensor_mm_metal`, grouped `moe_metal_tx_bf16`, parallel `qsa_keys_metal`, and 32-col `delta_metal` (`098a7c1d+`).
- Keeps 99.3% of official `Qwen/Qwen4-35B-A3B` weights in pure BF16 (transformer, all 256 MoE experts, vision, PLE) and repacks only `lm_head` to block-32 `mxfp8` (`--head-dtype mxfp8`, `0.51 GB`), cutting single-stream decode latency nearly in half (`43.8 -> 77.7–80.7 tok/s`) with lossless 8-bit FP head precision.
- `tessera.bytes` (`97535911424`, 97.54 GB) is directly measured via `tesserax size` on Apple M5 Ultra Metal (`1M` BF16 KV, `8` slots, `max_batch_rows = 2048`), fitting 128 GB Mac Studio (`<= 103.08 GB`) and leaving `160+ GB` headroom on 256 GB M5 Ultra.
- Pass `--profile mtp` for native adaptive MTP-3 (`102.71 GB` total, `1M` BF16 KV, prefix reuse active, `121.6` code / `148.7` structured tok/s).
- Keep `recipe.toml`, `.env.example`, and `kindling.json` synchronized.
