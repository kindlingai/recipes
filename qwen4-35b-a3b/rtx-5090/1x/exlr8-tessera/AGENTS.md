# Agent Notes
- Native Tessera (`tesserax`) CUDA binary recipe for 1x NVIDIA RTX 5090 (32 GB, Blackwell `sm_120`); requires `kindlingai/tessera` `v0.5.7` (`21fe40bd`) or later.
- Uses `manifest = "k4"` with Blackwell `weight_dtype = "mxfp8"`, `head_dtype = "int4_g32"`, `[lower] compute = "bf16"`, `kv_dtype = "fp8"`, `262144` max context, `524288` pooled KV tokens, and `4` slots.
- `tessera.bytes` (`27120139776`, 27.12 GB / 25.26 GiB) is discrete CUDA `weights + kv + scratch` from `tesserax v0.5.7 size`. With `--mtp 2 --kv-cache-tokens 262144`, discrete need is `27.09 GB` (`25.23 GiB`). Keep `recipe.toml`, `.env.example`, and `kindling.json` synchronized.
