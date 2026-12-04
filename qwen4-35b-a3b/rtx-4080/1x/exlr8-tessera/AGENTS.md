# Agent Notes
- Native Tessera (`tesserax`) CUDA binary recipe for 1x 16 GB NVIDIA RTX GPU (RTX 4080 / 4080 Super / 5080 / 5070 Ti / 4060 Ti 16GB / 5060 Ti 16GB); requires `kindlingai/tessera` `v0.5.7` (`21fe40bd`) or later.
- Uses `manifest = "k2"`, `head_dtype = "int4_g32"`, `max_batch_rows = 512`, `slots = 1`, `32K` FP8 KV, and omits `--mtp` so total discrete VRAM stays at `14.78 GB` (`13.76 GiB`).
- Do NOT add `weight_dtype = "mxfp8"` (keep safe for Ada/Ampere 16 GB cards) or `--dtype :store=bf16` (crashes `< sm_120` on `v0.5.7`).
- `tessera.bytes` (`14776460800`, 14.78 GB / 13.76 GiB) is discrete CUDA `weights + kv + scratch` from `tesserax v0.5.7 size`. Keep `recipe.toml`, `.env.example`, and `kindling.json` synchronized.
