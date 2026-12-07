# Agent Notes
- Native Tessera (`tesserax`) CUDA binary recipe for 1x 16 GB NVIDIA RTX GPU (RTX 4080 / 4080 Super / 5080 / 5070 Ti / 4060 Ti 16GB / 5060 Ti 16GB); requires `kindlingai/tessera` `>=0.6.0` (`3b4767216`, `>=0.6.3` for `think_temperature`) for `sampling_defaults = "model"` (applying `T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` when omitted).
- Uses `manifest = "k2"`, `head_dtype = "int4_g32"`, `max_batch_rows = 512`, `slots = 1`, `128K` (`131072`) FP8 KV, and omits `--mtp` so total discrete VRAM stays at `15.91 GB` (`14.82 GiB`, ~`15.55 GiB` est. live on a dedicated 16 GiB GPU).
- Do NOT add `weight_dtype = "mxfp8"` (keep safe for Ada/Ampere 16 GB cards) or `--dtype :store=bf16` (crashes `< sm_120` on `v0.5.7`).
- `tessera.bytes` (`15910108672`, 15.91 GB / 14.82 GiB) is discrete CUDA `weights + kv + scratch` from `tesserax v0.5.7 size`. Keep `recipe.toml`, `.env.example`, and `kindling.json` synchronized.
