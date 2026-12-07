# Agent Notes
- Native Tessera (`tesserax`) Metal binary recipe for 16 GB Apple Silicon Macs (Mac mini M4 16 GB, MacBook Pro M2/M3/M4 16 GB, MacBook Air 16 GB); no Docker image required. Requires `kindlingai/tessera` with `qwen4_exp` `host_embed`, `--vision-path off|auto`, and 2-lanes-per-block `BM_INT4_G32` Metal support (`9654b4ec` / `>=0.6.1`, `tesserax-darwin-arm64`).
- `manifest = "k2"` fetches only the 2 bpw routed experts alongside shared `dense/` and `ple/` (~57.5 GB on internal Apple SSD).
- Do NOT set `[lower] compute = "bf16"` — Apple M2 (`applegpu_g14g`) has `msl_bfloat = false`. All kernels in this recipe (`block_metal`, `picked_trellis_metal`, `mm_metal`, `lanes_metal`) run without `msl_bfloat`.
- Keep `weight_dtype = "int4_g32"`, `head_dtype = "q4_0"`, `kv_dtype = "fp8"`, `vision_path = "off"`, `max_batch_rows = 256`, and host-streamed `embed_tokens` (enabled by default in `qwen4_exp`) so `need` stays at `11.06 GB` (`10.31 GiB`) <= `11.45 GB` (`10.67 GiB`) stock 16 GB Metal working set.
- Profiles in `recipe.toml`: `--profile compact` (`10.60 GB`, 32K FP8 KV, 1 slot) for heavier laptop multitasking; `--profile vision` (`11.29 GB`, 16K FP8 KV, 1 slot, full BF16 ViT vision).
- `tessera.bytes` (`11064995328`, 11.06 GB) is directly measured via `tesserax size` on Apple Silicon Metal. Keep `recipe.toml`, `.env.example`, and `kindling.json` synchronized.
