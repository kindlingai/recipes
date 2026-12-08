# Agent Notes
- Native Tessera (`tesserax`) CUDA binary recipe targeting stock **`tesserax >=0.6.4`** (`2c2d9771ce6d298d34c3fbbe3187a43de88754a0`) on 1× NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121a`).
- Zero environment variables required: pass `--recipe .` so `recipe.toml` applies the 37 `,chip=sm_121`-scoped `[lower]` launch knobs, `head_dtype = "int4_g32"`, native `mtp = 3`, `guided = true`, and phase-aware `sampling_defaults = "model"` (`T=0.7`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.05`).
- Keep `Qwen/Qwen4-35B-A3B@c06f0c19d9411aba77f8d5948f69ae825c7161cb` BF16 + `weight_dtype = "mxfp8"` + `head_dtype = "int4_g32"` + `[lower] compute = "bf16"` + `2M` FP8 KV (`kv_cache_tokens = 2097152`, `slots = 8`, `max_batch_rows = 1024`, `reuse_prefix = true`, `mtp = 3`) synchronized across `recipe.toml`, `kindling.json`, and `README.md`.
- All 37 `[lower].shape` overrides are chip-scoped with `,chip=sm_121` and verified at `0/0 B` register spills via `tesserax check-kernels --arch sm_121a --ptxas ... --max-spills 0`.
- Uses `~73–77 / 123 GiB` unified RAM (`46–50 GiB` available for OS + mmap PLE n-gram page cache); keep the checkpoint on local NVMe.
- Separate from the EXLR8 k4 recipe in `../exlr8-tessera/` — this recipe serves directly from the official unmodified BF16 checkpoint via load-time MXFP8 repacking.
