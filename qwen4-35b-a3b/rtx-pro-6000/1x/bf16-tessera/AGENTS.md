# Agent Notes
- Native Tessera (`tesserax`) CUDA binary recipe targeting stock **`tesserax >=0.6.4`** (`2c2d9771ce6d298d34c3fbbe3187a43de88754a0`).
- Zero environment variables required: pass `--recipe .` so `recipe.toml` applies the 23 `,chip=sm_120`-scoped `[lower]` launch knobs, `barred = ["cuda_mxfp8_decode"]`, `head_dtype = "int4_g32"`, native `mtp = 3`, `guided = true`, and phase-aware `sampling_defaults = "model"` (`T=0.7`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.1`).
- Keep `Qwen/Qwen4-35B-A3B@c06f0c19d9411aba77f8d5948f69ae825c7161cb` BF16 + `weight_dtype = "mxfp8"` + `head_dtype = "int4_g32"` + `[lower] compute = "bf16"` + `3.5M` FP8 KV (`kv_cache_tokens = 3670016`, `slots = 8`, `max_batch_rows = 1024`, `reuse_prefix = true`, `mtp = 3`) synchronized across `recipe.toml`, `kindling.json`, and `README.md`.
- For non-MTP `4M` FP8 KV serving (`218.0` code / `8,843` 128K prefill), override with `--mtp 0 --kv-cache-tokens 4194304`.
- All 23 `[lower].shape` overrides are chip-scoped with `,chip=sm_120` and verified at `0/0 B` register spills via `tesserax check-kernels --arch sm_120a --max-spills 0`.
- Keep the checkpoint on local NVMe with >= 64 GB free host RAM so the 38.2 GiB sharded PLE n-gram table stays warm in page cache.
