# Agent Notes
- Native Tessera (`tesserax`) CUDA binary recipe targeting stock **`tesserax >=0.7.2`** (`e798c2714c015e7439565c445de73d67eaf764f3`) on 1× NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121a`).
- Zero environment variables and zero legacy `sm_121` kernel overrides required: pass `--recipe .` so `recipe.toml` applies `weight_dtype = "mxfp8"`, `head_dtype = "int4_g32"`, `[lower] compute = "bf16"` (never set `[lower.pins] activations = "bf16"` on Qwen4), pinned DFlash2 drafter (`[weights].extra`), `["spec:suffix_max", 128]`, `3.0M` FP8 KV (`slots = 16`, `max_batch_rows = 4096`), `guided = true`, and phase-aware `sampling_defaults = "model"` (`T=0.8`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.05`).
- Optional `--profile kv6m` enables `6.0M` NVFP4 KV (`kv_dtype = "nvfp4"`, `kv_cache_tokens = 6291456`) across 16 slots (`26.2 GiB` min `MemAvailable`, exact 248K FP64 KL `0.04809` vs `0.04288` default).
- Keep `Qwen/Qwen4-35B-A3B@c06f0c19d9411aba77f8d5948f69ae825c7161cb` and `kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4@ec4c13c2345b646b92a2dcff0f6715f6da517fb8` synchronized across `recipe.toml`, `kindling.json`, `README.md`, and `.env.example`.
- Verified `238/238` kernels at `0/0 B` register spills via `tesserax check-kernels --arch sm_121 --ptxas /usr/local/cuda-13.0/bin/ptxas --max-spills 0`.
- Uses `~73.2 GiB` sized (`35.3 GiB` min `MemAvailable` under full `bench.py`, `30.4 GiB` under RealMark); keep the checkpoint on local NVMe for mmap PLE page cache.
- Health/readiness check: `curl -sf http://127.0.0.1:8100/v1/models` (expects `"id": "qwen4-35b-a3b"`).
- Separate from the EXLR8 k4 recipe in `../exlr8-tessera/` — this recipe serves directly from the official unmodified BF16 checkpoint via load-time MXFP8 repacking.
