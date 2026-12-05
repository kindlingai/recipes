# Agent Notes
- Native Tessera (`tesserax`) CUDA binary recipe (requires `kindlingai/tessera` `main` `c084bbbd+`, including PRs #2092 picked_bf16 cost fix and #2094 register-pipelined 512-elem MXFP8 picked decode).
- Zero environment variables required: pass `--recipe .` so `recipe.toml` applies the GB10 `[lower]` overrides (`barred = ["cuda_mxfp8_decode"]`, `rows=1..1` `fast_gemv_mxfp8`/`delta` shapes, and `cuda_picked_bf16:max_rows = 128`).
- Keep `Qwen/Qwen4-35B-A3B` BF16 + `--weight-dtype mxfp8` + `[lower] compute = "bf16"` + `2M` FP8 KV (`--kv-cache-tokens 2097152 --slots 8 --max-batch-rows 1024 --reuse-prefix`) synchronized with `kindling.json` and `recipe.toml`.
- Stateful prefix reuse now works cleanly both with and without `--mtp 5 --spec-adaptive` (`0.17–0.18 s` cached 32K TTFT).
- Uses `67 GiB` (`74 GiB` at boot / `79 GiB` post-128K needle with `--mtp 5`) of `123 GiB` usable unified RAM on DGX Spark, leaving `44–56 GiB` available for OS + mmap PLE n-gram page cache.
