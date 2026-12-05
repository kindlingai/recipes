# Agent Notes
- Native Tessera (`tesserax`) CUDA binary recipe (requires `kindlingai/tessera` `main` `d99df69+`, including PRs #2092 picked_bf16 cost fix, #2094 register-pipelined 512-elem MXFP8 picked decode, #1993 fused multi-row conv+SiLU+RMS, #2105 radix QSA top-k, #2107 kept MTP plan reuse, and #2113 >=512K fast_qsa_tc).
- Zero environment variables required: pass `--recipe .` so `recipe.toml` applies the `sm_120a` `[lower]` overrides (`barred = ["cuda_mxfp8_decode"]` and `cuda_picked_bf16:max_rows = 128`).
- Keep `Qwen/Qwen4-35B-A3B` BF16 + `--weight-dtype mxfp8` + `[lower] compute = "bf16"` + `4M` FP8 KV (`--kv-cache-tokens 4194304 --slots 8 --max-batch-rows 1024 --reuse-prefix`) synchronized with `kindling.json` and `recipe.toml`.
- Stateful prefix reuse now works cleanly both with and without `--mtp 5 --spec-adaptive` (`0.17–0.18 s` cached 128K TTFT).
- Keep the checkpoint on local NVMe with >= 64 GB free host RAM so the 38.2 GiB sharded PLE n-gram table stays warm in page cache.
