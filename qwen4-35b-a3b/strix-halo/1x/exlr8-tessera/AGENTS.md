# Agent Notes
- Native Tessera (`tesserax`) ROCm binary recipe for 1x AMD Strix Halo (Ryzen AI Max+ 395, Radeon 8060S, `gfx1151`, 128 GB unified memory); no Docker image required.
- The Linux x86_64 `tesserax` binary holds the ROCm backend; the host needs ROCm (`/opt/rocm/lib/libamdhip64.so`) and `/dev/kfd` + `/dev/dri` access (`video` and `render` groups).
- Mirrors the 1x DGX Spark 128 GB EXLR8 `k4` + DFlash2 + `2M` FP8 KV (`8` slots) recipe (`kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4@161790ba`, `--profile small` `@1466d791`, DFlash2 `@ec4c13c2`), omitting `sm_121` CUDA knobs and Blackwell `mxfp8` repacking in favor of native BF16 dense linears and `head_dtype = "int4_g32"`.
- Currently `status: "experimental"` with an estimated `tessera.bytes` (`50500000000`). Update `tessera.bytes` from on-box `tesserax --recipe . size` and add `bench/bench.py` measurements before promoting to `stable`.
- Keep `recipe.toml`, `.env.example`, and `kindling.json` synchronized.
