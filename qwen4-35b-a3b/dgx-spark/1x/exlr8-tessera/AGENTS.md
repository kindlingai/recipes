# Agent Notes
- Native Tessera (`tesserax`) CUDA binary recipe for 1x NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121a`); requires `kindlingai/tessera` `v0.5.7` (`21fe40bd`) or later (PR `#1892` fixes native Qwen4 EXLR8 MTP); the published numbers are from `main` `272e700c` (`v0.5.12` + #2013).
- `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` is a multi-manifest EXLR8 v4 release (`k2`, `k3`, `k4`); keep `manifest = "k4"` set in `recipe.toml` so `tesserax` fetches only the `k4` expert shards alongside shared `dense/` and host-resident `ple/` (~65.5 GB on disk).
- `weight_dtype = "mxfp8"` is tuned for Blackwell (`sm_120+` / `sm_121a`). Keep `recipe.toml`, `.env.example`, and `kindling.json` synchronized.
- `tessera.bytes` (`48217391616`, 48.22 GB / 44.91 GiB) is `need` from `tesserax size` with the INT4 head on `main` `272e700c` (including 1.02 GB integrated `load_copy`), leaving ~72 GiB unified RAM for Linux and the 40.96 GB (`38.15 GiB`) mmap PLE table.
