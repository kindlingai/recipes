# Agent Notes
- Native Tessera (`tesserax`) CUDA binary recipe for 1x 24 GB NVIDIA RTX GPU (RTX 3090 / 3090 Ti `sm_86`, RTX 4090 `sm_89`); requires `kindlingai/tessera` `v0.5.7` (`21fe40bd`) or later.
- Do NOT add `weight_dtype = "mxfp8"` (Blackwell `sm_120+` only) or `--dtype :store=bf16` (crashes `< sm_120` until PR `#1927` ships in a Tessera release) to this recipe.
- `manifest = "k3"` tells `tesserax` to download only `k3` experts + shared `dense/` + host-resident `ple/` (~61.5 GB on disk). Switch to `manifest = "k2"` if you need extra VRAM headroom for longer contexts or higher concurrency.
- `tessera.bytes` (`19530350080`, 19.53 GB / 18.19 GiB) is discrete CUDA `weights + kv + scratch` from `tesserax v0.5.7 size`; live `nvidia-smi` VRAM on RTX 3090 is `18.38-18.89 GiB` non-MTP and `21.91 GiB` with `--mtp 2` (`16K`, `4` slots). Keep `recipe.toml`, `.env.example`, and `kindling.json` synchronized.
