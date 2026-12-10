# Agent Notes

- Native Tessera (`tesserax`) TP=2 CUDA binary recipe for 2× NVIDIA RTX PRO 6000 Blackwell (192 GB total VRAM, `sm_120`, 300 W stock TDP) over direct GPU P2P.
- Requires `kindlingai/tessera` `main` `8671a46a+` (`>=0.6.8`, including fused mHC `#2741`, fused BF16 narrow RMS `#2742`, coalesced P2P peer polls `#2697`, and F32 fused-cast MoE down `#2743`).
- Boot both ranks with `CUDA_VISIBLE_DEVICES=0,1` and `TESSERA_DEVICE=0` / `TESSERA_DEVICE=1` so direct GPU P2P works cleanly across both cards; zero other environment variables are needed.
- Keep `sum_wire = "bf16"` (not `fp8`): FP8 all-reduce wire degrades 2K full-vocab KL by `+0.00654` (`0.05824 -> 0.06478`) while BF16 wire preserves `0.05824` overall / `0.04474` in-mix KL.
- Keep `[lower] shape` (`ranks:own_rows = 32`, `fast_group_index:pool_min_blocks = 8`, `p2p_sum:grid = 64`, `p2p_sum:collect_grid = 64`, `p2p_sum:threads = 512`) and `recipe.toml`, `kindling.json`, `README.md`, and `docs/card.png` synchronized.
