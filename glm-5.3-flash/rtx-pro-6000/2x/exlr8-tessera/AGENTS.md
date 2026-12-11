# Agent Notes

- Native Tessera (`tesserax`) TP=2 CUDA binary recipe for 2× NVIDIA RTX PRO 6000 Blackwell (192 GB total VRAM, `sm_120`, 300 W stock TDP) over direct GPU P2P using the new `kindlingai/glm-5.3-flash-exlr8-mxfp8d-k6sh` weights (`k4-k6sh` default, `bit349` profile for 2M FP8 KV).
- Requires `kindlingai/tessera` `>=0.7.0` (`v0.7.0` `99820fc1+`, supporting `cuda_mxfp8_decode` shapes and exact 0-TV `spec:suffix_max`/`gumbel_coupled`/`draft_temp_cap` speculative decoding).
- Boot both ranks with `CUDA_VISIBLE_DEVICES=0,1` and `TESSERA_DEVICE=0` / `TESSERA_DEVICE=1` so direct GPU P2P works cleanly across both cards; zero other environment variables are needed. Verify readiness with `curl -sf http://127.0.0.1:8100/health`.
- Keep `sum_wire = "bf16"` (not `fp8`): FP8 all-reduce wire degrades 2K full-vocab KL, while BF16 wire preserves `0.05099` overall / `0.03671` in-mix KL on `k4-k6sh`.
- Keep all `[lower] shape` entries (`ranks:own_rows = 32`, `fast_group_index:pool_min_blocks = 8`, `p2p_sum:{grid=64, collect_grid=64, threads=512}`, `cuda_mxfp8_decode:{narrow_max_n=768, narrow8_max_n=1536, evict=1}`, and `spec:{suffix_max=64, suffix_min=4, suffix_bypass=6, gumbel_coupled=1, draft_temp_cap=400}`) and keep `recipe.toml`, `kindling.json`, `README.md`, `docs/card.png`, and `docs/performance-overview.png` synchronized.
