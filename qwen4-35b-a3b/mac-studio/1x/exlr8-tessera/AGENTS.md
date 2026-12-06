# Agent Notes
- Native Tessera (`tesserax`) Metal 4 binary recipe for 64–256 GB Apple Silicon Macs (Mac Studio, MacBook Pro 64/96/128/256 GB); no Docker image required. Requires `kindlingai/tessera` with Metal 4 `tensor_mm_metal`, `mul1` split-K `picked_trellis_metal`, parallel `qsa_keys_metal`, and 32-col `delta_metal` (`098a7c1d+`).
- `manifest = "k4"` fetches only the 4 bpw routed experts alongside shared `dense/` and `ple/` (~65.5 GB on internal Apple SSD).
- `tessera.bytes` (`49566375424`, 49.57 GB) is directly measured via `tesserax size` on Apple M5 Ultra Metal (`1M` BF16 KV, `max_batch_rows = 2048`, 4 slots), fitting 64 GB Macs (`<= 51.54 GB`) while keeping the 40.96 GB PLE table warm in OS page cache on 96–256 GB Macs.
- `[lower] shape` scopes `picked_trellis_metal:dec_splits = 8` with `,chip=applegpu_g17d` so only 80-core M5 Ultra uses 8-way split-K while M2/M3/M4 Macs keep default adaptive split-K.
- Pass `--profile mtp` for native adaptive MTP-3 (`1M` FP8 KV, `41.45 GB` total, prefix reuse active).
- Keep `recipe.toml`, `.env.example`, and `kindling.json` synchronized.
