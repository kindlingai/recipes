# Agent Notes
- Native Tessera (`tesserax`) Metal binary recipe for 24 GB Apple Silicon Macs (Mac mini M4, MacBook Pro 24 GB); no Docker image required. Requires `kindlingai/tessera` `>=0.6.4` (`tesserax-darwin-arm64`) for single-file v4 `.safetensors` manifests (`@161790ba2d977a2e954fbef3b63a50f693418761`); `tessera.bytes` was sized on `v0.5.7` (`21fe40bd`).
- `manifest = "k2"` fetches only the 2 bpw routed experts alongside shared `dense/` and `ple/` (~57.5 GB on internal Apple SSD).
- Keep `head_dtype = "q4_0"`, `kv_dtype = "fp8"`, `max_model_len = 131072`, `kv_cache_tokens = 131072`, `slots = 2`, `max_batch_rows = 512`, and omit `--mtp` so `need` stays at `17.13 GB` <= `19.07 GB` stock 24 GB Metal working set.
- `tessera.bytes` (`17127611904`, 17.13 GB) is directly measured via `tesserax v0.5.7 size` on Apple Silicon Metal. Keep `recipe.toml`, `.env.example`, and `kindling.json` synchronized.
