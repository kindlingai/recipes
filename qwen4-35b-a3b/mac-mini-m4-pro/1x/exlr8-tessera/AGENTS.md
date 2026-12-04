# Agent Notes
- Native Tessera (`tesserax`) Metal binary recipe for 32-48 GB Apple Silicon Macs (Mac mini M4 Pro, MacBook Pro 32/36/48 GB); no Docker image required. Requires `kindlingai/tessera` `v0.5.7` (`21fe40bd`) or later (`tesserax-darwin-arm64`).
- `manifest = "k3"` fetches only the 3 bpw routed experts alongside shared `dense/` and `ple/` (~61.5 GB on internal Apple SSD).
- `tessera.bytes` (`22798032384`, 22.80 GB) is directly measured via `tesserax v0.5.7 size` on Apple M2 Max 32 GB (`fits: true`, `+4.00 GB` headroom inside 26.80 GB Metal working set). Optional `--mtp 2` at 128K/4 slots needs `24.13 GB` (`fits: true`, `+2.67 GB` headroom on 32 GB).
- Keep `recipe.toml`, `.env.example`, and `kindling.json` synchronized.
