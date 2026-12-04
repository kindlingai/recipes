# Agent Notes
- Native Tessera (`tesserax`) Metal binary recipe for 64-128 GB Apple Silicon Macs (Mac Studio, MacBook Pro 64/96/128 GB); no Docker image required. Requires `kindlingai/tessera` `v0.5.7` (`21fe40bd`) or later (`tesserax-darwin-arm64`).
- `manifest = "k4"` fetches only the 4 bpw routed experts alongside shared `dense/` and `ple/` (~65.5 GB on internal Apple SSD).
- `tessera.bytes` (`41939983872`, 41.94 GB) is directly measured via `tesserax v0.5.7 size` on Apple Silicon Metal. Intentionally exceeds the 38.65 GB working set of 48 GB Macs so 48 GB Macs stay on `k3` (`mac-mini-m4-pro`) while 64-128 GB Macs automatically select `k4`.
- Keep `recipe.toml`, `.env.example`, and `kindling.json` synchronized.
