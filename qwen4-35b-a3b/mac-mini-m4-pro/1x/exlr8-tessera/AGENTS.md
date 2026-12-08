# Agent Notes
- Native Tessera (`tesserax`) Metal binary recipe for 32-48 GB Apple Silicon Macs (Mac mini M4 Pro, MacBook Pro 32/36/48 GB); no Docker image required. Requires `kindlingai/tessera` `v0.6.4` (`2c2d9771`) or later; benchmarked on `v0.6.5` (`77396b67`); binary `tesserax-darwin-arm64`.
- `manifest = "k3"` fetches only the 3 bpw routed experts alongside shared `dense/` and `ple/` (~61.8 GB on internal Apple SSD).
- `tessera.bytes` (`21283790336`, 21.28 GB) is measured via `tesserax v0.6.5 size` on a Mac mini M4 Pro for the weight-identical v4 `k3` snapshot (`@161790ba`); against the 26.80 GB Metal working set of a 32 GB Mac that leaves `+5.52 GB` headroom. Optional `--mtp 2` at 128K/4 slots needs `23.27 GB` (`+3.53 GB` on 32 GB).
- Speed numbers in `kindling.json` come from gr8 `bench/bench.py` on a 64 GB Mac mini M4 Pro serving this `recipe.toml` unchanged.
- Keep `recipe.toml`, `.env.example`, and `kindling.json` synchronized.
