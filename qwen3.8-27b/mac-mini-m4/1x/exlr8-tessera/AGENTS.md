# Agent Notes
- Native Tessera Metal binary recipe for Apple Silicon Mac mini (M4, 24 GB) — no Docker image required.
- Keep EXLR8 `bit235`, `int4_g32` head, FP8 KV, `262144` context, `4` slots, and `--mtp 7 --spec-adaptive` flags synchronized with `kindling.json` and `recipe.toml`.
- BF16 vision (`dense/exlr8-extra-vision.safetensors`) is on by default and needs `kindlingai/tessera` `v0.4.16+` (`#1377`). `tesserax --recipe` / `hf:` Hub fetch skips tower files in `v0.4.16`; use `hf download` for vision.
