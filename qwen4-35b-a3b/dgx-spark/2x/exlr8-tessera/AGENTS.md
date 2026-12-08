# AGENTS.md

- Keep `recipe.toml`, `kindling.json`, `README.md`, and `docs/card.png` synchronized on the exact pinned commit SHA of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4`, manifest `k4`, native `mtp`, `tesserax size` bytes, `[lower].shape` overrides, and `[config."generation_config.json"]` sampling defaults.
- Use `EXLR8` naming only across all public text (no internal codenames, no em-dashes, no private hostnames or paths).
- Run `python3 tools/check_pin.py --strict`, `python3 tools/lint_recipe.py`, `python3 tools/card.py qwen4-35b-a3b/dgx-spark/2x/exlr8-tessera`, and `python3 tools/build_index.py --summary /dev/null` (then restore root generated files) before opening or updating any PR.
