# AGENTS.md

- Keep `recipe.toml`, `kindling.json`, `README.md`, and `docs/card.png` synchronized on the exact pinned commit SHA of `kindlingai/glm-5.3-flash-exlr8-k2-k3-k4` (`ed2df048741ed387a9be5d43723057c843a3bcfd`), `incoai/GLM-5.3-Flash-DFlash2` (`6cc6c481eee930a5139619ed919f78726371adbc`), profiles (`default` `k4` 2M FP8 KV, `fast` `bit349` 2M FP8 KV, `bf16-kv` `k4` 1M BF16 KV), `tesserax size` bytes, and `[config."generation_config.json"]` sampling defaults.
- Use `EXLR8` naming only across all public text (no internal codenames, no private hostnames or paths).
- Run `python3 tools/check_pin.py --strict`, `python3 tools/lint_recipe.py`, `python3 tools/card.py glm-5.3-flash/dgx-spark/2x/exlr8-tessera`, and `python3 tools/build_index.py --summary /dev/null` before opening or updating any PR.
