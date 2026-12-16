# AGENTS.md

## Hardware, Memory & Disk Preflight

- Verify **2× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GB unified each / 256 GB total)** linked over dual-rail 200GbE ConnectX-7 RoCEv2 (`show_gids` for HCA/GID indices).
- Verify at least **~190 GB** free NVMe per node for default `bit429` + DFlash2 (`~290 GB` for `--profile fast` `bit349` alone, `~405 GB` if fetching both `bit429` and `bit349`) and run `sudo tesserax compact-memory --force` before serving.
- Confirm per-rank sizing before boot: `tesserax --recipe . size` (`111.60 GB` / `103.94 GiB` need/Spark for default `bit429` on Tessera `v0.8.2`, `fits=true`).

## Health & Readiness Check

- Poll Rank 0 on port `8100` until ready (`curl -fsS http://127.0.0.1:8100/health` and `curl -fsS http://127.0.0.1:8100/v1/models` returning `glm-5.3-flash`).

## Maintenance Rules

- Keep `recipe.toml`, `kindling.json`, `README.md`, `docs/card.png`, `docs/kl.png`, and `docs/realmark.png` synchronized on the exact pinned commit SHA of [`kindlingai/glm-5.3-flash-exlr8-k2-k3-k4`](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/v0.3) (`8e1c3b7d817f294734cdd9cc013f5a8b118f27b7`), `incoai/GLM-5.3-Flash-DFlash2` (`6cc6c481eee930a5139619ed919f78726371adbc`), profiles (`default` `bit429` 2M FP8 KV, `fast` `bit349` 2M FP8 KV, `bf16-kv` `bit429` 1M BF16 KV, `int4-kv` `bit429` 4M INT4 KV), `tesserax size` bytes, and `[config."generation_config.json"]` sampling defaults.
- Use `EXLR8` naming only across all public text (no internal codenames, no peer creator names/URLs, no private hostnames or paths).
- Run `python3 tools/check_pin.py --strict glm-5.3-flash/dgx-spark/2x/exlr8-tessera`, `python3 tools/lint_recipe.py glm-5.3-flash/dgx-spark/2x/exlr8-tessera`, `python3 tools/card.py glm-5.3-flash/dgx-spark/2x/exlr8-tessera`, and schema validation before opening or updating any PR. Never commit `index.json` or root `README.md`.
