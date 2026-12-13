# AGENTS.md

## Hardware, RAM & Disk Preflight

- Target hardware: 2x NVIDIA DGX Spark (GB10 `sm_121`, 128 GB unified memory each, 256 GB total) linked over dual-rail 200 GbE ConnectX-7 RoCEv2 (`--moe tp --sums arx --sum-wire fp8`).
- Free NVMe requirement: >=63 GB per node for default Full BF16 PLE + EXLR8 `k4` + DFlash2 (`~32.3 GB` / `~31 GiB` per node with `--profile small`).
- Before serving, compact unified memory on both nodes (`sudo tesserax compact-memory --force`) and verify memory fit (`tesserax --recipe . size --rank 0 --peers <NODE0_IP>:9000,<NODE1_IP>:9000` -> `need=58,378,886,784 B`, `fits=true`).

## Readiness & Health Check

- After starting Rank 1 and Rank 0 on port `8100`, verify readiness with `curl -sf http://127.0.0.1:8100/health` and confirm the served model id `qwen4-35b-a3b` via `curl -sf http://127.0.0.1:8100/v1/models`.

## Maintenance & Verification

- Keep `recipe.toml`, `kindling.json`, `README.md`, `.env.example`, and `docs/card.png` synchronized on the exact pinned commit SHAs of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` (default Full PLE and `--profile small`) and `kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4`, manifest `k4`, `tesserax >=0.7.4`, `tesserax size` bytes (`6M` pooled FP8 KV / `16` slots), `[lower].shape` overrides, and `[config."generation_config.json"]` sampling defaults.
- Use `EXLR8` naming only across all public text (no internal codenames, no em-dashes, no private hostnames or paths).
- Run `python3 tools/check_pin.py --strict qwen4-35b-a3b/dgx-spark/2x/exlr8-tessera`, `python3 tools/lint_recipe.py qwen4-35b-a3b/dgx-spark/2x/exlr8-tessera`, `python3 tools/card.py qwen4-35b-a3b/dgx-spark/2x/exlr8-tessera`, and `python3 tools/build_index.py --summary /dev/null` (then restore root generated files) before opening or updating any PR; never commit root `index.json` or root `README.md`.
