# For agents: boot Inkling-2-Mini bit325 on an Apple Silicon Mac

You are booting this recipe for someone. Follow the steps in order and run each check. If a check fails, stop and
tell the person what failed. If this file and `recipe.toml` disagree, follow `recipe.toml` and tell the person. This
recipe is the folder `inkling-2-mini/mac-studio/1x/exlr8-bit325-tessera` of
[kindlingai/recipes](https://github.com/kindlingai/recipes). It runs the native `tesserax` binary with Metal: no
Docker.

## 1. Check the Mac

- `sysctl -n machdep.cpu.brand_string` names an Apple chip, `sysctl -n hw.memsize` is at least 64 GB, and no other
  model server runs. The recipe was measured on an M5 Max.
- `tesserax --version` reports `0.5.6` or newer. If not, install it:
  `curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh`.
- About 32 GB of free memory: `tesserax size` puts the recipe at 30.2 GB.
- Disk: about 32 GB free for the weights.

## 2. Boot

Run `tesserax --recipe . serve --host 127.0.0.1 --port 8100` from this folder (add `--model <dir>` when the weights
are already on disk). Ask the person before changing `slots` or `max_model_len`: with more than one slot the drafter
refuses some requests (see the DGX Spark recipe's README), and the memory figures hold for this shape only. If the person needs JSON output, add `--guided` (README, Request limits).

## 3. Check

- `curl -s localhost:8100/v1/models` lists `inkling-2-mini`.
- One chat request answers (README, Quickstart step 3).

## 4. Stop

Stop `tesserax` with Ctrl-C or SIGTERM.

## Rules for changes to this recipe

- Every number in `README.md` and `kindling.json` comes from a measured run. Say the date, the Mac and the engine
  build.
- `README.md`'s Results and `kindling.json` say the same thing; the card (`docs/card.png`) is drawn from
  `kindling.json` by `tools/card.py`.
- Keep `recipe.toml`, the flag line in README's Quickstart and `kindling.json`'s `tessera` block in step.
