# For agents: boot Inkling-2-Mini bit325 on 1× DGX Spark

You are booting this recipe for someone. Follow the steps in order and run each check. If a check fails, stop and
tell the person what failed. If this file and `recipe.toml` disagree, follow `recipe.toml` and tell the person. This
recipe is the folder `inkling-2-mini/dgx-spark/1x/exlr8-bit325-tessera` of
[kindlingai/recipes](https://github.com/kindlingai/recipes). It runs the native `tesserax` binary: no Docker image.

## 1. Check the box

- It is a GB10 box with 128 GB, and no other model runs on it: `nvidia-smi` shows no other server.
- `tesserax --version` reports `0.5.6` or newer. If not, install it:
  `curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh`.
- `free -g` shows at least 64 GB available: `tesserax size` puts the recipe at 59.5 GB.
- Disk: about 32 GB free for the weights.

## 2. Boot

Run `tesserax --recipe . serve --host 0.0.0.0 --port 8100` from this folder (add `--model <dir>` when the weights
are already on disk). Ask the person before changing `slots`, `max_model_len` or `kv_dtype`: the memory figures
above hold for this shape only.

## 3. Check

- `curl -s localhost:8100/v1/models` lists `inkling-2-mini`.
- One chat request answers (README, Quickstart step 3).
- A request with a JSON `response_format` is refused: that is expected, see
  README, "Requests the drafter refuses".

## 4. Stop

Stop `tesserax` with Ctrl-C or SIGTERM.

## Rules for changes to this recipe

- Every number in `README.md` and `kindling.json` comes from a measured run. Say the date, the box and the engine
  build.
- `README.md`'s Results and `kindling.json` say the same thing; the card (`docs/card.png`) is drawn from
  `kindling.json` by `tools/card.py`.
- Keep `recipe.toml`, the flag line in README's Quickstart and `kindling.json`'s `tessera` block in step.
