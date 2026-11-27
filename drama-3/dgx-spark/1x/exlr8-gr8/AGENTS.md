# For agents: boot Drama 3 on 1× DGX Spark (GB10)

You are booting this recipe for someone. Follow the steps in order and run each check. If a check fails, stop and
tell the person what failed. If this file and `compose.yaml` or `.env.example` disagree, follow those two files and
tell the person. This recipe is the folder `drama-3/dgx-spark/1x/exlr8-gr8` of
[kindlingai/recipes](https://github.com/kindlingai/recipes); paths below are relative to it. Get it with
`npx @kindlingai/recipe drama-3-exlr8-1x-spark` (or a sparse clone of the monorepo) and run the commands
from inside the folder.

## 1. Check the box

- It is a DGX Spark or other GB10 box with enough free memory (`free -h` / `nvidia-smi`, target peak `TBD_GPU_GIB GiB`).
- Docker has the NVIDIA runtime: `docker info | grep -i nvidia`.
- Disk: at least `TBD_DISK_FREE_GB GB` free where the model cache lives
  (`df -h "$(docker info --format '{{.DockerRootDir}}')"`, or `GR8_CACHE` if you set one).
- Hugging Face answers: `curl -sI https://huggingface.co`.

## 2. Write .env

Copy `.env.example` to `.env` (the `npx @kindlingai/recipe` CLI already did). It is ready to boot
`Drama 3` (`exlr8`, `VARIANT=TBD_DEFAULT_VARIANT`, `TP=1`, `CAP=4096`, `SESS=8`, port `8100`) once the final release
pins are filled in. Ask the person before changing `VARIANT`, `PORT`, `CAP`, or `SESS`.

## 3. Boot

Run `docker compose up -d`. The first boot downloads the model (`TBD_DISK_GB GB`) and verifies all SHA-256 + XXH64
checksums; later boots take ~`TBD_BOOT_S s`. Follow it with `docker compose logs -f`.

## 4. Check

- `docker compose exec gr8 /opt/gr8/gr8 tts health` exits 0.
- `curl -s localhost:8100/v1/models` lists `drama-3`.
- `docker compose exec gr8 /opt/gr8/gr8 tts smoke` passes 6 of 6 checks (`/health` + `/v1/models`, buffered 44.1 kHz
  mono 16-bit WAV synthesis with RMS > 0.01, streaming PCM first chunk < 2 s, voice upload + list + cloned synthesis,
  voice delete, and HTTP 400 on over-length request).

## 5. Stop

Run `docker compose exec gr8 /opt/gr8/gr8 tts down`, then `docker compose down`.

## Rules for changes to this recipe

- Every number in `README.md` and `kindling.json` comes from a measured run. Say the date, the box count and the
  engine build. Do not copy a number from another build without its date.
- `README.md`'s Results and `kindling.json` say the same thing. A change to one changes the other, and the card
  (`docs/card.png`) is drawn again with `python3 tools/card.py drama-3/dgx-spark/1x/exlr8-gr8`.
- The engine pin is one exact commit and one image digest (`@sha256:...`). Never a moving tag alone, never a patched
  engine. An engine change goes to [kindlingai/gr8](https://github.com/kindlingai/gr8) as a pull request; this recipe
  then moves its pin to the merged commit or next release.
- Preserve the **Built with Fish Audio** attribution and Fish Audio Community License v1.0 notice in `README.md`
  (recipe files are MIT; model weights are Fish Audio Community License v1.0).
- From the monorepo root, run `python3 tools/check_pin.py --strict drama-3/dgx-spark/1x/exlr8-gr8`,
  `python3 tools/lint_recipe.py drama-3/dgx-spark/1x/exlr8-gr8`, and `python3 tools/build_index.py --check` before you
  commit. Do not commit `index.json`.
