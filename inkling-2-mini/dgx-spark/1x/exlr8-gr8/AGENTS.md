# For agents: boot Inkling-2-Mini on one DGX Spark (bit225 / bit325 / K4)

You are booting this recipe for someone. Follow the steps in order and run each check. If a check fails, stop and
tell the person what failed. If this file and `compose.yaml` or `.env.example` disagree, follow those two files and
tell the person. This recipe is the folder `inkling-2-mini/dgx-spark/1x/exlr8-gr8` of
[kindlingai/recipes](https://github.com/kindlingai/recipes); paths below are relative to it. Get it with
`npx @kindlingai/recipe inkling-2-mini-exlr8-1x-spark` (or a sparse clone of the monorepo) and run the commands
from inside the folder.

## 1. Check the box

- It is a DGX Spark or other GB10 box with 128 GB unified memory, and no other model runs on it: `docker ps` and
  `nvidia-smi` show none.
- Docker has the NVIDIA runtime: `docker info | grep -i nvidia`.
- Local NVMe disk: at least 18 GB free for the default `kindlingai/inkling-2-mini-exlr8-bit225` pack (`~14.7 GB`),
  or 35 GB free for the optional `kindlingai/inkling-2-mini-exlr8-k2-k3-k4` multi-width pack (`~31 GB`).
- Hugging Face answers: `curl -sI https://huggingface.co`.
- Proactive memory compaction is off: `sysctl vm.compaction_proactiveness` prints 0. If not, as root:
  `sysctl -w vm.compaction_proactiveness=0`.

## 2. Download weights & write .env

For the default standalone 2.25-bit FP8-KV pack (`C=24`, `1M` native cap, `2,621,440`-token FP8 KV pool + `16 GB` RAM
prefix cache):

```bash
hf download kindlingai/inkling-2-mini-exlr8-bit225 \
  --revision 13a7cf934dfa21be1c3bc897c76a3bc967bee98f \
  --local-dir ./models/inkling-2-mini-exlr8-bit225
```

For the optional `bit325` / `k4` multi-width pack:

```bash
hf download kindlingai/inkling-2-mini-exlr8-k2-k3-k4 \
  --local-dir ./models/inkling-2-mini-exlr8-k2-k3-k4
```

Copy `.env.example` to `.env` (the `npx @kindlingai/recipe` CLI already did). By default it boots `VARIANT=bit225` at
`TP=1` with `GR8_INK2_KV_FMT=fp8`, `CAP=1048576`, `SESSIONS=24`, `POOL_ROWS=2621440`, `KV_STORE=mem:,size=16G`,
`MTP=7` (DFlash auto-discovered). Ask the person before switching to `GR8_INK2_KV_FMT=int4a` (`POOL_ROWS=4194304` max-KV
mode) or `bit325`/`k4` (higher quality / GPQA).

## 3. Boot

Run `docker compose up -d`. Boot from local NVMe takes ~10 s. Follow with `docker compose logs -f`.

## 4. Check

- `curl -s http://127.0.0.1:8100/v1/models` returns `200` and lists `inkling-2-mini` with `max_model_len` `1048576`.
- Run one short chat completion against `http://127.0.0.1:8100/v1/chat/completions` and verify a coherent reply.

## 5. Stop

Run `docker compose down`.

## Rules for changes to this recipe

- Every number in `README.md` and `kindling.json` comes from a measured run. Say the date, the box count and the
  engine build. Do not copy a number from another build without its date.
- `README.md`'s results and `kindling.json` say the same thing. A change to one changes the other, and the card is
  drawn again from the monorepo root: `python3 tools/card.py inkling-2-mini/dgx-spark/1x/exlr8-gr8`.
- The engine pin is one exact `gr8` commit and one image digest (`@sha256:...`). Never a moving tag alone.
- From the monorepo root, run `python3 tools/check_pin.py --strict inkling-2-mini/dgx-spark/1x/exlr8-gr8`,
  `python3 tools/lint_recipe.py --strict inkling-2-mini/dgx-spark/1x/exlr8-gr8`, and
  `python3 tools/build_index.py --check` before you commit.
