# KindlingAI: Inkling-2-Mini EXLR8 on one DGX Spark (bit225, bit325 & K4)

![Inkling-2-Mini bit225 FP8 KV on one DGX Spark: decode, prefill and concurrency](docs/card.png)

If you are an agent booting this for someone, read [AGENTS.md](AGENTS.md) first, then the Quickstart.

_**Join our discord to learn more about KindlingAI and `gr8`: https://discord.gg/8EAvYPV2rE**_

Inkling-2-Mini on **one DGX Spark** (GB10, 128 GB) at `TP=1`, served by [gr8](https://github.com/kindlingai/gr8) (`v1.7.1`) from [kindlingai/inkling-2-mini-exlr8-bit225](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-bit225/tree/98e823b483cd0edaf7ed964300615d1625388f9b) (standalone 14.7 GB 2.25-bit default pack) or [kindlingai/inkling-2-mini-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-k2-k3-k4/tree/3037e66b3f01003ddf2c62b7e1d9469c59104609) (optional multi-width pack for `bit325` / `k4`):
- **`bit225` (2.25-bit, default, FP8 KV, `1M` native / `2.62M` KV pool, `C=24`)** — standalone `14.7 GB` (`13.37 GB` device image) `exlr8` 2.25-bit pack reaching **`0.031172` mean KL** (`98e823b4`; `93.10%` on 1,362 tasks and speed/needle/memory below measured on revision `13a7cf93`) (`92.68%` HE+, `97.20%` MATH-500, `97.00%` GSM8K, `73.23%` GPQA), **`109.3` code / `83.3` prose / `208.4` structured / `199.0` counting tok/s**, **`200.6` `C=4` / `308.6` `C=8` / `412.3` `C=24` tok/s** (`459.0` `C=24` at `effort=none`), **`3,328 / 4,019 / 3,422 tok/s`** cold prefill (`8K / 32K / 128K`; cached TTFT **`0.21 / 0.26 / 0.40 s`**), **verbatim needle PASS at 128K, 512K, and 1M (`999,681` tokens)**, and **24 concurrent sessions** (`1M` native cap sharing a **`2,621,440`-token FP8 KV pool** + `16 GB` RAM prefix store, `26.07 GiB` post-boot / `8.91 GiB` floor at full 1M context). Need even larger KV concurrency? Optional `GR8_INK2_KV_FMT=int4a` (`POOL_ROWS=4194304`) expands the pool to **`4.19M` tokens** (`14.13 GiB` floor, 128K/512K/1M needle PASS; trade-off: `~25%` slower cold 128K+ prefill).
- **`bit325` (3.25-bit, optional BF16 KV)** — from the multi-width pack: **`0.015019` mean KL**, `92.80%` on 1,362 tasks, **90.6** Code / **160.0** `C=6` / **3,484** 8K prefill, **8/8 exact DFlash greedy parity**, and a **`1,179,648`-token (`1.18M`) BF16 KV pool** at 8 sessions (`147,456 × 8`).
- **`k4` (4-bit, optional max quality / GPQA)** — recommended for maximum quality and graduate-level science (GPQA): **`-27.4%` KL** vs Official NVFP4 and ties Official W4A4 on 1,362 tasks (`93.54%`, McNemar `p=0.6655`), with a **`1M` BF16 KV pool** (`262K × 4`, `128K × 8`, or `1M × 1`).

A bundled **279 MB DFlash speculative drafter** is auto-discovered with zero extra flags. This recipe runs the published `gr8 v1.7.1` image pinned by digest, one launcher script, and one `.env` file. Nothing is compiled.

## Results

**`bit225` (2.25-bit, default, `gr8 v1.7.1`, FP8 KV, `1M` cap / `2.62M` pool, `C=24`):** **109.3 tok/s** code · **83.3 tok/s** prose · **208.4 tok/s** structured · **199.0 tok/s** counting · **3,328 / 4,019 / 3,422 tok/s** cold prefill (`8K / 32K / 128K`; cached TTFT `0.21 / 0.26 / 0.40 s`, post-prefill decode `69.2 / 64.6 / 48.7 tok/s`) · **102.4 / 159.8 / 200.6 / 308.6 / 412.3 tok/s** (`C=1 / 2 / 4 / 8 / 24`, `0` failed; `459.0` `C=24` at `effort=none`) · **128K / 512K / 1M needle PASS verbatim** · **`0.031172` KL** (`98e823b4`) · **93.10%** on 1,362 tasks, speed, needle & memory measured on revision `13a7cf93` · **10.12 s** boot · **26.07 GiB** post-boot / **8.91 GiB** floor at 1M
**`bit325` (3.25-bit, BF16 KV, `gr8 6b874803`):** **90.6 tok/s** code · **105.2 tok/s** math · **91.2 tok/s** JSON · **49.5 tok/s** prose · **172.4 tok/s** counting · **3,484 tok/s** 8K prefill · **160.0 tok/s** `C=6` mixed (`298.6` 6× Math) · **8/8 exact DFlash greedy parity** · **`1.18M` KV pool (`144K × 8`)** · **9.95 s** boot
**`k4` (4-bit, max quality / GPQA, `gr8 6b874803`):** **64.6 tok/s** code · **107.3 tok/s** math · **90.9 tok/s** JSON · **48.6 tok/s** prose · **162.8 tok/s** counting · **3,457 tok/s** 8K prefill · **`0.010460` mean KL** (`-27.4%` vs Official NVFP4) · **93.54%** on 1,362 tasks · **10.3 s** boot

### `bit225` (2.25-bit, default, FP8 KV, `1M` / `2.62M` pool, `C=24`) — Measured 2026-11-29 (`gr8 v1.7.1`)

Measured **2026-11-29** on one NVIDIA DGX Spark (GB10, 128 GB, local NVMe, `TP=1`, uncapped clocks) inside the exact pinned container `ghcr.io/kindlingai/gr8:v1.7.1@sha256:cb95647b42d01daec5017adebe724183404de59371f704a724343ec656f08288` (commit `f73827fd`) with `kindlingai/inkling-2-mini-exlr8-bit225` (`13a7cf93`), bundled DFlash (`MTP=7`), `GR8_INK2_KV_FMT=fp8`, `CAP=1048576`, `SESSIONS=24`, `POOL_ROWS=2621440`, `PREFILL=8192`, `KV_STORE=mem:,size=16G`, `REUSE_PREFIX=1`, `GR8_INK2_PF_MX8_MOE=2`, `GR8_INK2_PF_MX8_MIN_M=256`, `GR8_INK2_MX8_DENSE=1`, `GR8_INK2_MX8_LM_HEAD=1`, `GR8_INK2_GLOB_SPAN=2048`, `GR8_INK2_GPU_HEAD_PACK=1`, `GR8_INK2_MAX_GRAPHS=64`, `GR8_INK2_MSG_TC=1`, `GR8_INK2_MSG_BF16=1`, `GR8_INK2_PF_ATTN_V2=1`, `GR8_INK2_PF_ATTN_FP8=1`, `GR8_INK2_DEC_GRP_TC=1`, `GR8_INK2_DF2_MX8=1`, `GR8_INK2_DF2_ATTN_TC=1`, `GR8_INK2_FAST_GREEDY_HEAD=1`, `GR8_S2_ADAPT=1`, `GR8_INK2_S2_COST=20.0,0.65,3.0,0.35,0.0,0.0`, `GR8_S2_ADMIT_HOLD=1`, `GR8_S2_TAIL_FIRST=1` (`10.12 s` boot, `26.07 GiB` post-boot / `8.91 GiB` floor under full 1M context, `0` gr8 errors, `0` failed requests, `0` suspect replies).

Single-stream decode (`gr8 bench/bench.py`, `--effort low`, `--runs 3`, 54–60 prompt tokens):

| Workload | Decode (tok/s) | 95% CI | tok/step | ms/step | Accept | TTFT |
|---|---:|---:|---:|---:|---:|---:|
| `code` | **109.3** | `79.3–143.8` | `4.74` | `32.9` | `0.56` | `271 ms` |
| `prose` | **83.3** | `78.9–86.6` | `2.79` | `32.4` | `0.29` | `130 ms` |
| `structured` | **208.4** | `192.7–223.6` | `6.48` | `31.3` | `0.79` | `266 ms` |
| `counting` *(extra)* | **199.0** | `181.1–215.0` | `5.93` | `30.6` | `0.72` | `268 ms` |

Cold and cached prefill (`gr8 bench/bench.py`, `--effort low`, `GR8_INK2_KV_FMT=fp8`, `KV_STORE=mem:,size=16G`):

| Context | Prompt tokens | Cold prefill (tok/s) | Cold TTFT | Decode after prefill | Cached TTFT | Cached tokens |
|---|---:|---:|---:|---:|---:|---:|
| `8K` | `8,151` | **3,328** | `2.45 s` | `69.2 tok/s` | **`0.21 s`** | `8,150` |
| `32K` | `32,719` | **4,019** | `8.14 s` | `64.6 tok/s` | **`0.26 s`** | `32,718` |
| `128K` | `131,209` | **3,422** | `38.34 s` | `48.7 tok/s` | **`0.40 s`** | `131,208` |

Multi-stream concurrency (`gr8 bench/bench.py` mixed prompts, `--effort low`, 53–61 prompt tokens, `0` failures):

| Streams | Aggregate (tok/s) | Per-stream (tok/s) | TTFT p50 | tok/step | Failed |
|---:|---:|---:|---:|---:|---:|
| `C=1` | **102.4** | `100.6` | `0.27 s` | `3.33` | `0` |
| `C=2` | **159.8** | `92.1` | `0.30 s` | `4.11` | `0` |
| `C=4` | **200.6** | `67.3` | `0.66 s` | `3.69` | `0` |
| `C=8` | **308.6** | `49.6` | `0.85 s` | `3.62` | `0` |
| `C=24` | **412.3** | `23.9` | `2.30 s` | `2.69` | `0` |

*(At `C=24` with `--effort none`: **459.0 tok/s** aggregate, `30.6 tok/s` per stream, `2.10 s` TTFT p50, `0/24` failed.)*

*(Optional max-KV mode — uncomment `GR8_INK2_KV_FMT=int4a` and `POOL_ROWS=4194304` in `.env` for a **`4.19M`-token KV pool**, **`14.13 GiB` floor** at 1M, `130.6` code / `87.3` prose / `209.5` structured / `205.7` counting tok/s, `428.7` `C=24` low / `460.1` none, `0.38 s` cached 128K TTFT, and 128K/512K/1M needle PASS; trade-off vs default `fp8`: slower cold long prefill at `3,423 / 3,690 / 2,561 tok/s` for 8K/32K/128K and `1,555 s` vs `790 s` cold 1M prefill.)*

### `bit325` & `k4` optional baselines — Measured 2026-11-25 (`gr8 6b874803`)

One DGX Spark (GB10, 128 GB), `TP=1`, `MTP=7`, `GR8_INK2_KV_FMT=bf16`, `GR8_INK2_PF_MX8_MOE=2`, `GR8_INK2_MX8_DENSE=2`, `GR8_INK2_MX8_LM_HEAD=0` (49–97 prompt tokens, 256 max tokens):

| Metric | `bit325` (16.43 GB) | `k4` (quality, 18.72 GB) |
|---|---:|---:|
| Code (tok/s) | **90.6** | 64.6 |
| Math (tok/s) | 105.2 | **107.3** |
| JSON / structured (tok/s) | **91.2** | 90.9 |
| Prose (tok/s) | **49.5** | 48.6 |
| Counting (tok/s) | **172.4** | 162.8 |
| `C=6` Mixed Agg Decode (tok/s) | **160.0** (`298.6` 6× Math) | 139.1 |
| Cold Prefill (`8K / 32K / 128K`) | **3,484 / 3,150 / 2,162** | `3,457` (8K) |
| NVMe Boot Time | **9.95 s** | `10.3 s` |

### Choosing a preset (`VARIANT`): KL divergence & 1,362-task evaluation

Matched 40×2K (`81,920`-token) full-vocabulary `float64` KL against BF16 (`PPL = 5.3840`) and controlled execution-/SymPy-verified 1,362-task evaluation (HumanEval+ 164, GPQA-Diamond 198, MATH-500 500, GSM8K-500 500 at `temp=0.0`, `max_tokens=6144`, `reasoning_effort="low"`, `0` errors):

| Variant | Device image | Mean / Med KL vs BF16 | Top-1 | 1,362-Task Pooled | Guidance |
|---|---:|---:|---:|---:|---|
| **`bit225`** *(default, standalone pack)* | **13.37 GB** | `0.031172 / 0.008419` | `93.65%` | **93.10%** (`1,268/1,362`, rev `13a7cf93`) | **Default:** `92.68%` HE+, `97.20%` MATH-500, `97.00%` GSM8K, `73.23%` GPQA; `109.3` code, `412.3` `C=24`, `3,422` 128K prefill, `1M` native / `2.62M` FP8 KV pool |
| **`bit325`** *(multi-width pack)* | **16.43 GB** | `0.015019 / 0.003027` | `96.00%` | **92.80%** (`1,264/1,362`) | **3.25-bit BF16 KV:** `91.46%` HE+, `97.80%` MATH-500; 8/8 exact DFlash greedy parity |
| **`k4`** *(multi-width pack)* | **18.72 GB** | **0.010460 / 0.001632** | **96.91%** | **93.54%** (`1,274/1,362`) | **Max quality / GPQA (`75.25%`):** `-27.4%` KL vs Official NVFP4, ties Official W4A4 (`p=0.6655`) |
| `bit250` *(multi-width pack)* | 14.13 GB | `0.030018 / 0.007401` | `93.93%` | — | Compact mid-tier |
| `k2` *(multi-width pack)* | 12.60 GB | `0.052425 / 0.015119` | `91.70%` | — | Minimum footprint |

### Quality checks

| Check | Result |
|---|---|
| `bit225` Long-context needle recall (`FP8 KV`, `gr8 v1.7.1`, 2026-11-29) | **PASS verbatim** at `128K` (`131,127` tok, `0.42 s` cached), `512K` (`524,152` tok, `273.93 s`), and `1M` (`999,681` tok, `789.54 s`) |
| `bit225` Effort probe (`none`/`low`/`high`, `gr8 v1.7.1`, 2026-11-29) | **PASS** (`none` reasoning `0` chars, `0` suspect replies, `0` gr8 errors) |
| `bit225` Live memory floor (`24` sessions, `1M` cap, `2.62M` FP8 KV + `16G` prefix store) | **`26.07 GiB` post-boot / `8.91 GiB` floor at full 1M** (`0` OOMs) |
| `bit225` Optional `int4a` max-KV mode (`4.19M` pool, `gr8 v1.7.1`, 2026-11-29) | **PASS verbatim** at `128K`, `512K` (`481.85 s`), and `1M` (`999,681` tok, `1,554.63 s`); **`14.13 GiB` floor** (`0` errors) |
| `bit325` DFlash `K=7` vs `MTP=0` greedy parity (2026-11-25) | **8 of 8 exact token-for-token** (`1.41×–5.18×` speedup) |
| `bit325` / `k4` Needle recall (`BF16 KV`, 2026-11-25) | **PASS** at `35.4K` (`bit325`) · `36.6K` & `146.4K` (`k4`) |

[kindling.json](kindling.json) holds the `tp1-bit225`, `tp1-bit325`, and `tp1-k4` results in machine-readable form. The card above is drawn from it.

## Quickstart

First turn off proactive memory compaction on the Spark ([What you need](#what-you-need)). Then:

```bash
npx @kindlingai/recipe inkling-2-mini-exlr8-1x-spark && cd inkling-2-mini-exlr8-1x-spark
# Default standalone 2.25-bit pack (~14.7 GB):
hf download kindlingai/inkling-2-mini-exlr8-bit225 \
  --revision 98e823b483cd0edaf7ed964300615d1625388f9b \
  --local-dir ./models/inkling-2-mini-exlr8-bit225

# Optional: download the multi-width bit325/k4 pack (~31 GB) and uncomment that preset in .env:
# hf download kindlingai/inkling-2-mini-exlr8-k2-k3-k4 \
#   --local-dir ./models/inkling-2-mini-exlr8-k2-k3-k4

docker compose up -d       # pulls the pinned gr8 v1.7.1 image; ready in ~10 s
docker compose logs -f
```

This recipe lives in [kindlingai/recipes](https://github.com/kindlingai/recipes/tree/main/inkling-2-mini/dgx-spark/1x/exlr8-gr8) at `inkling-2-mini/dgx-spark/1x/exlr8-gr8`; a [sparse clone](https://github.com/kindlingai/recipes#run-a-recipe) also works.

Once serving, verify the API:

```bash
curl -s http://127.0.0.1:8100/v1/models
curl -s http://127.0.0.1:8100/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini",
    "messages": [{"role": "user", "content": "Write a thread-safe Python LRU cache with TTL."}],
    "max_tokens": 512,
    "temperature": 0.0
  }'
```

Stop the server cleanly with:

```bash
docker compose down
```

## What you need

- One DGX Spark or other GB10 box (128 GB unified memory), with no other model running on it.
- Docker with the NVIDIA container toolkit (DGX OS has both).
- **Local NVMe disk:** `~18 GB` free for the default `kindlingai/inkling-2-mini-exlr8-bit225` pack (`~14.7 GB`), or `~35 GB` free for the optional `kindlingai/inkling-2-mini-exlr8-k2-k3-k4` multi-width pack (`~31 GB`).
- Proactive memory compaction off:
  `sudo sysctl -w vm.compaction_proactiveness=0` (`gr8`'s [DEPLOY.md](https://github.com/kindlingai/gr8/blob/main/docs/DEPLOY.md#before-you-start) has the permanent form).

`gr8`'s [Inkling-2-Mini page](https://github.com/kindlingai/gr8/blob/main/docs/INKLING.md) documents the architecture and `GR8_INK2_*` runtime knobs.

## Settings

`cp .env.example .env` (the CLI already did). Every knob is documented in [.env.example](.env.example).

| knob | default (`bit225` FP8 KV) | optional `bit325` BF16 KV | what it does |
|---|---|---|---|
| `MODEL_DIR` | `./models/inkling-2-mini-exlr8-bit225` | `./models/inkling-2-mini-exlr8-k2-k3-k4` | Host directory holding the weights pack, mounted read-only |
| `VARIANT` | `bit225` | `bit325` | Width manifest preset (`bit225`, `bit325`, `k4`, `bit250`, `k2`) |
| `CAP` / `SESSIONS` | `1048576` / `24` | `147456` / `8` | Per-session context cap (1M native) and concurrent session slots (up to `32`) |
| `POOL_ROWS` / `KV_STORE` | `2621440` / `mem:,size=16G` | empty (`POOL_ROWS=`, `KV_STORE=`) | Shared dynamic KV pool rows (set `4194304` with `int4a`) and RAM prefix-reuse store |
| `PREFILL` / `MTP` | `8192` / `7` | `4096` / `7` | Prefill chunk budget and bundled DFlash drafting depth |
| `GR8_INK2_KV_FMT` | `fp8` | `bf16` | Global-attention KV format (`bf16`, `fp8` 16 KiB/tok, `int4a` 10 KiB/tok) |
| `GR8_INK2_PF_MX8_MOE` | `2` (`MIN_M=256`) | `2` (`MIN_M=128`) | Cached MXFP8 prefill MoE (`2` all layers, `3` 1-slot streaming 0.98 GiB) |
| `GR8_INK2_MX8_DENSE` / `LM_HEAD` | `1` / `1` | `2` / `0` | MXFP8 dense projections and LM head precision mode |
| `GR8_INK2_MAX_GRAPHS` | `64` | `64` | Bounded LRU CUDA graph cache capacity per shape bucket |
| `REASONING_EFFORT` | `none` | `none` | Default OpenAI frontend reasoning effort (`none`, `low`, `medium`, `high`) |

## Other sizes

- **One RTX 5090 (`TP=1`, 32 GB VRAM, `262K–360K` KV pool, `10.1K` tok/s prefill):** [inkling-2-mini-exlr8-1x-rtx5090](../../../rtx-5090/1x/exlr8-gr8)

## Help

Ask on Discord (https://discord.gg/8EAvYPV2rE) or open an issue in the recipes repo (https://github.com/kindlingai/recipes/issues) with `inkling-2-mini-exlr8-1x-spark` in the title. Include the command you ran and the end of `docker logs inkling-2-mini-1x-spark`. Remove addresses and hostnames before posting.

## Engine pin

This recipe has no engine code. It runs one published `gr8` image, named in [compose.yaml](compose.yaml) and in the `engine` field of [kindling.json](kindling.json):

| | |
|---|---|
| engine | [kindlingai/gr8](https://github.com/kindlingai/gr8) `v1.7.1` (`f73827fde11fe42bea16a588204d55d02a955d8e`) |
| image | `ghcr.io/kindlingai/gr8:v1.7.1@sha256:cb95647b42d01daec5017adebe724183404de59371f704a724343ec656f08288` |

`python3 tools/check_pin.py --strict inkling-2-mini/dgx-spark/1x/exlr8-gr8`, run from the monorepo root, verifies that `compose.yaml` and `kindling.json` agree on the immutable image digest.

## License

MIT, see [LICENSE](../../../../LICENSE). Inkling-2-Mini ([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)) and the upstream DFlash drafter ([incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)) are released under the Apache-2.0 License; see the [standalone 2.25-bit model page](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-bit225) or [multi-width model page](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-k2-k3-k4).
