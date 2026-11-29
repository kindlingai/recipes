# KindlingAI: Inkling-2-Mini EXLR8 on one DGX Spark (bit225, bit325 & K4)

![Inkling-2-Mini bit225 FP8 KV on one DGX Spark: decode, prefill and concurrency](docs/card.png)

If you are an agent booting this for someone, read [AGENTS.md](AGENTS.md) first, then the Quickstart.

_**Join our discord to learn more about KindlingAI and `gr8`: https://discord.gg/8EAvYPV2rE**_

Inkling-2-Mini on **one DGX Spark** (GB10, 128 GB) at `TP=1`, served by [gr8](https://github.com/kindlingai/gr8) (`v1.7.1`) from [kindlingai/inkling-2-mini-exlr8-bit225](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-bit225/tree/13a7cf934dfa21be1c3bc897c76a3bc967bee98f) (standalone 14.7 GB 2.25-bit default pack) or [kindlingai/inkling-2-mini-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-k2-k3-k4/tree/3037e66b3f01003ddf2c62b7e1d9469c59104609) (optional multi-width pack for `bit325` / `k4`):
- **`bit225` (2.25-bit, default, FP8 KV, `C=24`)** — standalone `14.7 GB` (`13.37 GB` device image) `exlr8` 2.25-bit pack reaching **`0.036584` mean KL** and **`93.10%` on 1,362 tasks** (`92.68%` HE+, `97.20%` MATH-500, `97.00%` GSM8K, `73.23%` GPQA), **`110.6` code / `83.9` prose / `210.6` structured / `199.3` counting tok/s**, **`188.0` `C=4` / `304.8` `C=8` / `419.7` `C=24` tok/s** (`462.9` `C=24` at `effort=none`), **`3,450 / 4,033 / 3,429 tok/s`** cold prefill (`8K / 32K / 128K`; cached TTFT **`0.21 / 0.26 / 0.41 s`**, **128K needle PASS in `38.4 s`**), and **`35.97 GiB` free OS memory floor** across **24 concurrent sessions** (`262K` cap, `1M` FP8 KV pool + `16 GB` RAM prefix store).
- **`bit325` (3.25-bit, optional BF16 KV)** — from the multi-width pack: **`0.015019` mean KL**, `92.80%` on 1,362 tasks, **90.6** Code / **160.0** `C=6` / **3,484** 8K prefill, **8/8 exact DFlash greedy parity**, and a **`1,179,648`-token (`1.18M`) BF16 KV pool** at 8 sessions (`147,456 × 8`).
- **`k4` (4-bit, optional max quality / GPQA)** — recommended for maximum quality and graduate-level science (GPQA): **`-27.4%` KL** vs Official NVFP4 and ties Official W4A4 on 1,362 tasks (`93.54%`, McNemar `p=0.6655`), with a **`1M` BF16 KV pool** (`262K × 4`, `128K × 8`, or `1M × 1`).

A bundled **279 MB DFlash speculative drafter** is auto-discovered with zero extra flags. This recipe runs the published `gr8 v1.7.1` image pinned by digest, one launcher script, and one `.env` file. Nothing is compiled.

## Results

**`bit225` (2.25-bit, default, `gr8 v1.7.1`, FP8 KV, `C=24`):** **110.6 tok/s** code · **83.9 tok/s** prose · **210.6 tok/s** structured · **199.3 tok/s** counting · **3,450 / 4,033 / 3,429 tok/s** cold prefill (`8K / 32K / 128K`; cached TTFT `0.21 / 0.26 / 0.41 s`, post-prefill decode `64.0 / 68.6 / 50.0 tok/s`) · **102.9 / 162.4 / 188.0 / 304.8 / 419.7 tok/s** (`C=1 / 2 / 4 / 8 / 24`, `0` failed; `462.9` `C=24` at `effort=none`) · **128K needle PASS** (`38.39 s` TTFT) · **`0.036584` KL** · **93.10%** on 1,362 tasks · **8.22 s** boot · **35.97 GiB** `MemAvailable` floor
**`bit325` (3.25-bit, BF16 KV, `gr8 6b874803`):** **90.6 tok/s** code · **105.2 tok/s** math · **91.2 tok/s** JSON · **49.5 tok/s** prose · **172.4 tok/s** counting · **3,484 tok/s** 8K prefill · **160.0 tok/s** `C=6` mixed (`298.6` 6× Math) · **8/8 exact DFlash greedy parity** · **`1.18M` KV pool (`144K × 8`)** · **9.95 s** boot
**`k4` (4-bit, max quality / GPQA, `gr8 6b874803`):** **64.6 tok/s** code · **107.3 tok/s** math · **90.9 tok/s** JSON · **48.6 tok/s** prose · **162.8 tok/s** counting · **3,457 tok/s** 8K prefill · **`0.010460` mean KL** (`-27.4%` vs Official NVFP4) · **93.54%** on 1,362 tasks · **10.3 s** boot

### `bit225` (2.25-bit, default, FP8 KV, `C=24`) — Measured 2026-11-29 (`gr8 v1.7.1`)

Measured **2026-11-29** on one NVIDIA DGX Spark (GB10, 128 GB, local NVMe, `TP=1`, uncapped clocks) on `gr8 v1.7.1` engine code (`865817ee`, identical engine code to `ghcr.io/kindlingai/gr8:v1.7.1@sha256:cb95647b42d01daec5017adebe724183404de59371f704a724343ec656f08288` / commit `f73827fd`) with `kindlingai/inkling-2-mini-exlr8-bit225` (`13a7cf93`), bundled DFlash (`MTP=7`), `GR8_INK2_KV_FMT=fp8`, `CAP=262144`, `SESSIONS=24`, `POOL_ROWS=1048576`, `PREFILL=8192`, `KV_STORE=mem:,size=16G`, `REUSE_PREFIX=1`, `GR8_INK2_PF_MX8_MOE=2`, `GR8_INK2_PF_MX8_MIN_M=256`, `GR8_INK2_MX8_DENSE=1`, `GR8_INK2_MX8_LM_HEAD=1`, `GR8_INK2_GLOB_SPAN=2048`, `GR8_INK2_GPU_HEAD_PACK=1`, `GR8_INK2_MAX_GRAPHS=64`, `GR8_INK2_MSG_TC=1`, `GR8_INK2_MSG_BF16=1`, `GR8_INK2_PF_ATTN_V2=1`, `GR8_INK2_PF_ATTN_FP8=1`, `GR8_INK2_DEC_GRP_TC=1`, `GR8_INK2_DF2_MX8=1`, `GR8_INK2_DF2_ATTN_TC=1`, `GR8_INK2_FAST_GREEDY_HEAD=1`, `GR8_S2_ADAPT=1`, `GR8_INK2_S2_COST=20.0,0.65,3.0,0.35,0.0,0.0`, `GR8_S2_ADMIT_HOLD=1`, `GR8_S2_TAIL_FIRST=1` (`8.22 s` boot, `51.39 GiB` post-boot / `35.97 GiB` floor, `0` failed requests, `0` suspect replies).

Single-stream decode (`gr8 bench/bench.py`, `--effort low`, `--runs 3`, 54–60 prompt tokens):

| Workload | Decode (tok/s) | 95% CI | tok/step | ms/step | Accept | TTFT |
|---|---:|---:|---:|---:|---:|---:|
| `code` | **110.6** | `80.1–145.4` | `4.74` | `32.6` | `0.56` | `268 ms` |
| `prose` | **83.9** | `79.2–87.3` | `2.79` | `32.1` | `0.29` | `127 ms` |
| `structured` | **210.6** | `192.5–226.6` | `6.48` | `31.0` | `0.79` | `265 ms` |
| `counting` *(extra)* | **199.3** | `180.7–216.2` | `5.93` | `30.5` | `0.72` | `264 ms` |

Cold and cached prefill (`gr8 bench/bench.py`, `--effort low`, `GR8_INK2_KV_FMT=fp8`, `KV_STORE=mem:,size=16G`):

| Context | Prompt tokens | Cold prefill (tok/s) | Cold TTFT | Decode after prefill | Cached TTFT | Cached tokens |
|---|---:|---:|---:|---:|---:|---:|
| `8K` | `8,255` | **3,450** | `2.39 s` | `64.0 tok/s` | **`0.21 s`** | `8,254` |
| `32K` | `32,834` | **4,033** | `8.14 s` | `68.6 tok/s` | **`0.26 s`** | `32,833` |
| `128K` | `131,067` | **3,429** | `38.22 s` | `50.0 tok/s` | **`0.41 s`** | `131,066` |

Multi-stream concurrency (`gr8 bench/bench.py` mixed prompts, `--effort low`, 53–61 prompt tokens, `0` failures):

| Streams | Aggregate (tok/s) | Per-stream (tok/s) | TTFT p50 | tok/step | Failed |
|---:|---:|---:|---:|---:|---:|
| `C=1` | **102.9** | `101.1` | `0.27 s` | `3.33` | `0` |
| `C=2` | **162.4** | `96.5` | `0.44 s` | `4.25` | `0` |
| `C=4` | **188.0** | `61.4` | `0.66 s` | `3.47` | `0` |
| `C=8` | **304.8** | `48.3` | `0.84 s` | `3.52` | `0` |
| `C=24` | **419.7** | `24.1` | `2.22 s` | `2.70` | `0` |

*(At `C=24` with `--effort none`: **462.9 tok/s** aggregate, `30.9 tok/s` per stream, `2.06 s` TTFT p50, `0/24` failed.)*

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
| **`bit225`** *(default, standalone pack)* | **13.37 GB** | `0.036584 / 0.009977` | `93.24%` | **93.10%** (`1,268/1,362`) | **Default:** `92.68%` HE+, `97.20%` MATH-500, `97.00%` GSM8K, `73.23%` GPQA; `110.6` code, `419.7` `C=24`, `3,429` 128K prefill, `35.97 GiB` RAM floor |
| **`bit325`** *(multi-width pack)* | **16.43 GB** | `0.015019 / 0.003027` | `96.00%` | **92.80%** (`1,264/1,362`) | **3.25-bit BF16 KV:** `91.46%` HE+, `97.80%` MATH-500; 8/8 exact DFlash greedy parity |
| **`k4`** *(multi-width pack)* | **18.72 GB** | **0.010460 / 0.001632** | **96.91%** | **93.54%** (`1,274/1,362`) | **Max quality / GPQA (`75.25%`):** `-27.4%` KL vs Official NVFP4, ties Official W4A4 (`p=0.6655`) |
| `bit250` *(multi-width pack)* | 14.13 GB | `0.030018 / 0.007401` | `93.93%` | — | Compact mid-tier |
| `k2` *(multi-width pack)* | 12.60 GB | `0.052425 / 0.015119` | `91.70%` | — | Minimum footprint |

### Quality checks

| Check | Result |
|---|---|
| `bit225` 128K Needle recall (`FP8 KV`, `gr8 v1.7.1`, 2026-11-29) | **PASS verbatim** at `131,127` tokens (`38.39 s` TTFT, `39.52 s` total) |
| `bit225` Effort probe (`none`/`low`/`high`, `gr8 v1.7.1`, 2026-11-29) | **PASS** (`none` reasoning `0` chars, `0` suspect replies) |
| `bit225` Live memory floor (`24` sessions, `1M` FP8 KV + `16G` prefix store, `gr8 v1.7.1`) | **`35.97 GiB` `MemAvailable` floor** (`51.39 GiB` post-boot, `0` OOMs) |
| `bit325` DFlash `K=7` vs `MTP=0` greedy parity (2026-11-25) | **8 of 8 exact token-for-token** (`1.41×–5.18×` speedup) |
| `bit325` / `k4` Needle recall (`BF16 KV`, 2026-11-25) | **PASS** at `35.4K` (`bit325`) · `36.6K` & `146.4K` (`k4`) |

[kindling.json](kindling.json) holds the `tp1-bit225`, `tp1-bit325`, and `tp1-k4` results in machine-readable form. The card above is drawn from it.

## Quickstart

First turn off proactive memory compaction on the Spark ([What you need](#what-you-need)). Then:

```bash
npx @kindlingai/recipe inkling-2-mini-exlr8-1x-spark && cd inkling-2-mini-exlr8-1x-spark
# Default standalone 2.25-bit pack (~14.7 GB):
hf download kindlingai/inkling-2-mini-exlr8-bit225 \
  --revision 13a7cf934dfa21be1c3bc897c76a3bc967bee98f \
  --local-dir ./models/inkling-2-mini-exlr8-bit225

# Optional: download the multi-width bit325/k4 pack (~31 GB) and uncomment that preset in .env:
# hf download kindlingai/inkling-2-mini-exlr8-k2-k3-k4 \
#   --local-dir ./models/inkling-2-mini-exlr8-k2-k3-k4

docker compose up -d       # pulls the pinned gr8 v1.7.1 image; ready in ~8-9 s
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
| `CAP` / `SESSIONS` | `262144` / `24` | `147456` / `8` | Per-session context cap and concurrent session slots (up to `32`) |
| `POOL_ROWS` / `KV_STORE` | `1048576` / `mem:,size=16G` | empty (`POOL_ROWS=`, `KV_STORE=`) | Shared dynamic KV pool rows and RAM prefix-reuse block store |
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
