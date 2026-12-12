# GLM-5.3-Flash on 1× RTX PRO 6000 Blackwell (Tessera · EXLR8 bit201)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Z.ai GLM-5.3-Flash (320B-A18B MoE, Vision)** — EXLR8 `bit201` new weights (2.01 bpw routed experts + K4 shared experts, `fp8_g128` LM head, BF16 compute/operand/activations) on **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** with **full `1M` (`1,048,576`) per-chat context**, **`1M` (`1,048,576`) pooled INT4 NoPE MLA KV fully resident across `8` concurrent slots** (zero weight streaming), landmark prefix caching, guided decoding, Vision (`glm53v`), lossless `sm_120` `[lower].shape` tuning, and lossless `INT4_G32` adaptive **DFlash2** speculative decoding with coupled Gumbel draft sampling using [Tessera](https://github.com/kindlingai/tessera) `v0.7.0+` (**zero env vars required**).

## Results

Measured 2026-12-12 on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `sm_120`, 300 W stock TDP) on official `tesserax v0.7.0` (`99820fc1`) using `bench.py --effort low`:

- **Decode (`C=1`, adaptive `INT4_G32` DFlash2):** **`243.2 tok/s`** code (`+1.2%` vs baseline `240.2`), **`126.6 tok/s`** prose (`+2.7%` vs `123.3`), **`295.9 tok/s`** structured (`+1.6%` vs `291.2`), **`296.6 tok/s`** counting (`+0.1%` vs `296.4`). Under `T=0.8` sampling (`spec:gumbel_coupled=1`, `spec:draft_temp_cap=400`), `file_edit` reaches **`203.2 tok/s`** (`C=1`) and **`318.5 tok/s`** (`C=4`).
- **Continuous-Batched Concurrency (`8` slots):** **`160.4 tok/s`** (`C=1`, `0.11 s` TTFT), **`237.4 tok/s`** (`C=2`, `0.45 s` TTFT), **`265.2 tok/s`** (`C=4`, `0.47 s` TTFT), **`363.5 tok/s`** (`C=8`, `0.52 s` TTFT p50).
- **Cold Prefill & Prefix Cache:** **`2,677 tok/s`** at 4K (`0.09 s` cached), **`4,132 tok/s`** at 8K (`+9.2%` vs `3,785`; `1.97 s` cold / **`0.08 s`** cached), **`4,036 tok/s`** at 32K (`+7.4%` vs `3,758`; `8.12 s` cold / **`0.08 s`** cached), **`3,976 tok/s`** at 128K (`+6.7%` vs `3,726`; `32.98 s` cold / **`0.09 s`** cached for `131,057` cached tokens), **`3,777 tok/s`** at 256K (**`+22.4%`** vs `3,085`; `69.33 s` cold / **`0.09 s`** cached for `261,772` cached tokens).
- **Memory & Headroom:** **`90,830 MiB`** post-boot (`6,421 MiB` free), **`95,556 MiB`** post-SparkDash (`1,695 MiB` free), **`96,808 MiB`** post-RealMark (`443 MiB` free), **`96,954 MiB`** post-Vision (`297 MiB` free), **`97,034 MiB`** post-1M 6-needle (`217 MiB` free), and **`97,144 MiB`** post-Core 6 harness (`107 MiB` free) with full **`1M` per-chat context**, **`1M` resident INT4 KV (`8` slots)**, Vision, and `INT4_G32` DFlash2 fully resident (zero weight streaming, `202/202` kernels OK with `0` spills on `sm_120`).
- **Quality & Correctness:**
  - **Full-Vocab KL vs. Native BF16 (`32×2048`):** **`0.25288`** (`-10.6%` vs previous `0.28282` weights; strictly lossless BF16 prefill/decode numerics).
  - **Official RealMark (`C=1,2,4`):** **`2,623.8` (`B`)** (`48/48` done, `0` errors, `0` loops; `C=2` hits **`2,692.0` / `89.7% Grade B+`**, `C=4` hits **`2,900.3` / `89.2% Grade B+`**, **`64.1%`** DFlash2 acceptance at `T=0.8`, **`4,065 t/s`** `C=1` prefill floor, **`4,244 t/s`** probe).
  - **Long Context & Multimodal:** **`1M` 6-Needle Recall PASS (`6/6` exact JSON at `1,002,249` prompt tokens, `2,740.9 tok/s` prefill, `365.7 s` TTFT)**, **`128K` Needle PASS (`131,149` tok)**, **Vision Parity (`glm53v`) PASS (`3/3`: OCR, geometry, chart in `0.54–0.72 s`)**, **Smoke PASS (`14/14`)**, **Prefix cache PASS (`423/424`)**, **Count-200 PASS (`3/3`)**, **`0` suspect**, **Guided JSON `HTTP 200`**, and **Core 6 coding-agent matrix `109/110` (`99.1%`) tasks OK** (`pi:all 33/33` PASS, `claude-code 11/11` PASS, `raw:all 32/33` OK / `33/33` protocol PASS, `codex`/`opencode`/`hermes` `11/11` tasks OK).
  - **Sampling Defaults:** 66-arm `sampling-sweep.py` (without guided decoding) hit `95.8%` pass, `0.0%` repetition loops, `0.0%` truncation, and `0.0%` unclosed `<think>` (tied best composite `0.9146`) at `T=0.8, top_p=0.95, top_k=40, min_p=0.05`.

### Official RealMark (`C=1, 2, 4`)

![Official RealMark C=1,2,4 Card](docs/realmark.png)

Measured 2026-12-12 with official [RealMark](https://github.com/kindlingai/realmark) (`957f600d`, `--lanes 1 2 4 --probe`, `temperature server default`, `tool choice auto`, recipe default `default_reasoning_effort = "low"`) on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `300 W` stock TDP) running `tesserax v0.7.0` (`99820fc1`):

| Concurrency | RIPAL Score | Aggregate Decode | Prefill | Context | Done | Match | Prefix Cache | DFlash2 Accept |
|---|---|---|---|---|---|---|---|---|
| `C=1` | **`2,313.5`** | `113.5 t/s` (`113.5` / lane) | `2,118 t/s` | `95K` (`95K` / lane) | `16/16` | `76.4%` (`C`) | `99.55%` | `60.9%` (`2.37 tok/step`) |
| `C=2` | **`2,692.0`** | `159.2 t/s` (`79.6` / lane) | `2,969 t/s` | `166K` (`83K` / lane) | `16/16` | **`89.7%` (`B+`)** | `99.55%` | `63.0%` (`2.28 tok/step`) |
| `C=4` | **`2,900.3`** | `209.0 t/s` (`52.3` / lane) | `2,579.1 t/s` | `310K` (`78K` / lane) | `16/16` | **`89.2%` (`B+`)** | `99.53%` | `68.9%` (`2.23 tok/step`) |
| **Overall** | **`2,623.8` (`B`)** | — | **`4,065 t/s` floor (`+0.10 s`)** | `310K` peak | **`48/48`** | `0` errors · `0` loops | **`99.55%`** | **`64.1%` (`2.29 tok/step`)** |

## Quickstart

1. Install **Tessera** (`tesserax v0.7.0+`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Run directly with the pinned recipe (downloads `kindlingai/glm-5.3-flash-exlr8-k2-k3-k4@8e1c3b7d817f294734cdd9cc013f5a8b118f27b7` + `incoai/GLM-5.3-Flash-DFlash2@6cc6c481eee930a5139619ed919f78726371adbc` automatically, zero `HF_TOKEN` required):

```bash
tesserax --recipe recipe.toml serve --host 0.0.0.0 --port 8100
```

Or download the pinned weights manually and launch with flags (using `tesserax --recipe recipe.toml` above is strongly recommended so all `sm_120` `[lower].shape` knobs, BF16 pins, `generation_config.json` defaults, and `dflash_config.quant = "int4_all"` are applied automatically):

```bash
hf download kindlingai/glm-5.3-flash-exlr8-k2-k3-k4 \
  --revision 8e1c3b7d817f294734cdd9cc013f5a8b118f27b7 \
  --local-dir ./glm-5.3-flash-exlr8
hf download incoai/GLM-5.3-Flash-DFlash2 \
  --revision 6cc6c481eee930a5139619ed919f78726371adbc \
  --local-dir ./glm-5.3-flash-dflash2

tesserax --model ./glm-5.3-flash-exlr8 serve \
  --host 0.0.0.0 --port 8100 \
  --manifest bit201 \
  --draft ./glm-5.3-flash-dflash2 \
  --spec-adaptive \
  --head-dtype fp8_g128 \
  --dtype :operand=bf16 \
  --kv-dtype int4 \
  --max-model-len 1048576 \
  --kv-cache-tokens 1048576 \
  --slots 8 \
  --guided \
  --reuse-prefix \
  --default-reasoning-effort low \
  --sampling-defaults model \
  --served-model-name glm-5.3-flash
```

## What you need

- **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** (`sm_120`, 300 W stock TDP)
- **~335 GB** free NVMe for the full multi-manifest `kindlingai/glm-5.3-flash-exlr8-k2-k3-k4` HF cache pulled by `tesserax --recipe` + DFlash2 (`~87.8 GB` weights resident in VRAM for `bit201` + `INT4_G32` DFlash2; `94.77 GB` total `tesserax size` need including `1M` INT4 KV and scratch)
- **Tessera** (`tesserax >= 0.7.0`, verified on `99820fc1`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `bit201` | New 2.01 bpw EXLR8 weights (`0.25288` KL vs BF16, `-10.6%` vs previous) |
| `--head-dtype` | `fp8_g128` | Native FP8 LM head (`+4.5%` C1 / `+5.1%` prose decode vs `mxfp8`) |
| `--dtype` | `:operand=bf16` | Keeps intermediate matmul operands in BF16 alongside BF16 compute/activations |
| `--kv-dtype` | `int4` | `int4_512` compressed NoPE MLA KV (`1M` resident fits inside 96 GB; `1M` FP8 KV exceeds 96 GB) |
| `--max-model-len` | `1048576` | Full native `1M` per-chat context (verified with `6/6` needles at `1,002,249` tok, `2,740.9 tok/s` prefill) |
| `--kv-cache-tokens` | `1048576` | `1M` resident INT4 KV pool with headroom for 8 slots, Vision (`glm53v`), and `1M` prefill |
| `--slots` | `8` | 8 concurrent continuous-batched slots (`363.5 tok/s` at `C=8`, `0.52 s` TTFT p50) |
| `[lower].shape` (prefill) | `fast_group_index:score_batch=256`, `tile_groups=256`, `pool_min_blocks=8`, `batch:rows=2048`, `tail_fold=0`, `fast_mla_attend:kv_l1=1`, `picked_trellis_moe_prefill`, `cuda_mm_mxfp8_prefill` | Strictly lossless BF16 `sm_120` prefill tuning (`+7%` to `+22.4%` cold prefill, static 64 MiB GroupIndex scratch up to `1M`, `0` OOMs) |
| `[lower].shape` (decode/spec) | `cuda_mxfp8_decode`, `picked_trellis_decode`, `cuda_mxfp8_verify`, `spec:gumbel_coupled=1`, `spec:draft_temp_cap=400` | Lossless `sm_120` decode/verify occupancy tuning + coupled Gumbel draft sampling (`64.1%` RealMark accept at `T=0.8`, `+4.5 pp`) |
| `--spec-adaptive` | `true` | Adaptive `INT4_G32` `DFlash2` speculative decoding (lossless target output, `-568 MiB` VRAM vs BF16 draft) |
| `--guided` | `true` | Enables JSON schema / `response_format` guided decoding for coding-agent harnesses |
| `--reuse-prefix` | `true` | Host-backed landmark prefix cache reuse (`0.08–0.09 s` cached TTFT up to 256K; `99.55%` RealMark cache hit) |
| `--sampling-defaults` | `model` | Applies anti-loop defaults (`T=0.8`, `top_p=0.95`, `top_k=40`, `min_p=0.05`; `0.0%` loops across 66-arm sweep) when omitted |

## Other sizes

- Running on 2× RTX PRO 6000 or DGX Spark? See the [2× RTX PRO 6000](../../2x/exlr8-tessera/README.md), [1× DGX Spark](../../../dgx-spark/1x/exlr8-tessera/README.md), [2× DGX Spark](../../../dgx-spark/2x/exlr8-gr8/README.md), or [4× DGX Spark](../../../dgx-spark/4x/exlr8-vllm/README.md) recipes.

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.7.0` (`99820fc1d6023d37583233867133bd13edbd7eb5`)
- Weights: [kindlingai/glm-5.3-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4) (`8e1c3b7d817f294734cdd9cc013f5a8b118f27b7`, `bit201`)
- Drafter: [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (`6cc6c481eee930a5139619ed919f78726371adbc`)

## License

Recipe files are Apache-2.0. GLM-5.3-Flash weights are licensed under MIT.
