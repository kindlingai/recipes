# GLM-5.3-Flash on 1× RTX PRO 6000 Blackwell (Tessera · EXLR8 bit201)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Z.ai GLM-5.3-Flash (320B-A18B MoE, Vision)** — EXLR8 `bit201` new weights (2.01 bpw routed experts + K4 shared experts, `fp8_g128` LM head, BF16 compute/operand/activations) on **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** with **full `1M` (`1,048,576`) per-chat context**, **`1M` (`1,048,576`) pooled INT4 NoPE MLA KV fully resident across `8` concurrent slots** (zero weight streaming), landmark prefix caching, guided decoding, Vision (`glm53v`), and lossless `INT4_G32` adaptive **DFlash2** speculative decoding using [Tessera](https://github.com/kindlingai/tessera) `v0.7.0+` (**zero env vars required**).

## Results

Measured 2026-12-11 on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `sm_120`, 300 W stock TDP) on official `tesserax v0.7.0` (`99820fc1`) using `bench.py --effort low`:

- **Decode (`C=1`, adaptive `INT4_G32` DFlash2):** **`240.2 tok/s`** code (`+28.4%` vs `v0.6.2` `187.0`), **`123.3 tok/s`** prose (`+51.7%` vs `81.3`), **`291.2 tok/s`** structured (`+26.0%` vs `231.2`), **`296.4 tok/s`** counting (`+24.6%` vs `237.8`).
- **Continuous-Batched Concurrency (`8` slots):** **`162.2 tok/s`** (`C=1`, `0.11 s` TTFT), **`232.5 tok/s`** (`C=2`, `0.36 s` TTFT), **`274.6 tok/s`** (`C=4`, `0.64 s` TTFT), **`362.6 tok/s`** (`C=8`, **`0.45 s`** TTFT p50 vs `5.24 s` previously, **`+65.0%`** aggregate tok/s).
- **Cold Prefill & Prefix Cache:** **`2,922 tok/s`** at 4K (`0.09 s` cached), **`3,785 tok/s`** at 8K (`2.17 s` cold / **`0.09 s`** cached), **`3,758 tok/s`** at 32K (`8.74 s` cold / **`0.08 s`** cached), **`3,726 tok/s`** at 128K (`35.23 s` cold / **`0.09 s`** cached for `131,200` cached tokens), **`3,085 tok/s`** at 256K (`85.14 s` cold / **`0.12 s`** cached for `262,555` cached tokens).
- **Memory & Headroom:** **`90,638 MiB`** post-boot (`6,613 MiB` free), **`95,238 MiB`** post-SparkDash (`2,013 MiB` free), **`96,814 MiB`** post-RealMark (`437 MiB` free), **`96,960 MiB`** post-Vision (`291 MiB` free), and **`97,044 MiB`** post-1M 6-needle (`207 MiB` free) with full **`1M` per-chat context**, **`1M` resident INT4 KV (`8` slots)**, Vision, and `INT4_G32` DFlash2 fully resident (zero weight streaming, `215/215` kernels OK with `0` spills on `sm_120`).
- **Quality & Correctness:**
  - **Full-Vocab KL vs. Native BF16 (`32×2048`):** **`0.25288`** (`-10.6%` vs previous `0.28282` weights).
  - **Official RealMark (`C=1,2,4`):** **`2,645.4` (`B+`)** (`+295.6 pts` / `+12.6%` vs `2,349.8 C`; `C=4` hits **`3,010.3` / `93.6% Grade A`**).
  - **Long Context & Multimodal:** **`1M` 6-Needle Recall PASS (`6/6` exact JSON at `1,002,249` prompt tokens)**, **`128K` Needle PASS (`130,994` tok)**, **Vision Parity (`glm53v`) PASS (`3/3`: OCR, geometry, chart in `0.54–0.84 s`)**, **Smoke PASS (`14/14`)**, **Prefix cache PASS (`419/420`)**, **Count-200 PASS (`3/3`)**, **`0` suspect**, and **Core 6 coding-agent matrix `110/110` (`100%`) tasks OK** (`raw:all 33/33`, `pi:all 33/33`, `claude-code 11/11` PASS).
  - **Sampling & Cold Pull:** 66-arm `sampling-sweep.py` (without guided decoding) hit `95.8%` pass, `0.0%` repetition loops, `0.0%` truncation, and `0.0%` unclosed `<think>` (tied best composite `0.9146`; unguided JSON rate `83.3%` vs `95%` sweep gate) at `T=0.8, top_p=0.95, top_k=40, min_p=0.05`; cold anonymous HF pull passed (`zero HF_TOKEN`, `1,339 s` download + boot ready, `90,638 MiB` boot VRAM, `guided` JSON `HTTP 200`).

### Official RealMark (`C=1, 2, 4`)

![Official RealMark C=1,2,4 Card](docs/realmark.png)

Measured 2026-12-11 with official [RealMark](https://github.com/kindlingai/realmark) (`957f600d`, `--lanes 1 2 4 --probe`, `temperature server default`, `tool choice auto`, recipe default `default_reasoning_effort = "low"`) on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `300 W` stock TDP) running `tesserax v0.7.0` (`99820fc1`):

| Concurrency | RIPAL Score | Aggregate Decode | Prefill | Context | Done | Match | Prefix Cache | DFlash2 Accept |
|---|---|---|---|---|---|---|---|---|
| `C=1` | **`2,332.6`** | `109.9 t/s` (`109.9` / lane) | `2,024 t/s` | `96K` (`96K` / lane) | `16/16` | `81.4%` (`B-`) | `99.61%` | `54.4%` (`2.42 tok/step`) |
| `C=2` | **`2,636.6`** | `155.4 t/s` (`77.7` / lane) | `2,870 t/s` | `166K` (`83K` / lane) | `16/16` | `88.0%` (`B+`) | `99.53%` | `59.9%` (`2.26 tok/step`) |
| `C=4` | **`3,010.3`** | `219.8 t/s` (`55.0` / lane) | `2,513.3 t/s` | `310K` (`78K` / lane) | `16/16` | **`93.6%` (`A`)** | `99.54%` | `65.2%` (`2.24 tok/step`) |
| **Overall** | **`2,645.4` (`B+`)** | — | **`4,006 t/s` floor (`+0.09 s`)** | `310K` peak | **`48/48`** | `0` errors · `0` loops | **`99.56%`** | **`59.6%` (`2.30 tok/step`)** |

## Quickstart

1. Install **Tessera** (`tesserax v0.7.0+`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Run directly with the pinned recipe (downloads `kindlingai/glm-5.3-flash-exlr8-k2-k3-k4@a9a923e51e1e028c65eae1180dfcb2778d6cba9f` + `incoai/GLM-5.3-Flash-DFlash2@6cc6c481eee930a5139619ed919f78726371adbc` automatically, zero `HF_TOKEN` required):

```bash
tesserax --recipe recipe.toml serve --host 0.0.0.0 --port 8100
```

Or download the pinned weights manually and launch with flags (using `tesserax --recipe recipe.toml` above is recommended so `[lower]` BF16 settings, `generation_config.json` defaults, and `dflash_config.quant = "int4_all"` are applied automatically):

```bash
hf download kindlingai/glm-5.3-flash-exlr8-k2-k3-k4 \
  --revision a9a923e51e1e028c65eae1180dfcb2778d6cba9f \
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
  --shape fast_group_index:pool_min_blocks=8 \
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
| `--max-model-len` | `1048576` | Full native `1M` per-chat context (verified with `6/6` needles at `1,002,249` tok) |
| `--kv-cache-tokens` | `1048576` | `1M` resident INT4 KV pool with headroom for 8 slots, Vision (`glm53v`), and `1M` prefill |
| `--slots` | `8` | 8 concurrent continuous-batched slots (`362.6 tok/s` at `C=8`, `0.45 s` TTFT p50) |
| `--shape` | `fast_group_index:pool_min_blocks=8` | `sm_120`-tuned DSA GroupIndex pool floor |
| `--spec-adaptive` | `true` | Adaptive `INT4_G32` `DFlash2` speculative decoding (lossless target output, `-568 MiB` VRAM vs BF16 draft) |
| `--guided` | `true` | Enables JSON schema / `response_format` guided decoding for coding-agent harnesses |
| `--reuse-prefix` | `true` | Host-backed landmark prefix cache reuse (`0.08–0.12 s` cached TTFT up to 256K; `99.56%` RealMark cache hit) |
| `--sampling-defaults` | `model` | Applies anti-loop defaults (`T=0.8`, `top_p=0.95`, `top_k=40`, `min_p=0.05`; `0.0%` loops across 66-arm sweep) when omitted |

## Other sizes

- Running on 2× RTX PRO 6000 or DGX Spark? See the [2× RTX PRO 6000](../../2x/exlr8-tessera/README.md), [1× DGX Spark](../../../dgx-spark/1x/exlr8-tessera/README.md), [2× DGX Spark](../../../dgx-spark/2x/exlr8-gr8/README.md), or [4× DGX Spark](../../../dgx-spark/4x/exlr8-vllm/README.md) recipes.

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.7.0` (`99820fc1d6023d37583233867133bd13edbd7eb5`)
- Weights: [kindlingai/glm-5.3-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4) (`a9a923e51e1e028c65eae1180dfcb2778d6cba9f`, `bit201`)
- Drafter: [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (`6cc6c481eee930a5139619ed919f78726371adbc`)

## License

Recipe files are Apache-2.0. GLM-5.3-Flash weights are licensed under MIT.
