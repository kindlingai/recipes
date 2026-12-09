# GLM-5.3-Flash on 1× RTX PRO 6000 Blackwell (Tessera · EXLR8 bit201-k4sh)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Z.ai GLM-5.3-Flash (320B-A18B MoE)** — EXLR8 `bit201-k4sh` (2.01 bpw routed experts + K4 shared experts, MXFP8 head, BF16 compute/activations) on **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** with **full `1M` (`1,048,576`) per-chat context**, **`1.31M` (`1,310,720`) pooled INT4 NoPE MLA KV fully resident** (`4` concurrent slots, zero weight streaming), landmark prefix caching, and adaptive **DFlash2** speculative decoding using [Tessera](https://github.com/kindlingai/tessera) (**zero env vars required**).

## Results

Measured 2026-12-04 on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `sm_120`, 275 W TDP) on `kindlingai/tessera` `main` (`723f6c7`) using `bench.py --effort low`:

- **Decode (`C=1`, adaptive DFlash2):** **`187.0 tok/s`** code (`2.59×` vs `72.2` without draft), **`81.3 tok/s`** prose (`1.15×` vs `70.4`), **`231.2 tok/s`** structured (`3.33×` vs `69.5`), **`237.8 tok/s`** counting (`3.45×` vs `69.0`).
- **Continuous-Batched Concurrency:** **`113.6 tok/s`** (`C=1`), **`158.3 tok/s`** (`C=2`), **`187.5 tok/s`** (`C=4`), **`219.8 tok/s`** (`C=8`).
- **Cold Prefill & Prefix Cache:** **`2,879 tok/s`** at 8K (`2.83 s` cold / **`0.11 s`** cached), **`3,425 tok/s`** at 32K (`9.56 s` cold / **`0.12 s`** cached), **`3,313 tok/s`** at 128K (`39.52 s` cold / **`0.21 s`** cached for `130,842` cached tokens).
- **Memory & Headroom:** **`90,876 MiB`** post-boot (`6,375 MiB` free), **`94,604 MiB`** peak (`2.6 GiB` free headroom) with full **`1M` per-chat context** and **`1.31M` (`1,310,720`) INT4 KV** + DFlash2 fully resident (zero warm warnings, zero weight streaming).
- **Quality & Correctness:** **`1M` Needle PASS (`1,000,501` tok, exact recall)**, **128K Needle PASS (`131,016` tok)**, **Agent tools PASS (`10/10`, `0` refused, `0` bad args)**, **Prefix cache PASS (`421/422` cached)**, **Count-200 PASS (`3/3`)**, **GSM8K `97.2%` (`243/250`)**, **HumanEval `93.9%` (`154/164`)**, **`0` suspect**, verified anti-loop sampling defaults (`T=0.8, top_p=0.95, top_k=20, min_p=0.0`: `0.0%` loops vs `8.3%` upstream/greedy on 18-arm sweep).
- **Full-Vocab KL vs. Native BF16 (`65,504` held-out positions, `ce110c73` vs `zai-org/GLM-5.3-Flash-BF16@f9fed3bb`):** **`0.2864`** overall / **`0.1305`** in-mix (`82.96%` top-1, `97.47%` top-5); INT4 vs FP8 KV adds only `+0.0041` KL (`-0.19%` top-1) while doubling resident KV capacity; `mxfp8` vs native `fp8_g128` head adds `+0.0031` KL.
- **Official RealMark (RIPAL, `C=1,2,4`):** **`2,349.8` (`C`)** (`C=1`: `2,111.5` at `102.7 t/s` decode / `95K` ctx / `70.1% C-`, `C=2`: `2,435.1` at `138.8 t/s` agg / `165K` ctx / `73.6% C`, `C=4`: `2,523.4` at `167.3 t/s` agg / `306K` ctx / `78.4% C+`; `48/48` tasks completed, `0` errors, `0` loops, `96.57%` prefix cache, `3,875 t/s` `C=1` prefill floor, `62.8%` DFlash2 accept / `2.40 tok/step`, `91.4 GiB` peak VRAM on `tesserax v0.6.6` `ea686aa6` at `300 W` stock TDP).
- **Optional `--profile fast` (INT4 DFlash2 drafter, Tessera PR #2285 / `ce110c73+`):** Quantizes DFlash2 body linears to `INT4_G32`, reclaiming **`~594 MB` VRAM** (`~3.2 GiB` peak headroom) with 100% lossless target verification (`KL=0.0`).

### Official RealMark (`C=1, 2, 4`)

![Official RealMark C=1,2,4 Card](docs/realmark.png)

Measured 2026-12-09 with official [RealMark](https://github.com/kindlingai/realmark) (`957f600d`, `--lanes 1 2 4 --probe`, `temperature server default`, `tool choice auto`, recipe default `default_reasoning_effort = "low"`) on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `300 W` stock TDP) running `tesserax v0.6.6` (`ea686aa6`):

| Concurrency | RIPAL Score | Aggregate Decode | Prefill | Context | Done | Match | Prefix Cache | DFlash2 Accept |
|---|---|---|---|---|---|---|---|---|
| `C=1` | **`2,111.5`** | `102.7 t/s` (`102.7` / lane) | `1,689 t/s` | `95K` (`95K` / lane) | `16/16` | `70.1%` (`C-`) | `98.06%` | `58.1%` (`2.55 tok/step`) |
| `C=2` | **`2,435.1`** | `138.8 t/s` (`69.4` / lane) | `2,101 t/s` | `165K` (`82K` / lane) | `16/16` | `73.6%` (`C`) | `96.83%` | `67.0%` (`2.36 tok/step`) |
| `C=4` | **`2,523.4`** | `167.3 t/s` (`41.8` / lane) | `1,993.2 t/s` | `306K` (`76K` / lane) | `16/16` | `78.4%` (`C+`) | `95.33%` | `63.1%` (`2.35 tok/step`) |
| **Overall** | **`2,349.8` (`C`)** | — | **`3,875 t/s` floor (`+0.24 s`)** | `306K` peak | **`48/48`** | `0` errors · `0` loops | **`96.57%`** | **`62.8%` (`2.40 tok/step`)** |

![KL Divergence vs VRAM](docs/kl-curve.png)

## Quickstart

1. Install **Tessera** (`kindlingai/tessera` `main` `723f6c7+` / `v0.5.11+`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Run directly with the pinned recipe (downloads `kindlingai/glm-5.3-flash-exlr8-k2-k3-k4` + `incoai/GLM-5.3-Flash-DFlash2` automatically):

```bash
tesserax --recipe recipe.toml serve --host 0.0.0.0 --port 8100 --served-model-name glm-5.3-flash
# Optional: INT4_G32 DFlash2 drafter (-594 MB VRAM, lossless target output, requires ce110c73+):
tesserax --recipe recipe.toml --profile fast serve --host 0.0.0.0 --port 8100 --served-model-name glm-5.3-flash
```

Or download the pinned weights manually and launch with flags:

```bash
hf download kindlingai/glm-5.3-flash-exlr8-k2-k3-k4 \
  --revision ed2df048741ed387a9be5d43723057c843a3bcfd \
  --local-dir ./glm-5.3-flash-exlr8
hf download incoai/GLM-5.3-Flash-DFlash2 \
  --revision 6cc6c481eee930a5139619ed919f78726371adbc \
  --local-dir ./glm-5.3-flash-dflash2

tesserax --model ./glm-5.3-flash-exlr8 serve \
  --host 0.0.0.0 --port 8100 \
  --manifest bit201-k4sh \
  --draft ./glm-5.3-flash-dflash2 \
  --spec-adaptive \
  --head-dtype mxfp8 \
  --kv-dtype int4 \
  --max-model-len 1048576 \
  --kv-cache-tokens 1310720 \
  --slots 4 \
  --reuse-prefix \
  --served-model-name glm-5.3-flash
```

## What you need

- **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** (`sm_120`)
- **~95 GB** free NVMe for `bit201-k4sh` (`dense/` + `index` + `k2` + required `k3`/`k4` files) + DFlash2 (~2 GB), or ~361 GB for the full K2/K3/K4 pack
- **Tessera** (`kindlingai/tessera` `main` `723f6c7+` / `v0.5.11+`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `bit201-k4sh` | 2.01 bpw routed experts (K2 + 124 tool-call K3 experts) + K4 shared experts |
| `--head-dtype` | `mxfp8` | MXFP8 LM head to fit fully resident inside 96 GB VRAM |
| `--kv-dtype` | `int4` | `int4_512` compressed NoPE MLA KV (`~3.68 GB` per 1M tokens across 11 DSA layers) |
| `--max-model-len` | `1048576` | Full native `1M` per-chat context (verified with `1,000,501`-token needle) |
| `--kv-cache-tokens` | `1310720` | Largest fully resident pool (`1.31M`, `1.25×1M`) at full `2048`-row prefill speed |
| `--slots` | `4` | 4 concurrent continuous-batched slots |
| `--spec-adaptive` | `true` | Adaptive `DFlash2` speculative decoding (`2.59×–3.45×` decode speedup; `--profile fast` enables lossless `int4_all` drafter) |
| `--reuse-prefix` | `true` | Host-backed landmark prefix cache reuse (`0.11–0.21 s` cached TTFT up to 128K) |
| `--sampling-defaults` | `model` | Applies verified anti-loop defaults (`T=0.8`, `top_p=0.95`, `top_k=20`, `min_p=0.0`) automatically when omitted |

## Other sizes

- Running on DGX Spark / GB10? See the [1× DGX Spark](../../../dgx-spark/1x/exlr8-gr8/README.md), [2× DGX Spark](../../../dgx-spark/2x/exlr8-gr8/README.md), or [4× DGX Spark](../../../dgx-spark/4x/exlr8-gr8/README.md) recipes.

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`723f6c7` / `v0.5.11+`, includes PRs [#1682](https://github.com/kindlingai/tessera/pull/1682), [#1683](https://github.com/kindlingai/tessera/pull/1683), [#1684](https://github.com/kindlingai/tessera/pull/1684), [#1686](https://github.com/kindlingai/tessera/pull/1686), [#1687](https://github.com/kindlingai/tessera/pull/1687), [#1688](https://github.com/kindlingai/tessera/pull/1688), [#1691](https://github.com/kindlingai/tessera/pull/1691))
- Weights: [kindlingai/glm-5.3-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4) (`ed2df048741ed387a9be5d43723057c843a3bcfd`)
- Drafter: [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (`6cc6c481eee930a5139619ed919f78726371adbc`)

## License

Recipe files are Apache-2.0. GLM-5.3-Flash weights are licensed under MIT.
