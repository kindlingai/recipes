# GLM-5.3-Flash on 1× DGX Spark (Tessera · EXLR8 bit248-opt)

![Recipe Card](docs/card.png)

Native single-node CUDA inference for **Z.ai GLM-5.3-Flash (320B-A18B MoE)** on **1× NVIDIA DGX Spark (GB10, 128 GB unified)** using [Tessera](https://github.com/kindlingai/tessera) (**zero env vars required**). The default is EXLR8 `bit248-opt` (2.48 bpw: the top-5,700 KL-sensitive routed experts at K3, K4 shared experts, MXFP8 head, BF16 compute/activations) with **full `1M` (`1,048,576`) per-chat context**, **`1.31M` (`1,310,720`) pooled INT4 NoPE MLA KV fully resident** (`8` concurrent slots, `+8.7 GiB` headroom, zero weight streaming), landmark prefix caching, **DFlash2** speculative decoding, and verified anti-loop model sampling defaults (`T=0.8`, `top_p=0.95`, `top_k=20`, `min_p=0.0`).

`--profile fast` switches to EXLR8 `bit201-k4sh` (2.01 bpw) with **`2M` (`2,097,152`) pure FP8 KV**: faster decode, prefill and batched throughput, at higher KL vs BF16 (`0.2823` vs `0.2053`).

## Results

Measured 2026-12-06 on 1× NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121a`) on official `kindlingai/tessera` `main` using `bench.py --effort low`.

### Default: `bit248-opt` (2.48 bpw, 1.31M INT4 KV, 8 slots, DFlash2) · `main` `ecae3430`, one run per row

- **Decode (`C=1`):** **`54.4 tok/s`** code, **`28.0 tok/s`** prose, **`72.8 tok/s`** structured, **`71.1 tok/s`** counting.
- **Continuous-Batched Concurrency (`8` slots):** **`38.3`** (`C=1`), **`51.4`** (`C=2`), **`64.2`** (`C=4`), **`89.8 tok/s`** (`C=8`, `+56%` vs legacy `exlr8-gr8` `57.5`).
- **Cold Prefill & Prefix Cache:** **`875 tok/s`** at 8K (`9.41 s` cold / **`0.34 s`** cached), **`1,092 tok/s`** at 32K (`30.01 s` cold / **`0.34 s`** cached). 128K prefill not run on this profile.
- **Memory & Headroom (`tesserax size` on `ce110c73`):** **`115.22 GB` (`107.31 GiB`)** unified need (`104.99 GB` weights + `6.32 GB` 1.31M INT4 KV), **`+9.39 GB` (`+8.74 GiB`)** headroom (`fits=true`, zero weight streaming).
- **Quality:** **HumanEval `94.5%` (`155/164`)**, **GSM8K `95.6%` (`239/250`)**, **128K needle PASS (`131,160` tok)**, prefix cache PASS (`440/441`), Count-200 PASS (`3/3`), `0` suspect, **full-vocab KL vs BF16 `0.2053`** (`-27.3%` vs `bit201-k4sh`, `85.84%` top-1). The `1M` needle was measured on `--profile fast`, not on this profile.
- **RealMark RIPAL (`kindlingai/realmark` `957f600d`, `C=1, 2, 4 --probe`, `tesserax v0.6.5` `77396b67`, server-default temperature, recipe `default_reasoning_effort = "low"`):** **`1,145.0` Grade `B-`** (`16/16` completed on all 3 lanes, `0` API errors, `93.14%` prefix cache hit rate across 281 completions, `63.9%` DFlash2 acceptance / `2.41 tok/step`): `C=1` **`935.9`** (`28.4 t/s` decode, `541.9 t/s` prefill, `100K` ctx, `84% B`), `C=2` **`1,205.7`** (`40.9 t/s` agg, `165K` ctx, `75.5% C`), `C=4` **`1,330.5`** (`51.5 t/s` agg, `308K` ctx, `84.6% B`).

### `--profile fast`: `bit201-k4sh` (2.01 bpw, 2M FP8 KV, 8 slots, DFlash2) · `main` `ce110c73`, `--runs 3`

- **Decode (`C=1`, DFlash2 vs no-draft `20.8/20.7/20.6/20.3`):** **`62.4 tok/s`** code (`3.00×`, `+16.0%` vs legacy `exlr8-gr8`), **`30.3 tok/s`** prose (`+7.4%` vs `gr8`), **`74.8 tok/s`** structured (peak `81.6`, `+14.9%` vs `gr8`), **`76.9 tok/s`** counting.
- **Continuous-Batched Concurrency (`8` slots):** **`41.2`** (`C=1`), **`59.8`** (`C=2`, `+44.8%` vs `gr8`), **`69.3`** (`C=4`, `+29.8%` vs `gr8`), **`99.8 tok/s`** (`C=8`, `+73.6%` vs `gr8` `57.5`).
- **Cold Prefill & Prefix Cache (pure FP8 KV):** **`800 tok/s`** at 8K (`10.33 s` cold / **`0.39 s`** cached), **`1,158 tok/s`** at 32K (`28.26 s` / **`0.31 s`**), **`1,147 tok/s`** at 128K (`114.44 s` / **`0.44 s`**; `+25.2%` over `gr8`).
- **Memory & Headroom (`tesserax size`):** **`105.46 GB` (`98.22 GiB`)** unified need (`87.30 GB` weights + `14.26 GB` 2M FP8 KV + `2.55 GB` scratch + `1.36 GB` load copy), **`+19.00 GB` (`+17.69 GiB`)** headroom (`fits=true`).
- **Quality & Anti-Looping:** GSM8K `98.8%` (`247/250`), HumanEval `93.3%` (`153/164`), **`1M` Needle PASS (`1,000,500` tok, exact recall)**, 128K Needle PASS (`131,244` tok), Agent tools PASS (`10/10`), 42K Toolcall determinism PASS (`40/40`, `0` diverged at `C=4`), Prefix cache PASS (`418/419`), Count-200 PASS (`3/3`), 18-arm sampling sweep winner (`T=0.8, top_p=0.95, top_k=20, min_p=0.0`: `91.7%` pass, `100%` JSON, `0.0%` loops vs `8.3%` upstream/greedy), 6/6 long 4096-token coding/agentic stress test clean.

![KL Divergence vs VRAM](docs/kl-curve.png)

### Honest Full-Vocab KL vs. Native BF16

Measured 2026-12-06 on `kindlingai/tessera` `ce110c73` against native HF BF16 (`zai-org/GLM-5.3-Flash-BF16@f9fed3bb`) over **65,504 held-out positions** (`32 × 2,048` leak-checked rows: `16` in-mix covering code/reasoning/structured/prose/multilingual + `16` out-of-mix WikiText-103; exact 154,880-way FP32 KL):

| Manifest / Config | bpw | Weights | Overall KL | In-Mix KL | WikiText-103 KL | Top-1 | PPL (BF16 `2.925`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `k2` (`mxfp8` head, `fp8` KV) | 2.000 | `80.7 GiB` | `0.3035` | `0.1389` | `0.4681` | `82.49%` | `3.620 (+23.7%)` |
| `bit201` (`mxfp8` head, `fp8` KV) | 2.010 | `81.1 GiB` | `0.3007` | `0.1386` | `0.4628` | `82.54%` | `3.611 (+23.4%)` |
| **`bit201-k4sh` (`fp8` KV · Spark `fast`)** | **2.010** | **`81.3 GiB`** | **`0.2823`** | **`0.1259`** | **`0.4388`** | **`83.15%`** | **`3.543 (+21.1%)`** |
| `bit201-k4sh` (`int4` KV · 6K default) | 2.010 | `81.3 GiB` | `0.2864` | `0.1305` | `0.4423` | `82.96%` | `3.553 (+21.5%)` |
| **`bit248-opt` (`int4` KV · Spark default)** | **2.475** | **`97.8 GiB`** | **`0.2053`** | **`0.1006`** | **`0.3099`** | **`85.84%`** | **`3.316 (+13.3%)`** |
| `bit248-opt` (`fp8` KV) | 2.475 | `97.8 GiB` | `0.2016` | `0.0985` | `0.3047` | `86.04%` | `3.304 (+12.9%)` |

- **KV precision delta:** `fp8` vs `bf16` KV is lossless (`-0.0001` KL); `int4` vs `fp8` KV adds only **`+0.0037` to `+0.0041` KL** (`-0.20%` top-1) while doubling KV pool capacity (`~3.7 GB` per 1M tokens).
- **LM head delta:** `mxfp8` vs native `fp8_g128` adds `+0.0031` KL (`0.2823` vs `0.2792`); `int4_g32` adds `+0.0044` KL (`0.2836`).

## Quickstart

1. Install **Tessera** (`kindlingai/tessera` `main` `ce110c73+` / `v0.6.2+`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Run directly with the pinned recipe directory (downloads `kindlingai/glm-5.3-flash-exlr8-k2-k3-k4` + `incoai/GLM-5.3-Flash-DFlash2` automatically):

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100 --served-model-name glm-5.3-flash
```

Fast mode (bit201-k4sh, 2M FP8 KV):

```bash
tesserax --recipe . --profile fast serve --host 0.0.0.0 --port 8100 --served-model-name glm-5.3-flash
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
  --manifest bit248-opt \
  --draft ./glm-5.3-flash-dflash2 \
  --head-dtype mxfp8 \
  --kv-dtype int4 \
  --max-model-len 1048576 \
  --kv-cache-tokens 1310720 \
  --slots 8 \
  --reuse-prefix \
  --default-reasoning-effort low \
  --sampling-defaults model \
  --served-model-name glm-5.3-flash
```

For fast mode by hand, use `--manifest bit201-k4sh --kv-dtype fp8 --kv-cache-tokens 2097152`.

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified)** (`sm_121a`)
- **~338 GB** free NVMe for the full K2/K3/K4 pack (`bit248-opt` needs the K3 experts), plus DFlash2 (~2.3 GB). Fast mode alone needs ~95 GB.
- **Tessera** (`kindlingai/tessera` `main` `ce110c73+` / `v0.6.2+`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `bit248-opt` | 2.48 bpw: top-5,700 KL-sensitive routed experts at K3 + K4 shared experts (`bit201-k4sh` in `--profile fast`) |
| `--head-dtype` | `mxfp8` | Repacks `fp8_g128` LM head to MXFP8 on load (PR #2274), eliminating `fp8_g128` decode/verify fallbacks |
| `--kv-dtype` | `int4` | INT4 NoPE MLA KV (`6.32 GB` for 1.31M pooled tokens; `+0.0037` KL vs FP8 KV). `fp8` with `2M` tokens in `--profile fast` |
| `--max-model-len` | `1048576` | Full native `1M` per-chat context |
| `--kv-cache-tokens` | `1310720` | `1.31M` pooled INT4 KV tokens fully resident with `+8.7 GiB` headroom (`2097152` FP8 in `--profile fast`) |
| `--slots` | `8` | 8 concurrent continuous-batched slots with active-slot `fast_delta_rows` selection (PR #2270) |
| `--draft` | `GLM-5.3-Flash-DFlash2` | DFlash2 block-8 drafter with auto-repacked `int4_g32` shared head |
| `--reuse-prefix` | `true` | Host-backed landmark prefix cache reuse (`0.34 s` cached TTFT at 8K/32K) |
| `--sampling-defaults` | `model` | Applies verified anti-loop defaults (`T=0.8`, `top_p=0.95`, `top_k=20`, `min_p=0.0`) automatically when omitted |

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× DGX Spark](docs/realmark.png)

Measured 2026-12-08 on the locked default recipe (`tesserax v0.6.5` `77396b67`, EXLR8 `bit248-opt`, `1.31M` INT4 KV, `8` slots, DFlash2, `reuse_prefix = true`, `default_reasoning_effort = "low"`) with `kindlingai/realmark` (`957f600d`, `--lanes 1 2 4 --probe`, server-default temperature): **RIPAL `1,145.0` Grade `B-`** (`48/48` tasks completed across `C=1`, `C=2`, and `C=4`, `0` API errors, `93.14%` prefix cache hits [`16,588,254/17,810,824` prompt tokens across 281 completions], `1,102 t/s` `C=1` prefill floor, `63.9%` DFlash2 acceptance [`31,252/48,887`, `2.41 tok/step`], `0.36 s` idle TTFT).

## Other sizes

- Need a discrete workstation GPU? See [1× RTX PRO 6000 Blackwell (Tessera)](../../../rtx-pro-6000/1x/exlr8-tessera/README.md).
- Legacy `gr8` Docker recipes on DGX Spark: [1× DGX Spark (gr8)](../exlr8-gr8/README.md), [2× DGX Spark (gr8)](../../2x/exlr8-gr8/README.md), or [4× DGX Spark (gr8)](../../4x/exlr8-gr8/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`ce110c73` / `v0.6.2+`, includes PRs [#2270](https://github.com/kindlingai/tessera/pull/2270), [#2274](https://github.com/kindlingai/tessera/pull/2274), [#2285](https://github.com/kindlingai/tessera/pull/2285), [#2271](https://github.com/kindlingai/tessera/pull/2271), [#2269](https://github.com/kindlingai/tessera/pull/2269), [#2250](https://github.com/kindlingai/tessera/pull/2250), [#2233](https://github.com/kindlingai/tessera/pull/2233), [#2202](https://github.com/kindlingai/tessera/pull/2202))
- Weights: [kindlingai/glm-5.3-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4) (`ed2df048741ed387a9be5d43723057c843a3bcfd`)
- Drafter: [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (`6cc6c481eee930a5139619ed919f78726371adbc`)

## License

Recipe files are Apache-2.0. GLM-5.3-Flash weights are licensed under MIT.
