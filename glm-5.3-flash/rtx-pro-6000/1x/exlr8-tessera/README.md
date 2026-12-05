# GLM-5.3-Flash on 1× RTX PRO 6000 Blackwell (Tessera · EXLR8 bit201-k4sh)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Z.ai GLM-5.3-Flash (320B-A18B MoE)** — EXLR8 `bit201-k4sh` (2.01 bpw routed experts + K4 shared experts, MXFP8 head, BF16 compute/activations) on **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** with **`1M` pooled INT4 NoPE MLA KV** (`262K` max context, `4` concurrent slots) and adaptive **DFlash2** speculative decoding using [Tessera](https://github.com/kindlingai/tessera) (**zero env vars required**).

## Results

Measured 2026-12-02 on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `sm_120`) using `bench.py --effort low`:

- **Decode (`C=1`, adaptive DFlash2):** **`210.3 tok/s`** code, **`104.5 tok/s`** prose, **`251.0 tok/s`** structured, **`256.9 tok/s`** counting (`TTFT 79–105 ms`).
- **Continuous-Batched Concurrency:** **`133.8 tok/s`** (`C=1`), **`193.7 tok/s`** (`C=2`), **`220.5 tok/s`** (`C=4`), **`246.0 tok/s`** (`C=8`).
- **Cold Prefill:** **`3,300 tok/s`** at 8K (`2.47 s`), **`3,092 tok/s`** at 32K (`10.60 s`), **`3,042 tok/s`** at 128K (`43.06 s`).
- **Memory & Headroom:** **`~89 GiB`** resident VRAM (`~6.5 GiB` free headroom) with full **`1M` (`1,000,000`) INT4 KV** (`4` slots) and DFlash2 loaded on a single 96 GB card.
- **Quality & Correctness:** **GSM8K `98.4%` (`246/250`)**, **HumanEval `95.1%` (`156/164`)**, **128K Needle PASS (`131,124` tok)**, **Tool-call 42K PASS (`0/40` diverged)**, **Count-200 PASS (3/3)**, **`0` suspect**.

## Quickstart

1. Install **Tessera** (`kindlingai/tessera` `main` `6a831ab6+` / `v0.5.11+`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Run directly with the pinned recipe (downloads `kindlingai/glm-5.3-flash-exlr8-k2-k3-k4` + `incoai/GLM-5.3-Flash-DFlash2` automatically):

```bash
tesserax --recipe recipe.toml serve --host 0.0.0.0 --port 8100 --served-model-name glm-5.3-flash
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
  --max-model-len 262144 \
  --kv-cache-tokens 1000000 \
  --slots 4 \
  --reuse-prefix \
  --served-model-name glm-5.3-flash
```

## What you need

- **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** (`sm_120`)
- **~95 GB** free NVMe for `bit201-k4sh` (`dense/` + `index` + `k2` + required `k3`/`k4` files) + DFlash2 (~2 GB), or ~361 GB for the full K2/K3/K4 pack
- **Tessera** (`kindlingai/tessera` `main` `6a831ab6+` / `v0.5.11+`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `bit201-k4sh` | 2.01 bpw routed experts (K2 + 124 tool-call K3 experts) + K4 shared experts |
| `--head-dtype` | `mxfp8` | MXFP8 LM head to fit resident inside 96 GB VRAM |
| `--kv-dtype` | `int4` | `int4_512` compressed NoPE MLA KV (`1M` tokens resident; FP8 halves capacity to 512K) |
| `--max-model-len` | `262144` | 262K max single-request context |
| `--kv-cache-tokens` | `1000000` | `1M` pooled INT4 KV tokens across 4 concurrent slots |
| `--slots` | `4` | 4 concurrent continuous-batched slots |
| `--spec-adaptive` | `true` | Adaptive `DFlash2` speculative decoding (`incoai/GLM-5.3-Flash-DFlash2`) |
| `--reuse-prefix` | `true` | Host-backed landmark prefix cache reuse |

## Other sizes

- Running on DGX Spark / GB10? See the [1× DGX Spark](../../../dgx-spark/1x/exlr8-gr8/README.md), [2× DGX Spark](../../../dgx-spark/2x/exlr8-gr8/README.md), or [4× DGX Spark](../../../dgx-spark/4x/exlr8-gr8/README.md) recipes.

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`6a831ab68dc4d168f93ddce309cac7fc6dd9eb8f` / `v0.5.11+`, includes PRs [#1682](https://github.com/kindlingai/tessera/pull/1682), [#1683](https://github.com/kindlingai/tessera/pull/1683), [#1684](https://github.com/kindlingai/tessera/pull/1684), [#1686](https://github.com/kindlingai/tessera/pull/1686), [#1687](https://github.com/kindlingai/tessera/pull/1687), [#1688](https://github.com/kindlingai/tessera/pull/1688), [#1691](https://github.com/kindlingai/tessera/pull/1691))
- Weights: [kindlingai/glm-5.3-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4) (`ed2df048741ed387a9be5d43723057c843a3bcfd`)
- Drafter: [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (`6cc6c481eee930a5139619ed919f78726371adbc`)

## License

Recipe files are Apache-2.0. GLM-5.3-Flash weights are licensed under MIT.
