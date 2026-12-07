# Qwen4-35B-A3B EXLR8 k4 on 1× DGX Spark (GB10)

![Recipe Card](docs/card.png)

Native single-Spark CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 40.96 GB host-resident PLE n-gram table, BF16 vision tower, native MTP drafter, and native 1M context) in **EXLR8 `k4`** (`4.00 bpw`, `pmul1x-f16` codebook) on **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** with [Tessera](https://github.com/kindlingai/tessera) `>=0.6.0`. On Tessera `v0.6.0` (`3b4767216`), the shipped `k4` + native `mtp = 3` + `2M` (`2× 1M`) pooled FP8 KV (8 slots) configuration sizes at `53.46 GB` (`49.79 GiB`), leaving `66.8 GiB` of unified RAM headroom for Linux and keeping the `38.15 GiB` PLE table hot in page cache.

## Results

Benchmarked and verified `2026-12-06` on 1× NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121a`, local NVMe) with released `tesserax v0.6.0` (`3b4767216`) and `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4@96d0fd41` (`exlr8-manifest-k4.safetensors`, `4.00 bpw` `pmul1x-f16`):

- **Shipped `MTP-3 + 2M` FP8 KV (`k4-mxfp8-mtp3-2m-fp8`, 8 slots, 21 `sm_121`-scoped launch knobs, `v0.6.0` SparkDash, `--decode-temperature 0.0`, `thinking=true`, `400 max_tokens`):** **`110.6 tok/s`** structured, **`105.9 tok/s`** JSON, **`93.1 tok/s`** code, **`86.2 tok/s`** prose (`C=1`), **`85.7 tok/s`** at `32K` context (`C=1`), **`270.7 tok/s`** structured (`213.9` code / `213.8` JSON / `203.5` prose) at `C=4`, **`359.7 tok/s`** structured (`285.9` JSON / `277.5` code / `254.5` prose) at `C=8`, and **`4,082 / 3,588 / 3,619 tok/s`** cold prefill (`2K / 8K / 32K`, 3/3 samples, `cachedTokens=0`).
- **Memory & kernel hygiene (`tesserax v0.6.0 size` for shipped `mtp = 3` + 1M ctx / 2M FP8 KV / 8 slots):** **`53.46 GB` (`49.79 GiB`)** (`21.60 GiB` weights+MTP, `26.70 GiB` KV, `0.54 GiB` scratch, `0.95 GiB` load copy; `fits=true`, `+66.8 GiB` headroom). Offline `check-kernels --arch sm_121 --max-spills 0` passed with **`0/0 B` spills**; balanced 4-run `v0.6.0` ABBA confirmed the 21 `sm_121` launch knobs deliver **`+5.78%` decode** (`99.12` vs `93.70 tok/s`), while the same ABBA's 1-shot 8K prefill probe recorded `1,741.7` vs `2,775.9 tok/s` (`-37.26%`; separate warmed 3-sample SparkDash cold prefill measured `4,082 / 3,588 / 3,619 tok/s` at `2K / 8K / 32K`).
- **Non-MTP reference (`k4-mxfp8-2m-fp8`, historical Tessera `a6ac4b76f`):** `71.9` code / `71.6` prose / `71.8` structured / `71.5` JSON (`C=1`), `65.7` at `32K`, `189.7` `C=4`, `311.5` `C=8`, and `4,653 / 3,962 / 3,848 tok/s` prefill (`48.15 GB` / `44.84 GiB` sized).
- **4-suite full-vocab KL vs BF16 (`EXLR8-k4`, `4.00 bpw` `pmul1x-f16`):** `H2H_80x4096` **`0.06138`** (`92.47%` top-1, beats all 4–4.65 bpw baselines in mean KL), `WikiText_64x4096` **`0.03335`** (`92.80%` top-1), held-out `Final_80x4096` **`0.10810`** (`90.88%` top-1), and `Long_4x32768` **`0.02977`** (`92.56%` top-1). `436/436` `SHA256SUMS` entries verified; `exlr8-manifest-k4.safetensors` applies 440 in-place overrides at `+0 B` VRAM. (`EXLR8-k4.5`, `4.50 bpw`, `H2H 0.05490` / `Final 0.09561`, is also published in the same HF repo for upcoming Tessera builds with K4.5 trellis support.)
- **Model sampling defaults (`sampling_defaults = "model"`, `tesserax >=0.6.3` for `think_temperature`):** `recipe.toml` sets `temperature=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` in `[config."generation_config.json"]` and enables `sampling_defaults = "model"` ([kindlingai/tessera#1968](https://github.com/kindlingai/tessera/pull/1968)), so requests that omit sampling parameters inherit these defaults automatically (staying on GPU `Pick::Draw` with zero overhead; `tesserax 0.6.0–0.6.2` falls back cleanly to `T=0.7, min_p=0.05`). `sampling-sweep.py --preset qwen4` (`2048 max_tokens`, `24` prompts/config, `MTP-3`) passed **`24/24`** (`1.000` composite, `100%` JSON, `0/24` loop, `0/24` truncation) at `T=0.7, min_p=0.05` (whereas `min_p=0.0` at `T=0.7` hit `1/24` loop), and 119K–140K multi-turn agent replays on DGX Spark eliminated 20K thinking-budget cap hits (**0/8** vs **4/8** at `T=0.7, min_p=0.05` and **1/3** severe loop at `T=1.0, min_p=0.0`), cutting 140K median thinking tokens 6× (`20,001 -> 3,431`).

| Config | Engine build | Code / Prose / Structured / JSON (tok/s, C=1) | Prefill 2K / 8K / 32K (tok/s) | C=4 / C=8 agg (tok/s) | `tesserax size` (2M KV) |
|---|---|---:|---:|---:|---:|
| `k4-mxfp8-mtp3-2m-fp8` (default, shipped `mtp = 3`) | `v0.6.0` (`3b4767216`) | **93.1** / 86.2 / **110.6** / 105.9 | 4,082 / 3,588 / 3,619 | **270.7** / **359.7** | 53.46 GB (49.79 GiB) |
| `k4-mxfp8-2m-fp8` (non-MTP, historical) | `a6ac4b76f` | 71.9 / 71.6 / 71.8 / 71.5 | 4,653 / 3,962 / 3,848 | 189.7 / 311.5 | 48.15 GB (44.84 GiB) |

## Quickstart

1. Install **Tessera** `v0.6.0` or later:

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Start directly from `kindlingai/recipes` (or via the model catalog with `tesserax --recipe qwen4-35b-a3b serve` / `tesserax --recipe catalog:qwen4 serve`: Tessera selects the 128 GB DGX Spark `k4` + `MTP-3` + `2M KV` tier automatically and downloads only the `k4` expert shards, shared BF16 `dense/`, `manifests/exlr8-manifest-k4.safetensors`, and `ple/`, `65.86 GB` / `61.34 GiB` on disk):

```bash
tesserax --recipe kindling:qwen4-35b-a3b serve --host 0.0.0.0 --port 8100
```

Or fetch the recipe folder locally first:

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-spark && cd qwen4-35b-a3b-exlr8-tessera-1x-spark
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion (omitted sampling parameters automatically inherit `temperature=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` via `sampling_defaults = "model"`):

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about local inference."}],
  "max_tokens": 512
}'
```

To download weights manually (`k4` only, skipping `k2`, `k3`, and `k4.5`) and run `tesserax serve` directly: note that `--model` bypasses `recipe.toml`, so `--sampling-defaults model` reads the pinned weights' `generation_config.json` (and omits the 21 `[lower].shape` overrides); use `--recipe .` (above) for all recipe settings:

```bash
hf download kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4 \
  --revision 96d0fd418bbcb9b3a84a22d8645e3d5c99da18f6 \
  --exclude "experts/*.k2.safetensors" \
  --exclude "experts/*.k3.safetensors" \
  --exclude "experts/*.k4p5.safetensors" \
  --exclude "manifests/exlr8-manifest-k4.5.safetensors" \
  --local-dir ./Qwen4-35B-A3B-exlr8-k2-k3-k4

tesserax --model ./Qwen4-35B-A3B-exlr8-k2-k3-k4 serve \
  --host 0.0.0.0 --port 8100 \
  --served-model-name qwen4-35b-a3b \
  --manifest k4 \
  --weight-dtype mxfp8 \
  --head-dtype int4_g32 \
  --dtype :operand=bf16 \
  --kv-dtype fp8 \
  --max-model-len 1048576 \
  --kv-cache-tokens 2097152 \
  --slots 8 \
  --max-batch-rows 1024 \
  --reuse-prefix \
  --mtp 3 \
  --sampling-defaults model
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified memory, `sm_121a`)**
- **~70 GB** free local NVMe for `k4` + `dense/` + `ple/` (`65.86 GB` / `61.34 GiB`; `104.41 GB` if downloading all widths)
- **Tessera** `>=0.6.0` (`3b47672168c029fac568198ac51276168b71b600` or later; required for all 21 `,chip=sm_121` `[lower].shape` keys, `sampling_defaults = "model"`, and Qwen4 kernel optimizations)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4.00 bpw `pmul1x-f16` routed experts (`16.11 GB`) via `manifests/exlr8-manifest-k4.safetensors` (+0 B VRAM overrides) |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell (`sm_120+` / `sm_121a`) |
| `--head-dtype` | `int4_g32` | Group-32 INT4 `lm_head` (`0.29 GB` vs `1.02 GB` BF16) |
| `--dtype` | `:operand=bf16` | BF16 Tensor Core compute (`[lower] compute = "bf16"` in `recipe.toml`, default `f32` activations) |
| `[lower].shape` | 21 `,chip=sm_121` entries | GB10 (`sm_121`) launch-knob overrides (`rows=1..1` decode, `rows=17..1024` prefill; `+5.78%` ABBA decode, ignored by non-GB10 GPUs) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`26.70 GiB` with `mtp = 3` for 2M pooled tokens on `v0.6.0`) |
| `--max-model-len` | `1048576` | Full native 1M context window |
| `--kv-cache-tokens` | `2097152` | `2× 1M` pooled FP8 KV capacity (`49.79 GiB` need with `mtp = 3`, `+66.8 GiB` headroom on 128 GB GB10) |
| `--slots` | `8` | Up to 8 concurrent continuous-batched requests |
| `--max-batch-rows` | `1024` | Prefill chunk size tuned for GB10 throughput |
| `--mtp` | `3` | Native multi-token prediction speculative decoding (depth 3, enabled by default) |
| `--sampling-defaults` | `model` | Applies `T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` from `[config."generation_config.json"]` when requests omit sampling params |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots (honored by both non-MTP and batched MTP paths) |

## Running without MTP

Native `mtp = 3` is enabled by default in `recipe.toml` (and the batched MTP path honors `--reuse-prefix`). To run without MTP (saving ~`5.3 GB` of drafter/KV memory), fetch a local copy of the recipe, remove the `mtp = 3` line from `recipe.toml`, and launch with `tesserax --recipe . serve --host 0.0.0.0 --port 8100`.

## Other sizes

- **16 GB RTX GPU (`k2`):** [1× RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md) (`15.91 GB` / `14.82 GiB`, 128K FP8 KV)
- **24 GB RTX GPU (`k3` / `bit250` / `k2`):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md) (`256K` FP8 KV, `126.3 tok/s` / `202.9 tok/s` `C=4`, `199.6 tok/s` with `bit250` + `--mtp 2`)
- **32 GB RTX GPU (`k4`):** [1× RTX 5090 (32 GB) EXLR8 `k4`](../../../rtx-5090/1x/exlr8-tessera/README.md) (`27.79 GB` / `25.88 GiB` at 512K KV on `v0.6.0`: `246.7` code / `247.0` structured C=1, `636.8` C=4; optional `256K` KV + `MTP-3`: `408.4` structured / `331.7` code C=1, `905.2` JSON C=4)
- **Unquantized BF16 on DGX Spark:** [1× DGX Spark BF16 Tessera recipe](../bf16-tessera/README.md)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32–48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64–128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-spark` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.0` (`3b47672168c029fac568198ac51276168b71b600`; all SparkDash, sampling-sweep, sizing, ABBA, and spill checks verified live on `v0.6.0`).
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`96d0fd418bbcb9b3a84a22d8645e3d5c99da18f6`, `set_id` `bcad26f975881afb9e438126cd3b5e1391ce5234f37d795a91529f7975149771`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
