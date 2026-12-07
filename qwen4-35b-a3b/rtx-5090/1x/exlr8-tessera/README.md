# Qwen4-35B-A3B EXLR8 k4 on 1× RTX 5090 (32 GB)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 40.96 GB host-resident PLE n-gram table, BF16 vision tower, and native MTP drafter) in **EXLR8 `k4`** (`4.00 bpw`, `pmul1x-f16` codebook) sized for **1× NVIDIA RTX 5090 (32 GB, Blackwell `sm_120`)** with [Tessera](https://github.com/kindlingai/tessera) `>=0.6.0`. On Tessera `v0.6.0` (`3b4767216`), full 4.00 bpw `k4` routed experts, Blackwell MXFP8 dense linears, INT4 `lm_head`, vision tower, and a `512K` pooled FP8 KV cache across 4 slots run live at **`26,907 MiB / 32,607 MiB`** (`27.79 GB` / `25.88 GiB` sized) while the 40.96 GB PLE table streams from host RAM or local NVMe.

## Results

Benchmarked and verified `2026-12-06` on 1× NVIDIA GeForce RTX 5090 (32 GB, `sm_120`) with released `tesserax v0.6.0` (`3b4767216`) and `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4@96d0fd41` (`exlr8-manifest-k4.safetensors`, `4.00 bpw` `pmul1x-f16`):

- **Default `512K` FP8 KV (`k4-mxfp8-512k-fp8`, 4 slots, `v0.6.0` SparkDash, `--decode-temperature 0.0`, `thinking=true`, `400 max_tokens`):** **`246.7 tok/s`** code, **`243.9 tok/s`** prose, **`247.0 tok/s`** structured, **`246.1 tok/s`** JSON (`C=1`), **`219.9 tok/s`** at `32K` context (`C=1`, `344.9 tok/s` `C=2`), **`395.6 tok/s`** structured (`404.3` JSON) at `C=2`, **`636.8 tok/s`** structured (`639.7` JSON) at `C=4`, and **`18,830 / 15,110 / 14,136 tok/s`** cold prefill (`2K / 8K / 32K`, 3/3 samples, `cachedTokens=0`). Ready in `18.1 s` at **`26,907 MiB / 32,607 MiB`** VRAM (`1` dec / `2` pf lowering fallbacks, `0/0 B` kernel spills).
- **Optional `256K` FP8 KV + native `MTP-3` (`k4-mxfp8-mtp3-262k-fp8`, 4 slots, `v0.6.0` SparkDash):** **`408.4 tok/s`** structured, **`399.7 tok/s`** JSON, **`331.7 tok/s`** code, **`319.9 tok/s`** prose (`C=1`), **`265.9 tok/s`** at `32K` context (`C=1`), **`705.0 tok/s`** structured (`608.2` code) at `C=2`, **`905.2 tok/s`** JSON (`848.6` code / `806.4` prose) at `C=4`, and **`15,720 / 13,571 / 13,137 tok/s`** cold prefill (`2K / 8K / 32K`). Ready in `44.0 s` at **`26,733 MiB / 32,607 MiB`** VRAM (`27.61 GB` / `25.71 GiB` sized).
- **Sizing (`tesserax v0.6.0 size`):** `512K` KV default needs **`27.79 GB` (`25.88 GiB`)** (`19.10 GiB` weights, `6.25 GiB` KV, `0.53 GiB` scratch; `fits=true`, `+4.97 GiB` headroom on a clean 32 GB card). `256K` KV + `--mtp 3` needs **`27.61 GB` (`25.71 GiB`)** (`21.60 GiB` weights, `3.58 GiB` KV, `0.54 GiB` scratch; `fits=true`, `+5.14 GiB` headroom).
- **4-suite full-vocab KL vs BF16 (`EXLR8-k4`, `4.00 bpw` `pmul1x-f16`):** `H2H_80x4096` **`0.06138`** (`92.47%` top-1, beats all 4–4.65 bpw baselines in mean KL), `WikiText_64x4096` **`0.03335`** (`92.80%` top-1), held-out `Final_80x4096` **`0.10810`** (`90.88%` top-1), and `Long_4x32768` **`0.02977`** (`92.56%` top-1). `436/436` `SHA256SUMS` entries verified; `exlr8-manifest-k4.safetensors` applies 440 in-place overrides at `+0 B` VRAM. (`EXLR8-k4.5`, `4.50 bpw`, `H2H 0.05490` / `Final 0.09561`, is also published in the same HF repo for upcoming Tessera builds with K4.5 trellis support.)
- **Model sampling defaults (`sampling_defaults = "model"`, `tesserax >=0.6.3` for `think_temperature`):** `recipe.toml` sets `temperature=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` in `[config."generation_config.json"]` and enables `sampling_defaults = "model"` (staying on GPU `Pick::Draw` with zero overhead; `tesserax 0.6.0–0.6.2` falls back cleanly to `T=0.7, min_p=0.05`). `sampling-sweep.py --preset qwen4` (`2048 max_tokens`, `24` prompts/config) passed **`24/24`** (`1.000` composite, `100%` JSON, `0/24` loop, `0/24` truncation) across all `T=0.7` `min_p` settings (`0.0–0.15`), and 119K–140K multi-turn agent replays confirmed `think_temperature=1.0, min_p=0.05` eliminates 20K thinking-budget cap hits (0/8 vs 1/3 severe loop at `T=1.0, min_p=0.0`).

| Config | Engine build | Code / Prose / Structured / JSON (tok/s, C=1) | Prefill 2K / 8K / 32K (tok/s) | C=2 / C=4 agg (tok/s) | Live VRAM / `tesserax size` |
|---|---|---:|---:|---:|---:|
| `k4-mxfp8-512k-fp8` (default) | `v0.6.0` (`3b4767216`) | **246.7** / 243.9 / **247.0** / 246.1 | 18,830 / 15,110 / 14,136 | 395.6 / 636.8 (639.7 JSON) | 26,907 MiB / 27.79 GB (25.88 GiB) |
| `k4-mxfp8-mtp3-262k-fp8` (`--mtp 3`, 256K KV) | `v0.6.0` (`3b4767216`) | **331.7** / 319.9 / **408.4** / 399.7 | 15,720 / 13,571 / 13,137 | 705.0 / 848.6 (905.2 JSON) | 26,733 MiB / 27.61 GB (25.71 GiB) |

## Quickstart

1. Install **Tessera** `v0.6.0` or later:

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Start directly from `kindlingai/recipes` (or via the model catalog with `tesserax --recipe qwen4-35b-a3b serve` / `tesserax --recipe catalog:qwen4 serve`: Tessera selects the 32 GB CUDA `k4` tier automatically and downloads only the `k4` expert shards, shared `dense/`, `manifests/exlr8-manifest-k4.safetensors`, and `ple/`, `65.86 GB` / `61.34 GiB` on disk):

```bash
tesserax --recipe kindling:qwen4-35b-a3b serve --host 0.0.0.0 --port 8100
```

Or fetch the recipe folder locally first:

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-rtx5090 && cd qwen4-35b-a3b-exlr8-tessera-1x-rtx5090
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

To download only `k4` manually and launch directly: note that `--model` bypasses `recipe.toml`, so `--sampling-defaults model` reads the weights' `generation_config.json`; use `--recipe .` (above) for all recipe settings:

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
  --max-model-len 262144 \
  --kv-cache-tokens 524288 \
  --slots 4 \
  --max-batch-rows 1024 \
  --reuse-prefix \
  --sampling-defaults model
```

## What you need

- **1× NVIDIA RTX 5090 (32 GB, Blackwell `sm_120`)**: dedicated card (`>=25.88 GiB` free VRAM) for full `512K` KV; reduce `--kv-cache-tokens` (e.g., `131072`) on a shared host
- **64 GB+ host RAM** recommended (or fast PCIe 4.0/5.0 NVMe) so the 40.96 GB (`38.15 GiB`) host-resident PLE table stays warm in OS page cache
- **~70 GB** free local NVMe for `k4` + `dense/` + `ple/` (`65.86 GB` / `61.34 GiB`)
- **Tessera** `>=0.6.0` (`3b47672168c029fac568198ac51276168b71b600` or later; required for `sampling_defaults = "model"` and Qwen4 kernel optimizations)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4.00 bpw `pmul1x-f16` routed experts (`16.11 GB`) via `manifests/exlr8-manifest-k4.safetensors` (+0 B VRAM overrides) |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell (`sm_120`) |
| `--head-dtype` | `int4_g32` | Group-32 INT4 `lm_head` (`0.29 GB` vs `1.02 GB` BF16) |
| `--dtype` | `:operand=bf16` | BF16 Tensor Core compute (`[lower] compute = "bf16"` in `recipe.toml`, default `f32` activations) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`6.25 GiB` for 512K tokens on `v0.6.0`) |
| `--max-model-len` | `262144` | 256K max context per request |
| `--kv-cache-tokens` | `524288` | 512K pooled FP8 KV across 4 slots (`27.79 GB` / `25.88 GiB` discrete VRAM need; `26,907 MiB` live) |
| `--slots` | `4` | Up to 4 concurrent continuous-batched requests |
| `--max-batch-rows` | `1024` | Prefill chunk size |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers |
| `--sampling-defaults` | `model` | Applies `T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` from `[config."generation_config.json"]` when requests omit sampling params |

## Optional MTP-3 speculative decoding

To enable native `MTP-3` on 32 GB RTX 5090 (`27.61 GB` / `25.71 GiB` sized, `26,733 MiB` live VRAM at `256K` KV / 4 slots, reaching `408.4` structured / `399.7` JSON / `331.7` code / `319.9` prose tok/s C=1 and `848.6` code / `905.2` JSON tok/s C=4):

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100 \
  --kv-cache-tokens 262144 --mtp 3
```

Keep default `f32` activations and zero `[lower].shape` overrides on `sm_120`: in balanced `v0.6.0` ABBA on RTX 5090, default 0-knob matched warm `C=1` decode (`249.71 tok/s`) while avoiding the `-3.7%` to `-9.5%` prefill drops observed with `rows=1..1` `sm_120` shape overrides.

## Other sizes

- **16 GB RTX GPU (`k2`):** [1× RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md) (`15.91 GB` / `14.82 GiB`, 128K FP8 KV)
- **24 GB RTX GPU (`k3` / `bit250` / `k2`):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md) (`256K` FP8 KV, `126.3 tok/s` / `202.9 tok/s` `C=4`, `199.6 tok/s` with `bit250` + `--mtp 2`)
- **96 GB RTX PRO 6000 (BF16):** [1× RTX PRO 6000 BF16 Tessera recipe](../../../rtx-pro-6000/1x/bf16-tessera/README.md)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`2M` FP8 KV, 8 slots, `mtp = 3`, `53.46 GB` `v0.6.0` size; `110.6` structured / `93.1` code C=1, `270.7` C=4, `359.7` C=8)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32–48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64–128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-rtx5090` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.0` (`3b47672168c029fac568198ac51276168b71b600`; all SparkDash, sampling-sweep, sizing, and spill checks verified live on `v0.6.0`).
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`96d0fd418bbcb9b3a84a22d8645e3d5c99da18f6`, `set_id` `bcad26f975881afb9e438126cd3b5e1391ce5234f37d795a91529f7975149771`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
