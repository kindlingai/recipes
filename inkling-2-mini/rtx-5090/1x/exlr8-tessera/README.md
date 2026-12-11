# Inkling-2-Mini on 1× RTX 5090 (Tessera · EXLR8 bit225 · 1M FP8 KV)

![Recipe Card](docs/card.png)

Native single-binary inference for **Inkling-2-Mini (EXLR8 bit225)** on **one NVIDIA GeForce RTX 5090 (32 GB)** using [Tessera](https://github.com/kindlingai/tessera) `>=0.6.6` with MXFP8 weights, BF16 compute, a **1M-token pooled FP8 KV cache** (`4` slots, up to `1M` context per request), and adaptive DFlash speculative decoding.

## Results

SparkDash numbers below were benchmarked `2026-12-09` PT on 1× NVIDIA GeForce RTX 5090 (32 GB) with official `tesserax v0.6.6` (`ea686aa`) on revision `13a7cf93`, booted from this `recipe.toml` with `tesserax --recipe <dir> serve` and no extra flags. Pinned revision `98e823b4` (`0.031172` KL vs BF16, `+0 B` VRAM) passed live RTX 5090 `tesserax v0.7.0` (`99820fc1d`) verification (`31.22 GB` `tesserax size`, `fits: true`, `1.77 GiB` headroom, `507.2` code / `498.1` structured tok/s with adaptive DFlash, reasoning toggle & prefix cache `2,207` cached tokens PASS).

- **SparkDash decode (`C=1`):** **`368.8 tok/s`** structured · **`363.8 tok/s`** code · `186.3 tok/s` JSON · `167.7 tok/s` prose (`0.051 s` p50 TTFT); `135.7 tok/s` structured at `32K` context.
- **Concurrency (structured aggregate):** **`539.5 tok/s`** at `C=2` (`280.6` per stream) · **`554.4 tok/s`** at `C=4` (`176.7` per stream). Code `387.9 / 417.3`, prose `254.0 / 360.5` tok/s at `C=2 / C=4`.
- **Cold prefill:** `15,098` (1K) · `17,687` (2K) · **`18,557`** (4K) · `17,785` (8K) · `16,990` (16K) · **`16,003`** (32K) · `13,674` (64K) · **`12,206`** (128K) tok/s.
- **Long context:** `128K` needle-in-a-haystack **PASS** (`132,044` prompt tokens, `12.25 s`).
- **Quality:** SparkDash Quality v2 **`95.5%`** (95% CI `94.2-96.6%`, `1,238` items) · SparkDash Tool Eval **`85 / 100`** (`Good`, `69` scenarios).
- **Footprint:** `29.08 GiB` estimated VRAM (`1,048,576` pooled FP8 KV tokens, `4` slots, DFlash drafter loaded).

## Quickstart

1. Install official **Tessera** `v0.6.6` or later:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Fetch and start this RTX 5090 recipe (Tessera downloads the pinned EXLR8 bit225 weights and the bundled DFlash drafter):

```bash
npx @kindlingai/recipe inkling-2-mini-exlr8-tessera-1x-rtx5090 && cd inkling-2-mini-exlr8-tessera-1x-rtx5090
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion (omitted sampling parameters inherit `temperature=0.8, top_p=0.95, top_k=20, min_p=0.05` via `sampling_defaults = "model"`):

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "inkling-2-mini",
  "messages": [{"role": "user", "content": "Write a haiku about local inference."}],
  "max_tokens": 512
}'
```

## What you need

- **1× NVIDIA GeForce RTX 5090 (32 GB VRAM, Blackwell SM120)**
- **~15 GB** free NVMe disk space for EXLR8 bit225 weights + DFlash drafter
- **Tessera** `>=0.6.6` (verified on official `v0.6.6`, `ea686aa`)

## Settings

| `recipe.toml` key | Value | Purpose |
|---|---|---|
| `manifest` | `bit225` | EXLR8 2.25-bit quant |
| `weight_dtype` | `mxfp8` | MXFP8 tensor-core weights |
| `dtype` | `:operand=bf16` | BF16 tensor-core compute |
| `kv_dtype` | `fp8` | FP8 KV cache |
| `max_model_len` | `1048576` | Up to `1M` context per request |
| `kv_cache_tokens` | `1048576` | `1M`-token pooled FP8 KV shared by all slots |
| `slots` | `4` | Up to 4 concurrent continuous-batched requests |
| `max_batch_rows` | `2048` | Prefill chunk size |
| `draft` / `spec_adaptive` | `auto` / `true` | Bundled adaptive DFlash speculative decoding (`block 8`) |
| `reuse_prefix` | `true` | Reuses shared prompt prefixes across requests |
| `sampling_defaults` | `model` | Applies the `[config."generation_config.json"]` sampling values when requests omit them |

## Other sizes

- Running on DGX Spark? See the [1× DGX Spark Tessera recipe](../../../dgx-spark/1x/exlr8-tessera/README.md).
- Running on Apple Silicon? See the [1× Mac mini M4 Pro Tessera recipe](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md).
- Looking for the Docker/gr8 variant? See [1× RTX 5090 exlr8-gr8](../exlr8-gr8/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `inkling-2-mini-exlr8-tessera-1x-rtx5090` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.6` (official `v0.6.6`, `ea686aa`)
- Weights: [kindlingai/inkling-2-mini-exlr8-bit225](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-bit225) (`98e823b483cd0edaf7ed964300615d1625388f9b`)

## License

Apache-2.0. Model weights remain subject to their upstream license.
