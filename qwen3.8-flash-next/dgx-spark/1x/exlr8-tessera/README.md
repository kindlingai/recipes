# Qwen3.8-Flash-Next on 1× DGX Spark (Tessera · EXLR8 3.00-bit)

![Recipe Card](docs/card.png)

Native single-binary inference for **Qwen3.8-Flash-Next (EXLR8 3.00-bit)** on **one NVIDIA DGX Spark (GB10, 128 GB)** using [Tessera](https://github.com/kindlingai/tessera) (`v0.4.15`) with FP8 KV cache and DFlash2 speculative decoding.

## Results

- **Official RealMark (RIPAL):** **`1,934.4 A`** on 1× DGX Spark — beats 2× Spark vLLM NVFP4 (`1,710.2 A`) and is **`1.77×`** faster than 2× Spark TensorFold NVFP4 (`1,094.6 A`).
- **862-Task Frozen Quality Eval:** **`87.59%`** pooled (`755/862`, **#1**) vs TensorFold NVFP4 (`87.12%`) and vLLM NVFP4 (`86.77%`), with `0` decode errors and fewest truncations (`80`).
- **Capacity:** **18 concurrent slots** (`2,441,216` FP8 KV tokens, up to `262K` context per chat) filling usable Spark RAM cleanly with `12.49 GiB` OS headroom.
- **Speed:** `79.0 tok/s` shallow C=1 DFlash2 decode · `3,149 tok/s` C=1 prefill floor (`4,198 tok/s` C=4 prefill) · `56.5 / 92.9 / 129.1 tok/s` decode at `81K–103K` deep RealMark context.

![Official RealMark Speed & Capacity Comparison](docs/qwen38-realmark-table.png)

![862-Task Frozen Quality Eval — EXLR8 3-Bit vs 4-Bit NVFP4](docs/qwen38-quality-table.png)

## Quickstart

1. Install **Tessera `v0.4.15`** from [kindlingai/tessera](https://github.com/kindlingai/tessera/releases/tag/v0.4.15) (or build from source with `cargo build --release`).
2. Download the EXLR8 weights and DFlash2 drafter from [kindlingai/Qwen3.8-Flash-Next-exlr8](https://huggingface.co/kindlingai/Qwen3.8-Flash-Next-exlr8):

```bash
huggingface-cli download kindlingai/Qwen3.8-Flash-Next-exlr8 \
  --revision 9eac06b31c42a4e3a2811823d66e3dddf13ac019 \
  --local-dir ./Qwen3.8-Flash-Next-exlr8
```

3. Launch the OpenAI-compatible server on port `8100`:

```bash
tessera-serve \
  --model ./Qwen3.8-Flash-Next-exlr8 \
  --manifest ./Qwen3.8-Flash-Next-exlr8/manifests/exlr8-manifest-bit300.json \
  --dflash ./Qwen3.8-Flash-Next-exlr8/drafter/dflash.q4_0.pack \
  --kv-dtype fp8 \
  --slots 18 \
  --max-model-len 262144 \
  --host 0.0.0.0 \
  --port 8100
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)**
- **~65 GB** free NVMe disk space for EXLR8 3.00-bit weights + DFlash2 drafter
- **Tessera `v0.4.15`** (`kindlingai/tessera`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `exlr8-manifest-bit300.json` | EXLR8 3.00-bit quant |
| `--dflash` | `drafter/dflash.q4_0.pack` | DFlash2 speculative decoding (`block=8`) |
| `--kv-dtype` | `fp8` | FP8 KV cache for high concurrency |
| `--slots` | `18` | Fills usable 128 GB RAM (~12.5 GiB OS headroom) |
| `--max-model-len` | `262144` | Native 256K context |

## Other sizes

- Need even higher concurrency and throughput? See the [2× DGX Spark TP=2 Tessera recipe](../../2x/exlr8-tessera/README.md) (`2,338.3 A` RealMark, `30× 262K` slots, `156 tok/s` C=1 / `368 tok/s` C=4).
- Looking for the Docker/gr8 variant? See [1× DGX Spark exlr8-gr8](../exlr8-gr8/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.4.15` (`f185ccbb5bd083338d9e7685a0a4f25df7001ee1`)
- Weights: [kindlingai/Qwen3.8-Flash-Next-exlr8](https://huggingface.co/kindlingai/Qwen3.8-Flash-Next-exlr8) (`9eac06b31c42a4e3a2811823d66e3dddf13ac019`)

## License

Apache-2.0. Model weights remain subject to their upstream license.
