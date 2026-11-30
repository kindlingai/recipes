# Inkling-2-Mini on 1× RTX 5090 (Tessera · EXLR8 bit225)

![Recipe Card](docs/card.png)

Native single-binary inference for **Inkling-2-Mini (EXLR8 bit225)** on **one NVIDIA GeForce RTX 5090 (32 GB)** using [Tessera](https://github.com/kindlingai/tessera) with MXFP8 weights, FP8 KV cache, and DFlash speculative decoding.

## Results

- **Single-Stream Decode (C=1):** **`504.7 tok/s`** Math · **`426.0 tok/s`** JSON · **`343.8 tok/s`** Code · `249.1 tok/s` Prose (`0.04–0.06s` TTFT).
- **Concurrency:** `597.2 tok/s` sum (`400.1` e2e agg) at C=4 · **`821.8 tok/s`** sum (`659.5` e2e agg, `122–162 tok/s` per stream) at C=6 thinking.
- **Prefill:** `5,809 tok/s` at 4K · `8,925 tok/s` at 8K · **`13,470 tok/s`** at 16K · `13,029 tok/s` at 32K.
- **Footprint:** `27.98 GiB` VRAM loaded (`4.13 GiB` free headroom on 32 GB RTX 5090), `25.6s` boot.
- **Quality:** `93.10%` pooled on 1,362-task eval (`0.036584` KL vs BF16).

## Quickstart

1. Install **Tessera** from [kindlingai/tessera](https://github.com/kindlingai/tessera) (build with `cargo build --release --features cuda`).
2. Download the EXLR8 bit225 weights and bundled DFlash drafter from [kindlingai/inkling-2-mini-exlr8-bit225](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-bit225):

```bash
huggingface-cli download kindlingai/inkling-2-mini-exlr8-bit225 \
  --revision 13a7cf934dfa21be1c3bc897c76a3bc967bee98f \
  --local-dir ./inkling-2-mini-exlr8-bit225
```

3. Launch the OpenAI-compatible server on port `8100`:

```bash
tesserax --model ./inkling-2-mini-exlr8-bit225 serve \
  --host 0.0.0.0 --port 8100 \
  --served-model-name inkling-2-mini \
  --manifest bit225 --weight-dtype mxfp8 --dtype :operand=bf16 --kv-dtype fp8 \
  --draft ./inkling-2-mini-exlr8-bit225 --spec-adaptive \
  --max-model-len 32768 --slots 6 --max-batch-rows 2048 --reuse-prefix
```

## What you need

- **1× NVIDIA GeForce RTX 5090 (32 GB VRAM, Blackwell SM120)**
- **~15 GB** free NVMe disk space for EXLR8 bit225 weights + DFlash drafter
- **Tessera** (`kindlingai/tessera`, CUDA build)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `bit225` | EXLR8 2.25-bit quant (14.7 GB standalone pack) |
| `--weight-dtype` | `mxfp8` | MXFP8 tensor-core weights |
| `--kv-dtype` | `fp8` | FP8 KV cache |
| `--draft` / `--spec-adaptive` | model dir | Bundled adaptive DFlash speculative decoding (`block=8`) |
| `--max-model-len` / `--slots` | `32768` / `6` | 6 concurrent slots (`196K` KV pool, `27.98 GiB` VRAM loaded) |

## Other sizes

- Running on DGX Spark? See the [1× DGX Spark Tessera recipe](../../../dgx-spark/1x/exlr8-tessera/README.md) (`1,509.5` mean RealMark, `+24%` vs gr8 v1.7.1).
- Running on Apple Silicon? See the [1× Mac mini M4 Pro Tessera recipe](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md) (`34.3 tok/s` C=1 / `61.6 tok/s` C=4).
- Looking for the Docker/gr8 variant? See [1× RTX 5090 exlr8-gr8](../exlr8-gr8/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) (`v0.4.15` + RTX 5090 SM120 kernel PRs `#1352`, `#1356`, `#1357`, `#1360`, `#1370`)
- Weights: [kindlingai/inkling-2-mini-exlr8-bit225](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-bit225) (`13a7cf934dfa21be1c3bc897c76a3bc967bee98f`)

## License

Apache-2.0. Model weights remain subject to their upstream license.
