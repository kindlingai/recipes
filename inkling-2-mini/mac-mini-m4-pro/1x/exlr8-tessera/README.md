# Inkling-2-Mini on 1× Mac mini M4 Pro (Tessera Metal · EXLR8 bit225)

![Recipe Card](docs/card.png)

Native Apple Silicon Metal inference for **Inkling-2-Mini (EXLR8 bit225)** on an **Apple Mac mini (M4 Pro)** using [Tessera](https://github.com/kindlingai/tessera) with DFlash speculative decoding.

## Results

Decode throughput and 1,362-task eval numbers below were measured on revision `13a7cf93`; pinned revision `98e823b4` keeps the same `+0 B` footprint and improves KL to `0.031172`.

- **Single-Stream Decode (C=1):** **`34.3 tok/s`** (`0.49s` TTFT, 380 tokens in `11.54s`).
- **4 Concurrent Streams (C=4):** **`61.6 tok/s`** aggregate (`15.4 tok/s` per stream, `0.82s` TTFT, 1,360 tokens in `22.07s`).
- **Quality:** `0.031172` KL vs BF16 (`98e823b4`); `93.10%` pooled on 1,362-task eval (measured on revision `13a7cf93`).

### Live 1× Real-Time Captures

![Inkling-2-Mini Mac mini M4 Pro — Single Stream (34.3 tok/s)](docs/ink2-mac-mini-c1.gif)

![Inkling-2-Mini Mac mini M4 Pro — 4 Concurrent Streams (61.6 tok/s aggregate)](docs/ink2-mac-mini-c4.gif)

## Quickstart

1. Install **Tessera** from [kindlingai/tessera](https://github.com/kindlingai/tessera) on macOS (build with `cargo build --release --features metal`).
2. Download the EXLR8 bit225 weights and bundled DFlash drafter from [kindlingai/inkling-2-mini-exlr8-bit225](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-bit225):

```bash
huggingface-cli download kindlingai/inkling-2-mini-exlr8-bit225 \
  --revision 98e823b483cd0edaf7ed964300615d1625388f9b \
  --local-dir ./inkling-2-mini-exlr8-bit225
```

3. Launch the OpenAI-compatible server on port `8100`:

```bash
tesserax --model ./inkling-2-mini-exlr8-bit225 serve \
  --host 0.0.0.0 --port 8100 \
  --served-model-name inkling-2-mini \
  --manifest bit225 \
  --draft ./inkling-2-mini-exlr8-bit225 --spec-adaptive \
  --max-model-len 32768 --slots 4 --reuse-prefix
```

## What you need

- **1× Apple Mac mini (M4 Pro, 24 GB+ unified memory)**
- **~15 GB** free disk space for EXLR8 bit225 weights + DFlash drafter
- **Tessera** (`kindlingai/tessera`, macOS Metal build)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `bit225` | EXLR8 2.25-bit quant (14.7 GB standalone pack) |
| `--draft` / `--spec-adaptive` | model dir | Bundled adaptive DFlash speculative decoding |
| `--max-model-len` / `--slots` | `32768` / `4` | Up to 4 concurrent streams on unified memory |

## Other sizes

- Running on DGX Spark? See the [1× DGX Spark Tessera recipe](../../../dgx-spark/1x/exlr8-tessera/README.md) (`1,509.5` mean RealMark, `+24%` vs gr8 v1.7.1).
- Running on a desktop GPU? See the [1× RTX 5090 Tessera recipe](../../../rtx-5090/1x/exlr8-tessera/README.md) (`504.7 tok/s` Math / `343.8` Code / `821.8` C=6).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) (`v0.4.15`, Metal backend)
- Weights: [kindlingai/inkling-2-mini-exlr8-bit225](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-bit225) (`98e823b483cd0edaf7ed964300615d1625388f9b`)

## License

Apache-2.0. Model weights remain subject to their upstream license.
