# Inkling-2-Mini on 1× DGX Spark (Tessera · EXLR8 bit225)

![Recipe Card](docs/card.png)

Native single-binary inference for **Inkling-2-Mini (EXLR8 bit225)** on **one NVIDIA DGX Spark (GB10, 128 GB)** using [Tessera](https://github.com/kindlingai/tessera) with MXFP8 weights, FP8 KV cache, and adaptive DFlash speculative decoding.

## Results

Speed, RealMark, memory, and 1,362-task eval numbers below were measured on revision `13a7cf93`; pinned revision `98e823b4` keeps the same `+0 B` footprint and improves KL to `0.031172`.

- **Capacity (1M Native Default):** **5 concurrent 1M-token slots** (`5,242,880` FP8 KV tokens, `1,048,576` max context per chat, `~95.4 GiB` footprint / `~21 GiB` OS headroom on 128 GB Spark).
- **Official 3× H2H RealMark (RIPAL):** **`1,509.5` mean / `1,512.0` median** (`1,562.5` best) vs `gr8 v1.7.1` `1,217.4` mean / `1,214.3` median — **`+24.0%` mean / `+24.5%` median (3/3 wins)** (measured at `6× 131K` with `83.7 GiB` MemAvailable floor vs `8.7 GiB`).
- **Shallow Decode (C=1):** `90.8 tok/s` Code · `113.3 tok/s` JSON · `116.1 tok/s` Math (`58.0 tok/s` at 104K deep RealMark context).
- **Concurrency:** `174.0 tok/s` at C=2 · `231.8 tok/s` at C=4 · `307.3 tok/s` at C=6 · **`370.7 tok/s`** sum decode at C=8.
- **Prefill:** `2,830 tok/s` at 8K · `3,175 tok/s` at 16K · **`3,238 tok/s`** at 32K (`3,234 tok/s` RealMark C=1 prefill floor).
- **Quality:** `0.031172` KL vs BF16 (`98e823b4`); `93.10%` pooled on 1,362-task eval (measured on revision `13a7cf93`).

### Official RealMark H2H Cards (Median Runs)

![Tessera RealMark Median Run (1,512.0)](docs/realmark-tessera-median.png)

![gr8 v1.7.1 RealMark Median Run (1,214.3)](docs/realmark-gr8-median.png)

## Quickstart

1. Install **Tessera** from [kindlingai/tessera](https://github.com/kindlingai/tessera) (build with `cargo build --release --features cuda`).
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
  --manifest bit225 --weight-dtype mxfp8 --dtype :operand=bf16 --kv-dtype fp8 \
  --draft ./inkling-2-mini-exlr8-bit225 --spec-adaptive \
  --max-model-len 1048576 --slots 5 --max-batch-rows 2048 --reuse-prefix
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)**
- **~15 GB** free NVMe disk space for EXLR8 bit225 weights + DFlash drafter
- **Tessera** (`kindlingai/tessera`, CUDA build)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `bit225` | EXLR8 2.25-bit quant (14.7 GB standalone pack) |
| `--weight-dtype` | `mxfp8` | MXFP8 tensor-core weights |
| `--kv-dtype` | `fp8` | FP8 KV cache |
| `--draft` / `--spec-adaptive` | model dir | Bundled adaptive DFlash speculative decoding |
| `--max-model-len` / `--slots` | `1048576` / `5` | 1M native context × 5 concurrent slots (`5.24M` FP8 KV tokens, `~95.4 GiB` footprint / `~21 GiB` OS headroom) |

## Other sizes

- Running on a desktop GPU? See the [1× RTX 5090 Tessera recipe](../../../rtx-5090/1x/exlr8-tessera/README.md) (`504.7 tok/s` Math / `343.8` Code / `821.8` C=6).
- Running on Apple Silicon? See the [1× Mac mini M4 Pro Tessera recipe](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md) (`34.3 tok/s` C=1 / `61.6 tok/s` C=4).
- Looking for the Docker/gr8 variant? See [1× DGX Spark exlr8-gr8](../exlr8-gr8/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) (`v0.4.15` + Spark CUDA kernel tuning PRs)
- Weights: [kindlingai/inkling-2-mini-exlr8-bit225](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-bit225) (`98e823b483cd0edaf7ed964300615d1625388f9b`)

## License

Apache-2.0. Model weights remain subject to their upstream license.
