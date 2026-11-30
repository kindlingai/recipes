# Qwen3.8-Flash-Next on 2× DGX Spark TP=2 (Tessera · EXLR8 3.00-bit)

![Recipe Card](docs/card.png)

Native tensor-parallel (`TP=2`) inference for **Qwen3.8-Flash-Next (EXLR8 3.00-bit)** across **two NVIDIA DGX Sparks (256 GB total)** using [Tessera](https://github.com/kindlingai/tessera) (`v0.4.15`) with FP8 KV cache and DFlash2 speculative decoding.

## Results

- **Official RealMark (RIPAL):** **`2,338.3 A`** — **`+36.7%`** faster than vLLM NVFP4 (`1,710.2 A`) and **`2.14×`** faster than TensorFold NVFP4 (`1,094.6 A`) on the exact same 2× Spark hardware.
- **Shallow Speed:** **`156.1 tok/s`** single-stream (`C=1`), **`368.0 tok/s`** aggregate at `C=4` (`390.4` peak), and **`245.5 tok/s`** live across **`30` simultaneous streams**.
- **Capacity:** **30 dedicated 262K-token slots** (`7,864,320` FP8 KV tokens) across 2× DGX Sparks.
- **862-Task Frozen Quality Eval:** **`87.59%`** pooled (`755/862`, **#1**) vs TensorFold NVFP4 (`87.12%`) and vLLM NVFP4 (`86.77%`).

![Official RealMark Speed & Capacity Comparison](docs/qwen38-realmark-table.png)

![862-Task Frozen Quality Eval — EXLR8 3-Bit vs 4-Bit NVFP4](docs/qwen38-quality-table.png)

### Live Speed Captures (TP=2)

**Sequential Concurrency Ramp (C=1 → C=2 → C=3 → C=4: `156 → 252 → 325 → 368 tok/s`):**

![TP=2 Concurrency Ramp](docs/qw38-tp2-ramp-1-2-3-4.gif)

**Single Stream (C=1: `156.1 tok/s`):**

![TP=2 C=1](docs/qw38-tp2-c1.gif)

**4 Concurrent Streams (C=4: `368.0 tok/s` aggregate):**

![TP=2 C=4](docs/qw38-tp2-c4.gif)

## Quickstart

1. Install **Tessera `v0.4.15`** on both DGX Sparks from [kindlingai/tessera](https://github.com/kindlingai/tessera/releases/tag/v0.4.15).
2. Download [kindlingai/Qwen3.8-Flash-Next-exlr8](https://huggingface.co/kindlingai/Qwen3.8-Flash-Next-exlr8) onto both nodes:

```bash
huggingface-cli download kindlingai/Qwen3.8-Flash-Next-exlr8 \
  --revision 9eac06b31c42a4e3a2811823d66e3dddf13ac019 \
  --local-dir ./Qwen3.8-Flash-Next-exlr8
```

3. Start the TP=2 worker on **Node 2** and the coordinator on **Node 1** (replace `<NODE1_IP>` with your high-speed ConnectX-7 / LAN IP):

```bash
# On Node 2 (rank 1):
tessera-serve \
  --model ./Qwen3.8-Flash-Next-exlr8 \
  --manifest ./Qwen3.8-Flash-Next-exlr8/manifests/exlr8-manifest-bit300.json \
  --dflash ./Qwen3.8-Flash-Next-exlr8/drafter/dflash.q4_0.pack \
  --kv-dtype fp8 \
  --slots 30 \
  --max-model-len 262144 \
  --tp 2 --rank 1 --master <NODE1_IP>:29500

# On Node 1 (rank 0, serves OpenAI API on :8100):
tessera-serve \
  --model ./Qwen3.8-Flash-Next-exlr8 \
  --manifest ./Qwen3.8-Flash-Next-exlr8/manifests/exlr8-manifest-bit300.json \
  --dflash ./Qwen3.8-Flash-Next-exlr8/drafter/dflash.q4_0.pack \
  --kv-dtype fp8 \
  --slots 30 \
  --max-model-len 262144 \
  --tp 2 --rank 0 --master <NODE1_IP>:29500 \
  --host 0.0.0.0 --port 8100
```

## What you need

- **2× NVIDIA DGX Spark (GB10, 128 GB each)** linked over ConnectX-7 / high-speed LAN
- **~65 GB** free NVMe per node for EXLR8 3.00-bit weights + DFlash2 drafter
- **Tessera `v0.4.15`** (`kindlingai/tessera`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--tp 2` | `2` | 2-node tensor parallelism |
| `--manifest` | `exlr8-manifest-bit300.json` | EXLR8 3.00-bit quant |
| `--dflash` | `drafter/dflash.q4_0.pack` | DFlash2 speculative decoding (`block=8`) |
| `--kv-dtype` | `fp8` | FP8 KV cache |
| `--slots` | `30` | 30 dedicated 262K-token slots (7.86M KV tokens) |
| `--max-model-len` | `262144` | Native 256K context |

## Other sizes

- Running on a single Spark? See the [1× DGX Spark Tessera recipe](../../1x/exlr8-tessera/README.md) (`1,934.4 A` RealMark, `18` slots).
- Looking for the Docker/gr8 variant? See [2× DGX Spark exlr8-gr8](../exlr8-gr8/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.4.15` (`f185ccbb5bd083338d9e7685a0a4f25df7001ee1`)
- Weights: [kindlingai/Qwen3.8-Flash-Next-exlr8](https://huggingface.co/kindlingai/Qwen3.8-Flash-Next-exlr8) (`9eac06b31c42a4e3a2811823d66e3dddf13ac019`)

## License

Apache-2.0. Model weights remain subject to their upstream license.
