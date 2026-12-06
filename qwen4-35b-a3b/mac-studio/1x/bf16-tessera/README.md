# Qwen4-35B-A3B Official BF16 on 1× Mac Studio (Apple Silicon)

![Recipe Card](docs/card.png)

Native Apple Silicon Metal 4 inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 40.96 GB host-resident PLE n-gram table, BF16 vision tower, native MTP drafter, and native 1M context) directly from official **BF16** weights (`99.3%` pure BF16 transformer/MoE/vision + load-time MXFP8 unembed head) sized for **128 GB–256 GB Mac Studio** with [Tessera](https://github.com/kindlingai/tessera). Uses `97.54 GB` (`90.84 GiB`) with a `1M` BF16 KV cache, `8` concurrent slots, and stateful prefix reuse.

## Results

Measured `2026-12-05` on **1× Mac Studio (Apple M5 Ultra, `applegpu_g17d`, 80-core GPU, Metal 4 `tensor_ops`, 256 GB unified / 240 GB working set, 1,228 GB/s, macOS 27.2)** with Tessera (`perf/m5-ultra-metal` `098a7c1d`) and official `Qwen/Qwen4-35B-A3B` (`c06f0c19`):

| Mode | Cold boot | Decode C=1 (code / prose / struct / count) | Concurrency (C=1 / C=2 / C=4 / C=8) | Cold prefill (8K / 32K / 128K) | Cached TTFT (8K / 32K / 128K) | Metal `size` |
|---|---:|---|---|---|---|---:|
| **Default (`1M` BF16 KV)** | `15.8 s` | `77.7 / 77.8 / 80.4 / 80.7 tok/s` | `79.6 / 136.6 / 204.0 / 301.0 tok/s` | `3,576 / 3,850 / 3,668 tok/s` | `0.10 / 0.18 / 0.24 s` | `97.54 GB` |
| **`--profile mtp` (MTP-3, `1M` BF16 KV)** | `50.9 s` | `121.6 / 104.7 / 148.7 / 131.6 tok/s` | `116.4 / 184.9 / 202.6 / 168.7 tok/s` | `3,416 / 3,403 / 3,417 tok/s` | `0.10 / 0.11 / 0.25 s` | `102.71 GB` |

- **Post-prefill decode:** `64.0 tok/s` @ 8K, `59.5 tok/s` @ 32K, `50.9 tok/s` @ 128K (`81.2 / 81.1 / 57.5 tok/s` with MTP-3).
- **Correctness & verification (`bench.py` + E2E):** 128K needle-in-a-haystack (`130,919` tokens) **PASS**, count-to-200 **PASS (3/3)**, stateful prefix reuse **PASS (445/446 cached)**, Vision E2E **PASS**, verified model sampling defaults (`t=0.8, top_p=0.95, top_k=20, min_p=0.1`), 0 suspect replies.

## Quickstart

1. Install **Tessera** (`tesserax-darwin-arm64`, built from `perf/m5-ultra-metal` `098a7c1d` or `>=v0.6.1`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Fetch this recipe and start the server (`tesserax` downloads official `Qwen/Qwen4-35B-A3B` BF16 weights, ~106 GB on internal SSD):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-bf16-tessera-1x-mac-studio && cd qwen4-35b-a3b-bf16-tessera-1x-mac-studio
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

For maximum single-stream decode speed (`121–149 tok/s`), use the built-in `--profile mtp` profile:

```bash
tesserax --recipe . --profile mtp serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion:

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about Apple Silicon."}],
  "max_tokens": 128
}'
```

## What you need

- **1× Apple Silicon Mac Studio with 128 GB, 192 GB, or 256 GB unified memory** (Apple M2/M3/M4/M5 Ultra or 128 GB Max)
- **~110 GB** free space on fast internal Apple NVMe SSD (`106 GB` official BF16 + 40.96 GB PLE safetensors)
- **Tessera** (`tesserax-darwin-arm64`, Metal 4 `tensor_ops` accelerated on Apple M5)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `[lower] compute` | `bf16` | Activates Metal 4 `matmul2d` for both dense (`tensor_mm_metal`) and grouped MoE (`moe_metal_tx_bf16`) prefill (`3.28×` speedup) |
| `[lower] barred` | `["lanes_bf16"]` | Keeps dense BF16 decode on native `lanes_metal_bf16` |
| `--head-dtype` | `mxfp8` | Block-32 FP8 unembed head (`0.51 GB` vs `1.02 GB` BF16; +90% C=1 decode with lossless 8-bit FP precision) |
| `--kv-dtype` | `bf16` | Native Metal BF16 paged KV cache (`3,576–3,850 tok/s` prefill, zero KV quantization loss) |
| `--max-model-len` / `--kv-cache-tokens` | `1048576` / `1048576` | Full native 1M context window (`8` concurrent slots, `301.0 tok/s` @ C=8) |
| `--max-batch-rows` | `2048` | Metal 4 prefill chunk size saturating dense + grouped MoE `matmul2d` |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes (`0.10–0.24 s` warm TTFT up to 128K) |
| `--sampling-defaults` | `model` | Applies verified `[config."generation_config.json"]` (`t=0.8, top_p=0.95, top_k=20, min_p=0.1`) |

## Built-in `--profile mtp`

Pass `--profile mtp` to enable native adaptive MTP-3 (`--mtp 3 --spec-adaptive`, `102.71 GB` Metal working set, `1M` BF16 KV, prefix reuse active). Single-stream decode jumps to `121.6` code / `104.7` prose / `148.7` structured / `131.6` counting tok/s while keeping `3,403–3,417 tok/s` prefill and `0.10–0.25 s` warm cached TTFT.

## Other sizes

- **64–256 GB Mac Studio / MacBook Pro (`EXLR8 k4`):** [1× Mac Studio EXLR8 `k4`](../exlr8-tessera/README.md) (`49.57 GB`, 1M BF16 KV, `88.7–93.4 tok/s` non-MTP / `122.3–148.7 tok/s` MTP-3)
- **24 GB Apple Silicon (`k2`):** [1× Mac mini (M4) EXLR8 `k2`](../../../mac-mini-m4/1x/exlr8-tessera/README.md) (`17.13 GB`, 128K FP8 KV, 2 slots)
- **32–48 GB Apple Silicon (`k3`):** [1× Mac mini (M4 Pro) EXLR8 `k3`](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md) (`22.80 GB`, 256K FP8 KV, optional `--mtp 2`)
- **128 GB DGX Spark (BF16→MXFP8):** [1× DGX Spark Official BF16](../../../dgx-spark/1x/bf16-tessera/README.md) (`2M` FP8 KV, 8 slots)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-bf16-tessera-1x-mac-studio` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) branch `perf/m5-ultra-metal` (`098a7c1d`, `tesserax-darwin-arm64`)
- Weights: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
