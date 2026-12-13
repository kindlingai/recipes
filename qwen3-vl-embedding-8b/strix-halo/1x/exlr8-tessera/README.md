# Qwen3-VL-Embedding-8B on 1× Strix Halo (Tessera ROCm · exlr8 K4)

![Recipe Card](docs/card.png)

Text and image embeddings from **Qwen3-VL-Embedding-8B** (4096-dim, Matryoshka) in calibrated **exlr8 K4** on one **AMD Strix Halo** (Ryzen AI Max+ 395, Radeon 8060S, `gfx1151`, 128 GB unified memory) with native [Tessera](https://github.com/kindlingai/tessera) ROCm, on the OpenAI-compatible `/v1/embeddings` route.

## Results

Measured 2026-12-03 on AMD Ryzen AI Max+ 395 (Radeon 8060S, 128 GB) with Tessera `v0.4.19`, over HTTP through a router (35 ms round trip) while the service also served its usual clients:

- **Documents (~500 tokens each):** **`1,226 tok/s`** at 1 stream (`413 ms` p50) up to **`2,096 tok/s`** at 16 streams.
- **Queries (~15 tokens):** **`93 ms`** p50 / `135 ms` p95 at 1 stream, **`29 req/s`** at 8 streams (`277 ms` p50).
- **Memory (`tesserax size`):** **`6.69 GB`** (`5.44 GB` weights + `1.24 GB` load copy, no KV), well inside the shared 128 GB.
- **Context:** `32,768` tokens per input, `4` slots.

| Streams | Aggregate tok/s | Per stream tok/s | p50 latency |
|---:|---:|---:|---:|
| 1 | 1,226 | 1,226 | 0.41 s |
| 2 | 1,495 | 748 | 0.67 s |
| 4 | 1,807 | 452 | 1.19 s |
| 8 | 1,998 | 250 | 2.06 s |
| 16 | 2,096 | 131 | 3.98 s |

Method: one document per `/v1/embeddings` request, 40 prose documents written by inkling-2-mini, a unique tag per request, every batch shape warmed before timing. Quality is the same checkpoint as the DGX Spark recipe under [Other sizes](#other-sizes).

## Quickstart

1. Install **Tessera** `v0.4.19` or later:

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Start the server from this folder. `tesserax` downloads the pinned weights ([kindlingai/Qwen3-VL-Embedding-8B-exlr8-k4](https://huggingface.co/kindlingai/Qwen3-VL-Embedding-8B-exlr8-k4)) on the first run:

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Embed:

```bash
curl -s localhost:8100/v1/embeddings -H 'content-type: application/json' \
  -d '{"model":"qwen3-vl-embedding-8b","input":"tea and toast"}'
```

## What you need

- **1× AMD Strix Halo** (Ryzen AI Max+ 395, Radeon 8060S, `gfx1151`) with **≥ 8 GB** free unified memory
- Access to `/dev/kfd` and `/dev/dri` (the `video` and `render` groups)
- **~5 GB** free disk for the weights
- **Tessera** `v0.4.19+`

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--task` | `embed` | Serve `/v1/embeddings` |
| `--served-model-name` | `qwen3-vl-embedding-8b` | Model id on the API |
| `--max-model-len` | `32768` | Longest input, in tokens |

## Other sizes

- On a DGX Spark? See the [1× DGX Spark gr8 recipe](../../../dgx-spark/1x/exlr8-gr8/README.md) (same exlr8 K4 checkpoint, measured quality and throughput).
- On a DGX Spark with Tessera? See the [1× DGX Spark Tessera CUDA recipe](../../../dgx-spark/1x/exlr8-tessera/README.md) (same checkpoint).
- On a Mac? See the [1× Mac mini (M4) Tessera Metal recipe](../../../mac-mini-m4/1x/exlr8-tessera/README.md) (same checkpoint).
- **2B** (smaller and faster, 2048-dim): [Qwen3-VL-Embedding-2B on Strix Halo](../../../../qwen3-vl-embedding-2b/strix-halo/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.4.19` (`300a9bf3bbab5f4c3de82434851e012bb9f2a068`, image `ghcr.io/kindlingai/tessera:v0.4.19@sha256:4e4ea9d0cb101dd44469e1e1dc92a2473fd26620a0736b18949b4e24fe7b78f8`)
- Weights: [kindlingai/Qwen3-VL-Embedding-8B-exlr8-k4](https://huggingface.co/kindlingai/Qwen3-VL-Embedding-8B-exlr8-k4) (`3028d460328defb90f3a53f336258fed714b4f6e`)

## License

Recipe files are Apache-2.0. Model weights are Apache-2.0.
