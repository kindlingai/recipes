# Qwen3-VL-Embedding-2B on 1× Mac mini M4 (Tessera Metal · exlr8 K4)

![Recipe Card](docs/card.png)

Text and image embeddings from **Qwen3-VL-Embedding-2B** (2048-dim, Matryoshka) in calibrated **exlr8 K4** on one **Apple Mac mini (M4)** (any Apple Silicon Mac with enough unified memory) with native [Tessera](https://github.com/kindlingai/tessera) Metal, on the OpenAI-compatible `/v1/embeddings` route.

## Results

- **Memory (`tesserax size`, Metal, tesserax 0.7.5, Apple M2 Max):** **`1.56 GB`** at `32768` context and `4` slots, with no KV cache.
- **Smoke check (Apple M2 Max, Metal, tesserax 0.7.5):** the recipe loaded in `9.0 s`; `task embed` and `/v1/embeddings` returned `2048`-dim vectors, and `dimensions` truncation worked.
- **Speed and accuracy:** not measured for this recipe. The same exlr8 K4 checkpoint is benchmarked on the gr8 engine in the [DGX Spark gr8 recipe](../../../../qwen3-vl-embedding-2b/dgx-spark/1x/exlr8-gr8/README.md) (a different engine, so its numbers do not carry over).
- **Context:** `32,768` tokens per input, `4` slots.

## Quickstart

1. Install **Tessera** `v0.7.5` or later:

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Start the server from this folder. `tesserax` downloads the pinned weights ([kindlingai/Qwen3-VL-Embedding-2B-exlr8-k4](https://huggingface.co/kindlingai/Qwen3-VL-Embedding-2B-exlr8-k4)) on the first run:

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Embed:

```bash
curl -s localhost:8100/v1/embeddings -H 'content-type: application/json' \
  -d '{"model":"qwen3-vl-embedding-2b","input":"tea and toast"}'
```

## What you need

- **1× Apple Silicon Mac** (Mac mini M4 or better) with `1.56 GB` of unified memory to spare
- macOS with a Metal-capable `tesserax` build (`tesserax-darwin-arm64`)
- **~2 GB** free disk for the weights (`1.3 GB`)
- **Tessera** `v0.7.5+`

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--task` | `embed` | Serve `/v1/embeddings` |
| `--served-model-name` | `qwen3-vl-embedding-2b` | Model id on the API |
| `--max-model-len` | `32768` | Longest input, in tokens |

Pass `"dimensions": <n>` (any `1..2048`) to truncate and re-normalize the vector.

## Other sizes

- On DGX Spark (GB10)? See the [CUDA recipe](../../../dgx-spark/1x/exlr8-tessera/README.md) (same checkpoint).
- On Strix Halo (Ryzen AI Max+ 395)? See the [ROCm recipe](../../../strix-halo/1x/exlr8-tessera/README.md) (same checkpoint).
- **8B** (higher quality, 4096-dim): [Qwen3-VL-Embedding-8B on Mac mini (M4)](../../../../qwen3-vl-embedding-8b/mac-mini-m4/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.7.5` (`879528e4ff0d0e6a61e67eeed557fb59d9beab4d`)
- Weights: [kindlingai/Qwen3-VL-Embedding-2B-exlr8-k4](https://huggingface.co/kindlingai/Qwen3-VL-Embedding-2B-exlr8-k4) (`7f98ec7913b7bd4844b8e7da8015f1a77a13ba1f`)

## License

Recipe files are Apache-2.0. Model weights are Apache-2.0.
