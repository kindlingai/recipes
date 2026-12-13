# Qwen3-VL-Embedding-8B on 1× DGX Spark (Tessera CUDA · exlr8 K4)

![Recipe Card](docs/card.png)

Text and image embeddings from **Qwen3-VL-Embedding-8B** (4096-dim, Matryoshka) in calibrated **exlr8 K4** on one **NVIDIA DGX Spark** (GB10, 128 GB unified memory) with native [Tessera](https://github.com/kindlingai/tessera) CUDA, on the OpenAI-compatible `/v1/embeddings` route.

## Results

- **Memory (`tesserax size`, CUDA, tesserax 0.7.2, DGX Spark GB10):** **`5.48 GB`** (`5,479,491,344` bytes: weights `4,836,763,136`, load copy `641,777,664`, scratch `950,272`, KV `272`) at `32768` context and `4` slots.
- **Smoke check (DGX Spark GB10, CUDA, tesserax 0.7.2):** `task embed 'tea and toast'` returned a valid normalized `4096`-dim vector.
- **Speed and accuracy:** not measured for this recipe. The same exlr8 K4 checkpoint is benchmarked on the gr8 engine in the [DGX Spark gr8 recipe](../../../../qwen3-vl-embedding-8b/dgx-spark/1x/exlr8-gr8/README.md) (a different engine, so its numbers do not carry over).
- **Context:** `32,768` tokens per input, `4` slots.

Verified on a DGX Spark (GB10) with tesserax 0.7.2: the recipe was sized and `task embed` ran on CUDA. No speed, image or accuracy figure was measured.

## Quickstart

1. Install **Tessera** `v0.7.2` or later:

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

- **1× DGX Spark** (GB10, 128 GB unified memory) or another NVIDIA GPU with enough free memory for `5.48 GB`
- A current NVIDIA driver with CUDA
- **~6 GB** free disk for the weights (`4.7 GB`)
- **Tessera** `v0.7.2+`

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--task` | `embed` | Serve `/v1/embeddings` |
| `--served-model-name` | `qwen3-vl-embedding-8b` | Model id on the API |
| `--max-model-len` | `32768` | Longest input, in tokens |

Pass `"dimensions": <n>` (any `1..4096`) to truncate and re-normalize the vector.

## Other sizes

- On Mac mini (M4)? See the [Metal recipe](../../../mac-mini-m4/1x/exlr8-tessera/README.md) (same checkpoint).
- On Strix Halo (Ryzen AI Max+ 395)? See the [ROCm recipe](../../../strix-halo/1x/exlr8-tessera/README.md) (same checkpoint).
- **2B** (smaller and faster, 2048-dim): [Qwen3-VL-Embedding-2B on DGX Spark (GB10)](../../../../qwen3-vl-embedding-2b/dgx-spark/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.7.2` (`e798c2714c015e7439565c445de73d67eaf764f3`)
- Weights: [kindlingai/Qwen3-VL-Embedding-8B-exlr8-k4](https://huggingface.co/kindlingai/Qwen3-VL-Embedding-8B-exlr8-k4) (`3028d460328defb90f3a53f336258fed714b4f6e`)

## License

Recipe files are Apache-2.0. Model weights are Apache-2.0.
