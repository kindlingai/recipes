# EmbeddingGemma 2 on 1× Strix Halo (Ryzen AI Max+ 395), Tessera ROCm (exlr8 K4)

![Recipe Card](docs/card.png)

Text embeddings from **EmbeddingGemma 2** (`google/embeddinggemma-2`, 271M-parameter text encoder, 24 layers, 768-dim, mean pooling, normalized) in calibrated **exlr8 K4** on one **AMD Strix Halo (Ryzen AI Max+ 395, Radeon 8060S, `gfx1151`, unified memory)** with native [Tessera](https://github.com/kindlingai/tessera) ROCm, on the OpenAI-compatible `/v1/embeddings` route.

## Results

No throughput or latency benchmark has been run for this recipe, so none is claimed (status `experimental`).

- **Memory (`tesserax size`):** `347.09 MB` (`347,092,800` B: `208.55 MB` weights, `138.41 MB` load copy, `0.13 MB` scratch, `64` B KV) for 4 slots at the 4,096-token default, from `tesserax 0.7.2 size` (`e798c27`) on a real AMD Strix Halo (Radeon 8060S Graphics, ROCm, x86_64-linux).
- **Quality:** Retrieval quality is the published `exlr8 K4` vs BF16 table in the [weights card](https://huggingface.co/kindlingai/embeddinggemma-2-exlr8-k4/blob/89e1767badd6f15cb3b9cad8293e72019daa9d58/README.md) (11 tasks): mean Δ +0.0003 (SciFact 0.8514 → 0.8520, NFCorpus 0.3691 → 0.3646, ArguAna 0.5887 → 0.5881, STS-B 0.8750 → 0.8744), top-10 overlap with BF16 86–93% on retrieval tasks.
- **Run check:** on a real AMD Strix Halo (Radeon 8060S Graphics, ROCm, x86_64-linux), tesserax 0.7.2: `tesserax --recipe . task embed` and `tesserax --recipe . serve` both ran; two POSTs to `/v1/embeddings` returned 200 with normalized 768-dimensional vectors and the server shut down cleanly. Throughput and latency were not measured.
- **Input length:** `1,024` tokens per text and up to `16` texts per launch, Tessera's default embedding shape.

## Quickstart

1. Install **Tessera** `v0.7.2` or later:

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Start the server from this folder. `tesserax` downloads the pinned weights ([kindlingai/embeddinggemma-2-exlr8-k4](https://huggingface.co/kindlingai/embeddinggemma-2-exlr8-k4), `0.69 GB` repo) on the first run:

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

Or let Tessera pick the recipe for this machine: `tesserax --recipe kindling:embeddinggemma-2 serve --host 0.0.0.0 --port 8100`.

3. Embed:

```bash
curl -s localhost:8100/v1/embeddings -H 'content-type: application/json' \
  -d '{"model":"embeddinggemma-2","input":"tea and toast"}'
```

## What you need

- **1× Strix Halo (Ryzen AI Max+ 395)** with **≥ 1 GB** free unified memory
- Access to `/dev/kfd` and `/dev/dri` (the `video` and `render` groups)
- **~0.7 GB** free disk for the weights
- **Tessera** `v0.7.2+`

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--task` | `embed` | Serve `/v1/embeddings` |
| `--served-model-name` | `embeddinggemma-2` | Model id on the API |

## Other sizes

- DGX Spark (GB10): [CUDA recipe](../../../dgx-spark/1x/exlr8-tessera/README.md)
- Mac mini (M4): [Metal recipe](../../../mac-mini-m4/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `embeddinggemma-2-exlr8-tessera-1x-strix-halo` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.7.2` (`eg2` arch; sized and run on `v0.7.2` `e798c2714c015e7439565c445de73d67eaf764f3`)
- Weights: [kindlingai/embeddinggemma-2-exlr8-k4](https://huggingface.co/kindlingai/embeddinggemma-2-exlr8-k4) (`89e1767badd6f15cb3b9cad8293e72019daa9d58`; upstream [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2))

## License

Recipe files are Apache-2.0. Model weights follow upstream [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2), listed as Apache-2.0 on its Hugging Face page.
