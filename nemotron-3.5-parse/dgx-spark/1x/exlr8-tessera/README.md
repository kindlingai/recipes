# Nemotron-3.5-Parse exlr8 K4 on 1× DGX Spark (GB10)

![Recipe Card](docs/card.png)

Document parsing with **Nemotron-3.5-Parse** in calibrated **exlr8 K4** ([kindlingai/Nemotron-3.5-Parse-exlr8-k4](https://huggingface.co/kindlingai/Nemotron-3.5-Parse-exlr8-k4)) on **one NVIDIA DGX Spark** (GB10), served natively by [Tessera](https://github.com/kindlingai/tessera) CUDA. The model reads a page image and returns layout classes, bounding boxes and markdown text. The quantized weights are about 0.65 GB, so the model fits next to other services on the box.

## Results

Checked on one DGX Spark (GB10) with Tessera `0.7.1` (CUDA), single rank. One synthetic page was parsed with a tagged OCR prompt and returned tags, bounding boxes and the text `Kindling 428`.

That is a smoke check. No speed or accuracy figure was measured for this recipe. The weights card ([kindlingai/Nemotron-3.5-Parse-exlr8-k4](https://huggingface.co/kindlingai/Nemotron-3.5-Parse-exlr8-k4)) reports the quantization quality against the BF16 reference.

## Quickstart

1. Install **Tessera** `0.7.1` or later:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Start the server from this folder. `tesserax` downloads the pinned weights on the first run:

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Parse a page. The prompt is the default task prompt from the [upstream model card](https://huggingface.co/nvidia/Nemotron-3.5-Parse); the image goes in as a data URL:

```bash
IMG=$(base64 -w0 page.png)
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "nemotron-3.5-parse",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMG"'"}}
  ]}],
  "temperature": 0,
  "skip_special_tokens": false,
  "max_tokens": 4096
}'
```

The upstream card describes the output tags and the post-processing that turns them into blocks.

## What you need

- One DGX Spark or other GB10 box. The recipe budgets **3 GiB** of memory.
- NVIDIA driver with CUDA 13 support.
- About 1 GB of free disk for the weights.
- **Tessera** `0.7.1` or later.

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `[weights].hf` | `kindlingai/Nemotron-3.5-Parse-exlr8-k4@f2661fd5` | Pinned weights revision |
| `kv_store` | `"off"` | No host-RAM prefix tier, because every page image is unique |
| `served_model_name` | `nemotron-3.5-parse` | Model ID on the API |
| `slots` | `1` | Parse one page at a time |

## Other sizes

- No other Nemotron-3.5-Parse recipe yet.

## Help

Ask on Discord (https://discord.gg/8EAvYPV2rE) or open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `nemotron-3.5-parse-exlr8-tessera-1x-spark` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.7.1` ([`8bb20627`](https://github.com/kindlingai/tessera/commit/8bb206272586e09e8285208225b5006d2e11c4f3)) or newer. Image `ghcr.io/kindlingai/tessera:0.7.1@sha256:172976fad6ec30b6a3e73f91dec76be995258816caee723bb2453fd44c794026` (multi-arch index).
- Weights: [kindlingai/Nemotron-3.5-Parse-exlr8-k4](https://huggingface.co/kindlingai/Nemotron-3.5-Parse-exlr8-k4) (`f2661fd53a99f4bf042cfc24c1f581150023ce65`), quantized from [nvidia/Nemotron-3.5-Parse](https://huggingface.co/nvidia/Nemotron-3.5-Parse).

## License

Recipe files are MIT, see [LICENSE](../../../../LICENSE). The model weights are licensed under the [OpenMDW License Agreement, version 1.1](https://openmdw.ai/license/1-1/) by NVIDIA. The bundled tokenizer is MIT licensed. The weights repository carries the `LICENSE`, `THIRD_PARTY_NOTICES.md` and `TOKENIZER_ATTRIBUTION.md` files.
