# FLUX.3 klein EXLR8 on 1× Apple M2 Max (32 GB), Tessera

![Recipe Card](docs/card.png)

FLUX.3 klein (`5.6B+4B`, EXLR8 K4) image generation running natively on one Apple M2 Max (32 GB unified memory, 38-core GPU, Metal) with [Tessera](https://github.com/kindlingai/tessera) (`metal`) on `POST /v1/images/generations`.

## Results

Measured 2026-12-14 on one Apple M2 Max (32 GB, 38 GPU cores, `applegpu_g14`) with Tessera `0.8.0` (native Metal half-MMA FlashAttention-2, Apple7/8 half-MMA BF16 GEMM, native BF16 trellis I/O, 16 steps, seed 42):

| Resolution | Tuned p50 | Runs | Memory Budget (`tessera.bytes`) |
|---|---:|---|---:|
| **1024×1024** | **108.64 s** | 103.77–108.64 s | `8,491,055,616` bytes (7.91 GiB) |
| **512×512** | **24.43 s** | 24.09–24.50 s | `8,491,055,616` bytes (7.91 GiB) |

## Quickstart

1. Install **Tessera** `>=0.8.0`:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Start the server from this folder. `tesserax` downloads the pinned checkpoint on the first run:

```bash
cd flux3-klein/mac-m2-max/1x/exlr8-tessera
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Generate an image via `POST /v1/images/generations`:

```bash
curl -s http://127.0.0.1:8100/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"flux3-klein","prompt":"a red ceramic mug on an oak desk in morning light","size":"1024x1024","seed":42,"response_format":"b64_json"}' \
  | jq -r '.data[0].b64_json' | base64 -d > out.png
```

## What you need

- One Apple Silicon Mac with at least **16 GB** unified memory (measured on Apple M2 Max 32 GB, +17.05 GiB headroom)
- macOS with Metal 3+ support
- About **7 GB** free disk for the pinned EXLR8 weights
- **Tessera** `>=0.8.0`

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `task` | `"image"` | Serve image generation on `POST /v1/images/generations` |
| `served_model_name` | `"flux3-klein"` | Model id on the OpenAI-compatible API |
| `image_size` | `1024` | Maximum square generation size (supports 512×512 through 1024×1024) |
| `lower.compute` | `"bf16"` | Enables native Metal `flash_metal` (8×) and Apple7/8 `mm64_bf16_h16` (17×) fast paths |
| `lower.pins.activations` | `"bf16"` | Enables native BF16 `trellis_metal` I/O and halves activation bandwidth |

## Other sizes

- **FLUX.3 klein on 1x RTX 5090 (CUDA sm_120):** [`flux3-klein/rtx-5090/1x/exlr8-tessera`](../../../rtx-5090/1x/exlr8-tessera/README.md)
- **FLUX.3 klein on 1x RTX 4090 (24 GB, CUDA sm_89):** [`flux3-klein/rtx-4090/1x/exlr8-tessera`](../../../rtx-4090/1x/exlr8-tessera/README.md)
- **FLUX.3 klein on 1x RTX 3090 (24 GB, CUDA sm_86):** [`flux3-klein/rtx-3090/1x/exlr8-tessera`](../../../rtx-3090/1x/exlr8-tessera/README.md)

## Help

Ask on Discord (https://discord.gg/8EAvYPV2rE) or open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `flux3-klein-exlr8-tessera-1x-mac-m2-max` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.8.0`
- Weights: [kindlingai/flux-3-image-klein-exlr8](https://huggingface.co/kindlingai/flux-3-image-klein-exlr8) (`d35a95bfe886c8ff3570ab287816f9343e1272f0`)

## License

- **Recipe files:** MIT, see [LICENSE](../../../../LICENSE).
- **Model weights:** See the upstream license on [kindlingai/flux-3-image-klein-exlr8](https://huggingface.co/kindlingai/flux-3-image-klein-exlr8).
