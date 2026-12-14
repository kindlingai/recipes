# FLUX.3 klein EXLR8 on 1× RTX 4090 (24 GB), Tessera

![Recipe Card](docs/card.png)

FLUX.3 klein (`5.6B+4B`, EXLR8 K4) image generation running natively on one NVIDIA GeForce RTX 4090 (24 GB, Ada Lovelace sm_89) with [Tessera](https://github.com/kindlingai/tessera) (`cuda`) on `POST /v1/images/generations`.

## Results

Measured 2026-12-14 on one NVIDIA GeForce RTX 4090 (24 GB, Ada Lovelace sm_89) with Tessera `0.8.0` (`Compute::Bf16` + BF16 activations, 16 steps, seed 42, warmup + 3 runs):

| Resolution | Tuned p50 | Baseline F32 p50 | Live VRAM | Parity vs F32 |
|---|---:|---:|---:|---|
| **1024×1024** | **12.48 s** | 14.40 s | **7550 MiB** (7.37 GiB) | PSNR 44.08 dB, cos 0.99995 (measured on shared CUDA BF16 stack, seed 42) |
| **512×512** | **2.10 s** | 2.31 s | **6214 MiB** (6.07 GiB) | PSNR 35.43 dB, cos 0.99963 (measured on shared CUDA BF16 stack, seed 42) |

Memory budget (`tessera.bytes`): `7,711,047,024` bytes (7.18 GiB).

## Quickstart

1. Install **Tessera** `>=0.8.0`:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Start the server from this folder. `tesserax` downloads the pinned checkpoint on the first run:

```bash
cd flux3-klein/rtx-4090/1x/exlr8-tessera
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

- One NVIDIA GeForce RTX 4090 (24 GB, Ada Lovelace sm_89) with at least **10 GiB** free VRAM
- NVIDIA driver with CUDA 13 support
- About **7 GB** free disk for the pinned EXLR8 weights
- **Tessera** `>=0.8.0`

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `task` | `"image"` | Serve image generation on `POST /v1/images/generations` |
| `served_model_name` | `"flux3-klein"` | Model id on the OpenAI-compatible API |
| `image_size` | `1024` | Maximum square generation size (supports 512×512 through 1024×1024) |
| `lower.compute` | `"bf16"` | Enables consumer CUDA BF16 tensor-core attention and GEMM fast paths |
| `lower.pins.activations` | `"bf16"` | Cuts activation memory footprint and DRAM bandwidth |

## Other sizes

- **FLUX.3 klein on 1x RTX 5090 (CUDA sm_120):** [`flux3-klein/rtx-5090/1x/exlr8-tessera`](../../../rtx-5090/1x/exlr8-tessera/README.md)
- **FLUX.3 klein on 1x RTX 3090 (24 GB) (CUDA sm_86):** [`flux3-klein/rtx-3090/1x/exlr8-tessera`](../../../rtx-3090/1x/exlr8-tessera/README.md)

- **FLUX.3 klein on 1x Apple M2 Max (32 GB, Metal):** [`flux3-klein/mac-m2-max/1x/exlr8-tessera`](../../../mac-m2-max/1x/exlr8-tessera/README.md)

## Help

Ask on Discord (https://discord.gg/8EAvYPV2rE) or open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `flux3-klein-exlr8-tessera-1x-rtx4090` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.8.0`
- Weights: [kindlingai/flux-3-image-klein-exlr8](https://huggingface.co/kindlingai/flux-3-image-klein-exlr8) (`d35a95bfe886c8ff3570ab287816f9343e1272f0`)

## License

- **Recipe files:** MIT, see [LICENSE](../../../../LICENSE).
- **Model weights:** See the upstream license on [kindlingai/flux-3-image-klein-exlr8](https://huggingface.co/kindlingai/flux-3-image-klein-exlr8).
