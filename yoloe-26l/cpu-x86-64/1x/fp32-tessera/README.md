# YOLOE-26L FP32 on 1× x86-64 CPU (AVX2 / AVX-512), Tessera

![Recipe Card](docs/card.png)

YOLOE-26L (`25M+63M`, open-vocabulary object detection with MobileCLIP2-B text prompts) running on CPU only (`backend = "host"`, `x86_64`) with native [Tessera](https://github.com/kindlingai/tessera) SIMD kernels on `POST /v1/detect`. No GPU or CUDA/ROCm driver is required.

## Results

Measured 2026-12-13 with Tessera (`aa5fd17e3`, shipping in `>=0.7.6`), `TESSERA_BACKEND=cpu`, 1280×720 JPEG input at `image_size = 640`:

| Host CPU | Forward pass | HTTP C=1 p50 / p95 | HTTP C=1 FPS | HTTP C=2 agg FPS | RSS | Load |
|---|---:|---:|---:|---:|---:|---:|
| **AMD Ryzen AI Max+ 395 32-thread AVX-512 CPU** (`f32`) | **78.69 ms** | **82.08 / 84.81 ms** | **12.1 img/s** | **12.4 img/s** (157.9 ms) | 665 MiB | 0.97 s |
| **Intel Core i9-9900K 16-thread AVX2 CPU** (`weight_dtype=f32`) | **279.18 ms** | **283.92 / 296.25 ms** | **3.59 img/s** | **3.73 img/s** (544.5 ms) | 658 MiB | 1.77 s |

- **`tesserax size` need (`f32`):** `604,897,024` bytes (576.9 MiB)
- **Parity (`bus.jpg`):** 4/4 + 7/7 open-vocab exact on bus.jpg

## Quickstart

1. Install **Tessera** `>=0.7.6`:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Start the server from this folder. On machines without a GPU, `tesserax` selects the CPU `host` backend automatically (or force it with `TESSERA_BACKEND=cpu`):

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Send an image to `POST /v1/detect`:

```bash
curl -s http://127.0.0.1:8100/v1/detect \
  -F file=@photo.jpg -F model=yoloe-26l -F conf=0.25

# Override open-vocabulary prompt classes per request:
curl -s http://127.0.0.1:8100/v1/detect \
  -F file=@photo.jpg -F model=yoloe-26l -F classes="person,bus,backpack"
```

## What you need

- Any `x86_64` host CPU (no GPU required) with at least **1 GiB** free RAM
- About **330 MB** free disk for the pinned weights
- **Tessera** `>=0.7.6`

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `task` | `"detect"` | Serve object detection on `POST /v1/detect` |
| `served_model_name` | `"yoloe-26l"` | Model id on the API |
| `image_size` | `640` | Default square letterbox input resolution (px) |
| `weight_dtype` | `"f32"` | Bit-exact FP32 weights tuned for SIMD CPU execution |
| `weights.extra.clip` | `kindlingai/mobileclip2-b-text` | Pinned MobileCLIP2-B text encoder for open-vocabulary prompts |
| `classes` | 14 default labels | Startup prompt bank; overridable per request via `classes` |

## Other sizes

- **YOLOE-26L on 1x RTX 2080 (CUDA sm_75, FP16):** [`yoloe-26l/rtx-2080/1x/fp16-tessera`](../../../rtx-2080/1x/fp16-tessera/README.md)
- **YOLOE-26L on 1x DGX Spark GB10 (CUDA sm_121, FP16):** [`yoloe-26l/dgx-spark/1x/fp16-tessera`](../../../dgx-spark/1x/fp16-tessera/README.md)
- **YOLOE-26L on 1x AMD Strix Halo (ROCm gfx1151, FP16):** [`yoloe-26l/strix-halo/1x/fp16-tessera`](../../../strix-halo/1x/fp16-tessera/README.md)
- **YOLOE-26L on 1x Apple Silicon Mac (Metal, FP16):** [`yoloe-26l/mac-studio/1x/fp16-tessera`](../../../mac-studio/1x/fp16-tessera/README.md)
- **YOLOE-26L on 1x ARM64 CPU (SVE2 / NEON, FP32):** [`yoloe-26l/cpu-arm64/1x/fp32-tessera`](../../../cpu-arm64/1x/fp32-tessera/README.md)
- **YOLO26s-Pose (10.4M) on `cpu-x86-64`:** [`yolo26s-pose/cpu-x86-64/1x/fp32-tessera`](../../../../yolo26s-pose/cpu-x86-64/1x/fp32-tessera/README.md)

## Help

Ask on Discord (https://discord.gg/8EAvYPV2rE) or open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `yoloe-26l-fp32-tessera-1x-cpu-x86-64` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.7.6` (measured on `aa5fd17e3`)
- Weights: [kindlingai/yoloe-26](https://huggingface.co/kindlingai/yoloe-26) `yoloe-26l-seg.pt` (`94f650b12c648dc8e438a69db337ece92f90d31e`)
- Text encoder weights: [kindlingai/mobileclip2-b-text](https://huggingface.co/kindlingai/mobileclip2-b-text) (`b71eaaba4eb2b77c83a3ef4d7bb2d808b10bb458`)

## License

- **Recipe files:** MIT, see [LICENSE](../../../../LICENSE).
- **YOLOE-26L weights (`kindlingai/yoloe-26`):** Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**, matching upstream [Ultralytics YOLO](https://github.com/ultralytics/ultralytics/blob/main/LICENSE). Commercial deployments without AGPL-3.0 compliance require an Ultralytics Enterprise License.
- **MobileCLIP2-B text encoder (`kindlingai/mobileclip2-b-text`):** Licensed under the **Apple Machine Learning Research Model License (AMLR)** ([LICENSE_MODEL](https://github.com/apple/ml-mobileclip/blob/main/LICENSE_MODEL)).
