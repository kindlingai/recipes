# YOLOE-26L FP16 on 1× Mac Studio (Apple Silicon), Tessera

![Recipe Card](docs/card.png)

YOLOE-26L (`25M+63M`, open-vocabulary object detection with MobileCLIP2-B text prompts) running natively on one Apple Silicon Mac (measured on Apple M2 Max, 32 GiB unified memory) with [Tessera](https://github.com/kindlingai/tessera) (`metal`) on `POST /v1/detect`.

## Results

Measured 2026-12-13 on one Apple Silicon Mac (measured on Apple M2 Max, 32 GiB unified memory) with Tessera (`aa5fd17e3`, shipping in `>=0.7.6`), 1280×720 JPEG input at `image_size = 640`:

| Metric | Value |
|---|---|
| Forward pass (infer) | **21.86 ms** |
| HTTP C=1 latency (p50 / p95) | **24.52 ms / 24.81 ms** (40.7 img/s) |
| HTTP C=4 aggregate throughput | **52.1 img/s** (75.7 ms p50) |
| GPU memory / process RSS | **336 MiB** / 1072 MiB |
| Memory budget (`tessera.bytes`) | `572,296,192` bytes (545.8 MiB) |
| Model load time | 0.51 s |
| Parity (`bus.jpg`) | 7/7 open-vocab detections on bus.jpg (matches CUDA f16 reference) |

## Quickstart

1. Install **Tessera** `>=0.7.6`:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Start the server from this folder. `tesserax` downloads the pinned checkpoint on the first run:

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Send an image to `POST /v1/detect` (multipart form, JSON base64, or raw `image/*` with query parameters):

```bash
curl -s http://127.0.0.1:8100/v1/detect \
  -F file=@photo.jpg -F model=yoloe-26l -F conf=0.25

# Override open-vocabulary prompt classes per request:
curl -s http://127.0.0.1:8100/v1/detect \
  -F file=@photo.jpg -F model=yoloe-26l -F classes="person,bus,backpack"
```

## What you need

- One Apple Silicon Mac (measured on Apple M2 Max, 32 GiB unified memory) with at least **1 GiB** free memory
- macOS on Apple Silicon (Metal)
- About **330 MB** free disk for the pinned weights
- **Tessera** `>=0.7.6`

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `task` | `"detect"` | Serve object detection on `POST /v1/detect` |
| `served_model_name` | `"yoloe-26l"` | Model id on the API |
| `image_size` | `640` | Default square letterbox input resolution (px) |
| `weight_dtype` | `"f16"` | FP16 weights for GPU Tensor Core / SIMD throughput |
| `lower.pins.activations` | `"f16"` | FP16 activations cutting memory bandwidth and VRAM |
| `weights.extra.clip` | `kindlingai/mobileclip2-b-text` | Pinned MobileCLIP2-B text encoder for open-vocabulary prompts |
| `classes` | 14 default labels | Startup prompt bank; overridable per request via `classes` |

## Other sizes

- **YOLOE-26L on 1x RTX 2080 (CUDA sm_75, FP16):** [`yoloe-26l/rtx-2080/1x/fp16-tessera`](../../../rtx-2080/1x/fp16-tessera/README.md)
- **YOLOE-26L on 1x DGX Spark GB10 (CUDA sm_121, FP16):** [`yoloe-26l/dgx-spark/1x/fp16-tessera`](../../../dgx-spark/1x/fp16-tessera/README.md)
- **YOLOE-26L on 1x AMD Strix Halo (ROCm gfx1151, FP16):** [`yoloe-26l/strix-halo/1x/fp16-tessera`](../../../strix-halo/1x/fp16-tessera/README.md)
- **YOLOE-26L on 1x x86-64 CPU (AVX-512 / AVX2, FP32):** [`yoloe-26l/cpu-x86-64/1x/fp32-tessera`](../../../cpu-x86-64/1x/fp32-tessera/README.md)
- **YOLOE-26L on 1x ARM64 CPU (SVE2 / NEON, FP32):** [`yoloe-26l/cpu-arm64/1x/fp32-tessera`](../../../cpu-arm64/1x/fp32-tessera/README.md)
- **YOLO26s-Pose (10.4M) on `mac-studio`:** [`yolo26s-pose/mac-studio/1x/fp16-tessera`](../../../../yolo26s-pose/mac-studio/1x/fp16-tessera/README.md)

## Help

Ask on Discord (https://discord.gg/8EAvYPV2rE) or open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `yoloe-26l-fp16-tessera-1x-mac-studio` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.7.6` (measured on `aa5fd17e3`)
- Weights: [kindlingai/yoloe-26](https://huggingface.co/kindlingai/yoloe-26) `yoloe-26l-seg.pt` (`94f650b12c648dc8e438a69db337ece92f90d31e`)
- Text encoder weights: [kindlingai/mobileclip2-b-text](https://huggingface.co/kindlingai/mobileclip2-b-text) (`b71eaaba4eb2b77c83a3ef4d7bb2d808b10bb458`)

## License

- **Recipe files:** MIT, see [LICENSE](../../../../LICENSE).
- **YOLOE-26L weights (`kindlingai/yoloe-26`):** Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**, matching upstream [Ultralytics YOLO](https://github.com/ultralytics/ultralytics/blob/main/LICENSE). Commercial deployments without AGPL-3.0 compliance require an Ultralytics Enterprise License.
- **MobileCLIP2-B text encoder (`kindlingai/mobileclip2-b-text`):** Licensed under the **Apple Machine Learning Research Model License (AMLR)** ([LICENSE_MODEL](https://github.com/apple/ml-mobileclip/blob/main/LICENSE_MODEL)).
