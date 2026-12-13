# YOLO26s-Pose FP32 on 1× x86-64 CPU (AVX2 / AVX-512), Tessera

![Recipe Card](docs/card.png)

YOLO26s-Pose (`10.4M`, 17-keypoint human pose estimation (COCO-Pose)) running on CPU only (`backend = "host"`, `x86_64`) with native [Tessera](https://github.com/kindlingai/tessera) SIMD kernels on `POST /v1/detect`. No GPU or CUDA/ROCm driver is required.

## Results

Measured 2026-12-13 with Tessera (`aa5fd17e3`, shipping in `>=0.7.6`), `TESSERA_BACKEND=cpu`, 1280×720 JPEG input at `image_size = 640`:

| Host CPU | Forward pass | HTTP C=1 p50 / p95 | HTTP C=1 FPS | HTTP C=2 agg FPS | RSS | Load |
|---|---:|---:|---:|---:|---:|---:|
| **AMD Ryzen AI Max+ 395 32-thread AVX-512 CPU** (`f32`) | **30.59 ms** | **32.21 / 34.18 ms** | **30.5 img/s** | **33.4 img/s** (59.6 ms) | 241 MiB | 0.16 s |
| **Intel Core i9-9900K 16-thread AVX2 CPU** (`weight_dtype=f32`) | **88.32 ms** | **99.39 / 103.8 ms** | **10.1 img/s** | **10.6 img/s** (189.3 ms) | 233 MiB | 0.37 s |

- **`tesserax size` need (`f32`):** `130,625,536` bytes (124.6 MiB)
- **Parity (`bus.jpg`):** 4/4 person + 68 keypoints exact on bus.jpg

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
  -F file=@photo.jpg -F model=yolo26s-pose -F conf=0.25
```

## What you need

- Any `x86_64` host CPU (no GPU required) with at least **1 GiB** free RAM
- About **22 MB** free disk for the pinned weights
- **Tessera** `>=0.7.6`

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `task` | `"detect"` | Serve object detection on `POST /v1/detect` |
| `served_model_name` | `"yolo26s-pose"` | Model id on the API |
| `image_size` | `640` | Default square letterbox input resolution (px) |
| `weight_dtype` | `"f32"` | Bit-exact FP32 weights tuned for SIMD CPU execution |

## Other sizes

- **YOLO26s-Pose on 1x RTX 2080 (CUDA sm_75, FP16):** [`yolo26s-pose/rtx-2080/1x/fp16-tessera`](../../../rtx-2080/1x/fp16-tessera/README.md)
- **YOLO26s-Pose on 1x DGX Spark GB10 (CUDA sm_121, FP16):** [`yolo26s-pose/dgx-spark/1x/fp16-tessera`](../../../dgx-spark/1x/fp16-tessera/README.md)
- **YOLO26s-Pose on 1x AMD Strix Halo (ROCm gfx1151, FP16):** [`yolo26s-pose/strix-halo/1x/fp16-tessera`](../../../strix-halo/1x/fp16-tessera/README.md)
- **YOLO26s-Pose on 1x Apple Silicon Mac (Metal, FP16):** [`yolo26s-pose/mac-studio/1x/fp16-tessera`](../../../mac-studio/1x/fp16-tessera/README.md)
- **YOLO26s-Pose on 1x ARM64 CPU (SVE2 / NEON, FP32):** [`yolo26s-pose/cpu-arm64/1x/fp32-tessera`](../../../cpu-arm64/1x/fp32-tessera/README.md)
- **YOLOE-26L (25M+63M) on `cpu-x86-64`:** [`yoloe-26l/cpu-x86-64/1x/fp32-tessera`](../../../../yoloe-26l/cpu-x86-64/1x/fp32-tessera/README.md)

## Help

Ask on Discord (https://discord.gg/8EAvYPV2rE) or open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `yolo26s-pose-fp32-tessera-1x-cpu-x86-64` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.7.6` (measured on `aa5fd17e3`)
- Weights: [Ultralytics/YOLO26](https://huggingface.co/Ultralytics/YOLO26) `yolo26s-pose.pt` (`070ac3c51435984d992ba92eb3f234daf4e4500d`)

## License

- **Recipe files:** MIT, see [LICENSE](../../../../LICENSE).
- **Model weights (`Ultralytics/YOLO26` `yolo26s-pose.pt`):** Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**, matching upstream [Ultralytics YOLO](https://github.com/ultralytics/ultralytics/blob/main/LICENSE). Commercial deployments without AGPL-3.0 compliance require an Ultralytics Enterprise License.
