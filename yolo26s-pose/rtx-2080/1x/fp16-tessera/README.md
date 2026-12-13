# YOLO26s-Pose FP16 on 1× RTX 2080, Tessera

![Recipe Card](docs/card.png)

YOLO26s-Pose (`10.4M`, 17-keypoint human pose estimation (COCO-Pose)) running natively on one NVIDIA RTX 2080 (Turing sm_75, 8 GB) with [Tessera](https://github.com/kindlingai/tessera) (`cuda`) on `POST /v1/detect`.

## Results

Measured 2026-12-13 on one NVIDIA RTX 2080 (Turing sm_75, 8 GB) with Tessera (`aa5fd17e3`, shipping in `>=0.7.6`), 1280×720 JPEG input at `image_size = 640`:

| Metric | Value |
|---|---|
| Forward pass (infer) | **6.33 ms** |
| HTTP C=1 latency (p50 / p95) | **11.57 ms / 12.85 ms** (84.6 img/s) |
| HTTP C=4 aggregate throughput | **151.5 img/s** (25.3 ms p50) |
| GPU memory / process RSS | **300 MiB** / 228 MiB |
| Memory budget (`tessera.bytes`) | `191,211,776` bytes (182.4 MiB, conservative unified budget; discrete `peak_device_used` `195,035,136` bytes) |
| Model load time | 0.4 s |
| Parity (`bus.jpg`) | 4/4 person + 68 keypoints (<0.0005 conf, <0.3 px) |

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
  -F file=@photo.jpg -F model=yolo26s-pose -F conf=0.25
```

## What you need

- One NVIDIA RTX 2080 (or other CUDA GPU with Turing sm_75+) with at least **1 GiB** free memory
- NVIDIA driver with CUDA 13 support
- About **22 MB** free disk for the pinned weights
- **Tessera** `>=0.7.6`

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `task` | `"detect"` | Serve object detection on `POST /v1/detect` |
| `served_model_name` | `"yolo26s-pose"` | Model id on the API |
| `image_size` | `640` | Default square letterbox input resolution (px) |
| `weight_dtype` | `"f16"` | FP16 weights for GPU Tensor Core / SIMD throughput |
| `lower.pins.activations` | `"f16"` | FP16 activations cutting memory bandwidth and VRAM |

## Other sizes

- **YOLO26s-Pose on 1x DGX Spark GB10 (CUDA sm_121, FP16):** [`yolo26s-pose/dgx-spark/1x/fp16-tessera`](../../../dgx-spark/1x/fp16-tessera/README.md)
- **YOLO26s-Pose on 1x AMD Strix Halo (ROCm gfx1151, FP16):** [`yolo26s-pose/strix-halo/1x/fp16-tessera`](../../../strix-halo/1x/fp16-tessera/README.md)
- **YOLO26s-Pose on 1x Apple Silicon Mac (Metal, FP16):** [`yolo26s-pose/mac-studio/1x/fp16-tessera`](../../../mac-studio/1x/fp16-tessera/README.md)
- **YOLO26s-Pose on 1x x86-64 CPU (AVX-512 / AVX2, FP32):** [`yolo26s-pose/cpu-x86-64/1x/fp32-tessera`](../../../cpu-x86-64/1x/fp32-tessera/README.md)
- **YOLO26s-Pose on 1x ARM64 CPU (SVE2 / NEON, FP32):** [`yolo26s-pose/cpu-arm64/1x/fp32-tessera`](../../../cpu-arm64/1x/fp32-tessera/README.md)
- **YOLOE-26L (25M+63M) on `rtx-2080`:** [`yoloe-26l/rtx-2080/1x/fp16-tessera`](../../../../yoloe-26l/rtx-2080/1x/fp16-tessera/README.md)

## Help

Ask on Discord (https://discord.gg/8EAvYPV2rE) or open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `yolo26s-pose-fp16-tessera-1x-rtx2080` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.7.6` (measured on `aa5fd17e3`)
- Weights: [Ultralytics/YOLO26](https://huggingface.co/Ultralytics/YOLO26) `yolo26s-pose.pt` (`070ac3c51435984d992ba92eb3f234daf4e4500d`)

## License

- **Recipe files:** MIT, see [LICENSE](../../../../LICENSE).
- **Model weights (`Ultralytics/YOLO26` `yolo26s-pose.pt`):** Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**, matching upstream [Ultralytics YOLO](https://github.com/ultralytics/ultralytics/blob/main/LICENSE). Commercial deployments without AGPL-3.0 compliance require an Ultralytics Enterprise License.
