# YOLO26s FP16 on 1× DGX Spark (GB10), Tessera

![Recipe Card](docs/card.png)

YOLO26s (`9.5M`, object detection (80 COCO classes)) running natively on one NVIDIA DGX Spark (Blackwell GB10, sm_121) with [Tessera](https://github.com/kindlingai/tessera) (`cuda`) on `POST /v1/detect`.

## Results

Measured 2026-12-13 on one NVIDIA DGX Spark (Blackwell GB10, sm_121) with Tessera (`aa5fd17e3`, shipping in `>=0.7.6`), 1280×720 JPEG input at `image_size = 640`:

| Metric | Value |
|---|---|
| Forward pass (infer) | **3.48 ms** |
| HTTP C=1 latency (p50 / p95) | **9.97 ms / 10.62 ms** (99.5 img/s) |
| HTTP C=4 aggregate throughput | **180.6 img/s** (16.9 ms p50) |
| GPU memory / process RSS | **371 MiB** / 280 MiB |
| Memory budget (`tessera.bytes`) | `189,193,472` bytes (180.4 MiB) |
| Model load time | 0.3 s |
| Parity (`bus.jpg`) | 5/5 on bus.jpg (max conf delta 0.0023, 0.15 px vs f32) |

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
  -F file=@photo.jpg -F model=yolo26s -F conf=0.25
```

## What you need

- One NVIDIA DGX Spark (Blackwell GB10, sm_121) with at least **1 GiB** free memory
- NVIDIA driver with CUDA 13 support
- About **20 MB** free disk for the pinned weights
- **Tessera** `>=0.7.6`

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `task` | `"detect"` | Serve object detection on `POST /v1/detect` |
| `served_model_name` | `"yolo26s"` | Model id on the API |
| `image_size` | `640` | Default square letterbox input resolution (px) |
| `weight_dtype` | `"f16"` | FP16 weights for GPU Tensor Core / SIMD throughput |
| `lower.pins.activations` | `"f16"` | FP16 activations cutting memory bandwidth and VRAM |

## Other sizes

- **YOLO26s on 1x RTX 2080 (CUDA sm_75, FP16):** [`yolo26s/rtx-2080/1x/fp16-tessera`](../../../rtx-2080/1x/fp16-tessera/README.md)
- **YOLO26s on 1x AMD Strix Halo (ROCm gfx1151, FP16):** [`yolo26s/strix-halo/1x/fp16-tessera`](../../../strix-halo/1x/fp16-tessera/README.md)
- **YOLO26s on 1x Apple Silicon Mac (Metal, FP16):** [`yolo26s/mac-studio/1x/fp16-tessera`](../../../mac-studio/1x/fp16-tessera/README.md)
- **YOLO26s on 1x x86-64 CPU (AVX-512 / AVX2, FP32):** [`yolo26s/cpu-x86-64/1x/fp32-tessera`](../../../cpu-x86-64/1x/fp32-tessera/README.md)
- **YOLO26s on 1x ARM64 CPU (SVE2 / NEON, FP32):** [`yolo26s/cpu-arm64/1x/fp32-tessera`](../../../cpu-arm64/1x/fp32-tessera/README.md)
- **YOLO26n (2.4M) on `dgx-spark`:** [`yolo26n/dgx-spark/1x/fp16-tessera`](../../../../yolo26n/dgx-spark/1x/fp16-tessera/README.md)
- **YOLO26m (20.4M) on `dgx-spark`:** [`yolo26m/dgx-spark/1x/fp16-tessera`](../../../../yolo26m/dgx-spark/1x/fp16-tessera/README.md)
- **YOLO26l (24.8M) on `dgx-spark`:** [`yolo26l/dgx-spark/1x/fp16-tessera`](../../../../yolo26l/dgx-spark/1x/fp16-tessera/README.md)
- **YOLO26x (55.7M) on `dgx-spark`:** [`yolo26x/dgx-spark/1x/fp16-tessera`](../../../../yolo26x/dgx-spark/1x/fp16-tessera/README.md)

## Help

Ask on Discord (https://discord.gg/8EAvYPV2rE) or open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `yolo26s-fp16-tessera-1x-spark` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.7.6` (measured on `aa5fd17e3`)
- Weights: [Ultralytics/YOLO26](https://huggingface.co/Ultralytics/YOLO26) `yolo26s.pt` (`070ac3c51435984d992ba92eb3f234daf4e4500d`)

## License

- **Recipe files:** MIT, see [LICENSE](../../../../LICENSE).
- **Model weights (`Ultralytics/YOLO26` `yolo26s.pt`):** Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**, matching upstream [Ultralytics YOLO](https://github.com/ultralytics/ultralytics/blob/main/LICENSE). Commercial deployments without AGPL-3.0 compliance require an Ultralytics Enterprise License.
