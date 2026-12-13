# YOLO26l FP16 on 1× Strix Halo (Ryzen AI Max+ 395), Tessera

![Recipe Card](docs/card.png)

YOLO26l (`24.8M`, object detection (80 COCO classes)) running natively on one AMD Strix Halo (Ryzen AI Max+ 395, Radeon 8060S, gfx1151) with [Tessera](https://github.com/kindlingai/tessera) (`rocm`) on `POST /v1/detect`.

## Results

Measured 2026-12-13 on one AMD Strix Halo (Ryzen AI Max+ 395, Radeon 8060S, gfx1151) with Tessera (`aa5fd17e3`, shipping in `>=0.7.6`), 1280×720 JPEG input at `image_size = 640`:

| Metric | Value |
|---|---|
| Forward pass (infer) | **10.26 ms** |
| HTTP C=1 latency (p50 / p95) | **13.37 ms / 15.85 ms** (70.3 img/s) |
| HTTP C=4 aggregate throughput | **109.4 img/s** (35.6 ms p50) |
| GPU memory / process RSS | **350 MiB** / 307 MiB |
| Memory budget (`tessera.bytes`) | `222,222,336` bytes (211.9 MiB) |
| Model load time | 0.33 s |
| Parity (`bus.jpg`) | 5/5 on bus.jpg (max conf delta 0.0002, 0.11 px vs f32) |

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
  -F file=@photo.jpg -F model=yolo26l -F conf=0.25
```

## What you need

- One AMD Strix Halo (or other ROCm-supported AMD GPU) with at least **1 GiB** free memory
- AMD ROCm 7.2+ driver and /dev/kfd access
- About **54 MB** free disk for the pinned weights
- **Tessera** `>=0.7.6`

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `task` | `"detect"` | Serve object detection on `POST /v1/detect` |
| `served_model_name` | `"yolo26l"` | Model id on the API |
| `image_size` | `640` | Default square letterbox input resolution (px) |
| `weight_dtype` | `"f16"` | FP16 weights for GPU Tensor Core / SIMD throughput |
| `lower.pins.activations` | `"f16"` | FP16 activations cutting memory bandwidth and VRAM |

## Other sizes

- **YOLO26l on 1x RTX 2080 (CUDA sm_75, FP16):** [`yolo26l/rtx-2080/1x/fp16-tessera`](../../../rtx-2080/1x/fp16-tessera/README.md)
- **YOLO26l on 1x DGX Spark GB10 (CUDA sm_121, FP16):** [`yolo26l/dgx-spark/1x/fp16-tessera`](../../../dgx-spark/1x/fp16-tessera/README.md)
- **YOLO26l on 1x Apple Silicon Mac (Metal, FP16):** [`yolo26l/mac-studio/1x/fp16-tessera`](../../../mac-studio/1x/fp16-tessera/README.md)
- **YOLO26n (2.4M) on `strix-halo`:** [`yolo26n/strix-halo/1x/fp16-tessera`](../../../../yolo26n/strix-halo/1x/fp16-tessera/README.md)
- **YOLO26s (9.5M) on `strix-halo`:** [`yolo26s/strix-halo/1x/fp16-tessera`](../../../../yolo26s/strix-halo/1x/fp16-tessera/README.md)
- **YOLO26m (20.4M) on `strix-halo`:** [`yolo26m/strix-halo/1x/fp16-tessera`](../../../../yolo26m/strix-halo/1x/fp16-tessera/README.md)
- **YOLO26x (55.7M) on `strix-halo`:** [`yolo26x/strix-halo/1x/fp16-tessera`](../../../../yolo26x/strix-halo/1x/fp16-tessera/README.md)

## Help

Ask on Discord (https://discord.gg/8EAvYPV2rE) or open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `yolo26l-fp16-tessera-1x-strix-halo` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.7.6` (measured on `aa5fd17e3`)
- Weights: [Ultralytics/YOLO26](https://huggingface.co/Ultralytics/YOLO26) `yolo26l.pt` (`070ac3c51435984d992ba92eb3f234daf4e4500d`)

## License

- **Recipe files:** MIT, see [LICENSE](../../../../LICENSE).
- **Model weights (`Ultralytics/YOLO26` `yolo26l.pt`):** Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**, matching upstream [Ultralytics YOLO](https://github.com/ultralytics/ultralytics/blob/main/LICENSE). Commercial deployments without AGPL-3.0 compliance require an Ultralytics Enterprise License.
