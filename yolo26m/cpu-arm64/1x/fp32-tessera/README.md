# YOLO26m FP32 on 1× ARM64 CPU (NEON), Tessera

![Recipe Card](docs/card.png)

YOLO26m (`20.4M`, object detection (80 COCO classes)) running on CPU only (`backend = "host"`, `aarch64`) with native [Tessera](https://github.com/kindlingai/tessera) SIMD kernels on `POST /v1/detect`. No GPU or CUDA/ROCm driver is required.

## Results

Measured 2026-12-13 with Tessera (`aa5fd17e3`, shipping in `>=0.7.6`), `TESSERA_BACKEND=cpu`, 1280×720 JPEG input at `image_size = 640`:

| Host CPU | Forward pass | HTTP C=1 p50 / p95 | HTTP C=1 FPS | HTTP C=2 agg FPS | RSS | Load |
|---|---:|---:|---:|---:|---:|---:|
| **ARM64 20-core SVE2 CPU (Grace GB10 host)** (`f32`) | **383.43 ms** | **393.33 / 414.08 ms** | **2.5 img/s** | **2.6 img/s** (767.1 ms) | 345 MiB | 0.26 s |
| **Apple M2 Max 12-core ARM64 NEON CPU** (`weight_dtype=bf16 (ARMv8.6)`) | **257.55 ms** | **257.6 / 305.4 ms** | **3.82 img/s** | **3.62 img/s** (527.6 ms) | 376 MiB | 0.13 s |

- **`tesserax size` need (`f32`):** `242,078,720` bytes (230.9 MiB)
- **Parity (`bus.jpg`):** 5/5 exact on bus.jpg (bit-exact f32)
- **Note on Apple Silicon:** `recipe.toml` defaults to `weight_dtype = "f32"` for universal bit-exact ARM64 execution; the Apple M2 Max row above was measured with `weight_dtype = "bf16"` on ARMv8.6 (`size --boot` `peak_rss` `391,954,432` bytes).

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
  -F file=@photo.jpg -F model=yolo26m -F conf=0.25
```

## What you need

- Any `aarch64` host CPU (no GPU required) with at least **1 GiB** free RAM
- About **44 MB** free disk for the pinned weights
- **Tessera** `>=0.7.6`

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `task` | `"detect"` | Serve object detection on `POST /v1/detect` |
| `served_model_name` | `"yolo26m"` | Model id on the API |
| `image_size` | `640` | Default square letterbox input resolution (px) |
| `weight_dtype` | `"f32"` | Bit-exact FP32 weights tuned for SIMD CPU execution |

## Other sizes

- **YOLO26m on 1x RTX 2080 (CUDA sm_75, FP16):** [`yolo26m/rtx-2080/1x/fp16-tessera`](../../../rtx-2080/1x/fp16-tessera/README.md)
- **YOLO26m on 1x DGX Spark GB10 (CUDA sm_121, FP16):** [`yolo26m/dgx-spark/1x/fp16-tessera`](../../../dgx-spark/1x/fp16-tessera/README.md)
- **YOLO26m on 1x AMD Strix Halo (ROCm gfx1151, FP16):** [`yolo26m/strix-halo/1x/fp16-tessera`](../../../strix-halo/1x/fp16-tessera/README.md)
- **YOLO26m on 1x Apple Silicon Mac (Metal, FP16):** [`yolo26m/mac-studio/1x/fp16-tessera`](../../../mac-studio/1x/fp16-tessera/README.md)
- **YOLO26m on 1x x86-64 CPU (AVX-512 / AVX2, FP32):** [`yolo26m/cpu-x86-64/1x/fp32-tessera`](../../../cpu-x86-64/1x/fp32-tessera/README.md)
- **YOLO26n (2.4M) on `cpu-arm64`:** [`yolo26n/cpu-arm64/1x/fp32-tessera`](../../../../yolo26n/cpu-arm64/1x/fp32-tessera/README.md)
- **YOLO26s (9.5M) on `cpu-arm64`:** [`yolo26s/cpu-arm64/1x/fp32-tessera`](../../../../yolo26s/cpu-arm64/1x/fp32-tessera/README.md)

## Help

Ask on Discord (https://discord.gg/8EAvYPV2rE) or open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `yolo26m-fp32-tessera-1x-cpu-arm64` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.7.6` (measured on `aa5fd17e3`)
- Weights: [Ultralytics/YOLO26](https://huggingface.co/Ultralytics/YOLO26) `yolo26m.pt` (`070ac3c51435984d992ba92eb3f234daf4e4500d`)

## License

- **Recipe files:** MIT, see [LICENSE](../../../../LICENSE).
- **Model weights (`Ultralytics/YOLO26` `yolo26m.pt`):** Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**, matching upstream [Ultralytics YOLO](https://github.com/ultralytics/ultralytics/blob/main/LICENSE). Commercial deployments without AGPL-3.0 compliance require an Ultralytics Enterprise License.
