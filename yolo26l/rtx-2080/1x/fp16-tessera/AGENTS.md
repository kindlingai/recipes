# Agent Notes
- Native Tessera `cuda` recipe for one NVIDIA RTX 2080 (Turing sm_75, 8 GB); requires `tesserax >=0.7.6`. No Docker image is required.
- Serves `POST /v1/detect` (multipart `file`, JSON `image`, or raw `image/*` body) and `GET /v1/models` on port 8100.
- `weight_dtype = "f16"` with `[lower.pins] activations = "f16"` is the measured winner on this platform (`12.89 ms` infer, `83.8 img/s` at C=4, `328 MiB` GPU memory).
- `tessera.bytes` (`222,222,336`) uses the conservative unified-memory `tesserax size` budget (includes `load_copy` headroom; discrete RTX 2080 `size --boot` `peak_device_used` is `226,492,416` bytes and `nvidia-smi` VRAM is `328 MiB`). Keep `recipe.toml` and `kindling.json` synchronized.
