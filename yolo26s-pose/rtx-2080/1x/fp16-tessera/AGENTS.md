# Agent Notes
- Native Tessera `cuda` recipe for one NVIDIA RTX 2080 (Turing sm_75, 8 GB); requires `tesserax >=0.7.6`. No Docker image is required.
- Serves `POST /v1/detect` (multipart `file`, JSON `image`, or raw `image/*` body) and `GET /v1/models` on port 8100.
- `weight_dtype = "f16"` with `[lower.pins] activations = "f16"` is the measured winner on this platform (`6.33 ms` infer, `151.5 img/s` at C=4, `300 MiB` GPU memory).
- `tessera.bytes` (`191,211,776`) uses the conservative unified-memory `tesserax size` budget (includes `load_copy` headroom; discrete RTX 2080 `size --boot` `peak_device_used` is `195,035,136` bytes and `nvidia-smi` VRAM is `300 MiB`). Keep `recipe.toml` and `kindling.json` synchronized.
