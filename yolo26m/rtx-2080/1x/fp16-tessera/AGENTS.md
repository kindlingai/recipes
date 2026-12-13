# Agent Notes
- Native Tessera `cuda` recipe for one NVIDIA RTX 2080 (Turing sm_75, 8 GB); requires `tesserax >=0.7.6`. No Docker image is required.
- Serves `POST /v1/detect` (multipart `file`, JSON `image`, or raw `image/*` body) and `GET /v1/models` on port 8100.
- `weight_dtype = "f16"` with `[lower.pins] activations = "f16"` is the measured winner on this platform (`10.09 ms` infer, `104.0 img/s` at C=4, `318 MiB` GPU memory).
- `tessera.bytes` (`213,410,048`) uses the conservative unified-memory `tesserax size` budget (includes `load_copy` headroom; discrete RTX 2080 `size --boot` `peak_device_used` is `213,909,504` bytes and `nvidia-smi` VRAM is `318 MiB`). Keep `recipe.toml` and `kindling.json` synchronized.
