# Agent Notes
- Native Tessera `cuda` recipe for one NVIDIA DGX Spark (Blackwell GB10, sm_121); requires `tesserax >=0.7.6`. No Docker image is required.
- Serves `POST /v1/detect` (multipart `file`, JSON `image`, or raw `image/*` body) and `GET /v1/models` on port 8100.
- `weight_dtype = "f16"` with `[lower.pins] activations = "f16"` is the measured winner on this platform (`10.84 ms` infer, `91.2 img/s` at C=4, `587 MiB` GPU memory).
- `tessera.bytes` (`424,235,520`) is exact `need` from `tesserax --recipe . size`. Keep `recipe.toml` and `kindling.json` synchronized.
