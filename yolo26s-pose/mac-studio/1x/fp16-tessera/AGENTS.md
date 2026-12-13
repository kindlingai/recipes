# Agent Notes
- Native Tessera `metal` recipe for one Apple Silicon Mac (measured on Apple M2 Max, 32 GiB unified memory); requires `tesserax >=0.7.6`. No Docker image is required.
- Serves `POST /v1/detect` (multipart `file`, JSON `image`, or raw `image/*` body) and `GET /v1/models` on port 8100.
- `weight_dtype = "f16"` with `[lower.pins] activations = "f16"` is the measured winner on this platform (`8.85 ms` infer, `132.0 img/s` at C=4, `180 MiB` GPU memory).
- `tessera.bytes` (`191,211,776`) is exact `need` from `tesserax --recipe . size`. Keep `recipe.toml` and `kindling.json` synchronized.
