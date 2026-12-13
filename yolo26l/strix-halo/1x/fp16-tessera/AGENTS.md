# Agent Notes
- Native Tessera `rocm` recipe for one AMD Strix Halo (Ryzen AI Max+ 395, Radeon 8060S, gfx1151); requires `tesserax >=0.7.6`. No Docker image is required.
- Serves `POST /v1/detect` (multipart `file`, JSON `image`, or raw `image/*` body) and `GET /v1/models` on port 8100.
- `weight_dtype = "f16"` with `[lower.pins] activations = "f16"` is the measured winner on this platform (`10.26 ms` infer, `109.4 img/s` at C=4, `350 MiB` GPU memory).
- `tessera.bytes` (`222,222,336`) is exact `need` from `tesserax --recipe . size`. Keep `recipe.toml` and `kindling.json` synchronized.
