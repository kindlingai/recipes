# Agent Notes
- Native Tessera CPU (`backend = "host"`, `arch = "aarch64"`) recipe; requires `tesserax >=0.7.6`. No GPU or Docker image is required.
- Serves `POST /v1/detect` and `GET /v1/models` on port 8100.
- `tessera.bytes` (`604,897,024`) is exact `need` from `tesserax --recipe . size` for `weight_dtype = "f32"`. Keep `recipe.toml` and `kindling.json` synchronized.
