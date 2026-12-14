# Agent Notes
- Native Tessera `metal` recipe for Apple Silicon Macs (measured on 1x Apple M2 Max 32 GB, 38-core GPU); requires `tesserax >=0.8.0`. No Docker image is required.
- Serves `POST /v1/images/generations` and `GET /v1/models` on port 8100 with `served_model_name = "flux3-klein"`.
- Measured BF16 Metal performance (16 steps): `108.64 s` p50 at `1024x1024` and `24.43 s` p50 at `512x512`.
- `tessera.bytes` (`8491055616`) is exact `need` from `tesserax size --task image --image-size 1024` on Apple M2 Max. Keep `recipe.toml` and `kindling.json` synchronized.
