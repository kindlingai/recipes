# Agent Notes
- Native Tessera `cuda` recipe for 1x NVIDIA GeForce RTX 4090 (24 GB, Ada Lovelace sm_89); requires `tesserax >=0.8.0`. No Docker image is required.
- Serves `POST /v1/images/generations` and `GET /v1/models` on port 8100 with `served_model_name = "flux3-klein"`.
- Measured BF16 performance (16 steps): `12.48 s` p50 at `1024x1024` (`7550 MiB` live VRAM) and `2.10 s` p50 at `512x512` (`6214 MiB`).
- `tessera.bytes` (`7711047024`) is exact `need` from `tesserax size --task image --image-size 1024`. Keep `recipe.toml` and `kindling.json` synchronized.
