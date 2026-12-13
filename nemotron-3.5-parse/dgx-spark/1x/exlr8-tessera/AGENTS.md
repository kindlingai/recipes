# Agent Notes
- Native Tessera CUDA recipe for one NVIDIA DGX Spark (GB10); requires `tesserax >=0.7.1`. No Docker image is needed.
- `recipe.toml` pins the weights to `f2661fd53a99f4bf042cfc24c1f581150023ce65` and sets `kv_store = "off"`. For a standalone client that requires `nvidia/nemotron-3.5-parse`, pass `--served-model-name nvidia/nemotron-3.5-parse` at startup. The recipe field rejects `/`.
- `tessera.bytes` is `3 GiB` (`3221225472`), a budget set by the maintainers. It was not taken from `tesserax --recipe . size`. Replace it with the `need` value once that is run on a GB10.
- The only verification is a smoke check on a GB10 with Tessera `0.7.1`: one synthetic page returned tags, bounding boxes and the text `Kindling 428`. There are no benchmark numbers, so do not add any without a run.
- Keep `recipe.toml`, `.env.example` and `kindling.json` in step.
