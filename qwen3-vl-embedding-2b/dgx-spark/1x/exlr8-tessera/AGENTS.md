# Agent Notes
- Native Tessera CUDA recipe for DGX Spark (GB10); requires `tesserax >=0.7.2`. No Docker image is needed.
- `recipe.toml` pins the weights to `7f98ec7913b7bd4844b8e7da8015f1a77a13ba1f` and serves `task = "embed"` at `max_model_len = 32768` (4 default slots). Keep it, `.env.example` and `kindling.json` in step.
- `tessera.bytes` (`1564347328`) is `need` from `tesserax --recipe . size` on a GB10 with tesserax 0.7.2 (1242704640 weights, 320888832 load copy, 753664 scratch, 192 KV).
- Verified on a GB10 with tesserax 0.7.2: `task embed 'tea and toast'` returned a valid normalized 2048-dimensional vector. There are no speed, image or accuracy benchmarks, so do not add any without a run.
