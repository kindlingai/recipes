# Agent Notes
- Native Tessera CUDA recipe for DGX Spark (GB10); requires `tesserax >=0.7.2`. No Docker image is needed.
- `recipe.toml` pins the weights to `3028d460328defb90f3a53f336258fed714b4f6e` and serves `task = "embed"` at `max_model_len = 32768` (4 default slots). Keep it, `.env.example` and `kindling.json` in step.
- `tessera.bytes` (`5479491344`) is `need` from `tesserax --recipe . size` on a GB10 with tesserax 0.7.2 (4836763136 weights, 641777664 load copy, 950272 scratch, 272 KV).
- Verified on a GB10 with tesserax 0.7.2: `task embed 'tea and toast'` returned a valid normalized 4096-dimensional vector. There are no speed, image or accuracy benchmarks, so do not add any without a run.
