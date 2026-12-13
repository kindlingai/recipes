# Agent Notes
- Native Tessera Metal recipe for Mac mini (M4); requires `tesserax >=0.7.5`. No Docker image is needed.
- `recipe.toml` pins the weights to `7f98ec7913b7bd4844b8e7da8015f1a77a13ba1f` and serves `task = "embed"` at `max_model_len = 32768` (4 default slots, no KV cache). Keep it, `.env.example` and `kindling.json` in step.
- `tessera.bytes` (`1564478208`) is `need` from `tesserax --recipe . size` on Metal (tesserax 0.7.5, Apple M2 Max).
- Verified on an Apple M2 Max with Metal only (load, `task embed`, `/v1/embeddings`); there are no benchmark numbers, so do not add any without a run.
