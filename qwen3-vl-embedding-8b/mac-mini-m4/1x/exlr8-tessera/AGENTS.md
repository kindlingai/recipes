# Agent Notes
- Native Tessera Metal recipe for Mac mini (M4); requires `tesserax >=0.7.5`. No Docker image is needed.
- `recipe.toml` pins the weights to `3028d460328defb90f3a53f336258fed714b4f6e` and serves `task = "embed"` at `max_model_len = 32768` (4 default slots, no KV cache). Keep it, `.env.example` and `kindling.json` in step.
- `tessera.bytes` (`5479753216`) is `need` from `tesserax --recipe . size` on Metal (tesserax 0.7.5, Apple M2 Max).
- There are no benchmark numbers for this recipe; do not add any without a run.
