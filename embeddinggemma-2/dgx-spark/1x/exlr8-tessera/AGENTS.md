# Agent Notes
- Native Tessera CUDA binary recipe for DGX Spark (GB10); no Docker image required.
- Text tower only: Tessera's `eg2` arch loads EmbeddingGemma 2's text encoder; the audio and vision shards in the weights repo are not used.
- `tessera.bytes` (347,092,832): `need` from `tesserax --recipe . size` on a real DGX Spark GB10 (aarch64-linux) with tesserax 0.7.2 (commit e798c2714c015e7439565c445de73d67eaf764f3): weights 208,549,120 + load copy 138,412,032 + scratch 131,584 + kv 96, 4 slots, 4,096 tokens. `tesserax --recipe . task embed 'tea and toast'` returned a normalized 768-dimensional vector on a real DGX Spark GB10 (aarch64-linux).
- Keep `recipe.toml` (name, weights pin) in step with Tessera's built-in `embeddinggemma-2` recipe and `kindling.json`.
