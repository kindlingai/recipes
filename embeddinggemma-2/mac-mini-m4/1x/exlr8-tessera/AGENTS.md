# Agent Notes
- Native Tessera Metal binary recipe for Mac mini (M4); no Docker image required.
- Text tower only: Tessera's `eg2` arch loads EmbeddingGemma 2's text encoder; the audio and vision shards in the weights repo are not used.
- `tessera.bytes` (347,485,952): `need` from `tesserax --recipe . size` on an Apple M2 Max (Metal, 32 GB, not an M4 Mac mini) with tesserax 0.7.5 (commit 879528e4ff0d0e6a61e67eeed557fb59d9beab4d): weights 208,549,120 + load copy 138,412,032 + scratch 524,800, no KV, 4 slots, 4,096 tokens. Not re-sized on an M4 Mac mini. `tesserax --recipe . task embed 'tea and toast'` returned a normalized 768-dimensional vector on an Apple M2 Max (Metal, 32 GB, not an M4 Mac mini).
- Keep `recipe.toml` (name, weights pin) in step with Tessera's built-in `embeddinggemma-2` recipe and `kindling.json`.
