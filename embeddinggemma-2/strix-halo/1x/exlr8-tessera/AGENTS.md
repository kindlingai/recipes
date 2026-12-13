# Agent Notes
- Native Tessera ROCm binary recipe for Strix Halo (Ryzen AI Max+ 395); no Docker image required.
- Text tower only: Tessera's `eg2` arch loads EmbeddingGemma 2's text encoder; the audio and vision shards in the weights repo are not used.
- `tessera.bytes` (347,092,800): `need` from `tesserax --recipe . size` on a real AMD Strix Halo (Radeon 8060S Graphics, ROCm, x86_64-linux) with tesserax 0.7.2 (commit e798c2714c015e7439565c445de73d67eaf764f3): weights 208,549,120 + load copy 138,412,032 + scratch 131,584 + kv 64, 4 slots, 4,096 tokens. `tesserax --recipe . task embed` and `tesserax --recipe . serve` both ran; two POSTs to `/v1/embeddings` returned 200 with normalized 768-dimensional vectors and the server shut down cleanly.
- Keep `recipe.toml` (name, weights pin) in step with Tessera's built-in `embeddinggemma-2` recipe and `kindling.json`.
