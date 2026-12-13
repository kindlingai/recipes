# Agent Notes
- Native Tessera ROCm recipe for AMD Strix Halo (gfx1151); requires `tesserax >=0.7.2`. No Docker image is needed. The host needs `/dev/kfd` and `/dev/dri` access (the `video` and `render` groups).
- `recipe.toml` pins the weights to `7f98ec7913b7bd4844b8e7da8015f1a77a13ba1f` and serves `task = "embed"` at `max_model_len = 32768` (4 default slots). Keep it, `.env.example` and `kindling.json` in step.
- `tessera.bytes` (`1564478528`) is `need` from `tesserax --recipe . size` on Strix Halo with tesserax 0.7.2 (1242704640 weights, 320888832 load copy, 884736 scratch, 320 KV).
- Verified on Strix Halo with tesserax 0.7.2: `serve` answered two `/v1/embeddings` POSTs with 200 and normalized 2048-dimensional vectors, and shut down cleanly. Prefer `serve`: the one-shot `task embed` returned the correct vector but segfaulted on exit in `libamdhip64.so.7.2`.
- There are no speed, image or accuracy benchmarks, so do not add any without a run.
