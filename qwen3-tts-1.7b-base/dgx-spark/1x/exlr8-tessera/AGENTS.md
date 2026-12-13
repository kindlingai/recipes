# Agent Notes
- Native Tessera CUDA recipe for one NVIDIA DGX Spark (GB10); requires `tesserax >=0.7.1`. No Docker image is needed.
- `recipe.toml` pins the weights to `69bb34be878c03d34f104b714a1bec349a368a89`, selects `manifest = "k4"` and pins the speech tokenizer through `[weights.extra].codec_path = "Qwen/Qwen3-TTS-Tokenizer-12Hz@7dd38ad4e9bad454aae9cd937d0cd577604fe229"`. Keep both pins, `.env.example` and `kindling.json` in step.
- `tessera.bytes` is `8 GiB` (`8589934592`), a budget set by the maintainers. `tesserax size` cannot size this recipe offline because it needs the speech tokenizer. Replace the value with `need` from `tesserax --recipe . size` on a GB10 once available.
- Uploaded voices live in the directory named by `TESSERA_VOICES_DIR`. Set it when voices must survive a cache wipe.
- The only verification is a smoke check on a GB10 with Tessera `0.7.1`: streamed PCM and WAV output were both transcribed back by an ASR model. There are no benchmark numbers, so do not add any without a run.
