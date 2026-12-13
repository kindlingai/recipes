# Qwen3-TTS-12Hz-1.7B-Base exlr8 K4 on 1× DGX Spark (GB10)

![Recipe Card](docs/card.png)

Text to speech with **Qwen3-TTS-12Hz-1.7B-Base** in calibrated **exlr8 K4** ([kindlingai/qwen3-tts-12hz-1.7b-base-exlr8](https://huggingface.co/kindlingai/qwen3-tts-12hz-1.7b-base-exlr8)) on **one NVIDIA DGX Spark** (GB10), served natively by [Tessera](https://github.com/kindlingai/tessera) CUDA on `/v1/audio/speech` and `/v1/audio/voices`. The recipe pins the speech tokenizer ([Qwen/Qwen3-TTS-Tokenizer-12Hz](https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz)) to a commit, so the codec cannot drift from the weights.

## Results

Checked on one DGX Spark (GB10) with Tessera `0.7.1` (CUDA), single rank. Streamed PCM and WAV output were both transcribed back by an ASR model.

That is a smoke check. No latency, throughput or quality figure was measured for this recipe. The weights card reports teacher-forced quality for K4 and K3 against the BF16 model, and Tessera speed figures from its own runs.

## Quickstart

1. Install **Tessera** `0.7.1` or later:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Start the server from this folder. `tesserax` downloads the pinned weights and tokenizer on the first run. Uploaded voices are stored in the directory named by `TESSERA_VOICES_DIR`:

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Synthesize speech. `response_format` is `pcm` (default, streamed, 24 kHz mono signed 16-bit little-endian) or `wav` (buffered):

```bash
curl -s localhost:8100/v1/audio/speech -H 'Content-Type: application/json' -d '{
  "model": "qwen3-tts",
  "input": "Hello there! This is a test of Qwen3-TTS.",
  "voice": "default",
  "response_format": "wav"
}' -o out.wav
```

4. Clone a voice from a reference clip and reuse it by name (`text`, the transcript of the clip, is optional for this model):

```bash
curl -s localhost:8100/v1/audio/voices -H 'Content-Type: application/json' \
  -d "{\"name\":\"narrator\",\"audio\":\"$(base64 -w0 ref.wav)\",\"text\":\"Transcript of the reference clip.\"}"
curl -s localhost:8100/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts","input":"Synthesized in the uploaded voice.","voice":"narrator","response_format":"wav"}' -o cloned.wav
```

`speed` values other than `1` return HTTP 400.

## What you need

- One DGX Spark or other GB10 box. The recipe budgets **8 GiB** of memory.
- NVIDIA driver with CUDA 13 support.
- About 3 GB of free disk for the weights, which include the F32 speech tokenizer, plus the separately pinned tokenizer repository.
- **Tessera** `0.7.1` or later.

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `task` | `"speech"` | Serve `/v1/audio/speech` and `/v1/audio/voices` |
| `manifest` | `"k4"` | 4-bit Talker and Code Predictor, the highest-fidelity width |
| `[weights.extra].codec_path` | `Qwen/Qwen3-TTS-Tokenizer-12Hz@7dd38ad4` | Speech tokenizer, pinned to a commit |
| `served_model_name` | `"qwen3-tts"` | Model id on the API |
| `slots` | `8` | Concurrent synthesis sessions |

## Other sizes

- The weights also ship a `k3` manifest (smaller, lower fidelity). No recipe uses it yet.

## Help

Ask on Discord (https://discord.gg/8EAvYPV2rE) or open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen3-tts-1.7b-base-exlr8-tessera-1x-spark` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.7.1` ([`8bb20627`](https://github.com/kindlingai/tessera/commit/8bb206272586e09e8285208225b5006d2e11c4f3)) or newer. Image `ghcr.io/kindlingai/tessera:0.7.1@sha256:172976fad6ec30b6a3e73f91dec76be995258816caee723bb2453fd44c794026` (multi-arch index).
- Weights: [kindlingai/qwen3-tts-12hz-1.7b-base-exlr8](https://huggingface.co/kindlingai/qwen3-tts-12hz-1.7b-base-exlr8) (`69bb34be878c03d34f104b714a1bec349a368a89`), quantized from [Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) (`fd4b254389122332181a7c3db7f27e918eec64e3`).
- Tokenizer: [Qwen/Qwen3-TTS-Tokenizer-12Hz](https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz) (`7dd38ad4e9bad454aae9cd937d0cd577604fe229`).

## License

Recipe files are MIT, see [LICENSE](../../../../LICENSE). The model weights and the speech tokenizer are licensed under Apache-2.0 by Qwen.
