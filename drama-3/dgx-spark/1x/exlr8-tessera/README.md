# Drama 3 exlr8 bit300 on 1× DGX Spark (GB10), Tessera

![Recipe Card](docs/card.png)

**Built with Fish Audio.** Text to speech with **Drama 3** (`fishaudio/drama-3`) in calibrated **exlr8 bit300** ([kindlingai/drama-3-exlr8](https://huggingface.co/kindlingai/drama-3-exlr8)) on **one NVIDIA DGX Spark** (GB10), served natively by [Tessera](https://github.com/kindlingai/tessera) CUDA on `/v1/audio/speech` and `/v1/audio/voices`. The [gr8 recipe](../exlr8-gr8/README.md) runs the same weights and carries the measured numbers.

**License notice.** The weights are under the Fish Audio Community License, Version 1.0. It allows research and non-commercial use, and commercial use below USD 500,000 of annual revenue. It grants no right to offer a Hosted Service (an API or website that lets third parties generate speech from their own text or voice samples). That needs a separate written license from Fish Audio. See [License](#license).

## Results

Checked on one DGX Spark (GB10) with Tessera `0.7.1` (CUDA), single rank. Streamed PCM and WAV output were both transcribed back by an ASR model.

That is a smoke check. No latency, throughput or quality figure was measured for this recipe. The [gr8 recipe](../exlr8-gr8/README.md) has measurements for the same weights on a different engine.

## Quickstart

1. Install **Tessera** `0.7.1` or later:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Start the server from this folder. `tesserax` downloads the pinned `bit300` slice of the weights on the first run. Uploaded voices are stored in the directory named by `TESSERA_VOICES_DIR`:

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Synthesize speech. `response_format` is `pcm` (default, streamed, 44.1 kHz mono signed 16-bit little-endian) or `wav` (buffered):

```bash
curl -s localhost:8100/v1/audio/speech -H 'Content-Type: application/json' -d '{
  "model": "drama-3",
  "input": "Hello there! This is a test of Drama 3.",
  "voice": "default",
  "response_format": "wav"
}' -o out.wav
```

4. Clone a voice from a reference clip and reuse it by name:

```bash
curl -s localhost:8100/v1/audio/voices -H 'Content-Type: application/json' \
  -d "{\"name\":\"narrator\",\"audio\":\"$(base64 -w0 ref.wav)\",\"text\":\"Transcript of the reference clip.\"}"
curl -s localhost:8100/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"drama-3","input":"Synthesized in the uploaded voice.","voice":"narrator","response_format":"wav"}' -o cloned.wav
```

`speed` values other than `1` return HTTP 400. Use only reference audio you have the right to clone, as the license requires.

## What you need

- One DGX Spark or other GB10 box. The recipe budgets **20 GiB** of memory.
- NVIDIA driver with CUDA 13 support.
- About 17 GB of free disk for the `bit300` weights (16.8 GB), plus room for uploaded voices.
- **Tessera** `0.7.1` or later.
- A license that covers your use. Read [License](#license) first.

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `task` | `"speech"` | Serve `/v1/audio/speech` and `/v1/audio/voices` |
| `manifest` | `"bit300"` | 3-bit routed experts, the smallest width that passed the weights card's quality gates |
| `served_model_name` | `"drama-3"` | Model id on the API |
| `max_model_len` | `4096` | Per-slot sequence rows: prompt, reference audio and generated frames |
| `slots` | `8` | Concurrent synthesis sessions |

## Other sizes

- **gr8 engine, `bit200`, `bit300` or `bit400`:** [Drama 3 exlr8 on 1× DGX Spark (gr8)](../exlr8-gr8/README.md)

## Help

Ask on Discord (https://discord.gg/8EAvYPV2rE) or open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `drama-3-exlr8-tessera-1x-spark` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.7.1` ([`8bb20627`](https://github.com/kindlingai/tessera/commit/8bb206272586e09e8285208225b5006d2e11c4f3)) or newer. Image `ghcr.io/kindlingai/tessera:0.7.1@sha256:172976fad6ec30b6a3e73f91dec76be995258816caee723bb2453fd44c794026` (multi-arch index).
- Weights: [kindlingai/drama-3-exlr8](https://huggingface.co/kindlingai/drama-3-exlr8) (`95b21251662a72d6d0b10864c536d9bd4d627982`), quantized from [fishaudio/drama-3](https://huggingface.co/fishaudio/drama-3).

## License

- **Recipe files:** MIT, see [LICENSE](../../../../LICENSE).
- **Model weights (`kindlingai/drama-3-exlr8`, quantized from `fishaudio/drama-3`):** **Built with Fish Audio.** Licensed under the **Fish Audio Community License, Version 1.0** (Copyright © 39 AI, INC. All Rights Reserved; see `LICENSE` and `Notice` in the weights repository). Commercial use is allowed only while your annual revenue is below USD 500,000. The license grants no hosted-service rights. Review the upstream terms before any commercial or service deployment.
