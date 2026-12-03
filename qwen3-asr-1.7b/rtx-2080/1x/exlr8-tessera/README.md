# Qwen3-ASR-1.7B on 1× RTX 2080 (Tessera CUDA · exlr8 K4)

![Recipe Card](docs/card.png)

Multilingual speech recognition from **Qwen3-ASR-1.7B** in calibrated **exlr8 K4** on one **NVIDIA RTX 2080** (Turing, `sm_75`, 8 GB) with native [Tessera](https://github.com/kindlingai/tessera) CUDA, on the OpenAI-compatible `/v1/audio/transcriptions` route. Tessera decodes WAV, FLAC, MP3, OGG and AAC itself and splits long recordings into 30-second chunks.

## Results

Measured 2026-12-03 on one RTX 2080 (8 GB) with Tessera `v0.5.1`, `language=en`, over HTTPS through a router from a LAN client, while the GPU was time-sliced with two other always-on services:

- **Speed:** **RTF `0.048`** p50 on 73 LibriSpeech clips (`277 ms` p50, `532 ms` p95 per clip, 1.6–29.4 s each); a **185 s** recording (7 chunks) in **`5.7 s`**.
- **Accuracy:** **`4.35%` WER** on 73 LibriSpeech dev-clean clips (1,150 words), case and punctuation normalized only. Most errors are proper nouns (`KALIKO`→`CALICO`) and spelling variants (`MISTER`→`MR`, `SCEPTRE`→`SCEPTER`).
- **Memory:** **`1.78 GiB`** VRAM loaded, **`3.6 GiB`** peak once the audio encoder has seen a full 30 s chunk. `tesserax size` reports `1.58 GB` (`1.03 GB` weights, `0.47 GB` f32 KV, `0.08 GB` scratch); it does not count the audio encoder's working memory.
- **Boot:** `4.4 s` to ready with a warm kernel cache.

| Streams | Audio s per s | p50 per clip | p95 per clip |
|---:|---:|---:|---:|
| 1 | 14.7 | 0.28 s | 0.53 s |
| 2 | 37.7 | 0.31 s | 0.63 s |
| 4 | 39.5 | 0.60 s | 1.03 s |

Method: the 73 clips of [`hf-internal-testing/librispeech_asr_dummy`](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy) (LibriSpeech dev-clean, 481 s of audio), one clip per request, 3 warmup requests, `response_format=verbose_json`. With one slot, concurrent requests queue: more streams overlap upload and decoding with the GPU work but do not raise GPU throughput much past two.

## Quickstart

1. Install **Tessera** `v0.5.1` or later:

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Start the server from this folder. `tesserax` downloads the pinned weights ([kindlingai/Qwen3-ASR-1.7B-exlr8-k4](https://huggingface.co/kindlingai/Qwen3-ASR-1.7B-exlr8-k4)) on the first run, and compiles its CUDA kernels on the first request:

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Transcribe:

```bash
curl -s localhost:8100/v1/audio/transcriptions \
  -F file=@speech.wav -F model=qwen3-asr-1.7b -F language=en
```

`response_format` takes `json` (default), `text` or `verbose_json` (adds the detected language and duration). Leave out `language` to detect it.

## What you need

- **1× NVIDIA RTX 2080** (or another 8 GB Turing card) with **≥ 4 GB** free VRAM
- NVIDIA driver with CUDA 13 support
- **~2 GB** free disk for the weights
- **Tessera** `v0.5.1+`

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--task` | `generate` | Serve the model, including `/v1/audio/transcriptions` |
| `--served-model-name` | `qwen3-asr-1.7b` | Model id on the API |
| `--max-model-len` | `2048` | A 30 s chunk is ~375 audio tokens plus the prompt, and output stops at 1,024 tokens |
| `--slots` | `1` | One request at a time; chunks of one file run in sequence. The default `4` slots × `4096` tokens reserve 3.76 GB of f32 KV |
| `--max-batch-rows` | `512` | Prefills a 30 s chunk in one pass; the default `2048` only grows scratch |
| `--kv-store` | `off` | No host-RAM prefix tier: unique audio never reuses a prefix, and the default sizes it from free host RAM |

Each extra slot costs about 0.47 GB of VRAM.

## Other sizes

- No other Qwen3-ASR recipe yet.

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.5.1` (`498c9593620cec867693d16edbaa1a9728d3f917`, image `ghcr.io/kindlingai/tessera:v0.5.1@sha256:2028d8bdff832c77c728bdb310f94eeececb88081fafc0f766f19de90b4947be`)
- Weights: [kindlingai/Qwen3-ASR-1.7B-exlr8-k4](https://huggingface.co/kindlingai/Qwen3-ASR-1.7B-exlr8-k4) (`af734f331e3f1d645a9a99e6478a8f5dbd39080e`)

## License

Recipe files are Apache-2.0. Model weights are Apache-2.0.
