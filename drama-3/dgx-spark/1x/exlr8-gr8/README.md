# Drama 3 exlr8 on 1× DGX Spark (GB10)

![Drama 3 exlr8 on one DGX Spark](docs/card.png)

If you are an agent booting this for someone, read [AGENTS.md](AGENTS.md) first, then the Quickstart.

**Built with Fish Audio.** Drama 3 (`fishaudio/drama-3`) on **one DGX Spark** (GB10, 128 GB) at `TP=1`, served natively by [gr8](https://github.com/kindlingai/gr8) (`g6tts` + `g6front-rs`) from [kindlingai/drama-3-exlr8](https://huggingface.co/kindlingai/drama-3-exlr8): calibrated EXLR8 `pmcgx` trellis routed experts (`bit200` / `bit300` / `bit400`, default `bit300`), K4/FP8 dense and codebook-MTP tower, and a native CUDA 44.1 kHz `modded_dac` audio codec (`16.8 GB` variant download, `14.4 GiB` GPU peak) with zero PyTorch at serve time. Exposes OpenAI-compatible streaming `/v1/audio/speech` and voice-cloning `/v1/audio/voices` on port `8100`. This recipe is the published `gr8` image and one `.env` file. Nothing is compiled.

## Results

**Drama 3 exlr8 `bit300` (`TP=1`):** **48.6 ms** TTFA p50 at 1 stream · **0.259** RTF@1 (`3.86 audio-s/s`) · **8.14 audio-s/s** at 4 streams (**10.95 audio-s/s** at 8 streams) · Gate Q ΔWER(en) **-0.025 pp** / ΔCER(zh) **+0.112 pp** / ΔSIM **-0.0026** vs `ref` · **14.4 GiB** GPU peak (`13.31 GiB` model + `1.12 GiB` state) · **3.93 s** warm boot.

Measured `2026-11-29` on one NVIDIA DGX Spark (GB10, 128 GB unified LPDDR5X, ARM64 64 KiB page kernel) running `gr8` `v1.7.0` (`8a8757c6`, `g6tts` + `g6front-rs`, `VARIANT=bit300`, `CAP=4096`, `SESS=8`, `GR8_TTS_GRAPH=1`, `GR8_TTS_VOC_STRIDES=1,1,2,4`, full SHA-256 + XXH64 checksum verification enabled, 60/60 HTTP 200). One audio frame equals `2048` samples at `44.1 kHz` (`21.533 frames/s = 1.0×` real-time).

### Streaming latency & throughput (`/v1/audio/speech`)

| Concurrency | TTFA p50 | Aggregate frames/s | Per-stream frames/s | Aggregate audio-s/s | Notes |
|---:|---:|---:|---:|---:|---|
| 1 stream | **48.6 ms** | **83.2** | **83.2** | **3.86** | RTF@1: `0.259` (`-56.6%` TTFA vs SGLang-Omni `112.0 ms`) |
| 2 streams | **78.6 ms** | **122.4** | **61.2** | **5.68** | RTF: `0.325` |
| 4 streams | **136.3 ms** | **175.2** | **43.8** | **8.14** | `1.94×` SGLang-Omni `4.20 audio-s/s` (RTF: `0.425`) |
| 8 streams | **262.1 ms** | **235.8** | **29.5** | **10.95** | `SESS=8` (RTF: `0.659`, GPU `54.1 °C` mean / `41.5 W` mean) |

### Quality (Gate Q) & footprint

| Check | Result |
|---|---|
| `seedtts-en` (1,088 items, `openai/whisper-large-v3`) | **0.89% WER** (ΔWER vs `ref`: **-0.025 pp**, target `≤ +0.30 pp`) |
| `seedtts-zh` (500 items, `openai/whisper-large-v3`) | **6.30% CER** (ΔCER vs `ref`: **+0.112 pp**, target `≤ +0.30 pp`) |
| Speaker similarity (`microsoft/wavlm-base-plus-sv`) & runaway | **0.9306 EN / 0.9522 ZH** (ΔSIM min: **-0.0026**, target `≥ -0.010`) · **0.00%** runaway (Δrunaway **0.00 pp**) |
| Engine & codec parity (Gate E1 / E2 / E3) | 40L Gate E3 `bb_layer_cos_min 0.999986` (`tower 0.9999996`), 15/15 CUDA graph `0/0` mismatches, Gate E2 codec `60.07 dB` min / `0` LSB streaming diff |
| Expert codebook | `pmcgx` (`pmcgx V2 L20 0xCBAC1FED/0xBCA14C51`, locked at Gate 1B) |
| Weight size on disk (`bit300`) | **~16.8 GB** (`bit200`: `~12.7 GB` · `bit300`: `~16.8 GB` · `bit400`: `~20.8 GB`) |
| GPU memory peak (`gr8`, TP=1) | **14.4 GiB** (`13.31 GiB` weights + `1.12 GiB` runtime state) |
| Cold / warm boot (`verify=1`) | **9.99 s** cold / **3.93 s** warm (with full SHA-256 + XXH64 verification) |

[kindling.json](kindling.json) holds these numbers in machine-readable form; [docs/card.png](docs/card.png) is drawn from it with `python3 tools/card.py drama-3/dgx-spark/1x/exlr8-gr8`.

## Quickstart

```bash
npx @kindlingai/recipe drama-3-exlr8-1x-spark && cd drama-3-exlr8-1x-spark
# the CLI already copied .env.example to .env; edit it if you need to
docker compose up -d       # pulls the pinned gr8 image; first boot fetches ~16.8 GB
docker compose logs -f     # ready at "serving: http://127.0.0.1:8100/v1"
```

Once serving, run the built-in 6-part smoke check and synthesize audio via `/v1/audio/speech`:

```bash
docker compose exec gr8 /opt/gr8/gr8 tts smoke
curl -s localhost:8100/v1/models
curl -s localhost:8100/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "drama-3",
    "input": "Hello there! This is a test of the Drama 3 engine.",
    "voice": "default",
    "response_format": "wav"
  }' \
  -o out.wav
```

Stop the server cleanly with:

```bash
docker compose exec gr8 /opt/gr8/gr8 tts down
docker compose down
```

## What you need

- One DGX Spark or other GB10 box (128 GB unified memory).
- Docker with the NVIDIA container toolkit (DGX OS has both).
- **Disk:** about **25 GB** free for the cached `exlr8` `bit300` release (`~16.8 GB`), logs, and uploaded voice embeddings.
- Internet access to `huggingface.co` on the first boot (cached locally for offline restarts thereafter).

## Settings

`cp .env.example .env` (the CLI already did). Every knob is documented in [.env.example](.env.example); the active lines match the measured Results above.

| knob | default | what it does |
|---|---|---|
| `GR8_MODEL` | `tts` | Selects `g6tts` (`TP=1` native CUDA Drama 3 TTS + codec engine) |
| `MODEL` | pinned HF URL | Hugging Face repo `@commit` (or a local release directory) |
| `VARIANT` | `bit300` | Expert width manifest: `bit200` (K2), `bit300` (K3, Gate Q default), or `bit400` (K4) |
| `PORT` | `8100` | OpenAI-compatible HTTP API port (`/v1/audio/speech`, `/v1/audio/voices`, `/v1/models`, `/health`) |
| `CAP` | `4096` | Per-slot KV capacity in sequence rows (prompt + reference audio + generated frames, up to `8192`) |
| `SESS` | `8` | Max concurrent streaming synthesis sessions (`g6tts --streams`) |
| `READY_TMO` | `600` | Startup readiness timeout in seconds |
| `NOHASH` | `0` | Set `1` to skip load-time XXH64 checksum verification (default `0`: full verification) |
| `EXTRA_ENV` | unset | Space-separated `GR8_TTS_*` engine knobs (`GR8_TTS_GRAPH`, `GR8_TTS_VOC_STRIDES`, `GR8_TTS_CODEC_FP32`) |
| `EXTRA_ARGS` | `--weight-mode native` | Extra `g6tts` CLI flags (required by `gr8 v1.7.0` for `13.31 GiB` native trellis; set `--weight-mode ref` only for FP16 parity debugging) |
| `GR8_CACHE` / `GR8_HOME` | named volumes | Optional host directories (owned by uid 1000) for model cache and logs/state/voices |
| `GR8_STOP_GRACE` / `GR8_IMAGE` | unset | Optional container stop grace or image override |

## Speech & voices API

- **Streaming PCM (`response_format: "pcm"`, default):** returns chunked raw `audio/pcm` (`44100 Hz`, mono, signed 16-bit little-endian) as soon as the first codec stride completes. Set `"response_format": "wav"` for a buffered RIFF/WAVE file.
- **Voice cloning (`/v1/audio/voices`):** upload a reference WAV clip (≤ 60 s; automatically mixed to mono and resampled to `44.1 kHz` and encoded by the native CUDA `modded_dac` encoder) and reuse it by name in `"voice"`:

```bash
WAV_B64=$(base64 -w0 ref.wav)
curl -s localhost:8100/v1/audio/voices -H 'Content-Type: application/json' \
  -d "{\"name\":\"narrator\",\"audio\":\"$WAV_B64\",\"text\":\"Transcript of the reference clip.\"}"
curl -s localhost:8100/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"drama-3","input":"Synthesized in the uploaded voice.","voice":"narrator","response_format":"wav"}' \
  -o cloned.wav
curl -s -X DELETE localhost:8100/v1/audio/voices/narrator
```

- **Inline references & long-form chunking:** pass `"references": [{"audio": "<base64 WAV>", "text": "..."}]` for one-shot zero-shot cloning without storing a voice, or supply long multi-sentence / multi-speaker text (automatically chunked at ~300 UTF-8 bytes preserving `[cue]` / `<tag>...</tag>` spans with pinned history). Sampling defaults: `temperature=0.7`, `top_p=0.7`, `top_k=30`, `max_new_tokens=600` per chunk; `speed` values other than `1` return HTTP 400.

## Other sizes

Drama 3 runs at `TP=1` on a single DGX Spark (no multi-box topology is required). All three routed-expert width profiles share the same Hugging Face repository and can be switched with `VARIANT` in `.env`:

- **`bit200` (K2, 2.0 bpw routed experts, K4 shared expert):** smallest & fastest (`~12.7 GB` download, `9.56 GiB` weights VRAM, `42.7 ms` TTFA@1, `9.59 aud-s/s@4`, `12.59 aud-s/s@8`; beats `ref` on EN WER `0.88%`, `+0.306 pp` ZH CER).
- **`bit300` (K3, 3.0 bpw routed experts, K4 shared expert — Gate Q default):** balanced footprint and quality (`~16.8 GB` download, `13.31 GiB` weights VRAM, `48.6 ms` TTFA@1, `8.14 aud-s/s@4`, `10.95 aud-s/s@8`).
- **`bit400` (K4, 4.0 bpw routed experts, K4 shared expert):** highest routed-expert precision (`~20.8 GB` download, `17.06 GiB` weights VRAM, `50.2 ms` TTFA@1, `7.89 aud-s/s@4`, `10.06 aud-s/s@8`; Gate Q PASS with `-0.017 pp` EN WER and `-0.306 pp` ZH CER).

## Help

Ask on Discord (https://discord.gg/8EAvYPV2rE) or open an issue in the recipes repo
(https://github.com/kindlingai/recipes/issues) with `drama-3-exlr8-1x-spark` in the title. Say which step failed and include the end of `docker compose logs` before you remove the container. Remove addresses and hostnames before you post.

## Engine pin

This recipe has no engine code. It runs one published `gr8` image, named in [compose.yaml](compose.yaml) and in the `engine` field of [kindling.json](kindling.json):

| | |
|---|---|
| engine | [kindlingai/gr8](https://github.com/kindlingai/gr8) `v1.7.0` ([`8a8757c6`](https://github.com/kindlingai/gr8/commit/8a8757c6934c2aca23ae4cb846299ab701aa64b8)) |
| image | `ghcr.io/kindlingai/gr8:v1.7.0` |
| digest | `sha256:2703a502b7f4c44107ec81481432e5c7355f37b254fa4fe32af87a852956b32d` |
| weights | [kindlingai/drama-3-exlr8](https://huggingface.co/kindlingai/drama-3-exlr8/commit/95b21251662a72d6d0b10864c536d9bd4d627982) (`95b21251662a72d6d0b10864c536d9bd4d627982`) |

`python3 tools/check_pin.py --strict drama-3/dgx-spark/1x/exlr8-gr8`, run from the monorepo root, verifies that `compose.yaml` and `kindling.json` agree on the immutable image digest.

## License

- **Recipe files:** MIT, see [LICENSE](../../../../LICENSE).
- **Model weights (`kindlingai/drama-3-exlr8`, quantized from `fishaudio/drama-3`):** **Built with Fish Audio.** Licensed under the **Fish Audio Community License, Version 1.0** (Copyright © 39 AI, INC. All Rights Reserved; see `LICENSE` and `Notice` in the weights repository). The Fish Audio Community License v1.0 does **not** grant hosted-service rights and permits commercial use only below USD 500,000 annual revenue; review the upstream license terms before commercial or service deployment.
