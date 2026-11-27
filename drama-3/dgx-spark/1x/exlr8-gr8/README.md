# Drama 3 exlr8 on 1× DGX Spark (GB10)

![Drama 3 exlr8 on one DGX Spark](docs/card.png)

If you are an agent booting this for someone, read [AGENTS.md](AGENTS.md) first, then the Quickstart.

**Built with Fish Audio.** Drama 3 (`fishaudio/drama-3`) on **one DGX Spark** (GB10, 128 GB) at `TP=1`, served natively by [gr8](https://github.com/kindlingai/gr8) (`g6tts` + `g6front-rs`) from [kindlingai/drama-3-exlr8](https://huggingface.co/kindlingai/drama-3-exlr8): calibrated EXLR8 trellis routed experts (`bit200` / `bit300` / `bit400`, default `TBD_DEFAULT_VARIANT`), K4/FP8 dense and codebook-MTP tower, and a native CUDA 44.1 kHz `modded_dac` audio codec (`TBD_DISK_GB GB` on disk, `TBD_GPU_GIB GiB` GPU peak) with zero PyTorch at serve time. Exposes OpenAI-compatible streaming `/v1/audio/speech` and voice-cloning `/v1/audio/voices` on port `8100`. This recipe is the published `gr8` image and one `.env` file. Nothing is compiled.

## Results

**Drama 3 exlr8 `TBD_DEFAULT_VARIANT` (`TP=1`):** **TBD_TTFA_1_MS ms** TTFA p50 at 1 stream · **TBD_RTF_1** RTF@1 · **TBD_AUDIO_S_4 audio-s/s** at 4 streams (**TBD_AUDIO_S_8 audio-s/s** at 8 streams) · Gate Q ΔWER(en) **TBD_GATEQ_EN_DWER** / ΔCER(zh) **TBD_GATEQ_ZH_DCER** / ΔSIM **TBD_GATEQ_DSIM** vs `ref` · **TBD_GPU_GIB GiB** GPU peak · **TBD_BOOT_S s** warm boot.

Measured `TBD_DATE` on one NVIDIA DGX Spark (GB10, 128 GB unified LPDDR5X, ARM64 64 KiB page kernel, 2200 MHz SM clock cap) running `gr8` `TBD_GR8_TAG` (`g6tts` + `g6front-rs`, `VARIANT=TBD_DEFAULT_VARIANT`, `CAP=4096`, `SESS=8`, `GR8_TTS_GRAPH=1`, `GR8_TTS_VOC_STRIDES=1,1,2,4`, full SHA-256 + XXH64 checksum verification enabled). One audio frame equals `2048` samples at `44.1 kHz` (`21.533 frames/s = 1.0×` real-time).

### Streaming latency & throughput (`/v1/audio/speech`)

| Concurrency | TTFA p50 | Aggregate frames/s | Per-stream frames/s | Aggregate audio-s/s | Notes |
|---:|---:|---:|---:|---:|---|
| 1 stream | **TBD_TTFA_1_MS ms** | **TBD_AGG_FPS_1** | **TBD_PER_FPS_1** | **TBD_AUDIO_S_1** | RTF@1: `TBD_RTF_1` |
| 2 streams | **TBD_TTFA_2_MS ms** | **TBD_AGG_FPS_2** | **TBD_PER_FPS_2** | **TBD_AUDIO_S_2** | |
| 4 streams | **TBD_TTFA_4_MS ms** | **TBD_AGG_FPS_4** | **TBD_PER_FPS_4** | **TBD_AUDIO_S_4** | |
| 8 streams | **TBD_TTFA_8_MS ms** | **TBD_AGG_FPS_8** | **TBD_PER_FPS_8** | **TBD_AUDIO_S_8** | `SESS=8` |

### Quality (Gate Q) & footprint

| Check | Result |
|---|---|
| `seedtts-en` (1,088 items, Whisper-large-v3) | **TBD_GATEQ_EN_WER** (ΔWER vs `ref`: **TBD_GATEQ_EN_DWER**, target `≤ +0.30` pp) |
| `seedtts-zh` (500 items, Paraformer-zh) | **TBD_GATEQ_ZH_CER** (ΔCER vs `ref`: **TBD_GATEQ_ZH_DCER**, target `≤ +0.30` pp) |
| Speaker similarity (`WavLM-TDNN`) & runaway | **TBD_GATEQ_SIM** (ΔSIM: **TBD_GATEQ_DSIM**, target `≥ -0.010`) · Δrunaway **TBD_GATEQ_DRUNAWAY** (`≤ +0.5` pp) |
| Engine & codec parity (Gate E1 / E2 / E3) | **TBD_GATEE_PARITY** (backbone/head cosine, codec decode/encode SNR, streaming 1-LSB) |
| Expert codebook | `TBD_CODEBOOK` (locked at Gate 1B) |
| Weight size on disk (`TBD_DEFAULT_VARIANT`) | **TBD_DISK_GB GB** (`bit200`: `TBD_BIT200_GB GB` · `bit300`: `TBD_BIT300_GB GB` · `bit400`: `TBD_BIT400_GB GB`) |
| GPU memory peak (`nvidia-smi`) | **TBD_GPU_GIB GiB** |
| Cold / warm boot → `/health` | **TBD_COLD_BOOT_S s** cold / **TBD_BOOT_S s** warm (with full checksum verification) |

[kindling.json](kindling.json) holds these numbers in machine-readable form; [docs/card.png](docs/card.png) is drawn from it once final benchmarks land (`python3 tools/card.py drama-3/dgx-spark/1x/exlr8-gr8`).

## Quickstart

```bash
npx @kindlingai/recipe drama-3-exlr8-1x-spark && cd drama-3-exlr8-1x-spark
# the CLI already copied .env.example to .env; edit it if you need to
docker compose up -d       # pulls the pinned gr8 image; first boot fetches TBD_DISK_GB GB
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
- **Disk:** about **TBD_DISK_FREE_GB GB** free for the cached `exlr8` release (`TBD_DISK_GB GB`), logs, and uploaded voice embeddings.
- Internet access to `huggingface.co` on the first boot (cached locally for offline restarts thereafter).

## Settings

`cp .env.example .env` (the CLI already did). Every knob is documented in [.env.example](.env.example); the active lines match the measured Results above.

| knob | default | what it does |
|---|---|---|
| `GR8_MODEL` | `tts` | Selects `g6tts` (`TP=1` native CUDA Drama 3 TTS + codec engine) |
| `MODEL` | pinned HF URL | Hugging Face repo `@commit` (or a local release directory) |
| `VARIANT` | `TBD_DEFAULT_VARIANT` | Expert width manifest: `bit200` (K2), `bit300` (K3), or `bit400` (K4) |
| `PORT` | `8100` | OpenAI-compatible HTTP API port (`/v1/audio/speech`, `/v1/audio/voices`, `/v1/models`, `/health`) |
| `CAP` | `4096` | Per-slot KV capacity in sequence rows (prompt + reference audio + generated frames, up to `8192`) |
| `SESS` | `8` | Max concurrent streaming synthesis sessions (`g6tts --streams`) |
| `READY_TMO` | `600` | Startup readiness timeout in seconds |
| `NOHASH` | `0` | Set `1` to skip load-time XXH64 checksum verification (default `0`: full verification) |
| `EXTRA_ENV` | unset | Space-separated `GR8_TTS_*` engine knobs (`GR8_TTS_GRAPH`, `GR8_TTS_VOC_STRIDES`, `GR8_TTS_CODEC_FP32`) |
| `EXTRA_ARGS` | unset | Extra `g6tts` CLI flags (e.g. `--weight-mode ref`) |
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

- **`bit200` (K2, 2.0 bpw routed experts, K4 shared expert):** smallest footprint (`TBD_BIT200_GB GB` on disk).
- **`bit300` (K3, 3.0 bpw routed experts, K4 shared expert):** balanced footprint and quality (`TBD_BIT300_GB GB` on disk).
- **`bit400` (K4, 4.0 bpw routed experts, K4 shared expert):** highest routed-expert precision (`TBD_BIT400_GB GB` on disk).

## Help

Ask on Discord (https://discord.gg/8EAvYPV2rE) or open an issue in the recipes repo
(https://github.com/kindlingai/recipes/issues) with `drama-3-exlr8-1x-spark` in the title. Say which step failed and include the end of `docker compose logs` before you remove the container. Remove addresses and hostnames before you post.

## Engine pin

This recipe has no engine code. It runs one published `gr8` image, named in [compose.yaml](compose.yaml) and in the `engine` field of [kindling.json](kindling.json):

| | |
|---|---|
| engine | [kindlingai/gr8](https://github.com/kindlingai/gr8) `TBD_GR8_TAG` ([`TBD_GR8_COMMIT`](https://github.com/kindlingai/gr8/commit/TBD_GR8_COMMIT)) |
| image | `ghcr.io/kindlingai/gr8:TBD_GR8_TAG` |
| digest | `sha256:TBD_GR8_IMAGE_DIGEST` |
| weights | [kindlingai/drama-3-exlr8](https://huggingface.co/kindlingai/drama-3-exlr8/commit/TBD_WEIGHTS_COMMIT) (`TBD_WEIGHTS_COMMIT`) |

`python3 tools/check_pin.py --strict drama-3/dgx-spark/1x/exlr8-gr8`, run from the monorepo root, verifies that `compose.yaml` and `kindling.json` agree on the immutable image digest.

## License

- **Recipe files:** MIT, see [LICENSE](../../../../LICENSE).
- **Model weights (`kindlingai/drama-3-exlr8`, quantized from `fishaudio/drama-3`):** **Built with Fish Audio.** Licensed under the **Fish Audio Community License, Version 1.0** (Copyright © 39 AI, INC. All Rights Reserved; see `LICENSE` and `Notice` in the weights repository). The Fish Audio Community License v1.0 does **not** grant hosted-service rights and permits commercial use only below USD 500,000 annual revenue; review the upstream license terms before commercial or service deployment.
