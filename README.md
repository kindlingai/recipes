# Kindling recipes

Schema v2 model and hardware overlay definitions for [Tessera](https://github.com/kindlingai/tessera): each model
publishes `<model>/model.json` and `<model>/overlays.json` pinning weights, sizing, and backend/architecture overlays,
and `tesserax` resolves the best configuration for your machine automatically. The model table below,
[`index.v2.json`](index.v2.json), and [`overlays.v2.json`](overlays.v2.json) are generated from those files.

## Run a model

Install `tesserax` and launch any model directly:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
tesserax --recipe kindling:qwen4-35b-a3b serve
```

You can also run a recipe from any public git repository, and publish your own. See [PUBLISHING.md](PUBLISHING.md).

## Models

<!-- recipes:index:start -->
<!-- Written by tools/build_index.py from each model's model.json and overlays.json. Edits here are overwritten. -->

42 models (127 variants) across 5 backends. Each model is resolved per machine by `tesserax` from `index.v2.json` and `overlays.v2.json` (default variant in **bold** when a model offers more than one).

| Model | Size | Workload | Variants | Backends | Max context |
|---|---|---|---|---|---|
| [**Amazon Ergo**](amazon-ergo) | – | llm | `exlr8-2p5` | cuda | 1,048,576 |
| [**Clef-2**](clef-2) | 56.8B-A3.1B | decide | `k4p5`, `k4-bf16-dense`, **`k4`**, `k3` | cuda, rocm | – |
| [**DeepSeek-V4.1-Flash-1214**](deepseek-v4.1-flash-1214) | 763B | llm | **`native`**, `k4`, `k3`, `k3-metal` | cuda, metal | 1,048,576 |
| [**Drama 3**](drama-3) | 35.9B-A3.0B | speech | `bit300` | cuda, metal, rocm | – |
| [**EmbeddingGemma 2**](embeddinggemma-2) | 740M | embed | **`bit400`**, `bit300`, `bit200` | cuda, host, metal, rocm | – |
| [**FLUX.2 klein 4B**](flux2-klein) | 4B | image | `standard` | cuda, intel, metal, rocm | – |
| [**FLUX.2 klein 9B**](flux2-klein-9b) | 9B | image | `standard` | cuda, intel, metal, rocm | – |
| [**FLUX.3 klein**](flux3-klein) | 5.6B+4B | image | `k4` | cuda, metal, rocm | – |
| [**Gemma 4 E4B**](gemma-4-e4b) | E4B | llm | `standard` | cuda, intel, metal, rocm | 131,072 |
| [**GLM-5.3**](glm-5.3) | 744B | llm | **`qh387`**, `qh322`, `qh280`, `bit400`, `bit387`, `bit322`, `bit280`, `bit225` | cuda | 1,048,576 |
| [**GLM-5.3-Flash**](glm-5.3-flash) | 320B-A18B | llm | `k5`, `k4`, `bit349`, **`bit248`**, `bit201` | cuda, intel, metal, rocm | 1,048,576 |
| [**GLM-5.4**](glm-5.4) | 754B | llm | **`bit280-emp-hotspots`**, `bit172-emp-hotspots-d25` | cuda | 1,048,576 |
| [**Hy4-Flash**](hy4-flash) | 220B-A12B | llm | **`k4`**, `bit350-v3` | cuda, metal | 1,048,576 |
| [**Hy4.1-Flash**](hy4.1-flash) | 220B-A12B | llm | **`k4p5`**, `k4`, `bit350` | cuda | 1,048,576 |
| [**Inkling-2-Mini**](inkling-2-mini) | 26.4B-A3.4B | llm | `bit325`, **`bit225`** | cuda, metal | 1,048,576 |
| [**Kimi-K3.1-Pro**](kimi-k3.1-pro) | 2.8T-A104B | llm | `k1p5`, **`k1`** | cuda | 1,048,576 |
| [**Ling-3.3-Flash**](ling-3.3-flash) | 560B-A25B | llm | **`k4p5-mxfp8`**, `bit265-mxfp8` | cuda | 1,048,576 |
| [**Mistral 5 Flash**](mistral-5-flash) | 422B-A24B | llm | `mxfp8`, `k3`, `bit250`, **`k2`**, `k1p5` | cuda, metal | 1,048,576 |
| [**Mistral 5 Nano**](mistral-5-nano) | 95B-A7B | llm | `bf16`, `bf16-cuda`, `mxfp8`, `exlr8-dense`, **`q8`**, `k2` | cuda, metal, rocm | 1,048,576 |
| [**Muse Glimmer 1.5 30B**](muse-glimmer-1.5-30b) | 30B | llm | **`k4`**, `k3`, `nvfp4` | cuda, metal, rocm | 1,048,576 |
| [**Muse Glimmer 1.5 30B Live Voice**](muse-glimmer-1.5-30b-live) | 30B | live | **`k4`**, `k3`, `k4-gfx1151`, `k3-gfx1151` | cuda, rocm | 1,048,576 |
| [**Muse Glimmer 1.5 30B Live Voice (Drama 3)**](muse-glimmer-1.5-30b-live-drama-3) | 30B | live | **`k4`**, `k3`, `k4-gfx1151`, `k3-gfx1151` | cuda, rocm | 1,048,576 |
| [**Nemotron 3 Diarization**](nemotron-3-diarization) | 0.1B | diarize | `k4` | cuda, intel, metal, rocm | – |
| [**Nemotron 3.5 ASR 0.6B**](nemotron-3.5-asr-0.6b) | 0.6B | transcribe | `k4` | cuda, intel, metal, rocm | – |
| [**Nemotron-3.5-Parse**](nemotron-3.5-parse) | 630M | llm | `k4` | cuda | – |
| [**Nemotron 3.5 Transcribe 30B-A4B**](nemotron-3.5-transcribe-30b-a4b) | 30B-A4B | transcribe | **`k4`**, `k3`, `k2` | cuda, metal, rocm | – |
| [**Ornith 1.5 9B**](ornith-1.5-9b) | 9B | llm | **`full`**, `compact` | cuda, intel, metal, rocm | 262,144 |
| [**Qwen-Image 2.1**](qwen-image-2.1) | 7B+8B | image | `k4` | cuda, metal, rocm | – |
| [**Qwen3 0.6B**](qwen3-0.6b) | 0.6B | llm | `standard` | cuda, intel, metal, rocm | 40,960 |
| [**Qwen3-ASR 1.7B**](qwen3-asr-1.7b) | 1.7B | transcribe | `k4` | cuda, intel, metal, rocm | – |
| [**Qwen3-TTS 1.7B**](qwen3-tts-1.7b) | 1.7B | speech | `k4` | cuda, intel, metal, rocm | – |
| [**Qwen3-TTS-12Hz-1.7B-Base**](qwen3-tts-1.7b-base) | 1.7B | speech | `k4` | cuda | – |
| [**Qwen3-VL-Embedding 2B**](qwen3-vl-embedding-2b) | 2B | embed | `k4` | cuda, intel, metal, rocm | – |
| [**Qwen3-VL-Embedding 8B**](qwen3-vl-embedding-8b) | 8B | embed | **`k4`**, `k4-8k` | cuda, intel, metal, rocm | – |
| [**Qwen3.8 27B**](qwen3.8-27b) | 27B | llm | `bf16`, **`exlr8`** | cuda, intel, metal, rocm | 262,144 |
| [**Qwen3.8-Flash-Next**](qwen3.8-flash-next) | 180B-A6B | llm | `bit300` | cuda | 262,144 |
| [**Qwen4 35B-A3B**](qwen4-35b-a3b) | 35B-A3B | llm | `bf16`, `fp8`, `v3-48g`, `v3-64u`, `v3-32g`, `v3-24g`, `bit555`, `k6`, **`k4`**, `bit325-k4d`, `bit300`, `bit300-k4d`, `bit300-small`, `bit272-k4d`, `bit272-k4d-small`, `bit245-k4d`, `v3-16g`, `k6-q8`, `k4-q8` | cuda, metal, rocm | 1,048,576 |
| [**Qwen4 35B-A3B Live Voice**](qwen4-35b-a3b-live) | 35B-A3B | live | `bf16`, `k6`, `v3-48g`, `v3-32g`, `bit555`, **`k4`**, `k4-sm120`, `k4-sm89`, `k4-gfx1151`, `bit300-sm89`, `bit300-gfx1151` | cuda, rocm | 1,048,576 |
| [**Qwen4 35B-A3B Live Voice (Qwen3-TTS)**](qwen4-35b-a3b-live-qwen3-tts) | 35B-A3B | live | `v3-48g`, `v3-32g`, `bit555`, **`k4`**, `k4-gfx1151`, `bit300-gfx1151` | cuda, rocm | 1,048,576 |
| [**YOLO26**](yolo26) | 2.4M-55.7M | detect | `x`, `l`, **`m`**, `s`, `n` | cuda, host, metal, rocm | – |
| [**YOLO26s-Pose**](yolo26s-pose) | 10.4M | detect | `640` | cuda, host, metal, rocm | – |
| [**YOLOE-26L**](yoloe-26l) | 25M+63M | detect | `640` | cuda, host, metal, rocm | – |

<!-- recipes:index:end -->

## Layout

Each model is a folder `<model>/`:

| File | What |
|---|---|
| `<model>/model.json` | Model metadata, variants, weight pins, KV cache sizing, and optional components ([schema](schema/model.v2.json)) |
| `<model>/overlays.json` | Per-backend and per-architecture overrides and scoped sizing rules ([schema](schema/model.v2.json)) |

Root files:

| Path | |
|---|---|
| [`index.v2.json`](index.v2.json) | Generated catalog assembling every `<model>/model.json` |
| [`overlays.v2.json`](overlays.v2.json) | Generated overlay map assembling every `<model>/overlays.json` |
| [`schema/model.v2.json`](schema/model.v2.json) | JSON Schema (Draft 2020-12) for `model.json` and `overlays.json` |
| [`tools/`](tools/) | Schema v2 validator (`v2.py`), index builder (`build_index.py`), engine vocabulary loader (`vocab.py`), and release PR guard (`guard_managed.py`) |

## Validating locally

```bash
pip install -r tools/requirements.txt
python3 tools/v2.py
python3 tools/build_index.py --check
python3 -m unittest discover -s tools
sh tools/check_vocab_literals.sh
```

Pull requests should not commit regenerated `index.v2.json`, `overlays.v2.json`, or README tables; the Index workflow
regenerates and commits them on `main` after merge.

## License

MIT ([LICENSE](LICENSE)), except folders with their own LICENSE.
