# Qwen3.8-27B EXLR8 bit235 on 1× Mac mini (M4)

![Recipe Card](docs/card.png)

Native Apple Silicon Metal inference for dense **Qwen3.8-27B (EXLR8 `bit235`)** on a stock **24 GB Apple Mac mini (M4)** using [Tessera](https://github.com/kindlingai/tessera) with full `262,144`-token context, `4` concurrent slots, lossless headless 1-layer MTP speculative decoding (`--mtp 7 --spec-adaptive`), and native BF16 Vision (`VisionKind::Qwen35`) on by default.

## Results

All decode numbers below are streaming pure-decode tok/s (excluding TTFT), measured on a stock 24 GB Apple M4 Mac mini with `kindlingai/tessera` `v0.4.16` (`0e31c2a2`, incl. `#1340`, `#1341`, `#1377`):

- **Single-Stream Decode (C=1, warm):** **`15.3 tok/s`** code (`18.7 tok/s` Python QA), **`18.6 tok/s`** structured JSON, **`16.5 tok/s`** math, **`10.7–12.2 tok/s`** prose (`11.9 tok/s` CJK).
- **Concurrent Batched Decode (C=1..4):** **`10.7` → `18.2` (`9.1/s`) → `23.7` (`7.9/s`) → `24.3 tok/s` (`6.1/s`, peak `7.6/s`)** on mixed workloads (`21.6 tok/s` prose-only at C=4; `6/6` queued requests pass on `4` slots in `21.6 s`).
- **Context & Prefill:** Full **`262,144`** context window fits with FP8 paged KV (`tesserax size`, text + MTP: `18.92 GB <= 19.07 GB`); cold prefill **`46.4 tok/s`** at `648` tok and **`53.7 tok/s`** at `2,550` tok (`100%` needle recall).
- **Quality:** **`10/10 PASS`** Thinking QA (median `12.7 tok/s`), held-out **`KLD 0.1216`**, **`PPL 5.7219`**, **`83.51%` top-1 agreement** vs BF16.
- **Memory Footprint:** **`12 GB`** live resident with the `896 MiB` BF16 vision tower (default); **`10 GB`** text-only (`21.8 s` local NVMe boot, `0%` kernel fallbacks).

## Quickstart

1. Install **Tessera** `v0.4.16+` (prebuilt Apple Silicon release binary from [kindlingai/tessera releases](https://github.com/kindlingai/tessera/releases), or build from source on macOS):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/download/v0.4.16/install.sh | sh
# or build from source:
# cargo build --release --features metal --bin tesserax
```

2. Download the EXLR8 `bit235` weights from [kindlingai/qwen3.8-27b-exlr8-bit235](https://huggingface.co/kindlingai/qwen3.8-27b-exlr8-bit235) (`14.21 GB` with vision; add `--exclude "dense/exlr8-extra-vision.safetensors"` for text + MTP only, `13.27 GB`):

```bash
hf download kindlingai/qwen3.8-27b-exlr8-bit235 \
  --revision 1ec7bc566c458e88695bd7f11e5b3463c5b67d06 \
  --local-dir ./qwen3.8-27b-exlr8-bit235
```

3. Launch the OpenAI-compatible server on port `8100` (or run `./serve.sh` / `tesserax --recipe ./recipe.toml`):

```bash
tesserax --model ./qwen3.8-27b-exlr8-bit235 serve \
  --host 0.0.0.0 --port 8100 \
  --served-model-name qwen3.8-27b \
  --manifest bit235 \
  --head-dtype int4_g32 \
  --kv-dtype fp8 \
  --max-model-len 262144 \
  --kv-cache-tokens 262144 \
  --slots 4 \
  --max-batch-rows 512 \
  --mtp 7 --spec-adaptive
```

## What you need

- **1× Apple Mac mini (M4, 24 GB+ unified memory)** (works on any 24 GB+ Apple Silicon Mac)
- **14.2 GB** free disk space (`13.3 GB` text + MTP only)
- **Tessera** ([kindlingai/tessera](https://github.com/kindlingai/tessera), macOS Metal build)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `bit235` | EXLR8 2.350 avg bpw trellis quant across all 400 dense linears (`13.27 GB` pack) |
| `--head-dtype` | `int4_g32` | Group-32 int4 LM head shared by target and headless MTP drafter |
| `--kv-dtype` | `fp8` | FP8 paged KV cache for the 16 full-attention layers (48 GDN layers have fixed state) |
| `--max-model-len` / `--kv-cache-tokens` | `262144` / `262144` | Full 256K native context window inside 24 GB unified memory |
| `--slots` / `--max-batch-rows` | `4` / `512` | Up to 4 concurrent streams with fused fast-path prefill and batched decode |
| `--mtp` / `--spec-adaptive` | `7` / enabled | Lossless confidence-gated 1-layer headless MTP with adaptive `DraftVocab` |

## Vision (on by default)

Native Qwen3.5 / Qwen3.8 vision (`VisionKind::Qwen35`, 3D interleaved partial M-RoPE `mrope_section=[11,11,10]`) merged in [kindlingai/tessera#1377](https://github.com/kindlingai/tessera/pull/1377). Multimodal `image_url` requests work alongside `--mtp 7 --spec-adaptive`:

1. Use `tesserax` `v0.4.16+`.
2. The default download puts `dense/exlr8-extra-vision.safetensors` (`896 MiB`, SHA-256 `d188e2064964e2bd333c9ebc7f4a15fc9fbf18ce67ab6dbcd150b830272dae6a`) in the model directory, and `tesserax` loads it automatically (`--vision-path <file>` for a sidecar stored elsewhere). `tesserax --recipe` / `--model hf:...` (the built-in Hub fetch) skips tower files in `v0.4.16`, so it serves text only; use `hf download` as shown to get vision.
3. Live footprint stays at **`12 GB`** on a 24 GB Mac mini M4 with `21.8 s` local NVMe boot and zero kernel fallbacks.

## Other sizes

- Standalone companion repo with full benchmark receipts: [bertholomus/qwen3.8-27b-exlr8-mac24](https://github.com/bertholomus/qwen3.8-27b-exlr8-mac24).
- Tessera catalog pick: [kindlingai/tessera-models#1](https://github.com/kindlingai/tessera-models/pull/1) (`qwen3.8-27b/exlr8-bit235.toml`).
- Running on Mac mini M4 Pro? See the [Inkling-2-Mini 1× Mac mini M4 Pro Tessera recipe](../../../../inkling-2-mini/mac-mini-m4-pro/1x/exlr8-tessera/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.4.16` (`0e31c2a2b18f98452a7841087eb2a176844c51a3`, Metal backend; native vision from [#1377](https://github.com/kindlingai/tessera/pull/1377))
- Weights: [kindlingai/qwen3.8-27b-exlr8-bit235](https://huggingface.co/kindlingai/qwen3.8-27b-exlr8-bit235) (`1ec7bc566c458e88695bd7f11e5b3463c5b67d06`)

## License

MIT (recipe). Model weights remain subject to their upstream Qwen license.
