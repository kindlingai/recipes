# Qwen3.8-Flash-Next EXLR8 bit300 on 4× V100-SXM2 (32 GB) (TP=4)

![Recipe Card](docs/card.png)

Native tensor-parallel (`TP=4`) CUDA inference for **Qwen3.8-Flash-Next** in calibrated **EXLR8 3.00-bit** (`bit300`, FP8 KV, bundled DFlash2 drafter) across **four 32 GB NVIDIA Tesla V100-SXM2s** (`sm_70`, NVLink P2P), with [Tessera](https://github.com/kindlingai/tessera). The `bit300` manifest fills the full **`256K` (`262,144`)** FP8 KV pool across `2` slots at **`23.4 GiB`** per rank, **`24.4 GiB`** live per GPU, with the bundled DFlash2 drafter and adaptive spec length.

## Results

Measured `2026-12-09` live on a 4× NVIDIA Tesla V100-SXM2-32GB node (`32,768 MiB` each, `sm_70`, NVLink P2P `25.00 GB/s`, `300 W` power limit) with Tessera `de464eb3` (the first build with the sm_70 attention/linear kernels; release `>=0.6.7` pending) on the local `qwen38-flash-exlr8` snapshot (EXLR8 `bit300`, FP8 KV, DFlash2 drafter), `--manifest bit300 --kv-dtype fp8 --max-model-len 262144 --slots 2`, four ranks (`--rank 0..3 --peers 127.0.0.1:9200..9203`), all-reduce over GPU P2P, single stream, temp `0`, streaming, warm runs (second run onward):

- **Decode (`TP=4`, DFlash2, `256K` FP8 KV / `2` slots):** **`139.2 tok/s`** on a `512`-token merge-sort code answer (spec `85 / 527 / 426`), **`99.5 tok/s`** on a `512`-token essay (`211` completion tokens), **`45.9 tok/s`** on a `512`-token counting answer (spec `140 / 605 / 370`), **`120.1 tok/s`** on a `138`-token structured answer (spec `33 / 158 / 106`). Counting is a DFlash2 soft spot at TP=4, matching the single-GPU finding; code and prose are the strong shapes.
- **Prefill:** **`1,758.5 tok/s`** at `3,060` prompt tokens, **`1,637.6 tok/s`** at `7,060`.
- **Live VRAM:** **`24.4 GiB`** per GPU (all four).
- **Sizing (`tesserax size`, V100-SXM2-32GB, TP=4, `256K`):** `25,176,856,580 B` (`25.18 GB` / `23.42 GiB`) per rank (`weights 16,073,906,176 B` + `KV 7,760,773,124 B` + `scratch 1,342,177,280 B`), fits with `8.6 GiB` headroom.
- **Validation (`2026-12-09`):** this recipe booted via `tesserax --recipe . serve` on the same node (four ranks, NVRTC container): health after `208 s`, `sums over direct GPU P2P` (`25.00 GB/s`), `/v1/models` reports `qwen3.8-flash-next` / `max_model_len 262144`; the full bench above ran from the same boot.

## Quickstart

1. Install **Tessera** `v0.6.7` or later on the box (`>=0.6.7` required for the sm_70 kernels — unreleased at recipe publication; this recipe was measured with the `de464eb3` build):

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Fetch this recipe and start one rank per GPU (rank 0 serves the OpenAI API on `:8100`):

```bash
npx @kindlingai/recipe qwen3.8-flash-next-exlr8-tessera-4x-v100 && cd qwen3.8-flash-next-exlr8-tessera-4x-v100
tesserax --recipe . fetch
```

```bash
TESSERA_DEVICE=0 tesserax --recipe . serve --host 0.0.0.0 --port 8100 --rank 0 --peers 127.0.0.1:9200,127.0.0.1:9201,127.0.0.1:9202,127.0.0.1:9203
TESSERA_DEVICE=1 tesserax --recipe . serve --rank 1 --peers 127.0.0.1:9200,127.0.0.1:9201,127.0.0.1:9202,127.0.0.1:9203
TESSERA_DEVICE=2 tesserax --recipe . serve --rank 2 --peers 127.0.0.1:9200,127.0.0.1:9201,127.0.0.1:9202,127.0.0.1:9203
TESSERA_DEVICE=3 tesserax --recipe . serve --rank 3 --peers 127.0.0.1:9200,127.0.0.1:9201,127.0.0.1:9202,127.0.0.1:9203
```

3. Send a test chat completion:

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen3.8-flash-next",
  "messages": [{"role": "user", "content": "Write a Python function that reverses a string."}],
  "max_tokens": 512,
  "temperature": 0
}'
```

## What you need

- **4× NVIDIA Tesla V100-SXM2-32GB** (`sm_70`, NVLink P2P); the recipe runs `TP=4`, one rank per GPU.
- **~105 GB free local NVMe** for the EXLR8 `bit300` weights including the DFlash2 drafter (`99 GB` experts + `15 GB` dense + `500 MB` drafter).
- **Tessera** `>=0.6.7` (`kindlingai/tessera`). A CUDA toolkit with NVRTC must be on the library path (the engine JIT-compiles the sm_70 kernels; a host without NVRTC falls back to host all-reduce and refuses to load).

## Settings

`tesserax --recipe . serve` reads [recipe.toml](recipe.toml); the active lines are the exact settings the Results numbers were measured with.

| Setting | Value | Purpose |
|---|---|---|
| `manifest` | `bit300` | EXLR8 `3.00 bpw` routed experts |
| `kv_dtype` | `fp8` | FP8 KV pool |
| `max_model_len` | `262144` | `256K` context per request |
| `slots` | `2` | Two concurrent requests sharing the KV pool |
| `draft` | `auto` | Bundled DFlash2 drafter |
| `spec_adaptive` | `true` | Server adapts how many draft tokens it verifies per slot |
| `sampling_defaults` | `model` | Model sampling defaults when a request omits them (`T=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`) |

## Other sizes

- **DGX Spark:** [1× DGX Spark EXLR8 `bit300` (18 slots, 2.44M FP8 KV tokens)](../../../dgx-spark/1x/exlr8-tessera/README.md), [2× DGX Spark](../../../dgx-spark/2x/exlr8-tessera/README.md)
- **Qwen4-35B-A3B on the same 4× V100:** [4× V100-SXM2 (32 GB) EXLR8 `k4`](../../../../qwen4-35b-a3b/v100/4x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen3.8-flash-next-exlr8-tessera-4x-v100` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.7` (required for the sm_70 attention/linear kernels; `tessera.bytes` sized on a V100-SXM2-32GB; measured with the `de464eb3` build, `2026-12-09`)
- Weights: [kindlingai/Qwen3.8-Flash-Next-exlr8](https://huggingface.co/kindlingai/Qwen3.8-Flash-Next-exlr8) @ `9eac06b31c42a4e3a2811823d66e3dddf13ac019`

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [kindlingai/Qwen3.8-Flash-Next-exlr8](https://huggingface.co/kindlingai/Qwen3.8-Flash-Next-exlr8).
