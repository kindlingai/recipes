# Qwen4-35B-A3B EXLR8 k4 on 1× RTX 5090 (32 GB)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 40.96 GB host-resident PLE n-gram table, BF16 vision tower, and native MTP drafter) in calibrated **EXLR8 `k4`** (`mul1` codebook) sized for **1× NVIDIA RTX 5090 (32 GB, Blackwell `sm_120`)** with [Tessera](https://github.com/kindlingai/tessera). On Tessera `main` (`a6ac4b76f`), full 4 bpw `k4` routed experts, Blackwell MXFP8 dense linears, INT4 `lm_head`, vision tower, and a `512K` pooled FP8 KV cache across 4 slots require `27.72 GB` (`25.82 GiB`) of discrete VRAM (`+5.54 GiB` below `31.36 GiB` total VRAM on an empty 32 GB card) while the 40.96 GB PLE table streams from host RAM or local NVMe.

## Results

Measured `2026-12-04` on 1× NVIDIA GeForce RTX 5090 (32 GB, `sm_120`) with Tessera `main` (`a6ac4b76f`) and `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4@d2044afc`:

- **Live SparkDash throughput (measured at `128K` KV on a shared host, `--decode-temperature 0.0`, `thinking=true`, `400 max_tokens`):** **`202.3 tok/s`** code, **`201.0 tok/s`** prose, **`202.3 tok/s`** structured, **`203.6 tok/s`** JSON, **`180.3 tok/s`** 32K-ctx structured decode (`C=1`), **`322.1 tok/s`** 32K-ctx (`C=2`), **`374.9 tok/s`** at `C=2`, **`610.9 tok/s`** at `C=4`, and **`19,826 / 15,431 / 14,785 tok/s`** prefill at `2K / 8K / 32K`. Note: the shipped `512K` KV launch was not live-measured (only sized via `tesserax size`) because resident host GPU processes left `23.65 GiB` free VRAM.
- **Sizing (`tesserax a6ac4b76f size` for the shipped `256K` ctx / `512K` pooled FP8 KV / `4` slots):** **`27.72 GB` (`25.82 GiB`)** discrete VRAM (`19.10 GiB` weights, `6.19 GiB` KV, `0.53 GiB` scratch). On an empty 32 GB RTX 5090 (`31.36 GiB` total VRAM), `total - need = +5.54 GiB`; against `23.65 GiB` then-free VRAM on the busy test host, `tesserax size` returned `fits=false` (`-2.17 GiB`). Historical `tesserax v0.5.7 size`: `27.12 GB` (`25.26 GiB`) non-MTP and `27.09 GB` (`25.23 GiB`) for optional `--mtp 2` (`256K` FP8 KV / `4` slots).
- **Quality & verification:** Historical paired full-vocab BF16 KL: `k4` default `mw-KL 0.0378` (`95.51%` top-1, WikiText-2 PPL `7.181`, `+0.10%`); full Blackwell stack (`k4` + FP8 KV + MXFP8 dense + INT4 `lm_head`): `mw-KL 0.0643` (`93.96%` top-1, WikiText-2 KL `0.0764`, PPL `7.318`, `+2.01%`; keeping BF16 `lm_head` yields `mw-KL 0.0603`, PPL `7.217`, `+0.60%`). `350/350` `SHA256SUMS` and `40/40` layers `xxh64` verified.
- **Tested request sampling profile (RTX 5090 `a6ac4b76f`, `preset=qwen4`, `2048` max_tokens, `18` profiles):** `temperature=0.7, top_p=0.95, top_k=20, min_p=0.15` passed **`24/24`** (`12` prompts × `2` seeds, `6/6` JSON, `0/24` loop, `0/24` trunc). Note: `T=0.7, min_p=0.0` also passed `24/24`; at `min_p=0.15`, `T=0.8` and `T=1.0` each passed `23/24` (`0/24` loop); upstream `generation_config.json` (`T=1.0`, no `min_p`) looped `1/24` (`22/24` pass) and greedy (`T=0.0`) looped `1/12` (`10/12` pass). Because `tesserax serve` at `a6ac4b76f` defaults omitted `temperature` and `min_p` to `0.0` ([kindlingai/tessera#1968](https://github.com/kindlingai/tessera/pull/1968) is open), clients must pass all four values explicitly in each request.

| Config | Engine build | Bench KV scope | Code / Prose / Structured (tok/s) | Prefill 2K / 8K / 32K (tok/s) | C=2 / C=4 agg (tok/s) | `tesserax size` |
|---|---|---|---:|---:|---:|---:|
| `k4-mxfp8-512k-fp8` (default) | `main` (`a6ac4b76f`) | 128K KV (live) | **202.3** / 201.0 / 202.3 | 19,826 / 15,431 / 14,785 | 374.9 / 610.9 | 27.72 GB (25.82 GiB, 512K KV) |
| `k4-mxfp8-mtp2-262k-fp8` (historical, `--mtp 2`) | `v0.5.7` (`21fe40bd`) | – (sized only) | – | – | – | 27.09 GB (25.23 GiB, 256K KV) |

## Quickstart

1. Install **Tessera** `v0.5.7` or later (live benchmarks and `25.82 GiB` sizing above were measured on `main` `a6ac4b76f`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Fetch this recipe and start the server (`tesserax` downloads only the `k4` expert shards, shared `dense/`, and `ple/`, ~65.5 GB on disk):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-rtx5090 && cd qwen4-35b-a3b-exlr8-tessera-1x-rtx5090
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

Or let Tessera select the 32 GB CUDA `k4` tier automatically from `kindlingai/recipes`:

```bash
tesserax --recipe kindling:qwen4-35b-a3b serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion (pass all four tested sampling parameters explicitly until [kindlingai/tessera#1968](https://github.com/kindlingai/tessera/pull/1968) lands):

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about local inference."}],
  "temperature": 0.7,
  "top_p": 0.95,
  "top_k": 20,
  "min_p": 0.15,
  "max_tokens": 512
}'
```

To download only `k4` manually and launch directly:

```bash
hf download kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4 \
  --revision d2044afcbeef86845bff3f71db37b92fb93feeb2 \
  --exclude "experts/*.k2.safetensors" \
  --exclude "experts/*.k3.safetensors" \
  --local-dir ./Qwen4-35B-A3B-exlr8-k2-k3-k4

tesserax --model ./Qwen4-35B-A3B-exlr8-k2-k3-k4 serve \
  --host 0.0.0.0 --port 8100 \
  --served-model-name qwen4-35b-a3b \
  --manifest k4 \
  --weight-dtype mxfp8 \
  --head-dtype int4_g32 \
  --dtype :operand=bf16 \
  --kv-dtype fp8 \
  --max-model-len 262144 \
  --kv-cache-tokens 524288 \
  --slots 4 \
  --max-batch-rows 1024 \
  --reuse-prefix
```

## What you need

- **1× NVIDIA RTX 5090 (32 GB, Blackwell `sm_120`)** — dedicated card (`>=25.82 GiB` free VRAM) for full `512K` KV; reduce `--kv-cache-tokens` (e.g., `131072`) on a shared host
- **64 GB+ host RAM** recommended (or fast PCIe 4.0/5.0 NVMe) so the 40.96 GB (`38.15 GiB`) host-resident PLE table stays warm in OS page cache
- **~70 GB** free local NVMe for `k4` + `dense/` + `ple/`
- **Tessera** `v0.5.7` or later (`21fe40bd+`; live benchmarks above measured on `main` `a6ac4b76f`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4 bpw `mul1` routed experts (`16.11 GB`) with BF16 dense, shared expert, vision, and MTP |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell (`sm_120`) |
| `--head-dtype` | `int4_g32` | Group-32 INT4 `lm_head` (`0.29 GB` vs `1.02 GB` BF16) |
| `--dtype` | `:operand=bf16` | BF16 Tensor Core compute (`[lower] compute = "bf16"` in `recipe.toml`, default `f32` activations) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`6.19 GiB` for 512K tokens on `a6ac4b76f`) |
| `--max-model-len` | `262144` | 256K max context per request |
| `--kv-cache-tokens` | `524288` | 512K pooled FP8 KV across 4 slots (`27.72 GB` / `25.82 GiB` discrete VRAM need on `a6ac4b76f`) |
| `--slots` | `4` | Up to 4 concurrent continuous-batched requests |
| `--max-batch-rows` | `1024` | Prefill chunk size |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers |

## Optional MTP-2 speculative decoding

To enable native MTP-2 on 32 GB RTX 5090 (historical `v0.5.7` sizing `27.09 GB` / `25.23 GiB` VRAM, omit `--reuse-prefix`):

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100 \
  --kv-cache-tokens 262144 --mtp 2 --spec-adaptive
```

Keep default `f32` activations (do not pin `[lower.pins] activations = "bf16"`): on `a6ac4b76f` (`sm_120`, 128K KV), the multi-change Arm B config (`activations="bf16"`, `head_dtype="mxfp8"`, 47 `[lower].shape` entries) logged `142 dec / 121 pf` lowering fallback sites (vs `82 dec / 4 pf` on Arm A) and ran `-10.5%` C=1 mean and `-29.9%` to `-36.8%` prefill slower.

## Other sizes

- **16 GB RTX GPU (`k2`):** [1× RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md) (`15.91 GB` / `14.82 GiB`, 128K FP8 KV)
- **24 GB RTX GPU (`k3` / `bit250` / `k2`):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md) (`256K` FP8 KV, `126.3 tok/s` / `202.9 tok/s` `C=4`, `199.6 tok/s` with `bit250` + `--mtp 2`)
- **96 GB RTX PRO 6000 (BF16):** [1× RTX PRO 6000 BF16 Tessera recipe](../../../rtx-pro-6000/1x/bf16-tessera/README.md)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`2M` FP8 KV, 8 slots, `71.9` code / `189.7` `C=4` / `311.5` `C=8` on `a6ac4b76f`)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32–48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64–128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-rtx5090` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.5.7` (`21fe40bd09cf79329e29df5806e8db995bb02608` minimum to load `recipe.toml`); live 128K KV SparkDash benchmarks, sampling sweep, and updated 512K KV sizing (`27.72 GB` / `25.82 GiB`) measured on `main` (`a6ac4b76faa3245d5e2f4517a012f597a8a529ea`).
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`d2044afcbeef86845bff3f71db37b92fb93feeb2`, `set_id` `b0442db094a699806c60dd3f31a8be8df890b3689b0db8b105d330b3cfdcbd4d`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
