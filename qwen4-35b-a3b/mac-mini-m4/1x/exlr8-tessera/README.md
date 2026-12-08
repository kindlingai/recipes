# Qwen4-35B-A3B EXLR8 k2 on 1× Mac mini (M4)

![Recipe Card](docs/card.png)

Native Apple Silicon Metal inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 10.56 GB `nf4_row` PLE n-gram table by default via `@1466d791` with optional 40.96 GB BF16 PLE via `--profile full`, and BF16 vision tower) in calibrated **EXLR8 `k2`** (`mul1` codebook) sized for **24 GB Apple Silicon Macs** (Mac mini M4, MacBook Air/Pro 24 GB) with [Tessera](https://github.com/kindlingai/tessera). The 2 bpw `k2` tier needs `17.13 GB` (`15.95 GiB`) inside macOS's `19.07 GB` Metal working set, leaving headroom for macOS and 4 KiB-aligned PLE reads from internal SSD.

## Results

Updated `2026-12-08` to default to Small `10.56 GB` `nf4_row` PLE at `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4@1466d791` (requiring `tesserax >=0.6.6`, with Full `40.96 GB` BF16 PLE at `@161790ba` available via `--profile full`), retaining the `2026-12-04` Apple Silicon Metal sizing baseline (`tesserax v0.5.7`, `21fe40bd`, `--manifest k2`):

- **Memory fit (`tesserax v0.5.7 size`, Metal):** **`17.13 GB` (`15.95 GiB`)** total (`14.18 GB` weights, `1.64 GB` FP8 KV for `128K` tokens across `2` slots, `0.29 GB` scratch, `1.02 GB` integrated load copy) <= `19.07 GB` stock 24 GB Mac Metal working set (**`+1.94 GB`** Metal headroom, plus ~`7 GB` remaining unified RAM for macOS and PLE read buffers).
- **Quality & verification:** Historical `2026-12-04` baseline paired full-vocab BF16 KL (`k2` default): `mw-KL 0.2394` (`87.89%` top-1, WikiText-2 KL `0.2359`, PPL `7.412`, `+3.33%`). `448/448` `SHA256SUMS` verified at `@161790ba`.
- **Benchmarks:** Marked `experimental` pending live `bench.py` measurements on a 24 GB Apple M4 Mac mini (no unmeasured speed numbers are reported here).

## Quickstart

1. Install **Tessera** `v0.6.6` or later (Apple Silicon Metal is the default macOS backend; `v0.6.6+` is required for Small `nf4_row` PLE):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Fetch this recipe and start the server (`tesserax` downloads only `k2` experts, shared `dense/`, and Small `10.56 GB` `nf4_row` `ple/`, ~`27.1 GB` on internal SSD):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-mac-mini-m4 && cd qwen4-35b-a3b-exlr8-tessera-1x-mac-mini-m4
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

Or let Tessera select the matching Apple Silicon RAM tier automatically from `kindlingai/recipes` (24 GB -> `k2`, 32–48 GB -> `k3`, 64–128 GB -> `k4`):

```bash
tesserax --recipe kindling:qwen4-35b-a3b serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion:

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about Apple Silicon."}],
  "max_tokens": 128
}'
```

To download only `k2` manually and launch directly:

```bash
hf download kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4 \
  --revision 1466d79114ed2ba5f14226b1fa79220a3531eaf7 \
  --exclude "experts/*.k3.safetensors" \
  --exclude "experts/*.k4.safetensors" \
  --exclude "experts/*.k4p5.safetensors" \
  --local-dir ./Qwen4-35B-A3B-exlr8-k2-k3-k4

tesserax --model ./Qwen4-35B-A3B-exlr8-k2-k3-k4 serve \
  --host 0.0.0.0 --port 8100 \
  --served-model-name qwen4-35b-a3b \
  --manifest k2 \
  --head-dtype q4_0 \
  --kv-dtype fp8 \
  --max-model-len 131072 \
  --kv-cache-tokens 131072 \
  --slots 2 \
  --max-batch-rows 512 \
  --reuse-prefix
```

## What you need

- **1× Apple Silicon Mac with 24 GB unified memory** (Mac mini M4, MacBook Pro 24 GB, or any 24 GB+ Apple Silicon Mac)
- **~30 GB** free space on fast internal Apple NVMe SSD (`~27.1 GB` for `k2` + `dense/` + `10.56 GB` Small `nf4_row` `ple/`; or `~60 GB` free for `--profile full` with `40.96 GB` BF16 `ple/`)
- **Tessera** `v0.6.6` or later (`tesserax-darwin-arm64`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k2` | Selects 2 bpw `mul1` routed experts (`8.06 GB`) to fit inside 24 GB unified memory |
| `--head-dtype` | `q4_0` | Group-32 Q4_0 unembed head (`0.29 GB` vs `1.02 GB` BF16) with coalesced Metal decode |
| `--kv-dtype` | `fp8` | Native Metal FP8 paged KV cache (`1.64 GB` for 128K tokens) |
| `--max-model-len` | `131072` | 128K context window |
| `--kv-cache-tokens` | `131072` | 128K FP8 KV pool leaving `+1.94 GB` Metal headroom on stock 24 GB Macs |
| `--slots` | `2` | Up to 2 concurrent streams |
| `--max-batch-rows` | `512` | Metal prefill chunk size keeping scratch at `0.29 GB` |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across multi-turn conversations |

## Apple Silicon RAM tiers and PLE storage

On Apple Silicon, `tesserax --recipe kindling:qwen4-35b-a3b` picks the largest EXLR8 tier that fits macOS's `recommendedMaxWorkingSetSize`:

| Unified RAM | Metal working set | Auto-selected tier | `tesserax size` need | PLE placement |
|---:|---:|---|---:|---|
| 24 GB | ~19.1 GB | **`k2`** (`mac-mini-m4`) | 17.13 GB (`128K`, 2 slots) | Streamed on demand from internal NVMe |
| 32 / 36 / 48 GB | ~26.8–38.6 GB | **`k3`** (`mac-mini-m4-pro`) | 22.80 GB (`256K`, 4 slots) | Partial OS page cache + internal NVMe |
| 64 / 96 / 128 GB | ~51.5–103.1 GB | **`k4`** (`mac-studio`) | 41.94 GB (`1.5M`, 4 slots) | Hot OS page cache (100% RAM-resident on 96–128 GB) |

Keep the weights directory on fast internal Apple SSD rather than an external USB drive so Layer-1 PLE n-gram lookups stay low-latency.

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores a large Layer-1 Per-Layer Embedding (PLE) n-gram table in host RAM / SSD (outside GPU VRAM). Two pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` trade host RAM and disk footprint against a small KL delta with `0 B` GPU VRAM change:

| Variant | Pinned revision | PLE table size (disk & host RAM) | Delta vs Full | GPU VRAM delta | Paired weights-bundle KL vs BF16 (`k4`) | Min `tesserax` |
|---|---|---:|---:|---:|---|---|
| **Full PLE (BF16)** | `@161790ba` (`main`) | `40.96 GB` (`38.15 GiB`) | baseline | `0 B` | WikiText `0.03335`, H2H `0.06138`, Final `0.10810` | `>=0.6.4` |
| **Small PLE (`nf4_row`)** | `@1466d791` (`small`) | `10.56 GB` (`9.83 GiB`) | **`-30.40 GB` (`-74.2%`)** | **`0 B`** | WikiText `0.03688` (`+0.00353`), H2H `0.06840` (`+0.00702`), Final `0.11736` (`+0.00926`) | `>=0.6.6` |

(Across `k4` and `k4.5` manifests, Small `nf4_row` PLE adds `+0.00353` to `+0.00407` WikiText KL, `+0.00702` to `+0.00902` H2H KL, and `+0.00926` to `+0.01350` held-out Final KL vs Full BF16 PLE.)

This 24 GB Mac recipe defaults to **Small PLE (`@1466d791`)** to save `30.40 GB` of internal SSD and leave more unified RAM for macOS. The Small default was not benchmarked on this hardware; the results above are Full PLE runs. Pass `--profile full` to use the Full `40.96 GB` BF16 PLE table (`@161790ba`, same `17.13 GB` Metal working-set need):

```bash
tesserax --recipe . --profile full serve --host 0.0.0.0 --port 8100
```

## Other sizes

- **32–48 GB Apple Silicon (`k3`):** [1× Mac mini (M4 Pro) EXLR8 `k3`](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md) (`22.80 GB`, 256K FP8 KV, optional `--mtp 2`)
- **64–128 GB Apple Silicon (`k4`):** [1× Mac Studio EXLR8 `k4`](../../../mac-studio/1x/exlr8-tessera/README.md) (`41.94 GB`, 1M ctx / 1.5M FP8 KV, optional `--mtp 2`)
- **NVIDIA RTX GPUs (`k2` / `k3` / `k4`):** [16 GB RTX 4080 (`k2`)](../../../rtx-4080/1x/exlr8-tessera/README.md), [24 GB RTX 3090 (`k3`)](../../../rtx-3090/1x/exlr8-tessera/README.md), [32 GB RTX 5090 (`k4`)](../../../rtx-5090/1x/exlr8-tessera/README.md)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`2M` FP8 KV, 8 slots)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-mac-mini-m4` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.6` (`tesserax-darwin-arm64`, required for Small `nf4_row` PLE `@1466d791` and single-file v4 `.safetensors` manifests; `tessera.bytes` sized on `v0.5.7` `21fe40bd09cf79329e29df5806e8db995bb02608`)
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`1466d79114ed2ba5f14226b1fa79220a3531eaf7` default Small `nf4_row` PLE; `161790ba2d977a2e954fbef3b63a50f693418761` via `--profile full`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
