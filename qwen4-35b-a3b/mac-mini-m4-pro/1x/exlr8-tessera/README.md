# Qwen4-35B-A3B EXLR8 k3 on 1× Mac mini (M4 Pro)

![Recipe Card](docs/card.png)

Native Apple Silicon Metal inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 10.56 GB `nf4_row` PLE n-gram table by default via `@1466d791` with optional 40.96 GB BF16 PLE via `--profile full`, BF16 vision tower, and native MTP drafter) in calibrated **EXLR8 `k3`** (`mul1` codebook) sized for **32 GB, 36 GB, and 48 GB Apple Silicon Macs** (Mac mini M4 Pro, MacBook Pro M2/M3/M4 Pro and Max) with [Tessera](https://github.com/kindlingai/tessera). The 3 bpw `k3` tier needs `21.28 GB` (`19.82 GiB`) for weights, vision, and a `256K` FP8 KV pool across 4 slots, fitting inside 32 GB Macs (`26.80 GB` Metal working set) with `+5.52 GB` Metal headroom and leaving ample unified RAM on 32-48 GB Macs for OS and Small PLE caching.

## Results

Benchmarked `2026-12-08` on 1× Mac mini (M4 Pro, 64 GB unified memory) with `tesserax v0.6.5` (`77396b67`) on the Full BF16 PLE v4 snapshot (`kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4@161790ba`, `--manifest k3`; updated `2026-12-08` to default to Small `10.56 GB` `nf4_row` PLE at `@1466d791`, requiring `tesserax >=0.6.6`, with Full `40.96 GB` BF16 PLE via `--profile full`). Harness: gr8 `bench/bench.py` (`ccce11e`), stages `info,decode,concurrency,prefill,correct`, streams `1,2,4`, default level, no clock control (macOS):

| Config | Code / Prose / Structured (tok/s, C=1, T=0) | C=1 / C=2 / C=4 agg (tok/s) | Cold prefill 8K / 32K / 128K (tok/s) | `tesserax size` |
|---|---:|---:|---:|---:|
| `metal-k3-256k-fp8` (default) | **34.5** / **33.9** / **34.2** | **34.5** / **54.5** / **81.8** | **438** / **433** / **419** | 21.28 GB (19.82 GiB) |

- **Decode:** `512` tokens, `6` runs per workload, `T=0`; 95% CI code `34.2-34.7`, prose `33.9-33.9`, structured `34.1-34.2`. Per-stream at `C=2` / `C=4`: `27.2` / `20.4 tok/s` (TTFT p50 `0.63 s` / `1.10 s`).
- **Checks (all PASS):** count to 200 (`3/3`), prompt cache (`444` of `445` cached), needle at `128K` (`131,258` tokens), `0` suspect replies. Cached TTFT: `0.29 s` (8K), `0.31 s` (32K), `0.55 s` (128K).
- **Released `tesserax v0.6.4`** (`2c2d9771`, current installer release) loads the same recipe (ready in `4.6 s`), passes `4/4` sanity prompts, and decodes at `34.8 tok/s` per stream (`C=1`).
- **Memory (`tesserax v0.6.5 size`):** **`21.28 GB`** need (`17.19 GB` weights, `3.52 GB` FP8 KV for `256K` tokens across `4` slots, `0.29 GB` scratch, `0.29 GB` load copy), **`+5.52 GB`** headroom inside the `26.80 GB` Metal working set of a 32 GB Mac. Peak server RSS on the Mac mini: `20.5 GB`. Speed was measured on a 64 GB Mac; the 32 GB fit comes from `tesserax size`.
- **Optional native `--mtp 2` (`metal-k3-mtp2-128k-fp8`, `128K` FP8 KV / `4` slots):** **`23.27 GB`** need (`19.87 GB` weights including MTP, `2.09 GB` KV, `0.29 GB` scratch, `1.02 GB` load copy), `+3.53 GB` headroom on 32 GB Macs. On the M4 Pro (`v0.6.5`, on the weight-identical v4 `k3` snapshot), `--mtp 1/2/3` decoded at `32.4-32.8 tok/s` vs `34.3 tok/s` without MTP, so MTP is not the default here.
- **Quality (model card, weights-bundle KL vs BF16, `k3` manifest):** paired BF16 KL H2H mean `0.08787` (`89.75%` top-1), WikiText `0.06917`, held-out Final `0.16579`.

## Quickstart

1. Install **Tessera** `v0.6.6` or later (Apple Silicon Metal is the default macOS backend; `v0.6.6+` is required for Small `nf4_row` PLE):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Fetch this recipe and start the server (`tesserax` downloads only `k3` experts, shared `dense/`, and Small `10.56 GB` `nf4_row` `ple/`, ~`31.4 GB` on internal SSD):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-mac-mini-m4-pro && cd qwen4-35b-a3b-exlr8-tessera-1x-mac-mini-m4-pro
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

To download only `k3` manually and launch directly:

```bash
hf download kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4 \
  --revision 1466d79114ed2ba5f14226b1fa79220a3531eaf7 \
  --exclude "experts/*.k2.safetensors" \
  --exclude "experts/*.k4.safetensors" \
  --exclude "experts/*.k4p5.safetensors" \
  --exclude "manifests/exlr8-manifest-k2.safetensors" \
  --exclude "manifests/exlr8-manifest-bit250.safetensors" \
  --exclude "manifests/exlr8-manifest-k4.safetensors" \
  --exclude "manifests/exlr8-manifest-k4.5.safetensors" \
  --local-dir ./Qwen4-35B-A3B-exlr8-k2-k3-k4

tesserax --model ./Qwen4-35B-A3B-exlr8-k2-k3-k4 serve \
  --host 0.0.0.0 --port 8100 \
  --served-model-name qwen4-35b-a3b \
  --manifest k3 \
  --head-dtype q4_0 \
  --kv-dtype fp8 \
  --max-model-len 262144 \
  --kv-cache-tokens 262144 \
  --slots 4 \
  --max-batch-rows 512 \
  --reuse-prefix
```

## What you need

- **1× Apple Silicon Mac with 32 GB, 36 GB, or 48 GB unified memory** (Mac mini M4 Pro, MacBook Pro M2/M3/M4 Pro or Max)
- **~35 GB** free space on fast internal Apple NVMe SSD (`~31.4 GB` for `k3` + `dense/` + `10.56 GB` Small `nf4_row` `ple/`; or `~65 GB` free for `--profile full` with `40.96 GB` BF16 `ple/`)
- **Tessera** `v0.6.6` or later (`tesserax-darwin-arm64`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k3` | Selects 3 bpw `mul1` routed experts (`12.08 GB`) balanced for 32–48 GB unified memory |
| `--head-dtype` | `q4_0` | Group-32 Q4_0 unembed head (`0.29 GB` vs `1.02 GB` BF16) with coalesced Metal decode |
| `--kv-dtype` | `fp8` | Native Metal FP8 paged KV cache (`3.52 GB` for 256K tokens) |
| `--max-model-len` | `262144` | 256K max context window |
| `--kv-cache-tokens` | `262144` | 256K FP8 KV pool across 4 slots (`21.28 GB` total `tesserax size`) |
| `--slots` | `4` | Up to 4 concurrent continuous-batched streams |
| `--max-batch-rows` | `512` | Metal prefill chunk size keeping scratch at `0.29 GB` |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across multi-turn conversations |

## Optional MTP-2 speculative decoding

To enable native MTP-2 inside 32–48 GB unified memory (`23.27 GB` `tesserax size`, fits on 32 GB Macs; prefix reuse stays active with MTP):

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100 \
  --max-model-len 131072 --kv-cache-tokens 131072 --mtp 2
```

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores a large Layer-1 Per-Layer Embedding (PLE) n-gram table in host RAM / SSD (outside GPU VRAM). Two pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` trade host RAM and disk footprint against a small KL delta with `0 B` GPU VRAM change:

| Variant | Pinned revision | PLE table size (disk & host RAM) | Delta vs Full | GPU VRAM delta | Paired weights-bundle KL vs BF16 (`k4`) | Min `tesserax` |
|---|---|---:|---:|---:|---|---|
| **Full PLE (BF16)** | `@161790ba` (`main`) | `40.96 GB` (`38.15 GiB`) | baseline | `0 B` | WikiText `0.03335`, H2H `0.06138`, Final `0.10810` | `>=0.6.4` |
| **Small PLE (`nf4_row`)** | `@1466d791` (`small`) | `10.56 GB` (`9.83 GiB`) | **`-30.40 GB` (`-74.2%`)** | **`0 B`** | WikiText `0.03688` (`+0.00353`), H2H `0.06840` (`+0.00702`), Final `0.11736` (`+0.00926`) | `>=0.6.6` |

(Across `k4` and `k4.5` manifests, Small `nf4_row` PLE adds `+0.00353` to `+0.00407` WikiText KL, `+0.00702` to `+0.00902` H2H KL, and `+0.00926` to `+0.01350` held-out Final KL vs Full BF16 PLE.)

This 32-48 GB Mac recipe defaults to **Small PLE (`@1466d791`)** so the `10.56 GB` PLE table fits cleanly alongside the `21.28 GB` Metal working set in unified memory on 36-48 GB Macs (and cuts SSD footprint by `30.40 GB` on 32 GB Macs). The Small default was not benchmarked on this hardware; the results above are Full PLE runs. Pass `--profile full` to use the Full `40.96 GB` BF16 PLE table (`@161790ba`, same `21.28 GB` Metal working-set need):

```bash
tesserax --recipe . --profile full serve --host 0.0.0.0 --port 8100
```

## Other sizes

- **24 GB Apple Silicon (`k2`):** [1× Mac mini (M4) EXLR8 `k2`](../../../mac-mini-m4/1x/exlr8-tessera/README.md) (`17.13 GB`, 128K FP8 KV, 2 slots)
- **64–128 GB Apple Silicon (`k4`):** [1× Mac Studio EXLR8 `k4`](../../../mac-studio/1x/exlr8-tessera/README.md) (`49.83 GB`, 1M BF16 KV, 8 slots, optional `--profile mtp`)
- **NVIDIA RTX GPUs (`k2` / `k3` / `k4`):** [16 GB RTX 4080 (`k2`)](../../../rtx-4080/1x/exlr8-tessera/README.md), [24 GB RTX 3090 (`k3`)](../../../rtx-3090/1x/exlr8-tessera/README.md), [32 GB RTX 5090 (`k4`)](../../../rtx-5090/1x/exlr8-tessera/README.md)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`2M` FP8 KV, 8 slots)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-mac-mini-m4-pro` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.6.6` or later (`tesserax-darwin-arm64`, required for Small `nf4_row` PLE `@1466d791`); benchmarked on `v0.6.5` (`77396b67dc3e003deceffe61bfba21deed2e05c0`) on the Full BF16 PLE v4 snapshot
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`1466d79114ed2ba5f14226b1fa79220a3531eaf7` default Small `nf4_row` PLE; `161790ba2d977a2e954fbef3b63a50f693418761` via `--profile full`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
