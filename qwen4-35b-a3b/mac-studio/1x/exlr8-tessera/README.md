# Qwen4-35B-A3B EXLR8 k4 on 1× Mac Studio (Apple Silicon)

![Recipe Card](docs/card.png)

Native Apple Silicon Metal 4 inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 40.96 GB host-resident PLE n-gram table, BF16 vision tower, native MTP drafter, and native 1M context) in calibrated **EXLR8 `k4`** (`mul1` codebook) sized for **64 GB–256 GB Apple Silicon Macs** (Mac Studio, MacBook Pro 64/96/128/256 GB) with [Tessera](https://github.com/kindlingai/tessera). The 4 bpw `k4` tier uses `49.57 GB` (`46.16 GiB`) for weights, vision, and a `1M` BF16 KV cache (`1M` max context, 4 slots, prefix reuse), fitting 64 GB Macs while keeping the entire `40.96 GB` PLE table hot in OS page cache on 96–256 GB Macs.

## Results

Measured `2026-12-05` on **1× Mac Studio (Apple M5 Ultra, `applegpu_g17d`, 80-core GPU, Metal 4 `tensor_ops`, 256 GB unified / 240 GB working set, 1,228 GB/s, macOS 27.2)** with Tessera (`perf/m5-ultra-metal` `098a7c1d`) and `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` (`--manifest k4`, `d2044afc`):

| Mode | Cold boot | Decode C=1 (code / prose / struct / count) | Concurrency (C=1 / C=2 / C=4) | Cold prefill (8K / 32K / 128K) | Cached TTFT (8K / 32K / 128K) | Metal `size` |
|---|---:|---|---|---|---|---:|
| **Default (`1M` BF16 KV)** | `10.2 s` | `88.7 / 88.0 / 93.4 / 92.4 tok/s` | `91.7 / 134.6 / 238.5 tok/s` | `3,507 / 3,675 / 3,513 tok/s` | `0.09 / 0.18 / 0.24 s` | `49.57 GB` |
| **`--profile mtp` (MTP-3, `1M` FP8 KV)** | `38.7 s` | `122.3 / 104.7 / 148.7 / 140.1 tok/s` | `115.9 / 174.9 / 192.6 tok/s` | `2,806 / 2,883 / 2,770 tok/s` | `0.10 / 0.18 / 0.24 s` | `41.45 GB` |

- **Post-prefill decode:** `70.0 tok/s` @ 8K, `65.0 tok/s` @ 32K, `55.8 tok/s` @ 128K (`58.2 tok/s` @ 128K with MTP-3).
- **Correctness & verification (`bench.py` + E2E):** 128K needle-in-a-haystack (`130,942` tokens) **PASS**, count-to-200 **PASS (3/3)**, stateful prefix reuse **PASS (472/473 cached)**, Vision E2E **PASS**, `sampling-sweep.py --preset qwen4` **PASS** (`t=0.8, top_p=0.95, top_k=20, min_p=0.1`, 0.0% loops, 100.0% JSON validity), 0 suspect replies.
- **Quantization quality:** Paired full-vocab BF16 KL (`k4` default): `mw-KL 0.0378` (`95.51%` top-1, WikiText-2 KL `0.0430`, PPL `7.181`, `+0.10%`).

## Quickstart

1. Install **Tessera** (`tesserax-darwin-arm64`, built from `perf/m5-ultra-metal` `098a7c1d` or `>=v0.6.1`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Fetch this recipe and start the server (`tesserax` downloads only `k4` experts, shared `dense/`, and `ple/`, ~65.5 GB on internal SSD):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-mac-studio && cd qwen4-35b-a3b-exlr8-tessera-1x-mac-studio
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

For maximum single-stream decode speed (`122–149 tok/s`), use the built-in `--profile mtp` profile:

```bash
tesserax --recipe . --profile mtp serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion:

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about Apple Silicon."}],
  "max_tokens": 128
}'
```

## What you need

- **1× Apple Silicon Mac with 64 GB, 96 GB, 128 GB, or 256 GB unified memory** (Mac Studio M2/M3/M4/M5 Max or Ultra; MacBook Pro 64–128 GB)
- **~70 GB** free space on fast internal Apple NVMe SSD (`65.5 GB` for `k4` + `dense/` + 40.96 GB `ple/`)
- **Tessera** (`tesserax-darwin-arm64`, Metal 4 `tensor_ops` accelerated on Apple M5)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `[lower] compute` | `bf16` | Activates Metal 4 `matmul2d` (`tensor_mm_metal`) and `simdgroup_bfloat8x8` prefill |
| `[lower] barred` | `["lanes_bf16"]` | Keeps dense BF16 decode on native `lanes_metal_bf16` across all shapes |
| `[lower] shape` | `picked_trellis_metal:dec_splits,chip=applegpu_g17d = 8` | Chip-scoped 8-way split-K MoE decode saturating 80-core M5 Ultra |
| `--manifest` | `k4` | Selects calibrated 4 bpw `mul1` routed experts (`16.11 GB`) |
| `--head-dtype` | `q4_0` | Group-32 Q4_0 unembed head (`0.29 GB` vs `1.02 GB` BF16) |
| `--kv-dtype` | `bf16` | Native Metal BF16 paged KV cache (+15% faster prefill vs FP8 KV; `49.57 GB` total) |
| `--max-model-len` / `--kv-cache-tokens` | `1048576` / `1048576` | Full native 1M context window (`4` concurrent slots) |
| `--max-batch-rows` | `2048` | Metal 4 prefill chunk size saturating tensor ops (`3,507–3,675 tok/s`) |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes (`0.09–0.24 s` warm TTFT up to 128K) |
| `--sampling-defaults` | `model` | Applies verified `[config."generation_config.json"]` (`t=0.8, top_p=0.95, top_k=20, min_p=0.1`) |

## Built-in `--profile mtp`

Pass `--profile mtp` to enable native adaptive MTP-3 (`--mtp 3 --spec-adaptive --kv-dtype fp8`, `41.45 GB` Metal working set, prefix reuse active). Single-stream decode rises to `122.3` code / `104.7` prose / `148.7` structured / `140.1` counting tok/s while remaining well inside 64 GB Macs.

## Other sizes

- **128–256 GB Mac Studio (Official BF16):** [1× Mac Studio Official BF16](../bf16-tessera/README.md) (`97.54 GB`, 1M BF16 KV, 8 slots, `301 tok/s` @ C=8, `3,850 tok/s` prefill)
- **24 GB Apple Silicon (`k2`):** [1× Mac mini (M4) EXLR8 `k2`](../../../mac-mini-m4/1x/exlr8-tessera/README.md) (`17.13 GB`, 128K FP8 KV, 2 slots)
- **32–48 GB Apple Silicon (`k3`):** [1× Mac mini (M4 Pro) EXLR8 `k3`](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md) (`22.80 GB`, 256K FP8 KV, optional `--mtp 2`)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`2M` FP8 KV, 8 slots)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-mac-studio` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) branch `perf/m5-ultra-metal` (`098a7c1d`, `tesserax-darwin-arm64`)
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`d2044afcbeef86845bff3f71db37b92fb93feeb2`, `set_id` `b0442db094a699806c60dd3f31a8be8df890b3689b0db8b105d330b3cfdcbd4d`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
