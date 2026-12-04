# Qwen4-35B-A3B EXLR8 k3 on 1× Mac mini (M4 Pro)

![Recipe Card](docs/card.png)

Native Apple Silicon Metal inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 40.96 GB host-resident PLE n-gram table, BF16 vision tower, and native MTP drafter) in calibrated **EXLR8 `k3`** (`mul1` codebook) sized for **32 GB, 36 GB, and 48 GB Apple Silicon Macs** (Mac mini M4 Pro, MacBook Pro M2/M3/M4 Pro and Max) with [Tessera](https://github.com/kindlingai/tessera). The 3 bpw `k3` tier needs `22.80 GB` (`21.23 GiB`) for weights, vision, and a `256K` FP8 KV pool across 4 slots, fitting inside 32 GB Macs (`26.80 GB` Metal working set) with `+4.00 GB` Metal headroom and leaving ample unified RAM on 48 GB Macs for OS and PLE caching.

## Results

Sized `2026-12-04` on an Apple M2 Max 32 GB (`26.80 GB` Metal working set) with `tesserax v0.5.7` (`21fe40bd`) on `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` (`--manifest k3`, `d2044afc`):

- **Default (`metal-k3-256k-fp8`, non-MTP + `--reuse-prefix`):** **`22.80 GB` (`21.23 GiB`)** total (`18.21 GB` weights, `3.29 GB` FP8 KV for `256K` tokens across `4` slots, `0.29 GB` scratch, `1.02 GB` integrated load copy), **`fits: true`** on 32 GB Macs (**`+4.00 GB`** headroom), 36 GB Macs (`+6.19 GB`), and 48 GB Macs (`+15.85 GB` Metal headroom, ~`25 GB` unified RAM for macOS and PLE cache).
- **Optional native `--mtp 2` (`metal-k3-mtp2-128k-fp8`, `128K` FP8 KV / `4` slots):** **`24.13 GB` (`22.47 GiB`)** total (`20.89 GB` weights including MTP, `1.93 GB` KV, `0.29 GB` scratch, `1.02 GB` load copy), **`fits: true`** on 32 GB Macs (**`+2.67 GB`** headroom).
- **Quality & verification:** Paired full-vocab BF16 KL (`k3` default): `mw-KL 0.0893` (`92.93%` top-1, WikiText-2 KL `0.0887`, PPL `7.226`, `+0.74%`). `350/350` `SHA256SUMS` and `40/40` layers `xxh64` verified.
- **Benchmarks:** Marked `experimental` pending live `bench.py` measurements on 32–48 GB Apple Silicon hardware (no unmeasured speed numbers are reported here).

## Quickstart

1. Install **Tessera** `v0.5.7` or later (Apple Silicon Metal is the default macOS backend):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Fetch this recipe and start the server (`tesserax` downloads only `k3` experts, shared `dense/`, and `ple/`, ~61.5 GB on internal SSD):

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
  --revision d2044afcbeef86845bff3f71db37b92fb93feeb2 \
  --exclude "experts/*.k2.safetensors" \
  --exclude "experts/*.k4.safetensors" \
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
- **~65 GB** free space on fast internal Apple NVMe SSD (`61.5 GB` for `k3` + `dense/` + 40.96 GB `ple/`)
- **Tessera** `v0.5.7` or later (`tesserax-darwin-arm64`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k3` | Selects 3 bpw `mul1` routed experts (`12.08 GB`) balanced for 32–48 GB unified memory |
| `--head-dtype` | `q4_0` | Group-32 Q4_0 unembed head (`0.29 GB` vs `1.02 GB` BF16) with coalesced Metal decode |
| `--kv-dtype` | `fp8` | Native Metal FP8 paged KV cache (`3.29 GB` for 256K tokens) |
| `--max-model-len` | `262144` | 256K max context window |
| `--kv-cache-tokens` | `262144` | 256K FP8 KV pool across 4 slots (`22.80 GB` total `tesserax size`) |
| `--slots` | `4` | Up to 4 concurrent continuous-batched streams |
| `--max-batch-rows` | `512` | Metal prefill chunk size keeping scratch at `0.29 GB` |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across multi-turn conversations |

## Optional MTP-2 speculative decoding

To enable native MTP-2 inside 32–48 GB unified memory (`24.13 GB` `tesserax size`, `fits: true` on 32 GB Macs; omit `--reuse-prefix`):

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100 \
  --max-model-len 131072 --kv-cache-tokens 131072 --mtp 2 --spec-adaptive
```

## Other sizes

- **24 GB Apple Silicon (`k2`):** [1× Mac mini (M4) EXLR8 `k2`](../../../mac-mini-m4/1x/exlr8-tessera/README.md) (`17.13 GB`, 128K FP8 KV, 2 slots)
- **64–128 GB Apple Silicon (`k4`):** [1× Mac Studio EXLR8 `k4`](../../../mac-studio/1x/exlr8-tessera/README.md) (`41.94 GB`, 1M ctx / 1.5M FP8 KV, optional `--mtp 2`)
- **NVIDIA RTX GPUs (`k2` / `k3` / `k4`):** [16 GB RTX 4080 (`k2`)](../../../rtx-4080/1x/exlr8-tessera/README.md), [24 GB RTX 3090 (`k3`)](../../../rtx-3090/1x/exlr8-tessera/README.md), [32 GB RTX 5090 (`k4`)](../../../rtx-5090/1x/exlr8-tessera/README.md)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`2M` FP8 KV, 8 slots)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-mac-mini-m4-pro` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.5.7` (`21fe40bd09cf79329e29df5806e8db995bb02608`, `tesserax-darwin-arm64`)
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`d2044afcbeef86845bff3f71db37b92fb93feeb2`, `set_id` `b0442db094a699806c60dd3f31a8be8df890b3689b0db8b105d330b3cfdcbd4d`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
