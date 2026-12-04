# Qwen4-35B-A3B EXLR8 k4 on 1× Mac Studio (Apple Silicon)

![Recipe Card](docs/card.png)

Native Apple Silicon Metal inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 40.96 GB host-resident PLE n-gram table, BF16 vision tower, native MTP drafter, and native 1M context) in calibrated **EXLR8 `k4`** (`mul1` codebook) sized for **64 GB, 96 GB, and 128 GB+ Apple Silicon Macs** (Mac Studio, MacBook Pro 64–128 GB) with [Tessera](https://github.com/kindlingai/tessera). The 4 bpw `k4` tier uses `41.94 GB` (`39.06 GiB`) for weights, vision, and a `1.5M` pooled FP8 KV cache (`1M` max context, 4 slots), leaving ample unified RAM on 64 GB Macs and keeping the full `40.96 GB` PLE table resident in OS page cache on 96–128 GB Macs.

## Results

Sized `2026-12-04` on Apple Silicon Metal with `tesserax v0.5.7` (`21fe40bd`) on `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` (`--manifest k4`, `d2044afc`):

- **Default (`metal-k4-15m-fp8`, non-MTP + `--reuse-prefix`):** **`41.94 GB` (`39.06 GiB`)** total (`22.23 GB` weights, `18.40 GB` FP8 KV for `1.5M` tokens / `1M` max context / `4` slots, `0.29 GB` scratch, `1.02 GB` integrated load copy) <= `51.54 GB` 64 GB Metal working set (**`+9.60 GB`** Metal headroom; `+35.4 GB` on 96 GB; `+61.2 GB` on 128 GB).
- **Optional native `--mtp 2` (`metal-k4-mtp2-1m-fp8`, `1M` FP8 KV / `4` slots):** **`39.79 GB` (`37.06 GiB`)** total (`24.92 GB` weights including MTP, `13.57 GB` KV, `0.29 GB` scratch, `1.02 GB` load copy) <= `51.54 GB` 64 GB Metal working set (**`+11.75 GB`** headroom).
- **Quality & verification:** Paired full-vocab BF16 KL (`k4` default): `mw-KL 0.0378` (`95.51%` top-1, WikiText-2 KL `0.0430`, PPL `7.181`, `+0.10%`). `350/350` `SHA256SUMS` and `40/40` layers `xxh64` verified.
- **Benchmarks:** Marked `experimental` pending live `bench.py` measurements on 64–128 GB Apple Silicon hardware (no unmeasured speed numbers are reported here).

## Quickstart

1. Install **Tessera** `v0.5.7` or later (Apple Silicon Metal is the default macOS backend):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Fetch this recipe and start the server (`tesserax` downloads only `k4` experts, shared `dense/`, and `ple/`, ~65.5 GB on internal SSD):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-mac-studio && cd qwen4-35b-a3b-exlr8-tessera-1x-mac-studio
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
  --head-dtype q4_0 \
  --kv-dtype fp8 \
  --max-model-len 1048576 \
  --kv-cache-tokens 1572864 \
  --slots 4 \
  --max-batch-rows 512 \
  --reuse-prefix
```

## What you need

- **1× Apple Silicon Mac with 64 GB, 96 GB, or 128 GB+ unified memory** (Mac Studio or MacBook Pro M2/M3/M4 Max or Ultra)
- **~70 GB** free space on fast internal Apple NVMe SSD (`65.5 GB` for `k4` + `dense/` + 40.96 GB `ple/`)
- **Tessera** `v0.5.7` or later (`tesserax-darwin-arm64`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4 bpw `mul1` routed experts (`16.11 GB`) for highest quality |
| `--head-dtype` | `q4_0` | Group-32 Q4_0 unembed head (`0.29 GB` vs `1.02 GB` BF16) with coalesced Metal decode |
| `--kv-dtype` | `fp8` | Native Metal FP8 paged KV cache (`18.40 GB` for 1.5M tokens) |
| `--max-model-len` | `1048576` | Full native 1M context window |
| `--kv-cache-tokens` | `1572864` | `1.5M` pooled FP8 KV across 4 slots (`41.94 GB` total `tesserax size`) |
| `--slots` | `4` | Up to 4 concurrent continuous-batched streams |
| `--max-batch-rows` | `512` | Metal prefill chunk size keeping scratch at `0.29 GB` |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across multi-turn conversations |

## Optional MTP-2 speculative decoding

To enable native MTP-2 inside 64–128 GB unified memory (`39.79 GB` `tesserax size`, `1M` FP8 KV / `4` slots; omit `--reuse-prefix`):

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100 \
  --kv-cache-tokens 1048576 --mtp 2 --spec-adaptive
```

On 96–128 GB Macs, you can also raise `--kv-cache-tokens 2097152 --slots 8` while keeping the entire 40.96 GB PLE table warm in unified RAM page cache.

## Other sizes

- **24 GB Apple Silicon (`k2`):** [1× Mac mini (M4) EXLR8 `k2`](../../../mac-mini-m4/1x/exlr8-tessera/README.md) (`17.13 GB`, 128K FP8 KV, 2 slots)
- **32–48 GB Apple Silicon (`k3`):** [1× Mac mini (M4 Pro) EXLR8 `k3`](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md) (`22.80 GB`, 256K FP8 KV, optional `--mtp 2`)
- **NVIDIA RTX GPUs (`k2` / `k3` / `k4`):** [16 GB RTX 4080 (`k2`)](../../../rtx-4080/1x/exlr8-tessera/README.md), [24 GB RTX 3090 (`k3`)](../../../rtx-3090/1x/exlr8-tessera/README.md), [32 GB RTX 5090 (`k4`)](../../../rtx-5090/1x/exlr8-tessera/README.md)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`2M` FP8 KV, 8 slots)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-mac-studio` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.5.7` (`21fe40bd09cf79329e29df5806e8db995bb02608`, `tesserax-darwin-arm64`)
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`d2044afcbeef86845bff3f71db37b92fb93feeb2`, `set_id` `b0442db094a699806c60dd3f31a8be8df890b3689b0db8b105d330b3cfdcbd4d`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
