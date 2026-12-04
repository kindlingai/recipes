# Qwen4-35B-A3B EXLR8 k4 on 1× RTX 5090 (32 GB)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 40.96 GB host-resident PLE n-gram table, BF16 vision tower, and native MTP drafter) in calibrated **EXLR8 `k4`** (`mul1` codebook) sized for **1× NVIDIA RTX 5090 (32 GB, Blackwell `sm_120`)** with [Tessera](https://github.com/kindlingai/tessera). Full 4 bpw `k4` routed experts, Blackwell MXFP8 dense linears, INT4 `lm_head`, vision tower, and a `512K` pooled FP8 KV cache across 4 slots fit in `27.12 GB` (`25.26 GiB`) of discrete VRAM while the 40.96 GB PLE table streams from host RAM or local NVMe.

## Results

Sized `2026-12-04` with `tesserax v0.5.7` (`21fe40bd`) on `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` (`--manifest k4`, `4b74d8ce`):

- **Default (`k4-mxfp8-512k-fp8`, non-MTP + `--reuse-prefix`):** **`27.12 GB` (`25.26 GiB`)** discrete VRAM (`20.51 GB` weights, `6.31 GB` FP8 KV for `512K` pooled tokens / `256K` max context / `4` slots, `0.30 GB` scratch), leaving ~`5.5–6 GiB` VRAM headroom on a 32 GiB RTX 5090.
- **Optional native `--mtp 2` (`k4-mxfp8-mtp2-262k-fp8`, `256K` FP8 KV / `4` slots):** **`27.09 GB` (`25.23 GiB`)** discrete VRAM (`23.19 GB` weights including MTP, `3.59 GB` KV, `0.31 GB` scratch).
- **Verification:** `349/349` `SHA256SUMS` verified and `40/40` layers `xxh64` verified; `k4` + MXFP8 + MTP-2 serving verified on Blackwell hardware.
- **Benchmarks:** Marked `experimental` pending live `bench.py` measurements on physical RTX 5090 hardware (no unmeasured speed numbers are reported here).

## Quickstart

1. Install **Tessera** `v0.5.7` or later:

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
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

3. Send a test chat completion:

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about local inference."}],
  "max_tokens": 128
}'
```

To download only `k4` manually and launch directly:

```bash
hf download kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4 \
  --revision 4b74d8ce51c3168106a560391d55216cc87d6e2f \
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

- **1× NVIDIA RTX 5090 (32 GB, Blackwell `sm_120`)**
- **64 GB+ host RAM** recommended (or fast PCIe 4.0/5.0 NVMe) so the 40.96 GB (`38.15 GiB`) host-resident PLE table stays warm in OS page cache
- **~70 GB** free local NVMe for `k4` + `dense/` + `ple/`
- **Tessera** `v0.5.7` or later (`21fe40bd+`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4 bpw `mul1` routed experts (`16.11 GB`) with BF16 dense, shared expert, vision, and MTP |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell (`sm_120`) |
| `--head-dtype` | `int4_g32` | Group-32 INT4 `lm_head` (`0.29 GB` vs `1.02 GB` BF16) |
| `--dtype` | `:operand=bf16` | BF16 Tensor Core activations (`[lower] compute = "bf16"` in `recipe.toml`) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`~6.31 GB` for 512K tokens) |
| `--max-model-len` | `262144` | 256K max context per request |
| `--kv-cache-tokens` | `524288` | 512K pooled FP8 KV across 4 slots (`27.12 GB` / `25.26 GiB` discrete VRAM) |
| `--slots` | `4` | Up to 4 concurrent continuous-batched requests |
| `--max-batch-rows` | `1024` | Prefill chunk size |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers |

## Optional MTP-2 speculative decoding

To enable native MTP-2 on 32 GB RTX 5090 (`27.09 GB` / `25.23 GiB` VRAM, omit `--reuse-prefix`):

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100 \
  --kv-cache-tokens 262144 --mtp 2 --spec-adaptive
```

On Blackwell (`sm_120`), you can also add `--dtype :store=bf16` for additional activation bandwidth savings.

## Other sizes

- **16 GB RTX GPU (`k2`):** [1× RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md) (`14.78 GB` / `13.76 GiB` VRAM)
- **24 GB RTX GPU (`k3` / `k2`):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md) (`122.0 tok/s` non-MTP, `177.1 tok/s` with `--mtp 2`, `204.7 tok/s` at `C=4`)
- **96 GB RTX PRO 6000 (BF16):** [1× RTX PRO 6000 BF16 Tessera recipe](../../../rtx-pro-6000/1x/bf16-tessera/README.md)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`2M` FP8 KV, 8 slots, `58.5–85.5 tok/s`)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32–48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64–128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-rtx5090` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.5.7` (`21fe40bd09cf79329e29df5806e8db995bb02608`, includes PR [#1892](https://github.com/kindlingai/tessera/pull/1892) native Qwen4 EXLR8 MTP)
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`4b74d8ce51c3168106a560391d55216cc87d6e2f`, `set_id` `b0442db094a699806c60dd3f31a8be8df890b3689b0db8b105d330b3cfdcbd4d`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
