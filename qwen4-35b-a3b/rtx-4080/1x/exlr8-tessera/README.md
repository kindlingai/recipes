# Qwen4-35B-A3B EXLR8 k2 on 1× RTX 4080 (16 GB)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 40.96 GB host-resident PLE n-gram table, and BF16 vision tower) in calibrated **EXLR8 `k2`** (`mul1` codebook) sized for **1× 16 GB NVIDIA RTX GPU** (RTX 4080, RTX 4080 Super, RTX 5080, RTX 5070 Ti, RTX 4060 Ti 16 GB, or RTX 5060 Ti 16 GB) with [Tessera](https://github.com/kindlingai/tessera). The 2 bpw `k2` routed experts, BF16 dense trunk, INT4 `lm_head`, vision tower, and `32K` FP8 KV cache need `14.78 GB` (`13.76 GiB`) of discrete VRAM while the 40.96 GB PLE table stays in host RAM or local NVMe.

## Results

Sized `2026-12-04` with `tesserax v0.5.7` (`21fe40bd`) on `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` (`--manifest k2`, `4b74d8ce`):

- **Memory fit (`tesserax v0.5.7 size`, discrete CUDA `load_copy=0`):** **`14.78 GB` (`13.76 GiB`)** total (`14.18 GB` weights, `0.44 GB` FP8 KV at `32K` / `1` slot, `0.15 GB` scratch at `max_batch_rows=512`), leaving roughly `1.5–2.2 GiB` VRAM headroom on a dedicated 16 GiB GPU after CUDA runtime overhead.
- **Verification:** `349/349` `SHA256SUMS` verified and `40/40` layers `xxh64` verified; `k2` serving, text, tools, vision, and prefix reuse verified on CUDA hardware.
- **Benchmarks:** Marked `experimental` pending live `bench.py` measurements on physical 16 GB RTX hardware (no unmeasured speed numbers are reported here).

## Quickstart

1. Install **Tessera** `v0.5.7` or later:

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Fetch this recipe and start the server (`tesserax` downloads only the `k2` expert shards, shared `dense/`, and `ple/`, ~57.5 GB on disk):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-rtx4080 && cd qwen4-35b-a3b-exlr8-tessera-1x-rtx4080
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

Or let Tessera select the 16 GB CUDA `k2` tier automatically from `kindlingai/recipes`:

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

To download only `k2` manually and launch directly:

```bash
hf download kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4 \
  --revision 4b74d8ce51c3168106a560391d55216cc87d6e2f \
  --exclude "experts/*.k3.safetensors" \
  --exclude "experts/*.k4.safetensors" \
  --local-dir ./Qwen4-35B-A3B-exlr8-k2-k3-k4

tesserax --model ./Qwen4-35B-A3B-exlr8-k2-k3-k4 serve \
  --host 0.0.0.0 --port 8100 \
  --served-model-name qwen4-35b-a3b \
  --manifest k2 \
  --head-dtype int4_g32 \
  --dtype :operand=bf16 \
  --kv-dtype fp8 \
  --max-model-len 32768 \
  --kv-cache-tokens 32768 \
  --slots 1 \
  --max-batch-rows 512 \
  --reuse-prefix
```

## What you need

- **1× 16 GB NVIDIA RTX GPU** (RTX 4080, RTX 4080 Super, RTX 5080, RTX 5070 Ti, RTX 4060 Ti 16 GB, or RTX 5060 Ti 16 GB) with **≥ 15 GiB** free VRAM
- **64 GB host RAM** recommended (or fast PCIe 4.0 NVMe) for the 40.96 GB (`38.15 GiB`) host-resident PLE n-gram table
- **~60 GB** free local NVMe for `k2` + `dense/` + `ple/`
- **Tessera** `v0.5.7` or later (`21fe40bd+`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k2` | Selects 2 bpw `mul1` routed experts (`8.06 GB`) to fit inside 16 GiB VRAM |
| `--head-dtype` | `int4_g32` | Group-32 INT4 `lm_head` (`0.29 GB` vs `1.02 GB` BF16) |
| `--dtype` | `:operand=bf16` | BF16 Tensor Core activations (`[lower] compute = "bf16"` in `recipe.toml`) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`0.44 GB` at 32K) |
| `--max-model-len` | `32768` | 32K context window |
| `--kv-cache-tokens` | `32768` | 32K FP8 KV pool sized for 16 GiB headroom |
| `--slots` | `1` | Single active request to minimize KV and scratch overhead |
| `--max-batch-rows` | `512` | Halves prefill scratch from `0.30 GB` to `0.15 GB` |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes on stateful DeltaNet layers |

## Architecture safety notes

- **No `--mtp` on 16 GB GPUs:** Loading the native MTP drafter adds `2.68 GB` of weights, which exceeds a 16 GiB card.
- **No `--weight-dtype mxfp8` or `--dtype :store=bf16` by default:** Keeps the 16 GB tier safe on Ada (`sm_89`) and Ampere (`sm_86`) GPUs as well as Blackwell (`sm_120`). On 16 GB Blackwell cards (RTX 5080, RTX 5070 Ti, RTX 5060 Ti 16 GB), you can optionally pass `--weight-dtype mxfp8` to save another ~`1.7 GB` of VRAM for longer context (`64K–128K`).

## Other sizes

- **24 GB RTX GPU (`k3` / `k2`):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md) (`122.0 tok/s` non-MTP, `177.1 tok/s` with `--mtp 2`, `204.7 tok/s` at `C=4`)
- **32 GB RTX GPU (`k4`):** [1× RTX 5090 (32 GB) EXLR8 `k4`](../../../rtx-5090/1x/exlr8-tessera/README.md) (`27.12 GB` / `25.26 GiB`, 512K FP8 KV)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`2M` FP8 KV, 8 slots, `58.5–85.5 tok/s`)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32–48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64–128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-rtx4080` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.5.7` (`21fe40bd09cf79329e29df5806e8db995bb02608`)
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`4b74d8ce51c3168106a560391d55216cc87d6e2f`, `set_id` `b0442db094a699806c60dd3f31a8be8df890b3689b0db8b105d330b3cfdcbd4d`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
