# Qwen4-35B-A3B EXLR8 k4 + DFlash2 on 1× Strix Halo (Tessera ROCm)

![Recipe Card](docs/card.png)

Native ROCm inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, host-resident PLE n-gram table, BF16 vision tower, and native 1M context) in **EXLR8 `k4`** (`4.00 bpw`, `pmul1x-f16` codebook) with the **DFlash2** block drafter ([kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4)) on **1× AMD Strix Halo (Ryzen AI Max+ 395, Radeon 8060S, `gfx1151`, 128 GB unified memory)** with [Tessera](https://github.com/kindlingai/tessera) `>=0.6.6`.

This recipe mirrors the [1× DGX Spark 128 GB recipe](../../../dgx-spark/1x/exlr8-tessera/README.md) (`k4` + DFlash2 + `2M` pooled FP8 KV across `8` slots + Full/Small PLE profiles), adapted for RDNA 3.5 (`gfx1151`) by dropping the 23 `sm_121` CUDA launch knobs and Blackwell MXFP8 repacking in favor of native BF16 dense linears and an `int4_g32` `lm_head`.

## Results

Status: **Experimental (unmeasured on Strix Halo)**.

- **Context and concurrency:** `1,048,576` max context, `2,097,152` (`2× 1M`) pooled FP8 KV tokens across `8` concurrent slots.
- **Estimated unified memory (`tessera.bytes`):** `~50.5 GB` (`~47 GiB`, pending exact `tesserax --recipe . size` verification on `gfx1151`), leaving substantial headroom inside 128 GB unified memory alongside the host PLE table.
- **Next step for promotion to `stable`:** run `tesserax --recipe . size` and the standard `bench/bench.py` suite on a 128 GB Strix Halo host and record the measured numbers in `kindling.json`.

## Quickstart

1. Install **Tessera** `v0.6.6` or later (ensure the host user is in `video` and `render` with ROCm `/opt/rocm` and `/dev/kfd` accessible):

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Start directly from `kindlingai/recipes` (downloads only the `k4` expert shards, shared BF16 `dense/`, `manifests/exlr8-manifest-k4.safetensors`, `ple/`, and the pinned DFlash2 drafter):

```bash
tesserax --recipe kindling:qwen4-35b-a3b serve --host 0.0.0.0 --port 8100
```

Or fetch this recipe folder locally first:

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-strix-halo && cd qwen4-35b-a3b-exlr8-tessera-1x-strix-halo
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion (omitted sampling parameters inherit `temperature=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` via `sampling_defaults = "model"`):

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about local inference."}],
  "max_tokens": 2048
}'
```

## What you need

- **1× AMD Strix Halo** (Ryzen AI Max+ 395, Radeon 8060S, `gfx1151`, **128 GB** unified memory)
- Linux with ROCm runtime installed (`/opt/rocm/lib/libamdhip64.so`) and access to `/dev/kfd` and `/dev/dri` (`video` and `render` groups)
- **~71 GB** free local disk for `k4` + `dense/` + `ple/` (`~65.7 GB` on disk) plus the `405 MB` DFlash2 drafter
- **Tessera** `>=0.6.6`
- **Host RAM:** the default Full PLE keeps a `40.96 GB` table in unified memory; add `--profile small` (`10.56 GB`) to save `30.40 GB`

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4.00 bpw `pmul1x-f16` routed experts (`16.11 GB`) via `manifests/exlr8-manifest-k4.safetensors` |
| Dense weights | native BF16 (`weight_dtype` unset) | Keeps 2D dense linears in native BF16 on RDNA 3.5 (`gfx1151` has no Blackwell MXFP8 tensor cores) |
| `--head-dtype` | `int4_g32` | Portable 4-bit `lm_head` without requiring Blackwell MXFP8 tiles |
| `--dtype` | `:operand=bf16` | Sets `[lower] compute = "bf16"` in `recipe.toml` |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`~24.4 GiB` for 2M pooled tokens) |
| `--max-model-len` | `1048576` | Full native 1M context window |
| `--kv-cache-tokens` | `2097152` | `2× 1M` pooled FP8 KV capacity |
| `--slots` | `8` | Up to 8 concurrent continuous-batched requests |
| `--max-batch-rows` | `1024` | Prefill chunk size |
| `--draft` / `[weights].extra.draft` | `kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4@ec4c13c2` | DFlash2 block drafter (`block 8`, `8` slots), enabled by default |
| `--guided` | enabled | Structured-output / JSON-schema FSM support |
| `--sampling-defaults` | `model` | Applies `T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` from `[config."generation_config.json"]` |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots |

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores a Layer-1 Per-Layer Embedding (PLE) n-gram table in unified memory. On a 128 GB Strix Halo this recipe uses **Full PLE by default** (`@161790ba`, `40.96 GB` BF16). Pass **`--profile small`** to load the Small `nf4_row` PLE (`@1466d791`, `10.56 GB`) and free `30.40 GB` of unified memory and disk:

```bash
tesserax --recipe . --profile small serve --host 0.0.0.0 --port 8100
```

## Other sizes

- **1× DGX Spark (128 GB CUDA):** [1× DGX Spark EXLR8 `k4` + DFlash2](../../../dgx-spark/1x/exlr8-tessera/README.md) (measured on `v0.6.6`)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [16 GB Mac (`k2`)](../../../mac-16gb/1x/exlr8-tessera/README.md), [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32-48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64-128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)
- **Discrete NVIDIA GPUs:** [1× RTX 4080 (`k2`)](../../../rtx-4080/1x/exlr8-tessera/README.md), [1× RTX 3090 (`k3`)](../../../rtx-3090/1x/exlr8-tessera/README.md), [1× RTX 5090 (`k4`)](../../../rtx-5090/1x/exlr8-tessera/README.md), [1× RTX PRO 6000 (`k4`)](../../../rtx-pro-6000/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-strix-halo` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.6` (native ROCm binary `tesserax` for Linux x86_64).
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (Full PLE `161790ba2d977a2e954fbef3b63a50f693418761`, Small PLE `1466d79114ed2ba5f14226b1fa79220a3531eaf7`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`).
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`).

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
