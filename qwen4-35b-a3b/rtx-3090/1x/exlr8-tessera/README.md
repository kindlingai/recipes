# Qwen4-35B-A3B EXLR8 k3 on 1× RTX 3090 (24 GB)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 40.96 GB host-resident PLE n-gram table, BF16 vision tower, and native MTP drafter) in calibrated **EXLR8 `k3`** (`mul1` codebook) on **1× 24 GB NVIDIA RTX GPU** (RTX 3090, RTX 3090 Ti, or RTX 4090) with [Tessera](https://github.com/kindlingai/tessera). The 3 bpw `k3` routed experts fit comfortably inside 24 GiB VRAM (`18.38–18.89 GiB` live VRAM non-MTP, `21.91 GiB` with native `--mtp 2` and 4 slots) while the 40.96 GB PLE table streams from host RAM or NVMe without occupying GPU VRAM.

## Results

Measured `2026-12-04` on 1× NVIDIA GeForce RTX 3090 (24 GiB VRAM, Ampere `sm_86`, PCIe 4.0 x16, local NVMe, warm host PLE page cache) with Tessera `main` `11a3d18a` (`v0.5.7` + PR `#1898`), `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4`, greedy `temperature=0` (`17*23=391` parity PASS across all configs):

- **Default (`k3`, non-MTP, `--head-dtype int4_g32 --dtype :operand=bf16 --kv-dtype fp8`):** **`122.0 tok/s`** code (`124.2` peak), **`121.2 tok/s`** prose (`122.8` peak), **`3,583 / 3,269 / 3,489 / 3,833 tok/s`** cold prefill (2K/4K/16K/32K), **`98.3 tok/s`** decode at 32K in **`18.38 GiB`** VRAM (`32K/1s`). At `16K/4s` (`18.89 GiB` VRAM): **`164.2 tok/s`** `C=4` aggregate.
- **Native `--mtp 2` on `k3` (`16K × 4` slots, `21.91 GiB` VRAM):** **`177.1 tok/s`** code (`189.2` peak), **`170.4 tok/s`** prose (`178.4` peak), **`204.7 tok/s`** `C=4` aggregate, **`3,551 / 3,276 tok/s`** (2K/16K) prefill.
- **High-headroom `--manifest k2` + `--mtp 2` (`32K/1s`, `17.56 GiB` VRAM):** **`162.5 tok/s`** code (`203.7` peak), **`166.3 tok/s`** prose, **`3,630 / 3,395 / 3,719 tok/s`** (2K/16K/32K) prefill, **`110.2 tok/s`** decode at 32K, leaving ~`6.4 GiB` VRAM free for longer contexts or more slots.
- **Verification:** `349/349` `SHA256SUMS` verified, `40/40` layers `xxh64` verified, greedy parity PASS across `k3` and `k2`. Marked `experimental` pending full `bench.py` (`structured`, 128K needle) and paired BF16 KL evaluations.

| Config | Manifest | Live VRAM | Code C=1 (med / peak) | Prose C=1 (med / peak) | Prefill 2K / 32K (tok/s) | C=4 agg (tok/s) |
|---|---|---:|---:|---:|---:|---:|
| `k3-i4head-fp8` (default) | `k3` | 18.38–18.89 GiB | **122.0** / 124.2 | 121.2 / 122.8 | 3,583 / 3,833 | 164.2 |
| `k3-i4head-mtp2-16k-s4` (`--mtp 2`) | `k3` | 21.91 GiB | **177.1** / 189.2 | 170.4 / 178.4 | 3,551 / 3,276 (16K) | **204.7** |
| `k2-i4head-mtp2-32k` (`--mtp 2`) | `k2` | 17.56 GiB | **162.5** / 203.7 | 166.3 / 168.2 | 3,630 / 3,719 | – |

## Quickstart

1. Install **Tessera** `v0.5.7` or later:

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Fetch this recipe and start the server (`tesserax` downloads only the `k3` expert shards, shared `dense/`, and `ple/`, ~61.5 GB on disk):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-rtx3090 && cd qwen4-35b-a3b-exlr8-tessera-1x-rtx3090
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

Or let Tessera select the 24 GB CUDA `k3` tier automatically from `kindlingai/recipes`:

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

To download only `k3` manually and launch directly:

```bash
hf download kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4 \
  --revision 4b74d8ce51c3168106a560391d55216cc87d6e2f \
  --exclude "experts/*.k2.safetensors" \
  --exclude "experts/*.k4.safetensors" \
  --local-dir ./Qwen4-35B-A3B-exlr8-k2-k3-k4

tesserax --model ./Qwen4-35B-A3B-exlr8-k2-k3-k4 serve \
  --host 0.0.0.0 --port 8100 \
  --served-model-name qwen4-35b-a3b \
  --manifest k3 \
  --head-dtype int4_g32 \
  --dtype :operand=bf16 \
  --kv-dtype fp8 \
  --max-model-len 32768 \
  --kv-cache-tokens 65536 \
  --slots 4 \
  --max-batch-rows 1024 \
  --reuse-prefix
```

## What you need

- **1× 24 GB NVIDIA RTX GPU** (RTX 3090, RTX 3090 Ti, or RTX 4090; Ampere `sm_86` or Ada `sm_89`)
- **64 GB+ host RAM** recommended (or fast PCIe 4.0 NVMe) so the 40.96 GB (`38.15 GiB`) host-resident PLE table stays cached in OS RAM
- **~65 GB** free local NVMe for `k3` + `dense/` + `ple/` (`85.67 GB` for all three widths)
- **Tessera** `v0.5.7` or later (`21fe40bd+`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k3` | Selects 3 bpw `mul1` routed experts (`12.08 GB`); switch to `--manifest k2` (`8.06 GB`) for extra KV headroom |
| `--head-dtype` | `int4_g32` | Group-32 INT4 `lm_head` (`0.29 GB` vs `1.02 GB` BF16), faster and smaller than `mxfp8` on `sm_86` |
| `--dtype` | `:operand=bf16` | BF16 Tensor Core activations (`[lower] compute = "bf16"` in `recipe.toml`) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`~10 KB/tok`, ~`0.64 GB` for 64K tokens) |
| `--max-model-len` | `32768` | 32K context per request |
| `--kv-cache-tokens` | `65536` | 64K pooled FP8 KV across 4 slots (`19.53 GB` / `18.19 GiB` `tesserax size`) |
| `--slots` | `4` | Up to 4 concurrent continuous-batched streams |
| `--max-batch-rows` | `1024` | Prefill chunk size |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers |

## Ampere and Ada flag notes

- **Do not pass `--weight-dtype mxfp8` on Ampere (`sm_86`) or Ada (`sm_89`).** Native MXFP8 Tensor Cores require Blackwell (`sm_120+`). Keeping dense weights in BF16 is faster on RTX 3090 and RTX 4090.
- **Do not pass `--dtype :store=bf16` on Tessera `v0.5.7` with `< sm_120` GPUs.** On `v0.5.7`, `ptr_cast_bf16` requires `sm_120+` and crashes at startup on Ampere/Ada. Once [kindlingai/tessera#1927](https://github.com/kindlingai/tessera/pull/1927) lands in a release, adding `--dtype :store=bf16` lifts `k3 + --mtp 2` to `197.9 med / 199.8 peak` tok/s code on RTX 3090.
- **Enabling native MTP-2 (`177.1` code / `204.7` `C=4`):** Run with `--mtp 2 --spec-adaptive --max-model-len 16384 --kv-cache-tokens 65536 --slots 4` (omit `--reuse-prefix`, which is inactive under `--mtp`), or use `--manifest k2 --mtp 2 --spec-adaptive` for `32K+` context in `17.56 GiB` VRAM.

## Other sizes

- **16 GB RTX GPU (`k2`):** [1× RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md) (`14.78 GB` / `13.76 GiB` VRAM)
- **32 GB RTX GPU (`k4`):** [1× RTX 5090 (32 GB) EXLR8 `k4`](../../../rtx-5090/1x/exlr8-tessera/README.md) (`27.12 GB` / `25.26 GiB`, 512K FP8 KV, MXFP8 dense)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`2M` FP8 KV, 8 slots, `58.5–85.5 tok/s`)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32–48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64–128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-rtx3090` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.5.7` (`21fe40bd09cf79329e29df5806e8db995bb02608`, includes PR [#1892](https://github.com/kindlingai/tessera/pull/1892) native Qwen4 EXLR8 MTP; benchmarks measured on `main` `11a3d18a`)
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`4b74d8ce51c3168106a560391d55216cc87d6e2f`, `set_id` `b0442db094a699806c60dd3f31a8be8df890b3689b0db8b105d330b3cfdcbd4d`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
