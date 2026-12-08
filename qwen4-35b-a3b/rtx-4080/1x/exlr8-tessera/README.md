# Qwen4-35B-A3B EXLR8 k2 on 1× RTX 4080 (16 GB)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, auto host-RAM PLE n-gram table: 40.96 GB BF16 on >=64 GB host RAM or 10.56 GB `nf4_row` on 16-48 GB hosts, and BF16 vision tower) in calibrated **EXLR8 `k2`** (`mul1` codebook) sized for **1× 16 GB NVIDIA RTX GPU** (RTX 4080, RTX 4080 Super, RTX 5080, RTX 5070 Ti, RTX 4060 Ti 16 GB, or RTX 5060 Ti 16 GB) with [Tessera](https://github.com/kindlingai/tessera). The 2 bpw `k2` routed experts, BF16 dense trunk, INT4 `lm_head`, vision tower, and a **`128K` (`131,072`)** FP8 KV cache need `15.91 GB` (`14.82 GiB`) of discrete VRAM while the PLE table stays in host RAM or local NVMe (`min_host_gib = 56.0` auto-selects Full `40.96 GB` BF16 PLE on `>=64 GB` hosts and Small `10.56 GB` `nf4_row` PLE on 16-48 GB hosts).

## Results

Updated `2026-12-08` to auto-select Full `40.96 GB` BF16 PLE (`@161790ba`) on `>=64 GB` host RAM and Small `10.56 GB` `nf4_row` PLE (`@1466d791`) on 16-48 GB hosts (`min_host_gib = 56.0`; requires `tesserax >=0.6.6`; `+0 B` extra GPU VRAM at load), retaining the `2026-12-04` `tesserax v0.5.7` (`21fe40bd`) discrete CUDA sizing baseline:

- **Memory fit (`tesserax v0.5.7 size`, discrete CUDA `load_copy=0`):** **`15.91 GB` (`14.82 GiB`)** total (`14.18 GB` weights, `1.58 GB` FP8 KV at `128K` / `1` slot, `0.15 GB` scratch at `max_batch_rows=512`), ~`15.55 GiB` estimated live VRAM on a dedicated headless 16 GiB GPU (~`0.45 GiB` headroom).
- **Quality & verification (`k2` v4 `@161790ba`):** HF weights-bundle KL vs BF16 (Q8_0 body/embed/head, BF16 decay/PLE; not measured on served `int4_g32`/`fp8` stack): WikiText `0.17418` (`83.80%` top-1), H2H `0.16832` (`85.06%`), held-out Final `0.35148` (`81.93%`). `448/448` `SHA256SUMS`, live CUDA parity against the measured v4 snapshot, and stock Tessera `v0.6.4` load and greedy generation check PASS.
- **Benchmarks:** Marked `experimental` pending live `bench.py` measurements on physical 16 GB RTX hardware (no unmeasured speed numbers are reported here).

## Quickstart

1. Install **Tessera** `v0.6.6` or later (`v0.6.6+` required for `min_host_gib` auto-selection and Small `nf4_row` PLE `@1466d791`):

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Fetch this recipe and start the server (`tesserax` downloads only the `k2` expert shards, shared `dense/`, `ple/`, and the `k2` manifest: `57.81 GB` Full PLE on `>=64 GB` host RAM, or `~27.4 GB` Small PLE on 16-48 GB host RAM):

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
  --revision 161790ba2d977a2e954fbef3b63a50f693418761 \
  --exclude "experts/*.k3.safetensors" \
  --exclude "experts/*.k4.safetensors" \
  --exclude "experts/*.k4p5.safetensors" \
  --local-dir ./Qwen4-35B-A3B-exlr8-k2-k3-k4

tesserax --model ./Qwen4-35B-A3B-exlr8-k2-k3-k4 serve \
  --host 0.0.0.0 --port 8100 \
  --served-model-name qwen4-35b-a3b \
  --manifest k2 \
  --head-dtype int4_g32 \
  --dtype :operand=bf16 \
  --kv-dtype fp8 \
  --max-model-len 131072 \
  --kv-cache-tokens 131072 \
  --slots 1 \
  --max-batch-rows 512 \
  --reuse-prefix
```

## What you need

- **1× 16 GB NVIDIA RTX GPU** (RTX 4080, RTX 4080 Super, RTX 5080, RTX 5070 Ti, RTX 4060 Ti 16 GB, or RTX 5060 Ti 16 GB) with **≥ 15.6 GiB** free VRAM (dedicated headless GPU for `128K`, or lower `--kv-cache-tokens 65536` on shared desktop GPUs)
- **16-48 GB host RAM** (auto-selects Small `10.56 GB` `nf4_row` PLE `@1466d791`) or **64 GB+ host RAM** (auto-selects Full `40.96 GB` BF16 PLE `@161790ba` via `min_host_gib = 56.0`)
- **~28 GB** free local NVMe for Small PLE (`~27.4 GB` via `tesserax --recipe`) or **~58 GB** for Full PLE (`57.81 GB` for `k2` + `dense/` + `ple/` + `k2` manifest; manual `hf download` above pulls all 11 manifests, `60.66 GB`)
- **Tessera** `>=0.6.6` (required for `min_host_gib` auto-selection, Small `nf4_row` PLE, single-file v4 `.safetensors` manifests, and `sampling_defaults = "model"` in `recipe.toml`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k2` | Selects 2 bpw `mul1` routed experts (`8.06 GB`) to fit inside 16 GiB VRAM |
| `--head-dtype` | `int4_g32` | Group-32 INT4 `lm_head` (`0.29 GB` vs `1.02 GB` BF16) |
| `--dtype` | `:operand=bf16` | BF16 Tensor Core activations (`[lower] compute = "bf16"` in `recipe.toml`) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`1.58 GB` at 128K) |
| `--max-model-len` | `131072` | 128K context window |
| `--kv-cache-tokens` | `131072` | 128K FP8 KV pool sized for a dedicated 16 GiB GPU (`14.82 GiB` disc) |
| `--slots` | `1` | Single active request to minimize KV and scratch overhead |
| `--max-batch-rows` | `512` | Halves prefill scratch from `0.30 GB` to `0.15 GB` |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes on stateful DeltaNet layers |

## Architecture safety notes

- **No `--mtp` on 16 GB GPUs:** Loading the native MTP drafter adds `2.68 GB` of weights, which exceeds a 16 GiB card.
- **Desktop VRAM headroom:** If a display compositor occupies `> 0.5 GiB` VRAM on a 16 GiB card, pass `--max-model-len 65536 --kv-cache-tokens 65536` (`14.11 GiB` discrete, ~`14.84 GiB` live).
- **No `--weight-dtype mxfp8` or `--dtype :store=bf16` by default:** Keeps the 16 GB tier safe on Ada (`sm_89`) and Ampere (`sm_86`) GPUs as well as Blackwell (`sm_120`). On 16 GB Blackwell cards (RTX 5080, RTX 5070 Ti, RTX 5060 Ti 16 GB), adding `--weight-dtype mxfp8` saves `1.61 GiB` of VRAM and fits `256K` (`262,144`) in `14.62 GiB` discrete VRAM.

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores a large Layer-1 Per-Layer Embedding (PLE) n-gram table in host RAM / SSD (outside GPU VRAM). Two pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` trade host RAM and disk footprint against a small KL delta with `0 B` GPU VRAM change:

| Variant | Pinned revision | PLE table size (disk & host RAM) | Delta vs Full | GPU VRAM delta | Paired weights-bundle KL vs BF16 (`k4`) | Min `tesserax` |
|---|---|---:|---:|---:|---|---|
| **Full PLE (BF16)** | `@161790ba` (`main`) | `40.96 GB` (`38.15 GiB`) | baseline | `0 B` | WikiText `0.03335`, H2H `0.06138`, Final `0.10810` | `>=0.6.4` |
| **Small PLE (`nf4_row`)** | `@1466d791` (`small`) | `10.56 GB` (`9.83 GiB`) | **`-30.40 GB` (`-74.2%`)** | **`0 B`** | WikiText `0.03688` (`+0.00353`), H2H `0.06840` (`+0.00702`), Final `0.11736` (`+0.00926`) | `>=0.6.6` |

(Across `k4` and `k4.5` manifests, Small `nf4_row` PLE adds `+0.00353` to `+0.00407` WikiText KL, `+0.00702` to `+0.00902` H2H KL, and `+0.00926` to `+0.01350` held-out Final KL vs Full BF16 PLE.)

This recipe auto-selects by host RAM (`min_host_gib = 56.0` in `recipe.toml`): machines with `>=64 GB` host RAM automatically pick **`--profile full`** (`@161790ba`, `40.96 GB` BF16 PLE), while 16-48 GB hosts automatically pick **`--profile small`** (`@1466d791`, `10.56 GB` `nf4_row` PLE) to use less host RAM for the PLE table. Override explicitly with `--profile full` or `--profile small`. The Small default was not benchmarked on this hardware; the results above are Full PLE runs.

## Other sizes

- **24 GB RTX GPU (`k3` / `bit250` / `k2`):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md) (`256K` FP8 KV, 4 slots, `126.3 tok/s` / `202.9 tok/s` `C=4`, `199.6 tok/s` with `bit250` + `--mtp 2`)
- **32 GB RTX GPU (`k4`):** [1× RTX 5090 (32 GB) EXLR8 `k4`](../../../rtx-5090/1x/exlr8-tessera/README.md) (`26.59 GB` / `24.77 GiB`, 256K FP8 KV + MTP-4)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`2M` FP8 KV, 8 slots, `58.5–85.5 tok/s`)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32–48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64–128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-rtx4080` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.6` (required for `min_host_gib` auto-selection, Small `nf4_row` PLE `@1466d791`, single-file v4 `.safetensors` manifests, and `sampling_defaults = "model"`; `tessera.bytes` sized on `v0.5.7` `21fe40bd09cf79329e29df5806e8db995bb02608`)
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`161790ba2d977a2e954fbef3b63a50f693418761` auto-selected Full BF16 PLE on `>=64 GB` host RAM; `1466d79114ed2ba5f14226b1fa79220a3531eaf7` auto-selected Small `nf4_row` PLE on 16-48 GB host RAM; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
