# Qwen4-35B-A3B EXLR8 k2 on 1× Apple Silicon Mac (16 GB)

![Recipe Card](docs/card.png)

Native Apple Silicon Metal inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 10.56 GB `nf4_row` PLE n-gram table by default via `@1466d791` with optional 40.96 GB BF16 PLE via `--profile full`) in calibrated **EXLR8 `k2`** with **`int4_g32` dense projections**, **`q4_0` unembed head**, **host-streamed `embed_tokens`**, and **`--vision-path off`** (text-only by default), engineered to fit cleanly inside stock **16 GB Apple Silicon Macs** (including **16 GB Mac mini M4** and **16 GB MacBook Pro M2 / M3 / M4**) with [Tessera](https://github.com/kindlingai/tessera) and **Tessera.app**.

## Results

Verified `2026-12-06` on physical **Apple M4 Mac mini** (`applegpu_g16g`, 10-core Metal 4 GPU, 120 GB/s), physical **Apple M2 Max MacBook Pro** (`applegpu_g14s`, 30-core Metal 4 GPU, `msl_bfloat = false`, 400 GB/s), and **Apple M5 Ultra** under strict 16 GB Metal cap (`TESSERA_MEMORY=11453246122`) with `tesserax` (PR #2352 `51524fef` + PR #2353 `243e72eb` / `fb21408f`) on the historical `2026-12-04` `k2` snapshot of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` (updated `2026-12-08` to default to Small `10.56 GB` `nf4_row` PLE at `@1466d791`, requiring `tesserax >=0.6.6`, with Full `40.96 GB` BF16 PLE at `@161790ba` via `--profile full`):

| Apple Silicon Host (`bench.py --effort off`, strict 16 GB cap) | Code C=1 | Prose C=1 | Structured C=1 | C=2 Agg (per-stream) | Cold Prefill 8K / 32K | Cached TTFT 8K / 32K | Decode @8K / @32K |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Apple M4 (10-core, `applegpu_g16g`)** | **32.3 tok/s** | **32.0 tok/s** | **31.9 tok/s** | **40.5** (23.2) tok/s | **202 / 200 tok/s** | `0.51 s / 0.61 s` | `27.4 / 26.5 tok/s` |
| **Apple M2 Max (30-core, `applegpu_g14s`, no BF16)** | **52.2 tok/s** | **51.7 tok/s** | **52.4 tok/s** | **58.8** (33.4) tok/s | **358 / 357 tok/s** | `0.36 s / 0.50 s` | `39.4 / 36.6 tok/s` |
| **Apple M5 Ultra (80-core reference)** | **100.0 tok/s** | **99.1 tok/s** | **100.9 tok/s** | **128.7** (74.6) tok/s | **1,283 / 1,302 tok/s** | `0.13 s / 0.14 s` | `67.9 / 66.8 tok/s` |

- **Memory fit (`tesserax size --boot` on Apple M4 & M2 Max, 16 GB cap):** **`11.06 GB` (`10.31 GiB`)** total (`9.71 GB` weights, `1.00 GB` FP8 KV for `64K` tokens across `2` slots, `0.08 GB` scratch, `0.29 GB` integrated load copy) <= `11.45 GB` (`10.67 GiB`) default 16 GB macOS `MTLDevice.recommendedMaxWorkingSetSize` (**`+0.39 GB`** Metal headroom; **`9.54 GiB`** live `/v1/models` resident, **`9.67 GiB`** `size --boot` peak GPU, **`0` fallback sites** in `/tune/explain` on both M4 and M2 Max).
- **Optional profiles in `recipe.toml`:**
  - `--profile compact`: **`10.60 GB` (`9.87 GiB`)** (`32K` FP8 KV, `1` slot, text-only, **`+0.85 GB`** Metal headroom for heavy multitasking).
  - `--profile vision`: **`11.29 GB` (`10.52 GiB`)** (`16K` FP8 KV, `1` slot, full BF16 ViT vision enabled, **`+0.16 GB`** Metal headroom).
  - `--profile full`: Full `40.96 GB` BF16 PLE (`@161790ba`, NVMe-streamed, `+30.40 GB` SSD vs the `10.56 GB` Small PLE default; same `11.06 GB` Metal need).
- **M2 & M4 compatibility:** No `msl_bfloat` required. Live-verified on both **Apple M4 (`applegpu_g16g`)** and **Apple M2 Max (`applegpu_g14s`, `msl_bfloat = false`)** with `0` fallback sites, plus lowering-verified for base M2 (`applegpu_g14g`).
- **Sampling & quality:** `sampling-sweep.py --preset qwen4` passed at the previous defaults (`T=0.8, top_p=0.95, top_k=20, min_p=0.0`; `0.9354` composite, `91.7%` pass, **`100.0%` JSON validity**, **`0.0%` loop rate**, **`0.0%` think errors**; current defaults use split `T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05`). Base `k2` paired BF16 KL: `mw-KL 0.2394` (`87.89%` top-1, WikiText-2 PPL `7.412`).
- **Cross-chip knob tuning:** Live ABBA sweeps on M4 and M2 Max showed `metal_replay:first_chunk = 128` regressed both M4 (`-1.5%`) and M2 Max (`-5.6%`); the final portable `[lower].shape` (`block_metal:small_n = 8192`, `picked_trellis_metal:dec_split_goal = 256`, `metal_replay:first_chunk = 80`) wins across M4 (`+1.8%` paired vs `22416233`), M2 Max (`+6.8%` paired vs `22416233`), and M5 Ultra.

## Quickstart

1. Install **Tessera** (`tesserax-darwin-arm64`, `v0.6.6+` required for Small `nf4_row` PLE `@1466d791` and single-file v4 `.safetensors` manifests):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Fetch this recipe and start the server (`tesserax` downloads only `k2` experts, shared `dense/`, and Small `10.56 GB` `nf4_row` `ple/`, ~`27.1 GB` on internal SSD):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-mac-16gb && cd qwen4-35b-a3b-exlr8-tessera-1x-mac-16gb
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

Or let Tessera select the matching Apple Silicon RAM tier automatically (16 GB -> `mac-16gb`, 24 GB -> `mac-mini-m4`, 32–48 GB -> `mac-mini-m4-pro`, 64–256 GB -> `mac-studio`):

```bash
tesserax --recipe kindling:qwen4-35b-a3b serve --host 0.0.0.0 --port 8100
```

Optional profiles:

```bash
# Extra headroom for heavy laptop multitasking (10.60 GB, 32K ctx, 1 slot):
tesserax --recipe . --profile compact serve --host 0.0.0.0 --port 8100

# Multimodal vision enabled (11.29 GB, 16K ctx, 1 slot):
tesserax --recipe . --profile vision serve --host 0.0.0.0 --port 8100

# Full 40.96 GB BF16 PLE (@161790ba, NVMe-streamed, +30.40 GB SSD):
tesserax --recipe . --profile full serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion:

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about running a 35B MoE in 16 GB."}],
  "max_tokens": 128
}'
```

To launch manually against an already-downloaded weights directory:

```bash
tesserax --model ./Qwen4-35B-A3B-exlr8-k2-k3-k4 serve \
  --host 0.0.0.0 --port 8100 \
  --served-model-name qwen4-35b-a3b \
  --manifest k2 \
  --weight-dtype int4_g32 \
  --head-dtype q4_0 \
  --kv-dtype fp8 \
  --vision-path off \
  --max-model-len 65536 \
  --kv-cache-tokens 65536 \
  --slots 2 \
  --max-batch-rows 256 \
  --reuse-prefix \
  --sampling-defaults model \
  --shape block_metal:small_n=8192 \
  --shape picked_trellis_metal:dec_split_goal=256 \
  --shape metal_replay:first_chunk=80
```

## What you need

- **1× Apple Silicon Mac with 16 GB unified memory** (Mac mini M4 16 GB, MacBook Pro M2/M3/M4 16 GB, MacBook Air 16 GB, or iMac 16 GB)
- **~30 GB** free space on fast internal Apple NVMe SSD (`~27.1 GB` for `k2` + `dense/` + `10.56 GB` Small `nf4_row` `ple/`; or `~60 GB` free for `--profile full` with `40.96 GB` BF16 `ple/`)
- **Tessera** `v0.6.6+` (`tesserax-darwin-arm64`) or **Tessera.app**

## Settings

| Flag / Setting | Value | Purpose |
|---|---|---|
| `--manifest` | `k2` | 2 bpw `mul1` routed experts (`8.06 GB`) |
| `--weight-dtype` | `int4_g32` | Repacks aligned BF16 dense projections (`3.57 GB` -> `1.00 GB`, saving `2.56 GB`) using 2-lanes-per-block Metal decode |
| `--head-dtype` | `q4_0` | Group-32 Q4_0 unembed head (`0.29 GB` vs `1.02 GB` BF16), also shrinking integrated `load_copy` from `1.02 GB` to `0.29 GB` |
| Host `embed_tokens` | default on | Streams `embed_tokens` (`1.02 GB`) from host/NVMe via `PleStore` (8192-row LRU cache) with zero quality loss |
| `--vision-path` | `off` | Skips loading the `0.91 GB` BF16 ViT tower by default (use `--profile vision` to enable with 16K KV) |
| `--kv-dtype` | `fp8` | Native Metal FP8 paged KV cache (`1.00 GB` for 64K tokens across 2 slots) |
| `--max-model-len` / `--kv-cache-tokens` | `65536` | 64K context window (`32768` in `--profile compact`, `16384` in `--profile vision`) |
| `--slots` / `--max-batch-rows` | `2` / `256` | Up to 2 concurrent streams while keeping Metal scratch at `75 MB` |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across multi-turn conversations (`0.13–0.14 s` TTFT on cached 8K–32K prompts) |
| `[lower].shape` | `block_metal:small_n=8192`, `picked_trellis_metal:dec_split_goal=256`, `metal_replay:first_chunk=80` | M2-hillclimbed portable Metal decode tuning (`+4.5%` ABBA on Apple M2 Max, zero prefill regression) |
| `--sampling-defaults` | `model` | Applies `T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` from `[config."generation_config.json"]` when requests omit sampling params |

> **Multi-turn & anti-spiral client tip:** Qwen4's upstream chat template defaults to `preserve_thinking=true` (retaining every prior turn's `<think>` block in context), and Tessera does not yet expose `preserve_thinking` or `presence_penalty` as recipe defaults. For long multi-turn sessions, pass `"chat_template_kwargs": {"preserve_thinking": false}` to avoid multi-turn `<think>` prompt bloat. For `presence_penalty`, upstream Qwen4 recommends `0.0` in thinking mode and `1.5` in non-thinking mode; if you hit endless repetition or overthinking spirals, raise `"presence_penalty"` (in `0–2`) per request, noting upstream's caveat that higher values can occasionally cause language mixing or a slight quality drop.

## Apple Silicon RAM tiers and how 16 GB fit works

Compared to the 24 GB `mac-mini-m4` recipe (`17.13 GB` Metal working set), four lossless/near-lossless savings cut **`6.06 GB`** off the Metal budget so Qwen4-35B-A3B fits stock 16 GB Macs (`11.45 GB` default Metal working set):

| Optimization | Metal working set saved |
|---|---:|
| `--weight-dtype int4_g32` on aligned dense projections | `-2.56 GB` |
| Host-streamed `embed_tokens` (weights + smaller `load_copy`) | `-1.75 GB` |
| `--vision-path off` (optional `--profile vision` re-enables) | `-0.91 GB` |
| 64K FP8 KV + `max_batch_rows = 256` (vs 128K + 512) | `-0.84 GB` |
| **Total** | **`17.13 GB` -> `11.06 GB` (`-6.06 GB`)** |

| Unified RAM | Metal working set | Auto-selected tier | `tesserax size` need | PLE placement |
|---:|---:|---|---:|---|
| **16 GB** | **~11.45 GB** | **`k2` + `int4_g32`** (`mac-16gb`) | **11.06 GB** (`64K`, 2 slots, text-only) | Streamed on demand from internal NVMe |
| 24 GB | ~19.1 GB | **`k2`** (`mac-mini-m4`) | 17.13 GB (`128K`, 2 slots, Vision) | Streamed on demand from internal NVMe |
| 32 / 36 / 48 GB | ~26.8–38.6 GB | **`k3`** (`mac-mini-m4-pro`) | 22.80 GB (`256K`, 4 slots, Vision) | Partial OS page cache + internal NVMe |
| 64 / 96 / 128+ GB | ~51.5–103.1+ GB | **`k4`** (`mac-studio`) | 41.94 GB (`1.5M`, 4 slots, Vision) | Hot OS page cache (100% RAM-resident on 96 GB+) |

Keep the weights directory on fast internal Apple NVMe SSD rather than an external USB drive so Layer-1 PLE n-gram and `embed_tokens` lookups stay low-latency.

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores a large Layer-1 Per-Layer Embedding (PLE) n-gram table in host RAM / SSD (outside GPU VRAM). Two pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` trade host RAM and disk footprint against a small KL delta with `0 B` GPU VRAM change:

| Variant | Pinned revision | PLE table size (disk & host RAM) | Delta vs Full | GPU VRAM delta | Paired weights-bundle KL vs BF16 (`k4`) | Min `tesserax` |
|---|---|---:|---:|---:|---|---|
| **Full PLE (BF16)** | `@161790ba` (`main`) | `40.96 GB` (`38.15 GiB`) | baseline | `0 B` | WikiText `0.03335`, H2H `0.06138`, Final `0.10810` | `>=0.6.4` |
| **Small PLE (`nf4_row`)** | `@1466d791` (`small`) | `10.56 GB` (`9.83 GiB`) | **`-30.40 GB` (`-74.2%`)** | **`0 B`** | WikiText `0.03688` (`+0.00353`), H2H `0.06840` (`+0.00702`), Final `0.11736` (`+0.00926`) | `>=0.6.6` |

(Across `k4` and `k4.5` manifests, Small `nf4_row` PLE adds `+0.00353` to `+0.00407` WikiText KL, `+0.00702` to `+0.00902` H2H KL, and `+0.00926` to `+0.01350` held-out Final KL vs Full BF16 PLE.)

This 16 GB Mac recipe defaults to **Small PLE (`@1466d791`)** to cut SSD and memory footprint by `30.40 GB` under 16 GB unified memory. The Small default was not benchmarked on this hardware; the results above are Full PLE runs. Pass `--profile full` to use the Full `40.96 GB` BF16 PLE table (`@161790ba`, streamed from internal NVMe with the same `11.06 GB` Metal working-set need).

## Other sizes

- **24 GB Apple Silicon (`k2`, BF16 dense + Vision):** [1× Mac mini (M4) EXLR8 `k2`](../../../mac-mini-m4/1x/exlr8-tessera/README.md) (`17.13 GB`, 128K FP8 KV, Vision)
- **32–48 GB Apple Silicon (`k3`):** [1× Mac mini (M4 Pro) EXLR8 `k3`](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md) (`22.80 GB`, 256K FP8 KV, optional `--mtp 2`)
- **64–128+ GB Apple Silicon (`k4`):** [1× Mac Studio EXLR8 `k4`](../../../mac-studio/1x/exlr8-tessera/README.md) (`41.94 GB`, 1M ctx / 1.5M FP8 KV, optional `--mtp 2`)
- **NVIDIA RTX GPUs (`k2` / `k3` / `k4`):** [16 GB RTX 4080 (`k2`)](../../../rtx-4080/1x/exlr8-tessera/README.md), [24 GB RTX 3090 (`k3`)](../../../rtx-3090/1x/exlr8-tessera/README.md), [32 GB RTX 5090 (`k4`)](../../../rtx-5090/1x/exlr8-tessera/README.md)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`2M` FP8 KV, 8 slots)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-mac-16gb` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.6.6+` (`tesserax-darwin-arm64`, required for Small `nf4_row` PLE `@1466d791` and single-file v4 `.safetensors` manifests; speed measurements above from `fb21408f` / `9654b4ec`)
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`1466d79114ed2ba5f14226b1fa79220a3531eaf7` default Small `nf4_row` PLE; `161790ba2d977a2e954fbef3b63a50f693418761` via `--profile full`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
