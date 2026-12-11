# Qwen4-35B-A3B EXLR8 k4 on 1× Mac Studio (Apple Silicon)

![Recipe Card](docs/card.png)

Native Apple Silicon Metal 4 inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, auto host-RAM PLE n-gram table: 40.96 GB BF16 on >=96 GB Macs or 10.56 GB `nf4_row` on 64 GB Macs, BF16 vision tower, native MTP drafter, and native 1M context) in calibrated **EXLR8 `k4`** (4 bpw) sized for **64 GB–256 GB Apple Silicon Macs** (Mac Studio, MacBook Pro 64/96/128/256 GB) with [Tessera](https://github.com/kindlingai/tessera). The 4 bpw `k4` tier uses `49.83 GB` (`46.41 GiB`) for weights, vision, and a `1M` BF16 KV cache (`1M` max context, `8` slots, prefix reuse), auto-selecting Small `10.56 GB` `nf4_row` PLE on 64 GB Macs to keep the PLE table small next to the working set and Full `40.96 GB` BF16 PLE on 96-256 GB Macs (`min_host_gib = 88.0`).

## Results

Measured `2026-12-06` on **1× Mac Studio (Apple M5 Ultra, `applegpu_g17d`, 80-core GPU, Metal 4 `tensor_ops`, 256 GB unified / 240 GB working set, 1,228 GB/s, macOS 27.2)** with Tessera (`main` `02d8bcd5`) on the historical `2026-12-04` `k4` snapshot of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` (updated `2026-12-08` to auto-select Full `@161790ba` on `>=96 GB` Macs and Small `nf4_row` `@1466d791` on 64 GB Macs; requires `tesserax >=0.6.6`):

| Mode | Cold boot | Decode C=1 (code / prose / struct / count) | Concurrency (C=1 / C=2 / C=4 / C=8) | Cold prefill (8K / 32K / 128K) | Cached TTFT (8K / 32K / 128K) | Metal `size` |
|---|---:|---|---|---|---|---:|
| **Default (`1M` BF16 KV)** | `10.0 s` | `102.2 / 100.9 / 102.3 / 101.3 tok/s` | `101.1 / 175.6 / 284.3 / 390.9 tok/s` | `3,688 / 3,842 / 3,675 tok/s` | `0.09 / 0.15 / 0.21 s` | `49.83 GB` |
| **`--profile mtp` (MTP-3, `1M` BF16 KV)** | `38.6 s` | `158.1 / 132.7 / 172.7 / 171.6 tok/s` | `140.3 / 217.9 / 258.8 / 223.5 tok/s` | `3,441 / 3,564 / 3,397 tok/s` | `0.09 / 0.15 / 0.21 s` | `55.01 GB` |

- **Post-prefill decode:** `75.9 tok/s` @ 8K, `70.7 tok/s` @ 32K, `60.4 tok/s` @ 128K (`96.0 / 86.0 / 67.0 tok/s` with MTP-3).
- **Correctness & verification (`bench.py` + E2E):** 128K needle-in-a-haystack (`131,407` / `131,136` tokens) **PASS**, count-to-200 **PASS (3/3)**, stateful prefix reuse **PASS (473/474 & 442/443 cached; 131,033/131,097 @ 128K)**, Vision E2E **PASS**, `sampling-sweep.py --preset qwen4` **PASS** at the previous defaults (`t=0.8, top_p=0.95, top_k=20, min_p=0.1`, 0.0% loops, 100.0% JSON validity; current defaults `T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05`), 0 suspect replies.
- **Quantization quality:** Paired full-vocab BF16 KL (`k4` default): `mw-KL 0.0378` (`95.51%` top-1, WikiText-2 KL `0.0430`, PPL `7.181`, `+0.10%`).
- **RealMark RIPAL (`kindlingai/realmark` `957f600d`, `C=1, 2, 4 --probe`, `tesserax v0.6.6` `ea686aa6`, Full PLE auto-selected, server-default temperature, `enable_thinking: false`):** **`2,281.4` Grade `B-`** (`16/16` completed on all 3 lanes, `0` API errors, `96.35%` prefix cache hit rate across 200 completions, `3,949 t/s` `C=1` prefill floor): `C=1` **`1,771.8`** (`74.9 t/s` decode, `2,290 t/s` prefill, `100K` ctx, `72.5% C-`), `C=2` **`2,276.6`** (`130.2 t/s` agg, `3,552 t/s` prefill, `174K` ctx, `83.4% B`), `C=4` **`2,943.6`** (`214.5 t/s` agg, `4,389 t/s` prefill, `322K` ctx, `92.7% A-`).

## Quickstart

1. Install **Tessera** (`tesserax-darwin-arm64`, `>=v0.6.6` required for `min_host_gib` auto-selection, Small `nf4_row` PLE `@1466d791`, and single-file v4 `.safetensors` manifests):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Fetch this recipe and start the server (`tesserax` automatically selects Full `40.96 GB` BF16 PLE on `>=96 GB` Macs [`~65.5 GB` SSD] or Small `10.56 GB` `nf4_row` PLE on 64 GB Macs [`~35.1 GB` SSD]):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-mac-studio && cd qwen4-35b-a3b-exlr8-tessera-1x-mac-studio
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

For maximum single-stream decode speed (`133–173 tok/s`), use the built-in `--profile mtp` profile (on 64 GB Macs add `--kv-dtype fp8`):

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
- **~40 GB** free internal Apple NVMe SSD on 64 GB Macs (`~35.1 GB` for `k4` + `dense/` + `10.56 GB` Small `nf4_row` `ple/`), or **~70 GB** free on `>=96 GB` Macs (`65.5 GB` for `k4` + `dense/` + `40.96 GB` Full BF16 `ple/`)
- **Tessera** (`tesserax-darwin-arm64`, `>=0.6.6` with `min_host_gib` auto-selection, Small `nf4_row` PLE, Metal 4 `tensor_mm_metal`, fused HyperConn/RMSNorm+gate/MoE router kernels, and native multi-row `lanes_metal`)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `[lower] compute` | `bf16` | Activates zero-SMEM Metal 4 `matmul2d` (`tensor_mm_metal`) and `simdgroup_bfloat8x8` prefill |
| `[lower] barred` | `["lanes_bf16"]` | Keeps dense BF16 decode on native `lanes_metal_bf16` (wide single-row GEMV + 2-col/SIMD multi-row GEMV for `M=2,3,4`) |
| `[lower] shape` | `lanes_metal:wide_single=1, wide_simds=4 (rows=1)` | Saturates 80 M5 Ultra GPU cores on single-row dense BF16 projections |
| `[lower] shape` | `picked_trellis_metal:group_min_rows=128`, `dec_splits=8 (rows=1)` / `2 (rows=2..16)` | Chip-scoped M5 Ultra (`applegpu_g17d`) tuning: skips 256-expert histogram grouping at low batch (`m<=16`), boosting C=1 (`102.3 tok/s`), MTP-3 (`172.7 tok/s`), and C=4/C=8 (`284.3 / 390.9 tok/s`) |
| `[lower] shape` | `metal_replay:first_chunk=16/next_chunk=128` | Trims Metal command-buffer submission stalls on M5 Ultra |
| `--manifest` | `k4` | Selects calibrated 4 bpw EXLR8 `k4` routed experts (`16.11 GB`) |
| `--head-dtype` | `q4_0` | Group-32 Q4_0 unembed head (`0.29 GB` vs `1.02 GB` BF16) |
| `--kv-dtype` | `bf16` | Native Metal BF16 paged KV cache (`3,675–3,842 tok/s` prefill, `49.83 GB` total) |
| `--max-model-len` / `--kv-cache-tokens` | `1048576` / `1048576` | Full native 1M context window (`8` concurrent slots) |
| `--max-batch-rows` / `--no-host-embed` | `2048` / enabled | Metal 4 prefill chunk size + GPU-resident embeddings eliminating per-step host copy |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes (`0.09–0.21 s` warm TTFT up to 128K) |
| `--sampling-defaults` | `model` | Applies `[config."generation_config.json"]` (`T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05`) when requests omit sampling params |

> **Multi-turn & anti-spiral client tip:** Qwen4's upstream chat template defaults to `preserve_thinking=true` (retaining every prior turn's `<think>` block in context), and Tessera does not yet expose `preserve_thinking` or `presence_penalty` as recipe defaults. For long multi-turn sessions, pass `"chat_template_kwargs": {"preserve_thinking": false}` to avoid multi-turn `<think>` prompt bloat. For `presence_penalty`, upstream Qwen4 recommends `0.0` in thinking mode and `1.5` in non-thinking mode; if you hit endless repetition or overthinking spirals, raise `"presence_penalty"` (in `0–2`) per request, noting upstream's caveat that higher values can occasionally cause language mixing or a slight quality drop.

## Built-in `--profile mtp`

Pass `--profile mtp` to enable native adaptive MTP-3 with Full `40.96 GB` BF16 PLE (`--mtp 3 --spec-adaptive`, `1M` BF16 KV, `8` slots, `55.01 GB` Metal working set, prefix reuse active), or `--profile mtp-small` to pair MTP-3 with Small `10.56 GB` `nf4_row` PLE (`@1466d791`). Single-stream decode rises to `158.1` code / `132.7` prose / `172.7` structured / `171.6` counting tok/s with `217.9 / 258.8 tok/s` at C=2/C=4, `3,397–3,564 tok/s` prefill, and `67.0 tok/s` post-128K decode. On 64 GB Macs with default wired memory limits, add `--kv-dtype fp8` (`~44 GB`).

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores a large Layer-1 Per-Layer Embedding (PLE) n-gram table in host RAM / SSD (outside GPU VRAM). Two pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` trade host RAM and disk footprint against a small KL delta with `0 B` GPU VRAM change:

| Variant | Pinned revision | PLE table size (disk & host RAM) | Delta vs Full | GPU VRAM delta | Paired weights-bundle KL vs BF16 (`k4`) | Min `tesserax` |
|---|---|---:|---:|---:|---|---|
| **Full PLE (BF16)** | `@161790ba` (`main`) | `40.96 GB` (`38.15 GiB`) | baseline | `0 B` | WikiText `0.03335`, H2H `0.06138`, Final `0.10810` | `>=0.6.4` |
| **Small PLE (`nf4_row`)** | `@1466d791` (`small`) | `10.56 GB` (`9.83 GiB`) | **`-30.40 GB` (`-74.2%`)** | **`0 B`** | WikiText `0.03688` (`+0.00353`), H2H `0.06840` (`+0.00702`), Final `0.11736` (`+0.00926`) | `>=0.6.6` |

(Across `k4` and `k4.5` manifests, Small `nf4_row` PLE adds `+0.00353` to `+0.00407` WikiText KL, `+0.00702` to `+0.00902` H2H KL, and `+0.00926` to `+0.01350` held-out Final KL vs Full BF16 PLE.)

This recipe auto-selects by unified memory (`min_host_gib = 88.0` in `recipe.toml`): Macs with `>=96 GB` unified memory automatically pick **`--profile full`** (`@161790ba`, `40.96 GB` BF16 PLE), while 64 GB Macs automatically fall back to **`--profile small`** (`@1466d791`, `10.56 GB` `nf4_row` PLE) so the Metal working set (`49.83 GB`) plus a smaller PLE table share unified memory. Override explicitly with `--profile full`, `--profile small`, `--profile mtp`, or `--profile mtp-small`. The Small option was not benchmarked on this hardware; the results above are Full PLE runs.

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× Mac Studio (Apple M5 Ultra)](docs/realmark.png)

Measured 2026-12-09 on the locked default recipe (`tesserax v0.6.6` `ea686aa6`, EXLR8 `k4` routed experts, `q4_0` head, auto-selected Full BF16 PLE `@161790ba`, `1M` BF16 KV, `8` slots, `reuse_prefix = true`, Apple M5 Ultra 256 GB) with `kindlingai/realmark` (`957f600d`, `--lanes 1 2 4 --probe`, server-default temperature, `enable_thinking: false`): **RIPAL `2,281.4` Grade `B-`** (`48/48` tasks completed across `C=1`, `C=2`, and `C=4`, `0` API errors, `96.35%` prefix cache hits [`15,335,637/15,916,286` prompt tokens across 200 completions], `3,949 t/s` `C=1` prefill floor, `0.08 s` idle TTFT, `37.9 GiB` peak Metal memory / `53.0 GiB` peak RSS).

## Other sizes

- **128–256 GB Mac Studio (Official BF16):** [1× Mac Studio Official BF16](../bf16-tessera/README.md) (`98.07 GB`, 1M BF16 KV, 8 slots, `88.4–89.1 tok/s` non-MTP / `301.4 tok/s` @ C=8 / `137.1–148.7 tok/s` MTP-3)
- **24 GB Apple Silicon (`k2`):** [1× Mac mini (M4) EXLR8 `k2`](../../../mac-mini-m4/1x/exlr8-tessera/README.md) (`17.13 GB`, 128K FP8 KV, 2 slots)
- **32–48 GB Apple Silicon (`k3`):** [1× Mac mini (M4 Pro) EXLR8 `k3`](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md) (`22.80 GB`, 256K FP8 KV, optional `--mtp 2`)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`2M` FP8 KV, 8 slots)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-mac-studio` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.6` (`tesserax-darwin-arm64`, required for `min_host_gib` auto-selection and Small `nf4_row` PLE `@1466d791`; speed measurements above from `main` `02d8bcd5`, including Metal 4 & M5 Ultra PRs `#2255`, `#2257`, `#2261`, `#2265`, `#2266`, `#2275`, `#2279`, `#2283`, `#2286`, `#2292`)
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`161790ba2d977a2e954fbef3b63a50f693418761` auto-selected Full BF16 PLE on `>=96 GB` Macs; `1466d79114ed2ba5f14226b1fa79220a3531eaf7` auto-selected Small `nf4_row` PLE on 64 GB Macs; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
