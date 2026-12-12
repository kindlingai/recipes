# Qwen4-35B-A3B Official BF16 on 1× Mac Studio (Apple Silicon)

![Recipe Card](docs/card.png)

Native Apple Silicon Metal 4 inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 40.96 GB host-resident PLE n-gram table, BF16 vision tower, native MTP drafter, and native 1M context) directly from official **BF16** weights (`99.3%` pure BF16 transformer/MoE/vision + load-time MXFP8 unembed head) sized for **128 GB–256 GB Mac Studio** with [Tessera](https://github.com/kindlingai/tessera). Uses `98.07 GB` (`91.34 GiB`) with a `1M` BF16 KV cache, `8` concurrent slots, and stateful prefix reuse.

## Results

Measured `2026-12-06` on **1× Mac Studio (Apple M5 Ultra, `applegpu_g17d`, 80-core GPU, Metal 4 `tensor_ops`, 256 GB unified / 240 GB working set, 1,228 GB/s, macOS 27.2)** with Tessera (`main` `02d8bcd5`) and official `Qwen/Qwen4-35B-A3B` (`c06f0c19`):

| Mode | Cold boot | Decode C=1 (code / prose / struct / count) | Concurrency (C=1 / C=2 / C=4 / C=8) | Cold prefill (8K / 32K / 128K) | Cached TTFT (8K / 32K / 128K) | Metal `size` |
|---|---:|---|---|---|---|---:|
| **Default (`1M` BF16 KV)** | `15.1 s` | `88.6 / 88.4 / 89.1 / 87.6 tok/s` | `85.9 / 140.1 / 212.3 / 301.4 tok/s` | `3,788 / 3,828 / 3,785 tok/s` | `0.09 / 0.11 / 0.17 s` | `98.07 GB` |
| **`--profile mtp` (MTP-3, `1M` BF16 KV)** | `39.7 s` | `137.1 / 114.9 / 147.6 / 148.7 tok/s` | `133.6 / 182.6 / 237.6 / 214.6 tok/s` | `3,583 / 3,580 / 3,555 tok/s` | `0.09 / 0.11 / 0.21 s` | `103.25 GB` |

- **Post-prefill decode:** `69.6 tok/s` @ 8K, `67.8 tok/s` @ 32K, `62.8 tok/s` @ 128K (`90.2 / 91.5 / 61.4 tok/s` with MTP-3).
- **Correctness & verification (`bench.py` + E2E):** 128K needle-in-a-haystack (`131,152` / `131,205` tokens) **PASS**, count-to-200 **PASS (3/3)**, stateful prefix reuse **PASS (442/443 & 445/446 cached; 130,703/130,767 @ 128K)**, Vision E2E **PASS**, model sampling defaults verified at the previous values (`t=0.8, top_p=0.95, top_k=20, min_p=0.1`; current defaults `t=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05`), 0 suspect replies.
- **RealMark RIPAL (`kindlingai/realmark` `957f600d`, `C=1, 2, 4 --probe`, `tesserax v0.6.6` `ea686aa6`, server-default temperature, `enable_thinking: false`):** **`2,112.6` Grade `B`** (`16/16` completed on all 3 lanes, `0` API errors, `96.03%` prefix cache hit rate across 207 completions, `3,933 t/s` `C=1` prefill floor): `C=1` **`1,665.8`** (`66.2 t/s` decode, `2,392 t/s` prefill, `100K` ctx, `75.4% C`), `C=2` **`2,136.7`** (`108.9 t/s` agg, `3,305 t/s` prefill, `174K` ctx, `85.9% B`), `C=4` **`2,649.0`** (`186.2 t/s` agg, `4,398 t/s` prefill, `323K` ctx, `91.5% A-`).

## Quickstart

1. Install **Tessera** (`tesserax-darwin-arm64`, `>=v0.6.4` required for `think_temperature`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Fetch this recipe and start the server (`tesserax` downloads official `Qwen/Qwen4-35B-A3B` BF16 weights, ~106 GB on internal SSD):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-bf16-tessera-1x-mac-studio && cd qwen4-35b-a3b-bf16-tessera-1x-mac-studio
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

For maximum single-stream decode speed (`115–149 tok/s`), use the built-in `--profile mtp` profile:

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

- **1× Apple Silicon Mac Studio with 128 GB, 192 GB, or 256 GB unified memory** (Apple M2/M3/M4/M5 Ultra or 128 GB Max)
- **~110 GB** free space on fast internal Apple NVMe SSD (`106 GB` official BF16 + 40.96 GB PLE safetensors)
- **Tessera** (`tesserax-darwin-arm64`, `main` `02d8bcd5+` with Metal 4 `tensor_mm_metal`, grouped `moe_metal_tx_bf16`, fused HyperConn/RMSNorm+gate/MoE router kernels, and native multi-row `lanes_metal`)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `[lower] compute` | `bf16` | Activates zero-SMEM Metal 4 `matmul2d` for dense (`tensor_mm_metal`) and grouped MoE (`moe_metal_tx_bf16`) prefill (`3,785–3,828 tok/s`) |
| `[lower] barred` | `["lanes_bf16"]` | Keeps dense BF16 decode on native `lanes_metal_bf16` (wide single-row GEMV + 2-col/SIMD multi-row GEMV for `M=2,3,4`) |
| `[lower] shape` | `lanes_metal:wide_single=1, wide_simds=4 (rows=1)`, `metal_replay:first_chunk=16/next_chunk=128` | Chip-scoped M5 Ultra (`applegpu_g17d`) tuning saturating 80 GPU cores on dense BF16 decode (`88.6–89.1 tok/s`) and reducing command-buffer stalls |
| `--head-dtype` | `mxfp8` | Block-32 FP8 unembed head (`0.51 GB` vs `1.02 GB` BF16; ~1.8× faster C=1 decode with lossless 8-bit FP precision) |
| `--kv-dtype` | `bf16` | Native Metal BF16 paged KV cache (`3,785–3,828 tok/s` prefill, zero KV quantization loss) |
| `--max-model-len` / `--kv-cache-tokens` | `1048576` / `1048576` | Full native 1M context window (`8` concurrent slots, `301.4 tok/s` @ C=8) |
| `--max-batch-rows` / `--no-host-embed` | `2048` / enabled | Metal 4 prefill chunk size + GPU-resident embeddings eliminating per-step host copy |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes (`0.09–0.17 s` warm TTFT up to 128K) |
| `--sampling-defaults` | `model` | Applies `[config."generation_config.json"]` (`T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05`) when requests omit sampling params |

> **Multi-turn & anti-spiral client tip:** Qwen4's upstream chat template defaults to `preserve_thinking=true` (retaining every prior turn's `<think>` block in context), and Tessera does not yet expose `preserve_thinking` or `presence_penalty` as recipe defaults. For long multi-turn sessions, pass `"chat_template_kwargs": {"preserve_thinking": false}` to avoid multi-turn `<think>` prompt bloat. For `presence_penalty`, upstream Qwen4 recommends `0.0` in thinking mode and `1.5` in non-thinking mode; if you hit endless repetition or overthinking spirals, raise `"presence_penalty"` (in `0–2`) per request, noting upstream's caveat that higher values can occasionally cause language mixing or a slight quality drop.

## Built-in `--profile mtp`

Pass `--profile mtp` to enable native adaptive MTP-3 (`--mtp 3 --spec-adaptive`, `103.25 GB` Metal working set, `1M` BF16 KV, prefix reuse active). Single-stream decode jumps to `137.1` code / `114.9` prose / `147.6` structured / `148.7` counting tok/s (`182.6 / 237.6 tok/s` at C=2/C=4) while keeping `3,555–3,583 tok/s` prefill, `61.4 tok/s` post-128K decode, and `0.09–0.21 s` warm cached TTFT.

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× Mac Studio (Apple M5 Ultra)](docs/realmark.png)

Measured 2026-12-09 on the locked default recipe (`tesserax v0.6.6` `ea686aa6`, official BF16 with MXFP8 unembed head, `1M` BF16 KV, `8` slots, `reuse_prefix = true`, Apple M5 Ultra 256 GB) with `kindlingai/realmark` (`957f600d`, `--lanes 1 2 4 --probe`, server-default temperature, `enable_thinking: false`): **RIPAL `2,112.6` Grade `B`** (`48/48` tasks completed across `C=1`, `C=2`, and `C=4`, `0` API errors, `96.03%` prefix cache hits [`15,844,450/16,500,325` prompt tokens across 207 completions], `3,933 t/s` `C=1` prefill floor, `0.09 s` idle TTFT, `82.6 GiB` peak Metal memory / `97.5 GiB` peak RSS).

## Other sizes

- **64–256 GB Mac Studio / MacBook Pro (`EXLR8 k4`):** [1× Mac Studio EXLR8 `k4`](../exlr8-tessera/README.md) (`49.83 GB`, 1M BF16 KV, 8 slots, `100.9–102.3 tok/s` non-MTP / `390.9 tok/s` @ C=8 / `158.1–172.7 tok/s` MTP-3)
- **24 GB Apple Silicon (`k2`):** [1× Mac mini (M4) EXLR8 `k2`](../../../mac-mini-m4/1x/exlr8-tessera/README.md) (`17.13 GB`, 128K FP8 KV, 2 slots)
- **32–48 GB Apple Silicon (`k3`):** [1× Mac mini (M4 Pro) EXLR8 `k3`](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md) (`22.80 GB`, 256K FP8 KV, optional `--mtp 2`)
- **128 GB DGX Spark (BF16→MXFP8):** [1× DGX Spark Official BF16](../../../dgx-spark/1x/bf16-tessera/README.md) (`2M` FP8 KV, 8 slots)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-bf16-tessera-1x-mac-studio` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`02d8bcd5`, `tesserax-darwin-arm64`; includes merged Metal 4 & M5 Ultra PRs `#2255`, `#2257`, `#2261`, `#2265`, `#2266`, `#2275`, `#2279`, `#2283`, `#2286`, `#2292`)
- Weights: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
