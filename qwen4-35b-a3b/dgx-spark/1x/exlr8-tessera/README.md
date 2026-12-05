# Qwen4-35B-A3B EXLR8 k4 on 1× DGX Spark (GB10)

![Recipe Card](docs/card.png)

Native single-Spark CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 40.96 GB host-resident PLE n-gram table, BF16 vision tower, native MTP drafter, and native 1M context) in calibrated **EXLR8 `k4`** (`mul1` codebook) on **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** with [Tessera](https://github.com/kindlingai/tessera). The `k4` tier needs `44.91 GiB` for weights and a `2M` (`2× 1M`) pooled FP8 KV cache across 8 slots, leaving roughly `72 GiB` of unified RAM free for Linux and keeping the entire `38.15 GiB` PLE table hot in page cache.

## Results

Measured `2026-12-05` on 1× NVIDIA DGX Spark (GB10, 128 GB unified / 123 GiB usable, `sm_121a`, local NVMe, clocks untouched) with `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` (`--manifest k4`, this folder's `recipe.toml`: INT4 head, 1M context, `2M` FP8 KV, 8 slots, prefix reuse) on Tessera `main` `272e700c`, using [`kindlingai/gr8` `bench/bench.py`](https://github.com/kindlingai/gr8/tree/main/bench) `--stages info,decode,concurrency,prefill,correct --effort off --prefill-sizes 8192,32768,131072`:

- **Default (`k4`, non-MTP):** **`68.4 tok/s`** code, **`68.4 tok/s`** prose, `68.6 tok/s` structured, `68.4 tok/s` counting; **`102.3 / 145.6 / 224.0 tok/s`** at `C=2 / 4 / 8`; cold prefill **`3,078 / 3,408 / 3,447 tok/s`** at 8K / 32K / 128K (cached TTFT `0.09–0.22 s`); decode right after a 128K prefill `57.2 tok/s`.
- **`--mtp 2`:** **`105.0 tok/s`** code, `84.8 tok/s` prose, `104.9` structured; **`149.2 / 184.6 / 235.9 tok/s`** at `C=2 / 4 / 8`; cold prefill `2,980 / 3,351 / 3,280 tok/s` (8K / 32K / 128K).
- **`--mtp 1`:** `97.6 tok/s` code, **`85.5 tok/s`** prose; `132.5 / 188.4 / 239.0 tok/s` at `C=2 / 4 / 8` (the best `C=4` and `C=8` aggregate of the three); cold prefill `3,074 / 3,302 / 3,261 tok/s`.
- **Change vs `b00c7b9e` (`2026-12-04`, same bench and box):** non-MTP cold prefill `+19% / +26% / +20%` at 8K / 32K / 128K (mostly [#1992](https://github.com/kindlingai/tessera/pull/1992), the `--reuse-prefix` landmark snapshot copy); non-MTP `C=1` decode `-1.7%` (`68.4` vs `69.6` code) from the fixed-order decode MoE sum ([#2013](https://github.com/kindlingai/tessera/pull/2013), deterministic decode). `--reuse-prefix` now also works under `--mtp` ([#1991](https://github.com/kindlingai/tessera/pull/1991)): cached TTFT `0.08–0.21 s` with MTP, where `b00c7b9e` prefilled again.
- **bench.py checks (reported as measured):** all three configs end in `RESULT: FAIL` on `decode counting` (run 5: wrong count). At T=0 the prefill MoE sums are not repeatable ([kindlingai/tessera#2014](https://github.com/kindlingai/tessera/issues/2014)), so `decode counting` and `suspect characters` fail at random on every build. The default config also missed the 128K needle (seed `426775212`, answered `…-7421` for `…-7307`); the `--mtp 2` and `--mtp 1` runs found it. On this quant the 128K needle misses for most seeds on older builds too (`b00c7b9e`, seed `281347965`: missed with BF16, MXFP8 and INT4 head). Count-200 3/3, prompt cache 472/473 (MTP 446/447) and `0` suspect replies in all three.
- **Memory (`tesserax size`, INT4 head, 1M ctx / 2M FP8 KV / 8 slots):** **`48.22 GB` (`44.91 GiB`)** without MTP (`20.51 GB` weights, `26.12 GB` KV, `0.57 GB` scratch, `1.02 GB` load copy) and **`53.46 GB` (`49.79 GiB`)** with `--mtp 2` or `--mtp 1`, leaving `67–72 GiB` free so the `40.96 GB` (`38.15 GiB`) PLE table stays resident in page cache.
- **Quality & verification:** Paired full-vocab BF16 KL (`64` rows, `102,291` pos, see the [model card](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4)): `k4` default **`mw-KL 0.0378`** (`95.51%` top-1, PPL `+0.10%`); `k4` + FP8 KV + MXFP8 dense (BF16 head) `mw-KL 0.0603` (PPL `+0.60%`); full Spark Blackwell stack (`+ INT4 head`) **`mw-KL 0.0643`** (`93.96%` top-1, PPL `+2.01%`). `350/350` `SHA256SUMS` and `40/40` layers `xxh64` verified; greedy parity (`17*23=391`), tool calling, vision and `--reuse-prefix` verified.

| Config | Engine build | Code (tok/s) | Prose (tok/s) | Prefill 8K / 32K / 128K (tok/s) | C=4 / C=8 agg (tok/s) | `tesserax size` (2M KV) |
|---|---|---:|---:|---:|---:|---:|
| `k4-mxfp8-2m-fp8` (default) | `main` (`272e700c`) | 68.4 | 68.4 | **3,078 / 3,408 / 3,447** | 145.6 / 224.0 | 48.22 GB (44.91 GiB) |
| `k4-mxfp8-mtp2-2m-fp8` (`--mtp 2`) | `main` (`272e700c`) | **105.0** | 84.8 | 2,980 / 3,351 / 3,280 | 184.6 / 235.9 | 53.46 GB (49.79 GiB) |
| `k4-mxfp8-mtp1-2m-fp8` (`--mtp 1`) | `main` (`272e700c`) | 97.6 | **85.5** | 3,074 / 3,302 / 3,261 | **188.4 / 239.0** | 53.46 GB (49.79 GiB) |

## Quickstart

1. Install **Tessera** `v0.5.12` or later (the numbers above are from `main` `272e700c`, which adds [#2013](https://github.com/kindlingai/tessera/pull/2013) on top of `v0.5.12`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Fetch this recipe and start the server (`tesserax` downloads only the `k4` expert shards, shared BF16 `dense/`, and `ple/`, ~65.5 GB total):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-spark && cd qwen4-35b-a3b-exlr8-tessera-1x-spark
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

You can also let Tessera pick the matching VRAM/RAM tier directly from `kindlingai/recipes`:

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

To download weights manually (`k4` only, skipping `k2` and `k3`) and run `tesserax serve` directly:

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
  --weight-dtype mxfp8 \
  --head-dtype int4_g32 \
  --dtype :operand=bf16 \
  --kv-dtype fp8 \
  --max-model-len 1048576 \
  --kv-cache-tokens 2097152 \
  --slots 8 \
  --max-batch-rows 1024 \
  --reuse-prefix
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified memory, `sm_121a`)**
- **~70 GB** free local NVMe for `k4` + `dense/` + `ple/` (`85.67 GB` if downloading all three `k2`/`k3`/`k4` widths)
- **Tessera** `v0.5.12` or later (measured on `main` `272e700c`; older builds work from `v0.5.7` at lower speed)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4 bpw `mul1` routed experts (`16.11 GB`) with BF16 dense, shared expert, vision, and MTP |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell (`sm_120+` / `sm_121a`) |
| `--head-dtype` | `int4_g32` | Group-32 INT4 `lm_head` (`0.29 GB` vs `1.02 GB` BF16) for faster decode logits |
| `--dtype` | `:operand=bf16` | BF16 Tensor Core activations (`[lower] compute = "bf16"` in `recipe.toml`) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`~10 KB/tok`, ~`12 GiB` per 1M tokens) |
| `--max-model-len` | `1048576` | Full native 1M context window |
| `--kv-cache-tokens` | `2097152` | `2× 1M` pooled FP8 KV capacity leaving ~`72 GiB` unified RAM for OS and warm PLE cache |
| `--slots` | `8` | Up to 8 concurrent continuous-batched requests |
| `--max-batch-rows` | `1024` | Prefill chunk size tuned for GB10 throughput |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (also under `--mtp` since `v0.5.10`) |

## Optional MTP speculative decoding

Pass a fixed `--mtp 2` for the fastest single-stream code (`105.0 tok/s`) and `C=2` (`149.2 tok/s`), or `--mtp 1` for prose and higher concurrency (`85.5 tok/s` prose, `188.4 / 239.0 tok/s` at `C=4 / 8`). `--reuse-prefix` stays active under `--mtp`, so multi-turn prompts reuse their cached prefix:

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100 --mtp 2
```

Use a fixed depth rather than `--mtp auto`: on `272e700c`, `--mtp auto` measured `84.1` code / `64.2` prose tok/s and `106.2 / 131.0 / 160.9 tok/s` at `C=2 / 4 / 8`, 20–30% below fixed `--mtp 2` and below non-MTP at `C=8` ([kindlingai/tessera#2084](https://github.com/kindlingai/tessera/issues/2084)).

`--spec-adaptive` does not help this recipe: on `b00c7b9e`, `--mtp 2 --spec-adaptive` measured `109.4` code / `85.4` prose tok/s at `C=1` (same as fixed `--mtp 2`, `107.8–109.9` / `82.9–86.0` over two runs) but `143.2 / 178.2 / 226.8 tok/s` at `C=2 / 4 / 8` versus `150.9–164.8 / 194.6–199.6 / 237.0–239.1` fixed; on `main` `f4fa41c1`, `--mtp 3 --spec-adaptive` was also below fixed `--mtp 3` at `C=4 / 8` (`180.4 / 228.4` vs `185.0 / 245.7`).

## Other sizes

- **16 GB RTX GPU (`k2`):** [1× RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md) (`15.91 GB` / `14.82 GiB`, 128K FP8 KV)
- **24 GB RTX GPU (`k3` / `bit250` / `k2`):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md) (`256K` FP8 KV, `126.3 tok/s` / `202.9 tok/s` `C=4`, `199.6 tok/s` with `bit250` + `--mtp 2`)
- **32 GB RTX GPU (`k4`):** [1× RTX 5090 (32 GB) EXLR8 `k4`](../../../rtx-5090/1x/exlr8-tessera/README.md) (`27.12 GB` / `25.26 GiB`, 512K FP8 KV)
- **Unquantized BF16 on DGX Spark:** [1× DGX Spark BF16 Tessera recipe](../bf16-tessera/README.md)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32–48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64–128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-spark` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`272e700ca82a5db91ce78251358b89af29447efa`, includes PRs [#1892](https://github.com/kindlingai/tessera/pull/1892) native Qwen4 EXLR8 MTP, [#1908](https://github.com/kindlingai/tessera/pull/1908) incremental QSA block-key cache, [#1932](https://github.com/kindlingai/tessera/pull/1932) `k4_mul1` decode, [#1991](https://github.com/kindlingai/tessera/pull/1991) prefix reuse under MTP, [#1992](https://github.com/kindlingai/tessera/pull/1992) landmark snapshot copy and [#2013](https://github.com/kindlingai/tessera/pull/2013) fixed-order decode MoE sum)
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`d2044afcbeef86845bff3f71db37b92fb93feeb2`, `set_id` `b0442db094a699806c60dd3f31a8be8df890b3689b0db8b105d330b3cfdcbd4d`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
