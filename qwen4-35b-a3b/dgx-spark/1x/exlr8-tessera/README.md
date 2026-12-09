# Qwen4-35B-A3B EXLR8 k4 + DFlash2 on 1× DGX Spark (GB10)

![Recipe Card](docs/card.png)

Native single-Spark CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, host-resident PLE n-gram table, BF16 vision tower, and native 1M context) in **EXLR8 `k4`** (`4.00 bpw`, `pmul1x-f16` codebook) with the **DFlash2** block drafter ([kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4)) on **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** with [Tessera](https://github.com/kindlingai/tessera) `>=0.6.7` (**merge gated on the `v0.6.7` release tag** [`kindlingai/tessera#2493`](https://github.com/kindlingai/tessera/pull/2493) and final re-verification on the tagged binary).

The default `k4` + MXFP8 dense + **MXFP8 head** + BF16 compute/activations + DFlash2 (`block 8`, `guided = true`) + `4.19M` (`4× 1M`) pooled FP8 KV (`16` slots, `max_batch_rows = 4096`) configuration sizes at `75.03 GB` (`69.87 GiB`) via `tesserax size`, leaving `49.31 GB` (`45.92 GiB`) reported headroom **before** the `40.96 GB` mmap Full PLE (`~8.35 GB` worst-case if the entire PLE is resident simultaneously; verified `min MemAvailable = 30.15 GiB` during full certification and `15.94 GiB` during a `C=16 × 298K` `3.88M` live KV soak). Two host RAM options are pinned: Full `40.96 GB` BF16 PLE (`@161790ba`, default) and Small `10.56 GB` `nf4_row` PLE (`@1466d791`, `--profile small`, preserved from `v0.6.6` and **not re-verified** at `4.19M` KV / `16` slots); see [Host RAM options](#host-ram-options-full-vs-small-ple).

## Results

Unified single-config verification on `2026-12-09 UTC` (`2026-12-09 00:10–00:40 PST`) on 1× NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121a`, local NVMe) with `kindlingai/tessera` `main` (`47769fc4`, pending `v0.6.7` tag), running the exact `recipe.toml` settings (`@161790ba` local Full PLE copy + local DFlash2 drafter copy; anonymous cold-cache `--recipe` fetch pending `v0.6.7` release). All `kindling.json` decode, prefill, and concurrency numbers come from one single Official SparkDash run for strict apples-to-apples comparison against `v0.6.6`.

- **Official SparkDash `DecodeBench` (`T=0.0`, thinking ON, `400` max_tokens — same harness as `v0.6.6`):** **`237.3 tok/s`** structured (`+9.3%` vs `v0.6.6` `217.0`), **`177.1 tok/s`** `structured_32k` (`+8.4%` vs `v0.6.6` `163.3`), **`97.2 tok/s`** prose (`v0.6.6` `98.7`), **`105.2 tok/s`** JSON, **`114.0 tok/s`** code (single-sample `DecodeBench` variance: a prior identical-config run measured `163.7` code / `119.1` JSON / `101.9` prose / `221.3` structured).
- **Official SparkDash `PrefillBench` (`2K–128K`, `cachedTokens=0` — same harness as `v0.6.6`):** **`7,185`** (`2K`, `+43.5%` vs `v0.6.6`), **`6,264`** (`4K`), **`5,914`** (`8K`, `+27.5%`), **`5,471`** (`16K`), **`5,680`** (`32K`, `+25.5%`), **`5,533`** (`64K`), **`5,152 tok/s`** (`128K`, `+23.6%`).
- **Official SparkDash Structured Concurrency (`C=1..16`, `16` slots — same workload as `v0.6.6`):** **`237.3`** (`C=1`), **`313.2`** (`C=2`), **`503.3`** (`C=4`, `+3.6%` vs `v0.6.6` `486.0`), **`747.2`** (`C=8`), **`890.8 tok/s`** (`C=16`, `16/16` OK).
- **Same-session `tessera-bench` (`6` runs / 95% CI, plus first-hit salted prefill):**
  - Decode `C=1`: **`163.8 tok/s`** code (`151.5–177.9`), **`216.5 tok/s`** structured (`203.3–231.7`), **`228.3 tok/s`** counting (`224.6–231.7`), **`87.8 tok/s`** prose (`86.0–90.4`).
  - Mixed-prompt concurrency `C=1..8`: **`110.0 / 175.7 / 212.7 / 314.2 tok/s`**.
  - First-hit cold salted prefill (no JIT warmup): `8K` **`2,762 tok/s`** (`2.97 s`), `32K` **`4,070 tok/s`** (`8.05 s`), `128K` **`4,816 tok/s`** (`27.20 s`, zero stalls).
- **Quality, KL, Tool Eval, Sampling & Wire Harness:**
  - **SparkDash Tool Eval (`69` scenarios, `T=0.0`):** **`93/100`** (`★★★★★ Excellent`, `129/138` pts, deployability `78`, `61 pass / 7 partial / 1 fail` [`TC-62`]) — beats `v0.6.6`'s `92/100` (`58 pass`).
  - **Paired KL vs `v0.6.6` (`#97`) baseline (`14` seqs / `864` positions):** short mean **`0.0216`** (median `0.0020`, `96.2%` top-1); `32K` mean **`0.0305`** (median `0.0049`, `89.6%` top-1). Retaining `head_dtype = "mxfp8"` and omitting `fast_gqa256_attend:fp8_mma` cut `32K` KL by `43%` compared to `int4_g32` + `fp8_mma` (`0.0537`).
  - **Official `sampling-sweep.py` at BOTH shipped defaults (`min_p=0.05`, `max_tokens=2048`):** `T=1.0` (`think_temperature`) **`1.0000` PASS** (`100.0%` pass, `100%` JSON, `0%` loops, `0%` trunc); `T=0.7` (`temperature`) **`0.9625` PASS** (`95.8%` pass, `100%` JSON, `0%` loops, `0%` think errors); `greedy` **`0.9250` PASS** (`0%` loops).
  - **Official RealMark `C=1, 2, 4` (`--probe`, thinking OFF, server-default `T=0.7`):** **`2,132.5 B+`** (provisional): `C=1` **`1,725.6`** (`68.4 t/s`, `102K` ctx, **`94.1% A`**, `16/16`), `C=2` **`2,224.3`** (`109.9 t/s` agg, `174K` ctx, **`81.7% B-`**, `16/16`), `C=4` **`2,526.5`** (`196.9 t/s` agg, `334K` ctx, **`86.5% B`**, `15/16` — stopped at `449K` total context after `L3/T4` hit `max_tokens=2048` twice on a `T=0.7` loop; `0` API errors).
  - **Needle recall, Prefix reuse, Vision & `recipe-harness-tests`:** `48K` (`48,051` tok, `9.13 s`, `ALPHA-7391-ZETA`) & `192K` (`192,054` tok, `36.05 s`, `OMEGA-4829-NOVA`) Needle **PASS**; prefix reuse **`99.3%`** cached (`9,026` tok: `2.64 s -> 0.36 s`); `64×64` Vision **PASS** (`red`); zero-telemetry `recipe-harness-tests` (`raw:all`) **`18/18` tasks completed** (`16/18` clean protocol; `openai_chat` `6/6` clean; `2` `unclosed_reasoning` flags on `long_context_tool` for `openai_responses`/`anthropic_messages`).
- **Memory, Continuous Monitoring, `C=16` KV Soak & Kernel Hygiene:**
  - `tesserax size` (on-box GB10): **`75.03 GB` (`69.87 GiB`)** need (`20.41 GB` weights + drafter, `52.35 GB` KV for `4.19M` tokens, `1.75 GB` scratch, `0.52 GB` load copy; `fits=true`, `49.31 GB` reported headroom excluding the `40.96 GB` mmap Full PLE, i.e., `~8.35 GB` worst-case if the entire PLE is resident at once).
  - Continuous 5s `/proc/meminfo` + PSI monitor during full certification (`395` samples, up to `449K` live context): **`min MemAvailable = 30.15 GiB`** (`max SwapUsed = 0.34 GiB`, `PSI full +0.21 s`).
  - Separate `C=16 × 298K` (`cached=0`) long-context soak (`523` 5s samples, `3.88M` live uncached tokens processed, `13/16` finished before the `900 s` client timeout, zero OOM/crash): **`min MemAvailable = 15.94 GiB`**, `max SwapUsed = 2.56 GiB`, `PSI full +6.15 s`.
  - `check-kernels`: **`199/199` `sm_121a` kernels OK, `0` failed, `0/0 B` spilling**.
  - `--explain-lowering`: `rows=1` has `1` fallback site (`0.22 ms` argmax, `1%`); `prefill rows=4096` has `41` sites (`2.33 ms / 1,245.34 ms = 0.19%`, of which `40/41` are deliberately chosen because `map` is faster than `conv_span_cuda` / `fast_mm`).
  - DFlash2 acceptance (`/metrics`): **`58.65%`** (`112,599 / 191,984`, `2.93 tok/step`) across the full mixed certification; **`89.0%`** (`5.97 tok/step`) on isolated SparkDash. (`http_server_errors_total = 206` corresponds to 1 Hz `/health` 503 readiness polling during the `200 s` boot warmup; `0` serving errors.)
- **Head-to-head vs live vLLM FP8 on an identical-model 1× GB10 (`Qwen/Qwen4-35B-A3B-FP8` + MTP-3 + FP8 KV, `tessera-bench` identical harness):** Tessera `ab2` delivers **`2.95×` faster code decode** (`163.8` vs `55.6`), **`3.49×` faster structured decode** (`216.5` vs `62.0`), **`2.24×` faster prose decode** (`87.8` vs `39.2`), **`2.24×` faster `C=8` mixed concurrency** (`314.2` vs `140.5`), and **`6.14×` larger configured FP8 KV pool** (`4.19M` vs `683K` — note vLLM ran at `gpu_memory_utilization=0.75` after an `0.80` startup OOM, leaving `20.59 GiB` unallocated, plus FP8 weights occupy `37.39 GiB` vs EXLR8 `k4`'s `20.41 GB`).

| Config | Engine build | SparkDash C=1: Struct / 32K / Code / Prose / JSON (tok/s) | SparkDash Prefill 2K / 8K / 32K / 128K (tok/s) | SparkDash Struct Concurrency C=2 / C=4 / C=8 / C=16 (tok/s) | `tesserax size` (KV / slots) |
|---|---|---:|---:|---:|---:|
| **`k4-mxfp8-dflash2-4m-fp8` (default, Full PLE, MXFP8 head)** | `main` (`47769fc4`, `>=0.6.7`) | **237.3** / **177.1** / 114.0* / 97.2 / 105.2 | **7,185** / **5,914** / **5,680** / **5,152** | 313.2 / **503.3** / 747.2 / **890.8** | 75.03 GB (`4.19M` / 16) |
| `k4-mxfp8-dflash2-2m-fp8-v066` (previous default, MXFP8 head) | `v0.6.6` (`ea686aa`) | 217.0 / 163.3 / 133.5 / 98.7 / 113.0 | 5,008 / 4,638 / 4,526 / 4,169 | 393.0 / 486.0 / 760.1 / — | 47.85 GB (`2.09M` / 8) |
| `k4-mxfp8-dflash2-2m-fp8` (INT4 head) | `v0.6.5` (`77396b67d`) | 193.0 / 169.6 / 135.8 / 101.1 / 133.1 | 3,793 / 3,598 / 3,503 / 3,337 | 406.4 / 500.3 / 799.7 / — | 47.37 GB (`2.09M` / 8) |
| `k4-mxfp8-mtp3-2m-fp8` (`mtp = 3`) | `v0.6.4` (`2c2d9771c`) | 148.4 / 107.9 / 113.4 / 93.0 / 124.5 | 4,293 / 3,851 / 3,718 / 3,512 | 196.0 / 312.4 / 497.8 / — | 52.18 GB (`2.09M` / 8) |

*\*Single-sample SparkDash `DecodeBench` `code_c1` (`114.0`); same-session 6-run `tessera-bench` `code` is **`163.8 tok/s`** (`95% CI 151.5–177.9`), and a prior Phase 12 SparkDash run on the exact same `ab2` build/config measured `163.7 tok/s`.*

## Quickstart

1. Install **Tessera** `v0.6.7` or later (once [`kindlingai/tessera#2493`](https://github.com/kindlingai/tessera/pull/2493) is released; or build `kindlingai/tessera` `main` `>= 47769fc4`):

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Start directly from `kindlingai/recipes` (post-merge catalog install via `tesserax --recipe kindling:qwen4-35b-a3b serve` or `tesserax --recipe catalog:qwen4 serve`: Tessera selects the 128 GB DGX Spark `k4` + DFlash2 + `4.19M KV` tier automatically; add `--profile small` for the `10.56 GB` Small PLE):

```bash
tesserax --recipe kindling:qwen4-35b-a3b serve --host 0.0.0.0 --port 8100
```

Or fetch the recipe folder locally first:

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-spark && cd qwen4-35b-a3b-exlr8-tessera-1x-spark
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion (omitted sampling parameters automatically inherit `temperature=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` via `sampling_defaults = "model"`):

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about local inference."}],
  "max_tokens": 2048
}'
```

To download weights manually (`k4` only, skipping `k2`, `k3`, and `k4.5`, plus the DFlash2 drafter) and run `tesserax serve` directly: note that `--model` bypasses `recipe.toml` completely, omitting both the 26 `[lower].shape` overrides and `[config."generation_config.json"]`; use `--recipe .` above for the exact measured settings:

```bash
hf download kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4 \
  --revision 161790ba2d977a2e954fbef3b63a50f693418761 \
  --exclude "experts/*.k2.safetensors" \
  --exclude "experts/*.k3.safetensors" \
  --exclude "experts/*.k4p5.safetensors" \
  --exclude "manifests/exlr8-manifest-k4.5.safetensors" \
  --local-dir ./Qwen4-35B-A3B-exlr8-k2-k3-k4

hf download kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4 \
  --revision ec4c13c2345b646b92a2dcff0f6715f6da517fb8 \
  --local-dir ./Qwen4-35B-A3B-DFlash2-exlr8-k4

tesserax --model ./Qwen4-35B-A3B-exlr8-k2-k3-k4 serve \
  --draft ./Qwen4-35B-A3B-DFlash2-exlr8-k4 \
  --host 0.0.0.0 --port 8100 \
  --served-model-name qwen4-35b-a3b \
  --manifest k4 \
  --weight-dtype mxfp8 \
  --head-dtype mxfp8 \
  --dtype :operand=bf16 \
  --dtype @activation=bf16 \
  --kv-dtype fp8 \
  --max-model-len 1048576 \
  --kv-cache-tokens 4194304 \
  --slots 16 \
  --max-batch-rows 4096 \
  --reuse-prefix \
  --guided \
  --sampling-defaults model
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified memory, `sm_121a`)**
- **~71 GB** free local NVMe for `k4` + `dense/` + `ple/` (`65.68 GB` / `61.17 GiB` on disk; `~105 GB` if downloading all widths) plus the `405 MB` DFlash2 drafter
- **Tessera** `>=0.6.7` (verified on `kindlingai/tessera` `main` `47769fc4`; merge gated on `v0.6.7` release tag)
- **Host RAM (PLE-counted):** `tesserax size` reserves `75.03 GB` (`49.31 GB` reported headroom), excluding the `40.96 GB` mmap Full PLE (`~8.35 GB` worst-case if fully resident). Under real workloads, continuous 5s monitoring measured `min MemAvailable = 30.15 GiB` during full certification and `15.94 GiB` during a `C=16 × 298K` (`3.88M` live uncached tokens) soak. Use `--profile small` (`10.56 GB` PLE) to free `30.40 GB` if other services share the Spark.

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4.00 bpw `pmul1x-f16` routed experts (`16.11 GB`) via `manifests/exlr8-manifest-k4.safetensors` |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell (`sm_120+` / `sm_121a`) |
| `--head-dtype` | `mxfp8` | MXFP8 `lm_head` (avoids the `int4_g32` KL penalty and `structured_32k` slowdown for only `+0.26 GB`) |
| `[lower] compute` / `[lower.pins] activations` | `bf16` / `bf16` | BF16 Tensor Core compute and BF16 activations (`+11–14%` prefill at `8K–128K` for `+0.003` `32K` KL; `0/0 B` spills) |
| `[lower].shape` | 26 `,chip=sm_121` entries | 21 retained from `v0.6.6` (removed `fast_qsa_dense_attend:min_rows` and `trellis_pre_sk:splits`) + 5 added for `rows=4096` GB10 prefill (`delta_tree_wy:twy_wide=1`, `picked_trellis_moe_prefill:mx8_f16=1`, `picked_trellis_moe_prefill:ordered=0`, `fast_gqa256_attend:min_blocks=4`, `cuda_mm_mxfp8_prefill:min_groups_128=96`; `fast_gqa256_attend:fp8_mma` intentionally omitted to preserve `32K` KL) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`52.35 GB` for `4.19M` pooled tokens) |
| `--max-model-len` | `1048576` | Full native 1M context window |
| `--kv-cache-tokens` | `4194304` | `4× 1M` pooled FP8 KV capacity (`75.03 GB` size need; verified under `C=16` `3.88M` soak) |
| `--slots` | `16` | Up to 16 concurrent continuous-batched requests (`890.8 tok/s` SparkDash structured at `C=16`) |
| `--max-batch-rows` | `4096` | Full 4K prefill chunking (`5,680 tok/s` @ `32K`, `5,152 tok/s` @ `128K` SparkDash cold prefill) |
| `--draft` / `[weights].extra.draft` | `kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4@ec4c13c2` | DFlash2 block drafter (`block 8`, `16` slots), enabled by default |
| `--guided` | enabled | Guided decoding / JSON schema support |
| `--sampling-defaults` | `model` | Applies `T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` from `[config."generation_config.json"]` when requests omit sampling params |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots (`99.3%` prefix hit, `2.64 s -> 0.36 s`) |

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores a large Layer-1 Per-Layer Embedding (PLE) n-gram table in host RAM / SSD (outside the GPU weight pool). Two pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` trade host RAM and disk footprint against a small KL delta:

| Variant | Pinned revision | PLE table size (disk & host RAM) | Delta vs Full | Paired weights-bundle KL vs BF16 (`k4`, `v0.6.6` baseline) | Min `tesserax` |
|---|---|---:|---:|---|---|
| **Full PLE (BF16)** | `@161790ba` (`main`) | `40.96 GB` (`38.15 GiB`) | baseline | WikiText `0.03335`, H2H `0.06138`, Final `0.10810` | `>=0.6.4` |
| **Small PLE (`nf4_row`)** | `@1466d791` (`small`) | `10.56 GB` (`9.83 GiB`) | **`-30.40 GB` (`-74.2%`)** | WikiText `0.03688` (`+0.00353`), H2H `0.06840` (`+0.00702`), Final `0.11736` (`+0.00926`) | `>=0.6.6` |

On a 128 GB DGX Spark this recipe uses **Full PLE by default** (`@161790ba`). Add **`--profile small`** to load the Small PLE (`@1466d791`) and free `30.40 GB` of unified memory and disk (note: `--profile small` was verified in `v0.6.6` at `2M` KV / `8` slots and has **not been re-verified** on the `4.19M` KV / `16`-slot tier):

```bash
tesserax --recipe . --profile small serve --host 0.0.0.0 --port 8100
```

## Running with MTP-3 instead of DFlash2

The previous `v0.6.4` default used the native MTP-3 drafter in the target weights (`k4-mxfp8-mtp3-2m-fp8` in `kindling.json`). To run it, fetch a local copy of the recipe, delete the `extra = { draft = ... }` line from `[weights]`, add `mtp = 3` under `[serve]`, and launch with `tesserax --recipe . serve --host 0.0.0.0 --port 8100`.

## Other sizes

- **16 GB RTX GPU (`k2`):** [1× RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md) (`15.91 GB` / `14.82 GiB`, 128K FP8 KV)
- **24 GB RTX GPU (`k3` / `bit250` / `k2`):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md) (`256K` FP8 KV, `126.3 tok/s` / `202.9 tok/s` `C=4`, `199.6 tok/s` with `bit250` + `--mtp 2`)
- **32 GB RTX GPU (`k4`):** [1× RTX 5090 (32 GB) EXLR8 `k4`](../../../rtx-5090/1x/exlr8-tessera/README.md)
- **Unquantized BF16 on DGX Spark:** [1× DGX Spark BF16 Tessera recipe](../bf16-tessera/README.md)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [16 GB Mac (`k2`)](../../../mac-16gb/1x/exlr8-tessera/README.md), [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32–48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64–128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-spark` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.7` (verified on `origin/main` `47769fc4`; merge gated on `v0.6.7` release [`#2493`](https://github.com/kindlingai/tessera/pull/2493) and final re-run on the tagged binary; `199/199` `sm_121a` kernels OK with `0/0 B` spills).
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (Full PLE `161790ba2d977a2e954fbef3b63a50f693418761`, Small PLE `1466d79114ed2ba5f14226b1fa79220a3531eaf7`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`).
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`).

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
