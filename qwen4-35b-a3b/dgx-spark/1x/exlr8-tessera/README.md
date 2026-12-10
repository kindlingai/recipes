# Qwen4-35B-A3B EXLR8 k4 + DFlash2 on 1× DGX Spark (GB10)

![Recipe Card](docs/card.png)

Native single-Spark CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, host-resident PLE n-gram table, BF16 vision tower, and native 1M context) in **EXLR8 `k4`** (`4.00 bpw`, `pmul1x-f16` codebook) with the **DFlash2** block drafter ([kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4)) on **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** with [Tessera](https://github.com/kindlingai/tessera) `>=0.6.11` (verified on official tagged `v0.6.11`, `bc06b3d9d82d3b1a28edb95cfefa8183cf40f13d`).

The default `k4` + MXFP8 dense + **MXFP8 head** + BF16 compute/activations + DFlash2 (`block 8`, `guided = true`) + `4.19M` (`4× 1M`) pooled FP8 KV (`16` slots, `max_batch_rows = 4096`) configuration sizes at `75.03 GB` (`69.87 GiB`) via `tesserax size`, leaving `49.92 GB` (`46.50 GiB`) reported headroom **before** the `40.96 GB` mmap Full PLE (`~8.96 GB` worst-case if the entire PLE is resident simultaneously; verified `min MemAvailable = 29.49 GiB` across the full `v0.6.11` certification). Two host RAM options are pinned: Full `40.96 GB` BF16 PLE (`@161790ba`, default) and Small `10.56 GB` `nf4_row` PLE (`@1466d791`, `--profile small`, preserved from `v0.6.6` and **not re-verified** at `4.19M` KV / `16` slots); see [Host RAM options](#host-ram-options-full-vs-small-ple).

## Results

Unified single-config verification on `2026-12-10 UTC` (`2026-12-10 12:42–13:38 PST`) on 1× NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121a`, local NVMe) with official tagged **`tesserax v0.6.11`** (`bc06b3d9`, `SHA256SUMS` verified), launched directly via `tesserax --recipe <dir> serve` with `HF_TOKEN` unset (anonymous cold target pull of `62 GB` `k4`-only `@161790ba` in `635 s`, `0` `k2`/`k3`/`k4p5` shards; DFlash2 `@ec4c13c2` `387 MB` already present in cache; ready in `47.2 s` post-download, `683 s` total). All `kindling.json` decode, prefill, and concurrency numbers come from one single Official SparkDash run for strict apples-to-apples comparison against the previous build on `main` (`#102`, `47769fc4`).

- **Official SparkDash `DecodeBench` (`T=0.0`, thinking ON, `400` max_tokens — same harness as previous build `#102`):** **`241.1 tok/s`** structured (`+1.6%` vs `237.3`), **`255.9 tok/s`** `structured_32k` (`+44.5%` vs `177.1`), **`143.3 tok/s`** code (`+25.7%` vs `114.0`; single-sample DecodeBench variance — same-session 6-run `tessera-bench` code is `151.3` vs `163.8`), **`120.5 tok/s`** JSON (`+14.5%` vs `105.2`), **`96.7 tok/s`** prose (`-0.5%` vs `97.2`).
- **Official SparkDash `PrefillBench` (`2K–128K`, `cachedTokens=0` — same harness as previous build `#102`):** **`6,709`** (`2K`, `-6.6%` vs `7,185`), **`6,392`** (`4K`, `+2.0%` vs `6,264`), **`6,201`** (`8K`, `+4.9%` vs `5,914`), **`6,084`** (`16K`, `+11.2%` vs `5,471`), **`6,026`** (`32K`, `+6.1%` vs `5,680`), **`5,929`** (`64K`, `+7.2%` vs `5,533`), **`5,578 tok/s`** (`128K`, `+8.3%` vs `5,152`).
- **Official SparkDash Structured Concurrency (`C=1..16`, `16` slots — same workload as previous build `#102`):** **`241.1`** (`C=1`, `241.1` / stream, `+1.6%` vs `237.3`), **`339.6`** (`C=2`, `188.0` / stream, `+8.4%` vs `313.2`), **`528.8`** (`C=4`, `142.8` / stream, `+5.1%` vs `503.3`), **`863.4`** (`C=8`, `118.8` / stream, `+15.6%` vs `747.2`), **`1,147.3 tok/s`** (`C=16`, `75.9` / stream, **`+28.8%`** vs `890.8`, `16/16` OK).
- **Same-session `tessera-bench` (`6` runs / 95% CI, plus cold salted prefill & correctness checks):**
  - Decode `C=1`: **`151.3 tok/s`** code (`124.6–180.7`; previous build `163.8`), **`217.7 tok/s`** structured (`201.9–234.6`; previous `216.5`), **`236.6 tok/s`** counting (`234.4–239.1`; previous `228.3`), **`91.8 tok/s`** prose (`88.0–96.1`; previous `87.8`).
  - Mixed-prompt concurrency `C=1..8`: **`121.6 / 182.0 / 227.0 / 334.0 tok/s`** (`+10.5% / +3.6% / +6.7% / +6.3%` vs previous build `110.0 / 175.7 / 212.7 / 314.2`; per-stream `134.0 / 116.2 / 83.7 / 64.8`).
  - Cold salted prefill: `8K` **`4,321 tok/s`** (`1.90 s`, cached TTFT `0.07 s`), `32K` **`5,234 tok/s`** (`6.27 s`, cached TTFT `0.07 s`), `128K` **`5,365 tok/s`** (`24.41 s`, cached TTFT `0.07 s`).
  - Built-in checks: `count to 200` **PASS** (`3/3`), `prompt cache report` **PASS** (`475/476` cached), `needle 128K` **PASS** (`131,275` tok), `suspect characters` **PASS** (`0` replies).
- **Quality, RealMark, Tool Eval, Sampling & Wire Harness:**
  - **Official RealMark `C=1, 2, 4` (`ripal-v19`, `--probe`, thinking OFF, server-default `T=0.7`):** **`2,205.9 B+`** (`48/48` ALL DONE, `0` API errors — flat within run-to-run noise across the `4.19M`-KV builds: previous build `#102` scored `2,132.5 B+` with `15/16` at `C=4`, and an intermediate pre-release `v0.6.7` run scored `2,218.6 B` [`C=1 74.8% C`, `C=2 88.8% B+`, `C=4 90.5% A-`]):
    - `C=1`: **`1,814.8`** (`71.6 t/s`, `3,176 t/s` prefill, `102K` ctx, **`93.4% A`**, `16/16`)
    - `C=2`: **`2,204.1`** (`112.3 t/s` agg / `56.2` per lane, `4,200 t/s` prefill, `174K` ctx, **`83.3% B`**, `16/16`)
    - `C=4`: **`2,683.4`** (`169.9 t/s` agg / `42.5` per lane, `3,914 t/s` prefill, `320K` ctx, **`91.2% A-`**, `16/16`)
    - `C=1` prefill floor **`5,800 t/s`** (`+0.12 s ±0.01`); idle first output `0.09 s` before & after.
  - **SparkDash Tool Eval (`69` scenarios, `T=0.0`, `parallel=4`):** **`91/100`** (`★★★★★ Excellent`, `125/138` pts, deployability `81`, `58 pass / 9 partial / 2 fail` [`TC-29`, `TC-62`]; previous build `#102` `93/100`).
  - **Paired KL vs `v0.6.6` baseline (`14` seqs / `864` positions, inherited from identical MXFP8-head + `fp8_mma=0` weight/precision configuration):** short mean **`0.0216`** (median `0.0020`, `96.2%` top-1); `32K` mean **`0.0305`** (median `0.0049`, `89.6%` top-1).
  - **Official `sampling-sweep.py` (`seeds=2`, `C=4`, `max_tokens=2048`):** `greedy` **`1.0000` PASS** (`100%` pass, `100%` JSON, `0%` loops, `0%` trunc); `T=0.7` (`min_p=0.05`) `0.9313` (`95.8%` pass, `100%` JSON, `0%` trunc, `0%` thinkErr, `4.2%` loop = `1/24`); `T=1.0` (`min_p=0.05`) `0.8625` (`91.7%` pass, `100%` JSON, `0%` trunc, `0%` thinkErr, `8.3%` loop = `2/24`).
  - **Needle recall, Prefix reuse, Vision & Zero-telemetry `recipe-harness-tests`:** `48K` (`48,051` tok, `8.40 s`, `ALPHA-7391-ZETA`) & `192K` (`192,054` tok, `33.04 s`, `OMEGA-4829-NOVA`) Needle **PASS**; prefix reuse **`99.3%`** cached (`9,026` tok: `1.84 s -> 0.13 s`); `64×64` Vision **PASS** (`red`); `recipe-harness-tests` `raw:all` **`33/33` protocol PASS (`0` hard errors) & `33/33` tasks PASS (`100%`)** across `openai_chat`, `openai_responses`, and `anthropic_messages`; Core 5/6 coding agents (`pi:all`, `claude-code`, `codex`, `opencode`, `hermes`) **`76/77` tasks PASS (`99%`)** with `0` Tessera wire/SSE/JSON/loop errors (`pi:all` `33/33` & `claude-code` `11/11` protocol PASS; `codex`/`opencode`/`hermes` flagged only sandbox-blocked CLI update checks + `1` model `unknown_tool_name` on `codex`).
- **Memory, Continuous Monitoring & Kernel Hygiene:**
  - `tesserax size` (on-box GB10): **`75.03 GB` (`69.87 GiB`)** need (`20.41 GB` weights + drafter, `52.35 GB` KV for `4.19M` tokens, `1.75 GB` scratch, `0.52 GB` load copy; `fits=true`, `49.92 GB` reported headroom excluding the `40.96 GB` mmap Full PLE, i.e., `~8.96 GB` worst-case if fully resident).
  - Continuous 5s `/proc/meminfo` + PSI monitor during the full `v0.6.11` certification (`668` samples across `1,169` inference requests): **`min MemAvailable = 29.49 GiB`** (`max SwapUsed = 0.37 GiB`, `PSI full +0.21 s`, zero OOM).
  - `check-kernels --arch sm_121a --max-spills 0`: **`209/210` `sm_121a` kernels OK with `0/0 B` spills** (`1` upstream `v0.6.11` split-K kernel `cuda_mxfp8_128_m3_sk` spills `44/88 B` / `40 B` stack, planned only on short prefill rows `< 96` tile-groups; full prefill chunks use zero-spill `cuda_mxfp8_128_m3`).
  - `--explain-lowering`: `rows=1` has `1` fallback site (`0.22 ms` argmax, `1%`); `prefill rows=4096` has `71` sites (`0%` fallback; `70/71` are deliberately chosen because `map` is faster than `conv_span_cuda` / `fast_mm`).
  - DFlash2 acceptance (`/metrics` across all `1,169` mixed inference requests): **`53.89%`** (`157,211 / 291,709`, `2.88 tok/step`); `1,169 / 1,169` inference requests (`888` `/v1/chat/completions`, `143` `/v1/messages`, `138` `/v1/responses`) completed cleanly in `srv.log` with `0` inference errors (`/metrics` Prometheus counters additionally report `tessera:http_server_errors_total = 47` from the 1 Hz `/health` `503` readiness polls during the `47.2 s` boot warmup — not logged to `srv.log` — and `tessera:http_client_errors_total = 44` from non-inference `404` probes).
- **Head-to-head vs live vLLM FP8 on an identical-model 1× GB10 (`Qwen/Qwen4-35B-A3B-FP8` + MTP-3 + FP8 KV, `tessera-bench` identical harness):** Tessera `v0.6.11` delivers **`2.72×` faster code decode** (`151.3` vs `55.6`), **`3.51×` faster structured decode** (`217.7` vs `62.0`), **`2.34×` faster prose decode** (`91.8` vs `39.2`), **`2.38×` faster `C=8` mixed concurrency** (`334.0` vs `140.5`), and **`6.14×` larger configured FP8 KV pool** (`4.19M` vs `683K` — note vLLM ran at `gpu_memory_utilization=0.75` after an `0.80` startup OOM, leaving `20.59 GiB` unallocated, plus FP8 weights occupy `37.39 GiB` vs EXLR8 `k4`'s `20.41 GB`).

| Config | Engine build | SparkDash C=1: Struct / 32K / Code / Prose / JSON (tok/s) | SparkDash Prefill 2K / 8K / 32K / 128K (tok/s) | SparkDash Struct Concurrency C=2 / C=4 / C=8 / C=16 (tok/s) | `tesserax size` (KV / slots) |
|---|---|---:|---:|---:|---:|
| **`k4-mxfp8-dflash2-4m-fp8` (default, Full PLE, MXFP8 head, 2 knobs)** | **`v0.6.11`** (`bc06b3d9`) | **241.1** / **255.9** / **143.3** / 96.7 / **120.5** | 6,709 / **6,201** / **6,026** / **5,578** | 339.6 / **528.8** / **863.4** / **1,147.3** | 75.03 GB (`4.19M` / 16) |
| `k4-mxfp8-dflash2-4m-fp8` (previous build on `main`, `#102`, 26 knobs) | `main` (`47769fc4`) | 237.3 / 177.1 / 114.0 / 97.2 / 105.2 | **7,185** / 5,914 / 5,680 / 5,152 | 313.2 / 503.3 / 747.2 / 890.8 | 75.03 GB (`4.19M` / 16) |
| `k4-mxfp8-dflash2-2m-fp8-v066` (MXFP8 head) | `v0.6.6` (`ea686aa`) | 217.0 / 163.3 / 133.5 / 98.7 / 113.0 | 5,008 / 4,638 / 4,526 / 4,169 | 393.0 / 486.0 / 760.1 / — | 47.85 GB (`2.09M` / 8) |
| `k4-mxfp8-dflash2-2m-fp8` (INT4 head) | `v0.6.5` (`77396b67d`) | 193.0 / 169.6 / 135.8 / 101.1 / 133.1 | 3,793 / 3,598 / 3,503 / 3,337 | 406.4 / 500.3 / 799.7 / — | 47.37 GB (`2.09M` / 8) |
| `k4-mxfp8-mtp3-2m-fp8` (`mtp = 3`) | `v0.6.4` (`2c2d9771c`) | 148.4 / 107.9 / 113.4 / 93.0 / 124.5 | 4,293 / 3,851 / 3,718 / 3,512 | 196.0 / 312.4 / 497.8 / — | 52.18 GB (`2.09M` / 8) |

## Quickstart

1. Install **Tessera** `v0.6.11` or later:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Start directly from `kindlingai/recipes` (`tesserax --recipe kindling:qwen4-35b-a3b serve` or `tesserax --recipe catalog:qwen4 serve`: Tessera selects the 128 GB DGX Spark `k4` + DFlash2 + `4.19M KV` tier automatically; add `--profile small` for the `10.56 GB` Small PLE):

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

To download weights manually (`k4` only, skipping `k2`, `k3`, and `k4.5`, plus the DFlash2 drafter) and run `tesserax serve` directly: note that `--model` bypasses `recipe.toml` completely, omitting both the 2 `[lower].shape` overrides and `[config."generation_config.json"]`; use `--recipe .` above for the exact measured settings:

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
- **~71 GB** free local NVMe for `k4` + `dense/` + `ple/` (`62 GB` / `61.17 GiB` on disk; `~105 GB` if downloading all widths) plus the `387 MB` DFlash2 drafter
- **Tessera** `>=0.6.11` (verified on official tagged `v0.6.11`, `bc06b3d9d82d3b1a28edb95cfefa8183cf40f13d`)
- **Host RAM (PLE-counted):** `tesserax size` reserves `75.03 GB` (`49.92 GB` reported headroom), excluding the `40.96 GB` mmap Full PLE (`~8.96 GB` worst-case if fully resident). Under real workloads, continuous 5s monitoring measured `min MemAvailable = 29.49 GiB` across the full `v0.6.11` certification (and `15.94 GiB` during a `C=16 × 298K` `3.88M` live KV soak). Use `--profile small` (`10.56 GB` PLE) to free `30.40 GB` if other services share the Spark.

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4.00 bpw `pmul1x-f16` routed experts (`16.11 GB`) via `manifests/exlr8-manifest-k4.safetensors` |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell (`sm_120+` / `sm_121a`) |
| `--head-dtype` | `mxfp8` | MXFP8 `lm_head` (avoids the `int4_g32` KL penalty and `structured_32k` slowdown for only `+0.26 GB`) |
| `[lower] compute` / `[lower.pins] activations` | `bf16` / `bf16` | BF16 Tensor Core compute and BF16 activations |
| `[lower].shape` | 2 `,chip=sm_121` entries | `picked_trellis_moe_prefill:mx8_f16=1` and `cuda_mm_mxfp8_prefill:min_groups_128=96` (prior `v0.6.6`/`v0.6.7` overrides for `twy_wide`, `ordered=0`, and `fast_gqa256_attend:min_blocks=4` are built-in `sm_121` defaults in `v0.6.11`; `fast_gqa256_attend:fp8_mma` intentionally omitted to preserve `32K` KL) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`52.35 GB` for `4.19M` pooled tokens) |
| `--max-model-len` | `1048576` | Full native 1M context window |
| `--kv-cache-tokens` | `4194304` | `4× 1M` pooled FP8 KV capacity (`75.03 GB` size need) |
| `--slots` | `16` | Up to 16 concurrent continuous-batched requests (`1,147.3 tok/s` SparkDash structured at `C=16`) |
| `--max-batch-rows` | `4096` | Full 4K prefill chunking (`6,026 tok/s` @ `32K`, `5,578 tok/s` @ `128K` SparkDash cold prefill) |
| `--draft` / `[weights].extra.draft` | `kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4@ec4c13c2` | DFlash2 block drafter (`block 8`, `16` slots), enabled by default |
| `--guided` | enabled | Guided decoding / JSON schema support |
| `--sampling-defaults` | `model` | Applies `T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` from `[config."generation_config.json"]` when requests omit sampling params |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots (`99.3%` prefix hit, `1.84 s -> 0.13 s`) |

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

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.11` (verified on official tagged `v0.6.11`, `bc06b3d9d82d3b1a28edb95cfefa8183cf40f13d`; `209/210` `sm_121a` kernels OK with `0/0 B` spills, `1` upstream short-row split-K kernel `cuda_mxfp8_128_m3_sk` at `44/88 B`).
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (Full PLE `161790ba2d977a2e954fbef3b63a50f693418761`, Small PLE `1466d79114ed2ba5f14226b1fa79220a3531eaf7`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`).
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`).

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
