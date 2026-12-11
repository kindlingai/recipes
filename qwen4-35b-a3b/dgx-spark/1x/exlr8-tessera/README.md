# Qwen4-35B-A3B EXLR8 k4 + DFlash2 on 1× DGX Spark (GB10)

![Recipe Card](docs/card.png)

Native single-Spark CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, host-resident PLE n-gram table, BF16 vision tower, and native 1M context) in **EXLR8 `k4`** (`4.00 bpw`, `pmul1x-f16` codebook) with the **DFlash2** block drafter ([kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4)) and **0-TV high-`M` suffix scaling (`spec:suffix_max = 128`)** on **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** with [Tessera](https://github.com/kindlingai/tessera) `>=0.7.0` (verified on official tagged `v0.7.0`, `99820fc1d6023d37583233867133bd13edbd7eb5`).

The default `k4` + MXFP8 dense + **MXFP8 head** + BF16 compute/activations + DFlash2 (`block 8`, `guided = true`, `spec:suffix_max = 128`) + `4.19M` (`4× 1M`) pooled FP8 KV (`16` slots, `max_batch_rows = 4096`) configuration sizes at `75.03 GB` (`69.87 GiB`) via `tesserax size`, leaving `49.88 GB` (`46.45 GiB`) reported headroom **before** the `40.96 GB` mmap Full PLE (`~8.92 GB` worst-case if the entire PLE is resident simultaneously; verified `min MemAvailable = 28.16 GiB` across the full `v0.7.0` certification). Two host RAM options are pinned: Full `40.96 GB` BF16 PLE (`@161790ba`, default) and Small `10.56 GB` `nf4_row` PLE (`@1466d791`, `--profile small`, preserved from `v0.6.6` and **not re-verified** at `4.19M` KV / `16` slots); see [Host RAM options](#host-ram-options-full-vs-small-ple).

## Results

Unified single-config verification on `2026-12-11 UTC` (`2026-12-10 18:42–20:15 PST`) on 1× NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121a`, local NVMe) with official tagged **`tesserax v0.7.0`** (`99820fc1`, `SHA256SUMS` verified), launched directly via `tesserax --recipe <dir> serve` with `HF_TOKEN` unset (cold anonymous pull + boot in `314 s`, `125.3 s` load/ready, `0` `k2`/`k3`/`k4p5` shards). All `kindling.json` decode, prefill, and concurrency numbers come from one single Official SparkDash run for strict apples-to-apples comparison against `v0.6.11` (`#118`, `bc06b3d9`).

- **High-`M` 0-TV Suffix Refactor (`spec:suffix_max = 128` vs legacy `suffix_max = 15`, ~24K-token file refactor):**
  - Direct refactor `C=1 T=0.0`: **`477.1 tok/s`** (`25.23 tok/step`, **`+46.6%`** vs `325.5 tok/s` / `11.25 tok/step` at `suffix_max = 15`, bit-exact `sha256` `cd37d9f96cf9194d`; warmed clean rerun `447.6 tok/s`, `23.00 tok/step`, identical `cd37d9f96cf9194d`).
  - Direct refactor `C=1 T=0.7`: **`366.0 tok/s`** (`22.03 tok/step`, `+12.1%` vs `326.5`; clean rerun `333.4 tok/s`, `18.43 tok/step`).
  - Direct refactor `C=4 T=0.7`: **`532.3 tok/s`** (`17.65 tok/step`) / **`661.7 tok/s`** (`19.76 tok/step`, `+26.7%` vs `522.3` in clean rerun).
  - Thinking refactor `C=1` server default: `310.1 tok/s` (`10.92 tok/step`) / **`473.0 tok/s`** (`21.03 tok/step`, `+51.8%` vs `311.6` in clean rerun).
  - Fresh code `C=1 T=0.7` (no suffix match — overhead check): `114.4 tok/s` / `105.3 tok/s` (neutral vs `109.8 tok/s` at `suffix_max = 15`, zero overhead).
- **Official SparkDash `DecodeBench` (`T=0.0`, thinking ON, `400` max_tokens — same harness as `v0.6.11` `#118`):** **`238.7 tok/s`** structured (`-1.0%` vs `241.1`), **`262.1 tok/s`** `structured_32k` (`+2.4%` vs `255.9`), **`146.3 tok/s`** code (`+2.1%` vs `143.3`), **`111.1 tok/s`** JSON (`-7.8%` vs `120.5`), **`100.8 tok/s`** prose (`+4.2%` vs `96.7`).
- **Official SparkDash `PrefillBench` (`2K–128K`, `cachedTokens=0` — same harness as `v0.6.11` `#118`):** **`6,780`** (`2K`, `+1.1%` vs `6,709`), **`6,504`** (`4K`, `+1.8%` vs `6,392`), **`6,182`** (`8K`, `-0.3%` vs `6,201`), **`6,117`** (`16K`, `+0.5%` vs `6,084`), **`6,071`** (`32K`, `+0.7%` vs `6,026`), **`5,923`** (`64K`, `-0.1%` vs `5,929`), **`5,571 tok/s`** (`128K`, `-0.1%` vs `5,578`).
- **Official SparkDash Structured Concurrency (`C=1..16`, `16` slots — same workload as `v0.6.11` `#118`):** **`238.7`** (`C=1`, `238.7` / stream), **`323.4`** (`C=2`, `170.5` / stream), **`487.2`** (`C=4`, `136.0` / stream), **`766.9`** (`C=8`, `111.1` / stream), **`1,077.4 tok/s`** (`C=16`, `73.4` / stream, `16/16` OK).
- **Same-Spark 4-boot ABBA parity check (`v0.7.0` `99820fc1` vs `v0.6.11` `bc06b3d9`, 4 samples/engine on a single GB10, `0` HTTP errors):** confirms `v0.7.0` (`spec:suffix_max = 128`) is at parity with `v0.6.11` (no regression) across `C=2..16` and `structured_32k` (`C=16` mean `1,088.4` vs `1,085.5 tok/s`, `C=8` `849.1` vs `776.1`, `C=4` `536.4` vs `531.3`, `C=2` `335.6` vs `311.1`, `32k` `220.3` vs `222.0`); the higher single-run `v0.6.11` (`#118`) `C=8`/`C=16` rows in the table below came from a different Spark unit.
- **Warmed `tessera-bench` (`6` runs / 95% CI, plus cold salted prefill & correctness checks):**
  - Decode `C=1`: **`162.4 tok/s`** code (`155.1–168.7`, **`+7.3%`** vs `v0.6.11` `151.3`), **`227.6 tok/s`** structured (`218.3–237.3`, **`+4.5%`** vs `v0.6.11` `217.7`), **`237.6 tok/s`** counting (`234.4–241.2`; `v0.6.11` `236.6`), **`86.2 tok/s`** prose (`84.9–88.2`; `v0.6.11` `91.8`).
  - Mixed-prompt concurrency `C=1..8`: **`114.7 / 186.8 / 224.7 / 331.3 tok/s`** (`v0.6.11` `121.6 / 182.0 / 227.0 / 334.0`; per-stream `126.2 / 113.7 / 79.4 / 63.5`).
  - Cold salted prefill: `8K` **`4,121 tok/s`** (`1.99 s`, cached TTFT `0.06 s`), `32K` **`4,979 tok/s`** (`6.60 s`, cached TTFT `0.07 s`), `128K` **`5,406 tok/s`** (`24.24 s`, cached TTFT `0.07 s`).
  - Built-in checks: `count to 200` **PASS** (`3/3`), `prompt cache report` **PASS** (`472/473` cached), `needle 128K` **PASS** (`131,419` tok), `suspect characters` **PASS** (`0` replies).
- **Quality, RealMark, Tool Eval, Sampling & Wire Harness:**
  - **Official RealMark `C=1, 2, 4` (`ripal-v19`, `--probe`, thinking OFF, server-default `T=0.7`, clean rerun with `http_server_errors_total = 0`):** **`2,155.7 B-`** (`48/48` ALL DONE, `0` API errors — flat within run-to-run noise across the `4.19M`-KV builds: `v0.6.11` `#118` `2,205.9 B+`, `#102` `2,132.5 B+`; the initial cert RealMark hit one stochastic `T=0.7` 1-word loop on `C=4` `L4/T1`):
    - `C=1`: **`1,765.4`** (`72.4 t/s`, `3,312 t/s` prefill, `100K` ctx, `70.5% C-`, `16/16`)
    - `C=2`: **`2,137.9`** (`111.5 t/s` agg / `55.8` per lane, `4,038 t/s` prefill, `174K` ctx, `82.6% B-`, `16/16`)
    - `C=4`: **`2,654.3`** (`165.1 t/s` agg / `41.3` per lane, `4,313 t/s` prefill, `321K` ctx, **`90.6% A-`**, `16/16`)
    - `C=1` prefill probe **`5,011 t/s`** (`+0.07 s`); idle first output `0.09 s` before / `0.11 s` after.
  - **SparkDash Tool Eval (`69` scenarios, `T=0.0`, `parallel=4`):** **`93/100`** (`★★★★★ Excellent`, `129/138` pts, deployability `82`, `safety_gate = PASS`, `61 pass / 7 partial / 1 fail` [`TC-51`]; `+2 pts` vs `v0.6.11` `91/100`).
  - **Paired KL vs `v0.6.6` baseline (`14` seqs / `864` positions, inherited from identical MXFP8-head + `fp8_mma=0` weight/precision configuration):** short mean **`0.0216`** (median `0.0020`, `96.2%` top-1); `32K` mean **`0.0305`** (median `0.0049`, `89.6%` top-1).
  - **Official `sampling-sweep.py` (`seeds=2`, `C=4`, `max_tokens=2048`):** `T=1.0` (`min_p=0.05`) **`1.0000` PASS** (`100%` pass, `100%` JSON, `0%` loops, `0%` trunc, `0%` thinkErr); `greedy` **`0.9250` PASS** (`91.7%` pass, `100%` JSON, `0%` loops, `8.3%` trunc); `T=0.7` (`min_p=0.05`) `0.8396` (`87.5%` pass, `83.3%` JSON, `0%` loops, `8.3%` trunc, `0%` thinkErr).
  - **Needle recall, Prefix reuse, Vision & Zero-telemetry `recipe-harness-tests`:** `48K` (`48,051` tok, `8.39 s`, `ALPHA-7391-ZETA`) & `192K` (`192,054` tok, `32.92 s`, `OMEGA-4829-NOVA`) Needle **PASS**; prefix reuse **`99.3%`** cached (`9,026` tok: `1.86 s -> 0.15 s`); `64×64` Vision **PASS** (`red`); `recipe-harness-tests` `raw:all` **`33/33` protocol PASS (`0` hard errors) & `33/33` tasks PASS (`100%`)** across `openai_chat`, `openai_responses`, and `anthropic_messages`; Core 5/6 coding agents (`pi:all`, `claude-code`, `codex`, `opencode`, `hermes`) **`76/77` tasks PASS (`98.7%`)** with `0` Tessera wire/SSE/JSON/loop errors (`pi:all` `33/33` & `claude-code` `11/11` protocol PASS; `codex` `11/11` & `hermes` `11/11` tasks OK, `opencode` `10/11` tasks OK, with only sandbox-blocked CLI telemetry egress checks flagged on `codex`/`opencode`/`hermes`).
- **Memory, Continuous Monitoring & Kernel Hygiene:**
  - `tesserax size` (on-box GB10): **`75.03 GB` (`69.87 GiB`)** need (`20.41 GB` weights + drafter, `52.35 GB` KV for `4.19M` tokens, `1.75 GB` scratch, `0.52 GB` load copy; `fits=true`, `49.88 GB` reported headroom excluding the `40.96 GB` mmap Full PLE, i.e., `~8.92 GB` worst-case if fully resident).
  - Continuous 5s `/proc/meminfo` + PSI monitor during the full `v0.7.0` certification (`639` samples across `1,151` inference requests): **`min MemAvailable = 28.16 GiB`** (`max SwapUsed = 298 MiB` / `0.29 GiB`, `PSI full +1.65 s`, zero OOM).
  - `check-kernels --arch sm_121a --max-spills 0`: **`211/212` `sm_121a` kernels OK with `0/0 B` spills** (`1` upstream `v0.7.0` split-K kernel `cuda_mxfp8_128_m3_sk` spills `44/88 B` / `40 B` stack, planned only on short prefill rows `< 96` tile-groups; full prefill chunks use zero-spill `cuda_mxfp8_128_m3`).
  - `--explain-lowering`: `rows=1` has `1` fallback site (`0.22 ms` argmax, `1%`); `prefill rows=4096` has `71` sites (`0%` fallback; `70/71` are deliberately chosen because `map` is faster than `conv_span_cuda` / `fast_mm`).
  - DFlash2 acceptance & Prometheus `/metrics`: across all `1,151` mixed inference requests in the primary cert (`855` `/v1/chat/completions`, `144` `/v1/messages`, `152` `/v1/responses`), DFlash2 + suffix acceptance reached **`55.20%`** (`199,222 / 360,890`, **`3.42 tok/step`** vs `v0.6.11` `2.88 tok/step`) with `0` post-boot inference errors (`/metrics` reported `tessera:http_server_errors_total = 124` from 1 Hz `/health` `503` readiness polls during the `125.3 s` boot load, and `tessera:http_client_errors_total = 44` from non-inference `404` probes). In the clean follow-up rerun (waiting for `ready:` before calling `/health`), `/metrics` reported literal **`tessera:http_server_errors_total = 0`** and **`tessera:http_client_errors_total = 0`** across `494` HTTP requests (`360` chat requests, `53.52%` acceptance `67,540 / 126,204`).
- **Head-to-head vs live vLLM FP8 on an identical-model 1× GB10 (`Qwen/Qwen4-35B-A3B-FP8` + MTP-3 + FP8 KV, `tessera-bench` identical harness):** Tessera `v0.7.0` delivers **`2.92×` faster code decode** (`162.4` vs `55.6`), **`3.67×` faster structured decode** (`227.6` vs `62.0`), **`2.20×` faster prose decode** (`86.2` vs `39.2`), **`2.36×` faster `C=8` mixed concurrency** (`331.3` vs `140.5`), and **`6.14×` larger configured FP8 KV pool** (`4.19M` vs `683K` — note vLLM ran at `gpu_memory_utilization=0.75` after an `0.80` startup OOM, leaving `20.59 GiB` unallocated, plus FP8 weights occupy `37.39 GiB` vs EXLR8 `k4`'s `20.41 GB`).

| Config | Engine build | SparkDash C=1: Struct / 32K / Code / Prose / JSON (tok/s) | SparkDash Prefill 2K / 8K / 32K / 128K (tok/s) | SparkDash Struct Concurrency C=2 / C=4 / C=8 / C=16 (tok/s) | `tesserax size` (KV / slots) |
|---|---|---:|---:|---:|---:|
| **`k4-mxfp8-dflash2-4m-fp8` (default, Full PLE, MXFP8 head, `suffix_max=128`)** | **`v0.7.0`** (`99820fc1`) | 238.7 / **262.1** / **146.3** / **100.8** / 111.1 | 6,780 / 6,182 / **6,071** / 5,571 | 323.4 / 487.2 / 766.9 / 1,077.4 | 75.03 GB (`4.19M` / 16) |
| `k4-mxfp8-dflash2-4m-fp8` (previous build on `main`, `#118`, `suffix_max=15`) | `v0.6.11` (`bc06b3d9`) | **241.1** / 255.9 / 143.3 / 96.7 / **120.5** | 6,709 / **6,201** / 6,026 / **5,578** | 339.6 / **528.8** / **863.4** / **1,147.3** | 75.03 GB (`4.19M` / 16) |
| `k4-mxfp8-dflash2-4m-fp8` (`#102`, 26 knobs) | `main` (`47769fc4`) | 237.3 / 177.1 / 114.0 / 97.2 / 105.2 | **7,185** / 5,914 / 5,680 / 5,152 | 313.2 / 503.3 / 747.2 / 890.8 | 75.03 GB (`4.19M` / 16) |
| `k4-mxfp8-dflash2-2m-fp8-v066` (MXFP8 head) | `v0.6.6` (`ea686aa`) | 217.0 / 163.3 / 133.5 / 98.7 / 113.0 | 5,008 / 4,638 / 4,526 / 4,169 | 393.0 / 486.0 / 760.1 / — | 47.85 GB (`2.09M` / 8) |
| `k4-mxfp8-dflash2-2m-fp8` (INT4 head) | `v0.6.5` (`77396b67d`) | 193.0 / 169.6 / 135.8 / 101.1 / 133.1 | 3,793 / 3,598 / 3,503 / 3,337 | 406.4 / 500.3 / 799.7 / — | 47.37 GB (`2.09M` / 8) |
| `k4-mxfp8-mtp3-2m-fp8` (`mtp = 3`) | `v0.6.4` (`2c2d9771c`) | 148.4 / 107.9 / 113.4 / 93.0 / 124.5 | 4,293 / 3,851 / 3,718 / 3,512 | 196.0 / 312.4 / 497.8 / — | 52.18 GB (`2.09M` / 8) |

## Quickstart

1. Install **Tessera** `v0.7.0` or later:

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

To download weights manually (`k4` only, skipping `k2`, `k3`, and `k4.5`, plus the DFlash2 drafter) and run `tesserax serve` directly: note that `--model` bypasses `recipe.toml` completely, omitting both the 3 `[lower].shape` overrides (including `spec:suffix_max = 128`) and `[config."generation_config.json"]`; use `--recipe .` above for the exact measured settings:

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
- **Tessera** `>=0.7.0` (verified on official tagged `v0.7.0`, `99820fc1d6023d37583233867133bd13edbd7eb5`)
- **Host RAM (PLE-counted):** `tesserax size` reserves `75.03 GB` (`49.88 GB` reported headroom), excluding the `40.96 GB` mmap Full PLE (`~8.92 GB` worst-case if fully resident). Under real workloads, continuous 5s monitoring measured `min MemAvailable = 28.16 GiB` across the full `v0.7.0` certification (and `15.94 GiB` during a `C=16 × 298K` `3.88M` live KV soak). Use `--profile small` (`10.56 GB` PLE) to free `30.40 GB` if other services share the Spark.

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4.00 bpw `pmul1x-f16` routed experts (`16.11 GB`) via `manifests/exlr8-manifest-k4.safetensors` |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell (`sm_120+` / `sm_121a`) |
| `--head-dtype` | `mxfp8` | MXFP8 `lm_head` (avoids the `int4_g32` KL penalty and `structured_32k` slowdown for only `+0.26 GB`) |
| `[lower] compute` / `[lower.pins] activations` | `bf16` / `bf16` | BF16 Tensor Core compute and BF16 activations |
| `[lower].shape` | 3 entries (2 `,chip=sm_121` + `spec:suffix_max`) | `picked_trellis_moe_prefill:mx8_f16,chip=sm_121 = 1`, `cuda_mm_mxfp8_prefill:min_groups_128,chip=sm_121 = 96`, and `spec:suffix_max = 128` (0-TV high-`M` Dirac suffix scaling in `v0.7.0`: `+46.6%` on ~24K file-edit refactor with bit-exact parity and neutral overhead on fresh code) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`52.35 GB` for `4.19M` pooled tokens) |
| `--max-model-len` | `1048576` | Full native 1M context window |
| `--kv-cache-tokens` | `4194304` | `4× 1M` pooled FP8 KV capacity (`75.03 GB` size need) |
| `--slots` | `16` | Up to 16 concurrent continuous-batched requests (`1,077.4 tok/s` SparkDash structured at `C=16`) |
| `--max-batch-rows` | `4096` | Full 4K prefill chunking (`6,071 tok/s` @ `32K`, `5,571 tok/s` @ `128K` SparkDash cold prefill) |
| `--draft` / `[weights].extra.draft` | `kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4@ec4c13c2` | DFlash2 block drafter (`block 8`, `16` slots), enabled by default |
| `--guided` | enabled | Guided decoding / JSON schema support |
| `--sampling-defaults` | `model` | Applies `T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` from `[config."generation_config.json"]` when requests omit sampling params |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots (`99.3%` prefix hit, `1.86 s -> 0.15 s`) |

> **Multi-turn & anti-spiral client tip:** Qwen4's upstream chat template defaults to `preserve_thinking=true` (retaining every prior turn's `<think>` block in context), and Tessera does not yet expose `preserve_thinking` or `presence_penalty` as recipe defaults. For long multi-turn sessions, pass `"chat_template_kwargs": {"preserve_thinking": false}` to avoid multi-turn `<think>` prompt bloat. For `presence_penalty`, upstream Qwen4 recommends `0.0` in thinking mode and `1.5` in non-thinking mode; if you hit endless repetition or overthinking spirals, raise `"presence_penalty"` (in `0–2`) per request, noting upstream's caveat that higher values can occasionally cause language mixing or a slight quality drop.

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

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.7.0` (verified on official tagged `v0.7.0`, `99820fc1d6023d37583233867133bd13edbd7eb5`; `211/212` `sm_121a` kernels OK with `0/0 B` spills, `1` upstream short-row split-K kernel `cuda_mxfp8_128_m3_sk` at `44/88 B`).
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (Full PLE `161790ba2d977a2e954fbef3b63a50f693418761`, Small PLE `1466d79114ed2ba5f14226b1fa79220a3531eaf7`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`).
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`).

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
