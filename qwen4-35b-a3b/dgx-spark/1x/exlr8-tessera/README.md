# Qwen4-35B-A3B EXLR8 k4 + DFlash2 on 1× DGX Spark (GB10)

![Recipe Card](docs/card.png)

Native single-Spark CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, host-resident PLE n-gram table, FP8 vision tower, and native 1M context) in **EXLR8 `k4`** (`4.00 bpw` routed experts, **native `Q8_0` dense linears and LM head**, BF16 compute and activations) with adaptive **DFlash2** block speculative decoding ([kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4)) and **0-TV high-`M` suffix scaling (`spec:suffix_max = 128`)** on **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** with official [Tessera](https://github.com/kindlingai/tessera) `>=0.7.7` (verified on official tagged `v0.7.7`, `db19c14181fb73b92fc6e582f2fa30cfbdebe003`).

Moving from the prior `v0.7.0` MXFP8-repack snapshot (`@161790ba`) to native `Q8_0` dense/head (`@73fae1d0` Full / `@d3642c14` Small) on official `v0.7.7` with 5 verified `sm_121`-scoped GB10 launch knobs eliminates the upstream split-K spill (**`202/202` `sm_121a` kernels at `0/0 B` spills**), cuts full-vocab KL vs. BF16 by **`-26.5%` to `-40.0%`** (`0.03168` inherited weights-bundle KL vs. `0.04310` MXFP8 head / `0.05277` INT4 head), lifts 4-boot ABBA code decode `+10.2%` and `C=4` concurrency `+11.0%` over stock `v0.7.7`, and certifies both **Full PLE (`40.96 GB` BF16, default)** and **Small PLE (`10.56 GB` `nf4_row`, `--profile small`)** at `4.19M` (`4× 1M`) pooled FP8 KV and `16` concurrent slots (`74.95 GB` sized need, `min MemAvailable = 29.69 GiB`).

## Results

Single-boot certification on `2026-12-14 UTC` on 1× NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121a`, local NVMe) with official tagged **`tesserax v0.7.7`** (`db19c14181fb`, `SHA256SUMS` verified), booted directly from a cold anonymous Hugging Face pull via `tesserax --recipe . serve` with empty `HOME` and `HF_TOKEN` unset (`59 GB` / `62,951,348,812 B` total anonymous cache on disk, `555 s` fetch, `122.0 s` cold ready / `45.3 s` load; warm cached reboot ready in `42.0 s`).

- **Official `bench.py` (`--runs 6 --effort off`, `T=0`, salted prompts — standardized comparator for `kindling.json`):**
  - Decode `C=1` (`95%` CI, prompt tokens `65–74`, TTFT `101.6–109.2 ms`): **`167.8 tok/s`** code (`157.1–183.3`), **`74.7 tok/s`** prose (`70.1–81.4`), **`224.7 tok/s`** structured (`214.4–231.2`), **`212.7 tok/s`** counting (`209.5–215.8`).
  - Mixed-prompt concurrency `C=1..16` (prompt tokens `66–76`): **`108.3`** (`120.2`/stream, `0.11 s` TTFT p50), **`169.8`** (`110.3`/stream, `0.20 s`), **`177.5*`** (`63.8`/stream, `0.28 s`), **`272.2`** (`62.2`/stream, `0.34 s`), **`373.1 tok/s`** (`38.9`/stream, `0.63 s`).
  - **\*Bench verdict disclosure:** `bench.py` returned overall **`RESULT: FAIL (4 streams)`** because `1` of `8` `C=4` streams failed the `suspect characters` check (leaving `3` per-stream TTFT samples in `C=4` batch 0; `0` HTTP errors). A targeted probe on `code[0]` confirmed the same upstream mid-stream `U+FFFD` inside `U+2500` box-drawing characters (`# ── helpers ───...`) observed across Blackwell and Apple Silicon on `v0.7.7` (`recipes#166`).
  - Cold salted prefill (`cachedTokens = 0`): **`4,092 tok/s`** (`8K`, `2.00 s`, decode after `71.4`), **`3,867 tok/s`** (`32K`, `8.49 s`, decode after `49.1`), **`4,016 tok/s`** (`128K`, `32.62 s`, decode after `34.8`); cached TTFT **`0.09 s`** across `8K–128K`. *(First-call `2K` cold-JIT outlier `1,127 tok/s` / `1.88 s`, `0.08 s` cached TTFT, is omitted from the `kindling.json` prefill chart array.)*
  - Built-in correctness & `/metrics` spec delta: `128K` needle **PASS** (`131,031` tok, `31.95 s`), `Count-200` **PASS** (`3/3`), prompt cache **PASS** (`438/439` cached), `0` decode suspect replies, `T=0` hash `bb4055c1b3e7`; DFlash2 + suffix acceptance **`72.82%`** (`37,359 / 51,306`, **`3.93 tok/step`**).
- **Same-Spark 4-Boot ABBA & Speculative Gates (on `ascent-04`, official `v0.7.7` `db19c14181fb`):**
  - **5 `sm_121` launch knobs vs. zero-knob stock `v0.7.7` (4-boot ABBA):** **`code +10.17%`** (`156.81 → 172.76`), `prose +0.54%` (`78.74 → 79.17`), `structured +2.39%` (`227.03 → 232.47`), `counting +2.16%` (`212.08 → 216.67`), `C=1 -2.24%`, **`C=4 +11.02%`** (`176.64 → 196.11`), **`C=8 +5.83%`** (`260.37 → 275.54`), **`C=16 +5.79%`** (`355.64 → 376.22`), **`PF 8K +4.15%`** (`3,863 → 4,023`), `PF 32K +1.45%` (`3,767 → 3,822`).
  - **No-drafter prose gate:** No-drafter baseline `55.5 / 55.3 / 55.6 / 56.0 tok/s` → adaptive DFlash2 wins **`+43.1%` prose** on the same Spark (`79.2` vs. `55.3`; `+35.0%` cross-Spark vs. `ascent-02` `74.7`).
  - **3-arm RealMark speculative gate (`C=1, 4`):** `spec_adaptive = true` (**`2,048.5 B`**, `C=1 1,673.0`, `C=4 2,508.2 / 143.3 t/s`) beat fixed non-adaptive (`1,999.1 B`) and rejected `spec:gumbel_coupled = 1` (`1,946.8 B`, `-101.7` pts, `C=4 2,334.3 / 128.6 t/s`).
- **Official RealMark `C=1, 2, 4` (`ripal-v19` `9ee7e1f`, `--probe`, thinking OFF, server-default `T=0.8 / min_p=0.15`):** **`1,994.4 B`** (`48/48` load-completed, `0` API errors [`1` `response_failures` in `C=4`], **`85.7%`** mean edit-quality match, **`96.43%`** prefix cache [`15,704,926 / 16,286,947` across `204` completions: `C=1 97.92%`, `C=2 96.85%`, `C=4 94.94%`], `C=1` prefill floor **`4,246 t/s + 0.14 s`**, probe `0.09 s + 4,005 t/s`, idle `0.11 s / 0.14 s`, `/metrics` spec `45.55%` / `1.87 tok/step`):
  - `C=1`: **`1,649.5`** (`61.2 t/s`, `2,658 t/s` prefill, `101K` ctx, **`88.0% B+`**, `16/16` done)
  - `C=2`: **`1,954.9`** (`93.5 t/s` agg / `46.7` per lane, `3,441 t/s` prefill, `174K` ctx, `82.7% B-`, `16/16` done)
  - `C=4`: **`2,460.3`** (`141.7 t/s` agg / `35.4` per lane, `3,796 t/s` prefill, `322K` ctx, **`86.5% B`**, `16/16` done)
  - *RealMark validity disclosure:* In `ripal-v19` `summary.json`, all 3 lanes report `valid = false` / `score_status = "with_failures_or_unverified_mix"` (`mix_valid = true` at `C=1`, `false` at `C=2`/`C=4`; strict exact-match `task_accuracy` `1/16`, `0/16`, `0/16`), and the card footnotes record lookup misses / mixed records plus `<70%` expected-word overlap ("major word corruption") on `4`/`3`/`4` tasks at `C=1`/`C=2`/`C=4` (the same footnote classes also appear across the `ascent-04` 3-arm thinking-OFF runs; `summary.json` validity was not archived for the prior `v0.7.0` `2,155.7` run).
- **Quality (KL), Sampling Hygiene, Wire Matrix, Vision & Stability Soak:**
  - **Full-vocab `248,320`-way FP64 KL vs. BF16 (`32×1024` WikiText-103 OOD + Code, inherited weights-bundle measurement from `recipes#153`):** Full PLE (`@73fae1d0`, native `Q8_0`) **`0.03168`** all-KL (`0.01959` mw-KL, **`93.93%` top-1**, `99.79%` top-5; `-40.0%` KL vs. `@161790ba` INT4 head `0.05277` and `-26.5%` vs. `@161790ba` MXFP8 head `0.04310`); Small PLE (`@d3642c14`) **`0.03425`** all-KL (`93.66%` top-1).
  - **Sampling hygiene (`sampling-sweep.py`, `qwen4` preset):** In the 17-arm screen (`n=24`), incumbent `T=0.7, min_p=0.05` failed (`0.9313`, `1/24` loop `0.0417`) and `T=1.0, min_p=0.05` failed (`0.8667`, `1/24` loop + `1/24` trunc), while `T=0.8, min_p=0.15` passed (`1.0000`, `24/24`). In the paired 4-seed sweep (`n=48`), incumbent `T=0.7, min_p=0.05` scored highest (`1.0000`, `48/48`), `T=0.8, min_p=0.15` passed at `0.9812` (`97.9%` pass, `100%` JSON, `0%` loops, `2.1%` trunc), and `T=1.0, min_p=0.05` failed (`0.9573`, `91.7%` JSON). Selecting `T=0.8, min_p=0.15` (with `think_temperature=1.0, top_p=0.95, top_k=20`) rests on it being the only sampled arm passing both sweeps (`0/96` combined Think-ON loops, `95/96` pass, `100%` JSON, including the final locked Think-ON server-default check at **`1.0000`**, `24/24`). **Think-OFF disclosure:** The final server-default Think-OFF check **FAILED** its strict JSON gate (`gate_ok = false`, `20/24` / `83.3%` pass, `2/6` / `33.3%` strict JSON, `0%` loops/truncs, composite `0.6583`) because the 4 `json_tool_args` / `json_recipe_patch` replies wrapped valid JSON in ```` ```json ```` fences; a separate 6-prompt Think-OFF JSON probe measured **`2/6` strict, `6/6` fenced** valid JSON. SparkDash Tool Eval was not re-run on `v0.7.7` `Q8_0`.
  - **Zero-telemetry coding-agent matrix (`recipe-harness-tests`):** Both report verdicts were **`FAIL`**:
    - `raw:all`: **FAIL** — **`33/33` tasks OK (`100%`)**, `31/33` protocol PASS with `2` hard errors (`openai_responses 11/11` PASS; `openai_chat 10/11` [`1` `unclosed_reasoning`, open=0 close=1 on `escaping_edit`]; `anthropic_messages 10/11` [`1` `unknown_tool_name 'run_file'` on `escaping_edit`]; both saved `.repro.json` fixtures replayed **`5/5` PASS** with `0` errors on cached reboot).
    - Core 5/6 (`pi:all`, `claude-code`, `codex`, `opencode`, `hermes`; **`dsh` was not run because `dsh` is not installed on this runner**): **FAIL** — **`77/77` tasks OK (`100%`)**, `44/77` protocol PASS (`pi:all 33/33` & `claude-code 11/11` PASS; all `33/33` rows across `codex`, `opencode`, and `hermes` failed protocol exclusively from `106` client CLI `telemetry_egress_attempt` blocks caught by the OS loopback sandbox, with **`0` Tessera wire/SSE/JSON/tool/loop errors**).
  - **Vision (`3/3`) & 5-min `C=2` stability soak:** Vision **`3/3` PASS** (`SPARK-429` OCR `8.48 s`, red circle / blue square `7.51 s`, `Bar B, 60` `0.31 s`). The cert 5-min `C=2` soak **FAILED** its automated loop gate with `loops = 8` (`175/175` HTTP OK, `0` errors, `45,530` tok, `150.6 tok/s` agg, `0.0 MiB` swap drift; `verify_soak_5m.py` exits 1 when `loops > 0` and did not save the 8 flagged texts). A separate 5-min `C=2` diagnostic replay soak (`174/174` HTTP OK, `0` errors, `45,203` tok, `149.9 tok/s` agg, `0.0 MiB` swap drift) saved all `17/17` regex-flagged replies and attributed every hit in that diagnostic run to `# ───...` / `---...` Python comment divider rulers (`0/174` real loops in the diagnostic replay).
- **Memory Fit, Zero-Spill Kernels & Full-Cert `/metrics`:**
  - `tesserax size` (on-box GB10): **`74.95 GB`** (`74,952,339,584 B`: weights `20.86 GB`, KV `52.35 GB`, scratch `1.21 GB`, load copy `0.54 GB`; `fits = true`, `51.50 GB` reported headroom excluding `40.96 GB` mmap Full PLE → `~10.54 GB` worst-case; `1` decode [`1%`] / `2` prefill [`0%`] fallback sites).
  - Continuous 5s monitor across the entire certification (`668` samples, `1,655` post-boot HTTP requests: `898` chat, `155` messages, `141` responses): **`min MemAvailable = 29.69 GiB`**, max swap `299.5 MiB`, PSI full `+0.39 s`, **`0` post-boot `5xx` errors** (`8` pre-boot `/health` `503` readiness polls), `44` `4xx` (all during T4 probes), **`58.59%`** cumulative spec accept (`188,587 / 321,892`, `3.06 tok/step`).
  - `check-kernels --arch sm_121a --max-spills 0`: **`202/202` `sm_121a` kernels OK with `0/0 B` spills** on both default and `--profile small` (`nvrtc/ptxas 13.0`).

| Config | Engine build | Suite | C=1: Code / Prose / Struct / Count (tok/s) | Cold Prefill 8K / 32K / 128K (tok/s) | Concurrency C=2 / C=4 / C=8 / C=16 (tok/s) | `tesserax size` (KV / slots) |
|---|---|---|---:|---:|---:|---:|
| **`k4-q8-dflash2-4m-fp8` (default, Full PLE, Native `Q8_0`)** | **`v0.7.7`** (`db19c141`) | **`bench.py`** | **167.8** / 74.7 / 224.7 / 212.7 | 4,092 / 3,867 / 4,016 | 169.8 / 177.5* / 272.2 / 373.1 | **74.95 GB** (`4.19M` / 16) |
| `--profile small` (Small `nf4_row` PLE, Native `Q8_0`) | **`v0.7.7`** (`db19c141`) | **`bench.py`** | 163.9 / 77.6 / **232.6** / 219.0 | — | — | **74.95 GB** (`4.19M` / 16) |
| `k4-mxfp8-dflash2-4m-fp8` (previous `v0.7.0`, MXFP8 repack) | `v0.7.0` (`99820fc1`) | `bench.py` *(warm 6-run)* | 162.4 / 86.2 / 227.6 / 237.6 | 4,121 / 4,979 / 5,406 | 186.8 / 224.7 / 331.3 / — | 75.03 GB (`4.19M` / 16) |
| `k4-mxfp8-dflash2-4m-fp8` (previous `v0.7.0`, MXFP8 repack) | `v0.7.0` (`99820fc1`) | SparkDash *(T=0, think ON)* | 146.3 / 100.8 / 238.7 / — | 6,182 / 6,071 / 5,571 | 323.4 / 487.2 / 766.9 / 1,077.4 | 75.03 GB (`4.19M` / 16) |
| `k4-mxfp8-dflash2-2m-fp8-v066` (MXFP8 head) | `v0.6.6` (`ea686aa`) | SparkDash *(T=0, think ON)* | 133.5 / 98.7 / 217.0 / — | 4,638 / 4,526 / 4,169 | 393.0 / 486.0 / 760.1 / — | 47.85 GB (`2.09M` / 8) |
| `k4-mxfp8-mtp3-2m-fp8` (`mtp = 3`) | `v0.6.4` (`2c2d9771c`) | SparkDash *(T=0, think ON)* | 113.4 / 93.0 / 148.4 / — | 3,851 / 3,718 / 3,512 | 196.0 / 312.4 / 497.8 / — | 52.18 GB (`2.09M` / 8) |

*Note:* `bench.py` (`T=0`, `--effort off`, mixed concurrency prompts) and legacy SparkDash (`T=0`, thinking ON, structured-only concurrency prompts) are different harnesses and should not be compared directly across rows. Within identical `bench.py`, native `Q8_0` (`v0.7.7`) improves code decode (`167.8` vs. `162.4`), cuts full-vocab KL by `-26.5%` to `-40.0%`, and eliminates the legacy `mxfp8` prefill spill (`202/202` `0`-spill), while trading peak FP8-repacked dense prefill throughput (`4,016` vs. `5,406` at `128K`) for native `Q8_0` accuracy.

## Quickstart

1. Install **Tessera** `v0.7.7` or later:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Compact unified memory (recommended on GB10 for hugepage locality) and start directly from `kindlingai/recipes` (`tesserax --recipe kindling:qwen4-35b-a3b serve` automatically selects this `sm_121` 128 GB DGX Spark recipe; add `--profile small` for the `10.56 GB` Small PLE):

```bash
sudo tesserax compact-memory --force
tesserax --recipe kindling:qwen4-35b-a3b serve --host 0.0.0.0 --port 8100
```

Or fetch the recipe folder locally first:

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-spark && cd qwen4-35b-a3b-exlr8-tessera-1x-spark
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion (omitted sampling parameters automatically inherit `temperature=0.8, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.15` via `sampling_defaults = "model"`):

```bash
curl -s http://localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about local inference."}],
  "max_tokens": 2048
}'
```

To download weights manually (`k4` only, skipping `k2`, `k3`, and `k4.5`, plus the DFlash2 drafter) and run `tesserax serve` directly: note that `--model` bypasses `recipe.toml` completely, omitting both the 6 `[lower].shape` overrides and `[config."generation_config.json"]`; use `--recipe .` above for the exact measured settings:

```bash
hf download kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4 \
  --revision 73fae1d0c5861237fa3f8b046edf25f8b27bdb4f \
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
  --dtype :operand=bf16 \
  --dtype @activation=bf16 \
  --kv-dtype fp8 \
  --max-model-len 1048576 \
  --kv-cache-tokens 4194304 \
  --slots 16 \
  --max-batch-rows 4096 \
  --spec-adaptive \
  --reuse-prefix \
  --guided \
  --sampling-defaults model
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified memory, `sm_121a`)**
- **~65 GB** free local NVMe for `k4` + native `Q8_0` `dense/` + `ple/` + DFlash2 drafter (`59 GB` / `62,951,348,812 B` cold anonymous download on disk; inherited `~32.3 GB` / `~31 GiB` estimate from the 2× Spark recipe for `--profile small` — on-box small-profile `du` was not recorded)
- **Tessera** `>=0.7.7` (verified on official tagged `v0.7.7`, `db19c14181fb73b92fc6e582f2fa30cfbdebe003`)
- **Host RAM (PLE-counted):** `tesserax size` reserves `74.95 GB` (`51.50 GB` reported headroom), excluding the `40.96 GB` mmap Full PLE (`~10.54 GB` worst-case if fully resident). Under real workloads, continuous 5s monitoring measured `min MemAvailable = 29.69 GiB` across the full `v0.7.7` certification. Use `--profile small` (`10.56 GB` PLE) to free `30.40 GB` if other services share the Spark.

## Settings

| Flag / Setting | Value | Purpose |
|---|---|---|
| `manifest` | `k4` | Selects `4.00 bpw` EXLR8 routed experts via `manifests/exlr8-manifest-k4.safetensors` |
| Dense & LM head | Native `Q8_0` (checkpoint default) | Preserves native `Q8_0` dense linears and LM head from `@73fae1d0` (`-40.0%` KL vs. prior INT4 head, `202/202` `0`-spill kernels) |
| `[lower] compute` / `[lower.pins] activations` | `bf16` / `bf16` | BF16 Tensor Core compute and BF16 activations |
| `[lower].shape` | 6 entries (5 `,chip=sm_121` + `spec:suffix_max`) | `cuda_int8_g:pipe_min_rows=16` (`16..256`), `picked_trellis_decode:fc1_split_k=1` & `fc1_split_k_wide=2` (`1..64`), `picked_trellis_moe_prefill:down_acc=2` (`65..4096`), `conv_span_cuda:rtile=4` (`9..64`), and `spec:suffix_max=128` (`+10.2%` code, `+11.0%` `C=4`, `+5.8%` `C=8`/`C=16`, `+4.2%` `8K` prefill on 4-boot ABBA) |
| `kv_dtype` / `kv_cache_tokens` | `fp8` / `4194304` | `4.19M` (`4× 1M`) pooled FP8 KV across the 10 full-attention layers (`52.35 GB`) |
| `max_model_len` / `slots` / `max_batch_rows` | `1048576` / `16` / `4096` | Native `1M` context, `16` concurrent slots, full 4K prefill/verify batching |
| `[weights].extra.draft` + `spec_adaptive` | `DFlash2-exlr8-k4@ec4c13c2` + `true` | Adaptive block-8 DFlash2 speculative decoding (`72.82%` T1 accept / `3.93 tok/step`; `+43.1%` prose vs. no-drafter; beats fixed non-adaptive and `gumbel_coupled=1` on RealMark) |
| `guided` | `true` | Guided decoding / JSON schema support |
| `sampling_defaults` | `model` | Applies `T=0.8, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.15` from `[config."generation_config.json"]` when requests omit sampling params |
| `reuse_prefix` | `true` | Radix prefix cache reuse (`0.09 s` cached TTFT to `128K`; `96.43%` cached tokens on RealMark) |

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores a Layer-1 Per-Layer Embedding (PLE) n-gram table in host RAM / SSD outside GPU weights. Two pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` trade host RAM and disk footprint for a small KL delta:

| Variant | Pinned revision | PLE table size (disk & host RAM) | Delta vs. Full | Inherited 248K KL vs. BF16 (`32×1024`, `recipes#153`) | Top-1 Match |
|---|---|---:|---:|---:|---:|
| **Full PLE (BF16, default)** | `@73fae1d0` (`main`) | `40.96 GB` (`38.15 GiB`) | baseline | **`0.03168`** (`mw 0.01959`) | **`93.93%`** |
| **Small PLE (`nf4_row`, `--profile small`)** | `@d3642c14` (`small`) | `10.56 GB` (`9.83 GiB`) | **`-30.40 GB` (`-74.2%`)** | **`0.03425`** (`+0.00257`, `mw 0.02137`) | **`93.66%`** |

On a 128 GB DGX Spark this recipe uses **Full PLE by default** (`@73fae1d0`). Add **`--profile small`** to load the Small PLE (`@d3642c14`, verified on `v0.7.7` at `4.19M` KV / `16` slots: cold anonymous fetch `283 s`, `202/202` `0`-spill, ready `41.1 s`, `bench.py` PASS `163.9/77.6/232.6/219.0 tok/s`, `128K` needle PASS):

```bash
tesserax --recipe . --profile small serve --host 0.0.0.0 --port 8100
```

*Note:* For heavy tool-calling workloads, prefer the default Full BF16 PLE whenever host RAM permits; use `--profile small` when freeing `30.40 GB` of unified memory is required.

## Running with MTP-3 instead of DFlash2

The historical `v0.6.4` config used the native MTP-3 drafter in the target weights (`k4-mxfp8-mtp3-2m-fp8` in `kindling.json`). Do **not** stack `mtp` alongside `[weights].extra.draft` (Qwen4 DeltaNet slot-state rewind is incompatible with stacked MTP + DFlash2). To run standalone MTP-3 instead of DFlash2, fetch a local copy of the recipe, delete the `extra = { draft = ... }` line from `[weights]`, add `mtp = 3` under `[serve]`, and launch with `tesserax --recipe . serve --host 0.0.0.0 --port 8100`.

## Other sizes

- **2× DGX Spark (`TP=2`, `k4`, `6M` FP8 KV):** [2× DGX Spark EXLR8 `k4`](../../2x/exlr8-tessera/README.md)
- **Unquantized BF16 on DGX Spark:** [1× DGX Spark BF16 Tessera recipe](../bf16-tessera/README.md)
- **16 GB RTX GPU (`k2`):** [1× RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md)
- **24 GB RTX GPU (`k3` / `bit250` / `k2`):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md)
- **32 GB RTX GPU (`k4`):** [1× RTX 5090 (32 GB) EXLR8 `k4`](../../../rtx-5090/1x/exlr8-tessera/README.md)
- **96 GB Workstation GPU:** [1× RTX PRO 6000 EXLR8 `k4`](../../../rtx-pro-6000/1x/exlr8-tessera/README.md) · [1× RTX PRO 6000 BF16](../../../rtx-pro-6000/1x/bf16-tessera/README.md)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [16 GB Mac (`k2`)](../../../mac-16gb/1x/exlr8-tessera/README.md), [24 GB Mac mini M4 (`bit275`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32–48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64–128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-spark` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.7.7` (verified on official tagged `v0.7.7`, `db19c14181fb73b92fc6e582f2fa30cfbdebe003`; `202/202` `sm_121a` kernels OK with `0/0 B` spills on both default and `--profile small`).
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (Full PLE `73fae1d0c5861237fa3f8b046edf25f8b27bdb4f`, Small PLE `d3642c1435a1e1c5e685a44bdb01bc6bf125c853`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`).
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`).

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
