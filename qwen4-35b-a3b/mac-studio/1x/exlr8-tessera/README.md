# Qwen4-35B-A3B EXLR8 k4 on 1× Mac Studio (Apple Silicon)

![Recipe Card](docs/card.png)

Native Apple Silicon Metal 4 inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, RAM-auto-selected PLE n-gram table, FP8 vision tower, native MTP drafter, and native 1M context) in upgraded **EXLR8 `k4`** (4 bpw routed experts + native **`Q8_0`** dense/LM head, `-40.0%` KL vs prior `@161790ba`) paired with adaptive **DFlash2** speculative decoding (`@ec4c13c2`) and RAM-auto-selected KV pools (`2M` BF16 KV / `75.90 GB` on `>=192 GB` Macs; `1M` BF16 KV / `51.06 GB` on `96–128 GB` Macs; `1M` FP8 KV / `38.90 GB` + Small `10.56 GB` `nf4_row` PLE on `64 GB` Macs) using [Tessera](https://github.com/kindlingai/tessera) (`tesserax >=0.7.7`).

## Results

Measured `2026-12-14` on **1× Mac Studio (Apple M5 Ultra, `applegpu_g17d`, 80-core GPU, Metal 4 `tensor_ops`, 256 GB unified / 240 GiB Metal working set, 1,228 GB/s, macOS 27.2)** with official **`tesserax v0.7.7`** (`db19c1418`), `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` (`@73fae1d0` Full BF16 PLE; `@d3642c14` Small `nf4_row` PLE fallback on 64 GB Macs), and `kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4` (`@ec4c13c2`):

| Mode | Warm boot | Decode C=1 (code / prose / struct / count) | Concurrency (C=1 / C=2 / C=4 / C=8) | Cold prefill (8K / 32K / 128K) | Cached TTFT (8K / 32K / 128K) | Metal `size` |
|---|---:|---|---|---|---|---:|
| **Default (`full-2m` auto `>=192 GB`, DFlash2, `2M` BF16 KV)** | `11.7 s` | **`263.6 / 124.8 / 349.8 / 336.3 tok/s`** | **`125.9* / 217.9 / 242.8* / 262.4 tok/s`** | **`3,986 / 4,034 / 4,036 tok/s`** | `0.11 / 0.11 / 0.18 s` | `75.90 GB` |
| **`--profile full` (auto `96–128 GB`, DFlash2, `1M` BF16 KV)** | `—` | Sized (`51.06 GB` Metal + `40.96 GB` PLE) | — | — | — | `51.06 GB` |
| **`--profile small` (default `64 GB`, `nf4_row` PLE, DFlash2, `1M` FP8 KV)** | `20.3 s` (cold pull) | Fits 64 GB Macs (`38.90 GB` + `10.56 GB` PLE) | — | — | — | `38.90 GB` |
| **`--profile mtp` (single-repo MTP-3, Full PLE, `1M` BF16 KV)** | `39.4 s` | `187.2 / 120.0 / 207.8 / 207.4 tok/s` | `147.5 / 218.9 / 209.3* / 256.7* tok/s` | `3,757 / 4,022 / 3,786 tok/s` | `0.11 / 0.17 / 0.18 s` | `52.93 GB` |
| **`--profile mtp-small` (single-repo MTP-3, Small PLE, `1M` FP8 KV)** | `—` | Single-repo MTP-3 for 64 GB Macs | — | — | — | `39.65 GB` |
| **`--profile nodraft` (single-repo undrafted, Full PLE, `1M` BF16 KV)** | `17.8 s` | `79.3 / 79.6 / 80.4 / 80.9 tok/s` | `80.3* / 148.3 / 236.0 / 365.3 tok/s` | `3,959 / 4,259 / 4,010 tok/s` | `0.11 / 0.16 / 0.17 s` | `48.54 GB` |

*\*In `bench.py` concurrency, 1 `512`-token code stream (`252.1 tok/s` at `C=1` and `83.2 tok/s` at `C=4` on `full-2m`; 1 stream each at `C=4`/`C=8` on `mtp`; `80.5 tok/s` at `C=1` on `nodraft`) emitted a reproducible mid-stream `U+FFFD` inside `U+2500` box-drawing characters and was excluded from `bench.py`'s aggregate mean (zero HTTP errors; official BF16 hit the same `U+FFFD` box-drawing char in the decode stage only, with `0` concurrency streams excluded).*

- **Speculative acceptance (`/metrics`, formula `mean tok/step = (spec_accepted_tokens_total / spec_verify_steps_total) + 1`):** DFlash2 accepted **`76.03%`** (`23,778/31,275`, **`3.36 tok/step`** across `10,056` verify steps) during `bench.py` (`51.86%` during RealMark at `T=0.7`), lifting C=1 decode **`+158%` code / `+23.7%` prose / `+242%` structured / `+232%` counting** over the prior `main` undrafted baseline (`102.2/100.9/102.3/101.3`) and **`+57%` prose** over undrafted `79.6 tok/s`. Native MTP-3 accepted **`79.60%`** (`20,828/26,165`, **`3.16 tok/step`** across `9,663` verify steps).
- **Trade-offs vs prior `main` recipe (`@161790ba` undrafted default):** Upgrading dense/LM-head weights to native `Q8_0` (`-40.0%` KL) reduces single-stream `--profile nodraft` speed by `-22%` vs the prior `main` undrafted baseline (`79.3/79.6/80.4` vs `102.2/100.9/102.3 tok/s`), and enabling adaptive DFlash2 by default regresses high-concurrency batch throughput vs `main`'s undrafted default (`C=4`: `284.3 -> 242.8 tok/s` [`-15%`]; `C=8`: `390.9 -> 262.4 tok/s` [`-33%`]). **Use `--profile nodraft` for high-concurrency batch serving** (`365.3 tok/s` at `C=8`).
- **Post-prefill decode:** `95.0 tok/s` @ 8K, `87.4 tok/s` @ 32K, `58.9 tok/s` @ 128K (`98.8 / 86.9 / 69.5 tok/s` with `--profile mtp`; `72.6 / 67.0 / 55.6 tok/s` with `--profile nodraft`).
- **Quantization quality (inherited weights-bundle 248K-vocab FP64 KL vs BF16, `32×1024`):** Upgraded `@73fae1d0` Full `k4` (native `Q8_0` dense & LM head, omitting `--head-dtype q4_0`) measures **`0.03168` KL** (`93.93%` top-1) — **`-40.0%` lower KL** than prior `@161790ba` (`0.05277`); Small `@d3642c14` measures **`0.03425` KL** (measured on CUDA `v0.7.4` for identical weights).
- **Correctness & Tiers 0–5 verification (`v0.7.7`):**
  - **SparkDash (`bench.py` `6ea97ff`, `--runs 6 --effort off`):** `smoke` **`14/14` PASS**, `128K` needle (`131,103` tokens) **PASS**, `Count-200` **`3/3` clean PASS**, stateful prefix cache **`474/475` PASS** (plus 1 reproducible `U+FFFD` inside `U+2500` box-drawing chars on the greedy Red-Black tree code prompt and 1 outlier structured run 6).
  - **Tier 3 Sampling (`sampling-sweep.py --preset qwen4`, 17 configs):** `4/17` PASS; **`t=0.7 top_p=0.95 top_k=20 min_p=0.1` won at `1.0000`** (`100.0%` pass, `100.0%` JSON, `0.0%` loops/truncation/think errors), locking split `temperature = 0.7`, `think_temperature = 1.0`, `top_p = 0.95`, `top_k = 20`, `min_p = 0.1`.
  - **Tier 4 Coding-Agent Harness (`recipe-harness-tests` `c822f22`, `macos-sandbox-exec`):** **`110/110` (`100%`) tasks OK**, `0` server/wire/SSE/JSON/parser/loop errors — `raw:all` **`33/33` PASS** (`0` hard errors); Core 5 **`77/77` tasks OK, protocol `44/77`** (`pi:all` **`33/33` PASS**, `claude-code` **`11/11` PASS**; all `33` non-passing `codex`/`opencode`/`hermes` cases are OS-blocked client telemetry egress [`106` attempts], plus `9` model-side `codex` `unknown_tool_name 'exec'` calls on `strict_schema_tools` that recovered; `dsh` not installed).
  - **Tier 5 Vision, Stability Soak & Cold Anon HF Pull:** Vision **`3/3` PASS** (OCR `"m5-studio-77"` `0.94 s`, shapes/colors `0.18 s`, bar chart `"B"` `0.19 s`); 5-min `C=2` multi-turn soak **`209` requests, `53,459` tokens, `177.2 agg tok/s`, `0` errors, `0` loops, `0.0 MB` swap delta, RSS `53.87 -> 52.68 GB`**; cold anonymous HF pull (`--profile small`, empty `HOME`, zero `HF_TOKEN`) **PASS** (`30 GB`, `223 s` anon fetch + `20.3 s` cold boot ready [`26 s` wall to first HTTP reply = `249 s` total], live reply `"OK"`).
- **RealMark RIPAL (`kindlingai/realmark` `9ee7e1f`, `C=1, 2, 4 --probe`, `tesserax v0.7.7`, server-default `T=0.7 / min_p=0.10`, `enable_thinking: false`):** **`2,306.3` Grade `B`** (**`+24.9` pts & `B- -> B`** vs `v0.6.6` `2,281.4 B-`, `48/48` tasks completed, `0` API errors, `96.10%` overall prefix cache hits [`14,187,697/14,763,192` across 186 completions; `99.44%` run-only across 144 completions], `100%` probe cache hit [`12/12`, `70,854/70,920` in `0.12 s`], **`4,223 t/s` `C=1` prefill floor**, `4,067 t/s` probe prefill, `0.10 s` idle TTFT): `C=1` **`2,016.8`** (**`91.0 t/s` dec**, `2,440 t/s` pf, `101K` ctx, **`88% B+`**), `C=2` **`2,312.4`** (`129.4 t/s` agg, `3,189 t/s` pf, `174K` ctx, **`86.3% B`**), `C=4` **`2,630.3`** (`167.2 t/s` agg, `3,578.9 t/s` pf, `320K` ctx, **`86.4% B`**).

## Quickstart

1. Install **Tessera** (`tesserax-darwin-arm64`, **`>=v0.7.7`**):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Fetch this recipe and start the server (`tesserax` auto-selects `full-2m` [`2M` BF16 KV + Full BF16 PLE] on `>=192 GB` Macs, `full` [`1M` BF16 KV + Full BF16 PLE] on `96–128 GB` Macs, or `small` [`1M` FP8 KV + Small `nf4_row` PLE] on `64 GB` Macs):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-mac-studio && cd qwen4-35b-a3b-exlr8-tessera-1x-mac-studio
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

For single-repo serving without DFlash2, use `--profile mtp` (`--profile mtp-small` on 64 GB Macs) or `--profile nodraft` (`365.3 tok/s` at `C=8`). Note that macOS defaults to `ulimit -n 256`; raise the soft open-file limit before launching `--profile mtp` or `--profile mtp-small` (128 PLE shards + 40 expert layers + MTP shards):

```bash
ulimit -n 8192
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

- **1× Apple Silicon Mac with 64 GB, 96 GB, 128 GB, 192 GB, or 256 GB unified memory** (Mac Studio M2/M3/M4/M5 Max or Ultra; MacBook Pro 64–128 GB)
- **~35 GB** free internal Apple NVMe SSD on 64 GB Macs (`small` `@d3642c14` + `405 MB` DFlash2), or **~65 GB** free on `>=96 GB` Macs (`full`/`full-2m` `@73fae1d0` + `405 MB` DFlash2)
- **Tessera** (`tesserax-darwin-arm64`, `>=0.7.7`)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `[lower] compute` | `bf16` | Activates zero-SMEM Metal 4 `matmul2d` (`tensor_mm_metal`) and grouped MoE prefill (`3,986–4,036 tok/s`) |
| `[lower] shape` | `lanes_metal:wide_single=1, wide_simds=4 (rows=1)` | Saturates 80 M5 Ultra GPU cores on single-row dense projections (chip-scoped to `applegpu_g17d`) |
| `[lower] shape` | `picked_trellis_metal:group_min_rows=128`, `dec_splits=8 (rows=1)` / `2 (rows=2..16)` | Chip-scoped `applegpu_g17d` tuning: keeps DFlash2 `C=1` verify (`site.rows = m * top_k = 64`) on direct `tm_pickmix` (`+9–11%` decode over `64`) |
| `[lower] shape` | `metal_replay:first_chunk=8, next_chunk=64 (rows=1..64)` | Scoped to decode/verify batch sizes on `applegpu_g17d` so cold prefill stays untouched (`+9–15%` combined decode win) |
| `--manifest` | `k4` | Selects calibrated 4 bpw EXLR8 `k4` routed experts alongside native `Q8_0` dense & LM head (`-40.0%` KL vs prior `@161790ba` with `q4_0` head) |
| `--kv-dtype` | `bf16` (`full-2m`/`full`/`mtp`/`nodraft`), `fp8` (`small`/`mtp-small`) | Native Metal BF16 paged KV on `>=96 GB` Macs; FP8 KV on 64 GB Macs (`38.90 GB` total) |
| `--max-model-len` / `--kv-cache-tokens` | `1048576` / `2097152` (`full-2m`) or `1048576` (`full`/`small`) | Full native 1M context window (`8` slots); `2M` pool auto-selected on `>=192 GB` Macs |
| `--draft` + `--spec-adaptive` | `DFlash2-exlr8-k4@ec4c13c2` | Adaptive block-8 speculative decoding (`263.6/124.8/349.8 tok/s`, `76.03%` accept); default `spec:suffix_max=15` kept (`128` regressed Metal) |
| `--max-batch-rows` / `--no-host-embed` / `--guided` | `2048` / enabled / enabled | Metal 4 prefill chunk size, GPU-resident embeddings, and structured-output grammar support |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes (`0.11–0.18 s` warm TTFT up to 128K; `96.10%` RealMark cache hit rate) |
| `--sampling-defaults` | `model` | Applies verified `[config."generation_config.json"]` (`T=0.7`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.10`) when requests omit sampling params |

For long multi-turn sessions, pass `"chat_template_kwargs": {"preserve_thinking": false}` per request to avoid multi-turn `<think>` prompt bloat. For `presence_penalty`, upstream Qwen4 recommends `0.0` in thinking mode and `1.5` in non-thinking mode; if you hit repetition or overthinking spirals, raise `"presence_penalty"` (in `0–2`) per request, noting upstream's caveat that higher values can occasionally cause language mixing or a slight quality drop.

## Built-in profiles & Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores a large Layer-1 Per-Layer Embedding (PLE) n-gram table in host RAM / SSD. Two pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` (both with upgraded native `Q8_0` dense/head & FP8 vision) trade host RAM/disk footprint against tool-calling accuracy:

| Profile | Auto-selected on | PLE revision & size | KV pool & dtype | Speculative mode | Metal `size` |
|---|---|---|---|---|---:|
| **`full-2m`** | `>=192 GB` Macs (`min_host_gib=176, min_vram_gib=136`) | Full BF16 `@73fae1d0` (`40.96 GB`) | `2M` BF16 KV | Adaptive DFlash2 | `75.90 GB` |
| **`full`** | `96–128 GB` Macs (`min_host_gib=88, min_vram_gib=64`) | Full BF16 `@73fae1d0` (`40.96 GB`) | `1M` BF16 KV | Adaptive DFlash2 | `51.06 GB` |
| **`small`** | Default fallback (`64 GB` Macs) | Small `nf4_row` `@d3642c14` (`10.56 GB`) | `1M` FP8 KV | Adaptive DFlash2 | `38.90 GB` |
| **`mtp`** | Explicit (`--profile mtp`; set `ulimit -n 8192`) | Full BF16 `@73fae1d0` (`40.96 GB`) | `1M` BF16 KV | Single-repo MTP-3 | `52.93 GB` |
| **`mtp-small`** | Explicit (`--profile mtp-small`; set `ulimit -n 8192`) | Small `nf4_row` `@d3642c14` (`10.56 GB`) | `1M` FP8 KV | Single-repo MTP-3 | `39.65 GB` |
| **`nodraft`** | Explicit (`--profile nodraft`) | Full BF16 `@73fae1d0` (`40.96 GB`) | `1M` BF16 KV | Undrafted (`365.3` @ C=8) | `48.54 GB` |

Prefer Full BF16 PLE (`full-2m` / `full` / `mtp` / `nodraft`, `0.03168` KL) whenever unified memory is `>=96 GB`: in three-way agentic tool evaluations, `nf4_row` PLE (`@d3642c14`, `0.03425` KL) raised hallucinated tool-argument count `4.5×` compared to BF16 PLE (`233/826` [`28.2%`] vs `52/704` [`7.4%`]), making `small` best suited specifically to 64 GB Macs where RAM headroom is required. All benchmark numbers above were measured on Full BF16 PLE (`@73fae1d0`); `--profile small` was additionally verified via cold anonymous HF pull and live inference.

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× Mac Studio (Apple M5 Ultra)](docs/realmark.png)

Measured `2026-12-14` on the locked default recipe (`tesserax v0.7.7` `db19c1418`, upgraded EXLR8 `k4` `@73fae1d0` with native `Q8_0` dense/head and Full BF16 PLE, adaptive DFlash2 `@ec4c13c2`, auto-selected `full-2m` `2M` BF16 KV, `8` slots, `reuse_prefix = true`, `T=0.7 / min_p=0.10`, Apple M5 Ultra 256 GB) with `kindlingai/realmark` (`9ee7e1f`, `--lanes 1 2 4 --probe`, server-default temperature, `enable_thinking: false`): **RIPAL `2,306.3` Grade `B`** (`48/48` tasks completed across `C=1`, `C=2`, and `C=4`, `0` API errors, `96.10%` overall prefix cache hits [`14,187,697/14,763,192` prompt tokens across 186 completions; `99.44%` run-only across 144 completions], `100%` probe cache hit [`12/12`, `70,854/70,920` in `0.12 s`], **`4,223 t/s` `C=1` prefill floor**, `4,067 t/s` probe prefill, `0.10 s` idle TTFT).

## Other sizes

- **128–256 GB Mac Studio (Official BF16):** [1× Mac Studio Official BF16](../bf16-tessera/README.md) (`99.80–124.65 GB`, DFlash2, `1M`/`2M` BF16 KV, `248.6/124.2/341.2 tok/s`, RealMark `2,335.0 B+`)
- **24 GB Apple Silicon (`bit275`):** [1× Mac mini (M4) EXLR8 `bit275`](../../../mac-mini-m4/1x/exlr8-tessera/README.md) (`18.95 GB`, DFlash2, 128K FP8 KV, 2 slots)
- **32–48 GB Apple Silicon (`k3`):** [1× Mac mini (M4 Pro) EXLR8 `k3`](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md) (`22.80 GB`, 256K FP8 KV, optional `--mtp 2`)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`4M` FP8 KV, 16 slots)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-mac-studio` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) **`v0.7.7`** (`db19c14181fb73b92fc6e582f2fa30cfbdebe003`, `tesserax-darwin-arm64`)
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`73fae1d0c5861237fa3f8b046edf25f8b27bdb4f` auto-selected Full BF16 PLE on `>=96 GB` Macs; `d3642c1435a1e1c5e685a44bdb01bc6bf125c853` default fallback Small `nf4_row` PLE on 64 GB Macs) + DFlash2 drafter [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
