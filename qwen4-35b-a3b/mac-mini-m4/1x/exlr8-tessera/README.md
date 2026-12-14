# Qwen4-35B-A3B EXLR8 bit275 on 1× Mac mini (M4)

![Recipe Card](docs/card.png)

Native Apple Silicon Metal inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 10.56 GB `nf4_row` PLE n-gram table by default via `@d3642c14` with optional 40.96 GB BF16 PLE via `--profile full`, and FP8 vision tower) in calibrated **EXLR8 `bit275`** (`2.75 bpw` mixed `k2`/`k3` `mul1` routed experts, native `Q8_0` dense/vocab/LM head, BF16 compute, and adaptive **DFlash2** speculative decoding) sized and certified for **24 GB Apple Silicon Macs** (Mac mini M4, MacBook Air/Pro 24 GB) with [Tessera](https://github.com/kindlingai/tessera) `v0.7.7`.

## Results

Measured `2026-12-13` on a physical **24 GB Apple M4 Mac mini** (`applegpu_g16g`, 10-core GPU, `19.07 GB` recommended Metal working set, macOS 26.6.2) with official release **`tesserax v0.7.7`** (`db19c1418`, `aarch64-macos`) on the locked `recipe.toml` (`bit275` + DFlash2 + `compute = "bf16"` + `128K` FP8 KV, `2` slots, `max_batch_rows = 1024`, Small `10.56 GB` `nf4_row` PLE `@d3642c14`):

### Single-stream decode (`bench.py` `6ea97ff`, `T=0`, 6 runs, 95% CI)

| Workload | tok/s (95% CI) | Median TTFT |
|---|---:|---:|
| **Code** | **65.6** (60.4–72.1) | 486 ms |
| **Prose** | **33.0** (32.1–34.0) | 507 ms |
| **Structured** | **86.8** (83.6–89.4) | 523 ms |
| **Counting** *(extra)* | **82.8** (82.1–83.4) | 516 ms |

- **Speculative acceptance (`/metrics` delta across `bench.py`):** **`77.93%`** (`16,932 / 21,728` draft tokens accepted across `4,881` verify steps = `4.47 tok/step`).
- **4-boot interleaved ABBA (`compute = "bf16"` vs exact `f32`, 2 boots/arm, `--quick --runs 2`):** clear gains on code **`+6.57%`** (`70.35` vs `66.01`), `C=1` **`+6.78%`** (`51.44` vs `48.17`), and `C=2` **`+4.20%`** (`71.19` vs `68.32`), plus a marginal prose edge **`+2.03%`** (`34.06` vs `33.38`; boot-mean ranges separated by `0.03 tok/s`).

### Concurrency & cold prefill (`bench.py` `6ea97ff`)

| Concurrency | Aggregate tok/s | Per-stream tok/s | TTFT p50 | Failed |
|---:|---:|---:|---:|---:|
| `C=1` | **45.7** | 49.5 | 0.520 s | 0 |
| `C=2` | **66.8** | 39.1 | 0.928 s | 0 |

| Prompt length | Cold prefill tok/s | Cold TTFT | Cached TTFT | Decode after prefill |
|---:|---:|---:|---:|---:|
| **8K** (`8,205` tok) | **323** | 25.41 s | **0.39 s** (`8,141` cached) | 27.3 tok/s |
| **32K** (`32,783` tok) | **322** | 101.80 s | **0.42 s** (`32,719` cached) | 29.4 tok/s |
| **124K needle** (`123,961` tok) | **306.5** | 404.44 s | — | **PASS** (15.1% depth) |

### Quality, memory & end-to-end verification

- **Memory fit (`tesserax v0.7.7 size`, Metal):** **`18.95 GB`** (`18,951,249,920 B`: `15.82 GB` weights, `1.81 GB` FP8 KV at `128K`, `0.77 GB` scratch, `0.54 GB` load copy) <= `19.07 GB` M4 working set (`+118 MB` static headroom, `fits=true`). At boot, the paged KV pool starts at `32,768` rows (`peak_device_used = 17.08 GB`, **`+1.99 GB`** live headroom) and expands on demand up to `131,072` rows (observed in server logs: `32,768 → 65,536 → 131,072` and `32,768 → 70,976 → 131,072`).
- **Official RealMark (`ripal.py` `9ee7e1f`, `C=1 --probe`, `enable_thinking: false`, server-default `T=0.8`):** **`810.2 C`** (`27.0` tok/s decode, `260.7` tok/s prefill, `98.5K` peak context, `73.2%` match — `7` distractor lookup misses at half credit, major word corruption on `L1/T2` `55%` and `L1/T10` `58%`; `16/16` tasks done, `0` API errors, **`99.54%`** cached tokens `4.17M / 4.19M`, `47.53%` spec accept). Probe: `14/14` API checks, `16/16` idle (`0.49 s` before / `0.50 s` after), `19/19` prefill up to `103K` (`327 t/s + 0.38 s`), `12/12` prefix cache (`100%` hit, `0.65 s` at `70.9K`), `C=1` prefill floor `284 t/s + 0.28 s`. *(RealMark `C=2` requires `2 × 70.8K = 141.6K` active KV, exceeding the `128K` default KV pool; use `--profile ctx256k` for multi-slot long-context workloads.)*
- **Correctness & sampling:** `bench.py` smoke `14/14` PASS, `Count-200` `3/3` clean, prompt cache `444/445` (`0.062 s`), `0` suspect replies (`T=0` hash `6e7709a6d6d8`), `124K` salted needle recall PASS (`123,961` prompt tokens at `15.1%` depth). `sampling-sweep.py --preset qwen4` (`17` profiles, `11/17` PASS) had a 3-way tie at `1.0000` composite (`T=0.6/min_p=0.05`, `T=0.8/min_p=0.05`, and tool-selected winner `T=1.0/min_p=0.1`); we locked `T=0.8, top_p=0.95, top_k=20, min_p=0.05` (`100%` pass/JSON, `0%` loops/truncation/thinking errors) for tighter coding/non-thinking determinism matching sibling Qwen4 EXLR8 defaults.
- **Inherited HF weights-bundle KL vs BF16 (`V = 248,320`, `Qwen/Qwen4-35B-A3B@c06f0c19`):** `bit275` (`2.75 bpw`) was not separately KL-measured on Metal with FP8 KV; it sits between the published `@small` (`10.56 GB` `nf4_row` PLE, BF16-dense reference) `bit250` (`WikiText 0.11099`, `H2H 0.12483` / `87.74%` top-1, `Final 0.25071`) and `k3` (`WikiText 0.07073`, `H2H 0.09175` / `89.95%` top-1, `Final 0.17075`). Published `@small` `k2` (`--profile compact` / `--profile ctx256k`): `WikiText 0.17493`, `H2H 0.16956` (`85.25%`), `Final 0.35597`.
- **Coding-agent harness matrix (`recipe-harness-tests` `c822f22`, `macos-sandbox-exec`):** **`109/110` (`99.1%`) tasks OK** (task gate PASS), **`0`** server/wire/SSE/tool-JSON/parser/loop errors (harness protocol gate FAIL due to `167` client-side egress attempts blocked by OS sandbox on `codex`/`hermes`/`opencode` only) — `raw:all` `33/33` PASS, `pi:all` `33/33` PASS, `claude-code` `11/11` PASS, `codex` `11/11` OK, `hermes` `11/11` OK, `opencode` `10/11` OK (`forced_long_context` timed out at `360 s` because two concurrent `~54K` cold prefills — title generator + main turn — exhausted the cap before client cancel, with `0` wire errors; `dsh` not installed).
- **Multimodal, soak & cold pull:** Vision parity **`3/3` PASS** (OCR `M4-BIT275-77`, color geometry, bar chart `B`, `2.06–2.30 s`); 5-min `C=2` stability soak **PASS** (`71` reqs, `15,537` tokens, `46.7` agg tok/s over `332.9 s`, `0` loops, `0` errors, `-120.0 MB` swap delta); `--profile compact` & `--profile ctx256k` live chat smokes **PASS**; cold anonymous HF pull (empty `HOME`, zero `HF_TOKEN`) **PASS** (`29 GB` on disk, `22.0 s` cold boot).

## Quickstart

1. Install **Tessera** `v0.7.7` or later (Apple Silicon Metal is the default macOS backend; `v0.7.7+` is required for the updated `Q8_0` dense/vocab + FP8 Vision weights and tuned Metal lowering):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Fetch this recipe and start the server (`tesserax` downloads only the `bit275` experts, shared `Q8_0` `dense/`, Small `10.56 GB` `nf4_row` `ple/`, and DFlash2 drafter — `29 GB` total on internal SSD):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-mac-mini-m4 && cd qwen4-35b-a3b-exlr8-tessera-1x-mac-mini-m4
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

Or let Tessera select the matching Apple Silicon RAM tier automatically from `kindlingai/recipes`:

```bash
tesserax --recipe kindling:qwen4-35b-a3b serve --host 0.0.0.0 --port 8100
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

- **1× Apple Silicon Mac with 24 GB unified memory** (certified on Mac mini M4; also fits 24 GB MacBook Air/Pro; Tessera's Metal planner checks `msl_bfloat` capability for `compute = "bf16"` — not tested on M2 hardware)
- **>= 32 GB** free space on fast internal Apple NVMe SSD (`29 GB` fetched for default `bit275` + Small `10.56 GB` `nf4_row` PLE + DFlash2; `~60 GB` free for `--profile full` with `40.96 GB` BF16 PLE)
- **Tessera** `v0.7.7` or later (`tesserax-darwin-arm64`)

## Settings

| Setting (`recipe.toml`) | Value | Purpose |
|---|---|---|
| `weights.hf` | `@d3642c14` | Small `10.56 GB` `nf4_row` PLE edition with native `Q8_0` dense/vocab/LM head & FP8 Vision (`-3.30 GB` vs prior BF16-dense build) |
| `weights.extra.draft` | `@ec4c13c2` | Adaptive DFlash2 speculative drafter (`77.93%` accept on `bench.py`) |
| `lower.compute` | `bf16` | BF16 Metal activations (`+4.2%` to `+6.8%` code/concurrency and marginal `+2.0%` prose ABBA win vs `f32`) |
| `serve.manifest` | `bit275` | `2.75 bpw` mixed `k2`/`k3` `mul1` routed experts (`11.08 GB`) |
| `serve.kv_dtype` | `fp8` | Native Metal FP8 paged KV cache (`1.81 GB` at `128K` tokens; boots at `32K` rows and expands on demand to `131K`) |
| `serve.max_model_len` | `131072` | `128K` context window (`124K` salted needle verified) |
| `serve.kv_cache_tokens` | `131072` | `128K` pooled FP8 KV keeping static need at `18.95 GB` (`17.08 GB` at boot) |
| `serve.slots` | `2` | Up to 2 concurrent streams (`66.8` agg tok/s at `C=2`) |
| `serve.max_batch_rows` | `1024` | Metal prefill chunk size delivering `322–323 tok/s` cold prefill (`0.77 GB` scratch) |
| `serve.spec_adaptive` | `true` | Dynamically adjusts speculative draft depth by workload acceptance |
| `serve.reuse_prefix` | `true` | Prefix KV reuse (`0.39–0.42 s` cached TTFT to `32K`; `99.54%` hit rate in RealMark) |
| `serve.guided` | `true` | Enables grammar/JSON-schema guided decoding |
| `serve.sampling_defaults` | `model` | Loads verified `T=0.8, top_p=0.95, top_k=20, min_p=0.05` defaults (`0%` loops, `100%` JSON) |

## Profiles

All optional profiles run directly via `--profile <name>` on the same recipe folder:

| Profile | Manifest / PLE | Context & KV | Slots | `tesserax size` need | Headroom (vs 19.07 GB) | Best for |
|---|---|---|---:|---:|---:|---|
| *(default)* | `bit275` · Small `nf4_row` PLE (`@d3642c14`) | `128K` FP8 KV | 2 | **18.95 GB** (`17.08 GB` boot) | `+118 MB` static (`+1.99 GB` boot) | Highest quality & speed on dedicated 24 GB Mac |
| `--profile compact` | `k2` · Small `nf4_row` PLE (`@d3642c14`) | `128K` FP8 KV | 2 | **15.93 GB** | **`+3.14 GB`** | Heavy desktop multitasking alongside local inference |
| `--profile ctx256k` | `k2` · Small `nf4_row` PLE (`@d3642c14`) | `256K` FP8 KV | 4 | **17.68 GB** | **`+1.39 GB`** | Multi-slot long-context / parallel coding agents |
| `--profile full` | `bit275` · Full `40.96 GB` BF16 PLE (`@73fae1d0`) | `128K` FP8 KV | 2 | **18.95 GB** *(sized, not boot-smoked)* | `+118 MB` static | Maximum PLE fidelity (`+30.40 GB` NVMe SSD) |

```bash
# Extra desktop headroom (+3.14 GB)
tesserax --recipe . --profile compact serve --host 0.0.0.0 --port 8100

# 256K context & 4 concurrent slots inside 24 GB unified memory
tesserax --recipe . --profile ctx256k serve --host 0.0.0.0 --port 8100

# Full 40.96 GB BF16 PLE table (streams from internal NVMe)
tesserax --recipe . --profile full serve --host 0.0.0.0 --port 8100
```

## Apple Silicon RAM tiers and PLE storage

On Apple Silicon, `tesserax --recipe kindling:qwen4-35b-a3b` picks the largest EXLR8 tier that fits macOS's `recommendedMaxWorkingSetSize`:

| Unified RAM | Metal working set | Auto-selected tier | `tesserax size` need | PLE placement |
|---:|---:|---|---:|---|
| 16 GB | ~11.5 GB | **`k2` (`INT4_G32`)** (`mac-16gb`) | 11.06 GB (`64K`, 2 slots, text-only) | Streamed on demand from internal NVMe |
| 24 GB | ~19.1 GB | **`bit275`** (`mac-mini-m4`) | 18.95 GB (`128K`, 2 slots, DFlash2) | Streamed on demand from internal NVMe |
| 32 / 36 / 48 GB | ~26.8–38.6 GB | **`k3`** (`mac-mini-m4-pro`) | 21.28 GB (`256K`, 4 slots) | Partial OS page cache + internal NVMe |
| 64 / 96 / 128 GB | ~51.5–103.1 GB | **`k4`** (`mac-studio`) | 49.83 GB (`1M`, 8 slots) | Hot OS page cache (100% RAM-resident on 96–128 GB) |

Keep the weights cache on fast internal Apple SSD rather than an external USB drive so Layer-1 PLE n-gram lookups stay low-latency.

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores a large Layer-1 Per-Layer Embedding (PLE) n-gram table outside GPU VRAM. Two pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` share bit-for-bit identical GPU weights (`Q8_0` dense/vocab/LM head, FP8 Vision, all 11 EXLR8 manifests) while trading disk/host footprint against a small KL delta with `0 B` GPU VRAM change:

| Variant | Pinned revision | PLE table size (disk & host RAM) | Delta vs Full | GPU VRAM delta | Published `k3` KL vs BF16 (`WikiText` / `H2H` / `Final`) | Min `tesserax` |
|---|---|---:|---:|---:|---|---|
| **Full PLE (BF16)** | `@73fae1d0` (`main`) | `40.96 GB` (`38.15 GiB`) | baseline | `0 B` | `0.06917` / `0.08787` / `0.16579` *(Q8_0 dense)* | `>=0.7.7` |
| **Small PLE (`nf4_row`)** | `@d3642c14` (`small`) | `10.56 GB` (`9.83 GiB`) | **`-30.40 GB` (`-74.2%`)** | **`0 B`** | `0.07073` / `0.09175` / `0.17075` *(BF16 dense ref)* | `>=0.7.7` |

This 24 GB Mac recipe defaults to **Small PLE (`@d3642c14`)** and was benchmarked end-to-end on that default; pass `--profile full` to use the `40.96 GB` BF16 PLE table (`@73fae1d0`).

## Other sizes

- **16 GB Apple Silicon (`k2`, text-only):** [1× Apple Silicon Mac (16 GB) EXLR8 `k2`](../../../mac-16gb/1x/exlr8-tessera/README.md) (`11.06 GB`, 64K FP8 KV)
- **32–48 GB Apple Silicon (`k3`):** [1× Mac mini (M4 Pro) EXLR8 `k3`](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md) (`21.28 GB`, 256K FP8 KV)
- **64–256 GB Apple Silicon (`k4`):** [1× Mac Studio EXLR8 `k4`](../../../mac-studio/1x/exlr8-tessera/README.md) (`49.83 GB`, 1M ctx / 1M BF16 KV)
- **AMD Strix Halo (`k4`, ROCm):** [1× Strix Halo EXLR8 `k4`](../../../strix-halo/1x/exlr8-tessera/README.md) (`50.50 GB`, 2M FP8 KV)
- **NVIDIA RTX GPUs (`k2` / `k3` / `k4`):** [16 GB RTX 4080 (`k2`)](../../../rtx-4080/1x/exlr8-tessera/README.md), [24 GB RTX 3090 (`bit250`)](../../../rtx-3090/1x/exlr8-tessera/README.md), [32 GB RTX 5090 (`k4`)](../../../rtx-5090/1x/exlr8-tessera/README.md), [96 GB RTX PRO 6000 (`k4`)](../../../rtx-pro-6000/1x/exlr8-tessera/README.md)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) / [2× DGX Spark EXLR8 `k4`](../../../dgx-spark/2x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-mac-mini-m4` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.7.7` (`tesserax-darwin-arm64`; certified on official release `v0.7.7` `db19c14181fb73b92fc6e582f2fa30cfbdebe003`)
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`d3642c1435a1e1c5e685a44bdb01bc6bf125c853` default Small `nf4_row` PLE; `73fae1d0c5861237fa3f8b046edf25f8b27bdb4f` via `--profile full`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
