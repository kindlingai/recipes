# Qwen4-35B-A3B Official BF16 on 1× Mac Studio (Apple Silicon)

![Recipe Card](docs/card.png)

Native Apple Silicon Metal 4 inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 40.96 GB host-resident PLE n-gram table, BF16 vision tower, native MTP drafter, and native 1M context) directly from official **BF16** weights (`@c93e56b8`, `99.3%` pure BF16 transformer/MoE/vision + load-time MXFP8 unembed head) paired with adaptive **DFlash2** speculative decoding (`@ec4c13c2`) and RAM-auto-selected BF16 KV pools (`2M` tokens / `124.65 GB` on `>=192 GB` Macs; `1M` tokens / `99.80 GB` on `128 GB` Macs) using [Tessera](https://github.com/kindlingai/tessera) (`tesserax >=0.7.7`).

## Results

Measured `2026-12-14` on **1× Mac Studio (Apple M5 Ultra, `applegpu_g17d`, 80-core GPU, Metal 4 `tensor_ops`, 256 GB unified / 240 GiB Metal working set, 1,228 GB/s, macOS 27.2)** with official **`tesserax v0.7.7`** (`db19c1418`), official `Qwen/Qwen4-35B-A3B` (`@c93e56b8`), and `kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4` (`@ec4c13c2`):

| Mode | Warm boot | Decode C=1 (code / prose / struct / count) | Concurrency (C=1 / C=2 / C=4 / C=8) | Cold prefill (8K / 32K / 128K) | Cached TTFT (8K / 32K / 128K) | Metal `size` |
|---|---:|---|---|---|---|---:|
| **Default (`kv2m` auto >=192 GB, DFlash2, `2M` BF16 KV)** | `16.4 s` | **`248.6 / 124.2 / 341.2 / 320.6 tok/s`** | **`178.7 / 251.1 / 277.6 / 339.7 tok/s`** | **`4,339 / 4,335 / 4,312 tok/s`** | `0.09 / 0.09 / 0.15 s` | `124.65 GB` |
| **`--profile kv1m` (default 128 GB, DFlash2, `1M` BF16 KV)†** | `—` | Not rerun separately | Not rerun separately | `2,994 / 4,596 / 4,323 tok/s` | `0.09 / 0.13 / 0.09 s` | `99.80 GB` |
| **`--profile mtp` (single-repo Dec 8 MTP-3, `1M` BF16 KV)** | `39.8 s` | `186.3 / 123.1 / 208.2 / 204.4 tok/s` | `156.5 / 228.7 / 226.4 / 310.6 tok/s` | `3,727 / 3,742 / 3,735 tok/s` | `0.09 / 0.09 / 0.17 s` | `101.94 GB` |
| **`--profile nodraft` (single-repo undrafted, `1M` BF16 KV)** | `22.0 s` | `79.6 / 80.6 / 86.9 / 83.8 tok/s` | `84.8 / 123.2 / 187.1 / 266.3 tok/s` | `4,302 / 4,178 / 4,286 tok/s` | `0.09 / 0.09 / 0.17 s` | `97.54 GB` |
| **`--profile fp8-kv` (DFlash2, `1M` FP8 KV)** | `—` | Extra multitasking headroom on 128 GB Macs | — | — | — | `87.64 GB` |

*†`kv2m` booted in `16.4 s` on the primary verification boot (`15.4 s` on the soak reboot). `kv1m` prefill/TTFT values come from a single-run `1M`-KV arm check using the same locked lowering shapes on 256 GB hardware; `kv1m` (`99.80 GB` Metal need plus the `40.96 GB` host/SSD PLE n-gram table) is sized via `tesserax size`, not measured on 128 GB hardware.*

- **Speculative acceptance (`/metrics`, formula `mean tok/step = (spec_accepted_tokens_total / spec_verify_steps_total) + 1`):** DFlash2 accepted **`76.48%`** (`24,772/32,391`, **`3.70 tok/step`** across `9,160` verify steps) during `bench.py` (`46.82%` during RealMark at `T=0.7`), delivering **`+181%` code / `+40.5%` prose / `+283%` structured / `+266%` counting** over the prior `main` README undrafted baseline (`88.6 / 88.4 / 89.1 / 87.6 tok/s`; prior `main` `kindling.json` had no `counting` field) and beating undrafted BF16 even at `C=8` (`339.7` vs `266.3 tok/s`). Native Dec 8 MTP-3 accepted **`81.15%`** (`21,553/26,561`, **`2.80 tok/step`** across `11,960` verify steps) with `C=8` rising to `310.6 tok/s` (`+44.7%` vs prior MTP-3 `214.6`).
- **Post-prefill decode:** `94.6 tok/s` @ 8K, `94.0 tok/s` @ 32K, `59.2 tok/s` @ 128K (`84.4 / 100.1 / 44.4 tok/s` with `--profile mtp`; `76.0 / 75.7 / 35.4 tok/s` with `--profile nodraft`).
- **Correctness & Tiers 0–5 verification (`v0.7.7`):**
  - **SparkDash (`bench.py` `6ea97ff`, `--runs 6 --effort off`):** `smoke` **`14/14` PASS**, `128K` needle (`131,236` tokens) **PASS**, `Count-200` **`3/3` clean PASS**, stateful prefix cache **`445/446` (`0.014 s`) PASS**. *(1 reproducible mid-stream `U+FFFD` inside `U+2500` box-drawing characters on the greedy Red-Black tree code prompt — identical to `v0.7.7` on RTX PRO 6000 — and 1 outlier counting run 6.)*
  - **Tier 3 Sampling (`sampling-sweep.py --preset qwen4`, 17 configs):** `11/17` PASS; `min_p=0.10` achieved **`0.0%` loops across all 4 tested temperatures (`0.6/0.7/0.8/1.0`)** and scored **`1.0000`** (`100%` pass/JSON, `0%` loops/truncation/think errors) at both `T=0.7` and `T=1.0`, locking split `temperature = 0.7`, `think_temperature = 1.0`, `top_p = 0.95`, `top_k = 20`, `min_p = 0.10`.
  - **Tier 4 Coding-Agent Harness (`recipe-harness-tests` `c822f22`, `macos-sandbox-exec`):** **`110/110` (`100%`) tasks OK**, `0` server/wire/SSE/JSON/parser/loop errors — `raw:all` **`33/33` PASS** (`0` hard errors); Core 5 **`77/77` tasks OK, protocol `44/77`** (`pi:all` **`33/33` PASS**, `claude-code` **`11/11` PASS**; all `33` non-passing `codex`/`opencode`/`hermes` cases are OS-blocked client telemetry egress [`106` attempts], plus `4` model-side `codex` `unknown_tool_name 'exec'` calls that recovered; `dsh` not installed).
  - **Tier 5 Vision & Stability Soak:** Vision **`3/3` PASS** (OCR `"m5-studio-77"` `1.09 s`, shapes/colors `0.30 s`, bar chart `"B"` `0.24 s`); 5-min `C=2` multi-turn soak: **`214` requests, `54,775` tokens, `181.5 agg tok/s`, `0` errors, `-8.0 MB` swap delta, flat RSS `73.39 -> 74.97 GB`; `1` loop-detector hit (sequential markdown date table `2025-01-01..04`, judged false positive; raw soak verdict `FAIL`)**.
- **RealMark RIPAL (`kindlingai/realmark` `9ee7e1f`, `C=1, 2, 4 --probe`, `tesserax v0.7.7`, server-default `T=0.7 / min_p=0.10`, `enable_thinking: false`):** **`2,335.0` Grade `B+`** (**`+222.4` pts** vs `v0.6.6` `2,112.6 B`, `48/48` tasks completed, `0` API errors, `96.30%` prefix cache hits [`15,038,058/15,615,411` across 196 completions], `100%` probe cache hit [`12/12`], `3,423 t/s` `C=1` prefill floor, `4,349 t/s` probe prefill, `0.09 s` idle TTFT): `C=1` **`1,880.1`** (`77.4 t/s` dec, `2,508 t/s` pf, `101K` ctx, **`88.2% B+`**), `C=2` **`2,430.1`** (`139.3 t/s` agg, `4,137 t/s` pf, `174K` ctx, `86.6% B`), `C=4` **`2,786.7`** (`184.3 t/s` agg, `4,579 t/s` pf, `321K` ctx, `86.3% B`).

## Quickstart

1. Install **Tessera** (`tesserax-darwin-arm64`, **`>=v0.7.7`**):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Fetch this recipe and start the server (`tesserax` downloads official `Qwen/Qwen4-35B-A3B` BF16 weights + the 405 MB DFlash2 drafter, and auto-selects `kv2m` `2M` BF16 KV on `>=192 GB` Macs or `kv1m` `1M` BF16 KV on `128 GB` Macs):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-bf16-tessera-1x-mac-studio && cd qwen4-35b-a3b-bf16-tessera-1x-mac-studio
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

For single-repo serving without DFlash2, use `--profile mtp` (native Dec 8 MTP-3) or `--profile nodraft` (deterministic undrafted BF16). On 128 GB Macs wanting extra desktop headroom, use `--profile fp8-kv` (`87.64 GB`):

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
- **~115 GB** free space on fast internal Apple NVMe SSD (`~114 GB` total: ~72 GB official BF16 weights + 40.96 GB PLE + 405 MB DFlash2 safetensors)
- **Tessera** (`tesserax-darwin-arm64`, `>=0.7.7`)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `[lower] compute` | `bf16` | Activates zero-SMEM Metal 4 `matmul2d` (`tensor_mm_metal`) and grouped MoE prefill (`4,312–4,339 tok/s`) |
| `[lower] barred` | `["lanes_bf16"]` | Keeps dense BF16 decode on native `lanes_metal_bf16` |
| `[lower] shape` | `lanes_metal:wide_single=1, wide_simds=4 (rows=1)`, `metal_replay:first_chunk=16/next_chunk=128` | Chip-scoped M5 Ultra (`applegpu_g17d`) tuning (`+5.9–7.1%` C=1 decode over defaults); non-M5 Macs keep portable defaults |
| `--head-dtype` | `mxfp8` | Block-32 FP8 unembed head (`0.51 GB` vs `1.02 GB` BF16; ~1.8× faster C=1 decode with lossless 8-bit FP precision) |
| `--kv-dtype` | `bf16` | Native Metal BF16 paged KV cache (`4,312–4,339 tok/s` prefill, zero KV quantization loss; `--profile fp8-kv` saves `12.16 GB`) |
| `--max-model-len` / `--kv-cache-tokens` | `1048576` / `2097152` (`kv2m`) or `1048576` (`kv1m`) | Full native 1M context window (`8` slots); `2M` pool auto-selected on `>=192 GB` Macs with zero slowdown vs `1M` |
| `--draft` + `--spec-adaptive` | `DFlash2-exlr8-k4@ec4c13c2` | Adaptive block-8 speculative decoding (`248.6/124.2/341.2 tok/s`, `76.48%` accept); default `spec:suffix_max=15` kept (`128` regressed boot, C=8, and 32K prefill on Metal) |
| `--max-batch-rows` / `--no-host-embed` / `--guided` | `2048` / enabled / enabled | Metal 4 prefill chunk size, GPU-resident embeddings, and structured-output grammar support |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes (`0.09–0.15 s` warm TTFT up to 128K; `96.30%` RealMark cache hit rate) |
| `--sampling-defaults` | `model` | Applies verified `[config."generation_config.json"]` (`T=0.7`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.10`) when requests omit sampling params |

For long multi-turn sessions, pass `"chat_template_kwargs": {"preserve_thinking": false}` per request to avoid multi-turn `<think>` prompt bloat. For `presence_penalty`, upstream Qwen4 recommends `0.0` in thinking mode and `1.5` in non-thinking mode; if you hit repetition or overthinking spirals, raise `"presence_penalty"` (in `0–2`) per request, noting upstream's caveat that higher values can occasionally cause language mixing or a slight quality drop.

## Built-in profiles

- **`--profile kv2m` (auto-selected on `>=192 GB` Macs):** Adaptive DFlash2 + `2M` BF16 KV pool (`124.65 GB` static need, `74.72 GB` boot peak, `16.4 s` warm boot).
- **`--profile kv1m` (default on `128 GB` Macs):** Adaptive DFlash2 + `1M` BF16 KV pool (`99.80 GB` Metal static need + `40.96 GB` host/SSD PLE n-gram table; sized via `tesserax size`, not measured on 128 GB hardware).
- **`--profile mtp`:** Single-repo native Dec 8 MTP-3 adaptive speculative decoding (`101.94 GB`, `186.3/123.1/208.2 tok/s`, `310.6 tok/s` @ C=8, no separate drafter repo).
- **`--profile nodraft`:** Single-repo deterministic undrafted BF16 baseline (`97.54 GB`).
- **`--profile fp8-kv`:** Adaptive DFlash2 + `1M` FP8 KV pool (`87.64 GB`) for extra multitasking headroom on 128 GB Macs.

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× Mac Studio (Apple M5 Ultra)](docs/realmark.png)

Measured `2026-12-14` on the locked default recipe (`tesserax v0.7.7` `db19c1418`, official BF16 `@c93e56b8` with MXFP8 unembed head, adaptive DFlash2 `@ec4c13c2`, auto-selected `kv2m` `2M` BF16 KV, `8` slots, `reuse_prefix = true`, `T=0.7 / min_p=0.10`, Apple M5 Ultra 256 GB) with `kindlingai/realmark` (`9ee7e1f`, `--lanes 1 2 4 --probe`, server-default temperature, `enable_thinking: false`): **RIPAL `2,335.0` Grade `B+`** (`48/48` tasks completed across `C=1`, `C=2`, and `C=4`, `0` API errors, `96.30%` prefix cache hits [`15,038,058/15,615,411` prompt tokens across 196 completions], `100%` probe cache hit [`12/12`], `3,423 t/s` `C=1` prefill floor, `4,349 t/s` probe prefill, `0.09 s` idle TTFT).

## Other sizes

- **64–256 GB Mac Studio / MacBook Pro (`EXLR8 k4`):** [1× Mac Studio EXLR8 `k4`](../exlr8-tessera/README.md) (`38.90–75.90 GB`, auto-selected Small/Full PLE + DFlash2, `1M`/`2M` KV, `263.6/124.8/349.8 tok/s`, RealMark `2,306.3 B`)
- **24 GB Apple Silicon (`bit275`):** [1× Mac mini (M4) EXLR8 `bit275`](../../../mac-mini-m4/1x/exlr8-tessera/README.md) (`18.95 GB`, DFlash2, 128K FP8 KV, 2 slots)
- **32–48 GB Apple Silicon (`k3`):** [1× Mac mini (M4 Pro) EXLR8 `k3`](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md) (`22.80 GB`, 256K FP8 KV, optional `--mtp 2`)
- **128 GB DGX Spark (BF16→MXFP8):** [1× DGX Spark Official BF16](../../../dgx-spark/1x/bf16-tessera/README.md) (`2M` FP8 KV, 8 slots)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-bf16-tessera-1x-mac-studio` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) **`v0.7.7`** (`db19c14181fb73b92fc6e582f2fa30cfbdebe003`, `tesserax-darwin-arm64`)
- Weights: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c93e56b88723044caa5fb44d752795e41f7a0cc8`) + DFlash2 drafter [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
