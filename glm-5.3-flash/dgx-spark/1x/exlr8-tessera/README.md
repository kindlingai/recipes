# GLM-5.3-Flash on 1× DGX Spark (Tessera v0.7.2 · EXLR8 bit248)

![Recipe Card](docs/card.png)

Native single-node CUDA inference for **Z.ai GLM-5.3-Flash (320B-A18B MoE)** using the unified **EXLR8 `bit248`** new weights (`2.48 bpw` routed experts + `K4` shared experts, `INT4_G32` LM head, `BF16` compute/activations) from [`kindlingai/glm-5.3-flash-exlr8-k2-k3-k4`](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4) on **1× NVIDIA DGX Spark (GB10, 128 GB unified)** with **Tessera `v0.7.2+`** (**zero env vars required**): **`512K` (`524,288`) pure FP8 KV** (`8` concurrent slots, `tesserax size` `fits=true` with `+8.99 GB` / `+8.37 GiB` sizing headroom; `0 MiB` swap delta across SparkDash, `+2.6–3.7 GiB` host swap under sustained RealMark/Vision/harness/soak with `0` errors), landmark prefix caching, **adaptive `INT4_G32` DFlash2** speculative decoding with exact 0-TV Gumbel coupling, guided JSON schema decoding, native **Vision (`glm53v`)**, and model sampling defaults (`T=0.8`, `top_p=0.95`, `top_k=20`, `min_p=0.0`).

`--profile fast` switches to EXLR8 `bit201` (`2.01 bpw`) with **full `1M` (`1,048,576`) per-chat context** and **`2M` (`2,097,152`) pure FP8 KV** (`105.53 GB` unified need, `+19.31 GB` sizing headroom, `9.95 GiB` min free RAM across SparkDash with `0 MiB` swap delta, `111.9 tok/s` at `C=8`).

## Results

Measured 2026-12-12 on 1× NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121a`) with a binary built from stock `kindlingai/tessera` `main` `1217fb227` (an ancestor of released **`v0.7.2`** `e798c2714`) using `bench.py --effort low --runs 3` and `kindlingai/realmark` (`957f600d`).

### Side-by-Side vs. Published Baseline (1× DGX Spark, same `bench.py --effort low`)

| Workload | Prior Default (`v0.6.2` `bit248-opt`, 1.31M INT4 KV) | **New Default (`v0.7.2` `bit248`, 512K FP8 KV)** | Delta | **New `--profile fast` (`v0.7.2` `bit201`, 2M FP8 KV)** | vs. Prior `fast` |
|---|---:|---:|---:|---:|---:|
| **Decode — Code (`C=1`)** | `54.4 tok/s` | **`53.2 tok/s`** (`49.3–59.5`) | `-2.2%` | **`65.6 tok/s`** (`63.3–69.0`) | **`+5.1%`** |
| **Decode — Prose (`C=1`)** | `28.0 tok/s` | **`28.8 tok/s`** (`27.1–30.2`) | **`+2.9%`** | **`34.5 tok/s`** (`32.3–38.6`) | **`+13.9%`** |
| **Decode — Structured (`C=1`)** | `72.8 tok/s` | **`67.3 tok/s`** (`59.1–73.9`) | `-7.6%` | **`76.6 tok/s`** (`67.1–82.6`) | **`+2.4%`** |
| **Decode — Counting (`C=1`)** | `71.1 tok/s` | **`68.1 tok/s`** (`67.9–68.3`) | `-4.2%` | **`79.6 tok/s`** (`78.7–80.8`) | **`+3.5%`** |
| **Concurrency — `C=1` / `C=2`** | `38.3` / `51.4 tok/s` | **`38.0`** / **`54.9 tok/s`** | `-0.8%` / **`+6.8%`** | **`43.6`** / **`67.1 tok/s`** | **`+5.8%`** / **`+12.2%`** |
| **Concurrency — `C=4` / `C=8`** | `64.2` / `89.8 tok/s` | **`68.1`** / **`89.6 tok/s`** | **`+6.1%`** / `-0.2%` | **`78.5`** / **`111.9 tok/s`** | **`+13.3%`** / **`+12.1%`** |
| **Cold Prefill — `8K` / `32K`** | `875` / `1,092 tok/s` | **`1,120`** / **`1,353 tok/s`** | **`+28.0%`** / **`+23.9%`** | **`1,167`** / **`1,400 tok/s`** | **`+45.9%`** / **`+20.9%`** |
| **Cold Prefill — `128K`** | — | **`1,411 tok/s`** (`0.28 s` cached) | new | **`1,465 tok/s`** (`0.25 s` cached) | **`+27.7%`** |
| **RealMark (`C=1, 2, 4`)** | `1,145.0 B-` | **`1,275.0 B`** (`C=4 1,581.1 / 91.5% A-`) | **`+130.0 pts`** | — | — |
| **Full-Vocab KL (Overall / In-mix)**† | `0.2053` / `0.1006` | **`0.1720`** / **`0.0809`** (`87.35%` top-1) | `-16.2%`† | **`0.2533`** / **`0.1042`** (`84.28%` top-1) | `-10.3%`† |

† Inherited `@8e1c3b7d` weights-bundle full-vocab KL vs. native BF16 (`zai-org/GLM-5.3-Flash-BF16@f9fed3bb`, `65,504` held-out positions: `16` in-mix + `16` WikiText-103, exact 154,880-way FP32 KL, `fp8` KV, **native `fp8_g128` head**, `--chunk 256`). The `-16.2%` / `-10.3%` vs-prior deltas are **not like-for-like** because the `@8e1c3b7d` measurements used the native `fp8_g128` head whereas this recipe ships `head_dtype = "int4_g32"` (and prior rows used `mxfp8` head / `int4` KV). Head and KV deltas (`+0.0044` for `int4_g32` vs. native `fp8_g128`, `+0.0012` vs. `mxfp8`; `-0.0001` `fp8` vs. `bf16` KV; `+0.0037` `int4` vs. `fp8` KV) are inherited from the prior-weights study (`bit201-k4sh`, `ce110c73`) and were not re-measured on `@8e1c3b7d` (implying `~0.176` / `~0.258` shipped).

### Verification Highlights (Default `bit248` · `v0.7.2` / `1217fb227`)

- **Memory, Swap & Kernel Spills (`tesserax size` + `check-kernels --arch sm_121a --max-spills 0`):**
  - Default `bit248` (`512K` FP8 KV, `8` slots, `batch:rows = 4096`): **`115.86 GB` (`107.90 GiB`)** unified need (`106.87 GB` weights + `4.85 GB` KV + `3.09 GB` scratch + `1.05 GB` load copy), **`+8.99 GB` (`+8.37 GiB`)** sizing headroom (`fits=true`), **`211/211` kernels `0` spills**. SparkDash (`bench.py`) ran with **`0 MiB` swap delta** (`6.14 GiB` free post-boot → `1.95 GiB` post-T1, swap flat at `197 MiB`). Under sustained multi-stage workloads on the same boot, host swap grew **`+2.6–3.7 GiB`** (`3,387 MiB` swap / `0.99 GiB` free post-RealMark; `3,952 MiB` swap / `0.90 GiB` free post-Vision; fresh Phase 5b boot `223 -> 2,826 MiB` swap / `0.44 GiB` [`453 MiB`] min free post-Tier-4 harness -> `3,044 MiB` swap / `0.46 GiB` free post-soak) with **`0` OOMs and `0` API errors**.
  - `--profile fast` `bit201` (`1M` ctx, `2M` FP8 KV, `8` slots): **`105.53 GB` (`98.28 GiB`)** unified need (`87.53 GB` weights + `14.26 GB` KV + `3.09 GB` scratch + `0.65 GB` load copy), **`+19.31 GB` (`+17.98 GiB`)** sizing headroom (`fits=true`), **`215/215` kernels `0` spills**, `0 MiB` swap delta across SparkDash (`14.41 GiB` free post-boot → `9.95 GiB` post-T1).
- **Speculative Decoding (`int4_all` DFlash2 + adaptive Gumbel coupling):** `74.66%` DFlash2 accept (`16,873 / 22,599`, `4.27 tok/step` including suffix steps) on default `bit248` SparkDash; `75.27%` (`17,083 / 22,696`, `4.44 tok/step`) on `--profile fast`.
- **Long-Context, Vision & Guided JSON:** **`128K` needle PASS** (`131,128` tok on `bit248`, `131,198` tok on `bit201`), Count-200 `3/3` PASS, prefix cache `428/429` PASS (`0.31 / 0.28 / 0.28 s` cached TTFT at `8K/32K/128K`), `0` suspect replies, **Vision (`glm53v`) `3/3` PASS** (OCR badge `10.98 s`, color geometry `2.83 s`, chart read `2.33 s`), strict **`json_schema` guided decoding PASS** (`HTTP 200`).
- **Sampling Sweep & Stability Soak:** `sampling-sweep.py --preset quick` (10 arms) recorded **`0.0%` loops, `0.0%` truncation, and `0.0%` unclosed `<think>`** across every arm, **but FAILED the `>=95%` unguided `json_rate` gate on all 10 arms** (`NO PASSING PROFILE FOUND`): the shipped `T=0.8, top_p=0.95, top_k=20, min_p=0.0` arm scored `0.8292` (`91.7%` pass, `66.7%` unguided JSON), while `T=0.8, min_p=0.1` scored `0.9146` (`95.8%` pass, `83.3%` unguided JSON). Strict JSON output should use `response_format` with `guided = true` (HTTP `200` PASS); `min_p = 0.0` is retained from prior Spark defaults to avoid long-output looping. The 5-minute `C=2` stability soak passed (`313.6 s`, `37` requests, `13,796` tokens, `44.0 tok/s` aggregate, `0` errors).
- **Zero-Telemetry Coding-Agent Matrix (`recipe-harness-tests`):** **`110/110` tasks OK** and **`0` server/engine wire errors** across `raw:all` (`33/33` PASS on `openai_chat`, `openai_responses`, `anthropic_messages`), `claude-code` (`11/11` PASS), `pi:all` (`32/33` clean + `1` self-corrected model-side `invalid_tool_schema` on `pi:openai_chat`), and `codex`/`opencode`/`hermes` (`33/33` tasks OK; `dsh` not installed on macOS test host). Note that the `recipe-harness-tests` matrix report headline is **`FAIL` (`43/77` protocol clean)** because `codex`/`opencode`/`hermes` triggered `33` `telemetry_egress_attempt` findings (`133` client-CLI external connections blocked by the macOS loopback sandbox), not server or wire faults.

### Honest Full-Vocab KL vs. Native BF16 (`@8e1c3b7d` Weights Bundle, Native Head)

Evaluated against native HF BF16 (`zai-org/GLM-5.3-Flash-BF16@f9fed3bb`) over **65,504 held-out positions** (`32 × 2,048` leak-checked rows: `16` in-mix + `16` WikiText-103; exact 154,880-way FP32 KL, `fp8` KV, **native `fp8_g128` head**, `--chunk 256`):

| Manifest | bpw | Overall KL (`all`) | `mw-KL` | In-Mix KL | WikiText-103 KL | Top-1 | Top-5 | PPL (BF16 `2.925`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`bit248` (Spark default)** | **2.48** | **`0.1720`** | **`0.1673`** | **`0.0809`** | **`0.2631`** | **`87.35%`** | **`98.75%`** | **`3.167 (+8.3%)`** |
| **`bit201` (Spark `--profile fast`)** | **2.01** | **`0.2533`** | **`0.2482`** | **`0.1042`** | **`0.4025`** | **`84.28%`** | **`97.82%`** | **`3.366 (+15.1%)`** |

- **LM head & KV deltas (inherited from prior-weights study `bit201-k4sh` / `ce110c73`, not re-measured on `@8e1c3b7d`):** Pure `fp8` KV was lossless vs. `bf16` KV (`-0.0001` KL) and saved `+0.0037` KL vs. `int4` KV; using `int4_g32` for the LM head added `+0.0044` KL vs. native `fp8_g128` (`+0.0012` vs. `mxfp8`) while freeing `~330 MB` unified RAM (implying `~0.176` / `~0.258` shipped on `bit248` / `bit201`).

## Quickstart

1. Install **Tessera** (`v0.7.2+`):

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
git clone https://github.com/kindlingai/recipes
cd recipes/glm-5.3-flash/dgx-spark/1x/exlr8-tessera
```

2. Run directly with the pinned recipe directory (downloads `kindlingai/glm-5.3-flash-exlr8-k2-k3-k4@8e1c3b7d` + `incoai/GLM-5.3-Flash-DFlash2@6cc6c481` automatically):

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100 --served-model-name glm-5.3-flash
```

Fast mode (`bit201`, `1M` context, `2M` pure FP8 KV):

```bash
tesserax --recipe . --profile fast serve --host 0.0.0.0 --port 8100 --served-model-name glm-5.3-flash
```

3. Send a test chat completion (omitted sampling parameters inherit `T=0.8, top_p=0.95, top_k=20, min_p=0.0` via `sampling_defaults = "model"`):

```bash
curl -s http://127.0.0.1:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "glm-5.3-flash",
  "messages": [{"role": "user", "content": "Write a concise Python binary search."}],
  "max_tokens": 512
}'
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified)** (`sm_121a`)
- **~300 GB** free NVMe for the unified `kindlingai/glm-5.3-flash-exlr8-k2-k3-k4` repository plus DFlash2 (`~2.3 GB`)
- **Tessera** (`kindlingai/tessera` `v0.7.2+`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `bit248` | Unified 2.48 bpw routed + K4 shared (`bit201` in `--profile fast`) |
| `--head-dtype` | `int4_g32` | Saves `~330 MB` unified RAM (`~+0.0044` KL vs. native `fp8_g128` from prior-weights study) |
| `--dtype` | `:operand=bf16` | BF16 compute and activations |
| `--kv-dtype` | `fp8` | Pure FP8 MLA KV (`4.85 GB` for `512K` tokens; `14.26 GB` for `2M` in `--profile fast`) |
| `--max-model-len` | `524288` | `512K` per-chat context (`1048576` in `--profile fast`) |
| `--kv-cache-tokens` | `524288` | `512K` pooled FP8 KV (`+8.99 GB` sizing headroom; `2097152` in `--profile fast`) |
| `--slots` | `8` | 8 concurrent continuous-batched slots |
| `--draft` | `GLM-5.3-Flash-DFlash2` | Adaptive `int4_all` DFlash2 drafter (`spec_adaptive = true`, `gumbel_coupled = 1`, `draft_temp_cap = 400`) |
| `--guided` | `true` | Strict JSON schema / grammar-constrained decoding |
| `--reuse-prefix` | `true` | Host-backed landmark prefix cache reuse (`0.28–0.31 s` cached TTFT, `96.42%` hit rate on RealMark) |
| `--sampling-defaults` | `model` | Applies model sampling defaults (`T=0.8`, `top_p=0.95`, `top_k=20`, `min_p=0.0`) when omitted |

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× DGX Spark](docs/realmark.png)

Measured 2026-12-12 on the locked default recipe (binary built from `kindlingai/tessera` `main` `1217fb227`, included in `v0.7.2`; EXLR8 `bit248`, `512K` pure FP8 KV, `8` slots, adaptive `int4_all` DFlash2, `reuse_prefix = true`, `default_reasoning_effort = "low"`) with `kindlingai/realmark` (`957f600d`, `--lanes 1 2 4 --probe`, server-default temperature): **RIPAL `1,275.0` Grade `B`** (**`+130.0 pts` / `+11.4%`** over prior `1,145.0 B-`), **`48/48` tasks completed**, **`0` API errors**, **`96.42%` prefix cache hits** (`14,296,769 / 14,827,971` prompt tokens across `196` completions), **`1,467 t/s` `C=1` prefill floor** (`+33.1%`), `1,418 t/s` probe fresh, `601,329 t/s` cached restore, `63.17%` DFlash2 acceptance (`26,678 / 42,235`), `0.41 s` idle TTFT (note: `C=1` and `C=2` logged `mix_valid=False`, and `8` tasks across the 48 completions carried major-word-corruption footnotes, shown verbatim in the card above):

- **`C=1`:** **`988.6`** (`29.1 t/s` decode, `752.0 t/s` prefill, `96K` ctx, `16/16`, `77% C+`)
- **`C=2`:** **`1,326.1`** (`42.8 t/s` agg decode, `936.9 t/s` prefill, `166K` ctx, `16/16`, `83% B`)
- **`C=4`:** **`1,581.1`** (`59.1 t/s` agg decode, `729.0 t/s` prefill, `306K` ctx, `16/16`, **`91.5% A-`**)

## Other sizes

- Need a discrete workstation GPU? See [1× RTX PRO 6000 Blackwell (Tessera)](../../../rtx-pro-6000/1x/exlr8-tessera/README.md) or [2× RTX PRO 6000 Blackwell (Tessera)](../../../rtx-pro-6000/2x/exlr8-tessera/README.md).
- Legacy `gr8` Docker recipes on DGX Spark: [1× DGX Spark (gr8)](../exlr8-gr8/README.md), [2× DGX Spark (gr8)](../../2x/exlr8-gr8/README.md), or [4× DGX Spark (gr8)](../../4x/exlr8-gr8/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.7.2+` (verified on binary built from `main` `1217fb227`, ancestor of `v0.7.2` `e798c2714`)
- Weights: [kindlingai/glm-5.3-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4) (`8e1c3b7d817f294734cdd9cc013f5a8b118f27b7`)
- Drafter: [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (`6cc6c481eee930a5139619ed919f78726371adbc`)

## License

Recipe files are Apache-2.0. GLM-5.3-Flash weights are licensed under MIT.
