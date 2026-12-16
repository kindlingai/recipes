# GLM-5.3-Flash on 1× DGX Spark (Tessera v0.7.5 · EXLR8 bit248)

![Recipe Card](docs/card.png)

Native single-node CUDA inference for **Z.ai GLM-5.3-Flash (320B-A18B MoE)** using the unified **EXLR8 `bit248`** new weights (`2.48 bpw` routed experts + `K4` shared experts, `INT4_G32` LM head, `BF16` compute/activations) from [`kindlingai/glm-5.3-flash-exlr8-k2-k3-k4`](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/v0.3) on **1× NVIDIA DGX Spark (GB10, 128 GB unified)** with official **Tessera `v0.7.5`** (**zero env vars required**): **`512K` (`524,288`) pure FP8 KV** (`8` concurrent slots, `batch:rows = 8192`, `118.94 GB` unified need, `+6.86 GB` sizing headroom, `0` kernel spills across `211/211` `sm_121a` kernels), **`+18.5% / +28.2% / +20.2%` faster cold prefill** (`1,327 / 1,735 / 1,696 tok/s` at `8K/32K/128K`) and **`+22.9%` faster RealMark `C=1` prefill floor (`1,803 t/s`)** from `v0.7.5`'s four Blackwell prefill kernel upgrades (`#3124`, `#3125`, `#3130`, `#3131`), landmark prefix caching (`96.43%` hit rate), **adaptive `INT4_G32` DFlash2** speculative decoding with exact 0-TV Gumbel coupling, guided JSON schema decoding, native **Vision (`glm53v`)**, and model sampling defaults (`T=0.8`, `top_p=0.95`, `top_k=20`, `min_p=0.0`).

`--profile fast` switches to EXLR8 `bit201` (`2.01 bpw`, pure BF16 dense) with **full `1M` (`1,048,576`) per-chat context** and **`2M` (`2,097,152`) pure FP8 KV** (`108.62 GB` unified need, `+16.73 GB` sizing headroom, `7.44 GiB` min free RAM across SparkDash with `0 MiB` swap growth, **`1,632 / 1,727 / 1,755 tok/s`** cold prefill, `107.7 tok/s` at `C=8`).

## Results

Measured 2026-12-13 on 1× NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121a`) with official released **`tesserax v0.7.5`** (`879528e4ff0d`, installed via `TESSERA_VERSION=0.7.5` in an empty `HOME` with cold anonymous HF pull) using `bench.py --effort low` (6 runs) and `kindlingai/realmark` (`957f600d`, `--lanes 1 2 4 --probe`). Full Core 6 coding-agent matrix (`110/110` tasks OK, `0` server/engine wire errors) and 5-minute `C=2` soak (`37/37` requests, `0` errors) were certified on `kindlingai/tessera` `main` `301d07163` (included in `v0.7.5`); `raw:all` (`33/33` PASS) was verified directly on official `v0.7.5` (`879528e4ff0d`).

### Side-by-Side vs. Published `v0.7.2` Baseline (1× DGX Spark, same `bench.py --effort low`)

| Workload | Prior Default (`v0.7.2` `bit248`, `b=4096`) | **New Default (`v0.7.5` `bit248`, `b=8192`)** | Delta | **New `--profile fast` (`v0.7.5` `bit201`, 2M FP8 KV)** | vs. Prior `fast` |
|---|---:|---:|---:|---:|---:|
| **Decode — Code (`C=1`)** | `53.2 tok/s` | **`50.5 tok/s`** (`47.3–56.4`) | `-5.1%` | **`64.6 tok/s`** (`61.3–69.0`) | `-1.5%` |
| **Decode — Prose (`C=1`)** | `28.8 tok/s` | **`27.7 tok/s`** (`26.9–28.8`) | `-3.8%` | **`34.6 tok/s`** (`33.0–36.8`) | **`+0.3%`** |
| **Decode — Structured (`C=1`)** | `67.3 tok/s` | **`67.7 tok/s`** (`63.1–71.1`) | **`+0.6%`** | **`78.7 tok/s`** (`73.9–82.7`) | **`+2.7%`** |
| **Decode — Counting (`C=1`)** | `68.1 tok/s` | **`67.6 tok/s`** (`66.6–68.7`) | `-0.7%` | **`80.8 tok/s`** (`79.7–81.9`) | **`+1.5%`** |
| **Concurrency — `C=1` / `C=2`** | `38.0` / `54.9 tok/s` | **`38.7`** / **`54.0 tok/s`** | **`+1.8%`** / `-1.6%` | **`44.0`** / **`66.7 tok/s`** | **`+0.9%`** / `-0.6%` |
| **Concurrency — `C=4` / `C=8`** | `68.1` / `89.6 tok/s` | **`65.8`** / **`87.9 tok/s`** | `-3.4%` / `-1.9%` | **`76.1`** / **`107.7 tok/s`** | `-3.1%` / `-3.8%` |
| **Cold Prefill — `8K` / `32K`** | `1,120` / `1,353 tok/s` | **`1,327`** / **`1,735 tok/s`** | **`+18.5%`** / **`+28.2%`** | **`1,632`** / **`1,727 tok/s`** | **`+39.8%`** / **`+23.4%`** |
| **Cold Prefill — `128K`** | `1,411 tok/s` (`0.28 s` cached) | **`1,696 tok/s`** (`0.36 s` cached) | **`+20.2%`** | **`1,755 tok/s`** (`0.25 s` cached) | **`+19.8%`** |
| **RealMark (`C=1, 2, 4`)** | `1,275.0 B` (`1,467 t/s` floor) | **`1,211.0 B`** (**`1,803 t/s`** floor, **`+22.9%`**) | `-64.0 pts (-5.0%)` / **`+22.9%`** pf | — | — |
| **Full-Vocab KL (Lineup Chart)**† | `0.1689` (`87.4%` top-1) | **`0.1689`** (`87.4%` top-1, `+7.98%` PPL) | same weights | **`0.2529`** (`83.9%` top-1, `+15.29%` PPL) | same weights |

† Published unified `@8e1c3b7d` weights-lineup full-vocab KL vs. native BF16 (`zai-org/GLM-5.3-Flash-BF16@f9fed3bb`, `65,504` held-out positions, `kl-eval-tp2`, `fp8` KV, native head; see chart and breakdown below). Default `bit248` enables dense-only `trellis_turned:mx8_f16 = 1` (`+0.0012` KL), and both profiles ship `head_dtype = "int4_g32"` (`~+0.0044` KL vs. native `fp8_g128` inherited from the prior-weights study).

### Verification Highlights (Default `bit248` · Official `v0.7.5` `879528e4ff0d`)

- **Memory, Swap & Kernel Spills (`tesserax size` + `check-kernels --max-spills 0` + Cold Anon HF Pull):**
  - **Default `bit248`** (`512K` FP8 KV, `8` slots, `batch:rows = 8192`): **`118.94 GB` (`110.77 GiB`)** unified need (`106.87 GB` weights + `4.85 GB` KV + `6.17 GB` scratch + `1.05 GB` load copy), **`+6.86 GB` (`+6.39 GiB`)** sizing headroom (`+7.04 GB` cold empty `HOME`, `fits = true`), **`211/211` `sm_121a` kernels and `208/208` `sm_120a` kernels `0` spills**.
  - **Live swap timeline on headless DGX Spark (`0` OOMs, `0` API errors outside the 10-minute gate drain across single continuous boot):** `2.44 GiB` (`2,496 MiB`) free post-boot (`+17 MiB` swap at `470 MiB`) → `0.84 GiB` (`862 MiB`) post-SparkDash (`3,660 MiB` swap) → **RealMark 353 live samples: `0.60 GiB` (`618 MiB`) min free / `6,254 MiB` peak swap** (`~5.7–6.1 GiB` cold host pages swapped; `904 MiB` free / `6,170 MiB` swap post-RealMark) → `0.63 GiB` post-Vision (`6,343 MiB` swap) → `0.62 GiB` post-sampling (`6,533 MiB` swap) → brief `0 MiB` dip at `6,947 MiB` swap during a 43K `/v1/messages` turn in `raw:all`. **Desktop-heavy Spark fallback:** if GUI/browser apps need extra host RAM, lower `["batch:rows", 4096]` in `recipe.toml` to reclaim `3.08 GB` scratch (`115.86 GB` need, `~+9.94 GB` projected headroom), or use `--profile fast` (`bit201`, `0`-swap).
  - **`--profile fast` `bit201`** (`1M` ctx, `2M` FP8 KV, `8` slots, `batch:rows = 8192`): **`108.62 GB` (`101.16 GiB`)** unified need (`87.53 GB` weights + `14.26 GB` KV + `6.17 GB` scratch + `0.65 GB` load copy), **`+16.73 GB` (`+15.58 GiB`)** sizing headroom (`+17.47 GB` cold empty `HOME`, `fits = true`), **`211/211` `sm_121a` kernels and `206/206` `sm_120a` kernels `0` spills**, **`0 MiB` swap growth** across SparkDash (`9.91 GiB` free post-boot → **`7.44 GiB`** post-T1, swap `469 → 467 MiB`).
- **Speculative Decoding (`int4_all` DFlash2 + adaptive Gumbel coupling):** `74.70%` total / **`74.87%` DFlash2 accept** (`21,171 / 28,342`; `20,867 / 27,871`, **`4.34 tok/step`** across `6,332` verify steps) on default `bit248` SparkDash; `75.32%` total / **`75.62%` DFlash2 accept** (`21,106 / 28,021`; `20,928 / 27,676`, **`4.46 tok/step`** across `6,098` verify steps) on `--profile fast`.
- **Long-Context, Vision & Guided JSON (`v0.7.5`):** **`128K` needle PASS** (`131,139` tok on `bit248`, `131,149` tok on `bit201`), Count-200 `3/3` PASS, prefix cache `419/420` (`bit248`) and `426/427` (`bit201`) PASS (`0.31 / 0.32 / 0.36 s` and `0.27 / 0.26 / 0.25 s` cached TTFT at `8K/32K/128K`), `0` suspect replies, **Vision (`glm53v`) `3/3` PASS** (OCR badge `14.22 s`, color geometry `4.49 s`, chart read `3.60 s`), strict **`json_schema` guided decoding PASS** (`HTTP 200`).
- **Sampling Sweep (`v0.7.5`) & Stability Soak (`301d07163`, included in `v0.7.5`):** `sampling-sweep.py --preset quick` (10 arms on `v0.7.5`) recorded **`0.0%` loops, `0.0%` truncation, and `0.0%` unclosed `<think>`** across every arm, **but FAILED the `>=95%` unguided `json_rate` gate on all 10 arms** (`NO PASSING PROFILE FOUND`): shipped `T=0.8, top_p=0.95, top_k=20, min_p=0.0` scored `0.8292` (`91.7%` pass, `66.7%` unguided JSON), while `T=1.0` scored `0.9146` (`95.8%` pass, `83.3%` unguided JSON). Strict JSON output should use `response_format` with `guided = true` (HTTP `200` PASS); `min_p = 0.0` is retained from model defaults to avoid long-output looping. The 5-minute `C=2` stability soak passed on `301d07163` (`311.5 s`, `37` requests, `13,345` tokens, `42.8 tok/s` aggregate, `0` errors).
- **Zero-Telemetry Coding-Agent Wire Matrix (`recipe-harness-tests`):**
  - **Official `v0.7.5` (`879528e4ff0d`) `raw:all`:** **`33/33` PASS (`0` hard errors, `33/33` tasks OK)** across the initial run (`28/28`: `raw:openai_chat` `11/11`, `raw:openai_responses` `11/11`, `raw:anthropic_messages` `6/6` before the harness gate's 10-minute timer cleanly drained the server) plus the targeted 5-scenario `raw:anthropic_messages` rerun (`5/5` PASS in `118.28 s` on `forced_long_context`, `multi_file_bugfix`, `strict_schema_tools`, `adversarial_edit_precision`, `multi_turn_state_chain`).
  - **Full Core 6 (`301d07163`, included in `v0.7.5`):** **`110/110` total tasks OK** and **`0` server/engine wire errors** across `raw:all` (`33/33` PASS), `pi:all` (`33/33` PASS across Chat, Responses, and Anthropic Messages), `claude-code` (`11/11` PASS), and `codex`/`opencode`/`hermes` (`33/33` tasks OK; `dsh` absent on macOS test host). Note that the Core 6 matrix headline is **`FAIL` (`44/77` protocol clean)** solely because `codex`/`opencode`/`hermes` triggered `33` client-CLI `telemetry_egress_attempt` findings (`145` external connections blocked by the macOS loopback sandbox), not server or wire faults.

### Quantization Quality (Full-Vocab KL vs. Native BF16)

![GLM-5.3-Flash 84–186 GB Quantization Comparison (Full-Vocab KL, Top-1 Match, Perplexity Delta, and Per-Domain Breakdown)](docs/kl.png)

*Full-vocab KL of the unified new weights ([`kindlingai/glm-5.3-flash-exlr8-k2-k3-k4`](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/v0.3)) vs. native BF16 (chart plots the published lineup `kl-eval-tp2` run: `bit248` `0.1689` / `87.4%` top-1, `bit201` `0.2529` / `83.9%` top-1); this recipe ships `bit248` (default) and `bit201` (`--profile fast`) from it.*

Evaluated against native HF BF16 (`zai-org/GLM-5.3-Flash-BF16@f9fed3bb`) over **65,504 held-out positions** (`32 × 2,048` leak-checked rows: `16` multi-domain in-mix + `16` WikiText-103; exact 154,880-way FP32 KL, `fp8` KV, native head):

| Manifest | bpw | Lineup Chart KL (`kl-eval-tp2`) | Lineup Top-1 / ΔPPL | Weights-Bundle KL (`all` / in-mix / WikiText-103) | Bundle `mw-KL` / Top-1 |
|---|---:|---:|---:|---:|---:|
| **`bit248` (Spark default)** | **2.48** | **`0.1689`** (`0.081` / `0.257`) | **`87.4%`** / **`+7.98%`** | `0.1720` / `0.0809` / `0.2631` | `0.1673` / `87.35%` |
| **`bit201` (Spark `--profile fast`)** | **2.01** | **`0.2529`** (`0.106` / `0.400`) | **`83.9%`** / **`+15.29%`** | `0.2533` / `0.1042` / `0.4025` | `0.2482` / `84.28%` |

- **Recipe shape & head deltas:** Default `bit248` enables dense-only `trellis_turned:mx8_f16 = 1` (`rows=128..65536`, `+0.0012` KL, RealMark `B` verified; MoE `mx8_f16` stays off and `--profile fast` stays pure BF16 dense). Inherited prior-weights deltas (`bit201-k4sh` / `ce110c73`, not re-measured on `@8e1c3b7d`): pure `fp8` KV is lossless vs. `bf16` KV (`-0.0001` KL, `-0.0037` KL vs. `int4` KV), and `int4_g32` LM head adds `~+0.0044` KL vs. native `fp8_g128` while saving `~330 MB` unified RAM.

## Quickstart

1. Install official **Tessera `v0.7.5`**:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | TESSERA_VERSION=0.7.5 sh
export PATH="$HOME/.local/bin:$PATH"
git clone https://github.com/kindlingai/recipes
cd recipes/glm-5.3-flash/dgx-spark/1x/exlr8-tessera
```

2. Run directly with the pinned recipe directory (downloads [`kindlingai/glm-5.3-flash-exlr8-k2-k3-k4`](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/v0.3) `@1d9fa283` + `incoai/GLM-5.3-Flash-DFlash2@6cc6c481` automatically):

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100 --served-model-name glm-5.3-flash
```

Fast mode (`bit201`, `1M` context, `2M` pure FP8 KV, `0`-swap):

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
- **~300 GB** free NVMe for the unified [`kindlingai/glm-5.3-flash-exlr8-k2-k3-k4`](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/v0.3) repository plus DFlash2 (`~2.3 GB`)
- **Tessera** (`kindlingai/tessera` `>=0.7.5`, pinned `TESSERA_VERSION=0.7.5`)

## Settings

| Flag / Setting | Value | Purpose |
|---|---|---|
| `--manifest` | `bit248` | Unified 2.48 bpw routed + K4 shared (`bit201` in `--profile fast`) |
| `--head-dtype` | `int4_g32` | Saves `~330 MB` unified RAM (`~+0.0044` KL vs. native `fp8_g128` from prior-weights study) |
| `--dtype` | `:operand=bf16` | BF16 compute and activations |
| `--kv-dtype` | `fp8` | Pure FP8 MLA KV (`4.85 GB` for `512K` tokens; `14.26 GB` for `2M` in `--profile fast`) |
| `--max-model-len` | `524288` | `512K` per-chat context (`1048576` in `--profile fast`) |
| `--kv-cache-tokens` | `524288` | `512K` pooled FP8 KV (`+6.86 GB` sizing headroom at `b=8192`; `2097152` in `--profile fast`) |
| `--slots` | `8` | 8 concurrent continuous-batched slots |
| `batch:rows` | `8192` | `8K` prefill batching (`6.17 GB` scratch; lower to `4096` on desktop-heavy Sparks to reclaim `3.08 GB`) |
| `picked_trellis_moe_prefill` | `bm=128, down_acc=2, down_swizzle=4, down_pipe_w=1, fused_cast=1` | Activates `v0.7.5` Blackwell MoE prefill upgrades (`+18.5% / +28.2% / +20.2%` cold prefill) |
| `fast_mla_attend_64` / `fast_group_index` | `kv_l1=1, fp8_q=1` / `score_batch=1024, tile_groups=256` | Long-context MLA attention and indexer prefill acceleration (`rows=128..65536`) |
| `--draft` | `GLM-5.3-Flash-DFlash2` | Adaptive `int4_all` DFlash2 drafter (`spec_adaptive = true`, `gumbel_coupled = 1`, `draft_temp_cap = 400`) |
| `--guided` | `true` | Strict JSON schema / grammar-constrained decoding |
| `--reuse-prefix` | `true` | Host-backed landmark prefix cache reuse (`0.31–0.36 s` cached TTFT, `96.43%` hit rate on RealMark) |
| `--sampling-defaults` | `model` | Applies model sampling defaults (`T=0.8`, `top_p=0.95`, `top_k=20`, `min_p=0.0`) when omitted |

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× DGX Spark](docs/realmark.png)

Measured 2026-12-13 on the locked default recipe with official released **`tesserax v0.7.5`** (`879528e4ff0d`; EXLR8 `bit248`, `512K` pure FP8 KV, `8` slots, `batch:rows = 8192`, adaptive `int4_all` DFlash2, `reuse_prefix = true`, `default_reasoning_effort = "low"`) using `kindlingai/realmark` (`957f600d`, `--lanes 1 2 4 --probe`, server-default temperature): **RIPAL `1,211.0` Grade `B`**, **`48/48` tasks completed**, **`0` API errors**, **`96.43%` prefix cache hits** (`14,446,282 / 14,980,948` prompt tokens across `198` completions), **`1,803 t/s` `C=1` prefill floor (`+22.9%` vs. `v0.7.2`)**, **`1,644 t/s` probe fresh (`+15.9%`)**, `61.79%` total / `62.51%` DFlash2 acceptance (`29,492 / 47,731`; `27,389 / 43,812`), `0.43 s → 0.48 s` idle TTFT (`0.60 GiB` min free across `353` live samples; `C=1` and `C=4` logged `mix_valid=False`, `C=2` logged `mix_valid=True`, and `5` tasks across the 48 completions carried major-word-corruption footnotes, shown verbatim in the card above):

- **`C=1`:** **`968.7`** (`29.1 t/s` decode, `632.0 t/s` prefill, `96K` ctx, `16/16`, `79% C+`)
- **`C=2`:** **`1,274.8`** (`42.6 t/s` agg decode, `610.1 t/s` prefill, `166K` ctx, `16/16`, **`88.9% B+`** [`mix_valid=True`])
- **`C=4`:** **`1,438.1`** (`56.8 t/s` agg decode, `534.0 t/s` prefill, `305K` ctx, `16/16`, **`89.9% B+`**)

## Other sizes

- Need a discrete workstation GPU? See [1× RTX PRO 6000 Blackwell (Tessera)](../../../rtx-pro-6000/1x/exlr8-tessera/README.md) or [2× RTX PRO 6000 Blackwell (Tessera)](../../../rtx-pro-6000/2x/exlr8-tessera/README.md).
- Scaling across DGX Sparks? See [2× DGX Spark (Tessera)](../../2x/exlr8-tessera/README.md), or legacy `gr8` Docker recipes on DGX Spark: [1× DGX Spark (gr8)](../exlr8-gr8/README.md), [2× DGX Spark (gr8)](../../2x/exlr8-gr8/README.md), or [4× DGX Spark (gr8)](../../4x/exlr8-gr8/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) official released **`v0.7.5`** (`879528e4ff0d`, `TESSERA_VERSION=0.7.5`, `tesserax >= 0.7.5`)
- Weights: [kindlingai/glm-5.3-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/v0.3) (`1d9fa2832184da76a0262f100caf67140db03bca`; measured on parent `8e1c3b7d`, only `bit414` and `README.md` added)
- Drafter: [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (`6cc6c481eee930a5139619ed919f78726371adbc`)

## License

Recipe files are Apache-2.0. GLM-5.3-Flash weights are licensed under MIT.
