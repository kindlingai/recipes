# Qwen4-35B-A3B EXLR8 k4 on 1× RTX PRO 6000 Blackwell (96 GB)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, host-resident PLE n-gram table, BF16 vision tower, native 1M context) in **EXLR8 `k4`** (`4.00 bpw` routed experts) with **DFlash2** speculative decoding (`@ec4c13c2`), Blackwell **MXFP8** dense linears and **MXFP8 `lm_head`**, **5.25M pooled FP8 KV across 16 slots**, `max_batch_rows = 4096`, zero-TV suffix speculative matching (`spec:suffix_max = 128`), and **zero-spill `sm_120`-scoped launch knobs** (`221/221` kernels at `0/0 B` spills) sized for **1× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`)** with official [Tessera `>=0.7.7`](https://github.com/kindlingai/tessera) (**zero env vars required**).

This recipe automatically selects the right host PLE table for your machine's system RAM: hosts with `>= 64 GB` RAM (`min_host_gib = 56.0`) auto-select **`--profile full`** (`40.96 GB` BF16 PLE, `@161790ba`), while `16–48 GB` hosts fall back to **`--profile small`** (`10.56 GB` `nf4_row` PLE, `@1466d791`). Both options use the exact same **`91.53 GB` (`85.24 GiB`)** discrete VRAM footprint (`+9.18 GiB` `tesserax size` headroom on an idle 96 GB PRO 6000). Two opt-in profile pairs are also built in:
- **`--profile kv85m` / `--profile kv85m-small`:** **8.5M pooled NVFP4 KV across 16 slots** (`+61.9%` KV pool capacity; `93.08 GB` / `86.69 GiB` sized VRAM).
- **`--profile q8` / `--profile q8-small`:** **Native `Q8_0` dense & LM head** (`@73fae1d0` / `@d3642c14`), cutting exact 248K-vocab KL **`-25.3%`** (`0.04269 -> 0.03189`, `93.70%` top-1, `32/32` rows improved) while trading `sm_120` decode/verify throughput for higher accuracy (`91.98 GB` / `85.66 GiB` sized VRAM). *Caveat: both `bench.py` runs on `--profile q8` ended with `RESULT: FAIL` due to reproducible mid-stream `U+FFFD` inside `U+2500` box-drawing characters (`0` HTTP errors; 128K needle, Count-200, and prompt cache all PASS).*

## Results

Benchmarked and verified `2026-12-14` on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `sm_120a`, `300 W` stock power limit, Threadripper PRO 9955WX, 128 GB DDR5 host RAM, local NVMe) with official **`tesserax v0.7.7`** (`db19c14181fb73b92fc6e582f2fa30cfbdebe003`) and `bench.py --effort off` on the locked `v0.7.7` recipe (`[profile.full]` `@161790ba` + DFlash2 `@ec4c13c2`):

- **Default `5.25M` FP8 KV + MXFP8 + DFlash2 (`k4-mxfp8-dflash2-525m-fp8`, `16` slots, `max_batch_rows = 4096`, `spec:suffix_max = 128` + 6 `sm_120` knobs, unloaded `bench.py --runs 3` `RESULT: PASS`):** **`734.5 tok/s`** code (`[681.9, 783.8]`, `3.01×` same-SHA warm no-drafter `243.8`), **`310.5 tok/s`** prose (`[296.6, 318.3]`, **`+30.5%`** vs same-SHA warm no-drafter `237.9`), **`982.4 tok/s`** structured (`[957.3, 1,024.3]`, `4.02×` no-drafter `244.1`), and **`933.5 tok/s`** counting (`[924.7, 939.6]`; `29–30 ms` TTFT, `71.30%` `/metrics` spec accept [`28,244/39,615`, `3.44 tok/step`]). Continuous-batched concurrency: **`455.9` (`C=1`) / `739.1` (`C=2`) / `848.8` (`C=4`) / `1,225.8` (`C=8`) / `1,574.0` (`C=16`) tok/s** aggregate (`247.2` per stream at `C=8`, `140.5` at `C=16`). Cold prefill (`cachedTokens=0`): **`9,158 tok/s`** at 8K (`0.90 s`, `0.022 s` cached), **`13,389 tok/s`** at 32K (`2.44 s`, `0.025 s` cached), and **`15,456 tok/s`** at 128K (**`+12.6%`** vs `v0.7.0`, `8.48 s`, `0.027 s` cached; post-prefill decode `133.9 / 118.8 / 80.0 tok/s`).
  - *Full `runs=6` + `correct` certification disclosure (exact locked `recipe.toml`, `RESULT: PASS` on both runs):* The unloaded headline run above used `--runs 3 --stages info,decode,concurrency,prefill` on the identical `[weights]`/`[lower]`/`[serve]` configuration (with pre-lock `min_p=0.15`, overridden by `bench.py`'s `T=0`). Two additional `--runs 6 --stages info,decode,concurrency,prefill,correct` certs on the locked recipe confirmed **128K Needle PASS (`131,042` & `130,924` tok)**, **Count-200 `3/3` PASS**, **Prompt Cache `446/447` & `445/446` PASS**, `0` suspect chars, and `C=16` up to `1,579.0 tok/s` / `PF 9,382 / 13,408 / 15,346` (in the first `runs=6` certification, where C=1 decode saw cold-PLE NVMe page-fault spread `283.9/250.7/652.5`), while the second `runs=6` certification (`sha256 457c50abef...`) ran during concurrent `82–89 GiB` sibling host-RAM contention + full `8 GiB` swap on the 125 GiB host, yielding `704.2 (10%) / 214.8 (29%) / 596.3 (35%) / 941.5 (2%)`, `C=8 1,251.3 / C=16 596.5`, `PF 5,246 / 12,501 / 14,740` (`67.41%` spec accept). Always keep `>= 64 GB` free host RAM for Full PLE so the 40.96 GB mmap table stays page-cache resident.
- **RealMark RIPAL (`kindlingai/realmark` `ripal-v19` `9ee7e1f6`, `C=1, 2, 4 --probe`, `enable_thinking: false`, `3` total runs disclosed):**
  - **Headline (`T=0.7, top_p=0.95, top_k=20, min_p=0.1` matching locked `generation_config.json`):** **`3,514.1` Grade `B`** (`48/48` tasks completed, `0` stops, `0` loops, `0` API errors, `0` `response_failures`, **`96.35%` prefix cache** [`15,359,059/15,940,209` prompt tokens across `200` completions], **`16,443 t/s`** `C=1` prefill floor [probe `0.02 s + 12,475 t/s`], `32.85%` `/metrics` spec accept): `C=1` **`3,078.9`** (`241.4 t/s` decode, `8,656 t/s` prefill, `100K` ctx, `76.2% C`, acc-adj `2,857.6`), `C=2` **`3,506.2`** (`369.5 t/s` agg, `12,375 t/s` prefill, `174K` ctx, **`85.9% B`**, acc-adj `3,379.8`), `C=4` **`4,019.9`** (`569.0 t/s` agg, `15,184 t/s` prefill, `324K` ctx, **`87.6% B+`**, acc-adj `3,883.8`).
  - **Server-default confirmation on locked `recipe.toml` (`temperature = null`, under `82–89 GiB` sibling host-RAM contention):** **`3,320.7` Grade `B-`** (`48/48` tasks completed, `0` stops, `0` API errors, **`96.58%` prefix cache** [`16,556,128/17,142,294` across `213` completions], **`16,533 t/s`** `C=1` prefill floor, `43.02%` spec accept): `C=1 2,866.4` (`4,949 t/s` contended prefill, `69.1% D+`, acc-adj `2,577.1`), `C=2 3,184.1` (`84.0% B`, acc-adj `3,047.4`), `C=4 4,012.1` (`89.7% B+`, acc-adj `3,911.4`, `3` `response_failures`, `1` `max_tokens` / `L4/T4` 3-word motif loop). Both completed runs carry `ripal-v19` `summary.json` `valid = false` due to exact-match `task_accuracy` and lookup-miss/`<70%`-overlap footnotes.
  - **Earlier pre-lock `T=0.8 / min_p=0.1` run:** Partial **`3,409.3` Grade `C+`** (`C=4` stopped at `13/16` after `2` measured replies looped to `max_tokens = 2,048` on `L3/T4`, `1` `transport_error`), which motivated locking `temperature = 0.7` in `recipe.toml`.
- **Full-vocab (248,320) FP64 KL vs native BF16 exact teacher (`tesserax v0.7.7 kl-eval`, `32×1024`, `--chunk 256`, `--act-dtype f32`, locked shapes vs `@c06f0c19`):**
  - Default **`--profile full`** (MXFP8 + FP8 KV): **`0.04269`** (`95%` CI `[0.03523, 0.05001]`, `mw-KL 0.02336`, Wiki `0.06233`, Code `0.02306`, **`92.46%` top-1**, `99.66%` top-5, `-0.979%` ΔPPL; paired `ΔKL = -0.00015 [-0.00127, +0.00098]` vs stock `v0.7.7` `0.04284`, neutral).
  - **`--profile small`** (MXFP8 + Small PLE + FP8 KV): **`0.04459`** (`mw-KL 0.02421`, `92.41%` top-1, `+0.00190` vs Full PLE).
  - **`--profile kv85m`** (MXFP8 + NVFP4 KV): **`0.04598`** (`mw-KL 0.02504`, `92.05%` top-1, `+0.00329` vs FP8 KV; paired `+0.00046` vs stock).
  - **`--profile q8`** (native `Q8_0` dense & LM head `@73fae1d0` + FP8 KV): **`0.03189`** (`95%` CI `[0.02593, 0.03778]`, `mw-KL 0.01744`, Wiki `0.04729`, Code `0.01649`, **`93.70%` top-1**, `99.77%` top-5, `-1.267%` ΔPPL; paired `ΔKL = -0.01080`, **`32/32` rows improved** vs default MXFP8).
- **End-to-End Verification (Tiers 0–5 on `v0.7.7`):**
  - **Sizing & Zero-Spill (`check-kernels --arch sm_120a --max-spills 0`, offline `ptxas` 13.0):** `full`/`small` **`221/221`** (`91.53 GB` / `85.24 GiB`, `+9.18 GiB` headroom, `size --boot` `47.8 s`, peak `90.54 GB`, `1` dec `3%` / `70` pf `0%` fallbacks), `kv85m`/`kv85m-small` **`220/220`** (`93.08 GB` / `86.69 GiB`, `+7.74 GiB` headroom), `q8`/`q8-small` **`197/197`** (`91.98 GB` / `85.66 GiB`, `+8.76 GiB` headroom, `31` dec / `2` pf fallbacks) — **`0/0 B` spills across every profile**.
  - **Sampling Sweep (`sampling-sweep.py`, `4` seeds, `n=48`):** Locked `T=0.7, top_p=0.95, top_k=20, min_p=0.1` passed **`0.9625`** (`95.8%` pass, **`100.0%` JSON valid**, **`0.0%` loop**, `4.2%` trunc, `0.0%` unclosed think) identically across 2 independent 4-seed runs.
  - **Tier 4 Coding-Agent Wire Matrix (`recipe-harness-tests`, zero-telemetry OS sandbox):** `raw:all` **`33/33` PASS** (`0` hard errors across `openai_chat`/`openai_responses`/`anthropic_messages`, `88.09 s`) + Core 5 (`pi:all`, `claude-code`, `codex`, `opencode`, `hermes`; `dsh` not installed) **`77/77` tasks OK (`100%`)**, **`44/44` zero-error PASS** on `pi:all` + `claude-code`, `0` Tessera server/wire errors (`106` client CLI egress blocks + `1` self-recovered `codex` `unknown_tool_name: 'exec'`).
  - **Vision, Soak & Cold Anonymous HF Pull:** **Vision `256×256` TTF `3/3` PASS**; **5-min `C=2` Soak PASS** (`909/909` OK, `0` errors, `0` loops, `152,517` tok, `507.0 tok/s` agg, VRAM `91,746–91,768 MiB` [`5.35 GiB` min free], `-0.1 MiB` swap delta, `78°C` max); **Cold Anonymous HF Pull PASS** (`--profile small`, empty `HOME`, no `HF_TOKEN`, `72.17 GB`, ready in `419 s`, live `"OK"` reply with DFlash2 accept).

| Config | Code / Prose / Structured / Counting (tok/s, C=1) | Prefill 8K / 32K / 128K (tok/s) | C=1 / C=2 / C=4 / C=8 / C=16 agg (tok/s) | RealMark RIPAL | Full-vocab KL vs BF16 |
|---|---:|---:|---:|---:|---:|
| `k4-mxfp8-dflash2-525m-fp8` (default, `v0.7.7`, `5.25M` FP8 KV, `16` slots) | **734.5** / **310.5** / **982.4** / **933.5** | **9,158** / **13,389** / **15,456** | **455.9** / **739.1** / **848.8** / **1,225.8** / **1,574.0** | **3,514.1 B** *(3,320.7 B- srv-def)* | 0.04269 (`92.46%` top-1) |
| `k4-mxfp8-dflash2-525m-fp8-small` (`--profile small`, `10.56 GB` Small PLE) | **761.9** / **336.3** / **987.3** / **945.8** | 7,536 / 13,301 / 14,513 | 223.1* / 316.1* / 460.1* / 919.2* / 1,089.1* | — | 0.04459 (`92.41%` top-1) |
| `k4-mxfp8-dflash2-85m-nvfp4` (`--profile kv85m`, `8.5M` NVFP4 KV, `16` slots) | 726.5 / 328.6 / 984.3 / 945.0 | 8,189 / 12,576 / 14,596 | 447.1 / 683.2 / 488.5* / 570.0* / 700.8* | — *(opt-in)* | 0.04598 (`92.05%` top-1) |
| `k4-q8-dflash2-525m-fp8` (`--profile q8`, native `Q8_0` dense/head `@73fae1d0`)† | 478.9 / 217.1 / 623.3 / 592.0 | 8,073 / 10,682 / 11,551 | 307.5 / 396.1 / 423.8 / 539.2 / 694.8 | — | **0.03189** (**`93.70%`** top-1) |
| Same-SHA `v0.7.7` no-drafter control (MXFP8, `5.25M` FP8 KV, warm PLE) | 243.8 / 237.9 / 244.1 / 250.4 | — | — | — | 0.04269 |

*\*`kv85m` `C=4..16` and `small` `C=1..16` concurrency ran during concurrent sibling host-RAM contention on the test host.*
*†Both `--profile q8` `bench.py` runs ended with `RESULT: FAIL` on suspect characters (reproducible mid-stream `U+FFFD` inside `U+2500` box-drawing characters on `decode code` / `8 streams`; `0` HTTP errors; 128K needle, Count-200, and prompt cache PASS). See `kindling.json` `notes` for full per-run disclosures.*

## Quickstart

1. Install official **Tessera** `v0.7.7` or later:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Fetch and start this RTX PRO 6000 recipe (Tessera auto-selects Full PLE on `>= 64 GB` RAM hosts or Small PLE on `16–48 GB` RAM hosts and downloads the pinned weights plus DFlash2 drafter; no Hugging Face token required):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-rtx-pro-6000 && cd qwen4-35b-a3b-exlr8-tessera-1x-rtx-pro-6000
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion (omitted sampling parameters automatically inherit `temperature=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.1` via `sampling_defaults = "model"`):

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about local inference."}],
  "max_tokens": 512
}'
```

Optional profiles (for lower-KL native `Q8_0` dense & LM head, or 8.5M pooled NVFP4 KV capacity):

```bash
# Native Q8_0 dense & LM head (0.03189 KL, 93.70% top-1; trades speed for accuracy; bench.py flagged U+FFFD in U+2500 box-drawing chars, 0 HTTP errors):
tesserax --recipe . --profile q8 serve --host 0.0.0.0 --port 8100
# Or with Small PLE (16-48 GB host RAM):
tesserax --recipe . --profile q8-small serve --host 0.0.0.0 --port 8100

# 8.5M pooled NVFP4 KV across 16 slots (+61.9% KV pool; FP8 default recommended for 80-100K retrieval):
tesserax --recipe . --profile kv85m serve --host 0.0.0.0 --port 8100
tesserax --recipe . --profile kv85m-small serve --host 0.0.0.0 --port 8100
```

## What you need

- **1× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`)**: `>= 85.24 GiB` free VRAM for default `5.25M` FP8 KV (`91.53 GB` sized need, `+9.18 GiB` headroom on an idle 96 GB card; `91.98 GB` / `85.66 GiB` for `--profile q8`; `93.08 GB` / `86.69 GiB` for `--profile kv85m`)
- **Host RAM**: `64 GB+` free host RAM for automatic Full PLE (`40.96 GB` BF16; keeping the mmap table warm in page cache eliminates NVMe page-fault variance during decode) or `16–48 GB` for automatic Small PLE (`10.56 GB` `nf4_row`)
- **Free local NVMe**: `~103–107 GB` for Full PLE (`@161790ba` `106.98 GB` or `@73fae1d0` `103.67 GB` repo tree + `0.41 GB` DFlash2) or `~73–77 GB` for Small PLE (`@1466d791` `76.57 GB` or `@d3642c14` `73.27 GB` repo tree + `0.41 GB` DFlash2; `72.17 GB` measured cold anonymous pull on `--profile small`); do not serve the PLE table over NFS
- **Tessera** `>=0.7.7` (`db19c14181fb73b92fc6e582f2fa30cfbdebe003` or later)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4.00 bpw routed experts (`16.11 GB`) via `manifests/exlr8-manifest-k4.safetensors` |
| `extra.draft` | `DFlash2-exlr8-k4@ec4c13c2` | DFlash2 speculative drafter (`3.01×` code / `+30.5%` prose / `4.02×` structured vs same-SHA no-drafter; `1,574.0 tok/s` at `C=16`) |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell `sm_120` (unset by `--profile q8` / `q8-small` to run native `Q8_0`) |
| `--head-dtype` | `mxfp8` | Blackwell MXFP8 `lm_head` (`0.04269` full-vocab 248K KL vs BF16 teacher; unset by `--profile q8` for `0.03189` KL) |
| `[lower].compute` | `bf16` | BF16 Blackwell Tensor Core compute with Tessera default F32 activation resolution (do **not** pin `activations = "bf16"` on Qwen4) |
| `[lower].shape` | `spec:suffix_max = 128`, `flash_sunk_cuda:fp8_min_blocks,chip=sm_120 = 2`, + 5 `sm_120` knobs | Zero-TV suffix speculative matching, zero-spill `sm_120a` FlashAttention (`221/221` kernels at `0/0 B` spills), plus 5 `sm_120`-scoped decode/verify knobs (`cuda_decode_sunk`, `fast_gemv_mxfp8`, `argmax`, `fast_mm_mxfp8_sk`, `fast_mm_mxfp8`) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 Qwen Sparse Attention layers (`63.61 GiB` for `5.25M` tokens; optional `nvfp4` via `--profile kv85m`) |
| `--max-model-len` | `1048576` | Full native 1M context per request |
| `--kv-cache-tokens` | `5505024` | `5.25M` pooled FP8 KV across 16 slots (`91.53 GB` / `85.24 GiB` sized; `+9.18 GiB` headroom; `8,912,896` via `--profile kv85m`) |
| `--slots` | `16` | Up to 16 concurrent continuous-batched requests (`1,574.0 tok/s` aggregate at `C=16`) |
| `--max-batch-rows` | `4096` | Prefill chunk size lifting 8K/32K/128K cold prefill to `9,158 / 13,389 / 15,456 tok/s` (`16,443 t/s` RealMark `C=1` prefill floor) |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`96.35%–96.58%` hit across RealMark; `0.027 s` cached 128K TTFT) |
| `--guided` | enabled | Enables Tessera's native FSM guided decoding alongside DFlash2 |
| `--sampling-defaults` | `model` | Applies `T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.1` from `[config."generation_config.json"]` (`0.9625` 4-seed sweep, `100%` JSON, `0%` loops) |

## Host RAM & Precision Profiles

Qwen4-35B-A3B stores its Layer-1 Per-Layer Embedding (PLE) n-gram table in host RAM / NVMe (outside GPU VRAM). Four pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` cover both host-RAM tiers and the speed-vs-KL trade-off between Blackwell MXFP8 and native `Q8_0` dense/LM head:

| Profile | Pinned revision | Dense & LM head | Host PLE size | Sized GPU VRAM | 248K FP64 KL vs BF16 | Auto-selected |
|---|---|---|---|---:|---:|---|
| `full` *(default `>=64 GB` RAM)* | `@161790ba` | MXFP8 | `40.96 GB` BF16 | `91.53 GB` | `0.04269` (`92.46%` top-1) | `min_host_gib = 56.0` |
| `small` *(default `16–48 GB` RAM)* | `@1466d791` | MXFP8 | `10.56 GB` `nf4_row` | `91.53 GB` | `0.04459` (`92.41%` top-1) | Fallback (`default_profile`) |
| `kv85m` / `kv85m-small` | `@161790ba` / `@1466d791` | MXFP8 (`8.5M` NVFP4 KV) | `40.96` / `10.56 GB` | `93.08 GB` | `0.04598` (`92.05%` top-1) | Opt-in (`--profile kv85m`) |
| `q8` / `q8-small` | `@73fae1d0` / `@d3642c14` | Native `Q8_0` | `40.96` / `10.56 GB` | `91.98 GB` | **`0.03189`** (**`93.70%`** top-1) | Opt-in (`--profile q8`) |

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× RTX PRO 6000 Blackwell (EXLR8 k4 + DFlash2, tesserax v0.7.7)](docs/realmark.png)

Measured `2026-12-14` on `tesserax v0.7.7` (`db19c141`, EXLR8 `k4` routed experts, Blackwell MXFP8 dense + MXFP8 head, DFlash2 `@ec4c13c2`, Full BF16 PLE `@161790ba`, `5.25M` FP8 KV, `16` slots, `max_batch_rows = 4096`, `7` locked `sm_120` shape entries, `reuse_prefix = true`, `300 W` stock RTX PRO 6000 Blackwell) with `kindlingai/realmark` (`ripal-v19` `9ee7e1f6`, `--lanes 1 2 4 --probe`, `enable_thinking: false`):
- **Shown above (`T=0.7, top_p=0.95, top_k=20, min_p=0.1` matching locked `generation_config.json`):** **RIPAL `3,514.1` Grade `B`** (`48/48` tasks completed across `C=1`, `C=2`, and `C=4`, `0` stops, `0` loops, `0` API errors, `0` `response_failures`, **`96.35%` prefix cache hits** [`15,359,059/15,940,209` across `200` completions], **`16,443 t/s`** `C=1` prefill floor [probe `0.02 s + 12,475 t/s`], `C=1 3,078.9 [76.2% C]`, `C=2 3,506.2 [85.9% B]`, `C=4 4,019.9 [569.0 t/s, 15,184 pf, 87.6% B+]`, `0.05 s` idle TTFT before / `0.04 s` after).
- **Additional disclosed runs:** (1) Server-default confirmation on locked `recipe.toml` (`temperature = null`, under `82–89 GiB` sibling host-RAM contention) completed `48/48` at **RIPAL `3,320.7` Grade `B-`** (`0` stops, `0` API errors, `96.58%` prefix cache, `16,533 t/s` floor, `C=1 2,866.4 / C=2 3,184.1 / C=4 4,012.1 [89.7% B+]`, `1` `max_tokens` / `L4/T4` loop); (2) an earlier `T=0.8 / min_p=0.1` run stopped at `C=4 13/16` (`3,409.3 C+`, `2` `L3/T4` loops, `1` `transport_error`), prompting the `temperature = 0.7` lock.

## Other sizes

- **96 GB RTX PRO 6000 (Official BF16 → MXFP8, `v0.7.7`):** [1× RTX PRO 6000 BF16 Tessera recipe](../bf16-tessera/README.md) (`0.03484` full-vocab KL, `981.3` C=16, RealMark `3,359.4 B`)
- **96 GB RTX PRO 6000 (Official FP8 → MXFP8, 56 GB download / 20 GB FP8 PLE):** [1× RTX PRO 6000 FP8 Tessera recipe](../fp8-tessera/README.md) (`0.02688` full-vocab KL, `968.7` C=16, RealMark `3,205.1 B`)
- **32 GB RTX 5090 (`k4`):** [1× RTX 5090 (32 GB) EXLR8 `k4`](../../../rtx-5090/1x/exlr8-tessera/README.md) (`160K` FP8 KV, DFlash2) and [Small PLE variant](../../../rtx-5090/1x/exlr8-small-tessera/README.md)
- **24 GB RTX 3090 (`k3`):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md) (`256K` FP8 KV)
- **16 GB RTX 4080 (`k2`):** [1× RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md) (`128K` FP8 KV)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`4.19M` FP8 KV, native `Q8_0`, DFlash2) and [2× DGX Spark EXLR8 `k4`](../../../dgx-spark/2x/exlr8-tessera/README.md)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [16 GB Mac (`k2`)](../../../mac-16gb/1x/exlr8-tessera/README.md), [24 GB Mac mini M4 (`bit275`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32–48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64–256 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-rtx-pro-6000` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) **`>=0.7.7`** (`db19c14181fb73b92fc6e582f2fa30cfbdebe003`)
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`161790ba2d977a2e954fbef3b63a50f693418761` Full PLE MXFP8 / `1466d79114ed2ba5f14226b1fa79220a3531eaf7` Small PLE MXFP8 / `73fae1d0c5861237fa3f8b046edf25f8b27bdb4f` Full PLE native `Q8_0` / `d3642c1435a1e1c5e685a44bdb01bc6bf125c853` Small PLE native `Q8_0`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
