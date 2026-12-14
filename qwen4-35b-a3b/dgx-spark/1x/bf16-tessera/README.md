# Qwen4-35B-A3B on 1× DGX Spark / GB10 (Tessera · MXFP8 + DFlash2)

![Recipe Card](docs/card.png)

Native single-node CUDA inference for **Qwen4-35B-A3B** — 35B-A3B MoE backbone (256 experts, 8 routed + 1 shared), 20B sharded PLE n-gram embedding table (mmap-backed in unified RAM / NVMe), native BF16 vision tower (3D M-RoPE), and native 1,048,576-token hybrid Gated DeltaNet + Qwen Sparse Attention context — on **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** directly from the official unmodified BF16 checkpoint (`@c93e56b8`) with load-time **MXFP8 repacking of dense linears, all 256 routed 3D MoE experts, and MXFP8 `lm_head`** (`-16.6%` cross-version/cross-host full-vocab KL vs prior PRO 6000 `int4_g32` baseline), **DFlash2 speculative decoding** (`@ec4c13c2`, `spec:suffix_max = 128`), **3 scoped `sm_121` decode/verify knobs** (`234/234` kernels at `0/0 B` spills, bit-exact `0.00000` paired KL vs stock `v0.7.7`), **3.0M pooled FP8 KV** (`16` slots; optional `--profile kv6m` for **6.0M NVFP4 KV**), `max_batch_rows = 4096`, stateful prefix reuse, guided decoding, and phase-aware model sampling defaults (`T=0.7`, `think_temperature=1.0`, `min_p=0.15`) using official [Tessera `>=0.7.7`](https://github.com/kindlingai/tessera/releases/tag/v0.7.7) (**zero env vars required**).

## Results

Measured `2026-12-14` on 1× NVIDIA DGX Spark (GB10, 128 GB unified / 123 GiB usable, `sm_121a`, local NVMe) using official `bench.py` (`6ea97ff`, `--effort off --runs 6 --streams 1,2,4,8,16`) and `kindlingai/realmark` (`ripal-v19` `9ee7e1f`) on official `tesserax v0.7.7` (`db19c14181fb73b92fc6e582f2fa30cfbdebe003`):

### Default (`DFlash2` · `MXFP8` Head · `3.0M` FP8 KV · `16` slots · `v0.7.7`)
- **Decode (`C=1`, `T=0`, `RESULT: PASS`):** **`141.6 tok/s`** code (`[129.9, 158.2]`, `6.9 ms/step`), **`69.3 tok/s`** prose (`[67.0, 72.5]`, **`+3.1%`** vs `v0.7.2` `67.2`, **`+18.3%`** vs `v0.7.7` no-drafter `58.6`, `14.8 ms/step`), **`198.5 tok/s`** structured (`[187.2, 206.3]`, `4.9 ms/step`), **`194.8 tok/s`** counting (`[193.1, 196.2]`, `5.1 ms/step`; `169–172 ms` TTFT; **`77.05%`** `/metrics` spec accept [`35,763/46,416`, **`3.70 tok/step`** across `13,246` verify steps], `0` post-boot HTTP 5xx errors).
- **Continuous-Batched Concurrency (`16` slots, `0` failed streams):** **`97.1` (`C=1`, `+3.2%`) / `141.3` (`C=2`) / `162.5` (`C=4`, `+15.8%`) / `209.6` (`C=8`) / `263.6` (`C=16`, `+1.0%`) tok/s** aggregate (`109.0 / 91.7 / 56.1 / 41.8 / 23.4 tok/s` per stream).
- **Cold & Cached Prefill (`max_batch_rows = 4096`):** **`3,048 tok/s`** at 8K (`2.69 s` cold / **`0.13 s`** cached), **`3,652 tok/s`** at 32K (`8.99 s` cold / **`0.13 s`** cached), **`3,986 tok/s`** at 128K (`32.86 s` cold / **`0.13 s`** cached); post-prefill decode **`44.5 / 41.2 / 42.1 tok/s`**. *(Across all 3 default runs and ABBA legs of the locked config on two Spark units, cold 8K prefill ranged `3,048–3,969 tok/s` and 32K ranged `3,652–4,224 tok/s`; see Run-to-Run Disclosure below.)*
- **Memory & Headroom:** **`79.06 GB` (`73.63 GiB`)** sized (`34.65 GiB` weights + `36.86 GiB` KV + `1.63 GiB` scratch + `0.49 GiB` `load_copy`; `+44.17 GiB` reported headroom before `38.2 GiB` mmap PLE; `1` decode [`1%`] / `70` prefill [`0%`] fallback sites); **`34.84 GiB`** min `MemAvailable` during the published `bench.py` run (**`28.90 GiB`** across full Stage B certification on the second unit, `0.0–0.1 MiB` swap drift), `48.8 s` ready (`23.6 s` load).
- **Quality, KL & End-to-End Verification:**
  - **Published `bench.py` Verdict: `RESULT: PASS`** — **128K Needle PASS (`131,133` tok, exact recall)**, **Count-200 PASS (`3/3` clean)**, **Stateful Prefix Cache PASS (`473/474`)**, suspect characters **PASS (`0` replies)**, `0` failed concurrency streams.
  - **Exact 248,320-way FP64 KL (`kl-eval v0.7.7` on `NVIDIA GB10` `sm_121`, `32×1024` Wiki+Code, `--chunk 256 --act-dtype f32`, all 4 locked shapes vs exact BF16 teacher):** **`0.03578`** `[0.02973, 0.04177]` (`mw-KL 0.01973`, Wiki `0.05103`, Code `0.02054`, **`92.93%` top-1**, **`99.75%` top-5**, **`+0.28%` ΔPPL**; **`-16.6%` cross-version/cross-host KL** vs prior PRO 6000 `@c06f0c19` `int4_g32` baseline `0.04288`; paired vs stock `v0.7.7` `shapes = []`: **`ΔKL = 0.00000` `[0.0, 0.0]`, `32/32` bit-exact ties**).
  - **Kernel Spill Audit (`check-kernels --arch sm_121 --ptxas /usr/local/cuda-13.0/bin/ptxas --max-spills 0`):** **`234/234` kernels, `0/0 B` spills PASS**.
  - **`sampling-sweep.py` PASS (`qwen4` preset, complete `17/17` `T × min_p` grid, `max_tokens=2048`):** `10/17` cells passed gate; winner **`T=0.7, top_p=0.95, top_k=20, min_p=0.15`** (`1.0000` composite: `100.0%` pass, `100.0%` JSON, `0.0%` loops, `0.0%` truncations, `0.0%` unclosed think, `80.01 s`; all `4/4` `T=0.7` cells passed with `0%` loops) -> locked with `think_temperature = 1.0`.
  - **Coding-Agent Wire Matrix (`recipe-harness-tests`, zero-telemetry OS sandbox, `C=1`):** `raw:all` **`PASS` (`33/33` protocol clean, `33/33` tasks OK [`100%`], `0` hard errors, `0` egress, `279.27 s`)** across Chat, Responses, and Anthropic Messages; Core 5/6 (`pi:all`, `claude-code`, `codex`, `opencode`, `hermes`; `dsh` not installed on runner) **raw harness verdict `FAIL` on protocol `44/77`** (`pi:all` `33/33` + `claude-code` `11/11` zero-error PASS; all `33` `codex`/`opencode`/`hermes` failures came exclusively from `122` sandbox-blocked third-party CLI `telemetry_egress_attempt` checks), **`77/77` tasks OK (`100%`)**, `1,371.68 s`, **`0` non-egress / Tessera wire / SSE / JSON / tool / reasoning / loop errors across all 110 runs**.
  - **Vision Parity PASS (`3/3` PNG `image_url`: red, blue, green)**, **Cold Anonymous HF Pull PASS** (empty `HOME`, `HF_TOKEN` unset: `471 s` total incl. `106 GB` BF16 `@c93e56b8` + `387 MB` DFlash2 `@ec4c13c2`, `80.0 s` load, `232.7 s` cold ready, live `"READY"` in `122 ms`), and **5-min `C=2` Stability Soak PASS** (`305.0 s`, `150` requests, `35,323` completion tokens, `115.8 tok/s` agg, `0` errors, `0` loops, `MemAvailable 30.89 -> 31.66 GiB`, `0.0 MiB` swap growth).
- **RealMark RIPAL (`ripal-v19` `9ee7e1f`, `C=1, 2, 4 --probe`, locked server-default `T=0.7 / min_p=0.15`, `enable_thinking: false`):** **`1,959.6` Grade `B-`** (**`+162.9 pts`** vs `v0.7.2` `1,796.7`; `48/48` load-completed, `0` API errors, **`96.40%` overall** [`15,473,037/16,051,211` across `200` reqs] / **`99.47%` measured-lane** [`12,568,539/12,636,080` across `153` reqs] prefix cache, **`4,257 t/s`** `C=1` prefill floor `+ 0.16 s`, probe `0.16 s + 4,072 t/s`, idle `0.18 s -> 0.17 s`, `57.59%` `/metrics` spec accept [`33,806/58,697`, `2.62 tok/step`; suffix `19,597/26,264`]): `C=1` **`1,556.0`** (`58.3 t/s` decode, `2,120 t/s` prefill, `100K` ctx, `75.9% C`, accuracy-adjusted `1,359.2`), `C=2` **`1,946.4`** (`84.2 t/s` agg, `2,889 t/s` prefill, `174K` ctx, `83.3% B`, accuracy-adjusted `1,813.5`), `C=4` **`2,484.6`** (**`144.3 t/s` agg [`+35.1%`]**, `2,070.6 t/s` prefill, `335K` ctx, **`89.0% B+`**, accuracy-adjusted `2,286.0`). *Disclosure:* `C=4` logged `1` `response_failures` (`1` measured reply ran on to `max_tokens` without thinking), and `summary.json` marks all 3 lanes `valid=false` / `with_failures_or_unverified_mix` (`0/16` exact-match `task_accuracy` across all 3 lanes, `mix_valid=false` on `C=1/C=2`, card footnotes on mixed records/lookup misses and `<70%` expected-word overlap on `3/2/5` tasks).
- **Run-to-Run Disclosure (3 default `bench.py` runs, identical locked `recipe.toml`, two DGX Spark units):** In addition to the clean `RESULT: PASS` run above (Unit 1), two certification runs ran on a second DGX Spark unit: (a) cold run: `82.3` code (run 0 hit upstream `U+FFFD` in `U+2500` box-drawing comments `# ── helpers ───...`, also seen on PRO 6000 `recipes#166` and Spark EXLR8 `recipes#168`) / `69.1` prose / `195.5` structured / `191.7` counting, `C=1..16` `92.8 / 146.3 / 167.2 / 210.5 / 264.4` (`0` failed streams), PF `3,089 / 3,854 / 4,012`, `RESULT: FAIL (suspect characters, decode code)`; (b) second run (`30.66 GiB` min free): `144.3 / 70.5 / 197.7 / 195.2` (`77.27%` accept, `3.73 tok/step`), `C=1..16` `99.9 / 198.0* / 161.3 / 210.8 / 269.6*` (`RESULT: FAIL (2 streams, 16 streams)`: `1` stream in `C=2` batch 0 [`58.88`] and `C=16` batch 0 [`258.74`] flagged `suspect characters`, consistent with the same upstream `U+FFFD` in `U+2500` issue, leaving single-batch `C=2` `198.0`), PF `3,969 / 4,224 / 4,069`; `0` HTTP/server errors across all runs.

### Optional 6.0M NVFP4 KV Profile (`--profile kv6m`, `16` slots, `v0.7.7`)
- Doubles KV capacity to **`6,291,456` tokens** (`6× 1M` pooled) in **`89.16 GB` (`83.04 GiB`)** sized (`34.65 GiB` weights + `46.28 GiB` KV + `1.63 GiB` scratch + `0.49 GiB` `load_copy`; `+34.73 GiB` reported headroom before mmap PLE; **`24.49 GiB`** min live `MemAvailable`, `0.0 MiB` swap growth, `74 s` warm boot; **`235/235` kernels at `0/0 B` spills PASS**).
- Full `bench.py` (`--runs 6`, `75.67%` `/metrics` spec accept / `3.70 tok/step`, `0` post-boot HTTP errors): **`139.4` code / `69.5` prose (`+5.0%` vs `v0.7.2`) / `200.8` structured / `195.7` counting tok/s**, `C=1..16` **`95.9 / 144.4 / 158.4 / 208.4 / 258.4 tok/s`** (`0` failed concurrency streams), cold prefill **`2,985 / 3,740 / 3,926 tok/s`** at `8K / 32K / 128K` (`0.13 s` cached TTFT), **128K Needle PASS (`130,799` tok)**, **Count-200 `3/3` PASS**, **Prompt Cache `444/445` PASS** (*raw verdict `RESULT: FAIL (suspect characters)` from `1` decode `code` reply hitting the same upstream `U+FFFD` inside `U+2500` box-drawing chars; `0` HTTP/server errors*), and exact 248K FP64 KL on `sm_121` **`0.03914`** `[0.03267, 0.04552]` (`mw-KL 0.02163`, `92.60%` top-1, `99.74%` top-5, `+0.48%` ΔPPL; `-18.6%` cross-version/cross-host KL vs prior PRO 6000 `@c06f0c19` `int4_g32` `kv6m` baseline `0.04809`; paired vs stock `v0.7.7`: `ΔKL = 0.00000`, `32/32` ties; paired vs default FP8 KV: `+0.00336` `[+0.00235, +0.00443]`).

| Config | Code / Prose / Structured / Counting (tok/s, C=1) | Prefill 8K / 32K / 128K (tok/s) | C=1 / C=2 / C=4 / C=8 / C=16 agg (tok/s) | RealMark RIPAL | Exact 248K KL vs BF16 |
|---|---:|---:|---:|---:|---:|
| `mxfp8-dflash2-3m-fp8` (default, `v0.7.7`, `3.0M` FP8 KV, `16` slots) | **141.6** / 69.3 / 198.5 / 194.8 | **3,048** / 3,652 / **3,986** | **97.1** / 141.3 / **162.5** / **209.6** / **263.6** | **1,959.6 B-** | **0.03578** (`92.93%` top-1) |
| `mxfp8-dflash2-6m-nvfp4` (`--profile kv6m`, `v0.7.7`, `6.0M` NVFP4 KV, `16` slots) | 139.4 / **69.5** / **200.8** / **195.7** | 2,985 / **3,740** / 3,926 | 95.9 / **144.4** / 158.4 / 208.4 / 258.4 | — | 0.03914 (`92.60%` top-1) |

## Quickstart

1. Install official **Tessera** (`tesserax >=0.7.7`):

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Fetch and serve directly from this recipe (pulls both the pinned official BF16 checkpoint `@c93e56b8` and pinned DFlash2 drafter `@ec4c13c2` automatically with zero Hugging Face token required):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-bf16-tessera-1x-spark && cd qwen4-35b-a3b-bf16-tessera-1x-spark
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

Or enable the optional **6.0M NVFP4 KV** profile (`+100%` KV capacity):

```bash
tesserax --recipe . --profile kv6m serve --host 0.0.0.0 --port 8100
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** (`sm_121a`)
- **~117 GB** free local NVMe for the official BF16 checkpoint (`106 GB` on disk, including the 38.2 GiB mmap-backed sharded PLE table) + DFlash2 drafter (`387 MB`)
- **Tessera** (`tesserax >=0.7.7`, `db19c14181fb73b92fc6e582f2fa30cfbdebe003` or later)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears and all 256 routed 3D MoE experts |
| `--head-dtype` | `mxfp8` | Full Blackwell MXFP8 `lm_head` (`-16.6%` cross-version/cross-host exact 248K KL vs prior PRO 6000 `@c06f0c19` `int4_g32` baseline: `0.03578` vs `0.04288`, `92.93%` top-1) |
| `[weights].extra` | `DFlash2-exlr8-k4@ec4c13c2` | Pinned external DFlash2 speculative drafter (`77.05%` bench accept / `3.70 tok/step`, `+18.3%` prose vs `v0.7.7` no-drafter) |
| `[lower] compute` | `bf16` | BF16 Blackwell Tensor Core compute (uses native `v0.7.7` BM=4 grouped MXFP8 decode and `mma_mx8` MoE prefill) |
| `[lower] shape` | `spec:suffix_max = 128` + 3 `rows=1..256,chip=sm_121` knobs | 0-TV suffix speculative matching plus 3 lossless `sm_121` decode/verify knobs (`cuda_picked_bf16:grp_min_rows=8`, `cuda_mxfp8_verify:m16_min_blocks=2`, `cuda_mxfp8_verify:min_groups=48`; `234/234` 0-spill, bit-exact `0.00000` paired KL vs stock `v0.7.7`) |
| `--kv-dtype` | `fp8` (`nvfp4` in `kv6m`) | FP8 KV cache for the 10 Qwen Sparse Attention layers (`3.0M` tokens default, `6.0M` with `--profile kv6m`) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `3145728` (`6291456` in `kv6m`) | `3× 1M` pooled FP8 KV (`34.84 GiB` min `MemAvailable` during published bench / `28.90 GiB` across full cert for OS + mmap PLE page cache) |
| `--slots` | `16` | 16 concurrent continuous-batched slots |
| `--max-batch-rows` | `4096` | Prefill chunk size supporting `3,048 / 3,652 / 3,986 tok/s` cold prefill (up to `3,969 / 4,224 / 4,069` across runs) and `4,257 t/s` RealMark prefill floor |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`0.13 s` cached 128K TTFT, `96.40%` overall / `99.47%` measured RealMark hit rate) |
| `--guided` | enabled | Native FSM guided decoding (JSON / grammar constraints) |
| `--sampling-defaults` | `model` | Applies `T=0.7`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.15` from `[config."generation_config.json"]` when requests omit sampling params (17/17 `sampling-sweep.py` winner: `1.0000`, `0%` loops) |

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× DGX Spark (BF16→MXFP8 + DFlash2, tesserax v0.7.7)](docs/realmark.png)

Measured `2026-12-14` on the locked default recipe (`tesserax v0.7.7` `db19c141`, official `Qwen/Qwen4-35B-A3B@c93e56b8` repacked to MXFP8 dense/3D-MoE/head, DFlash2 `@ec4c13c2`, `3.0M` FP8 KV, `16` slots, `max_batch_rows = 4096`, `spec:suffix_max = 128`, 3 scoped `sm_121` verify knobs, locked `T=0.7 / min_p=0.15`, `reuse_prefix = true`, `guided = true`) with `kindlingai/realmark` (`ripal-v19` `9ee7e1f`, `--lanes 1 2 4 --probe`, `--extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'`): **RIPAL `1,959.6` Grade `B-`** (**`+162.9 pts`** vs `v0.7.2` `1,796.7`; `C=1 1,556.0 [75.9% C, acc-adj 1,359.2]`, `C=2 1,946.4 [83.3% B, acc-adj 1,813.5]`, `C=4 2,484.6 [144.3 t/s agg, 89.0% B+, acc-adj 2,286.0]`; `48/48` load-completed, `0` API errors, `96.40%` overall / `99.47%` measured-lane prefix cache, `4,257 t/s` `C=1` prefill floor, `28.90 GiB` min host `MemAvailable` across Stage B). *Caveats:* `C=4` had `1` `response_failures` (`max_tokens` without thinking), and `summary.json` marks all 3 lanes `valid=false` / `with_failures_or_unverified_mix` (`0/16` exact-match `task_accuracy` across all 3 lanes, `mix_valid=false` on `C=1/C=2`, card footnotes on mixed records/lookup misses and `<70%` word overlap on `3/2/5` tasks).

## Other sizes

- Want maximum throughput and `4.19M` FP8 KV on DGX Spark using pre-quantized EXLR8 k4 (native `Q8_0` dense+head) + DFlash2? See the [1× DGX Spark EXLR8 k4 recipe](../exlr8-tessera/README.md).
- Running on a 96 GB workstation GPU? See the [1× RTX PRO 6000 Tessera recipe](../../../rtx-pro-6000/1x/bf16-tessera/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) **`>=0.7.7`** (`db19c14181fb73b92fc6e582f2fa30cfbdebe003`)
- Weights: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c93e56b88723044caa5fb44d752795e41f7a0cc8`)
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
