# Qwen4-35B-A3B FP8 on 1× DGX Spark (Tessera · MXFP8 + DFlash2)

![Recipe Card](docs/card.png)

Native single-node CUDA inference for **Qwen4-35B-A3B** from the official **`Qwen/Qwen4-35B-A3B-FP8`** checkpoint (`~56 GB` download and **`~20 GB` native FP8 PLE** — half the disk and memory footprint of the `112 GB` BF16 checkpoint) with native BF16 dense/attention linears, Blackwell load-time **MXFP8 repacking of all 256 routed 3D MoE experts and MXFP8 `lm_head`**, **DFlash2 speculative decoding** (`@ec4c13c2`), **4.0M pooled FP8 KV across 16 slots** (optional **`--profile kv65m`** for **6.5M pooled NVFP4 KV across 16 slots**), `max_batch_rows = 4096`, 4 `sm_121`-scoped decode/verify launch knobs (default `suffix_max = 15`), stateful prefix reuse, guided decoding, Vision support, and locked model sampling defaults (`T = 0.7`, `think_temperature = 1.0`, `min_p = 0.15`) on **1× NVIDIA DGX Spark (GB10, 128 GB unified)** using [Tessera `v0.8.0`](https://github.com/kindlingai/tessera/releases/tag/v0.8.0) (**zero env vars required**).

## Results

Measured `2026-12-15` on 1× NVIDIA DGX Spark (GB10, `128 GB` unified / `123.79 GiB` usable, `sm_121a`, local NVMe) using the official **`tesserax v0.8.0`** release binary (`cebe80fc73e289796c940bb5f0e2ec3f3ba96d00`, `aarch64-linux`, `features=cuda,rocm`) across Tiers 0–5 (`size`, `check-kernels --arch sm_121a`, `bench.py --effort off --runs 6`, Vision parity, `kindlingai/realmark`, `kindlingai/businessmark` Light, `sampling-sweep.py`, `recipe-harness-tests`, cold anonymous HF pull, and 5-min `C=4` soak; full-vocab 248K FP64 `kl-eval` inherited from the unchanged weights/head/KV-precision bundle measurement):

- **Decode (`C=1`, `runs=6`):** **`117.7 tok/s`** code (`[111.7, 126.9]`, `summary.runs = 5` of `6` after run 0 `suspect characters`), **`55.4 tok/s`** prose (`[53.1, 58.4]`, `6/6` clean, **`+41.0%`** vs same-SHA no-drafter `39.3 tok/s`), **`167.2 tok/s`** structured (`[156.3, 174.9]`, `6/6` clean), **`163.5 tok/s`** counting (`[162.3, 164.6]`, `6/6` clean; `182.9–188.0 ms` TTFT; DFlash2 `/metrics` delta **`75.96%`** acceptance / `3.70 tok/step` across `13,440` verify steps, incl. `451/885` suffix hits). Same-SHA no-drafter control (`runs=3`, `RESULT: PASS`): `39.9` code / `39.3` prose / `39.6` structured / `41.5` counting tok/s.
- **4-Boot ABBA (`tesserax v0.8.0`, combined change — locked recipe [drop `spec:suffix_max = 128` + 4 `sm_121` knobs] vs stock `v0.8.0` + legacy `spec:suffix_max = 128`, `runs=3`/boot):** Zero-overlap wins on prose **`+9.1%`** (`53.55 -> 58.45 tok/s`; `A 52.9/54.2` vs `B 59.2/57.7`), `C=4` **`+8.4%`** (`125.60 -> 136.10 tok/s`; `A 122.1/129.1` vs `B 137.0/135.2`), and verify step time **`-6.5%`** (`21.47 -> 20.07 ms/step`; `A 21.69/21.25` vs `B 20.09/20.05`); zero-overlap regressions on 8K prefill **`-6.5%`** (`3,358 -> 3,139`; `A 3,304/3,412` vs `B 3,127/3,150`), 32K prefill **`-3.2%`** (`3,913 -> 3,787`; `A 3,989/3,837` vs `B 3,788/3,785`), 128K prefill **`-0.9%`** (`3,903 -> 3,866`; `A 3,921/3,885` vs `B 3,877/3,855`), `C=16` **`-1.7%`** (`249.5 -> 245.3`; `A 251.7/247.2` vs `B 244.0/246.5`), and counting **`-1.3%`** (`165.2 -> 163.0`; `A 165.6/164.7` vs `B 164.0/162.0`); mean code `+1.3%` (`114.3/121.8 -> 118.3/120.9`) and warm ready `-9.7%` (`91.7/78.2 -> 80.1/73.4 s`) overlapped across boots.
- **Continuous-Batched Concurrency (`16` slots):** **`79.0` (`C=1`) / `126.8` (`C=2`) / `138.1*` (`C=4`) / `188.7` (`C=8`) / `245.5*` (`C=16`) tok/s** aggregate (`37.4 tok/s` per stream at `C=8`, `21.0 tok/s` per stream at `C=16`; `*` 1 `C=4` and 1 `C=16` stream flagged `suspect characters`, `0` HTTP errors).
- **Cold & Cached Prefill (`max_batch_rows = 4096`):** **`3,172 tok/s`** at 8K (`0.14 s` cached), **`3,636 tok/s`** at 32K (`0.14 s` cached), **`3,904 tok/s`** at 128K (**`0.14 s`** cached; post-prefill decode `39.2 / 37.0 / 36.3 tok/s`).
- **Optional `--profile kv65m` (`6.5M` NVFP4 KV, `runs=3`, `tesserax v0.8.0`):** **`128.3`** code (`2/3`) / **`60.0`** prose (`3/3`) / **`171.0`** structured (`3/3`) / **`166.9`** counting (`3/3`) tok/s, `C=1..16` **`60.2* / 201.1* / 137.2 / 186.2 / 245.5 tok/s`** (`*` 1 `C=1` and 1 `C=2` stream flagged `suspect characters`, `0` HTTP errors), cold prefill **`3,033 / 3,741 / 3,738 tok/s`** (`0.13 / 0.13 / 0.15 s` cached TTFT), **128K Needle PASS (`130,669` tok)**, **Count-200 PASS (`3/3`)**, **Prefix Cache PASS (`443/444`)**, **`75.78%`** DFlash2 accept (`3.61 tok/step`), **`20.53 GiB`** (`21,027 MiB`) available post-bench. *`kv65m` bench disclosure:* raw `bench.py` reported `RESULT: FAIL (suspect characters, decode code, 1 streams, 2 streams)` (`0` HTTP errors; `bench.json` omits reply text for `decode.runs`/`concurrency.streams`, `correct.t0` replies clean).
- **RealMark RIPAL (`ripal-v19`, `tesserax v0.8.0`, `C=1, 2, 4 --probe`, server-default temperature, `enable_thinking: false`):** **`1,745.6` Grade `A-`** (**`+79.8 pts`**, `B- -> A-` vs `v0.7.2` `1,665.8 B-`; **`48/48` load-completed**, `0` API errors, `0` `response_failures`, `0` loops, **`99.44%`** measured [`12,350,302/12,419,876` across `152` reqs] / **`96.26%`** overall [`14,860,364/15,438,293` across `194` records] prefix cache, **`4,071 t/s`** `C=1` prefill floor [`3,837 t/s` probe], `43.81%` DFlash2 accept [`22,650/51,704`, `1.84 tok/step`]): `C=1` **`1,369.2`** (`46.7 t/s` decode, `1,975 t/s` prefill, `101K` ctx, `90.5% A-`, acc-adj `1,287.8`), `C=2` **`1,768.3`** (`72.4 t/s` agg, `2,507 t/s` prefill, `174K` ctx, `89.6% B+`, acc-adj `1,684.0`), `C=4` **`2,197.0`** (`112.9 t/s` agg, `1,643.5 t/s` prefill, `321K` ctx, **`91.2% A-`**, acc-adj `2,097.8`), `0.19 s` idle TTFT before / `0.23 s` after, `18.48 GiB` (`18,921 MiB`) `MemAvailable` post-run. *Disclosure:* `ripal-v19` marks all 3 lanes `valid=false` (`task_accuracy` `1/16`, `0/16`, `0/16`; `mix_valid=false` on `C=2`/`C=4`; footnotes note mixed record `L1/T12`, lookup misses `L1/T6` & `L1/T8`, and `<70%` word overlap on `4/2/4` tasks including `C=4 L1/T4` at `0%` expected-word overlap).
- **BusinessMark Light (`bm-light-v1`, `tesserax v0.8.0`, `C=2`, locked sampling, `--preserve-reasoning`):** **`94.84%` Light / `94.79%` (`±3.4`) predicted Quality** (headline `93.81%`, **`5/6` pass/solved `83.3%`**, `0.0%` hard-fail, **`0` `api_errors`**, Speed `28.5`, `49.5` output tok/s, `27.9 min` wall / `55.3 min` serial, `94.25%` cache [`3,118,072/3,308,389`], `71/734` [`9.67%`] hallucinated tool args; failure modes: `missed_trap` ×2 [`bm-appt-03`, `bm-ops-02`], `policy_violation` ×1 [`bm-appt-03`]; `0` tasks flagged `tool_arg_hallucination`/`unsafe_action`/`math_error`/`premature_stop`; per-task: `bm-acct-03 1.0`, `bm-sec-03 1.0`, `bm-web-01 1.0`, `bm-web-03 1.0`, `bm-ops-02 0.997`, `bm-appt-03 0.694`).
- **Full-vocab (248,320) FP64 KL vs native BF16 exact teacher (`tesserax kl-eval`, `32×1024`, 16 Wiki + 16 Code, F32 activations, inherited weights-bundle measurement on unchanged weights/head/KV precision):** **`0.02688`** all-domain KL with default MXFP8 head + FP8 KV (`95%` CI `[0.02206, 0.03161]`; `mw-KL 0.01624`; Wiki `0.03909`, Code `0.01467`; **`93.85%` top-1**, **`99.83%` top-5**, **`+0.24%` ΔPPL**), compared with native BF16 head **`0.02503`** (`94.38%` top-1, `-0.001%` ΔPPL) and rejected `int4_g32` head `0.03655` (`91.99%` top-1, `+0.89%` ΔPPL). Optional `--profile kv65m` (NVFP4 KV) measures **`0.03189`** (`93.28%` top-1, `+0.23%` ΔPPL).
- **Memory, Correctness, Vision, Sampling, Harness, Soak & Compiler Audit (`tesserax v0.8.0`):** `tesserax v0.8.0 size` reports **`93.55 GB` (`87.13 GiB`)** need (`36.26 GiB` weights, `48.75 GiB` KV, `1.63 GiB` scratch, `0.49 GiB` load copy; **`+30.95 GiB` [`33.23 GB`] headroom** on `126.78 GB` available DGX Spark; `1%` dec / `0%` pf fallbacks; `--profile kv65m`: `94.92 GB`, `+29.64 GiB` headroom). Offline `check-kernels --arch sm_121a --max-spills 0` (`nvrtc 13.0`, `/usr/local/cuda/bin/ptxas`): **`228/228` kernels `0/0 B` spills** (`kv65m`: **`229/229`** `0/0 B` spills). Verified live on `tesserax v0.8.0`: **128K Needle PASS (`131,312` tok)**, **Count-200 PASS (`3/3` clean)**, **Stateful Prefix Cache PASS (`478/479`)**, **Vision Parity PASS (`3/3`)**, **`sampling-sweep.py`** (`17` arms × `24` prompts, non-thinking) **tied `1.0000` composite (5 arms: greedy, `0.6/0.1`, `0.7/0.0`, `0.7/0.15`, `0.8/0.15`)** at locked `T=0.7 / min_p=0.15` (`100%` pass, `100%` JSON, `0.0%` loops/trunc/thinkErr, `gate_ok=true`; `11/17` arms PASS), **`recipe-harness-tests`** **`110/110` tasks OK** with **`0` Tessera server/wire protocol errors** (`raw:all 33/33 PASS`, `pi:all 33/33 PASS`, `claude-code 11/11 PASS`; `codex 11/11`, `opencode 11/11`, and clean `hermes` rerun `11/11` tasks OK with `136` client-side `telemetry_egress_attempt` blocks under `macos-sandbox-exec`; initial combined matrix run hit a 30-min server wait cap on the last 4 `hermes` tasks, so `hermes` was rerun cleanly; `dsh` not installed), **Cold Anonymous HF Pull PASS** (`537 s` fetch, `288 s` boot [`251.9 s` engine ready], HTTP 200 DFlash2 chat completion), and **5-min `C=4` Stability Soak PASS** (`191/191` OK, `0` errors, `0` loops, `143.03 tok/s` agg, `18.05 GiB` min avail, `0.0 GiB` swap growth). *Default `v0.8.0` bench disclosure:* raw `bench.py` reported `RESULT: FAIL (suspect characters, decode code, 4 streams, 16 streams)` from 1 `code` run (`run 0`), 1 `C=4` stream, and 1 `C=16` stream flagged `suspect characters` (`0` HTTP errors; `bench.json` omits reply text for `decode.runs`/`concurrency.streams`, consistent with the known upstream Qwen4 box-drawing `U+FFFD` pattern in `recipes#166/#168/#169`; `correct.t0` replies clean).

| Config | Code / Prose / Structured / Counting (tok/s, C=1) | Prefill 8K / 32K / 128K (tok/s) | C=1 / C=2 / C=4 / C=8 / C=16 agg (tok/s) | RealMark RIPAL | BusinessMark Light | Full-vocab KL vs BF16 |
|---|---:|---:|---:|---:|---:|---:|
| `fp8-mxfp8-dflash2-4m-fp8` (default, `v0.8.0`, `4.0M` FP8 KV, `16` slots) | **117.7** / **55.4** / **167.2** / **163.5** | **3,172** / **3,636** / **3,904** | **79.0** / **126.8** / **138.1\*** / **188.7** / **245.5\*** | **1,745.6 A-** | **94.84%** (`94.79% ± 3.4` pred) | **0.02688** (`93.85%` top-1) |
| `--profile kv65m` (`v0.8.0`, `6.5M` NVFP4 KV, `16` slots, `runs=3`, see bench note) | **128.3** / **60.0** / **171.0** / **166.9** | **3,033** / **3,741** / **3,738** | **60.2\*** / **201.1\*** / **137.2** / **186.2** / **245.5** | — | — | **0.03189** (`93.28%` top-1) |

## Quickstart

1. Install **Tessera** (`tesserax >= 0.8.0`):

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Fetch and start this recipe directly (downloads pinned official `Qwen/Qwen4-35B-A3B-FP8@96ea0a85` weights + `DFlash2` drafter `@ec4c13c2` automatically with zero Hugging Face token required):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-fp8-tessera-1x-spark && cd qwen4-35b-a3b-fp8-tessera-1x-spark
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion:

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about local inference."}],
  "max_tokens": 512
}'
```

To run with the optional **6.5M pooled NVFP4 KV** profile across 16 slots (`+62.5%` KV pool, `0.03189` full-vocab KL, `+29.64 GiB` headroom):

```bash
tesserax --recipe . --profile kv65m serve --host 0.0.0.0 --port 8100
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** (`sm_121a`): `>= 87.13 GiB` available unified memory for default `4.0M` FP8 KV (`93.55 GB` sized need, `+30.95 GiB` headroom on an idle 128 GB Spark; `18.05 GiB` lowest `MemAvailable` during 5-min `C=4` soak, `18.48 GiB` post-RealMark `C=4` `321K`)
- **~60 GB** free local NVMe for the official FP8 checkpoint (`56 GB`) + DFlash2 drafter (`~2.4 GB`)
- **Tessera** `>= v0.8.0` (`cebe80fc73e289796c940bb5f0e2ec3f3ba96d00`)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `--weight-dtype` | `mxfp8` | Mandatory Blackwell MXFP8 repacking of all 256 routed 3D MoE experts (`36.26 GiB` weights with native BF16 dense linears + native `20 GB` FP8 PLE) |
| `--head-dtype` | `mxfp8` | Blackwell MXFP8 `lm_head` (`0.02688` full-vocab KL, `93.85%` top-1 vs BF16 exact teacher; native head `0.02503`; rejected `int4_g32` `0.03655`) |
| `extra.draft` | `DFlash2-exlr8-k4@ec4c13c2` | DFlash2 speculative drafter (`75.96%` bench acceptance, `3.70 tok/step`; `+41.0%` prose vs same-SHA no-drafter) |
| `[lower] compute` | `bf16` | BF16 Blackwell Tensor Core compute with default F32 activations (do **not** pin `activations = "bf16"` on Qwen4) |
| `[lower] shape` | 4 `sm_121`-scoped knobs | `cuda_picked_bf16:grp_min_rows=8`, `cuda_mxfp8_verify:m16_min_blocks=2,min_groups=48` (`rows=1..256`), `conv_span_cuda:rtile=4` (`rows=9..64`); drops legacy `spec:suffix_max=128` (default `15`; combined-change 4-boot ABBA zero-overlap `+9.1%` prose / `+8.4%` `C=4` / `-6.5%` verify step, with `-6.5%/-3.2%/-0.9%` 8K/32K/128K prefill, `-1.7%` `C=16`, `-1.3%` counting) |
| `--kv-dtype` | `fp8` | FP8 KV cache for the 10 Qwen Sparse Attention layers (`48.75 GiB` for `4.0M` tokens; optional `nvfp4` `6.5M` via `--profile kv65m`) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `4194304` | `4.0M` pooled FP8 KV across 16 slots (`6,815,744` via `--profile kv65m`) |
| `--slots` | `16` | 16 concurrent continuous-batched slots |
| `--max-batch-rows` | `4096` | Prefill chunk size (`3,172 / 3,636 / 3,904 tok/s` at 8K/32K/128K; `4,071 t/s` RealMark `C=1` prefill floor) |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`99.44%` measured / `96.26%` overall hit across RealMark; `0.14 s` cached 128K TTFT) |
| `--guided` | enabled | Native FSM guided decoding alongside DFlash2 |
| `--sampling-defaults` | `model` | Applies `T=0.7`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.15` from `[config."generation_config.json"]` |

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× DGX Spark (FP8→MXFP8 + DFlash2, tesserax v0.8.0)](docs/realmark.png)

Measured `2026-12-15` on the locked default recipe (official `tesserax v0.8.0` `cebe80fc7`, official `Qwen/Qwen4-35B-A3B-FP8` `@96ea0a85`, DFlash2 `@ec4c13c2`, `4.0M` FP8 KV, `16` slots, `max_batch_rows = 4096`, 4 `sm_121`-scoped decode/verify knobs, default `suffix_max = 15`, `min_p = 0.15`, `reuse_prefix = true` on 1× NVIDIA DGX Spark GB10) with `kindlingai/realmark` (`ripal-v19` `1809867d`, `--model qwen4-35b-a3b --lanes 1 2 4 --probe`, server-default temperature, `enable_thinking: false`): **RIPAL `1,745.6` Grade `A-`** (`+79.8 pts` vs `v0.7.2` `1,665.8 B-`; `48/48` load-completed across `C=1`, `C=2`, and `C=4`, `0` API errors, `0` `response_failures`, `0` loops, **`99.44%`** measured [`12,350,302/12,419,876` across `152` reqs] / **`96.26%`** overall [`14,860,364/15,438,293` across `194` records] prefix cache hits, **`4,071 t/s`** `C=1` prefill floor [`3,837 t/s` probe], `C=1 1,369.2 [90.5% A-, acc-adj 1,287.8]`, `C=2 1,768.3 [89.6% B+, acc-adj 1,684.0]`, `C=4 2,197.0 [91.2% A-, acc-adj 2,097.8]`, `43.81%` DFlash2 accept [`22,650/51,704`, `1.84 tok/step`], `0.19 s` idle TTFT before / `0.23 s` after, `18.48 GiB` [`18,921 MiB`] `MemAvailable` post-run; `ripal-v19` marks all 3 lanes `valid=false` on strict exact-match `task_accuracy` `1/16, 0/16, 0/16` and `mix_valid=false` on `C=2`/`C=4`).

## Verification Scorecard (2026-12-15 09:30 UTC)

- **Engine:** official `tesserax v0.8.0` (`cebe80fc73e289796c940bb5f0e2ec3f3ba96d00`, `aarch64-linux`, `features=cuda,rocm`) | **Weights:** `Qwen/Qwen4-35B-A3B-FP8@96ea0a8503cae69ab63ba4710bce595e50d2998e` + `kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4@ec4c13c2345b646b92a2dcff0f6715f6da517fb8`
- **Host:** 1× NVIDIA DGX Spark (`GB10`, `128 GB` unified / `123.79 GiB` usable, `sm_121a`, warm kernel cache `82.4 s` ready; `kv65m` `78.2 s`)

| Tier | Gate | Status | Verified Evidence |
|---|---|---|---|
| 0 | Static, Size, Spills, Lint, Privacy (`v0.8.0`) | ✅ | `fits=true` (`93.55 GB`, `+30.95 GiB` headroom; `kv65m`: `94.92 GB`, `+29.64 GiB`), **`228/228`** `0/0 B` spills (`kv65m`: **`229/229`**, `nvrtc 13.0`, `/usr/local/cuda/bin/ptxas`), `dec=1%`/`pf=0%` fallbacks, repo linters PASS, `0` scrub hits |
| 1 | SparkDash / `bench.py` (`v0.8.0`, `T=0`, `runs=6`) | ✅ | `117.7 / 55.4 (+41.0% vs nodraft 39.3) / 167.2 / 163.5` tok/s, `C=1..16: 79.0 / 126.8 / 138.1* / 188.7 / 245.5*`, `8K/32K/128K: 3,172 / 3,636 / 3,904` (`0.14 s` cached), `128K` needle PASS (`131,312` tok), `Count-200` `3/3` PASS, `478/479` cache, `75.96%` spec accept (`kv65m`: `128.3/60.0/171.0/166.9`; 4-boot ABBA zero-overlap `+9.1%` prose / `+8.4%` C=4 / `-6.5%` verify step vs `-6.5%/-3.2%/-0.9%` PF, `-1.7%` C=16, `-1.3%` counting; see `suspect characters` disclosures in Results) |
| 2A | RealMark (`v0.8.0`, `ripal-v19`, `enable_thinking: false`) | ✅ | **`1,745.6 A-`** (`+79.8 pts` vs `v0.7.2`, `48/48` load-completed, `0` API errors, `0` `response_failures`, `0` loops, `99.44%` measured / `96.26%` overall prefix cache, `4,071 t/s` floor, `18.48 GiB` post-run avail; `ripal-v19 valid=false` incl. `C=4 L1/T4 0%` overlap — see Results) |
| 2B | BusinessMark Light (`v0.8.0`, `bm-light-v1`, `C=2`, locked sampling) | ✅ | **`94.84%` Light / `94.79% ± 3.4` pred Quality** (headline `93.81%`, `5/6` solved `83.3%`, `0.0%` hard-fail, **`0` `api_errors`**, Speed `28.5`, `49.5` out tok/s, `94.25%` cache, `71/734` hallucinated tool args; failure modes: `missed_trap` ×2 [`bm-appt-03`, `bm-ops-02`], `policy_violation` ×1 [`bm-appt-03`]; `0` tasks flagged `tool_arg_hallucination`/`unsafe_action`/`math_error`/`premature_stop`) |
| 3 | `sampling-sweep.py` (`v0.8.0`, `qwen4` preset, `17×24`) | ✅ | Non-thinking `T=0.7 / min_p=0.15` tied **`1.0000`** (5 arms; `100%` pass, `100%` JSON, `0.0%` loops/trunc/thinkErr, `gate_ok=true`; `11/17` arms PASS; `think_temperature=1.0` not separately swept) |
| 4 | `recipe-harness-tests` (`v0.8.0`, `c822f22a`, `macos-sandbox-exec`) | ✅ | `raw:all` **`33/33` PASS**, `pi:all` **`33/33` PASS**, `claude-code` **`11/11` PASS**; `codex` `11/11`, `opencode` `11/11`, clean `hermes` rerun `11/11` tasks OK, **`0` Tessera server/wire protocol errors** (`110/110` tasks OK; `136` client telemetry egress blocks; initial combined matrix hit 30-min wait cap on last 4 `hermes` tasks; `dsh` not installed) |
| 5 | Vision, Cold-Pull, Soak (`v0.8.0`) + KL (inherited) | ✅ | Vision **`3/3` PASS** (`v0.8.0`); Cold anon HF pull **PASS** (`537 s` fetch, `288 s` boot / `251.9 s` ready, HTTP 200 DFlash2 chat); 5-min `C=4` soak **PASS** (`191/191` OK, `0` err, `0` loops, `143.03 tok/s`, `18.05 GiB` min avail, `0.0 GiB` swap growth); inherited 248K FP64 KL `0.02688` (`mw-KL 0.01624`, `93.85%` top-1, native head `0.02503`, `kv65m` `0.03189`) |

## Other sizes

- Want maximum throughput and lowest memory footprint on 1× DGX Spark? See the [1× DGX Spark EXLR8 k4 recipe](../exlr8-tessera/README.md).
- Want the full `112 GB` BF16 checkpoint on 1× DGX Spark? See the [1× DGX Spark BF16 Tessera recipe](../bf16-tessera/README.md).
- Running on a 96 GB RTX PRO 6000 Blackwell? See the [1× RTX PRO 6000 FP8 Tessera recipe](../../../rtx-pro-6000/1x/fp8-tessera/README.md).
- Running on a 32 GB RTX 5090? See the [1× RTX 5090 EXLR8 k4 recipe](../../../rtx-5090/1x/exlr8-tessera/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-fp8-tessera-1x-spark` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) **`v0.8.0`** (`cebe80fc73e289796c940bb5f0e2ec3f3ba96d00`)
- Weights: [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (`96ea0a8503cae69ab63ba4710bce595e50d2998e`)
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8).
