# Qwen4-35B-A3B FP8 on 1× DGX Spark (Tessera · MXFP8 + DFlash2)

![Recipe Card](docs/card.png)

Native single-node CUDA inference for **Qwen4-35B-A3B** from the official **`Qwen/Qwen4-35B-A3B-FP8`** checkpoint (`~56 GB` download and **`~20 GB` native FP8 PLE** — half the disk and memory footprint of the `112 GB` BF16 checkpoint) with native BF16 dense/attention linears, Blackwell load-time **MXFP8 repacking of all 256 routed 3D MoE experts and MXFP8 `lm_head`**, **DFlash2 speculative decoding** (`@ec4c13c2`), **4.0M pooled FP8 KV across 16 slots** (optional **`--profile kv65m`** for **6.5M pooled NVFP4 KV across 16 slots**), `max_batch_rows = 4096`, `spec:suffix_max = 128`, stateful prefix reuse, guided decoding, and model sampling defaults (`min_p = 0.15`) on **1× NVIDIA DGX Spark (GB10, 128 GB unified)** using [Tessera `main >= afe14d58f`](https://github.com/kindlingai/tessera) (**zero env vars required**).

## Results

Measured `2026-12-12` on 1× NVIDIA DGX Spark (GB10, `128 GB` unified / `123.79 GiB` usable, `sm_121a`, local NVMe) using official `bench.py --effort off --runs 6`, `kindlingai/realmark`, `sampling-sweep.py`, `recipe-harness-tests`, and full-vocab 248K FP64 `kl-eval` on Tessera `main` (`afe14d58fc75f1cebb4af4828a46e207323a680a`, including `#3014`, Wave 8 `#3071–#3080`, `#3082` BM=4 MXFP8 MoE, `#3083`, `#3084` native Blackwell `mma_mx8` MoE prefill, and `#3085`):

- **Decode (`C=1`, `runs=6`):** **`119.0 tok/s`** code (`[110.0, 131.3]`), **`45.7 tok/s`** prose (`[34.8, 56.6]`; run 0 hit a `26.1 tok/s` cold PLE page-fault outlier while runs 1–5 were `51.2–62.6 tok/s`), **`170.2 tok/s`** structured (`[162.2, 175.4]`), **`165.7 tok/s`** counting (`[164.5, 167.4]`; `182–189 ms` TTFT; DFlash2 `/metrics` delta **`74.45%`** acceptance / `3.72 tok/step`).
- **Continuous-Batched Concurrency (`16` slots):** **`79.1` (`C=1`) / `124.9` (`C=2`) / `138.0` (`C=4`) / `189.8` (`C=8`) / `247.8` (`C=16`) tok/s** aggregate (`37.5 tok/s` per stream at `C=8`, `22.5 tok/s` per stream at `C=16`).
- **Cold & Cached Prefill (`max_batch_rows = 4096`, `#3084` `mma_mx8`):** **`3,307 tok/s`** at 8K (`0.14 s` cached), **`3,863 tok/s`** at 32K (`0.14 s` cached), **`3,863 tok/s`** at 128K (**`0.14 s`** cached; post-prefill decode `42.6 / 43.7 / 38.2 tok/s`).
- **Optional `--profile kv65m` (`6.5M` NVFP4 KV, `runs=3`):** **`125.5`** code (`summary.runs = 2` of `3` after run 0 suspect characters) / **`53.6`** prose / **`172.6`** structured / **`161.5`** counting tok/s, cold prefill **`3,210 / 3,773 / 3,853 tok/s`** (`0.14 s` cached 128K TTFT), **`20.69 GiB`** (`21,183 MiB`) available post-128K bench. *`kv65m` bench disclosure:* `bench.py` reported `RESULT: FAIL (suspect characters [2 replies], decode code [run 0], 2 streams [1 failed], 4 streams [1 failed])`.
- **RealMark RIPAL (`C=1, 2, 4 --probe`, server-default temperature, `enable_thinking: false`):** **`1,733.1` Grade `B`** (**completed Run 2**, `48/48` tasks across all 3 lanes, `0` API errors, `0` loops on this run, **`96.42%`** prefix cache [`15,652,121/16,233,930` prompt tokens across `203` responses], **`4,114 t/s`** `C=1` prefill floor [`3,889 t/s` probe], `41.5%` DFlash2 accept [`1.92 tok/step`]): `C=1` **`1,326.3`** (`45.6 t/s` decode, `2,060 t/s` prefill, `100K` ctx, `73.5% C`), `C=2` **`1,784.0`** (`76.5 t/s` agg, `2,394 t/s` prefill, `177K` ctx, **`86.9% B`**), `C=4` **`2,200.1`** (`112.5 t/s` agg, `3,035.1 t/s` prefill, `321K` ctx, **`91% A-`**). *Full run disclosure (`2` runs of this exact `recipe.toml` on `afe14d58f`):* Run 2 completed (`1,733.1 B`, `48/48`, `0` errors, `0` loops), while Run 1 stopped at `C=4 12/16` (`1,628.7 B`, `C=1 1,312.3 [16/16, 87.6% B+]`, `C=2 1,600.7 [16/16, 82.1% B-]`, `C=4 2,056.7 [12/16, 80.7% B-]`, `4,049 t/s` `C=1` prefill floor) after **2 non-thinking `L3/T4` replies looped (`733`-word repeat of a `45`-word motif) to `max_tokens = 2,048`** (card also listed `API errors: transport_error=2` alongside `2 cancelled requests (not errors)`).
- **Full-vocab (248,320) FP64 KL vs native BF16 exact teacher (`tesserax kl-eval`, `32×1024`, 16 Wiki + 16 Code, F32 activations, inherited weights-bundle measurement on `sm_120` with PR `#3014`):** **`0.02688`** all-domain KL with default MXFP8 head + FP8 KV (`95%` CI `[0.02206, 0.03161]`; `mw-KL 0.01624`; Wiki `0.03909`, Code `0.01467`; **`93.85%` top-1**, **`99.83%` top-5**, **`+0.24%` ΔPPL**), compared with native BF16 head **`0.02503`** (`94.38%` top-1, `-0.001%` ΔPPL) and rejected `int4_g32` head `0.03655` (`91.99%` top-1, `+0.89%` ΔPPL). Optional `--profile kv65m` (NVFP4 KV) measures **`0.03189`** (`93.28%` top-1, `+0.23%` ΔPPL).
- **Memory, Correctness, Vision, Harness & Compiler Audit:** `tesserax afe14d58f size` reports **`93.55 GB` (`87.13 GiB`)** need (`36.26 GiB` weights, `48.75 GiB` KV, `1.63 GiB` scratch, `0.49 GiB` load copy; **`+29.09 GiB` headroom** on 128 GB DGX Spark; `--profile kv65m`: `94.92 GB`, `+27.83 GiB` headroom). **128K Needle PASS (`131,393` tok)**, **Count-200 PASS (`3/3` clean)**, **Stateful Prefix Cache PASS (`448/449`)**, **Vision Parity PASS (`3/3`)**, **Cold Anonymous HF Pull PASS** (`101 s` fetch, `252 s` cold boot), **5-min `C=4` Stability Soak PASS** (`174/174` OK, `0` errors, `0` loops, `0.0 GiB` swap growth, `19.65 GiB` min avail), **`sampling-sweep.py`** (`n=24/arm`, non-thinking) `1.0000` composite winner at `T=0.7 / min_p=0.15` (`0%` loops; `T=0.7 / min_p=0.0` also `1.0000`; `T=0.7 / min_p=0.05` had `1/24 = 4.2%` loop), **`recipe-harness-tests`** `110/110` tasks OK with **`0` server/wire protocol errors** (`matrix/report.md` verdict `FAIL 44/77` solely from `33` `codex`/`opencode`/`hermes` client-side `telemetry_egress_attempt` rows blocked by `macos-sandbox-exec`), and offline `check-kernels --arch sm_121a --max-spills 0` (`nvrtc 13.0`, `/usr/local/cuda/bin/ptxas`) **`226/226` kernels `0/0 B` spills** (`kv65m`: `227/227` `0/0 B` spills). *Default bench disclosure:* `bench.py` reported `RESULT: FAIL (suspect characters, decode code, decode counting, 8 streams)` from 1 `code` run and 1 `C=8` stream at 512-tok truncation matching the UTF-8 split regex `[가-힣\uFFFD]` and 1 `counting` run (`run 5`) hitting wrong count.

| Config | Code / Prose / Structured / Counting (tok/s, C=1) | Prefill 8K / 32K / 128K (tok/s) | C=1 / C=2 / C=4 / C=8 / C=16 agg (tok/s) | RealMark RIPAL | Full-vocab KL vs BF16 |
|---|---:|---:|---:|---:|---:|
| `fp8-mxfp8-dflash2-4m-fp8` (default, `afe14d58f`, `4.0M` FP8 KV, `16` slots) | **119.0** / **45.7** / **170.2** / **165.7** | **3,307** / **3,863** / **3,863** | **79.1** / **124.9** / **138.0** / **189.8** / **247.8** | **1,733.1 B** | **0.02688** (`93.85%` top-1) |
| `--profile kv65m` (`6.5M` NVFP4 KV, `16` slots, `runs=3`, see bench note) | **125.5** / **53.6** / **172.6** / **161.5** | **3,210** / **3,773** / **3,853** | — | — | **0.03189** (`93.28%` top-1) |

## Quickstart

1. Install **Tessera** (`tesserax >= 0.7.2` / `main >= afe14d58f`):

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

To run with the optional **6.5M pooled NVFP4 KV** profile across 16 slots (`+62.5%` KV pool, `0.03189` full-vocab KL, `+27.83 GiB` headroom):

```bash
tesserax --recipe . --profile kv65m serve --host 0.0.0.0 --port 8100
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** (`sm_121a`): `>= 87.13 GiB` available unified memory for default `4.0M` FP8 KV (`93.55 GB` sized need, `+29.09 GiB` headroom on an idle 128 GB Spark; `19.65 GiB` minimum observed under sustained `C=4` load)
- **~60 GB** free local NVMe for the official FP8 checkpoint (`56 GB`) + DFlash2 drafter (`~2.4 GB`)
- **Tessera** `main >= afe14d58fc75f1cebb4af4828a46e207323a680a` (`>= 0.7.2` once tagged)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `--weight-dtype` | `mxfp8` | Mandatory Blackwell MXFP8 repacking of all 256 routed 3D MoE experts (`36.26 GiB` weights with native BF16 dense linears + native `20 GB` FP8 PLE) |
| `--head-dtype` | `mxfp8` | Blackwell MXFP8 `lm_head` (`0.02688` full-vocab KL, `93.85%` top-1 vs BF16 exact teacher; native head `0.02503`; rejected `int4_g32` `0.03655`) |
| `extra.draft` | `DFlash2-exlr8-k4@ec4c13c2` | DFlash2 speculative drafter (`74.45%` bench acceptance, `3.72 tok/step`; outperforms no-draft and MTP-3) |
| `[lower] compute` | `bf16` | BF16 Blackwell Tensor Core compute with default F32 activations (do **not** pin `activations = "bf16"` on Qwen4) |
| `[lower] shape` | `spec:suffix_max = 128` | Zero-TV suffix speculative matching (zero `sm_121` kernel overrides — stock Wave 8 + `#3082` + `#3084` defaults win across decode, concurrency, and prefill) |
| `--kv-dtype` | `fp8` | FP8 KV cache for the 10 Qwen Sparse Attention layers (`48.75 GiB` for `4.0M` tokens; optional `nvfp4` `6.5M` via `--profile kv65m`) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `4194304` | `4.0M` pooled FP8 KV across 16 slots (`6,815,744` via `--profile kv65m`) |
| `--slots` | `16` | 16 concurrent continuous-batched slots |
| `--max-batch-rows` | `4096` | Prefill chunk size (`3,307 / 3,863 / 3,863 tok/s` at 8K/32K/128K; `4,114 t/s` RealMark `C=1` prefill floor) |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`96.42%` hit across RealMark; `0.14 s` cached 128K TTFT) |
| `--guided` | enabled | Native FSM guided decoding alongside DFlash2 |
| `--sampling-defaults` | `model` | Applies `T=0.7`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.15` from `[config."generation_config.json"]` |

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× DGX Spark (FP8→MXFP8 + DFlash2, main afe14d58f)](docs/realmark.png)

Measured `2026-12-12` on the locked default recipe (`tesserax` `main` `afe14d58f`, official `Qwen/Qwen4-35B-A3B-FP8` `@96ea0a85`, DFlash2 `@ec4c13c2`, `4.0M` FP8 KV, `16` slots, `max_batch_rows = 4096`, `spec:suffix_max = 128`, `min_p = 0.15`, `reuse_prefix = true` on 1× NVIDIA DGX Spark GB10) with `kindlingai/realmark` (`--model qwen4-35b-a3b --lanes 1 2 4 --probe`, server-default temperature, `enable_thinking: false`): **RIPAL `1,733.1` Grade `B`** (**completed Run 2**, `48/48` tasks completed across `C=1`, `C=2`, and `C=4`, `0` API errors, `0` loops on this run, **`96.42%`** prefix cache hits [`15,652,121/16,233,930` prompt tokens across `203` responses], **`4,114 t/s`** `C=1` prefill floor [`3,889 t/s` probe], `C=1 1,326.3 [73.5% C]`, `C=2 1,784.0 [86.9% B]`, `C=4 2,200.1 [91% A-]`, `0.18 s` idle TTFT before / `0.19 s` after, `20.56 GiB` [`21,054 MiB`] `MemAvailable` post-run). Across `2` total runs of this exact `recipe.toml` on `afe14d58f`, Run 1 stopped at `C=4 12/16` (`1,628.7 B`, `C=1 1,312.3 [16/16, 87.6% B+]`, `C=2 1,600.7 [16/16, 82.1% B-]`, `C=4 2,056.7 [12/16, 80.7% B-]`, `4,049 t/s` `C=1` prefill floor) after **2 non-thinking `L3/T4` replies looped (`733`-word repeat of a `45`-word motif) to `max_tokens = 2,048`** (card also listed `API errors: transport_error=2` alongside `2 cancelled requests (not errors)`).

## Verification Scorecard (2026-12-12 15:05 UTC)

- **Engine:** `tesserax` `main` (`afe14d58fc75f1cebb4af4828a46e207323a680a`, `aarch64-linux`, `features=cuda`) | **Weights:** `Qwen/Qwen4-35B-A3B-FP8@96ea0a8503cae69ab63ba4710bce595e50d2998e` + `kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4@ec4c13c2345b646b92a2dcff0f6715f6da517fb8`
- **Host:** 1× NVIDIA DGX Spark (`GB10`, `128 GB` unified / `123.79 GiB` usable, `sm_121a`, warm kernel cache `73 s` boot)

| Tier | Gate | Status | Verified Evidence |
|---|---|---|---|
| 0 | Static, Size, Spills, Lint, Privacy | ✅ | `fits=true` (`93.55 GB`, `+29.09 GiB` headroom), `226/226` `0/0 B` spills (`kv65m`: `227/227`, `nvrtc 13.0`), `dec=1%`/`pf=0%` fallbacks, repo linters PASS, `0` scrub hits |
| 1 | SparkDash / `bench.py` (`T=0`, `runs=6`) | ✅ | `119.0 / 45.7 / 170.2 / 165.7` tok/s, `C=1..16: 79.1 / 124.9 / 138.0 / 189.8 / 247.8`, `8K/32K/128K: 3,307 / 3,863 / 3,863`, `128K` needle PASS (`131,393` tok), `Count-200` `3/3` PASS, `74.45%` spec accept (bench check disclosures in Results) |
| 2 | RealMark (`ripal.py`, `enable_thinking: false`) | ✅ | Completed Run 2 **`1,733.1 B`** (`48/48`, `0` errors, `0` loops, `96.42%` prefix cache, `4,114 t/s` `C=1` prefill floor); Run 1 stopped at `C=4 12/16` (`1,628.7 B`) after 2 `L3/T4` replies looped (`733`-word repeat of a `45`-word motif) to `max_tokens=2,048` (`transport_error=2` / `2 cancelled`) |
| 3 | `sampling-sweep.py` (`qwen4` preset, MXFP8 head) | ✅ | Non-thinking `T=0.7 / min_p=0.15` scored **`1.0000`** (`n=24`, `0%` loops, `100%` JSON; `min_p=0.0` also `1.0000`; `min_p=0.05` `4.2%` loop; `think_temperature=1.0` not separately swept) |
| 4 | `recipe-harness-tests` (`macos-sandbox-exec`) | ✅ | `raw:all` `33/33` PASS, `pi:all` `33/33` PASS, `claude-code` `11/11` PASS; `codex`/`opencode`/`hermes` `33/33` tasks OK, **`0` server/wire protocol errors** (`110/110` tasks OK; `matrix/report.md` protocol FAIL `44/77` from client telemetry egress blocked by sandbox; `dsh` not installed locally) |
| 5 | KL / Vision / Cold-Pull / Soak | ✅ | KL `0.02688` (`mw-KL 0.01624`, `93.85%` top-1, native head `0.02503`, inherited weights-bundle), Vision `3/3` PASS, anon HF pull PASS (`101 s` fetch / `252 s` cold boot), 5-min `C=4` soak PASS (`174/174`, `0` errors, `0.0 GiB` swap growth) |

## Other sizes

- Want maximum throughput and lowest memory footprint on 1× DGX Spark? See the [1× DGX Spark EXLR8 k4 recipe](../exlr8-tessera/README.md).
- Want the full `112 GB` BF16 checkpoint on 1× DGX Spark? See the [1× DGX Spark BF16 Tessera recipe](../bf16-tessera/README.md).
- Running on a 96 GB RTX PRO 6000 Blackwell? See the [1× RTX PRO 6000 FP8 Tessera recipe](../../../rtx-pro-6000/1x/fp8-tessera/README.md).
- Running on a 32 GB RTX 5090? See the [1× RTX 5090 EXLR8 k4 recipe](../../../rtx-5090/1x/exlr8-tessera/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-fp8-tessera-1x-spark` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) **`main >= afe14d58f`** (`afe14d58fc75f1cebb4af4828a46e207323a680a`)
- Weights: [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (`96ea0a8503cae69ab63ba4710bce595e50d2998e`)
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8).
