# Qwen4-35B-A3B EXLR8 k4 on 1× DGX Spark (GB10)

![Recipe Card](docs/card.png)

Native single-Spark CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 40.96 GB host-resident PLE n-gram table, BF16 vision tower, native MTP-3 drafter, and native 1M context) in **EXLR8 `k4`** (`4.00 bpw`, `pmul1x-f16` codebook) on **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** with [Tessera](https://github.com/kindlingai/tessera) `>=0.6.4`. On stock Tessera `v0.6.4` (`2c2d9771c`), the shipped `k4` + updated native `mtp = 3` (`guided = true`) + `2M` (`2× 1M`) pooled FP8 KV (`8` slots) configuration sizes at `52.18 GB` (`48.59 GiB`), leaving `67.97 GiB` (`72.98 GB`) of estimated unified RAM headroom for Linux and the `38.15 GiB` PLE table.

## Results

Benchmarked and verified `2026-12-07` on 1× NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121a`, local NVMe) with stock released `tesserax v0.6.4` (`2c2d9771ce6d298d34c3fbbe3187a43de88754a0`) and `recipe.toml` (pinning `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4@35101689`, `exlr8-manifest-k4.safetensors`, `4.00 bpw` `pmul1x-f16`, updated native MTP drafter; benchmark runs launched stock `v0.6.4` via `--recipe <dir> --model <local_overlay>` with verified `dense/exlr8-mtp.safetensors` SHA-256 `a2e932c1...`, and a separate anonymous cold fetch verified the pinned `@35101689` `k4` tree):

- **Shipped `MTP-3 + 2M` FP8 KV (`k4-mxfp8-mtp3-2m-fp8`, `8` slots, `guided = true`, 23 `sm_121`-scoped launch knobs; `v0.6.4` SparkDash DecodeBench, greedy `T=0.0` harness setting, `thinking=true`, `400 max_tokens`, not server default):** **`148.4 tok/s`** structured, **`124.5 tok/s`** JSON, **`113.4 tok/s`** code, **`93.0 tok/s`** prose (`C=1`), **`107.9 tok/s`** at `32K` context (`C=1`), **`196.0 tok/s`** structured at `C=2`, **`312.4 tok/s`** structured (`247.4` JSON / `226.1` code / `196.9` prose) at `C=4`, **`497.8 tok/s`** structured (`344.0` JSON / `310.2` code / `282.5` prose) at `C=8`, and **`4,293 / 3,851 / 3,718 / 3,512 tok/s`** cold prefill (`2K / 8K / 32K / 128K`, `cachedTokens=0`).
- **Official RealMark `C=1, 2, 4` (`--probe`, thinking OFF, server-default `T=0.7`):** **`2,259.3 B-`** RIPAL score (`48/48` tasks completed, **`0` hex-ID corruption**, `0` API errors, `41.17%` MTP acceptance / `2.214 tok/step`): `C=1` **`1,889.2`** (`85.2 t/s` decode, `100K` ctx, `76.9% C`), `C=2` **`2,290.8`** (`125.7 t/s` agg, `173K` ctx, `80.3% B-`), and `C=4` **`2,664.7`** (**`183.9 t/s` agg**, **`321K` ctx**, **`91.5% A-`**).
- **Official SparkDash Quality v2 (greedy `T=0.0` harness setting, not server default; `C=8`, `1,238` attempted / `1,220` scored, `18` budget truncations [`4` State tracking, `14` MMLU-Pro], `0` API errors):** **`96.6%`** suite-reported score over scored items (`95% CI 95.6-97.5%`): QA **`98.0%`** (`147/150`), Reasoning **`99.0%`** (`198/200`), Arithmetic chain **`100.0%`** (`200/200`), State tracking **`96.4%`** (`189/196`), GSM8K Platinum **`98.9%`** (`186/188`), and MMLU-Pro **`87.1%`** (`249/286`).
- **Official SparkDash Tool Eval (greedy `T=0.0` harness setting, not server default; `69` scenarios, `regular` preset):** **`93.0 / 100`** (`Excellent`, deployability `82.0`, `60` pass / `8` partial / `1` fail).
- **Long-context Needle recall & Vision:** `185K`-context Needle recall **PASS** (`184,669` prompt tokens in `56.85 s`, `3,248.4` prompt tok/s end-to-end, reply `AMBER-7429-FALCON`); `64x64` Vision probe **PASS** (`1.82 s`).
- **Memory & kernel hygiene (`tesserax v0.6.4 size` + `check-kernels`):** **`52.18 GB` (`48.59 GiB`)** unified need (`20.65 GiB` weights+MTP, `26.70 GiB` KV, `0.29 GiB` scratch, `0.95 GiB` load copy; `fits=true`, `+67.97 GiB` estimated headroom). Across the final contiguous benchmark run window (`909` consecutive ~5s samples, `2026-12-07T21:29:09Z` to `22:49:23Z`), live `MemAvailable` stayed `>= 56.99 GiB` (`117.84 GiB` pre-boot, `66.80 GiB` post-boot, `60.62 GiB` end), leaving room for Linux and the `38.15 GiB` PLE table. Offline `check-kernels --arch sm_121 --max-spills 0` passed **`227/227` OK with `0` spilling kernels**.
- **4-suite full-vocab KL vs BF16 (`EXLR8-k4`, `4.00 bpw` `pmul1x-f16`):** `H2H_80x4096` **`0.06138`** (`92.47%` top-1), `WikiText_64x4096` **`0.03335`** (`92.80%` top-1), held-out `Final_80x4096` **`0.10810`** (`90.88%` top-1), and `Long_4x32768` **`0.02977`** (`92.56%` top-1).
- **Phase-aware model sampling defaults (`sampling_defaults = "model"`, `tesserax >=0.6.4`):** `recipe.toml` sets `temperature=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` in `[config."generation_config.json"]` and enables `sampling_defaults = "model"`, so requests omitting sampling parameters inherit phase-aware sampling automatically. Verified live on stock `v0.6.4 + @35101689` via `--recipe <dir>` (warm-cache restart from the isolated smoke cache) with zero sampling overrides (`max_tokens=2048`): Thinking-ON **`23/24`** (`95.8%`, `0.9625` composite, `24/24` with `reasoning_content`, `100%` JSON, `0%` loop, `1/24` length truncation on `prose_prefix_cache` seed `42`, `gate_ok=True`) and Thinking-OFF **`24/24`** (`100%`, `1.000` composite, `0/24` with `reasoning_content`, `100%` JSON, `0%` loop/truncation, `gate_ok=True`); historical `recipes#83` sweep on the prior MTP revision passed `24/24` Thinking-ON + `24/24` Thinking-OFF.

| Config | Engine build | Code / Prose / Structured / JSON (tok/s, C=1, T=0.0) | Prefill 2K / 8K / 32K / 128K (tok/s) | C=2 / C=4 / C=8 agg (tok/s, T=0.0) | `tesserax size` (2M KV) |
|---|---|---:|---:|---:|---:|
| `k4-mxfp8-mtp3-2m-fp8` (default, shipped `mtp = 3`) | `v0.6.4` (`2c2d9771c`) | **113.4** / **93.0** / **148.4** / **124.5** | **4,293** / **3,851** / **3,718** / **3,512** | **196.0** / **312.4** / **497.8** | 52.18 GB (48.59 GiB) |
| `k4-mxfp8-2m-fp8` (non-MTP, historical) | `a6ac4b76f` | 71.9 / 71.6 / 71.8 / 71.5 | 4,653 / 3,962 / 3,848 / n/a | n/a / 189.7 / 311.5 | 48.15 GB (44.84 GiB) |

![RealMark C=1, 2, 4](docs/realmark.png)

![SparkDash Decode Structured](docs/sparkdash-decode-structured.png)

![SparkDash Decode Code](docs/sparkdash-decode-code.png)

![SparkDash Prefill](docs/sparkdash-prefill.png)

![SparkDash Quality v2](docs/sparkdash-quality.png)

![SparkDash Tool Eval](docs/sparkdash-tool-eval.png)

## Quickstart

1. Install **Tessera** `v0.6.4` or later:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Start directly from `kindlingai/recipes` (post-merge catalog install via `tesserax --recipe kindling:qwen4-35b-a3b serve` or `tesserax --recipe catalog:qwen4 serve`: Tessera selects the 128 GB DGX Spark `k4` + `MTP-3` + `2M KV` tier automatically and downloads only the `k4` expert shards, shared BF16 `dense/` with the updated native MTP drafter, `manifests/exlr8-manifest-k4.safetensors`, and `ple/`):

```bash
tesserax --recipe kindling:qwen4-35b-a3b serve --host 0.0.0.0 --port 8100
```

Or fetch the recipe folder locally first:

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-spark && cd qwen4-35b-a3b-exlr8-tessera-1x-spark
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion (omitted sampling parameters automatically inherit `temperature=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` via `sampling_defaults = "model"`):

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about local inference."}],
  "max_tokens": 2048
}'
```

To download weights manually (`k4` only, skipping `k2`, `k3`, and `k4.5`) and run `tesserax serve` directly: note that `--model` bypasses `recipe.toml` completely, omitting both the 23 `[lower].shape` overrides and the recipe's `[config."generation_config.json"]` overlay. At the pinned HF revision, the repository's `generation_config.json` sets `temperature=1.0` without `think_temperature` or `min_p`, so the direct `--model` command below is **not sampling-equivalent** to the recipe; use `--recipe .` above for the measured settings:

```bash
hf download kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4 \
  --revision 35101689b2f1690ab8e05f55fdf99abe02a21687 \
  --exclude "experts/*.k2.safetensors" \
  --exclude "experts/*.k3.safetensors" \
  --exclude "experts/*.k4p5.safetensors" \
  --exclude "manifests/exlr8-manifest-k4.5.safetensors" \
  --local-dir ./Qwen4-35B-A3B-exlr8-k2-k3-k4

tesserax --model ./Qwen4-35B-A3B-exlr8-k2-k3-k4 serve \
  --host 0.0.0.0 --port 8100 \
  --served-model-name qwen4-35b-a3b \
  --manifest k4 \
  --weight-dtype mxfp8 \
  --head-dtype int4_g32 \
  --dtype :operand=bf16 \
  --kv-dtype fp8 \
  --max-model-len 1048576 \
  --kv-cache-tokens 2097152 \
  --slots 8 \
  --max-batch-rows 1024 \
  --reuse-prefix \
  --mtp 3 \
  --guided \
  --sampling-defaults model
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified memory, `sm_121a`)**
- **~70 GB** free local NVMe for `k4` + `dense/` + `ple/` (`65.68 GB` / `61.17 GiB` on disk; `~105 GB` if downloading all widths)
- **Tessera** `>=0.6.4` (`2c2d9771ce6d298d34c3fbbe3187a43de88754a0` or later; required for CUDA split-K output-gate fusion, batched MTP `guided`/`min_tokens` support, `think_temperature` GPU `Pick::Draw`, all 23 `,chip=sm_121` `[lower].shape` keys, and Qwen4 kernel optimizations)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4.00 bpw `pmul1x-f16` routed experts (`16.11 GB`) via `manifests/exlr8-manifest-k4.safetensors` (+0 B VRAM overrides) |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell (`sm_120+` / `sm_121a`) |
| `--head-dtype` | `int4_g32` | Group-32 INT4 `lm_head` (`0.29 GB` vs `1.02 GB` BF16) |
| `--dtype` | `:operand=bf16` | BF16 Tensor Core compute (`[lower] compute = "bf16"` in `recipe.toml`, default `f32` activations) |
| `[lower].shape` | 23 `,chip=sm_121` entries | GB10 (`sm_121`) launch-knob overrides (`rows=1..1` decode, `rows=2..16` MTP verify, `rows=17..1024` prefill; `0` spills, ignored by non-GB10 GPUs) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`26.70 GiB` with `mtp = 3` for 2M pooled tokens on `v0.6.4`) |
| `--max-model-len` | `1048576` | Full native 1M context window |
| `--kv-cache-tokens` | `2097152` | `2× 1M` pooled FP8 KV capacity (`48.59 GiB` need with `mtp = 3`, `+67.97 GiB` estimated headroom on 128 GB GB10) |
| `--slots` | `8` | Up to 8 concurrent continuous-batched requests |
| `--max-batch-rows` | `1024` | Prefill chunk size tuned for GB10 throughput |
| `--mtp` | `3` | Native multi-token prediction speculative decoding (depth 3, enabled by default) |
| `--guided` | enabled | Leaves the `tesserax size` estimate unchanged (`52,176,308,352` B); enabled because on stock `v0.6.4` the `min_tokens=400` at `T=0.0` Markdown-table gate probe ran `77.91` tok/s end-to-end with `guided = true` vs `57.3` tok/s without it (per-request spec counters read `0` on that single probe; other constraint types were not tested) |
| `--sampling-defaults` | `model` | Applies `T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` from `[config."generation_config.json"]` when requests omit sampling params |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots (honored by both non-MTP and batched MTP paths) |

## Running without MTP

Native `mtp = 3` is enabled by default in `recipe.toml` (and the batched MTP path honors `--reuse-prefix`). To run without MTP (saving ~`4 GB` of drafter/KV memory), fetch a local copy of the recipe, remove the `mtp = 3` line from `recipe.toml`, and launch with `tesserax --recipe . serve --host 0.0.0.0 --port 8100`.

## Other sizes

- **16 GB RTX GPU (`k2`):** [1× RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md) (`15.91 GB` / `14.82 GiB`, 128K FP8 KV)
- **24 GB RTX GPU (`k3` / `bit250` / `k2`):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md) (`256K` FP8 KV, `126.3 tok/s` / `202.9 tok/s` `C=4`, `199.6 tok/s` with `bit250` + `--mtp 2`)
- **32 GB RTX GPU (`k4`):** [1× RTX 5090 (32 GB) EXLR8 `k4`](../../../rtx-5090/1x/exlr8-tessera/README.md)
- **Unquantized BF16 on DGX Spark:** [1× DGX Spark BF16 Tessera recipe](../bf16-tessera/README.md)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [16 GB Mac (`k2`)](../../../mac-16gb/1x/exlr8-tessera/README.md), [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32–48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64–128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-spark` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.4` (`2c2d9771ce6d298d34c3fbbe3187a43de88754a0`; SparkDash Decode/Prefill/Quality v2/Tool Eval, RealMark C=1/2/4, Needle, Vision, sizing, and spill checks verified live on stock `v0.6.4` via `--recipe <dir> --model <local_overlay>` with verified `dense/exlr8-mtp.safetensors` SHA-256 `a2e932c1...`). Separate anonymous local `--recipe <dir>` smoke (official 1-liner `v0.6.4` install in the user home; server launched with isolated `HOME` + `XDG_CACHE_HOME`, no `--model`, no `HF_TOKEN`): the cold boot downloaded only the pinned `@35101689` `62 GiB` `k4` tree (`0` non-`k4` shards, drafter SHA-256 `a2e932c1...`), booted MTP-3 cleanly (`6322 s` total including anonymous HF download; `187.1 s` post-download ready), and served `/v1/models` (its initial `max_tokens=512` chat probe spent all `512` tokens in reasoning with empty `content`); a restarted warm-cache server on that same isolated cache (ready in `116.3 s`) served default-sampling `/v1/chat/completions` with `max_tokens=2048` (`finish_reason=stop`, non-empty answer, `463/779` MTP accepted tokens over `231` steps in `/metrics`) and passed the locked `24+24` server-default sampling battery. Post-merge catalog lookup remains separate after merge.
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`35101689b2f1690ab8e05f55fdf99abe02a21687`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`).

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
