# Qwen4-35B-A3B EXLR8 k4 + DFlash2 on 1× DGX Spark (GB10)

![Recipe Card](docs/card.png)

Native single-Spark CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 40.96 GB host-resident PLE n-gram table, BF16 vision tower, and native 1M context) in **EXLR8 `k4`** (`4.00 bpw`, `pmul1x-f16` codebook) with the **DFlash2** block drafter ([kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4)) on **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** with [Tessera](https://github.com/kindlingai/tessera) `>=0.6.5`. On stock Tessera `v0.6.5` (`77396b67d`), the shipped `k4` + DFlash2 (`block 8`, `guided = true`) + `2M` (`2× 1M`) pooled FP8 KV (`8` slots) configuration sizes at `47.37 GB` (`44.12 GiB`), leaving `72.15 GiB` of estimated unified RAM headroom for Linux and the `38.15 GiB` PLE table.

## Results

Benchmarked and verified `2026-12-07` PT on 1× NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121a`, local NVMe) with stock released `tesserax v0.6.5` (`77396b67dc3e003deceffe61bfba21deed2e05c0`) and this `recipe.toml` (re-pinned `2026-12-08` to `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4@161790ba`, weight-identical to the measured v4 snapshot, `exlr8-manifest-k4.safetensors`, `4.00 bpw` `pmul1x-f16`, and `kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4@ec4c13c2`). Runs launched stock `v0.6.5` via `--recipe <dir> --model <local k4 tree> serve --draft <local drafter>` (target manifest SHA-256 matches `@161790ba`; drafter snapshot is the pinned `ec4c13c2` revision). No anonymous cold-cache `--recipe` fetch was run for this config.

- **Shipped DFlash2 + `2M` FP8 KV (`k4-mxfp8-dflash2-2m-fp8`, `8` slots, `guided = true`, 23 `sm_121`-scoped launch knobs; `v0.6.5` SparkDash DecodeBench, greedy `T=0.0` harness setting, `thinking=true`, `400 max_tokens`, not server default):** **`193.0 tok/s`** structured, **`133.1 tok/s`** JSON, **`135.8 tok/s`** code, **`101.1 tok/s`** prose (`C=1`), **`169.6 tok/s`** at `32K` context (`C=1`), **`406.4 tok/s`** structured at `C=2`, **`500.3 tok/s`** structured (`281.6` JSON / `267.8` code / `232.2` prose) at `C=4`, **`799.7 tok/s`** structured (`372.9` JSON / `375.2` code / `328.6` prose) at `C=8`, and **`3,793 / 3,598 / 3,503 / 3,337 tok/s`** cold prefill (`2K / 8K / 32K / 128K`, `cachedTokens=0`). DFlash2 acceptance over the SparkDash run: `59.4%` (`3.18 tok/step`).
- **Official RealMark `C=1, 2, 4` (`--probe`, thinking OFF, server-default `T=0.7`):** **`2,126.3 B-`** RIPAL score (`16/16` tasks per lane, `0%` errors, `41.5%` DFlash2 acceptance / `1.70 tok/step`): `C=1` **`1,725.6`** (`74.4 t/s`, `99K` ctx, `70.9% C-`), `C=2` **`2,135.8`** (`114.8 t/s` agg, `174K` ctx, `86.5% B`), and `C=4` **`2,608.4`** (`170.9 t/s` agg, `321K` ctx, `90.7% A-`).
- **SparkDash Quality v2 sanity subset (greedy `T=0.0` harness setting, `C=8`, QA + Reasoning only, `350` items, `0` errors, `0` truncations):** QA **`98.0%`** (`147/150`), Reasoning **`99.5%`** (`199/200`). The full `1,238`-item suite was not re-run for this config; see the MTP-3 config in `kindling.json` for the last full run on the same weights.
- **Official SparkDash Tool Eval (greedy `T=0.0` harness setting, not server default; `69` scenarios, `regular` preset):** **`92 / 100`** (`Excellent`, deployability `80`, `59` pass / `9` partial / `1` fail).
- **Needle recall & Vision:** `128K` Needle recall **PASS** (`117,069` prompt tokens in `33.31 s`, `3,514.1` prompt tok/s, reply `AMBER-7429-FALCON`), `32K` **PASS** (`29,190` tokens, `COBALT-3184-HERON`), post-`128K` sanity **PASS**; `64x64` Vision probe **PASS** (`2.33 s`).
- **DFlash2 bug-hunt battery (`B0-B9`):** **`10/10` PASS** (guided `min_tokens` greedy and sampled, JSON schema, tool calls, `C=8` mixed batch `8/8`, cancel/churn `16/16`, prefix cache `99.45%` hit `5.49 s -> 0.41 s`, vision, `32K` + `128K` needle).
- **Memory & kernel hygiene (`tesserax v0.6.5 size` + `check-kernels`, on-box GB10):** **`47.37 GB` (`44.12 GiB`)** unified need (`18.79 GiB` weights + drafter, `24.41 GiB` KV, `0.66 GiB` scratch, `0.27 GiB` load copy; `fits=true`, `+72.15 GiB` estimated headroom). Live `MemAvailable` stayed `>= 60.96 GiB` across the run (`358` ~5s samples; `117.7 GiB` pre-boot). `check-kernels` on `sm_121a` passed **`212/212` OK with `0` spilling kernels**.
- **4-suite full-vocab KL vs BF16 (`EXLR8-k4`, same target weights as before):** `H2H_80x4096` **`0.06138`** (`92.47%` top-1), `WikiText_64x4096` **`0.03335`** (`92.80%` top-1), held-out `Final_80x4096` **`0.10810`** (`90.88%` top-1), and `Long_4x32768` **`0.02977`** (`92.56%` top-1).
- **Phase-aware model sampling defaults (`sampling_defaults = "model"`):** `recipe.toml` sets `temperature=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` in `[config."generation_config.json"]`. Verified live on stock `v0.6.5` + DFlash2 via `--recipe` with zero sampling overrides: Thinking-ON **`23/24`** (`95.8%`, `0.9625` composite, `100%` JSON, `0%` loop, `0%` unclosed think, `gate_ok=True`) and Thinking-OFF **`24/24`** (`100%`, `gate_ok=True`).
- **Against the previous MTP-3 default (`v0.6.4`):** decode is higher at every measured point (`+30.0%` structured `C=1`, `+57.2%` at `32K`, `+60.7%` at `C=8`); cold prefill is `5.0-11.6%` lower, RealMark is `5.9%` lower (`2,126.3` vs `2,259.3`), and Tool Eval is `92` vs `93.0`. The 23 `sm_121` knobs were not A/B-tested against a 0-knob control under DFlash2.

| Config | Engine build | Code / Prose / Structured / JSON (tok/s, C=1, T=0.0) | Prefill 2K / 8K / 32K / 128K (tok/s) | C=2 / C=4 / C=8 agg (tok/s, T=0.0) | `tesserax size` (2M KV) |
|---|---|---:|---:|---:|---:|
| `k4-mxfp8-dflash2-2m-fp8` (default, shipped DFlash2) | `v0.6.5` (`77396b67d`) | **135.8** / **101.1** / **193.0** / **133.1** | **3,793** / **3,598** / **3,503** / **3,337** | **406.4** / **500.3** / **799.7** | 47.37 GB (44.12 GiB) |
| `k4-mxfp8-mtp3-2m-fp8` (previous default, `mtp = 3`) | `v0.6.4` (`2c2d9771c`) | 113.4 / 93.0 / 148.4 / 124.5 | 4,293 / 3,851 / 3,718 / 3,512 | 196.0 / 312.4 / 497.8 | 52.18 GB (48.59 GiB) |
| `k4-mxfp8-2m-fp8` (non-MTP, historical) | `a6ac4b76f` | 71.9 / 71.6 / 71.8 / 71.5 | 4,653 / 3,962 / 3,848 / n/a | n/a / 189.7 / 311.5 | 48.15 GB (44.84 GiB) |

![RealMark C=1, 2, 4](docs/realmark.png)

![SparkDash Decode Structured](docs/sparkdash-decode-structured.png)

![SparkDash Decode Code](docs/sparkdash-decode-code.png)

![SparkDash Prefill](docs/sparkdash-prefill.png)

![SparkDash Quality v2 (QA + Reasoning subset)](docs/sparkdash-quality.png)

![SparkDash Tool Eval](docs/sparkdash-tool-eval.png)

## Quickstart

1. Install **Tessera** `v0.6.5` or later:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Start directly from `kindlingai/recipes` (post-merge catalog install via `tesserax --recipe kindling:qwen4-35b-a3b serve` or `tesserax --recipe catalog:qwen4 serve`: Tessera selects the 128 GB DGX Spark `k4` + DFlash2 + `2M KV` tier automatically and downloads only the `k4` expert shards, shared BF16 `dense/`, `manifests/exlr8-manifest-k4.safetensors`, `ple/`, and the pinned DFlash2 drafter):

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

To download weights manually (`k4` only, skipping `k2`, `k3`, and `k4.5`, plus the DFlash2 drafter) and run `tesserax serve` directly: note that `--model` bypasses `recipe.toml` completely, omitting both the 23 `[lower].shape` overrides and the recipe's `[config."generation_config.json"]` overlay. At the pinned HF revision, the repository's `generation_config.json` sets `temperature=1.0` without `think_temperature` or `min_p`, so the direct `--model` command below is **not sampling-equivalent** to the recipe; use `--recipe .` above for the measured settings:

```bash
hf download kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4 \
  --revision 161790ba2d977a2e954fbef3b63a50f693418761 \
  --exclude "experts/*.k2.safetensors" \
  --exclude "experts/*.k3.safetensors" \
  --exclude "experts/*.k4p5.safetensors" \
  --exclude "manifests/exlr8-manifest-k4.5.safetensors" \
  --local-dir ./Qwen4-35B-A3B-exlr8-k2-k3-k4

hf download kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4 \
  --revision ec4c13c2345b646b92a2dcff0f6715f6da517fb8 \
  --local-dir ./Qwen4-35B-A3B-DFlash2-exlr8-k4

tesserax --model ./Qwen4-35B-A3B-exlr8-k2-k3-k4 serve \
  --draft ./Qwen4-35B-A3B-DFlash2-exlr8-k4 \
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
  --guided \
  --sampling-defaults model
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified memory, `sm_121a`)**
- **~71 GB** free local NVMe for `k4` + `dense/` + `ple/` (`65.68 GB` / `61.17 GiB` on disk; `~105 GB` if downloading all widths) plus the `405 MB` DFlash2 drafter
- **Tessera** `>=0.6.5` (verified on `77396b67dc3e003deceffe61bfba21deed2e05c0`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4.00 bpw `pmul1x-f16` routed experts (`16.11 GB`) via `manifests/exlr8-manifest-k4.safetensors` |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell (`sm_120+` / `sm_121a`) |
| `--head-dtype` | `int4_g32` | Group-32 INT4 `lm_head` (`0.29 GB` vs `1.02 GB` BF16) |
| `--dtype` | `:operand=bf16` | BF16 Tensor Core compute (`[lower] compute = "bf16"` in `recipe.toml`, default `f32` activations) |
| `[lower].shape` | 23 `,chip=sm_121` entries | GB10 (`sm_121`) launch-knob overrides (`rows=1..1` decode, `rows=2..16` verify, `rows=17..1024` prefill; `0` spills, ignored by non-GB10 GPUs) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`24.41 GiB` with DFlash2 for 2M pooled tokens on `v0.6.5`) |
| `--max-model-len` | `1048576` | Full native 1M context window |
| `--kv-cache-tokens` | `2097152` | `2× 1M` pooled FP8 KV capacity (`44.12 GiB` need with DFlash2, `+72.15 GiB` estimated headroom on 128 GB GB10) |
| `--slots` | `8` | Up to 8 concurrent continuous-batched requests |
| `--max-batch-rows` | `1024` | Prefill chunk size tuned for GB10 throughput |
| `--draft` / `[weights].extra.draft` | `kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4@ec4c13c2` | DFlash2 block drafter (`block 8`, `8` slots), enabled by default |
| `--guided` | enabled | Carried from the MTP-3 recipe; the DFlash2 bug-hunt guided `min_tokens` greedy/sampled and JSON-schema checks passed with it on `v0.6.5` |
| `--sampling-defaults` | `model` | Applies `T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` from `[config."generation_config.json"]` when requests omit sampling params |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots (`99.45%` prefix hit on the `8K` DFlash2 bug-hunt check) |

## Running with MTP-3 instead of DFlash2

The previous default used the native MTP-3 drafter in the target weights (`k4-mxfp8-mtp3-2m-fp8` in `kindling.json`, measured on `v0.6.4`). To run it, fetch a local copy of the recipe, delete the `extra = { draft = ... }` line from `[weights]`, add `mtp = 3` under `[serve]`, and launch with `tesserax --recipe . serve --host 0.0.0.0 --port 8100`.

## Other sizes

- **16 GB RTX GPU (`k2`):** [1× RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md) (`15.91 GB` / `14.82 GiB`, 128K FP8 KV)
- **24 GB RTX GPU (`k3` / `bit250` / `k2`):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md) (`256K` FP8 KV, `126.3 tok/s` / `202.9 tok/s` `C=4`, `199.6 tok/s` with `bit250` + `--mtp 2`)
- **32 GB RTX GPU (`k4`):** [1× RTX 5090 (32 GB) EXLR8 `k4`](../../../rtx-5090/1x/exlr8-tessera/README.md)
- **Unquantized BF16 on DGX Spark:** [1× DGX Spark BF16 Tessera recipe](../bf16-tessera/README.md)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [16 GB Mac (`k2`)](../../../mac-16gb/1x/exlr8-tessera/README.md), [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32–48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64–128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-spark` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.5` (`77396b67dc3e003deceffe61bfba21deed2e05c0`; SparkDash Decode/Prefill/Tool Eval/Quality v2 subset, RealMark C=1/2/4, Needle, Vision, DFlash2 bug-hunt, sizing, and spill checks verified live on stock `v0.6.5` via `--recipe <dir> --model <local k4 tree> serve --draft <local drafter>`). No anonymous cold-cache `--recipe` fetch was run for this config; the previous MTP-3 recipe's anonymous fetch of the measured `2026-12-07` v4 `k4` tree (weight-identical to `@161790ba`) is described in `kindling.json`. Post-merge catalog lookup remains separate after merge.
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`161790ba2d977a2e954fbef3b63a50f693418761`, weight-identical to the measured `2026-12-07` v4 snapshot; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`).
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`).

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
