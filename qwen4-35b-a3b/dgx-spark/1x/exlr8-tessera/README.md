# Qwen4-35B-A3B EXLR8 k4 + DFlash2 on 1× DGX Spark (GB10)

![Recipe Card](docs/card.png)

Native single-Spark CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, host-resident PLE n-gram table, BF16 vision tower, and native 1M context) in **EXLR8 `k4`** (`4.00 bpw`, `pmul1x-f16` codebook) with the **DFlash2** block drafter ([kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4)) on **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** with [Tessera](https://github.com/kindlingai/tessera) `>=0.6.6`. On official Tessera `v0.6.6` (`ea686aa`), the shipped `k4` + MXFP8 head + DFlash2 (`block 8`, `guided = true`) + `2M` (`2× 1M`) pooled FP8 KV (`8` slots) configuration sizes at `47.85 GB` (`44.56 GiB`) with the default Full PLE. Two host RAM options are pinned: Full `40.96 GB` BF16 PLE (`@161790ba`, default) and Small `10.56 GB` `nf4_row` PLE (`@1466d791`, `--profile small`); see [Host RAM options](#host-ram-options-full-vs-small-ple).

## Results

Benchmarked and verified `2026-12-08` PT on 1× NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121a`, local NVMe) with official released `tesserax v0.6.6` (`ea686aa`), booted from this `recipe.toml` with `tesserax --recipe <dir> serve` and no extra flags. Full PLE = default profile (`@161790ba`); Small PLE = `--profile small` (`@1466d791`). Both use the pinned DFlash2 drafter `@ec4c13c2`.

- **SparkDash DecodeBench (greedy `T=0.0` harness setting, `thinking=true`, `400 max_tokens`, not server default), Full PLE:** **`217.0 tok/s`** structured, **`113.0 tok/s`** JSON, **`133.5 tok/s`** code, **`98.7 tok/s`** prose (`C=1`), **`163.3 tok/s`** at `32K` context (`C=1`), **`393.0 / 486.0 / 760.1 tok/s`** structured at `C=2 / 4 / 8`. DFlash2 acceptance over the run: `72.3%` (`5.12 tok/step`).
- **SparkDash cold prefill (`cachedTokens=0`), Full PLE:** **`5,008 / 4,638 / 4,526 / 4,169 tok/s`** (`2K / 8K / 32K / 128K`).
- **SparkDash Quality v2 (full `1,238` items, greedy `T=0.0` harness, `C=8`, `0` errors), Full PLE:** **`97.1%`** (95% CI `96.2-97.9%`): QA `98.7%`, Reasoning `99.0%`, Arithmetic `100.0%`, State tracking `98.0%`, GSM8K `99.5%`, MMLU-Pro `87.4%` (`15` of `300` hit the token budget and are not scored).
- **SparkDash Tool Eval (greedy `T=0.0` harness, `69` scenarios, `regular` preset), Full PLE:** **`92 / 100`** (`Excellent`, deployability `80`, `58` pass / `11` partial / `0` fail).
- **Official RealMark `C=1, 2, 4` (`--probe`, thinking OFF, server-default `T=0.7`), Full PLE:** **`2,106.8 B-`** RIPAL score (`16/16` tasks per lane): `C=1` **`1,748.8`** (`74.4 t/s`, `100K` ctx, `73.8% C`), `C=2` **`2,148.3`** (`114.1 t/s` agg, `174K` ctx, `85% B`), `C=4` **`2,489.1`** (`173.0 t/s` agg, `323K` ctx, `89.8% B+`). DFlash2 acceptance `42.0%` (`1.72 tok/step`).
- **Small PLE (`--profile small`, same battery):** decode **`235.5`** structured / **`123.7`** JSON / **`141.4`** code / **`102.6`** prose tok/s (`C=1`), `167.4` at `32K`, `269.6 / 488.4 / 758.4` structured at `C=2 / 4 / 8`; cold prefill `5,100 / 4,630 / 4,520 / 4,176 tok/s`; Quality v2 **`97.1%`** (95% CI `96.3-98.0%`, `1,238` items); Tool Eval **`91 / 100`** (`57` pass / `11` partial / `1` fail); RealMark `2,001.6 C` (`C=1 1,762.3`, `C=2 2,195.9`; `C=4` stopped at about `471K` total context after 2 replies ran on to the `2,048` max-token limit and counted as failed tasks, `15/16` done; match `73.7%` at `C=2` and `78.9%` at `C=4` vs `85%` and `89.8%` for Full PLE, one run per arm); DFlash2 acceptance `72.0%` (`5.13 tok/step`).
- **Needle recall, prefix reuse & Vision (both PLE options):** `128K` Needle **PASS** (`101,175` prompt tokens, `22.7 s` Full / `22.3 s` Small), `32K` **PASS** (`25,366` tokens); `--reuse-prefix` **`99.3%`** cached (`2.88 s -> 0.63 s` Full); `64x64` Vision probe **PASS**.
- **Memory & kernel hygiene (`tesserax v0.6.6 size` + `check-kernels`, on-box GB10):** **`47.85 GB` (`44.56 GiB`)** need (`19.01 GiB` weights + drafter, `24.41 GiB` KV, `0.66 GiB` scratch, `0.49 GiB` load copy; `fits=true`, `72.55 GiB` headroom). Live `MemAvailable` with Full PLE stayed `>= 60.89 GiB` across the run (`787` ~5s samples; `117.61 GiB` pre-boot). `check-kernels` on `sm_121a` passed **`206/206` OK with `0` spilling kernels**.
- **4-suite full-vocab KL vs BF16 (`EXLR8-k4`, Full PLE, same target weights as before):** `H2H_80x4096` **`0.06138`** (`92.47%` top-1), `WikiText_64x4096` **`0.03335`** (`92.80%` top-1), held-out `Final_80x4096` **`0.10810`** (`90.88%` top-1), and `Long_4x32768` **`0.02977`** (`92.56%` top-1).
- **Against the previous `v0.6.5` default (INT4 head):** structured decode `C=1` `217.0` vs `193.0` (`+12.4%`), cold prefill `+25%` to `+32%`, RealMark `2,106.8` vs `2,126.3` (`-0.9%`), Tool Eval `92` vs `92`.

| Config | Engine build | Code / Prose / Structured / JSON (tok/s, C=1, T=0.0) | Prefill 2K / 8K / 32K / 128K (tok/s) | C=2 / C=4 / C=8 agg (tok/s, T=0.0) | `tesserax size` (2M KV) |
|---|---|---:|---:|---:|---:|
| `k4-mxfp8-dflash2-2m-fp8-v066` (default, Full PLE, MXFP8 head) | `v0.6.6` (`ea686aa`) | **133.5** / **98.7** / **217.0** / **113.0** | **5,008** / **4,638** / **4,526** / **4,169** | **393.0** / **486.0** / **760.1** | 47.85 GB (44.56 GiB) |
| same, `--profile small` (Small PLE) | `v0.6.6` (`ea686aa`) | 141.4 / 102.6 / 235.5 / 123.7 | 5,100 / 4,630 / 4,520 / 4,176 | 269.6 / 488.4 / 758.4 | 47.85 GB (44.56 GiB) |
| `k4-mxfp8-dflash2-2m-fp8` (previous default, INT4 head) | `v0.6.5` (`77396b67d`) | 135.8 / 101.1 / 193.0 / 133.1 | 3,793 / 3,598 / 3,503 / 3,337 | 406.4 / 500.3 / 799.7 | 47.37 GB (44.12 GiB) |
| `k4-mxfp8-mtp3-2m-fp8` (`mtp = 3`) | `v0.6.4` (`2c2d9771c`) | 113.4 / 93.0 / 148.4 / 124.5 | 4,293 / 3,851 / 3,718 / 3,512 | 196.0 / 312.4 / 497.8 | 52.18 GB (48.59 GiB) |

Charts below are the default Full PLE run on `v0.6.6`.

![RealMark C=1, 2, 4](docs/realmark.png)

![SparkDash Decode Structured](docs/sparkdash-decode-structured.png)

![SparkDash Decode Code](docs/sparkdash-decode-code.png)

![SparkDash Prefill](docs/sparkdash-prefill.png)

![SparkDash Quality v2 (full 1,238 items)](docs/sparkdash-quality.png)

![SparkDash Tool Eval](docs/sparkdash-tool-eval.png)

## Quickstart

1. Install **Tessera** `v0.6.6` or later:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Start directly from `kindlingai/recipes` (post-merge catalog install via `tesserax --recipe kindling:qwen4-35b-a3b serve` or `tesserax --recipe catalog:qwen4 serve`: Tessera selects the 128 GB DGX Spark `k4` + DFlash2 + `2M KV` tier automatically (Full PLE by default; for the Small PLE add `--profile small` to the `kindling:` form or `--profile dgx-spark-small` to the `catalog:` form) and downloads only the `k4` expert shards, shared BF16 `dense/`, `manifests/exlr8-manifest-k4.safetensors`, `ple/`, and the pinned DFlash2 drafter):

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
  --head-dtype mxfp8 \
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
- **Tessera** `>=0.6.6` (verified on official `v0.6.6`, `ea686aa`)
- **Host RAM:** the default Full PLE keeps a `40.96 GB` table in unified memory; use `--profile small` (`10.56 GB`) to save `30.40 GB`

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4.00 bpw `pmul1x-f16` routed experts (`16.11 GB`) via `manifests/exlr8-manifest-k4.safetensors` |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell (`sm_120+` / `sm_121a`) |
| `--head-dtype` | `mxfp8` | MXFP8 `lm_head` (Blackwell `sm_121a`), verified on `v0.6.6` |
| `--dtype` | `:operand=bf16` | BF16 Tensor Core compute (`[lower] compute = "bf16"` in `recipe.toml`, default `f32` activations) |
| `[lower].shape` | 23 `,chip=sm_121` entries | GB10 (`sm_121`) launch-knob overrides (`rows=1..1` decode, `rows=2..16` verify, `rows=17..1024` prefill; `0` spills, ignored by non-GB10 GPUs) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`24.41 GiB` for 2M pooled tokens on `v0.6.6`) |
| `--max-model-len` | `1048576` | Full native 1M context window |
| `--kv-cache-tokens` | `2097152` | `2× 1M` pooled FP8 KV capacity (`44.56 GiB` need with DFlash2 and Full PLE on `v0.6.6`, `72.55 GiB` headroom on 128 GB GB10) |
| `--slots` | `8` | Up to 8 concurrent continuous-batched requests |
| `--max-batch-rows` | `1024` | Prefill chunk size tuned for GB10 throughput |
| `--draft` / `[weights].extra.draft` | `kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4@ec4c13c2` | DFlash2 block drafter (`block 8`, `8` slots), enabled by default |
| `--guided` | enabled | Carried from the MTP-3 recipe; the DFlash2 bug-hunt guided `min_tokens` greedy/sampled and JSON-schema checks passed with it on `v0.6.5` |
| `--sampling-defaults` | `model` | Applies `T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` from `[config."generation_config.json"]` when requests omit sampling params |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots (`99.3%` prefix hit on `v0.6.6`) |

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores a large Layer-1 Per-Layer Embedding (PLE) n-gram table in host RAM / SSD (outside the GPU weight pool). Two pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` trade host RAM and disk footprint against a small KL delta:

| Variant | Pinned revision | PLE table size (disk & host RAM) | Delta vs Full | Paired weights-bundle KL vs BF16 (`k4`) | Min `tesserax` |
|---|---|---:|---:|---|---|
| **Full PLE (BF16)** | `@161790ba` (`main`) | `40.96 GB` (`38.15 GiB`) | baseline | WikiText `0.03335`, H2H `0.06138`, Final `0.10810` | `>=0.6.4` |
| **Small PLE (`nf4_row`)** | `@1466d791` (`small`) | `10.56 GB` (`9.83 GiB`) | **`-30.40 GB` (`-74.2%`)** | WikiText `0.03688` (`+0.00353`), H2H `0.06840` (`+0.00702`), Final `0.11736` (`+0.00926`) | `>=0.6.6` |

(Across `k4` and `k4.5` manifests, Small `nf4_row` PLE adds `+0.00353` to `+0.00407` WikiText KL, `+0.00702` to `+0.00902` H2H KL, and `+0.00926` to `+0.01350` held-out Final KL vs Full BF16 PLE.)

On a 128 GB DGX Spark this recipe uses **Full PLE by default** (`@161790ba`). Add **`--profile small`** to load the Small PLE (`@1466d791`) and free `30.40 GB` of unified memory and disk, for example when other services share the Spark:

```bash
tesserax --recipe . --profile small serve --host 0.0.0.0 --port 8100
```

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

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.6` (official `v0.6.6`, `ea686aa`; SparkDash Decode/Prefill/Quality v2 (full 1,238 items)/Tool Eval, RealMark C=1/2/4, Needle, Vision, prefix reuse, sizing, and spill checks verified on-box via `tesserax --recipe <dir> serve` with no extra flags, for both the Full and the Small PLE).
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (Full PLE `161790ba2d977a2e954fbef3b63a50f693418761`, Small PLE `1466d79114ed2ba5f14226b1fa79220a3531eaf7`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`).
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`).

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
