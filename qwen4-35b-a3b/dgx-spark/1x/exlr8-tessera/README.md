# Qwen4-35B-A3B EXLR8 k4 + DFlash2 on 1× DGX Spark (GB10)

![Recipe Card](docs/card.png)

Native single-Spark CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, host-resident PLE n-gram table, BF16 vision tower, and native 1M context) in **EXLR8 `k4`** (`4.00 bpw`, `pmul1x-f16` codebook) with the **DFlash2** block drafter ([kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4)) on **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** with [Tessera](https://github.com/kindlingai/tessera) `>=0.6.7`. On `kindlingai/tessera` `main` (`47769fc4`, including merged GB10 prefill/attention PRs `#2502`, `#2503`, `#2508`, `#2529`, `#2546`, `#2548`), the shipped `k4` + MXFP8 dense + `int4_g32` head + BF16 compute/activations + DFlash2 (`block 8`, `guided = true`) + `4.19M` (`4× 1M`) pooled FP8 KV (`16` slots, `max_batch_rows = 4096`) configuration sizes at `74.55 GB` (`69.43 GiB`) with `49.40 GB` (`46.01 GiB`) headroom. Two host RAM options are pinned: Full `40.96 GB` BF16 PLE (`@161790ba`, default) and Small `10.56 GB` `nf4_row` PLE (`@1466d791`, `--profile small`); see [Host RAM options](#host-ram-options-full-vs-small-ple).

## Results

Benchmarked and verified `2026-12-09 UTC` on 1× NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121a`, local NVMe) with `kindlingai/tessera` `main` (`47769fc4`, pending `v0.6.7` tag), booted from this `recipe.toml` (`@161790ba` Full PLE + DFlash2 `@ec4c13c2`).

- **Single-stream decode (`tessera-bench`, `C=1`):** **`166.3 tok/s`** code (`+24.6%` vs `v0.6.6`), **`217.3 tok/s`** structured, **`236.8 tok/s`** counting, **`92.2 tok/s`** prose, **`135.8 tok/s`** JSON (`+20.2%` vs `v0.6.6`).
- **Complete cold prefill (`2K–128K`, `cached=0`, 3-sample median after JIT warmup):** **`4,809`** (`2K`), **`5,260`** (`4K`), **`5,495`** (`8K`, `+18.5%` vs `v0.6.6`), **`5,481`** (`16K`), **`5,563`** (`32K`, `+22.9%` vs `v0.6.6`), **`5,487`** (`64K`), **`5,210 tok/s`** (`128K`, `+25.0%` vs `v0.6.6`; trial 2 reached `5,437 tok/s`).
- **Concurrency (`C=1..16`, 16 slots):** **`109.0 / 180.1 / 218.4 / 318.2 / 410.6 tok/s`** mixed prose (`tessera-bench`); structured `C=1..16` reaches **`112.0 / 178.9 / 247.6 / 349.0 / 465.0 tok/s`**.
- **Official RealMark `C=1, 2, 4` (`--probe`, thinking OFF, server-default `T=0.7`):** **`2,138.0 B+`** RIPAL score (`48/48` done, `0` errors; beats both `v0.6.6` `2,106.8 B-` and `v0.6.5` `2,126.3 B-`): `C=1` **`1,703.9`** (`73.1 t/s`, `102K` ctx, `93.5% A`), `C=2` **`2,189.2`** (`113.3 t/s` agg, `173K` ctx, `77.3% C+`), `C=4` **`2,619.8`** (`165.5 t/s` agg, `326K` ctx, `90.4% A-`).
- **Needle recall, prefix reuse, Vision & quality:** **6/6 Needle PASS** from `6K` to **`221K`** (`53K` `5,664 t/s`, `107K` `5,557 t/s`, `221K` `5,018 t/s`); `--reuse-prefix` **`99.6%`** cached (`4.605 s -> 0.082 s`); `64x64` Vision probe **PASS** (`red`); `quality_check.py` **`7/7 PASS`**; `sampling-sweep.py` (`quick`, `max_tokens=2048`) **PASS** (`t=0.8, min_p=0.05` `0.9625`, `100%` JSON, `0%` loops). The identical `@161790ba` target weights hold `97.1%` SparkDash Quality v2 (`1,238` items), `92/100` Tool Eval, and 4-suite full-vocab KL vs BF16 (`H2H` `0.06138`, `WikiText` `0.03335`, `Final` `0.10810`, `Long 32K` `0.02977`).
- **Memory & kernel hygiene (`tesserax size` + `check-kernels`, on-box GB10):** **`74.55 GB` (`69.43 GiB`)** unified need (`20.17 GB` weights + drafter, `52.35 GB` KV for `4.19M` tokens, `1.75 GB` scratch, `0.29 GB` load copy; `fits=true`, `49.40 GB` / `46.01 GiB` headroom). Live `MemAvailable` stayed `>= 37.77 GiB` across the run. `check-kernels --arch sm_121a --max-spills 0` passed **`146/146` OK with `0/0 B` spilling**.
- **Head-to-head vs live vLLM FP8 on the same 1× GB10 (`Qwen/Qwen4-35B-A3B-FP8` + MTP-3 + FP8 KV, identical harness):** Tessera delivers **`3.0×` faster code decode** (`166.3` vs `55.6`), **`3.5×` faster structured decode** (`217.3` vs `62.0`), **`2.35×` faster prose decode** (`92.2` vs `39.2`), **`2.06×` faster `C=16` mixed concurrency** (`410.6` vs `199.6`), **`+33%` to `+40%` faster cold prefill across `4K–128K`** (`5,260–5,563–5,210` vs `3,916–4,071–3,915`), and **`6.14×` larger FP8 KV cache** (`4.19M` vs `683K` tokens).

| Config | Engine build | Code / Prose / Structured / JSON (tok/s, C=1) | Prefill 4K / 8K / 32K / 64K / 128K (tok/s) | Concurrency agg (tok/s) | `tesserax size` (KV / slots) |
|---|---|---:|---:|---:|---:|
| **`k4-mxfp8-int4hd-dflash2-4m-fp8` (default, Full PLE, INT4 head)** | `main` (`47769fc4`, `>=0.6.7`) | **166.3** / **92.2** / **217.3** / **135.8** | **5,260** / **5,495** / **5,563** / **5,487** / **5,210** | **180.1** (`C=2`) / **218.4** (`C=4`) / **318.2** (`C=8`) / **410.6** (`C=16` mixed; **465.0** struct) | 74.55 GB (`4.19M` / 16) |
| `k4-mxfp8-dflash2-2m-fp8-v066` (previous default, MXFP8 head) | `v0.6.6` (`ea686aa`) | 133.5 / 98.7 / 217.0 / 113.0 | — / 4,638 / 4,526 / — / 4,169 | 393.0 (`C=2`) / 486.0 (`C=4`) / 760.1 (`C=8` SparkDash struct) | 47.85 GB (`2.09M` / 8) |
| `k4-mxfp8-dflash2-2m-fp8` (INT4 head) | `v0.6.5` (`77396b67d`) | 135.8 / 101.1 / 193.0 / 133.1 | — / 3,598 / 3,503 / — / 3,337 | 406.4 (`C=2`) / 500.3 (`C=4`) / 799.7 (`C=8` SparkDash struct) | 47.37 GB (`2.09M` / 8) |
| `k4-mxfp8-mtp3-2m-fp8` (`mtp = 3`) | `v0.6.4` (`2c2d9771c`) | 113.4 / 93.0 / 148.4 / 124.5 | — / 3,851 / 3,718 / — / 3,512 | 196.0 (`C=2`) / 312.4 (`C=4`) / 497.8 (`C=8` SparkDash struct) | 52.18 GB (`2.09M` / 8) |

## Quickstart

1. Install **Tessera** `v0.6.7` or later (or build `kindlingai/tessera` `main` `>= 47769fc4`):

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Start directly from `kindlingai/recipes` (post-merge catalog install via `tesserax --recipe kindling:qwen4-35b-a3b serve` or `tesserax --recipe catalog:qwen4 serve`: Tessera selects the 128 GB DGX Spark `k4` + DFlash2 + `4.19M KV` tier automatically; add `--profile small` for the `10.56 GB` Small PLE):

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

To download weights manually (`k4` only, skipping `k2`, `k3`, and `k4.5`, plus the DFlash2 drafter) and run `tesserax serve` directly: note that `--model` bypasses `recipe.toml` completely, omitting both the 27 `[lower].shape` overrides and `[config."generation_config.json"]`; use `--recipe .` above for the exact measured settings:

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
  --dtype @activation=bf16 \
  --kv-dtype fp8 \
  --max-model-len 1048576 \
  --kv-cache-tokens 4194304 \
  --slots 16 \
  --max-batch-rows 4096 \
  --reuse-prefix \
  --guided \
  --sampling-defaults model
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified memory, `sm_121a`)**
- **~71 GB** free local NVMe for `k4` + `dense/` + `ple/` (`65.68 GB` / `61.17 GiB` on disk; `~105 GB` if downloading all widths) plus the `405 MB` DFlash2 drafter
- **Tessera** `>=0.6.7` (verified on `kindlingai/tessera` `main` `47769fc4`)
- **Host RAM:** the default Full PLE keeps a `40.96 GB` table in unified memory; with `4.19M` FP8 KV (`16` slots) live `MemAvailable` stays `>= 37.77 GiB`. Use `--profile small` (`10.56 GB`) to save `30.40 GB`

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4.00 bpw `pmul1x-f16` routed experts (`16.11 GB`) via `manifests/exlr8-manifest-k4.safetensors` |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell (`sm_120+` / `sm_121a`) |
| `--head-dtype` | `int4_g32` | Group-32 INT4 `lm_head` for peak GB10 memory-bandwidth decode throughput (`+24.6%` code, `+20.2%` JSON vs MXFP8 head) |
| `[lower] compute` / `[lower.pins] activations` | `bf16` / `bf16` | BF16 Tensor Core compute and BF16 activations across prefill/decode (`0/0 B` spills) |
| `[lower].shape` | 27 `,chip=sm_121` entries | GB10 (`sm_121`) launch-knob overrides including `delta_tree_wy:twy_wide=1`, `picked_trellis_moe_prefill:mx8_f16=1`, `picked_trellis_moe_prefill:ordered=0`, `fast_gqa256_attend:fp8_mma=1`, `fast_gqa256_attend:min_blocks=4`, `cuda_mm_mxfp8_prefill:min_groups_128=96` (`0/0 B` spills, ignored on non-GB10 GPUs) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`52.35 GB` for `4.19M` pooled tokens) |
| `--max-model-len` | `1048576` | Full native 1M context window |
| `--kv-cache-tokens` | `4194304` | `4× 1M` pooled FP8 KV capacity (`74.55 GB` total need, `49.40 GB` headroom on 128 GB GB10) |
| `--slots` | `16` | Up to 16 concurrent continuous-batched requests (`410.6 tok/s` mixed prose, `465.0 tok/s` structured at `C=16`) |
| `--max-batch-rows` | `4096` | Full 4K prefill chunking (`5,563 tok/s` @ `32K`, `5,210 tok/s` @ `128K` cold prefill) |
| `--draft` / `[weights].extra.draft` | `kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4@ec4c13c2` | DFlash2 block drafter (`block 8`, `16` slots), enabled by default |
| `--guided` | enabled | Guided decoding / JSON schema support |
| `--sampling-defaults` | `model` | Applies `T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` from `[config."generation_config.json"]` when requests omit sampling params |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots (`99.6%` prefix hit, `4.605 s -> 0.082 s`) |

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores a large Layer-1 Per-Layer Embedding (PLE) n-gram table in host RAM / SSD (outside the GPU weight pool). Two pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` trade host RAM and disk footprint against a small KL delta:

| Variant | Pinned revision | PLE table size (disk & host RAM) | Delta vs Full | Paired weights-bundle KL vs BF16 (`k4`) | Min `tesserax` |
|---|---|---:|---:|---|---|
| **Full PLE (BF16)** | `@161790ba` (`main`) | `40.96 GB` (`38.15 GiB`) | baseline | WikiText `0.03335`, H2H `0.06138`, Final `0.10810` | `>=0.6.4` |
| **Small PLE (`nf4_row`)** | `@1466d791` (`small`) | `10.56 GB` (`9.83 GiB`) | **`-30.40 GB` (`-74.2%`)** | WikiText `0.03688` (`+0.00353`), H2H `0.06840` (`+0.00702`), Final `0.11736` (`+0.00926`) | `>=0.6.6` |

On a 128 GB DGX Spark this recipe uses **Full PLE by default** (`@161790ba`). Add **`--profile small`** to load the Small PLE (`@1466d791`) and free `30.40 GB` of unified memory and disk, for example when other services share the Spark:

```bash
tesserax --recipe . --profile small serve --host 0.0.0.0 --port 8100
```

## Running with MTP-3 instead of DFlash2

The previous `v0.6.4` default used the native MTP-3 drafter in the target weights (`k4-mxfp8-mtp3-2m-fp8` in `kindling.json`). To run it, fetch a local copy of the recipe, delete the `extra = { draft = ... }` line from `[weights]`, add `mtp = 3` under `[serve]`, and launch with `tesserax --recipe . serve --host 0.0.0.0 --port 8100`.

## Other sizes

- **16 GB RTX GPU (`k2`):** [1× RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md) (`15.91 GB` / `14.82 GiB`, 128K FP8 KV)
- **24 GB RTX GPU (`k3` / `bit250` / `k2`):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md) (`256K` FP8 KV, `126.3 tok/s` / `202.9 tok/s` `C=4`, `199.6 tok/s` with `bit250` + `--mtp 2`)
- **32 GB RTX GPU (`k4`):** [1× RTX 5090 (32 GB) EXLR8 `k4`](../../../rtx-5090/1x/exlr8-tessera/README.md)
- **Unquantized BF16 on DGX Spark:** [1× DGX Spark BF16 Tessera recipe](../bf16-tessera/README.md)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [16 GB Mac (`k2`)](../../../mac-16gb/1x/exlr8-tessera/README.md), [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32–48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64–128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-spark` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.7` (verified on `origin/main` `47769fc4`, including merged PRs `#2502`, `#2503`, `#2508`, `#2529`, `#2546`, and `#2548`; `146/146` `sm_121a` kernels OK with `0/0 B` spills).
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (Full PLE `161790ba2d977a2e954fbef3b63a50f693418761`, Small PLE `1466d79114ed2ba5f14226b1fa79220a3531eaf7`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`).
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`).

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
