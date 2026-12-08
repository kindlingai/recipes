# Qwen4-35B-A3B EXLR8 k4 on 1× RTX 5090 (32 GB)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 40.96 GB host-resident PLE n-gram table, BF16 vision tower, and updated native MTP drafter) in **EXLR8 `k4`** (`4.00 bpw`, `pmul1x-f16` codebook) sized for **1× NVIDIA RTX 5090 (32 GB, Blackwell `sm_120`)** with [Tessera](https://github.com/kindlingai/tessera) `>=0.6.4`. On stock released Tessera `v0.6.4` (`2c2d9771c`), full 4.00 bpw `k4` routed experts, Blackwell MXFP8 dense linears, INT4 `lm_head`, vision tower, native `MTP-4` speculative decoding (`guided = true`), 6 `sm_120` verify-band `[lower].shape` entries across 4 kernel rules, and a `256K` pooled FP8 KV cache across 4 slots run live at **`25,705 MiB` boot / `28,097 MiB` peak VRAM** (`26.59 GB` / `24.77 GiB` sized, `+6.08 GiB` headroom) while the 40.96 GB PLE table streams from host RAM or local NVMe.

## Results

Benchmarked and verified `2026-12-07` on 1× NVIDIA GeForce RTX 5090 (32 GB, `sm_120`) with stock released `tesserax v0.6.4` (`2c2d9771ce6d298d34c3fbbe3187a43de88754a0`) booted via `tesserax --recipe <local dir> serve` on the measured `2026-12-07` v4 snapshot of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` (re-pinned `2026-12-08` to weight-identical `@161790ba`; `exlr8-manifest-k4.safetensors`, `4.00 bpw` `pmul1x-f16`, updated 1207 MTP drafter):

- **Default `256K` FP8 KV + native `MTP-4` (`k4-mxfp8-mtp4-262k-fp8`, 4 slots, `guided = true`, unmodified `v0.6.4` SparkDash, `--decode-temperature 0.0`, `thinking=true`, `400 max_tokens`):** **`600.5 tok/s`** structured, **`434.7 tok/s`** JSON, **`358.4 tok/s`** prose, **`315.7 tok/s`** code (`C=1`), **`305.3 tok/s`** at `32K` context (`C=1`, `561.1 tok/s` `C=2`), **`778.0 tok/s`** structured (`605.9` code / `575.6` JSON / `565.4` prose) at `C=2`, **`1,247.5 tok/s`** structured (`1,032.7` JSON / `960.7` code / `754.4` prose) at `C=4`, and **`17,584 / 14,011 / 13,336 / 10,810 tok/s`** cold prefill (`2K / 8K / 32K / 128K`, `cachedTokens=0`). Across the full SparkDash run, aggregate `/metrics` deltas recorded `1,065,053` accepted / `1,503,826` drafted tokens (`70.8%`, `3.90 tok/step`). Ready in `52.6 s` (`10.3 s` load) at **`25,705 MiB` boot / `28,035 MiB` SparkDash peak** (`28,097 MiB` RealMark peak) of `32,607 MiB` VRAM.
- **Quality, Tool Eval, Guided Probes & Needle (`v0.6.4`, locked `MTP-4` server):** Unmodified SparkDash Quality v2 (`T=0` greedy harness default, `seed=1234`, `1,238` items, `C=4`) scored **`96.8%`** overall `[95.8, 97.6]` (`QA 98.0%`, `Reason 99.5%`, `Arith 99.0%`, `Track 97.0%`, `GSM8K 99.5%`, `MMLU-Pro 87.8%`, `0` errors). Unmodified SparkDash Tool Eval (`T=0` greedy harness default, `seed=42`, `regular`, `69` scenarios, `C=4`) scored **`91/100` (Excellent)** (`58` pass, `10` partial, `1` fail; `91` deployability, `90` responsiveness). **171K Needle-in-a-Haystack** (`171,073` prompt tokens) **PASS** in `15.86 s`. Separate probes on the same locked `MTP-4` server verified strict `json_schema` output (`{"status": "ok", "count": 42}`) and a single `T=0.0, min_tokens=400` request at `458.4 tok/s` server-side (`330.03 tok/s` E2E; `/metrics` reported `0` per-request spec delta on that probe).
- **Server-default sampling validation (`v0.6.4`, locked `MTP-4` server, `sampling_defaults = "model"`):** `recipe.toml` configures `[config."generation_config.json"]` with `temperature=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` when requests omit sampling parameters. A 24-trial bounded validation with zero client sampling overrides (`12` prompts x thinking ON and OFF, `max_tokens=1536`) passed **`24/24`** (`12/12` thinking ON, `12/12` thinking OFF; `0` loops, `0` truncations, `6/6` JSON valid, `5,652/10,510` spec accepted).
- **RealMark RIPAL (`kindlingai/realmark` `957f600`, `C=1, 2, 4 --probe`, server-default temperature, `enable_thinking: false`):** **`2,628.8` Grade `B-`** (`C=1: 2,992.5` at `252.8 t/s` decode / `72.1% C-`, `C=2: 3,439.9` at `369.2 t/s` / `86.6% B`, `C=4: 1,764.8` at `423.0 t/s` / `88.6% B+`; `16/16` completed on all 3 lanes, `0` API errors, `11,100 t/s` C=1 prefill floor, `77.19 GiB` min host `MemAvailable`). At `C=4`, `333K` total active context exceeds the `256K` KV pool, causing prefix re-prefill on `20/44` turns while still completing `16/16` cleanly.
- **Sizing, cold anonymous HF fetch & compiler check (`tesserax v0.6.4`):** `tesserax --recipe <local dir> size` for final `MTP-4` reports **`26.59 GB` (`24.77 GiB`)** discrete VRAM need (`20.65 GiB` weights, `3.58 GiB` KV, `0.54 GiB` scratch; `fits=true`, **`+6.08 GiB` headroom** on a clean 32 GB card). Cold anonymous HF pull + kernel compile from an empty `HOME` with zero HF tokens via `--recipe <local dir>` was verified on the measured `2026-12-07` v4 snapshot (weight-identical to `@161790ba`) at `MTP-3` prior to selecting `MTP-4` (`62 GB` pulled, `25,699 MiB` VRAM, `485/691` spec accepted on a 663-token reply); all final `MTP-4` runs booted `--recipe <local dir>` on that same measured v4 snapshot. Offline `check-kernels --arch sm_120 --max-spills 0` (effective `sm_120a`, `nvrtc 13.1`, `ptxas 13.1`) reported `total=145, failed=2, spilling=2`: `143/145` kernels compiled with `0/0 B` spills (including kernels targeted by the 6 `[lower].shape` entries across 4 kernel rules), while 2 stock prefill kernels spilled `8 B` local stack (`cuda_mxfp8_128_m3` `8/8 B` stores/loads; `cuda_mxfp8_128_plain` `4/8 B` stores/loads).
- **Upstream HF weights-bundle KL vs BF16 (inherited `2026-12-06`, `EXLR8-k4`, `4.00 bpw` `pmul1x-f16`):** `H2H_80x4096` **`0.06138`** (`92.47%` top-1), `WikiText_64x4096` **`0.03335`** (`92.80%` top-1), held-out `Final_80x4096` **`0.10810`** (`90.88%` top-1), and `Long_4x32768` **`0.02977`** (`92.56%` top-1); measured on the published HF bundle and not separately re-measured on the `v0.6.4` served stack.

| Config | Engine build | Code / Prose / Structured / JSON (tok/s, C=1) | Prefill 2K / 8K / 32K / 128K (tok/s) | C=2 / C=4 agg (tok/s) | Live VRAM / `tesserax size` |
|---|---|---:|---:|---:|---:|
| `k4-mxfp8-mtp4-262k-fp8` (default, `MTP-4`, `256K` KV) | `v0.6.4` (`2c2d9771c`) | **315.7** / **358.4** / **600.5** / **434.7** | 17,584 / 14,011 / 13,336 / 10,810 | **778.0** / **1,247.5** (1,032.7 JSON) | 25,705 boot (28,097 peak) MiB / 26.59 GB (24.77 GiB) |
| `k4-mxfp8-512k-fp8` (historical non-MTP, `512K` KV) | `v0.6.0` (`3b4767216`) | 246.7 / 243.9 / 247.0 / 246.1 | 18,830 / 15,110 / 14,136 / n/a | 395.6 / 636.8 (639.7 JSON) | 26,907 MiB / 27.79 GB (25.88 GiB) |

## Quickstart

1. Install stock **Tessera** `v0.6.4` or later:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Start directly from `kindlingai/recipes` (Tessera downloads only the `k4` expert shards, shared `dense/` including the updated 1207 MTP drafter, `manifests/exlr8-manifest-k4.safetensors`, and `ple/`, `~62 GB` on disk; no Hugging Face token required):

```bash
tesserax --recipe kindling:qwen4-35b-a3b serve --host 0.0.0.0 --port 8100
```

Or fetch the recipe folder locally first:

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-rtx5090 && cd qwen4-35b-a3b-exlr8-tessera-1x-rtx5090
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion (omitted sampling parameters automatically inherit `temperature=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` via `sampling_defaults = "model"`):

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about local inference."}],
  "max_tokens": 512
}'
```

To download only `k4` manually and launch directly (note that `--model` bypasses `recipe.toml`, so `[lower].shape` and `[config."generation_config.json"]` require `--recipe .` above):

```bash
hf download kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4 \
  --revision 161790ba2d977a2e954fbef3b63a50f693418761 \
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
  --max-model-len 262144 \
  --kv-cache-tokens 262144 \
  --slots 4 \
  --max-batch-rows 1024 \
  --reuse-prefix \
  --mtp 4 \
  --guided \
  --sampling-defaults model
```

## What you need

- **1× NVIDIA RTX 5090 (32 GB, Blackwell `sm_120`)**: dedicated card (`>=24.77 GiB` free VRAM) for full `256K` KV + `MTP-4`; reduce `--kv-cache-tokens` (e.g., `131072`) on a shared host
- **64 GB+ host RAM** recommended (or fast PCIe 4.0/5.0 NVMe) so the 40.96 GB (`38.15 GiB`) host-resident PLE table stays warm in OS page cache
- **~70 GB** free local NVMe for `k4` + `dense/` + `ple/` (`~62 GB` downloaded by `tesserax`)
- **Tessera** `>=0.6.4` (`2c2d9771ce6d298d34c3fbbe3187a43de88754a0` or later)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4.00 bpw `pmul1x-f16` routed experts (`16.11 GB`) via `manifests/exlr8-manifest-k4.safetensors` |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell (`sm_120`) |
| `--head-dtype` | `int4_g32` | Group-32 INT4 `lm_head` (`0.29 GB` vs `1.02 GB` BF16) |
| `--dtype` | `:operand=bf16` | BF16 Tensor Core compute (`[lower] compute = "bf16"` in `recipe.toml`, default `f32` activations) |
| `[lower].shape` | 6 `sm_120` entries | Verify-band overrides across 4 kernel rules (`fast_mm_mxfp8_sk`, `fast_mm_mxfp8_mx8_sk`, `picked_trellis_decode`, `fast_qsa_dense_attend`; `0/0 B` spills on targeted kernels) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`3.58 GiB` for 256K tokens on `v0.6.4`) |
| `--max-model-len` | `262144` | 256K max context per request |
| `--kv-cache-tokens` | `262144` | 256K pooled FP8 KV across 4 slots (`26.59 GB` / `24.77 GiB` discrete VRAM need; `25,705 MiB` boot / `28,097 MiB` peak) |
| `--slots` | `4` | Up to 4 concurrent continuous-batched requests |
| `--max-batch-rows` | `1024` | Prefill chunk size |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers |
| `--mtp` | `4` | Native 1207 MTP-4 speculative decoding (`70.8%` aggregate acceptance, `3.90 tok/step` across SparkDash) |
| `--guided` | enabled | Enables Tessera's guided FSM path (`json_schema` strict output verified; unmodified SparkDash completed with `1,065,053/1,503,826` aggregate spec accepted) |
| `--sampling-defaults` | `model` | Applies `T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` from `[config."generation_config.json"]` when requests omit sampling params |

## RealMark agentic load

![RealMark C=1, 2, 4 on 1x RTX 5090](docs/realmark-1x-rtx5090.png)

Measured on the locked 1-click recipe (`tesserax v0.6.4`, `MTP-4`, `256K` FP8 KV, `guided = true`, `--recipe <local dir>`) with `kindlingai/realmark` (`957f600`, `--lanes 1 2 4 --probe`, server-default temperature, `--extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'` per the thinking-model RealMark protocol): **RIPAL `2,628.8` Grade `B-`** (`16/16` tasks completed across `C=1`, `C=2`, and `C=4`, `0` API errors, `11,100 t/s` prefill floor, `1,062,918 t/s` cached restore).

## Optional 512K KV non-MTP override

For workloads running 4 concurrent `>80K` sessions simultaneously that prefer a `512K` KV pool over MTP speculative decode, override `--kv-cache-tokens 524288 --mtp 0` (historical `v0.6.0` baseline without MTP, `guided = true`, or the `v0.6.4` `[lower].shape` entries sized at `27.79 GB` / `25.88 GiB` and ran `247.0 tok/s` C=1 / `636.8 tok/s` C=4; exact `v0.6.4` override sizing and throughput were not separately re-measured):

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100 \
  --kv-cache-tokens 524288 --mtp 0
```

## Other sizes

- **16 GB RTX GPU (`k2`):** [1× RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md) (`15.91 GB` / `14.82 GiB`, 128K FP8 KV)
- **24 GB RTX GPU (`k3` / `bit250` / `k2`):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md) (`256K` FP8 KV, `126.3 tok/s` / `202.9 tok/s` `C=4`, `199.6 tok/s` with `bit250` + `--mtp 2`)
- **96 GB RTX PRO 6000 (BF16):** [1× RTX PRO 6000 BF16 Tessera recipe](../../../rtx-pro-6000/1x/bf16-tessera/README.md)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`2M` FP8 KV, 8 slots, `mtp = 3`)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32-48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64-128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-rtx5090` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.4` (`2c2d9771ce6d298d34c3fbbe3187a43de88754a0`; SparkDash decode/prefill/quality/tool, 24-trial server-default sampling validation, RealMark C=1/2/4, 171K needle, sizing, and kernel checks verified live on `v0.6.4`).
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`161790ba2d977a2e954fbef3b63a50f693418761`; `exlr8-manifest-k4.safetensors` `b36b3d05...`, `dense/`, and `ple/` are byte-identical and `experts/*.k4` tensors are weight-identical to the `2026-12-07` v4 snapshot where the `v0.6.4` benchmarks above were measured; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
