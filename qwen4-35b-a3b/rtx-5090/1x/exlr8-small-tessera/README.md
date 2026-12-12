# Qwen4-35B-A3B EXLR8 k4 (Small PLE) on 1x RTX 5090 (32 GB)

![Recipe Card](docs/card.png)

Low-RAM native single-GPU CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, BF16 vision tower) on **1x NVIDIA RTX 5090 (32 GB, Blackwell `sm_120`)** with official [Tessera](https://github.com/kindlingai/tessera) `>=0.6.6`. This dedicated sibling pins the **Small `10.56 GB` `nf4_row` host PLE table (`@1466d791`)**, cutting host RAM and NVMe footprint by **`30.40 GB` (`-74.2%`)** vs the Full `40.96 GB` BF16 PLE table with **`0 B` GPU VRAM change** and statistically equivalent Quality v2 (`96.6%` vs `96.8%`).

Full `4.00 bpw` EXLR8 `k4` routed experts, Blackwell **MXFP8** dense linears and **MXFP8 `lm_head`**, **DFlash2** speculative decoding (`@ec4c13c2`), and **160K pooled FP8 KV** across 4 slots size at **`23.48 GB` (`21.869 GiB`)** VRAM on `tesserax v0.7.2` (`22,865 MiB` boot / `24,125 MiB` peak) and compile **`172/172` `sm_120a` kernels with `0` register spills**. For `>= 64 GB` RAM hosts (or automatic RAM-based selection between Full and Small PLE), see [exlr8-tessera](../exlr8-tessera/README.md).

## Results

Benchmarked and verified `2026-12-08` on 1x NVIDIA GeForce RTX 5090 (32 GB, `sm_120`) with official released `tesserax v0.6.6` (`ea686aa67400fc4b26d9cf547b2e05e7946ea582`) booted strictly via `tesserax --recipe <local dir> serve` (zero ad-hoc flags, pinning `@1466d791` Small PLE + DFlash2 `@ec4c13c2`):

- **Before the FP8 KV switch: `160K` NVFP4 KV + DFlash2 (`k4-small-mxfp8-dflash2-160k-nvfp4`, 4 slots, `guided = true`, unmodified SparkDash, `--decode-temperature 0.0`, `thinking=true`, `400 max_tokens`):** **`853.7 tok/s`** structured, **`668.2 tok/s`** code, **`398.1 tok/s`** JSON, **`362.0 tok/s`** prose (`C=1`), **`287.6 tok/s`** at `32K` context (`C=1`, **`597.8 tok/s`** `C=2`), **`1,114.9 tok/s`** structured (`611.4` code / `600.5` JSON / `486.8` prose) at `C=2`, **`1,891.1 tok/s`** structured (`944.7` code / `863.2` JSON / `735.5` prose) at `C=4`, and **`18,273 / 13,667 / 13,225 / 11,893 tok/s`** cold prefill (`2K / 8K / 32K / 128K`, `cachedTokens=0`). Across the full SparkDash run, aggregate `/metrics` deltas recorded `1,112,352` accepted / `1,636,042` drafted tokens (`68.0%`, `5.26 tok/step` across `260,824` verify steps). Ready in `39 s` at **`22,016 MiB` boot / `24,062 MiB` peak VRAM** of `32,607 MiB`.
- **Quality, Tool Eval, Guided FSM, Prefix Reuse & Needle (`v0.6.6`, locked recipe server):** Unmodified SparkDash Quality v2 (`T=0` greedy harness default, `1,238` items, `C=4`) scored **`96.6%`** overall `[95.6, 97.5]` (`QA 96.7%`, `Reason 99.5%`, `Arith 99.0%`, `Track 96.4%`, `GSM8K 99.5%`, `MMLU-Pro 88.5%`, `0` errors). Unmodified SparkDash Tool Eval (`T=0` greedy harness default, `regular`, `69` scenarios, `C=4`) scored **`91/100` (Excellent)** (`59` pass, `8` partial, `2` fail; `90` deployability, `88` responsiveness). **135K Needle-in-a-Haystack** (`135,396` prompt tokens) **PASS** in `11.09 s`. Smoke probes verified 1-click DFlash2, `--reuse-prefix` (`2,507/2,571 = 97.51%` cached on Q2), `guided = true` strict `json_schema` output (`{"status": "ok", "count": 42}`), and 12-trial server-default sampling (`12/12` PASS).
- **RealMark RIPAL (`kindlingai/realmark`, `C=1, 2, 4 --probe`, server-default temperature, `enable_thinking: false`):** **`1,952.6` Grade `B`** (`C=1: 2,840.3` at `209.3 t/s` decode / `16/16` / `72.8% C-`, `C=2: 2,076.3` at `365.1 t/s` / `14/16` / `87.6% B+`, `C=4: 1,262.4` at `303.0 t/s` / `16/16` / `89.4% B+`; `0` API errors, `0` compactions, `13,142 t/s` C=1 prefill floor, `1,373,815 t/s` cached restore). At `C=2` (`171K` active context) and `C=4` (`320K`), active context exceeds the `160K` pooled KV cap and triggers prefix re-prefill; pass `--profile ctx256k` (`21.890 GiB` sized) on dedicated 32 GB GPUs to fit `C=2` without eviction.
- **Sizing, anonymous HF reachability & compiler check (`tesserax v0.6.6`):** `tesserax --recipe <local dir> size` reports **`22.75 GB` (`21.185 GiB`)** discrete VRAM need (`19.008 GiB` weights, `1.521 GiB` KV, `0.657 GiB` scratch; `fits=true`), and `--profile ctx256k` sizes at **`23.50 GB` (`21.890 GiB`, `fits=true`)**. Anonymous zero-token HTTP `200` reachability was verified for both pinned HF repos. Offline `check-kernels --arch sm_120a --max-spills 0` (`nvrtc 13.1`, `ptxas 13.1`) passed **`172/172` kernels (`0` failed, `0` spilling)**.

| Config | Engine build | Code / Prose / Structured / JSON (tok/s, C=1) | Prefill 2K / 8K / 32K / 128K (tok/s) | C=2 / C=4 agg (tok/s) | Live VRAM / `tesserax size` |
|---|---|---:|---:|---:|---:|
| `k4-small-mxfp8-dflash2-160k-fp8` (**default**, Small PLE, `DFlash2`, `160K` FP8 KV, gr8 bench) | `v0.7.2` | **711.3** / **367.5** / **1,001.6** / n/a | n/a / **9,880** / **13,836** / **14,505** | **827.6** / **958.3** | 22,865 boot (24,125 peak) MiB / 23.48 GB (21.869 GiB) |
| `k4-small-mxfp8-dflash2-160k-nvfp4` (before the FP8 KV switch, Small PLE, `DFlash2`, `160K` NVFP4 KV) | `v0.6.6` (`ea686aa`) | **668.2** / **362.0** / **853.7** / **398.1** | **18,273** / **13,667** / **13,225** / **11,893** | **1,114.9** / **1,891.1** | 22,016 boot (24,062 peak) MiB / 22.75 GB (21.185 GiB) |

Note: the `v0.7.2` default row was measured with gr8 `bench/bench.py`, and the older rows with SparkDash. The two tools use different prompts and workloads, so do not compare the rows 1:1. The lower C=4 and 8K prefill numbers come from the benchmark tool change, not from FP8 KV.


### FP8 KV switch (2026-12-12, `tesserax v0.7.2`)

The default KV cache is now **FP8** (was NVFP4), and server-default sampling is now `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0` (was `temperature=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05`). A paired 3-arm KV A/B on Qwen4-35B-A3B (stock `v0.7.2`) found FP8 KV at `93/100` Tool Eval vs `92/100` for NVFP4 KV, structured output `11/12` vs `9/12` (NVFP4 KV broke JSON on 2 scenarios), `0/48` vs `2/48` truncations, and lower long-context perplexity (`+0.22%` vs `+1.15%` over BF16 KV at 8K-13.2K). The `2/48` NVFP4 KV `sampling-sweep.py` loop flags in that A/B were on `code_lru` and are the same comment-ruler pattern described below, so they are not counted as real loops.

Re-verified on 1x RTX 5090 (32 GB) with official `tesserax v0.7.2` (`e798c2714c015e7439565c445de73d67eaf764f3`), booted with `tesserax --recipe <local dir> serve` (no extra flags for 160K, `--profile ctx256k` for 256K), Small PLE `@1466d791`:

| Profile | `tesserax size` need | KV | Live VRAM boot / peak | Decode C=1 / C=4 (tok/s, greedy) | 16K TTFT |
|---|---|---|---|---|---|
| default `160K` FP8 KV | `23.48 GB` (`21.869 GiB`) | `2.367 GB` | `22,865` / `24,125` MiB | `369.1`-`377.7` / `609.3`-`645.1` | `0.880`-`0.881 s` |
| `ctx256k` `256K` FP8 KV | `24.68 GB` (`22.983 GiB`) | `3.564 GB` | `24,005` / `25,101` MiB | `324.0` / `703.8` | `0.881`-`0.887 s` |

Decode ranges are two separate boots (3 reps each, `256` tokens). The 256K profile fits with `7.3 GiB` of the `32,607 MiB` card unused at peak.

Loop sweep (`sampling-sweep.py`, `T=1.0, top_p=0.95, top_k=20, min_p=0.0`, `2048` max tokens): pass `44/48` and `181/192`, loop flags `1/48 (first run) and 1/192 (second run)`, both on `code_lru` with `finish_reason=stop` and a valid answer. The sweep does not keep reply text, so we re-ran `code_lru` 64 times with full text kept: rule 2 flagged `15/64` on FP8 KV and `22/64` on NVFP4 KV, and every hit was a `# ... ------` comment ruler. With ruler lines removed, there were `0/64` real loops on both, and `64/64` answers were valid. One `code_merge_intervals` answer in the second run had a Python syntax error (`finish_reason=stop`). The other failures are prose answers that reach the `2048`-token cap while thinking: `9/192` here vs `5/192` on NVFP4 KV.

## Quickstart

1. Install official **Tessera** `v0.6.6` or later:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Fetch and start this low-RAM Small PLE recipe (`~32 GB` total download including `k4` shards, `10.56 GB` `nf4_row` PLE, and DFlash2 drafter; no Hugging Face token required):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-small-tessera-1x-rtx5090 && cd qwen4-35b-a3b-exlr8-small-tessera-1x-rtx5090
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion (omitted sampling parameters automatically inherit `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0` via `sampling_defaults = "model"`):

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about local inference."}],
  "max_tokens": 512
}'
```

To run with the `256K` FP8 KV pool on a dedicated 32 GB RTX 5090 (`24.68 GB` / `22.983 GiB` sized on `v0.7.2`):

```bash
tesserax --recipe . --profile ctx256k serve --host 0.0.0.0 --port 8100
```

## What you need

- **1x NVIDIA RTX 5090 (32 GB, Blackwell `sm_120`)**: `>= 21.869 GiB` free VRAM for default `160K` FP8 KV (`24,125 MiB` live peak on `v0.7.2`), or `>= 22.983 GiB` free VRAM for `--profile ctx256k`
- **16-48 GB host RAM**: `10.56 GB` (`9.83 GiB`) `nf4_row` PLE table in host RAM
- **~36 GB** free local NVMe for `k4` + `dense/` + `ple/` (`@1466d791`) + DFlash2 drafter
- **Tessera** `>=0.6.6` (`ea686aa67400fc4b26d9cf547b2e05e7946ea582` or later)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `[weights].hf` | `@1466d791` (`small`) | Pins the `10.56 GB` `nf4_row` host PLE table (`-30.40 GB` RAM/NVMe vs Full PLE) |
| `--manifest` | `k4` | Selects 4.00 bpw `pmul1x-f16` routed experts (`16.11 GB`) via `manifests/exlr8-manifest-k4.safetensors` |
| `extra.draft` | `DFlash2-exlr8-k4@ec4c13c2` | DFlash2 speculative drafter (`68.0%` acceptance, `5.26 tok/step` across SparkDash) |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell (`sm_120`) |
| `--head-dtype` | `mxfp8` | Blackwell MXFP8 `lm_head` |
| `[lower].compute` | `bf16` | BF16 Tensor Core compute (`172/172` `sm_120a` kernels with `0` spills) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`2.204 GiB` for `160K` tokens; `3.319 GiB` for `256K`) |
| `--max-model-len` | `163840` | `160K` max context per request (optional `262144` via `--profile ctx256k`) |
| `--kv-cache-tokens` | `163840` | `160K` pooled FP8 KV across 4 slots (`23.48 GB` / `21.869 GiB` VRAM need; `22,865 MiB` boot / `24,125 MiB` peak on `v0.7.2`) |
| `--slots` | `4` | Up to 4 concurrent continuous-batched requests |
| `--max-batch-rows` | `1024` | Prefill chunk size |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`97.51%` cached hit verified) |
| `--guided` | enabled | Enables Tessera's guided FSM path (`json_schema` strict output verified alongside DFlash2) |
| `--sampling-defaults` | `model` | Applies `T=1.0, top_p=0.95, top_k=20, min_p=0.0` from `[config."generation_config.json"]` when requests omit sampling params |

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores a large Layer-1 Per-Layer Embedding (PLE) n-gram table in host RAM / SSD (outside GPU VRAM). Two pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` trade host RAM and disk footprint against a small KL delta with `0 B` GPU VRAM change:

| Variant | Pinned revision | PLE table size (disk & host RAM) | Delta vs Full | GPU VRAM delta | Paired weights-bundle KL vs BF16 (`k4`) | Min `tesserax` |
|---|---|---:|---:|---:|---|---|
| **Full PLE (BF16)** | `@161790ba` (`main`) | `40.96 GB` (`38.15 GiB`) | baseline | `0 B` | WikiText `0.03335`, H2H `0.06138`, Final `0.10810` | `>=0.6.4` |
| **Small PLE (`nf4_row`)** | `@1466d791` (`small`) | `10.56 GB` (`9.83 GiB`) | **`-30.40 GB` (`-74.2%`)** | **`0 B`** | WikiText `0.03688` (`+0.00353`), H2H `0.06840` (`+0.00702`), Final `0.11736` (`+0.00926`) | `>=0.6.6` |

(Across `k4` and `k4.5` manifests, Small `nf4_row` PLE adds `+0.00353` to `+0.00407` WikiText KL, `+0.00702` to `+0.00902` H2H KL, and `+0.00926` to `+0.01350` held-out Final KL vs Full BF16 PLE. This RTX 5090 recipe requires `tesserax >=0.6.6` due to Small `nf4_row` PLE and MXFP8 `lm_head`.)

This sibling recipe always pins **Small PLE (`@1466d791`)** for 16-48 GB RAM hosts. If you have `>= 64 GB` host RAM (or want automatic RAM-based selection between Full and Small PLE), use [exlr8-tessera](../exlr8-tessera/README.md).

Note: on an RTX 5090, `tesserax --recipe kindling:qwen4-35b-a3b` auto-picks the RTX 3090 recipe, because this folder's `kindling.json` has no auto-pick entry (Tessera `v0.6.6` auto-pick does not check GPU architecture). Use this folder directly (`--recipe .` from a clone) to get the RTX 5090 tuning.

## RealMark agentic load

![RealMark C=1, 2, 4 on 1x RTX 5090 Small PLE](docs/realmark-1x-rtx5090-small.png)

Measured on the locked 1-click recipe (`tesserax v0.6.6`, `@1466d791` Small PLE, `DFlash2`, `160K` NVFP4 KV, `guided = true`, `--recipe <local dir>`) with `kindlingai/realmark` (`--lanes 1 2 4 --probe`, server-default temperature, `--extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'` per the thinking-model RealMark protocol): **RIPAL `1,952.6` Grade `B`** (`C=1: 2,840.3` / `16/16` / `72.8% C-`, `C=2: 2,076.3` / `14/16` time-cap due to `171K > 160K` KV pool / `87.6% B+`, `C=4: 1,262.4` / `16/16` / `89.4% B+`; `0` API errors, `0` compactions, `13,142 t/s` C=1 prefill floor, `1,373,815 t/s` cached restore).

## Other sizes

- **32 GB RTX 5090 (64 GB+ RAM / auto-select Full vs Small PLE):** [1x RTX 5090 (32 GB) EXLR8 `k4`](../exlr8-tessera/README.md) (`23.48 GB` VRAM with `160K` FP8 KV, auto-selects `40.96 GB` BF16 PLE on `>= 64 GB` RAM or `10.56 GB` Small PLE on `16-48 GB` RAM)
- **16 GB RTX GPU (`k2`):** [1x RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md) (`15.91 GB` / `14.82 GiB`, 128K FP8 KV)
- **24 GB RTX GPU (`k3` / `bit250` / `k2`):** [1x RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md) (`256K` FP8 KV)
- **96 GB RTX PRO 6000 (BF16):** [1x RTX PRO 6000 BF16 Tessera recipe](../../../rtx-pro-6000/1x/bf16-tessera/README.md)
- **128 GB DGX Spark (`k4`):** [1x DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32-48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64-128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-small-tessera-1x-rtx5090` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.6` (`ea686aa67400fc4b26d9cf547b2e05e7946ea582`; full SparkDash decode/prefill/quality/tool, 12-trial server-default sampling, `--reuse-prefix`, `guided=true`, 135K needle, RealMark C=1/2/4, sizing, and `172/172` 0-spill `sm_120a` kernel audit verified live on `v0.6.6`).
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`1466d79114ed2ba5f14226b1fa79220a3531eaf7` Small `nf4_row` PLE; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
