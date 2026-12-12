# Qwen4-35B-A3B EXLR8 k4 on 1x RTX 5090 (32 GB)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, host-resident PLE n-gram table, and BF16 vision tower) in **EXLR8 `k4`** (`4.00 bpw`, `pmul1x-f16` codebook) with **DFlash2** speculative decoding (`@ec4c13c2`), Blackwell **MXFP8** dense linears and **MXFP8 `lm_head`**, and **160K pooled FP8 KV** across 4 slots sized for **1x NVIDIA RTX 5090 (32 GB, Blackwell `sm_120`)** with official [Tessera](https://github.com/kindlingai/tessera) `>=0.6.6`.

This recipe automatically selects the right host PLE table for your machine's system RAM: hosts with `>= 64 GB` RAM (`min_host_gib = 56.0`) auto-select **`--profile full`** (`40.96 GB` BF16 PLE, `@161790ba`), while 16-48 GB hosts fall back to **`--profile small`** (`10.56 GB` `nf4_row` PLE, `@1466d791`). Both options use the exact same **`23.48 GB` (`21.869 GiB`)** discrete VRAM footprint on `tesserax v0.7.2` (`22,865 MiB` boot / `24,125 MiB` peak) and compile **`172/172` `sm_120a` kernels with `0` register spills**. For a dedicated low-RAM folder that pins Small PLE directly, see [exlr8-small-tessera](../exlr8-small-tessera/README.md).

## Results

Benchmarked and verified `2026-12-08` on 1x NVIDIA GeForce RTX 5090 (32 GB, `sm_120`, 128 GB host RAM) with official released `tesserax v0.6.6` (`ea686aa67400fc4b26d9cf547b2e05e7946ea582`) booted strictly via `tesserax --recipe <local dir> serve` (zero ad-hoc flags, auto-selecting `[profile.full]` `@161790ba` + DFlash2 `@ec4c13c2`):

- **Before the FP8 KV switch: `160K` NVFP4 KV + DFlash2 (`k4-mxfp8-dflash2-160k-nvfp4`, 4 slots, `guided = true`, unmodified SparkDash, `--decode-temperature 0.0`, `thinking=true`, `400 max_tokens`):** **`604.1 tok/s`** structured, **`475.4 tok/s`** JSON, **`410.1 tok/s`** code, **`327.6 tok/s`** prose (`C=1`), **`354.6 tok/s`** at `32K` context (`C=1`, **`575.6 tok/s`** `C=2`), **`1,139.9 tok/s`** structured (`675.8` JSON / `595.6` code / `512.3` prose) at `C=2`, **`1,739.2 tok/s`** structured (`825.9` JSON / `719.3` prose / `711.7` code) at `C=4`, and **`17,835 / 14,734 / 13,755 / 12,924 tok/s`** cold prefill (`2K / 8K / 32K / 128K`, `cachedTokens=0`). Across the full SparkDash run, aggregate `/metrics` deltas recorded `1,197,973` accepted / `1,893,834` drafted tokens (`63.3%`, `5.17 tok/step` across `287,325` verify steps). Ready in `53 s` at **`22,016 MiB` boot / `23,982 MiB` SparkDash peak** (`24,046 MiB` RealMark peak) of `32,607 MiB` VRAM (`95.3 GiB` min host `MemAvailable`).
- **Quality, Tool Eval, Guided FSM, Prefix Reuse & Needle (`v0.6.6`, locked recipe server):** Unmodified SparkDash Quality v2 (`T=0` greedy harness default, `1,238` items, `C=4`) scored **`96.8%`** overall `[95.8, 97.7]` (`QA 97.3%`, `Reason 99.5%`, `Arith 99.5%`, `Track 97.9%`, `GSM8K 99.5%`, `MMLU-Pro 87.2%`, `0` errors). Unmodified SparkDash Tool Eval (`T=0` greedy harness default, `regular`, `69` scenarios, `C=4`) scored **`89/100` (Good)** (`56` pass, `11` partial, `2` fail; `88` deployability, `87` responsiveness). **135K Needle-in-a-Haystack** (`135,396` prompt tokens) **PASS** in `11.7 s`. Smoke probes on the same locked server verified 1-click DFlash2 (`399/601` spec accepted), `--reuse-prefix` (`2,507/2,571 = 97.51%` cached on Q2), and `guided = true` strict `json_schema` output (`{"status": "ok", "count": 42}`).
- **Server-default sampling validation (`v0.6.6`, `sampling_defaults = "model"`, before the sampling update):** the `2026-12-08` run used the previous `[config."generation_config.json"]` values `temperature=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05`. A 12-trial bounded validation with zero client sampling overrides (`6` prompts x thinking ON and OFF, `max_tokens=1024`) passed **`12/12`** (`0` errors, `4/4` JSON valid, `1,595/2,749` spec accepted).
- **RealMark RIPAL (`kindlingai/realmark`, `C=1, 2, 4 --probe`, server-default temperature, `enable_thinking: false`):** **`1,884.4` Grade `B`** (`C=1: 2,843.8` at `207.8 t/s` decode / `16/16` / `79.2% C+`, `C=2: 2,075.8` at `360.3 t/s` / `14/16` / `87.9% B+`, `C=4: 1,133.5` at `610.6 t/s` / `16/16` / `85% B`; `0` API errors, `0` compactions, `13,452 t/s` C=1 prefill floor, `1,445,741 t/s` cached restore). At `C=2` (`171K` active context) and `C=4` (`344K`), active context exceeds the `160K` pooled KV cap and triggers prefix re-prefill (`C=2` hit its `122.9 s` time cap at `14/16`); on a dedicated 32 GB card, pass `--profile ctx256k` (`21.890 GiB` sized) to fit `C=2` without eviction.
- **Sizing, anonymous HF reachability & compiler check (`tesserax v0.6.6`):** `tesserax --recipe <local dir> size` reports **`22.75 GB` (`21.185 GiB`)** discrete VRAM need (`19.008 GiB` weights, `1.521 GiB` KV, `0.657 GiB` scratch; `fits=true`), and `--profile ctx256k` sizes at **`23.50 GB` (`21.890 GiB`, `fits=true`)**. Anonymous zero-token HTTP `200` reachability was verified for both pinned HF repos. Offline `check-kernels --arch sm_120a --max-spills 0` (`nvrtc 13.1`, `ptxas 13.1`) passed **`172/172` kernels (`0` failed, `0` spilling)**.
- **Served-config KL vs BF16 Gold (`--weight-dtype mxfp8 --head-dtype mxfp8`):** `H2H` **`0.07322`** (`90.67%` top-1), `WikiText` **`0.04298`** (`91.25%`), `Final` **`0.12578`** (`89.63%`); MXFP8 `lm_head` recovers `87-91%` of the `int4_g32` head KL tax for `+227.3 MiB` VRAM.

| Config | Engine build | Code / Prose / Structured / JSON (tok/s, C=1) | Prefill 2K / 8K / 32K / 128K (tok/s) | C=2 / C=4 agg (tok/s) | Live VRAM / `tesserax size` |
|---|---|---:|---:|---:|---:|
| `k4-mxfp8-dflash2-160k-fp8` (**default**, `DFlash2`, `160K` FP8 KV, gr8 bench) | `v0.7.2` | **694.2** / **357.4** / **985.1** / n/a | n/a / **9,911** / **13,876** / **14,865** | **792.5** / **972.9** | 22,865 boot (24,125 peak) MiB / 23.48 GB (21.869 GiB) |
| `k4-mxfp8-dflash2-160k-nvfp4` (before the FP8 KV switch, `DFlash2`, `160K` NVFP4 KV) | `v0.6.6` (`ea686aa`) | **410.1** / **327.6** / **604.1** / **475.4** | **17,835** / **14,734** / **13,755** / **12,924** | **1,139.9** / **1,739.2** | 22,016 boot (24,046 peak) MiB / 22.75 GB (21.185 GiB) |
| `k4-mxfp8-mtp4-262k-fp8` (historical `MTP-4`, `256K` FP8 KV) | `v0.6.4` (`2c2d9771c`) | 315.7 / 358.4 / 600.5 / 434.7 | 17,584 / 14,011 / 13,336 / 10,810 | 778.0 / 1,247.5 | 25,705 boot (28,097 peak) MiB / 26.59 GB (24.77 GiB) |
| `k4-mxfp8-512k-fp8` (historical non-MTP, `512K` FP8 KV) | `v0.6.0` (`3b4767216`) | 246.7 / 243.9 / 247.0 / 246.1 | 18,830 / 15,110 / 14,136 / n/a | 395.6 / 636.8 | 26,907 MiB / 27.79 GB (25.88 GiB) |

Note: the `v0.7.2` default row was measured with gr8 `bench/bench.py`, and the older rows with SparkDash. The two tools use different prompts and workloads, so do not compare the rows 1:1. The lower C=4 and 8K prefill numbers come from the benchmark tool change, not from FP8 KV. This folder's `v0.7.2` run used `--profile small` (Full PLE files were not on the test host, and GPU weights are the same). Its prefill numbers come from a fresh-boot prefill-only rerun: the first full run had a `9,924` tok/s 128K outlier, and the rerun gave `14,865`.


### FP8 KV switch (2026-12-12, `tesserax v0.7.2`)

The default KV cache is now **FP8** (was NVFP4), and server-default sampling is now `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0` (was `temperature=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05`). A paired 3-arm KV A/B on Qwen4-35B-A3B (stock `v0.7.2`) found FP8 KV at `93/100` Tool Eval vs `92/100` for NVFP4 KV, structured output `11/12` vs `9/12` (NVFP4 KV broke JSON on 2 scenarios), `0/48` vs `2/48` truncations, and lower long-context perplexity (`+0.22%` vs `+1.15%` over BF16 KV at 8K-13.2K). The `2/48` NVFP4 KV `sampling-sweep.py` loop flags in that A/B were on `code_lru` and are the same comment-ruler pattern described below, so they are not counted as real loops.

Re-verified on 1x RTX 5090 (32 GB) with official `tesserax v0.7.2` (`e798c2714c015e7439565c445de73d67eaf764f3`), booted with `tesserax --recipe <local dir> --profile small serve` (`--profile ctx256k-small` for 256K), Small PLE `@1466d791`. The Full PLE files were not on the test host. PLE is host-resident, so GPU VRAM is the same for the Full PLE:

| Profile | `tesserax size` need | KV | Live VRAM boot / peak | Decode C=1 / C=4 (tok/s, greedy) | 16K TTFT |
|---|---|---|---|---|---|
| default `160K` FP8 KV | `23.48 GB` (`21.869 GiB`) | `2.367 GB` | `22,865` / `24,125` MiB | `353.7`-`432.3` / `519.3`-`666.3` | `0.879`-`0.939 s` |
| `ctx256k` `256K` FP8 KV | `24.68 GB` (`22.983 GiB`) | `3.564 GB` | `24,005` / `25,101` MiB | `399.4` / `615.8` | `0.881`-`0.887 s` |

Decode ranges are two separate boots (3 reps each, `256` tokens). The 256K profile fits with `7.3 GiB` of the `32,607 MiB` card unused at peak.

Loop sweep (`sampling-sweep.py`, `T=1.0, top_p=0.95, top_k=20, min_p=0.0`, `2048` max tokens): pass `47/48` and `176/192`, loop flags `0/48 (first run) and 9/192 (second run)`. The 9 flags were `8` on `code_lru` and `1` on `code_parse_kv`, all with `finish_reason=stop` and a valid answer. The sweep does not keep reply text, so we re-ran `code_lru` 64 times with full text kept (on the Small PLE folder): rule 2 flagged `15/64` on FP8 KV and `22/64` on NVFP4 KV, and every hit was a `# ... ------` comment ruler. With ruler lines removed, there were `0/64` real loops on both, and `64/64` answers were valid. The `code_parse_kv` flag was not re-checked. The other failures are prose answers that reach the `2048`-token cap while thinking: `7/192` here vs `5/192` on NVFP4 KV.

## Quickstart

1. Install official **Tessera** `v0.6.6` or later:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Fetch and start this RTX 5090 recipe (Tessera auto-selects Full PLE on `>= 64 GB` RAM hosts or Small PLE on `16-48 GB` RAM hosts, and pulls only `k4` shards + DFlash2 drafter; no Hugging Face token required):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-rtx5090 && cd qwen4-35b-a3b-exlr8-tessera-1x-rtx5090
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
# Or with Small PLE (16-48 GB host RAM):
tesserax --recipe . --profile ctx256k-small serve --host 0.0.0.0 --port 8100
```

## What you need

- **1x NVIDIA RTX 5090 (32 GB, Blackwell `sm_120`)**: `>= 21.869 GiB` free VRAM for default `160K` FP8 KV (`24,125 MiB` live peak on `v0.7.2`), or `>= 22.983 GiB` free VRAM for `--profile ctx256k`
- **Host RAM**: `64 GB+` for automatic Full PLE (`40.96 GB` BF16) or `16-48 GB` for automatic Small PLE (`10.56 GB` `nf4_row`)
- **Free local NVMe**: `~70 GB` for Full PLE (`@161790ba` + DFlash2) or `~36 GB` for Small PLE (`@1466d791` + DFlash2)
- **Tessera** `>=0.6.6` (`ea686aa67400fc4b26d9cf547b2e05e7946ea582` or later)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4.00 bpw `pmul1x-f16` routed experts (`16.11 GB`) via `manifests/exlr8-manifest-k4.safetensors` |
| `extra.draft` | `DFlash2-exlr8-k4@ec4c13c2` | DFlash2 speculative drafter (`63.3%` acceptance, `5.17 tok/step` across SparkDash) |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell (`sm_120`) |
| `--head-dtype` | `mxfp8` | Blackwell MXFP8 `lm_head` (recovers `87-91%` of `int4_g32` head KL tax for `+227.3 MiB` VRAM) |
| `[lower].compute` | `bf16` | BF16 Tensor Core compute (stock `v0.6.6` kernels; `172/172` `sm_120a` kernels with `0` spills) |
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

(Across `k4` and `k4.5` manifests, Small `nf4_row` PLE adds `+0.00353` to `+0.00407` WikiText KL, `+0.00702` to `+0.00902` H2H KL, and `+0.00926` to `+0.01350` held-out Final KL vs Full BF16 PLE. This RTX 5090 recipe requires `tesserax >=0.6.6` for both profiles due to MXFP8 `lm_head`.)

This recipe auto-selects by host RAM (`min_host_gib = 56.0` in `recipe.toml`): machines with `>= 64 GB` RAM automatically pick **`--profile full`** (`@161790ba`), while `16-48 GB` RAM hosts automatically fall back to **`--profile small`** (`@1466d791`). Override explicitly with `--profile full`, `--profile small`, `--profile ctx256k`, or `--profile ctx256k-small`, or use the standalone low-RAM sibling [exlr8-small-tessera](../exlr8-small-tessera/README.md) (full `v0.6.6` RTX 5090 benchmarks: `853.7` struct / `668.2` code tok/s C=1, `1,891.1` C=4, `96.6%` Quality v2, `91/100` Tool Eval, `1,952.6` Grade B RealMark).

Note: on an RTX 5090, `tesserax --recipe kindling:qwen4-35b-a3b` auto-picks the RTX 3090 recipe, because this folder's `kindling.json` has no auto-pick entry (Tessera `v0.6.6` auto-pick does not check GPU architecture). Use this folder directly (`--recipe .` from a clone) to get the RTX 5090 tuning.

## RealMark agentic load

![RealMark C=1, 2, 4 on 1x RTX 5090](docs/realmark-1x-rtx5090.png)

Measured on the locked 1-click recipe (`tesserax v0.6.6`, `[profile.full]` `@161790ba`, `DFlash2`, `160K` NVFP4 KV, `guided = true`, `--recipe <local dir>`) with `kindlingai/realmark` (`--lanes 1 2 4 --probe`, server-default temperature, `--extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'` per the thinking-model RealMark protocol): **RIPAL `1,884.4` Grade `B`** (`C=1: 2,843.8` / `16/16` / `79.2% C+`, `C=2: 2,075.8` / `14/16` time-cap due to `171K > 160K` KV pool / `87.9% B+`, `C=4: 1,133.5` / `16/16` / `610.6 t/s` decode / `85% B`; `0` API errors, `0` compactions, `13,452 t/s` C=1 prefill floor, `1,445,741 t/s` cached restore).

## Other sizes

- **32 GB RTX 5090 (Low-RAM 16-48 GB hosts, Small PLE):** [1x RTX 5090 (32 GB) EXLR8 `k4` Small PLE](../exlr8-small-tessera/README.md) (`23.48 GB` VRAM with `160K` FP8 KV, `10.56 GB` `nf4_row` PLE; `v0.6.6` NVFP4 KV results: `853.7` struct / `1,891.1` C=4 tok/s, `96.6%` Quality v2, `91/100` Tool Eval)
- **16 GB RTX GPU (`k2`):** [1x RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md) (`15.91 GB` / `14.82 GiB`, 128K FP8 KV)
- **24 GB RTX GPU (`k3` / `bit250` / `k2`):** [1x RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md) (`256K` FP8 KV)
- **96 GB RTX PRO 6000 (BF16):** [1x RTX PRO 6000 BF16 Tessera recipe](../../../rtx-pro-6000/1x/bf16-tessera/README.md)
- **128 GB DGX Spark (`k4`):** [1x DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32-48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64-128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-rtx5090` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.6` (`ea686aa67400fc4b26d9cf547b2e05e7946ea582`; full SparkDash decode/prefill/quality/tool, 12-trial server-default sampling, `--reuse-prefix`, `guided=true`, 135K needle, RealMark C=1/2/4, sizing, and `172/172` 0-spill `sm_120a` kernel audit verified live on `v0.6.6`).
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`161790ba2d977a2e954fbef3b63a50f693418761` Full PLE / `1466d79114ed2ba5f14226b1fa79220a3531eaf7` Small PLE; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
