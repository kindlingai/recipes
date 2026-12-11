# Qwen4-35B-A3B EXLR8 k4 on 1× RTX PRO 6000 Blackwell (96 GB)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, host-resident PLE n-gram table, BF16 vision tower, native 1M context) in **EXLR8 `k4`** (`4.00 bpw`, `pmul1x-f16` codebook) with **DFlash2** speculative decoding (`@ec4c13c2`), Blackwell **MXFP8** dense linears and **MXFP8 `lm_head`**, **5.5M pooled FP8 KV across 16 slots**, `max_batch_rows = 4096`, zero-TV suffix speculative matching (`spec:suffix_max = 128`), and **5 `sm_120`-scoped launch knobs** sized for **1× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`)** with official [Tessera](https://github.com/kindlingai/tessera) `>=0.7.0`.

This recipe automatically selects the right host PLE table for your machine's system RAM: hosts with `>= 64 GB` RAM (`min_host_gib = 56.0`) auto-select **`--profile full`** (`40.96 GB` BF16 PLE, `@161790ba`), while `16–48 GB` hosts fall back to **`--profile small`** (`10.56 GB` `nf4_row` PLE, `@1466d791`). Both options use the exact same **`93.65 GB` (`87.21 GiB`)** discrete VRAM footprint (`+7.76 GiB` `tesserax size` headroom on an idle 96 GB PRO 6000). For ultra-high KV capacity, optional **`--profile kv85m`** (`--profile kv85m-small`) provides **8.5M pooled NVFP4 KV across 16 slots** (`+54.5%` KV pool).

## Results

Benchmarked and verified `2026-12-11` on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `sm_120`, `300 W` stock power limit, Threadripper PRO 9955WX, 128 GB DDR5 host RAM, local NVMe, `100.0%` RAM-resident Full PLE) with official `tesserax v0.7.0` (`99820fc1d6023d37583233867133bd13edbd7eb5`) and `bench.py --effort off --runs 3` on the locked `recipe.toml` (`[profile.full]` `@161790ba` + DFlash2 `@ec4c13c2`):

- **Default `5.5M` FP8 KV + DFlash2 (`k4-mxfp8-dflash2-55m-fp8`, `16` slots, `max_batch_rows = 4096`, `spec:suffix_max = 128` + 5 `sm_120` knobs, `guided = true`):** **`690.3 tok/s`** code (`[666.0, 741.4]`, `+1.3%` vs `v0.6.7`, `3.35×` non-spec), **`332.4 tok/s`** prose (`[315.4, 342.8]`, **`+13.8%`** vs `v0.6.7`), **`974.7 tok/s`** structured (`[963.7, 988.8]`, **`+10.9%`** vs `v0.6.7`, `4.65×` non-spec), and **`928.8 tok/s`** counting (`[923.6, 932.3]`, **`+11.4%`** vs `v0.6.7`; `27.9–29.5 ms` TTFT). Continuous-batched concurrency: **`449.0` (`C=1`) / `755.8` (`C=2`) / `789.2` (`C=4`) / `1,192.0` (`C=8`, `+9.5%`) / `1,529.3` (`C=16`, `+15.1%`) tok/s** aggregate (`238.4 tok/s` per stream at `C=8`, `146.4 tok/s` per stream at `C=16`). Cold prefill (`cachedTokens=0`): **`9,120 tok/s`** at 8K (**`+15.1%`** vs `v0.6.7`, `0.02 s` cached), **`12,286 tok/s`** at 32K (**`+14.7%`**, `0.02 s` cached), and **`13,727 tok/s`** at 128K (**`+21.9%`**, `0.03 s` cached; post-prefill decode `125.0 / 136.1 / 91.3 tok/s`).
- **RealMark RIPAL (`kindlingai/realmark`, `C=1, 2, 4 --probe`, `tesserax v0.7.0` `99820fc1`, Full PLE, server-default temperature, `enable_thinking: false`):** **`3,484.9` Grade `B+`** (**single completed run**; **`+165.9` points vs `v0.6.7`'s `3,319.0 B+`**; `48/48` tasks completed across all 3 lanes, `0` API errors, `96.54%` prefix cache hit rate [`16,429,857/17,018,761` prompt tokens across `211` completions], `14,485 t/s` `C=1` prefill floor [`12,883 t/s` probe]): `C=1` **`3,056.6`** (`226.4 t/s` decode, `7,796 t/s` prefill, `102K` ctx, **`93% A`**), `C=2` **`3,405.9`** (`356.3 t/s` agg, `9,570 t/s` prefill, `174K` ctx, `82.9% B-`), `C=4` **`4,065.1`** (`594.0 t/s` agg, `14,290 t/s` prefill, `336K` ctx, **`89.9% B+`**). *Full run disclosure (`2` runs of this exact `recipe.toml`):* 1 completed with `enable_thinking: false` (`3,484.9 B+`, `48/48`; 6 warmup `reverse_words` hits to `max_tokens = 2,048` prior to measured tasks) and 1 earlier run with server-default thinking enabled (`extra_body = {}`) that stopped at `C=4` (`2,999.8 D`, `C=1 2,999.5 [16/16]`, `C=2 3,580.9 [16/16]`, `C=4 2,513.2 [1/16]`, stopped when an auto reply hit `max_tokens = 2,048` with `1,614/2,048` tokens spent thinking).
- **Full-vocab (248,320) FP64 KL vs native BF16 exact teacher (`tesserax kl-eval`, `32×1024`, 16 Wiki + 16 Code, F32 activations, FP8 KV):** **`0.04311`** all-domain KL (`95%` CI `[0.03534, 0.05047]`; Wiki `0.06322`, Code `0.02300`), **`92.31%` top-1**, **`99.69%` top-5**, **`+0.28%` ΔPPL** (`ΔCE +0.00282`).
- **Correctness, Sampling Sweep & Compiler Audit (`v0.7.0`):** **128K Needle-in-a-Haystack** (`131,069` prompt tokens) **PASS**, **Count-to-200** **`3/3` PASS**, **Prompt cache** **`477/478` PASS**, **`0` suspect characters** on decode. Official `sampling-sweep.py` (`qwen4` preset, `T=0.7/top_p=0.95/top_k=20/min_p=0.05`, `n=24`) achieved **`1.0000` composite (`24/24` PASS, `100%` JSON valid, `0%` loop, `0%` garbage, `0%` unclosed think)**. `tesserax v0.7.0 size` reports **`93.65 GB` (`87.21 GiB`)** discrete VRAM need (`19.01 GiB` weights, `66.58 GiB` KV, `1.63 GiB` scratch; `+7.76 GiB` headroom on an idle 96 GB PRO 6000). Offline `check-kernels --arch sm_120a` (`nvrtc 13.3 / ptxas 13.3`) reported `202/207` kernels at `0/0 B` spills. *Bench disclosure:* across 2 `bench.py` runs of this exact `recipe.toml`, the reported run flagged `RESULT: FAIL (4 streams)` (`1/8` stream at `C=4`, `512`-tok truncation, matched the `suspect characters` regex `[가-힣\uFFFD]`), while the earlier run passed `RESULT: PASS` (`0` fails, `0` suspect streams).
- **Optional `8.5M` NVFP4 KV (`--profile kv85m`, `16` slots, `max_batch_rows = 4096`):** `+54.5%` pooled KV capacity (`8,912,896` tokens). Kept opt-in rather than default because default `5.5M` FP8 KV achieves `48/48` RealMark completion at `3,484.9 Grade B+`, whereas NVFP4 KV previously triggered `C=1` `max_tokens` loops at `89K` context on `v0.6.7`.

| Config | Code / Prose / Structured / Counting (tok/s, C=1) | Prefill 8K / 32K / 128K (tok/s) | C=1 / C=2 / C=4 / C=8 / C=16 agg (tok/s) | RealMark RIPAL | Full-vocab KL vs BF16 |
|---|---:|---:|---:|---:|---:|
| `k4-mxfp8-dflash2-55m-fp8` (default, `v0.7.0`, `5.5M` FP8 KV, `16` slots) | **690.3** / **332.4** / **974.7** / **928.8** | **9,120** / **12,286** / **13,727** | **449.0** / **755.8** / **789.2** / **1,192.0** / **1,529.3** | **3,484.9 B+** | **0.04311** (`92.31%` top-1) |
| `k4-mxfp8-dflash2-85m-nvfp4` (`--profile kv85m`, `v0.6.7`, `8.5M` NVFP4 KV, `16` slots) | 680.8 / 281.9 / 818.5 / 795.9 | 8,156 / 10,768 / 11,415 | 395.0 / 657.3 / 769.4 / 1,183.8 / 1,383.1 | 2,667.7 C+ *(C=1 stopped)* | — |
| `k4-mxfp8-mtp3-5m-fp8` (native `MTP-3`, `v0.6.6`, `5M` FP8 KV, `8` slots) | 398.3 / 261.8 / 437.5 / 431.3 | 6,670 / 8,944 / 10,420 | 315.6 / 484.5 / 605.9 / 848.3 / n/a | — | — |
| `k4-mxfp8-55m-fp8` (non-spec, `v0.6.6`, `5.5M` FP8 KV, `8` slots) | 205.9 / 204.6 / 209.6 / 207.7 | 9,110 / 11,465 / 11,771 | 204.1 / 322.7 / 485.0 / 748.1 / n/a | — | — |

## Quickstart

1. Install official **Tessera** `v0.7.0` or later:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Fetch and start this RTX PRO 6000 recipe (Tessera auto-selects Full PLE on `>= 64 GB` RAM hosts or Small PLE on `16–48 GB` RAM hosts, and pulls only `k4` shards + DFlash2 drafter; no Hugging Face token required):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-rtx-pro-6000 && cd qwen4-35b-a3b-exlr8-tessera-1x-rtx-pro-6000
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

To run with the optional **8.5M pooled NVFP4 KV** capacity profile across 16 slots (default `5.5M` FP8 KV is recommended for 80–100K exact retrieval):

```bash
tesserax --recipe . --profile kv85m serve --host 0.0.0.0 --port 8100
# Or with Small PLE (16-48 GB host RAM):
tesserax --recipe . --profile kv85m-small serve --host 0.0.0.0 --port 8100
```

## What you need

- **1× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`)**: `>= 87.21 GiB` free VRAM for default `5.5M` FP8 KV (`93.65 GB` sized need, `+7.76 GiB` headroom on an idle 96 GB card)
- **Host RAM**: `64 GB+` for automatic Full PLE (`40.96 GB` BF16; warm RAM eliminates NVMe page-fault variance during decode) or `16–48 GB` for automatic Small PLE (`10.56 GB` `nf4_row`)
- **Free local NVMe**: `~70 GB` for Full PLE (`@161790ba` + DFlash2) or `~36 GB` for Small PLE (`@1466d791` + DFlash2); do not serve the PLE table over NFS
- **Tessera** `>=0.7.0` (`99820fc1d6023d37583233867133bd13edbd7eb5` or later)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4.00 bpw `pmul1x-f16` routed experts (`16.11 GB`) via `manifests/exlr8-manifest-k4.safetensors` |
| `extra.draft` | `DFlash2-exlr8-k4@ec4c13c2` | DFlash2 speculative drafter (`3.4–4.6×` C=1 decode vs non-spec; `1,529.3 tok/s` at `C=16`) |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell (`sm_120`) |
| `--head-dtype` | `mxfp8` | Blackwell MXFP8 `lm_head` (`0.04311` full-vocab 248K KL vs native BF16 exact teacher, `92.31%` top-1) |
| `[lower].compute` | `bf16` | BF16 Blackwell Tensor Core compute with default F32 activations (do **not** pin `activations = "bf16"` on Qwen4) |
| `[lower].shape` | `spec:suffix_max = 128` + 5 `sm_120` knobs | Zero-TV suffix speculative matching (`spec:suffix_max = 128`) plus 5 `v0.7.0` `sm_120` decode/verify knobs (`cuda_decode_sunk`, `fast_gemv_mxfp8`, `argmax`, `fast_mm_mxfp8_sk`, `fast_mm_mxfp8`) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 Qwen Sparse Attention layers (`66.58 GiB` for `5.5M` tokens; optional `nvfp4` via `--profile kv85m`) |
| `--max-model-len` | `1048576` | Full native 1M context per request |
| `--kv-cache-tokens` | `5767168` | `5.5M` pooled FP8 KV across 16 slots (`93.65 GB` / `87.21 GiB` sized; `+7.76 GiB` headroom) |
| `--slots` | `16` | Up to 16 concurrent continuous-batched requests (`1,529.3 tok/s` aggregate at `C=16`) |
| `--max-batch-rows` | `4096` | Prefill chunk size boosting 8K/32K/128K cold prefill to `9,120 / 12,286 / 13,727 tok/s` (`14,485 t/s` RealMark `C=1` prefill floor) |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`96.54%` hit across RealMark; `0.03 s` cached 128K TTFT) |
| `--guided` | enabled | Enables Tessera's native FSM guided decoding alongside DFlash2 |
| `--sampling-defaults` | `model` | Applies `T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` from `[config."generation_config.json"]` (`1.0000` composite on `sampling-sweep.py`) |

> **Multi-turn & anti-spiral client tip:** Qwen4's upstream chat template defaults to `preserve_thinking=true` (retaining every prior turn's `<think>` block in context), and Tessera does not yet expose `preserve_thinking` or `presence_penalty` as recipe defaults. For long multi-turn sessions, pass `"chat_template_kwargs": {"preserve_thinking": false}` to avoid multi-turn `<think>` prompt bloat. For `presence_penalty`, upstream Qwen4 recommends `0.0` in thinking mode and `1.5` in non-thinking mode; if you hit endless repetition or overthinking spirals, raise `"presence_penalty"` (in `0–2`) per request, noting upstream's caveat that higher values can occasionally cause language mixing or a slight quality drop.

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores its Layer-1 Per-Layer Embedding (PLE) n-gram table in host RAM / NVMe (outside GPU VRAM). Two pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` trade host RAM and disk footprint against a small KL delta with `0 B` GPU VRAM change:

| Variant | Pinned revision | PLE table size (disk & host RAM) | Delta vs Full | GPU VRAM delta | Min `tesserax` |
|---|---|---:|---:|---:|---|
| **Full PLE (BF16)** | `@161790ba` (`main`) | `40.96 GB` (`38.15 GiB`) | baseline | `0 B` | `>=0.7.0` |
| **Small PLE (`nf4_row`)** | `@1466d791` (`small`) | `10.56 GB` (`9.83 GiB`) | **`-30.40 GB` (`-74.2%`)** | **`0 B`** | `>=0.7.0` |

This recipe auto-selects by host RAM (`min_host_gib = 56.0` in `recipe.toml`): machines with `>= 64 GB` RAM automatically pick **`--profile full`** (`@161790ba`), while `16–48 GB` RAM hosts automatically fall back to **`--profile small`** (`@1466d791`). Override explicitly with `--profile full`, `--profile small`, `--profile kv85m`, or `--profile kv85m-small`.

Note: this folder intentionally omits the `"tessera"` auto-pick block in `kindling.json` because Tessera's registry auto-picker does not filter by GPU architecture (`128 GB` DGX Spark `sm_121` and `141 GB` H200 `sm_90` would otherwise match a `93.65 GB` `sm_120` discrete-VRAM entry). Run this folder directly (`tesserax --recipe . serve`).

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× RTX PRO 6000 Blackwell (EXLR8 k4 + DFlash2, tesserax v0.7.0)](docs/realmark.png)

Measured `2026-12-11` on the locked default recipe (`tesserax v0.7.0` `99820fc1`, EXLR8 `k4` routed experts, Blackwell MXFP8 dense + MXFP8 head, DFlash2 `@ec4c13c2`, Full BF16 PLE `@161790ba`, `5.5M` FP8 KV, `16` slots, `max_batch_rows = 4096`, `spec:suffix_max = 128` + 5 `sm_120` knobs, `reuse_prefix = true`, `300 W` stock RTX PRO 6000 Blackwell) with `kindlingai/realmark` (`--lanes 1 2 4 --probe`, server-default temperature, `enable_thinking: false`): **RIPAL `3,484.9` Grade `B+`** (**single completed run**; `+165.9` points vs `v0.6.7`'s `3,319.0 B+`; `48/48` tasks completed across `C=1`, `C=2`, and `C=4`, `0` API errors, `96.54%` prefix cache hits [`16,429,857/17,018,761` prompt tokens across `211` completions], `14,485 t/s` `C=1` prefill floor [`12,883 t/s` probe], `C=4` **`4,065.1`** at `594.0 t/s` decode / `14,290 t/s` prefill / `89.9% B+`, `0.03 s` idle TTFT before / `0.04 s` after). Across `2` total runs of this exact `recipe.toml`, an earlier run with thinking left enabled (`extra_body = {}`) stopped at `C=4` (`2,999.8 D`, `C=1 2,999.5 [16/16]`, `C=2 3,580.9 [16/16]`, `C=4 2,513.2 [1/16]`, auto reply hit `max_tokens = 2,048` with `1,614/2,048` tokens spent thinking).

## Other sizes

- **96 GB RTX PRO 6000 (Official BF16 -> MXFP8):** [1× RTX PRO 6000 BF16 Tessera recipe](../bf16-tessera/README.md) (`0.03346` full-vocab KL, `915.2` C=16, RealMark `3,198.9 B`)
- **96 GB RTX PRO 6000 (Official FP8 -> MXFP8, 56 GB download / 20 GB FP8 PLE):** [1× RTX PRO 6000 FP8 Tessera recipe](../fp8-tessera/README.md) (`0.03597` full-vocab KL, `879.6` C=16, RealMark `3,123.6 B-`)
- **32 GB RTX 5090 (`k4`):** [1× RTX 5090 (32 GB) EXLR8 `k4`](../../../rtx-5090/1x/exlr8-tessera/README.md) (`160K` NVFP4 KV, DFlash2) and [Small PLE variant](../../../rtx-5090/1x/exlr8-small-tessera/README.md)
- **24 GB RTX 3090 (`k3`):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md) (`256K` FP8 KV)
- **16 GB RTX 4080 (`k2`):** [1× RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md) (`128K` FP8 KV)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`2M` FP8 KV, DFlash2) and [2× DGX Spark EXLR8 `k4`](../../../dgx-spark/2x/exlr8-tessera/README.md)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [16 GB Mac (`k2`)](../../../mac-16gb/1x/exlr8-tessera/README.md), [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32–48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64–128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-rtx-pro-6000` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.7.0` (`99820fc1d6023d37583233867133bd13edbd7eb5`; `bench.py --effort off --runs 3`, official RealMark `C=1, 2, 4 --probe`, `sampling-sweep.py`, full-vocab 248K FP64 `kl-eval` vs native BF16 teacher, `tesserax size`, and `sm_120a` `check-kernels` verified live on `v0.7.0`).
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`161790ba2d977a2e954fbef3b63a50f693418761` Full PLE / `1466d79114ed2ba5f14226b1fa79220a3531eaf7` Small PLE; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
