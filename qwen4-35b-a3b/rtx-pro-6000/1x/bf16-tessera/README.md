# Qwen4-35B-A3B on 1× RTX PRO 6000 Blackwell (Tessera · MXFP8 + DFlash2)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** — 35B-A3B MoE backbone (256 experts, 8 routed + 1 shared), 20B sharded PLE n-gram embedding table (mmap-backed in host RAM / NVMe), native BF16 vision tower (3D M-RoPE), and native 1,048,576-token hybrid Gated DeltaNet + Qwen Sparse Attention context — on **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** from official BF16 weights with load-time **MXFP8 repacking of dense linears, all 256 routed 3D MoE experts, and MXFP8 `lm_head`**, **DFlash2 speculative decoding** (`@ec4c13c2`), **4.0M pooled FP8 KV across 16 slots** (optional **`--profile kv65m`** for **6.5M pooled NVFP4 KV across 16 slots**), `max_batch_rows = 4096`, `spec:suffix_max = 128`, stateful prefix reuse, guided decoding, and phase-aware sampling defaults in `recipe.toml` using official [Tessera `>=0.7.0`](https://github.com/kindlingai/tessera) (**zero env vars required**).

## Results

Measured `2026-12-11` on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `300 W` stock, `sm_120a`, Threadripper PRO 9955WX, 128 GB DDR5 host RAM, local NVMe) using official `bench.py --effort off --runs 3` and `kindlingai/realmark` on official `tesserax v0.7.0` (`99820fc1d6023d37583233867133bd13edbd7eb5`):

### Default (`DFlash2` · `MXFP8` Head · `4.0M` FP8 KV · `16` slots · `v0.7.0`)
- **Decode (`C=1`, warm PLE page cache):** **`511.2 tok/s`** code (`[484.8, 557.8]`), **`279.5 tok/s`** prose (`[259.4, 303.5]`, `+7.0%` vs `v0.6.7`), **`632.7 tok/s`** structured (`[628.7, 635.2]`), **`613.3 tok/s`** counting (`[611.5, 614.2]`; `42.8–44.1 ms` TTFT).
- **Continuous-Batched Concurrency (`16` slots):** **`367.6` (`C=1`) / `474.7` (`C=2`) / `534.6` (`C=4`) / `706.5` (`C=8`) / `915.2` (`C=16`, `+29.8%` vs `v0.6.7`) tok/s** aggregate.
- **Cold & Cached Prefill (`max_batch_rows = 4096`):** **`8,275 tok/s`** at 8K (**`+30.9%`** vs `v0.6.7`, `0.037 s` cached), **`10,530 tok/s`** at 32K (**`+17.4%`**, `0.037 s` cached), **`11,061 tok/s`** at 128K (**`+14.3%`**, **`0.040 s`** cached; post-prefill decode `136.0 / 132.8 / 101.5 tok/s`).
- **RealMark RIPAL (`C=1, 2, 4 --probe`, server-default temperature, `enable_thinking: false`):** **`3,198.9` Grade `B`** (**single run**, `48/48` tasks completed, `0` stopped runs, `0` API errors, `96.25%` prefix cache [`14,832,261/15,410,806` prompt tokens across `194` completions], `11,416 t/s` `C=1` prefill floor [`10,264 t/s` probe]): `C=1` **`2,898.0`** (`199.6 t/s` decode, `6,774 t/s` prefill, `101K` ctx, **`87% B+`**), `C=2` **`3,241.3`** (`283.9 t/s` agg, `8,668 t/s` prefill, `174K` ctx, `79.4% C+`), `C=4` **`3,484.8`** (`357.7 t/s` agg, `8,948 t/s` prefill, `321K` ctx, **`86.4% B`**).
- **Full-vocab (248,320) FP64 KL vs native BF16 exact teacher (`tesserax kl-eval`, `32×1024`, 16 Wiki + 16 Code, F32 activations, FP8 KV):** **`0.03346`** all-domain KL (`95%` CI `[0.02780, 0.03883]`; Wiki `0.04759`, Code `0.01933`), **`93.22%` top-1**, **`99.78%` top-5**, **`+0.29%` ΔPPL** (`ΔCE +0.00293`) — lowest KL of all three PRO 6000 recipes.
- **Memory & Correctness:** `tesserax v0.7.0 size` reports **`92.37 GB` (`86.03 GiB`)** need (`34.65 GiB` weights, `48.75 GiB` KV, `2.63 GiB` scratch, `+8.94 GiB` headroom on an idle 96 GB card). **128K Needle PASS (`131,127` tok)**, **Count-200 PASS (`3/3` clean)**, **Stateful Prefix Cache PASS (`448/449`)**, **`0` suspect decode replies**, and **`sampling-sweep.py`** `1.0000` composite winner (`100%` JSON, `0%` loop, `0%` garbage). *Bench disclosure:* `bench.py` reported `RESULT: FAIL (8 streams)` because `1` of `16` streams at `C=8` (truncated at `max_tokens = 512`) matched the `suspect characters` regex `[가-힣\uFFFD]` (Hangul or UTF-8 replacement character `U+FFFD`).

### Optional High-Capacity NVFP4 KV (`--profile kv65m` · `6.5M` NVFP4 KV · `16` slots)
- `+62.5%` pooled KV capacity (`6,815,744` tokens) across 16 slots; verified on `v0.6.7` at `536.8` code / `263.5` prose / `704.9` structured tok/s, `892.0 tok/s` `C=16`, `10,006 tok/s` 128K prefill, and RealMark `3,105.3 Grade B-` (`48/48` tasks).

| Config | Code / Prose / Structured / Counting (tok/s, C=1) | Prefill 8K / 32K / 128K (tok/s) | C=1 / C=2 / C=4 / C=8 / C=16 agg (tok/s) | RealMark RIPAL | Full-vocab KL vs BF16 |
|---|---:|---:|---:|---:|---:|
| `mxfp8-dflash2-4m-fp8` (default, `v0.7.0`, `4.0M` FP8 KV, `16` slots) | 511.2 / **279.5** / 632.7 / 613.3 | **8,275** / **10,530** / **11,061** | **367.6** / 474.7 / 534.6 / 706.5 / **915.2** | **3,198.9 B** | **0.03346** (`93.22%` top-1) |
| `mxfp8-dflash2-65m-nvfp4` (`--profile kv65m`, `v0.6.7`, `6.5M` NVFP4 KV, `16` slots) | **536.8** / 263.5 / **704.9** / **656.5** | 7,496 / 9,639 / 10,006 | 352.3 / **538.9** / **577.1** / **714.1** / 892.0 | 3,105.3 B- | — |
| `mxfp8-4m-fp8` (non-spec reference, `v0.6.4`, `4M` FP8 KV, `8` slots) | 218.0 / 214.5 / 217.2 / 215.6 | 5,234 / 8,015 / 8,843 | 214.0 / 313.2 / 458.4 / 637.1 / n/a | — | — |

## Quickstart

1. Install official **Tessera** (`tesserax >=0.7.0`):

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Fetch and start this recipe directly (downloads pinned official `Qwen/Qwen4-35B-A3B@c06f0c19` BF16 weights + `DFlash2` drafter `@ec4c13c2` automatically with zero Hugging Face token required):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-bf16-tessera-1x-rtx-pro-6000 && cd qwen4-35b-a3b-bf16-tessera-1x-rtx-pro-6000
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

Or point `--model` at an existing local BF16 checkout:

```bash
tesserax --recipe . --model ./Qwen4-35B-A3B serve --host 0.0.0.0 --port 8100
```

To run with the optional **6.5M pooled NVFP4 KV** profile across 16 slots (`+62.5%` KV pool):

```bash
tesserax --recipe . --profile kv65m serve --host 0.0.0.0 --port 8100
```

## What you need

- **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** (`sm_120a`): `>= 86.03 GiB` free VRAM for default `4.0M` FP8 KV (`92.37 GB` sized need, `+8.94 GiB` headroom on an idle 96 GB card)
- **~64–128 GB** host RAM + local NVMe (the 38.2 GiB sharded PLE n-gram table is mmap-backed from disk into host page cache; warm host RAM eliminates NVMe page-fault variance during decode)
- **~118 GB** free local NVMe for the official BF16 checkpoint (`105.84 GiB`) + DFlash2 drafter (`~2.4 GB`)
- **Tessera** `>=0.7.0` (`99820fc1d6023d37583233867133bd13edbd7eb5` or later)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears and all 256 routed 3D MoE experts (`34.65 GiB` VRAM; `0.03346` full-vocab KL vs BF16 exact teacher) |
| `--head-dtype` | `mxfp8` | Full-precision Blackwell MXFP8 `lm_head` (`93.22%` top-1 agreement vs BF16 teacher) |
| `extra.draft` | `DFlash2-exlr8-k4@ec4c13c2` | DFlash2 speculative drafter (`915.2 tok/s` `C=16`, `3,198.9 B` RealMark) |
| `[lower] compute` | `bf16` | BF16 Blackwell Tensor Core compute with default F32 activations (do **not** pin `activations = "bf16"` on Qwen4) |
| `[lower] shape` | `spec:suffix_max = 128` | Zero-TV suffix speculative matching (`v0.7.0` ships built-in `sm_120` defaults, dropping all 12 legacy v0.6.7 overrides) |
| `--kv-dtype` | `fp8` | FP8 KV cache for the 10 Qwen Sparse Attention layers (`48.75 GiB` for `4.0M` tokens; optional `nvfp4` `6.5M` via `--profile kv65m`) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `4194304` | `4.0M` pooled FP8 KV across 16 slots (`6,815,744` via `--profile kv65m`) |
| `--slots` | `16` | 16 concurrent continuous-batched slots |
| `--max-batch-rows` | `4096` | Prefill chunk size lifting 8K/32K/128K cold prefill by `+14.3%` to `+30.9%` over `v0.6.7` |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`96.25%` hit across RealMark; `0.040 s` cached 128K TTFT) |
| `--guided` | enabled | Native FSM guided decoding alongside DFlash2 |
| `--sampling-defaults` | `model` | Applies `T=0.7`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.05` from `[config."generation_config.json"]` when requests omit sampling params |

> **Multi-turn & anti-spiral client tip:** Qwen4's upstream chat template defaults to `preserve_thinking=true` (retaining every prior turn's `<think>` block in context), and Tessera does not yet expose `preserve_thinking` or `presence_penalty` as recipe defaults. For long multi-turn sessions, pass `"chat_template_kwargs": {"preserve_thinking": false}` to avoid multi-turn `<think>` prompt bloat. For `presence_penalty`, upstream Qwen4 recommends `0.0` in thinking mode and `1.5` in non-thinking mode; if you hit endless repetition or overthinking spirals, raise `"presence_penalty"` (in `0–2`) per request, noting upstream's caveat that higher values can occasionally cause language mixing or a slight quality drop.

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× RTX PRO 6000 Blackwell (BF16→MXFP8 + DFlash2, tesserax v0.7.0)](docs/realmark.png)

Measured `2026-12-11` on the locked default recipe (`tesserax v0.7.0` `99820fc1`, official `Qwen/Qwen4-35B-A3B` `@c06f0c19` repacked to MXFP8 dense/3D-MoE/head, DFlash2 `@ec4c13c2`, `4.0M` FP8 KV, `16` slots, `max_batch_rows = 4096`, `spec:suffix_max = 128`, `reuse_prefix = true`, `300 W` stock RTX PRO 6000 Blackwell) with `kindlingai/realmark` (`--lanes 1 2 4 --probe`, server-default temperature, `enable_thinking: false`): **RIPAL `3,198.9` Grade `B`** (**single run**, `48/48` tasks completed across `C=1`, `C=2`, and `C=4`, `0` stopped runs, `0` API errors, `96.25%` prefix cache hits [`14,832,261/15,410,806` prompt tokens across `194` completions], `11,416 t/s` `C=1` prefill floor [`10,264 t/s` probe], `C=1 2,898.0 [87% B+]`, `C=2 3,241.3 [79.4% C+]`, `C=4 3,484.8 [86.4% B]`, `0.04 s` idle TTFT before / `0.05 s` after).

## Other sizes

- Want higher decode throughput (`690.3` code / `974.7` struct / `1,529.3` C=16 / RealMark `3,484.9 B+`) and `5.5M` FP8 KV on the same 96 GB GPU? See the [1× RTX PRO 6000 EXLR8 k4 recipe](../exlr8-tessera/README.md).
- Want half the download (`56 GB` vs `112 GB`) and half the host RAM PLE (`20 GB` native FP8 PLE vs `41 GB` BF16 PLE) with nearly identical KL (`0.03597`)? See the [1× RTX PRO 6000 FP8 Tessera recipe](../fp8-tessera/README.md).
- Running on a DGX Spark (128 GB unified memory)? See the [1× DGX Spark Tessera recipe](../../../dgx-spark/1x/bf16-tessera/README.md) or the [1× DGX Spark EXLR8 k4 recipe](../../../dgx-spark/1x/exlr8-tessera/README.md).
- Running on a 32 GB RTX 5090? See the [1× RTX 5090 EXLR8 k4 recipe](../../../rtx-5090/1x/exlr8-tessera/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) **`>=0.7.0`** (`99820fc1d6023d37583233867133bd13edbd7eb5`)
- Weights: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`)
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
