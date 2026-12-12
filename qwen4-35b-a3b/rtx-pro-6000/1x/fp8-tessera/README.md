# Qwen4-35B-A3B FP8 on 1× RTX PRO 6000 Blackwell (Tessera · MXFP8 + DFlash2)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** from the official **`Qwen/Qwen4-35B-A3B-FP8`** checkpoint (`~56 GB` download and **`~20 GB` native FP8 PLE host RAM** — half the disk and host RAM of the `112 GB` BF16 checkpoint) with Blackwell load-time **MXFP8 repacking of dense linears, all 256 routed 3D MoE experts, and MXFP8 `lm_head`**, **DFlash2 speculative decoding** (`@ec4c13c2`), **4.0M pooled FP8 KV across 16 slots** (optional **`--profile kv65m`** for **6.5M pooled NVFP4 KV across 16 slots**), `max_batch_rows = 4096`, `spec:suffix_max = 128`, stateful prefix reuse, guided decoding, and model sampling defaults on **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** using official [Tessera `>=0.7.0`](https://github.com/kindlingai/tessera) (**zero env vars required**).

## Results

Measured `2026-12-11` on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `300 W` stock, `sm_120a`, Threadripper PRO 9955WX, 128 GB DDR5 host RAM, local NVMe) using official `bench.py --effort off --runs 3`, `kindlingai/realmark`, `sampling-sweep.py`, and full-vocab 248K FP64 `kl-eval` on official `tesserax v0.7.0` (`99820fc1d6023d37583233867133bd13edbd7eb5`):

- **Decode (`C=1`, warm native FP8 PLE page cache):** **`552.8 tok/s`** code (`[543.4, 566.7]`), **`285.2 tok/s`** prose (`[268.4, 305.8]`), **`644.4 tok/s`** structured (`[642.2, 648.1]`), **`624.6 tok/s`** counting (`[620.1, 628.1]`; `42.7–48.2 ms` TTFT).
- **Continuous-Batched Concurrency (`16` slots):** **`295.2` (`C=1`) / `491.1` (`C=2`) / `536.6` (`C=4`) / `707.3` (`C=8`) / `879.6` (`C=16`) tok/s** aggregate (`134.7 tok/s` per stream at `C=8`, `84.5 tok/s` per stream at `C=16`).
- **Cold & Cached Prefill (`max_batch_rows = 4096`):** **`8,176 tok/s`** at 8K (`0.038 s` cached), **`10,221 tok/s`** at 32K (`0.038 s` cached), **`11,036 tok/s`** at 128K (**`0.040 s`** cached; post-prefill decode `139.9 / 152.6 / 137.2 tok/s`).
- **RealMark RIPAL (`C=1, 2, 4 --probe`, server-default temperature, `enable_thinking: false`):** **`3,123.6` Grade `B-`** (**single completed run**, `48/48` tasks across all 3 lanes, `0` API errors, `96.35%` prefix cache [`15,347,226/15,928,761` prompt tokens across `200` completions], `11,477 t/s` `C=1` prefill floor [`10,321 t/s` probe]): `C=1` **`2,852.7`** (`200.9 t/s` decode, `6,929 t/s` prefill, `100K` ctx, `73.6% C`), `C=2` **`3,110.7`** (`262.9 t/s` agg, `8,133 t/s` prefill, `174K` ctx, **`86.5% B`**), `C=4` **`3,434.4`** (`326.4 t/s` agg, `9,758 t/s` prefill, `320K` ctx, **`84.7% B`**). *Full run disclosure (`2` runs of this exact `recipe.toml`):* 1 completed (`3,123.6 B-`, `48/48`) and 1 earlier run stopped at `C=4` (`3,132.6 B`, `C=1 2,881.2 [16/16]`, `C=2 3,177.8 [16/16]`, `C=4 3,357.4 [12/16]`, stopped after 2 auto `reverse_words` replies hit `max_tokens = 2,048` without thinking).
- **Full-vocab (248,320) FP64 KL vs native BF16 exact teacher (`tesserax kl-eval`, `32×1024`, 16 Wiki + 16 Code, F32 activations):** **`0.03597`** all-domain KL with default FP8 KV (`95%` CI `[0.02992, 0.04180]`; Wiki `0.05176`, Code `0.02017`; **`93.18%` top-1**, **`99.73%` top-5**, **`+0.39%` ΔPPL** — within `+0.00251` of BF16→MXFP8 `0.03346` at half the disk and host RAM!). Optional `--profile kv65m` (NVFP4 KV) measures **`0.04086`** (`92.60%` top-1, `+0.59%` ΔPPL).
- **Memory, Correctness & Compiler Audit:** `tesserax v0.7.0 size` reports **`92.37 GB` (`86.03 GiB`)** need (`34.65 GiB` weights, `48.75 GiB` KV, `2.63 GiB` scratch; `+8.94 GiB` headroom on an idle 96 GB card). **128K Needle PASS (`130,953` tok)**, **Count-200 PASS (`3/3` clean)**, **Stateful Prefix Cache PASS (`433/434`)**, **`0` suspect decode replies**, **`sampling-sweep.py`** `1.0000` composite winner (`100%` greedy `12/12`, `100%` JSON, `0%` loop, `0%` garbage), anonymous HF HTTP `200` verified, and offline `check-kernels --arch sm_120a` (`nvrtc 13.3 / ptxas 13.3`) `200/205` kernels `0/0 B` spills. *Bench disclosure:* `bench.py` reported `RESULT: FAIL (1 streams, 8 streams, 16 streams)` because 1 of 2 streams at `C=1`, 1 of 16 at `C=8`, and 1 of 32 at `C=16` (each truncated at `max_tokens = 512`) matched the `suspect characters` regex `[가-힣\uFFFD]` (Hangul or UTF-8 replacement character `U+FFFD`).

| Config | Code / Prose / Structured / Counting (tok/s, C=1) | Prefill 8K / 32K / 128K (tok/s) | C=1 / C=2 / C=4 / C=8 / C=16 agg (tok/s) | RealMark RIPAL | Full-vocab KL vs BF16 |
|---|---:|---:|---:|---:|---:|
| `fp8-mxfp8-dflash2-4m-fp8` (default, `v0.7.0`, `4.0M` FP8 KV, `16` slots) | **552.8** / **285.2** / **644.4** / **624.6** | **8,176** / **10,221** / **11,036** | **295.2** / **491.1** / **536.6** / **707.3** / **879.6** | **3,123.6 B-** | **0.03597** (`93.18%` top-1) |

## Quickstart

1. Install official **Tessera** (`tesserax >=0.7.0`):

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Fetch and start this recipe directly (downloads pinned official `Qwen/Qwen4-35B-A3B-FP8@96ea0a85` weights + `DFlash2` drafter `@ec4c13c2` automatically with zero Hugging Face token required):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-fp8-tessera-1x-rtx-pro-6000 && cd qwen4-35b-a3b-fp8-tessera-1x-rtx-pro-6000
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

To run with the optional **6.5M pooled NVFP4 KV** profile across 16 slots (`+62.5%` KV pool, `0.04086` full-vocab KL):

```bash
tesserax --recipe . --profile kv65m serve --host 0.0.0.0 --port 8100
```

## What you need

- **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** (`sm_120a`): `>= 86.03 GiB` free VRAM for default `4.0M` FP8 KV (`92.37 GB` sized need, `+8.94 GiB` headroom on an idle 96 GB card)
- **~32–64 GB** host RAM + local NVMe (the native `20 GB` FP8 PLE n-gram table is half the size of the `41 GB` BF16 PLE table, fitting comfortably in 32–64 GB RAM machines!)
- **~60 GB** free local NVMe for the official FP8 checkpoint (`56 GB`) + DFlash2 drafter (`~2.4 GB`)
- **Tessera** `>=0.7.0` (`99820fc1d6023d37583233867133bd13edbd7eb5` or later)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `--weight-dtype` | `mxfp8` | Mandatory Blackwell MXFP8 repacking of dense linears and all 256 routed 3D MoE experts (`34.65 GiB` VRAM while preserving native `20 GB` FP8 host PLE) |
| `--head-dtype` | `mxfp8` | Blackwell MXFP8 `lm_head` (`0.03597` full-vocab KL, `93.18%` top-1 vs BF16 exact teacher) |
| `extra.draft` | `DFlash2-exlr8-k4@ec4c13c2` | DFlash2 speculative drafter (`552.8` code / `644.4` struct / `879.6` C=16 tok/s) |
| `[lower] compute` | `bf16` | BF16 Blackwell Tensor Core compute with default F32 activations (do **not** pin `activations = "bf16"` on Qwen4) |
| `[lower] shape` | `spec:suffix_max = 128` | Zero-TV suffix speculative matching |
| `--kv-dtype` | `fp8` | FP8 KV cache for the 10 Qwen Sparse Attention layers (`48.75 GiB` for `4.0M` tokens; optional `nvfp4` `6.5M` via `--profile kv65m`) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `4194304` | `4.0M` pooled FP8 KV across 16 slots (`6,815,744` via `--profile kv65m`) |
| `--slots` | `16` | 16 concurrent continuous-batched slots |
| `--max-batch-rows` | `4096` | Prefill chunk size (`8,176 / 10,221 / 11,036 tok/s` at 8K/32K/128K; `11,477 t/s` RealMark `C=1` prefill floor) |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`96.35%` hit across RealMark; `0.040 s` cached 128K TTFT) |
| `--guided` | enabled | Native FSM guided decoding alongside DFlash2 |
| `--sampling-defaults` | `model` | Applies `T=0.7`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.05` from `[config."generation_config.json"]` |

> **Multi-turn & anti-spiral client tip:** Qwen4's upstream chat template defaults to `preserve_thinking=true` (retaining every prior turn's `<think>` block in context), and Tessera does not yet expose `preserve_thinking` or `presence_penalty` as recipe defaults. For long multi-turn sessions, pass `"chat_template_kwargs": {"preserve_thinking": false}` to avoid multi-turn `<think>` prompt bloat. For `presence_penalty`, upstream Qwen4 recommends `0.0` in thinking mode and `1.5` in non-thinking mode; if you hit endless repetition or overthinking spirals, raise `"presence_penalty"` (in `0–2`) per request, noting upstream's caveat that higher values can occasionally cause language mixing or a slight quality drop.

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× RTX PRO 6000 Blackwell (FP8→MXFP8 + DFlash2, tesserax v0.7.0)](docs/realmark.png)

Measured `2026-12-11` on the locked default recipe (`tesserax v0.7.0` `99820fc1`, official `Qwen/Qwen4-35B-A3B-FP8` `@96ea0a85` repacked to MXFP8 dense/3D-MoE/head, DFlash2 `@ec4c13c2`, `4.0M` FP8 KV, `16` slots, `max_batch_rows = 4096`, `spec:suffix_max = 128`, `reuse_prefix = true`, `300 W` stock RTX PRO 6000 Blackwell) with `kindlingai/realmark` (`--lanes 1 2 4 --probe`, server-default temperature, `enable_thinking: false`): **RIPAL `3,123.6` Grade `B-`** (**single completed run**, `48/48` tasks completed across `C=1`, `C=2`, and `C=4`, `0` API errors, `96.35%` prefix cache hits [`15,347,226/15,928,761` prompt tokens across `200` completions], `11,477 t/s` `C=1` prefill floor [`10,321 t/s` probe], `C=1 2,852.7 [73.6% C]`, `C=2 3,110.7 [86.5% B]`, `C=4 3,434.4 [84.7% B]`, `0.04 s` idle TTFT before / `0.05 s` after). Across `2` total runs of this exact `recipe.toml`, an earlier run stopped at `C=4` (`3,132.6 B`, `C=1 2,881.2 [16/16]`, `C=2 3,177.8 [16/16]`, `C=4 3,357.4 [12/16]`, stopped after 2 auto `reverse_words` replies hit `max_tokens = 2,048` without thinking).

## Other sizes

- Want maximum throughput (`690.3` code / `974.7` struct / `1,529.3` C=16 / RealMark `3,484.9 B+`) and `5.5M` FP8 KV on the same 96 GB GPU? See the [1× RTX PRO 6000 EXLR8 k4 recipe](../exlr8-tessera/README.md).
- Want the lowest KL (`0.03346`) from the full BF16 checkpoint (`112 GB` disk / `41 GB` BF16 PLE)? See the [1× RTX PRO 6000 BF16 Tessera recipe](../bf16-tessera/README.md).
- Running on a DGX Spark (128 GB unified memory)? See the [1× DGX Spark Tessera recipe](../../../dgx-spark/1x/bf16-tessera/README.md) or the [1× DGX Spark EXLR8 k4 recipe](../../../dgx-spark/1x/exlr8-tessera/README.md).
- Running on a 32 GB RTX 5090? See the [1× RTX 5090 EXLR8 k4 recipe](../../../rtx-5090/1x/exlr8-tessera/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-fp8-tessera-1x-rtx-pro-6000` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) **`>=0.7.0`** (`99820fc1d6023d37583233867133bd13edbd7eb5`)
- Weights: [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (`96ea0a8503cae69ab63ba4710bce595e50d2998e`)
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8).
