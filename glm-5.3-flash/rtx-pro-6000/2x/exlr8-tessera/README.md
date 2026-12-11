# GLM-5.3-Flash on 2× RTX PRO 6000 Blackwell (Tessera v0.7.0 · EXLR8 K4-K6SH)

![Recipe Card](docs/card.png)

Native two-GPU CUDA tensor-parallel (`TP=2` over direct GPU P2P) inference for **Z.ai GLM-5.3-Flash (320B-A18B MoE)** using the new **EXLR8 `k4-k6sh`** weights (`MXFP8` dense layers + `K6` shared experts + `4.00 bpw` routed experts, native `FP8_G128` LM head, `BF16` compute/activations/P2P wire) on **2× NVIDIA RTX PRO 6000 Blackwell (192 GB total VRAM, 300 W stock)** with **Tessera `v0.7.0+`**, **full `1M` (`1,048,576`) per-chat context**, **`1M` pooled FP8 KV fully resident** (`16` concurrent slots, zero weight streaming), landmark prefix caching, adaptive **DFlash2** with exact 0-TV `v0.7.0` suffix/Gumbel speculative decoding, and native **Vision (`glm53v`)** using [Tessera](https://github.com/kindlingai/tessera).

## Results

Measured 2026-12-11 on 2× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (`96 GB` each / `192 GB` total, `sm_120`, `300 W` stock TDP, direct GPU P2P) on official `kindlingai/tessera` **`v0.7.0` (`99820fc1`)** booted directly via `tesserax --recipe` with zero custom environment variables beyond GPU rank selection:

- **Full-Vocab KL vs. Native BF16 (`65,504` held-out positions vs `zai-org/GLM-5.3-Flash-BF16@f9fed3bb`):**
  - Default (`k4-k6sh`, `FP8` KV, `BF16` wire): **`0.05099`** overall / **`0.03671`** in-mix (`93.11%` top-1, `99.72%` top-5, `PPL 2.949` vs teacher `2.925`) — **`-12.4%` overall KL (`-17.9%` in-mix)** vs prior `k4` (`0.05824` / `0.04474`).
  - `--profile int4-kv` (`k4-k6sh`, `INT4` KV, `BF16` wire): **`0.05294`** overall / **`0.04026`** in-mix (`92.91%` top-1, `99.72%` top-5, `PPL 2.953`) — still `-9.1%` lower KL than prior `k4` FP8 KV.
  - `--profile bit349` (`bit349` 3.49 bpw new weights, `2M` `FP8` KV): **`0.07010`** overall / **`0.04834`** in-mix (`91.82%` top-1, `99.57%` top-5, `PPL 2.976`).
- **Decode (`C=1`, adaptive DFlash2 + `sm_120` `cuda_mxfp8_decode` tuning):** **`304.8 tok/s`** code (`95% CI 286.5–330.9`, `79 ms` TTFT) · **`156.8 tok/s`** prose (`80 ms` TTFT) · **`367.8 tok/s`** structured (`61 ms` TTFT) · **`367.6 tok/s`** counting (`60 ms` TTFT).
- **Exact 0-TV `v0.7.0` Suffix + Gumbel Speculative Decoding (`T=0.6`, mathematically identical target distribution):**
  - `file_edit C=1`: `253.4 → 311.5 tok/s` (**`+22.9%`**) · `file_edit C=4`: `468.5 → 586.8 tok/s` (**`+25.3%`**)
  - `cold_code C=4`: `244.1 → 353.9 tok/s` (**`+45.0%`**) · `cold_prose C=4`: `267.0 → 281.4 tok/s` (**`+5.4%`**)
- **Continuous-Batched Concurrency (mixed prompts):** **`207.2 tok/s`** (`C=1`) · **`296.1 tok/s`** (`C=2`) · **`333.8 tok/s`** (`C=3`) · **`362.9 tok/s`** (`C=4`) · **`473.4 tok/s`** (`C=8`) · **`629.2 tok/s`** (`C=16`, `0` failed).
- **Cold Prefill & Prefix Cache:** **`3,452 tok/s`** at 4K (`1.19 s` cold / **`0.06 s`** cached) · **`4,559 tok/s`** at 8K (`1.81 s` / **`0.10 s`**) · **`5,800 tok/s`** at 32K (`5.65 s` / **`0.06 s`**, **`+7.1%`** vs prior `k4`) · **`5,275 tok/s`** at 128K (`24.86 s` / **`0.07 s`**) · **`4,006 tok/s`** at 256K (`65.50 s` / **`0.09 s`** for `262,353` cached tokens).
- **RealMark `C=1, 2, 4`** (`reasoning_effort=low`, auto tool choice): **`2,845.9 B`** RIPAL score (`C=1` `2,523.6` **`84.8% B`** · `C=2` `2,886.2` **`84.6% B`** · `C=4` **`3,164.6`** at `305K` context / **`90.5% A-`**; `16/16` tasks completed per level, `C=1` prefill floor **`6,114 tok/s + 0.08 s`**, cached restore **`1,372,055 tok/s`**).
- **Long-Context, Vision & Agent Verification:**
  - **`1M` 6-Needle Recall (`1,002,249` tokens, 6 needles across 10%–90% depth):** **`6/6` PASS** (exact JSON recall, **`53.8 tok/s`** decode at 1M context, `763.8 tok/s` prefill, **`6.87 GiB`** minimum free VRAM across 86 samples / `1,314 s`).
  - **128K Needle & Stability:** 128K needle (`130,896` tok) **PASS**, smoke `14/14` **PASS**, count-to-200 `3/3` **PASS**, prefix cache `420/421` **PASS**, `0` suspect replies.
  - **Vision Parity (`glm53v` TP=2):** **`3/3` PASS** (OCR badge, color geometry, bar-chart reading).
  - **Core 6 Agent Harnesses (`60` zero-telemetry runs):** **`60/60` (`100%`) tasks completed** across `raw:all` (`18/18` PASS), `pi:all` (`18/18` PASS), `claude-code` (`6/6` PASS), `codex` (`6/6` completed), `opencode` (`6/6` completed), and `hermes` (`6/6` completed; note that Tessera TP+speculative decoding currently returns HTTP 400 on `response_format` or frequency/presence penalties, which `hermes` handles via fallback).
- **Memory & Headroom:** `88,892 / 89,968 MiB` post-boot (`8.16 / 7.11 GiB` free) → `93,076 / 94,152 MiB` post-SparkDash (`4.08 / 3.03 GiB` free) → `95,576 / 96,790 MiB` (`1.64 / 0.45 GiB` free) after running SparkDash + RealMark (`305K` ctx) + lazy-loaded Vision + Sampling Sweep + `60` harness runs on a single server boot (zero OOMs, zero weight streaming). For extra VRAM headroom or larger multi-session KV capacity, use `--profile bit349` (`2M` FP8 KV, `6.54 GiB` free post-SparkDash) or `--profile int4-kv` (`1.5M` INT4 KV, `4.14 GiB` free post-SparkDash).

![Performance and KL Overview](docs/performance-overview.png)

## Quickstart

1. Install **Tessera** (`v0.7.0+`, `99820fc1+`) and clone this recipe:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
git clone https://github.com/kindlingai/recipes
cd recipes/glm-5.3-flash/rtx-pro-6000/2x/exlr8-tessera
```

2. Launch rank 1 and rank 0 on your two RTX PRO 6000 GPUs (both ranks see `CUDA_VISIBLE_DEVICES=0,1` so direct GPU P2P activates automatically; `TESSERA_DEVICE` picks each rank's GPU):

```bash
# Terminal 1 (rank 1)
CUDA_VISIBLE_DEVICES=0,1 TESSERA_DEVICE=1 \
  tesserax --recipe . serve \
  --rank 1 --peers 127.0.0.1:29500,127.0.0.1:29501

# Terminal 2 (rank 0, serves the OpenAI/Anthropic-compatible API on port 8100)
CUDA_VISIBLE_DEVICES=0,1 TESSERA_DEVICE=0 \
  tesserax --recipe . serve \
  --host 0.0.0.0 --port 8100 \
  --rank 0 --peers 127.0.0.1:29500,127.0.0.1:29501
```

Optional profiles (pass `--profile <name>` to **both** ranks):

```bash
# 2M (2,097,152) pooled FP8 KV cache on 3.49 bpw new weights (6.54 GiB free post-SparkDash, C=4 393.5 tok/s)
tesserax --recipe . --profile bit349 serve ...

# 1.5M (1,572,864) pooled INT4 KV cache on k4-k6sh weights (0.05294 KL, 4.14 GiB free post-SparkDash)
tesserax --recipe . --profile int4-kv serve ...

# INT4_G32 DFlash2 drafter linears (lossless target verification, saves ~566 MiB total VRAM)
tesserax --recipe . --profile fast serve ...
```

3. Send a test chat completion to rank 0 (omitted sampling parameters inherit `temperature=0.6, top_p=0.95, top_k=20, min_p=0.1` via `sampling_defaults = "model"`):

```bash
curl -s http://127.0.0.1:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "glm-5.3-flash",
  "messages": [{"role": "user", "content": "Write a concise Python binary search."}],
  "max_tokens": 512
}'
```

## What you need

- **2× NVIDIA RTX PRO 6000 Blackwell (96 GB each / 192 GB total, `sm_120`, 300 W stock)** with GPU P2P enabled
- **~165 GB** free NVMe for `k4-k6sh` weights (`dense/` + `experts/` + `manifests/`) + DFlash2 (`~2 GB`)
- **Tessera** `>=0.7.0` (`kindlingai/tessera` `v0.7.0` `99820fc1+`)

## Settings

| `recipe.toml` key | Value | Purpose |
|---|---|---|
| `manifest` | `k4-k6sh` | New weights: MXFP8 dense + K6 shared + 4.00 bpw routed (`0.05099` overall / `0.03671` in-mix KL; `--profile bit349` selects `bit349`) |
| `head_dtype` | `fp8_g128` | Native FP8_G128 LM head (zero extra head quantization loss) |
| `dtype` / `[lower].compute` / `[lower.pins].activations` | `:operand=bf16` / `bf16` / `bf16` | BF16 compute operands and activations |
| `moe` / `sums` / `sum_wire` | `tp` / `p2p` / `bf16` | TP=2 over direct GPU P2P with lossless BF16 collective wire |
| `kv_dtype` | `fp8` | High-precision FP8 NoPE MLA KV (`--profile int4-kv` switches to `int4` for 1.5M pool) |
| `max_model_len` | `1048576` | Full native `1M` per-chat context (verified `6/6` at `1,002,249` tokens) |
| `kv_cache_tokens` | `1048576` | `1M` resident FP8 KV pool (`2,097,152` on `--profile bit349`; `1,572,864` on `--profile int4-kv`) |
| `slots` | `16` | Up to 16 concurrent continuous-batched requests (`629.2 tok/s` at `C=16`) |
| `spec_adaptive` | `true` | Adaptive `DFlash2` speculative decoding (`--profile fast` quantizes drafter to `int4_all`) |
| `reuse_prefix` | `true` | Landmark prefix caching (`0.06–0.10 s` cached TTFT up to 256K) |
| `default_reasoning_effort` | `low` | Responsive default reasoning effort; callers can override per request |
| `sampling_defaults` | `model` | Applies verified anti-loop defaults (`T=0.6`, `top_p=0.95`, `top_k=20`, `min_p=0.1`) |
| `[lower].shape` (TP=2 + `sm_120` MXFP8) | `ranks:own_rows=32`, `fast_group_index:pool_min_blocks=8`, `p2p_sum:{grid=64,collect_grid=64,threads=512}`, `cuda_mxfp8_decode:{narrow_max_n=768,narrow8_max_n=1536,evict=1}` | Tuned Blackwell TP=2 P2P, MoE routing, and `sm_120` MXFP8 decode shapes |
| `[lower].shape` (0-TV `v0.7.0` spec) | `spec:{suffix_max=64,suffix_min=4,suffix_bypass=6,gumbel_coupled=1,draft_temp_cap=400}` | Exact 0-TV suffix matching and coupled Gumbel speculative verification (`+22.9%` to `+45.0%` on `T=0.6` coding/edit workloads) |

## Profiles

| Profile | Manifest & KV Cache | Decode (Code / Prose) | C=4 / C=16 Aggregate | Cold Prefill (32K / 128K / 256K) | 2K Full-Vocab KL (Overall / In-mix) | Post-SparkDash Free VRAM |
|---|---|---|---|---|---|---|
| Default (`fp8` KV) | `k4-k6sh` · `1M` FP8 | **`304.8` / `156.8`** tok/s | `362.9` / **`629.2`** tok/s | **`5,800` / `5,275` / `4,006`** tok/s | **`0.05099` / `0.03671`** (`93.11%` top-1) | `3.03 GiB` |
| `--profile bit349` | `bit349` · **`2M` FP8** | `298.0` / **`159.0`** tok/s | **`393.5`** / **`629.0`** tok/s | **`5,768` / `5,407` / `4,000`** tok/s | `0.07010` / `0.04834` (`91.82%` top-1) | **`6.54 GiB`** |
| `--profile int4-kv` | `k4-k6sh` · `1.5M` INT4 | `293.8` / `157.0` tok/s | `363.4` / `612.4` tok/s | `5,664` / `5,294` / `3,972` tok/s | **`0.05294` / `0.04026`** (`92.91%` top-1) | `4.14 GiB` |
| `--profile fast` | `k4-k6sh` · `1M` FP8 + INT4 DFlash2 | `288.3` / `155.1` tok/s | — | — | Lossless target (`0.05099`, `-566 MiB` VRAM) | `~3.3 GiB` |

## Other sizes

- Running on a single RTX PRO 6000 (96 GB)? See the [1× RTX PRO 6000](../1x/exlr8-tessera/README.md) recipe.
- Running on NVIDIA DGX Spark (GB10)? See the [1× DGX Spark](../../../dgx-spark/1x/exlr8-tessera/README.md) or [2× DGX Spark](../../../dgx-spark/2x/exlr8-gr8/README.md) recipes.

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `glm-5.3-flash-exlr8-tessera-2x-rtx-pro-6000` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) **`v0.7.0`** (`99820fc1` / `>=0.7.0`)
- Weights: [kindlingai/glm-5.3-flash-exlr8-mxfp8d-k6sh](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-mxfp8d-k6sh) (`d1eff3a8d2b9a819f162c3b2826892c76594b26a`)
- Drafter: [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (`6cc6c481eee930a5139619ed919f78726371adbc`)

## License

Recipe files are Apache-2.0. GLM-5.3-Flash weights are licensed under MIT.
