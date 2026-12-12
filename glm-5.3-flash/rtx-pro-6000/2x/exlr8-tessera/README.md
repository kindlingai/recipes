# GLM-5.3-Flash on 2× RTX PRO 6000 Blackwell (Tessera v0.7.1 · EXLR8 bit349)

![Recipe Card](docs/card.png)

Native two-GPU CUDA tensor-parallel (`TP=2` over direct GPU P2P) inference for **Z.ai GLM-5.3-Flash (320B-A18B MoE)** using the unified **EXLR8 `bit349`** new weights (`MXFP8` dense layers + `K6` shared experts + `3.49 bpw` routed experts, native `FP8_G128` LM head, `BF16` compute/activations/P2P wire) from [`kindlingai/glm-5.3-flash-exlr8-k2-k3-k4`](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4) on **2× NVIDIA RTX PRO 6000 Blackwell (192 GB total VRAM, 300 W stock)** with **Tessera `v0.7.1+`**, **full `1M` (`1,048,576`) per-chat context**, **`2M` (`2,097,152`) pooled FP8 KV fully resident** (`16` concurrent slots, zero weight streaming), landmark prefix caching, Blackwell `sm_120` MoE/DSA/MLA prefill and decode/verify tuning, adaptive **DFlash2** with exact 0-TV suffix/Gumbel speculative decoding, and native **Vision (`glm53v`)** using [Tessera](https://github.com/kindlingai/tessera).

## Results

Measured 2026-12-12 on 2× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (`96 GB` each / `192 GB` total, `sm_120`, `300 W` stock TDP, direct GPU P2P) on official `kindlingai/tessera` **`v0.7.1` (`8bb206272`)** with zero custom environment variables beyond GPU rank selection:

### Side-by-Side vs. Published Baselines (same 2× RTX PRO 6000 300 W, same `bench.py --effort low`)

| Workload | Original `k4` (PR #114) | Legacy `k4-k6sh` (PR #130, `v0.7.0`) | **Unified `bit349` (`v0.7.1`, `2M` FP8 KV)** | vs. Original `k4` |
|---|---:|---:|---:|---:|
| **Pooled KV Cache** | `1M` FP8 | `1M` FP8 | **`2M` FP8** (`3M` INT4 via `--profile int4-kv`) | **`2.0×`** |
| **Decode — Code (`C=1`)** | `301.0 tok/s` | `317.6 tok/s` | **`308.5 tok/s`** (`289.3–339.7`) | **`+2.5%`** |
| **Decode — Prose (`C=1`)** | `158.3 tok/s` | `161.3 tok/s` | **`153.6 tok/s`** (`150.3–157.2`) | `-3.0%` |
| **Decode — Structured (`C=1`)** | `365.3 tok/s` | `388.5 tok/s` | **`387.5 tok/s`** (`362.4–410.6`) | **`+6.1%`** |
| **Decode — Counting (`C=1`)** | `377.4 tok/s` | `395.3 tok/s` | **`404.6 tok/s`** (`395.5–411.3`) | **`+7.2%`** |
| **Concurrency — `C=1` / `C=2`** | `204.9` / `287.4 tok/s` | `199.5` / `312.3 tok/s` | **`209.7`** / **`220.0 tok/s`** | **`+2.3%`** / `-23.5%` |
| **Concurrency — `C=3` / `C=4`** | `341.4` / `362.0 tok/s` | `351.5` / `405.1 tok/s` | **`323.5`** / **`354.9 tok/s`** | `-5.2%` / `-2.0%` |
| **Concurrency — `C=8` / `C=16`** | `469.8` / `623.0 tok/s` | `535.9` / `694.3 tok/s` | **`483.9`** / **`680.8 tok/s`** | **`+3.0%`** / **`+9.3%`** |
| **Cold Prefill — `4K` / `8K`** | `3,552` / `5,270 tok/s` | `7,297` / `7,405 tok/s` | **`6,853`** / **`7,032 tok/s`** | **`+92.9%`** / **`+33.4%`** |
| **Cold Prefill — `32K` / `128K`** | `5,417` / `5,284 tok/s` | `6,440` / `6,510 tok/s` | **`7,192`** / **`6,172 tok/s`** | **`+32.8%`** / **`+16.8%`** |
| **Cold Prefill — `256K`** | `3,937 tok/s` | `6,125 tok/s` | **`6,152 tok/s`** (`42.62 s` cold / `0.14 s` cached) | **`+56.3%`** |
| **RealMark (`C=1, 2, 4`)** | `2,862.3 B` | `2,896.3 B` | **`2,746.6 B-`** (`C=4 3,010.3 / 86.1% B`) | `-115.7 pts` |
| **2K Full-Vocab KL (Overall / In-mix)**† | `0.05824` / `0.04474` | `0.05537` / `0.04014` | **`0.07661`** / **`0.05318`** (`91.67%` top-1) | `3.49 vs 4.00 bpw` |
| **Min Free VRAM (post-SparkDash)** | `3.22 GiB` | `2.24 GiB` | **`5.39 GiB`** (`2.73 GiB` post-1M-needle) | **`+2.17 GiB`** |

† Measured with all 41 shipped `[lower].shape` flags (`--chunk 256`, `65,504` positions vs native BF16 on `kl-eval` `v0.7.1`). At `--chunk 512` (where both `0`-shape and `41`-shape run `sm_120` MoE prefill, matching real `>=288`-token serving prefill), `41 shapes` scores **`0.07543`** overall (`0.05477` in-mix, `PPL 2.957`) vs **`0.07281`** for `0 shapes` (`0.04962` in-mix, `PPL 2.969`); at `0`-shape `--chunk 256`, `bit349` scores **`0.07060`** overall / **`0.04860`** in-mix (`91.79%` top-1).

### Full Verification Highlights

- **Single Canonical Weights Repo (`kindlingai/glm-5.3-flash-exlr8-k2-k3-k4@8e1c3b7d`):** Consolidates the 2× RTX PRO 6000 recipe onto the unified multi-size EXLR8 repository (`bit349`, `144.07 GB` weights on disk vs `~167 GB` for legacy `k4-k6sh`), unlocking **`2M` (`2,097,152`) pooled FP8 KV** by default with **`5.39 GiB` min free VRAM** post-SparkDash (`2.73 GiB` min free even after a `1,002,249`-token 6-needle pass on the same server boot).
- **Full-Vocab KL vs. Native BF16 (`65,504` held-out positions vs `zai-org/GLM-5.3-Flash-BF16@f9fed3bb`, exact 41 shipped shapes):**
  - Default (`bit349`, `2M` `FP8` KV, `BF16` wire): **`0.07661`** overall / **`0.05318`** in-mix (`91.67%` top-1, `99.52%` top-5, `PPL 2.963` vs teacher `2.925`; `--chunk 512`: `0.07543` vs `0.07281` `0`-shape; `0`-shape `--chunk 256`: `0.07060` / `0.04860`).
  - `--profile int4-kv` (`bit349`, `3M` `INT4` KV, `BF16` wire): **`0.07868`** overall / **`0.05526`** in-mix (`91.31%` top-1, `99.49%` top-5, `PPL 2.967`; only `+0.00207` KL above FP8 KV).
- **Decode (`C=1`, adaptive DFlash2 + `sm_120` decode/verify tuning):** **`308.5 tok/s`** code (`95% CI 289.3–339.7`, `84 ms` TTFT) · **`153.6 tok/s`** prose (`76 ms` TTFT) · **`387.5 tok/s`** structured (`59 ms` TTFT) · **`404.6 tok/s`** counting (`58 ms` TTFT).
- **Exact 0-TV Suffix + Gumbel Speculative Decoding (cross-boot ACTIVE vs OFF on `bit349` `v0.7.1`, 9-case sweep, mathematically identical target distribution):**
  - Gains (6/9): `file_edit C=1 T=0.0` `238.2 → 370.3 tok/s` (**`+55.5%`**) · `file_edit C=1 T=0.6` `163.9 → 222.1 tok/s` (**`+35.5%`**) · `file_edit C=4 T=0.6` `337.8 → 397.8 tok/s` (**`+17.8%`**) · `cold_code C=4 T=0.6` `255.8 → 271.6 tok/s` (**`+6.2%`**) · `cold_code C=8 T=0.6` `381.3 → 401.7 tok/s` (**`+5.4%`**) · `cold_prose C=1 T=0.6` `145.9 → 161.6 tok/s` (**`+10.8%`**)
  - Regressions (3/9): `cold_code C=1 T=0.0` `241.0 → 224.8 tok/s` (`-6.7%`) · `cold_prose C=4 T=0.6` `263.4 → 236.8 tok/s` (`-10.1%`) · `cold_prose C=1 T=0.8` `158.4 → 146.6 tok/s` (`-7.4%`)
- **Continuous-Batched Concurrency (mixed prompts):** **`209.7 tok/s`** (`C=1`) · **`220.0 tok/s`** (`C=2`) · **`323.5 tok/s`** (`C=3`) · **`354.9 tok/s`** (`C=4`) · **`483.9 tok/s`** (`C=8`) · **`680.8 tok/s`** (`C=16`, `0` failed).
- **Cold Prefill & Prefix Cache:** **`6,853 tok/s`** at 4K (`0.60 s` cold / **`0.06 s`** cached) · **`7,032 tok/s`** at 8K (`1.16 s` / **`0.06 s`**) · **`7,192 tok/s`** at 32K (`4.55 s` / **`0.06 s`**) · **`6,172 tok/s`** at 128K (`21.25 s` / **`0.06 s`**) · **`6,152 tok/s`** at 256K (`42.62 s` / **`0.14 s`** for `262,162` cached tokens).
- **RealMark `C=1, 2, 4`** (`reasoning_effort=low`, auto tool choice): **`2,746.6 B-`** RIPAL score (`C=1` `2,475.6` `77.3% C+` · `C=2` `2,780.3` `79.1% C+` · `C=4` **`3,010.3`** at `305K` context / **`86.1% B`**; `16/16` tasks completed per level, `C=1` prefill floor `5,709 tok/s + 0.09 s`, probe fresh `6,325 tok/s`).
- **Single-Boot Long-Context, Vision & Offline Kernel Verification:**
  - **128K Needle & Stability:** 128K needle (`131,274` tok) **PASS**, smoke `14/14` **PASS**, count-to-200 `3/3` **PASS**, prefix cache `423/424` **PASS**, `0` suspect replies.
  - **`1M` 6-Needle Recall (same boot):** **`6/6` PASS** at `1,002,249` tokens (`3,607.9 tok/s` prefill, `277.79 s` TTFT, `281.07 s` total wall).
  - **Vision Parity (`glm53v` TP=2):** **`3/3` PASS** (OCR badge `4.64 s`, color geometry `0.85 s`, bar-chart reading `0.45 s`).
  - **Offline Kernel Check:** `tesserax check-kernels --arch sm_120a --no-ptxas` passed **`223/223`** kernels under NVRTC `13.0` (`0` failures).
- **Memory & Headroom (single boot across SparkDash + RealMark + Vision + 0-TV + 1M 6-needle):** `86,496 / 87,574 MiB` post-boot (`10.50 / 9.45 GiB` free) → `90,658 / 91,736 MiB` post-SparkDash (`6.44 / 5.39 GiB` free) → `93,242 / 94,458 MiB` post-all (`3.92 / 2.73 GiB` free, `0` OOMs, zero weight streaming).

![Performance and KL Overview](docs/performance-overview.png)

## Quickstart

1. Install **Tessera** (`v0.7.1+`, `8bb206272+`) and clone this recipe:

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
# 3M (3,145,728) pooled INT4 KV cache on bit349 weights (0.07868 KL, 7.21 GiB min free post-SparkDash, 317.3 code / 164.1 prose)
tesserax --recipe . --profile int4-kv serve ...

# INT4_G32 DFlash2 drafter linears (lossless target verification, saves 566 MiB total VRAM, 310.2 code / 163.7 prose)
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
- **~145 GB** free NVMe for `bit349` weights (`dense/` + `dense/mxfp8/` + `experts/` + `manifests/`) + DFlash2 (`~2 GB`)
- **Tessera** `>=0.7.1` (`kindlingai/tessera` `v0.7.1` `8bb206272+`, required for unified `dense/<OPTION>/` weight loading)

## Settings

| `recipe.toml` key | Value | Purpose |
|---|---|---|
| `manifest` | `bit349` | Unified new weights: MXFP8 dense + K6 shared + 3.49 bpw routed (`144.07 GB`, `0.07661` overall / `0.05318` in-mix KL with 41 shapes) |
| `head_dtype` | `fp8_g128` | Native FP8_G128 LM head (zero extra head quantization loss) |
| `dtype` / `[lower].compute` / `[lower.pins].activations` | `:operand=bf16` / `bf16` / `bf16` | BF16 compute operands and activations |
| `moe` / `sums` / `sum_wire` | `tp` / `p2p` / `bf16` | TP=2 over direct GPU P2P with lossless BF16 collective wire |
| `kv_dtype` | `fp8` | High-precision FP8 NoPE MLA KV (`--profile int4-kv` switches to `int4` for 3M pool) |
| `max_model_len` | `1048576` | Full native `1M` per-chat context |
| `kv_cache_tokens` | `2097152` | `2M` resident FP8 KV pool (`3,145,728` on `--profile int4-kv`) |
| `slots` | `16` | Up to 16 concurrent continuous-batched requests (`680.8 tok/s` at `C=16`) |
| `spec_adaptive` | `true` | Adaptive `DFlash2` speculative decoding (`--profile fast` quantizes drafter to `int4_all`) |
| `reuse_prefix` | `true` | Landmark prefix caching (`0.06 s` cached TTFT to 128K, `0.14 s` at 256K) |
| `default_reasoning_effort` | `low` | Responsive default reasoning effort; callers can override per request |
| `sampling_defaults` | `model` | Applies verified anti-loop defaults (`T=0.6`, `top_p=0.95`, `top_k=20`, `min_p=0.1`) |
| `[lower].shape` (TP=2 + batch + decode/verify) | `ranks:own_rows=64`, `batch:{rows=4096,tail_fold=0}`, `p2p_sum:{grid=64,collect_grid=64,threads=512}`, `cuda_mxfp8_decode:*`, `picked_trellis_decode:*`, `cuda_mxfp8_verify:*` | Tuned Blackwell `sm_120` 4K prefill chunking, TP=2 P2P, and speculative decode/verify occupancy |
| `[lower].shape` (`sm_120` MoE/DSA/MLA prefill) | `picked_trellis:pre_bm=64`, `picked_trellis_moe_prefill:{min_rows_per_expert=2,fused_cast=1,down_swizzle=4,down_pipe_w=1,down_btab_l1=1}`, `cuda_mm_mxfp8_prefill:{min_groups_128=192,target_sk_groups=376}`, plus `rows=128..65536` scoped `fast_group_index:{score_batch=512,tile_groups=256}`, `fast_mla_attend:{kv_l1=1,fp8_q=1,fp8_db_max_rows=1048576}`, and `mx8_f16=1` | Unlocks `6.9–7.2K tok/s` short/medium prefill and `6.2K tok/s` 128K–256K prefill (`+16.8%` to `+92.9%` vs original `k4`) with zero decode overhead |
| `[lower].shape` (0-TV spec) | `spec:{suffix_max=64,suffix_min=4,suffix_bypass=6,gumbel_coupled=1,draft_temp_cap=400}` | Exact 0-TV suffix matching and coupled Gumbel speculative verification (`+17.8%` to `+55.5%` on file-edit coding workloads) |

## Profiles

| Profile | Manifest & KV Cache | Decode (Code / Prose) | C=4 / C=8 / C=16 Aggregate | Cold Prefill (8K / 32K / 128K / 256K) | 2K Full-Vocab KL (41 shapes, Overall / In-mix) | Post-SparkDash Free VRAM |
|---|---|---|---|---|---|---|
| Default (`fp8` KV) | `bit349` · **`2M` FP8** | `308.5` / `153.6` tok/s | **`354.9`** / `483.9` / **`680.8`** tok/s | `7,032` / **`7,192`** / `6,172` / `6,152` tok/s | **`0.07661` / `0.05318`** (`91.67%` top-1) | `5.39 GiB` (`2.73` post-1M) |
| `--profile int4-kv` | `bit349` · **`3M` INT4** | **`317.3` / `164.1`** tok/s | `330.8` / `490.2` / `635.5` tok/s | **`7,121`** / `7,122` / **`6,223`** / **`6,216`** tok/s | `0.07868` / `0.05526` (`91.31%` top-1) | **`7.21 GiB`** |
| `--profile fast` | `bit349` · `2M` FP8 + INT4 DFlash2 | `310.2` / `163.7` tok/s | `313.1` / **`505.3`** / `648.8` tok/s | — | Lossless target (`0.07661`, `-566 MiB` VRAM) | `6.83 GiB` |

## Known limitations

- **Speculative decoding over ranks (`TP=2` + `DFlash2`):** `tesserax` returns HTTP `400` (`"speculative decoding over ranks does not support formats or penalties"`) when a request sets `response_format` or `presence_penalty` / `frequency_penalty` / `repetition_penalty`. Clients that require grammar-constrained `response_format` or penalties should omit those fields or run without speculative drafting (`DFlash2`).
- **PCIe topology:** Measurements were taken across two RTX PRO 6000 cards over direct GPU P2P (`gpu0,gpu2`); pairing two GPUs on the same PCIe root switch yields slightly lower P2P collective latency at `C=2–4`.

## Other sizes

- Running on a single RTX PRO 6000 (96 GB)? See the [1× RTX PRO 6000](../1x/exlr8-tessera/README.md) recipe.
- Running on NVIDIA DGX Spark (GB10)? See the [1× DGX Spark](../../../dgx-spark/1x/exlr8-tessera/README.md) or [2× DGX Spark](../../../dgx-spark/2x/exlr8-gr8/README.md) recipes.

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `glm-5.3-flash-exlr8-tessera-2x-rtx-pro-6000` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) **`v0.7.1`** (`8bb206272` / `>=0.7.1`)
- Weights: [kindlingai/glm-5.3-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4) (`8e1c3b7d817f294734cdd9cc013f5a8b118f27b7`, `manifest = "bit349"`)
- Drafter: [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (`6cc6c481eee930a5139619ed919f78726371adbc`)

## License

Recipe files are Apache-2.0. GLM-5.3-Flash weights are licensed under MIT.
