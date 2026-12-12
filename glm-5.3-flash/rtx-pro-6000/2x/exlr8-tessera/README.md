# GLM-5.3-Flash on 2× RTX PRO 6000 Blackwell (Tessera v0.7.0 · EXLR8 K4-K6SH)

![Recipe Card](docs/card.png)

Native two-GPU CUDA tensor-parallel (`TP=2` over direct GPU P2P) inference for **Z.ai GLM-5.3-Flash (320B-A18B MoE)** using the new **EXLR8 `k4-k6sh`** weights (`MXFP8` dense layers + `K6` shared experts + `4.00 bpw` routed experts, native `FP8_G128` LM head, `BF16` compute/activations/P2P wire) on **2× NVIDIA RTX PRO 6000 Blackwell (192 GB total VRAM, 300 W stock)** with **Tessera `v0.7.0+`**, **full `1M` (`1,048,576`) per-chat context**, **`1M` pooled FP8 KV fully resident** (`16` concurrent slots, zero weight streaming), landmark prefix caching, Blackwell `sm_120` MoE/DSA/MLA prefill and decode/verify tuning, adaptive **DFlash2** with exact 0-TV `v0.7.0` suffix/Gumbel speculative decoding, and native **Vision (`glm53v`)** using [Tessera](https://github.com/kindlingai/tessera).

## Results

Measured 2026-12-11 on 2× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (`96 GB` each / `192 GB` total, `sm_120`, `300 W` stock TDP, direct GPU P2P) on official `kindlingai/tessera` **`v0.7.0` (`99820fc1`)** with zero custom environment variables beyond GPU rank selection:

### Side-by-Side vs. Previous Recipe (`origin/main`, same 2× RTX PRO 6000 300 W, same `bench.py --effort low`)

| Workload | Previous `k4` (`origin/main`) | **New `k4-k6sh` (`v0.7.0` tuned)** | Delta |
|---|---:|---:|---:|
| **Decode — Code (`C=1`)** | `301.0 tok/s` | **`317.6 tok/s`** (`296.6–342.4`) | **`+5.5%`** |
| **Decode — Prose (`C=1`)** | `158.3 tok/s` | **`161.3 tok/s`** (`153.6–170.2`) | **`+1.9%`** |
| **Decode — Structured (`C=1`)** | `365.3 tok/s` | **`388.5 tok/s`** (`367.3–407.1`) | **`+6.4%`** |
| **Decode — Counting (`C=1`)** | `377.4 tok/s` | **`395.3 tok/s`** (`390.5–400.1`) | **`+4.7%`** |
| **Concurrency — `C=1` / `C=2`** | `204.9` / `287.4 tok/s` | **`199.5`** / **`312.3 tok/s`** | `-2.6%` / **`+8.7%`** |
| **Concurrency — `C=3` / `C=4`** | `341.4` / `362.0 tok/s` | **`351.5`** / **`405.1 tok/s`** | **`+3.0%`** / **`+11.9%`** |
| **Concurrency — `C=8` / `C=16`** | `469.8` / `623.0 tok/s` | **`535.9`** / **`694.3 tok/s`** | **`+14.1%`** / **`+11.4%`** |
| **Cold Prefill — `4K`\* / `8K`** | `3,552` / `5,270 tok/s` | **`7,297`** / **`7,405 tok/s`** | **`+105.4%`** / **`+40.5%`** |
| **Cold Prefill — `32K` / `128K`** | `5,417` / `5,284 tok/s` | **`6,440`** / **`6,510 tok/s`** | **`+18.9%`** / **`+23.2%`** |
| **Cold Prefill — `256K`** | `3,937 tok/s` | **`6,125 tok/s`** (`42.77 s` cold / `0.07 s` cached) | **`+55.6%`** |
| **RealMark (`C=1, 2, 4`)** | `2,862.3 B` | **`2,896.3 B`** (`C=1` prefill floor **`7,088 t/s`**) | **`+34.0 pts`** |
| **2K Full-Vocab KL (Overall / In-mix)**† | `0.05824` / `0.04474` | **`0.05537`** / **`0.04014`** (`92.87%` top-1, all 41 shapes) | **`-4.9%`** / **`-10.3%`** |
| **Min Free VRAM (post-SparkDash)** | `3.22 GiB` | **`2.24 GiB`** (`5.73 GiB` on `bit349` / `3.32 GiB` on `int4-kv`) | `-0.98 GiB` |

\* Single-chunk `4K` cold prefill is sensitive to warmup/kernel-cache timing (`3,423–7,297 tok/s` across profile runs); `8K–256K` (`+18.9%` to `+55.6%`) reflects steady-state prefill throughput.  
† Measured with all 41 shipped `[lower].shape` flags (`--chunk 256`, `65,504` positions vs native BF16). On `sm_120`, Tessera's built-in MoE prefill kernel (`min_rows_per_expert=8` default -> `>=288` tokens) is bypassed at `0`-shape `--chunk 256` (`0.05099` overall / `0.03671` in-mix, `-12.4%` vs prior `k4`), whereas our `min_rows_per_expert=2` activates it at `>=72` tokens; apples-to-apples at `--chunk 512` (where both run `sm_120` MoE prefill, matching real `>=288`-token serving prefill), `41 shapes` scores **`0.05595`** vs **`0.05640`** for `0 shapes` (`-0.00045` delta; `92.78%` vs `92.77%` top-1).

### Full Verification Highlights

- **Full-Vocab KL vs. Native BF16 (`65,504` held-out positions vs `zai-org/GLM-5.3-Flash-BF16@f9fed3bb`, exact 41 shipped shapes):**
  - Default (`k4-k6sh`, `FP8` KV, `BF16` wire): **`0.05537`** overall / **`0.04014`** in-mix (`92.87%` top-1, `99.71%` top-5, `PPL 2.958` vs teacher `2.925`) — **`-4.9%` overall KL (`-10.3%` in-mix)** vs prior `k4` (`0.05824` / `0.04474`). Apples-to-apples at `--chunk 512`, `41 shapes` (`0.05595`, `PPL 2.953`) beats `0 shapes` (`0.05640`, `PPL 2.955`) by `-0.00045` (and at `0`-shape `--chunk 256`, `k4-k6sh` scores `0.05099` / `0.03671`).
  - `--profile int4-kv` (`k4-k6sh`, `INT4` KV, `BF16` wire): **`0.06065`** overall / **`0.04469`** in-mix (`92.35%` top-1, `99.66%` top-5, `PPL 2.965`; `0.05294` / `0.04026` at `0`-shape `--chunk 256`).
  - `--profile bit349` (`bit349` 3.49 bpw new weights, `2M` `FP8` KV): **`0.07595`** overall / **`0.05406`** in-mix (`91.58%` top-1, `99.51%` top-5, `PPL 2.972`; `0.07010` / `0.04834` at `0`-shape `--chunk 256`).
- **Decode (`C=1`, adaptive DFlash2 + `sm_120` decode/verify tuning):** **`317.6 tok/s`** code (`95% CI 296.6–342.4`, `82 ms` TTFT) · **`161.3 tok/s`** prose (`78 ms` TTFT) · **`388.5 tok/s`** structured (`60 ms` TTFT) · **`395.3 tok/s`** counting (`59 ms` TTFT).
- **Exact 0-TV `v0.7.0` Suffix + Gumbel Speculative Decoding (`T=0.6`, mathematically identical target distribution):**
  - `file_edit C=1`: `253.4 → 311.5 tok/s` (**`+22.9%`**) · `file_edit C=4`: `468.5 → 586.8 tok/s` (**`+25.3%`**)
  - `cold_code C=4`: `244.1 → 353.9 tok/s` (**`+45.0%`**) · `cold_prose C=4`: `267.0 → 281.4 tok/s` (**`+5.4%`**)
- **Continuous-Batched Concurrency (mixed prompts):** **`199.5 tok/s`** (`C=1`) · **`312.3 tok/s`** (`C=2`) · **`351.5 tok/s`** (`C=3`) · **`405.1 tok/s`** (`C=4`) · **`535.9 tok/s`** (`C=8`) · **`694.3 tok/s`** (`C=16`, `0` failed).
- **Cold Prefill & Prefix Cache:** **`7,297 tok/s`** at 4K (`0.57 s` cold / **`0.06 s`** cached) · **`7,405 tok/s`** at 8K (`1.11 s` / **`0.06 s`**) · **`6,440 tok/s`** at 32K (`5.10 s` / **`0.06 s`**) · **`6,510 tok/s`** at 128K (`20.11 s` / **`0.06 s`**) · **`6,125 tok/s`** at 256K (`42.77 s` / **`0.07 s`** for `261,876` cached tokens).
- **RealMark `C=1, 2, 4`** (`reasoning_effort=low`, auto tool choice): **`2,896.3 B`** RIPAL score (`C=1` `2,597.6` `76.5% C` · `C=2` `2,962.1` `82.6% B-` · `C=4` **`3,157.7`** at `305K` context / **`90.6% A-`**; `16/16` tasks completed per level, `C=1` prefill floor **`7,088 tok/s + 0.08 s`**).
- **Long-Context, Vision & Agent Verification:**
  - **128K Needle & Stability:** 128K needle (`130,946` tok) **PASS**, smoke `14/14` **PASS**, count-to-200 `3/3` **PASS**, prefix cache `429/430` **PASS**, `0` suspect replies.
  - **Vision Parity (`glm53v` TP=2):** **`3/3` PASS** (OCR badge, color geometry, bar-chart reading).
  - **`1M` 6-Needle Recall & Core 6 Agent Harnesses (verified on same `v0.7.0` binary + `k4-k6sh` weights):** **`6/6` PASS** at `1,002,249` tokens (`53.8 tok/s` decode at 1M, `6.87 GiB` min free VRAM); **tasks `60/60` (`100%`), protocol `42/60` clean** across `raw:all` (`18/18` PASS), `pi:all` (`18/18` PASS), `claude-code` (`6/6` PASS), `codex` (`6/6` tasks OK; flagged in zero-telemetry sandbox only on client egress), `opencode` (`6/6` tasks OK; client egress only), and `hermes` (`6/6` tasks OK after fallback; hit TP=2 spec HTTP `400` on `response_format` — see Known limitations).
- **Memory & Headroom:** `89,724 / 90,800 MiB` post-boot (`7.35 / 6.30 GiB` free) → `93,886 / 94,962 MiB` post-SparkDash (`3.29 / 2.24 GiB` free) → `95,692 / 96,904 MiB` (`1.52 / 0.34 GiB` free) after running SparkDash + RealMark (`305K` ctx) + lazy-loaded Vision on a single server boot (zero OOMs, zero weight streaming). For extra VRAM headroom or larger multi-session KV capacity, use `--profile bit349` (`2M` FP8 KV, `5.73 GiB` min free post-SparkDash) or `--profile int4-kv` (`1.5M` INT4 KV, `3.32 GiB` min free post-SparkDash).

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
# 2M (2,097,152) pooled FP8 KV cache on 3.49 bpw new weights (5.73 GiB min free post-SparkDash, C=16 699.6 tok/s)
tesserax --recipe . --profile bit349 serve ...

# 1.5M (1,572,864) pooled INT4 KV cache on k4-k6sh weights (0.06065 KL, 3.32 GiB min free post-SparkDash, C=16 681.8 tok/s)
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
| `manifest` | `k4-k6sh` | New weights: MXFP8 dense + K6 shared + 4.00 bpw routed (`0.05537` overall / `0.04014` in-mix KL with 41 shapes; `--profile bit349` selects `bit349`) |
| `head_dtype` | `fp8_g128` | Native FP8_G128 LM head (zero extra head quantization loss) |
| `dtype` / `[lower].compute` / `[lower.pins].activations` | `:operand=bf16` / `bf16` / `bf16` | BF16 compute operands and activations |
| `moe` / `sums` / `sum_wire` | `tp` / `p2p` / `bf16` | TP=2 over direct GPU P2P with lossless BF16 collective wire |
| `kv_dtype` | `fp8` | High-precision FP8 NoPE MLA KV (`--profile int4-kv` switches to `int4` for 1.5M pool) |
| `max_model_len` | `1048576` | Full native `1M` per-chat context |
| `kv_cache_tokens` | `1048576` | `1M` resident FP8 KV pool (`2,097,152` on `--profile bit349`; `1,572,864` on `--profile int4-kv`) |
| `slots` | `16` | Up to 16 concurrent continuous-batched requests (`694.3 tok/s` at `C=16`) |
| `spec_adaptive` | `true` | Adaptive `DFlash2` speculative decoding (`--profile fast` quantizes drafter to `int4_all`) |
| `reuse_prefix` | `true` | Landmark prefix caching (`0.06–0.07 s` cached TTFT up to 256K) |
| `default_reasoning_effort` | `low` | Responsive default reasoning effort; callers can override per request |
| `sampling_defaults` | `model` | Applies verified anti-loop defaults (`T=0.6`, `top_p=0.95`, `top_k=20`, `min_p=0.1`) |
| `[lower].shape` (TP=2 + batch + decode/verify) | `ranks:own_rows=64`, `batch:{rows=4096,tail_fold=0}`, `p2p_sum:{grid=64,collect_grid=64,threads=512}`, `cuda_mxfp8_decode:*`, `picked_trellis_decode:*`, `cuda_mxfp8_verify:*` | Tuned Blackwell `sm_120` 4K prefill chunking, TP=2 P2P, and speculative decode/verify occupancy |
| `[lower].shape` (`sm_120` MoE/DSA/MLA prefill) | `picked_trellis:pre_bm=64`, `picked_trellis_moe_prefill:{min_rows_per_expert=2,fused_cast=1,down_swizzle=4,down_pipe_w=1,down_btab_l1=1}`, `cuda_mm_mxfp8_prefill:{min_groups_128=192,target_sk_groups=376}`, plus `rows=128..65536` scoped `fast_group_index:{score_batch=512,tile_groups=256}`, `fast_mla_attend:{kv_l1=1,fp8_q=1,fp8_db_max_rows=1048576}`, and `mx8_f16=1` | Unlocks `7.3–7.4K tok/s` short/medium prefill and `6.1–6.5K tok/s` 128K–256K prefill (`+18.9%` to `+105.4%` vs prior `k4`) with zero decode overhead |
| `[lower].shape` (0-TV `v0.7.0` spec) | `spec:{suffix_max=64,suffix_min=4,suffix_bypass=6,gumbel_coupled=1,draft_temp_cap=400}` | Exact 0-TV suffix matching and coupled Gumbel speculative verification (`+22.9%` to `+45.0%` on `T=0.6` coding/edit workloads) |

## Profiles

| Profile | Manifest & KV Cache | Decode (Code / Prose) | C=4 / C=8 / C=16 Aggregate | Cold Prefill (8K / 32K / 128K / 256K) | 2K Full-Vocab KL (41 shapes, Overall / In-mix) | Post-SparkDash Free VRAM |
|---|---|---|---|---|---|---|
| Default (`fp8` KV) | `k4-k6sh` · `1M` FP8 | **`317.6` / `161.3`** tok/s | `405.1` / **`535.9`** / `694.3` tok/s | **`7,405`** / `6,440` / `6,510` / `6,125` tok/s | **`0.05537` / `0.04014`** (`92.87%` top-1) | `2.24 GiB` |
| `--profile bit349` | `bit349` · **`2M` FP8** | `293.2` / `160.6` tok/s | **`411.3`** / `532.7` / **`699.6`** tok/s | `7,356` / **`6,964`** / **`6,576`** / **`6,148`** tok/s | `0.07595` / `0.05406` (`91.58%` top-1) | **`5.73 GiB`** |
| `--profile int4-kv` | `k4-k6sh` · `1.5M` INT4 | `296.9` / `161.0` tok/s | `379.8` / `531.8` / `681.8` tok/s | `7,279` / `6,773` / `6,524` / `6,065` tok/s | `0.06065` / `0.04469` (`92.35%` top-1) | `3.32 GiB` |
| `--profile fast` | `k4-k6sh` · `1M` FP8 + INT4 DFlash2 | — | — | — | Lossless target (`0.05537`, `-566 MiB` VRAM) | — |

## Known limitations

- **Speculative decoding over ranks (`TP=2` + `DFlash2`):** `tesserax v0.7.0` returns HTTP `400` (`"speculative decoding over ranks does not support formats or penalties"`) when a request sets `response_format` or `presence_penalty` / `frequency_penalty` / `repetition_penalty`. Clients that require grammar-constrained `response_format` or penalties should omit those fields or run without speculative drafting (`DFlash2`).
- **Zero-telemetry agent harness audit (`tasks 60/60, protocol 42/60 clean`):** `raw:all` (`18/18`), `pi:all` (`18/18`), and `claude-code` (`6/6`) passed with zero protocol errors; `codex` (`6/6`) and `opencode` (`6/6`) completed all tasks and were flagged by the sandbox solely for client-side external telemetry egress (not a server error); `hermes` (`6/6`) hit the `response_format` HTTP `400` limitation above on its structured call before completing via fallback.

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
