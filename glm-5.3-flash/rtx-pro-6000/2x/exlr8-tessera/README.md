# GLM-5.3-Flash on 2× RTX PRO 6000 Blackwell (Tessera v0.7.4 · EXLR8 bit349)

![Recipe Card](docs/card.png)

Native two-GPU CUDA tensor-parallel (`TP=2` over direct GPU P2P) inference for **Z.ai GLM-5.3-Flash (320B-A18B MoE, native `glm53v` Vision, native 1M context)** using the unified **EXLR8 `bit349`** new weights (`MXFP8` dense layers + `K6` shared experts + `3.49 bpw` routed experts, native `FP8_G128` LM head, `BF16` compute/activations/P2P wire) from [`kindlingai/glm-5.3-flash-exlr8-k2-k3-k4`](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/v0.3) (`@8e1c3b7d`) on **2× NVIDIA RTX PRO 6000 Blackwell (192 GB total VRAM, 300 W stock)** with **Tessera `v0.7.4+`**, **full `1M` (`1,048,576`) per-chat context**, **`2M` (`2,097,152`) pooled FP8 KV fully resident across `16` concurrent slots** (zero weight streaming, zero custom env vars beyond GPU rank selection), landmark prefix caching, KL-neutral Blackwell `sm_120` prefill and decode/verify tuning, adaptive **`INT4_G32` DFlash2** with exact 0-TV suffix/Gumbel speculative decoding, and native **Vision (`glm53v`)** using [Tessera](https://github.com/kindlingai/tessera).

## Results

Measured 2026-12-12 on 2× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (`96 GB` each / `192 GB` total, `sm_120`, `300 W` stock TDP, direct GPU P2P) on `tesserax v0.7.4` (`da7e82991f`) using `bench.py --effort low` with zero custom environment variables beyond GPU rank selection:

### Default Profile (`bit349`, `2M` FP8 KV, `16` Slots, `INT4_G32` DFlash2) on `tesserax v0.7.4` (`da7e82991f`)

| Workload | `tesserax v0.7.4` (`da7e82991f`) — Shipped | Prior `v0.7.1` (`bit349`, PR #135) | vs. `v0.7.1` |
|---|---:|---:|---:|
| **Pooled KV Cache** | **`2M` FP8** (`3M` INT4 via `--profile int4-kv`) | `2M` FP8 | — |
| **Decode — Code (`C=1`)** | **`328.7 tok/s`** (`95% CI 303.7–368.3`, `73 ms` TTFT) | `308.5 tok/s` | **`+6.5%`** |
| **Decode — Prose (`C=1`)** | **`167.7 tok/s`** (`95% CI 159.5–177.6`, `71 ms` TTFT) | `153.6 tok/s` | **`+9.2%`** |
| **Decode — Structured (`C=1`)** | **`412.2 tok/s`** (`95% CI 383.4–436.6`, `55 ms` TTFT) | `387.5 tok/s` | **`+6.4%`** |
| **Decode — Counting (`C=1`)** | **`430.9 tok/s`** (`95% CI 430.0–431.6`, `54 ms` TTFT) | `404.6 tok/s` | **`+6.5%`** |
| **Concurrency — `C=1` / `C=2`** | **`235.2`** / **`302.8 tok/s`** (`0.07` / `0.69 s` p50 TTFT) | `209.7` / `220.0 tok/s` | **`+12.2%`** / **`+37.6%`** |
| **Concurrency — `C=4` / `C=8`** | **`337.8`** / **`496.6 tok/s`** (`1.92` / `1.44 s` p50 TTFT) | `354.9` / `483.9 tok/s` | `-4.8%` / **`+2.6%`** |
| **Concurrency — `C=16`** | **`704.5 tok/s`** (`75.4` / stream, `1.37 s` p50 TTFT, `0` failed) | `680.8 tok/s` | **`+3.5%`** |
| **Cold Prefill — `4K` / `8K`** | **`7,409`** / **`7,497 tok/s`** (`0.56` / `1.10 s` cold · `0.05 s` cached) | `6,853` / `7,032 tok/s` | **`+8.1%`** / **`+6.6%`** |
| **Cold Prefill — `32K` / `128K`** | **`6,730`** / **`6,623 tok/s`** (`4.88` / `19.76 s` cold · `0.05 s` cached) | `7,192` / `6,172 tok/s` | `-6.4%` / **`+7.3%`** |
| **Cold Prefill — `256K`** | **`6,569 tok/s`** (`39.92 s` cold / **`0.13 s`** cached) | `6,152 tok/s` | **`+6.8%`** |
| **`1M` 6-Needle Prefill (`1,002,249` tok)** | **`4,380.0 tok/s`** (`228.82 s` TTFT, **`6/6` PASS**) | `3,607.9 tok/s` | **`+21.4%`** (`-49.0 s`) |
| **Official RealMark (`C=1, 2, 4`)** | **`2,906.7 B`** (`C=4 3,153.3 / 91.9% A-`, `7,182 t/s` floor) | `2,746.6 B-` | **`+160.1 pts`** |
| **Min Free VRAM (post-SparkDash / post-1M)** | **`5.76 GiB`** / **`3.59 GiB`** (`2.81 GiB` post-Tier-4) | `5.39 GiB` / `2.73 GiB` | **`+0.37`** / **`+0.86 GiB`** |

### Full Single-Boot Verification Highlights (`tesserax v0.7.4` `da7e82991f`)

- **Decode (`C=1`, adaptive `INT4_G32` DFlash2 + `v0.7.4` BF16 GPU sampler & `sm_120` decode/verify tuning):** **`328.7 tok/s`** code (`+6.5%`), **`167.7 tok/s`** prose (`+9.2%`), **`412.2 tok/s`** structured (`+6.4%`), **`430.9 tok/s`** counting (`+6.5%`). SparkDash `/metrics` spec delta: **`70.16%` accept** (`31,166 / 44,419` across `9,485` verify steps, `4.29 tok/step`).
- **Continuous-Batched Concurrency (`16` slots, `0` failed):** **`235.2`** (`C=1`), **`302.8`** (`C=2`, **`+37.6%`**), **`337.8`** (`C=4`, `-4.8%`), **`496.6`** (`C=8`, `+2.6%`), **`704.5 tok/s`** (`C=16`, `+3.5%`).
- **Cold Prefill & Prefix Cache:** **`7,409 tok/s`** at 4K (`0.56 s` cold / **`0.05 s`** cached) · **`7,497 tok/s`** at 8K (`1.10 s` / **`0.05 s`**) · **`6,730 tok/s`** at 32K (`4.88 s` / **`0.05 s`**) · **`6,623 tok/s`** at 128K (`19.76 s` / **`0.05 s`** for `130,787` cached tokens) · **`6,569 tok/s`** at 256K (`39.92 s` / **`0.13 s`** for `262,135` cached tokens).
- **Single-Boot Long-Context, Multimodal & Stability Soak:**
  - **128K Needle & SparkDash Correctness:** `128K` needle (`130,726` tok) **PASS**, Count-200 `3/3` **PASS**, prefix cache `428/429` **PASS**, `0` suspect replies (`RESULT: PASS`).
  - **`1M` 6-Needle Recall (same boot):** **`6/6` PASS** at `1,002,249` tokens (**`4,380.0 tok/s` prefill**, `228.82 s` TTFT, `232.36 s` total wall — **`+21.4%` / `-49.0 s`** faster than `v0.7.1`).
  - **Vision Parity (`glm53v` TP=2):** **`3/3` PASS** (OCR badge `5.65 s` cold, color geometry `1.05 s`, bar-chart reading `0.44 s`).
  - **5-Minute `C=2` Stability Soak:** **`406/406` OK** (`0` errors, `0` repetition loops, `71,661` completion tokens, `p50=1.436 s`, exact **`0 MiB` VRAM growth** at `93,574 / 92,360 MiB`).
- **Sizing, Memory & Offline Kernels (`tesserax size`, `check-kernels --arch sm_120a --max-spills 0`):**
  - **`tesserax size --ranks 2`:** **`91.92 GB`** need/GPU (`74.65 GB` weights + `14.18 GB` 2M FP8 KV + `3.09 GB` scratch), **`+9.46 GB`** sizing headroom/GPU (`fits=true`).
  - **Single-boot VRAM timeline (zero weight streaming, `0` OOMs):** `87,416 / 86,340 MiB` post-boot (`9.60 / 10.66 GiB` free) → `91,356 / 90,280 MiB` post-SparkDash (`5.76 / 6.81 GiB` free) → `93,574 / 92,360 MiB` post-1M 6-needle & 5-min soak (`3.59 / 4.78 GiB` free) → `94,370 / 93,156 MiB` post-110-scenario Tier 4 harness (`2.81 / 4.00 GiB` free).
  - **Offline kernel check (CUDA 13.3 `ptxas`, `sm_120a`):** **`208/213`** kernels **`0/0 B` spills** (`0` compile failures; `5` stock upstream fixed kernels spill `8–24 B`: `cuda_flash_sunk_128_fp8`, `cuda_mxfp8_128_m2`, `cuda_mxfp8_128_m3`, `tessera_group_batch_mx8`, `tessera_mla_attend_64_nope_fp8`).

### Quantization Quality (Full-Vocab KL vs. Native BF16)

![GLM-5.3-Flash 84–186 GB Quantization Comparison (Full-Vocab KL, Top-1 Match, Perplexity Delta, and Per-Domain Breakdown)](docs/kl.png)

*Full-vocab KL of the unified new weights ([`kindlingai/glm-5.3-flash-exlr8-k2-k3-k4`](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/v0.3)) vs BF16 (chart plots the published lineup `kl-eval-tp2` run: `bit349` `0.0699` / `91.9%` top-1); this recipe ships `bit349` (default `2M` FP8 KV and `--profile int4-kv` `3M` INT4 KV) from it.*

- **KL-Neutral Precision Upgrade in `v0.7.4`:** Removed `v0.7.1`'s `mx8_f16 = 1` prefill shape overrides, which added `+0.00501` KL in paired `32×2048` TP=2 `kl-eval` on the sibling 2× DGX Spark `bit429 @ 8e1c3b7d` gate (on this box's `v0.7.1` `bit349` TP=2 `kl-eval`, the old 41-shape set with `mx8_f16 = 1` measured `0.07661` vs `0.07060` at `0`-shape). Both `picked_trellis_moe_prefill:down_acc = 2` (`+0.00037` KL, within CI) and `fast_mla_attend:fp8_q = 1` (`-0.00020` KL) were verified KL-neutral on that same sibling 2× DGX Spark `bit429 @ 8e1c3b7d` paired `32×2048` TP=2 `kl-eval` gate.
- **Inherited 2× RTX PRO 6000 `bit349` KL Reference (`@ 8e1c3b7d`, `v0.7.1` `0`-shape TP=2 `kl-eval`, `chunk=256`, `head_dtype=fp8_g128`, `fp8` KV, `65,504` positions vs native BF16):** **`0.07060`** overall / **`0.04860`** in-mix (`91.79%` top-1; `0.07281` at `chunk=512`; chart's `0.0699` / `91.9%` is the published weights-lineup `kl-eval-tp2` run; not separately re-measured on `v0.7.4` with the final `sm_120` shape set).

### Official RealMark (`C=1, 2, 4`)

Measured 2026-12-12 with official [RealMark](https://github.com/kindlingai/realmark) (`957f600d`, `--lanes 1 2 4 --probe`, server-default temperature, auto tool choice, recipe default `default_reasoning_effort = "low"`) on 2× NVIDIA RTX PRO 6000 Blackwell (192 GB, `300 W` stock TDP) running `tesserax v0.7.4` (`da7e82991f`):

| Concurrency | RIPAL Score | Aggregate Decode | Prefill | Context | Done | Match | Prefix Cache | Spec Accept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C=1` | **`2,594.6`** | `149.1 t/s` (`149.1` / lane) | `3,026 t/s` | `96K` (`96K` / lane) | `16/16` | `79.5%` (`C+`) | `98.07%` | `59.31%` (`2.60 tok/step`) |
| `C=2` | **`3,001.7`** | `206.6 t/s` (`103.3` / lane) | `4,611 t/s` | `165K` (`82K` / lane) | `16/16` | `81.5%` (`B-`) | `96.67%` | `64.19%` (`2.41 tok/step`) |
| `C=4` | **`3,153.3`** | `293.6 t/s` (`73.4` / lane) | `1,568.3 t/s` | `306K` (`76K` / lane) | `16/16` | **`91.9%` (`A-`)** | `94.89%` | `62.66%` (`2.53 tok/step`) |
| **Overall** | **`2,906.7` (`B`)** | — | **`7,182 t/s` floor (`+0.08 s`)** | `306K` peak | **`48/48`** | `0` API errors | **`96.40%`** | **`61.83%`** (`/metrics`, `2.51 tok/step`) |

*Probe (`C=1` first output): `0.05 s` + fresh `6,932 t/s` + cached `1,336,594 t/s`; idle TTFT `0.06 s` before / `0.08 s` after. Note: RealMark logged `mix_valid=False` across `C=1/2/4` (input/output word ratios `2.49 / 2.55 / 2.56`), and `13` half-credit mixed-record/lookup-miss footnotes across the `48` completions.*

## Quickstart

1. Install **Tessera** (`tesserax v0.7.4+`) and clone this recipe:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | TESSERA_VERSION=0.7.4 sh
export PATH="$HOME/.local/bin:$PATH"
git clone https://github.com/kindlingai/recipes
cd recipes/glm-5.3-flash/rtx-pro-6000/2x/exlr8-tessera
```

2. Prefetch the pinned weights and drafter once (downloads anonymously with zero `HF_TOKEN` required; avoids both ranks downloading into the same cache concurrently):

```bash
tesserax --recipe . fetch
```

3. Launch rank 1 and rank 0 on your two RTX PRO 6000 GPUs (both ranks see `CUDA_VISIBLE_DEVICES=0,1` so direct GPU P2P activates automatically; `TESSERA_DEVICE` selects each rank's GPU):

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

Optional high-capacity KV profile (pass `--profile int4-kv` to **both** ranks for a `3M` pooled INT4 NoPE MLA KV cache on the same `bit349` weights; recipe parse verified on `v0.7.4`, not separately re-benchmarked on `v0.7.4`):

```bash
tesserax --recipe . --profile int4-kv serve ...
```

4. Send a test chat completion to rank 0 (omitted sampling parameters inherit `temperature=0.6, top_p=0.95, top_k=20, min_p=0.1` via `sampling_defaults = "model"`):

```bash
curl -s http://127.0.0.1:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "glm-5.3-flash",
  "messages": [{"role": "user", "content": "Write a concise Python binary search."}],
  "max_tokens": 512
}'
```

## What you need

- **2× NVIDIA RTX PRO 6000 Blackwell (96 GB each / 192 GB total, `sm_120`, 300 W stock TDP)** with GPU P2P enabled, NVIDIA driver, and **CUDA Toolkit** (`libnvrtc.so` for runtime kernel compilation)
- **~147 GB** free NVMe for `bit349` selective fetch (`dense/` + `dense/mxfp8/` + `experts/` + `manifests/` ≈ `144.1 GB`) + DFlash2 (`~2.3 GB`), or **~335 GB** if pulling the entire multi-manifest Hugging Face repository
- **Tessera** `>=0.7.4` (`kindlingai/tessera` `v0.7.4` `da7e82991f` — adds GPU-arch recipe catalog check `#3116` and includes `v0.7.3`'s BF16 GPU-side speculative sampling `#3105`, `sm_120` `mhc_post_rms` decode/verify dispatch `#3108`, and WG2 `bm=128` / `down_acc=2` prefill `#3091`)

## Settings

| `recipe.toml` key | Value | Purpose |
|---|---|---|
| `manifest` | `bit349` | Unified new weights: MXFP8 dense + K6 shared + 3.49 bpw routed (`74.65 GB`/GPU resident) |
| `head_dtype` | `fp8_g128` | Native FP8_G128 LM head (zero extra head quantization loss) |
| `dtype` / `[lower].compute` / `[lower.pins].activations` | `:operand=bf16` / `bf16` / `bf16` | BF16 compute operands and activations (`mx8_f16=1` removed) |
| `moe` / `sums` / `sum_wire` | `tp` / `p2p` / `bf16` | TP=2 over direct GPU P2P with BF16 collective wire |
| `kv_dtype` / `kv_cache_tokens` | `fp8` / `2097152` | `2M` resident FP8 NoPE MLA KV pool (`--profile int4-kv` switches to `int4` for `3M`) |
| `max_model_len` / `slots` | `1048576` / `16` | Full native `1M` per-chat context across `16` continuous-batched slots (`704.5 tok/s` at `C=16`) |
| `spec_adaptive` + `dflash_config.quant` | `true` + `"int4_all"` | Adaptive `INT4_G32` `DFlash2` speculative decoding baked into default (`70.16%` SparkDash accept, exact 0-TV target verification, `-566 MiB` VRAM vs BF16 draft) |
| `reuse_prefix` | `true` | Landmark prefix caching (`0.05 s` cached TTFT to 128K, `0.13 s` at 256K, `96.40%` RealMark cache hit) |
| `default_reasoning_effort` | `low` | Responsive default reasoning effort; callers can override per request |
| `sampling_defaults` | `model` | Applies verified anti-loop defaults (`T=0.6`, `top_p=0.95`, `top_k=20`, `min_p=0.1`) |
| `[lower].shape` (TP=2 + decode/verify) | `ranks:own_rows=256`, `fast_group_index:pool_min_blocks=10`, `batch:{rows=4096,tail_fold=0}`, `cuda_mxfp8_decode:*`, `picked_trellis_decode` (incl. `rows=12..32` `atomic_mix=1`, `fc1_split_k_wide=2`, `compact_chunk=4`), `trellis_mma:splits,rows=12..32=8`, `cuda_mxfp8_verify:{evict=1,splits,rows=4..16=8}` | KL-neutral `sm_120` decode/verify occupancy and TP=2 `reduce_scatter` tuning (`+6.4%` to `+9.2%` `C=1` decode, `+37.6%` `C=2` concurrency) |
| `[lower].shape` (`sm_120` prefill) | `picked_trellis_moe_prefill:min_rows_per_expert,rows=33..127=1`, plus `rows=128..65536` `bm=128`, `down_acc=2`, `min_rows_per_expert=2`, `fused_cast=1`, `down_swizzle=4`, `down_pipe_w=1`, `down_btab_l1=1`, `cuda_mm_mxfp8_prefill:{min_groups_128=192,target_sk_groups=376}`, `fast_group_index:{score_batch=512,tile_groups=256}`, `fast_mla_attend:{kv_l1=1,fp8_q=1,fp8_db_max_rows=1048576}` | Unlocks `7.4–7.5K tok/s` `4K–8K` prefill, `6.6K tok/s` `128K–256K` prefill, and `4,380 tok/s` `1M` prefill (`+21.4%` vs `v0.7.1`), KL-neutral within CI |
| `[lower].shape` (0-TV spec) | `spec:{gumbel_coupled=1,draft_temp_cap=400,suffix_max=64,suffix_min=4,suffix_bypass=6}` | Exact 0-TV coupled Gumbel speculative verification and suffix matching |

## Verification & Known Limitations

- **Zero-telemetry coding-agent matrix (`recipe-harness-tests`, `raw:all` + 5/6 Core 6 harnesses; `dsh` absent on macOS test host):** **`110/110` (`100%`) tasks completed `OK`**. Protocol results were **`33/33` zero-error PASS** on `raw:all` (`openai_chat`, `openai_responses`, `anthropic_messages`), **`33/33` zero-error PASS** on `pi:all`, **`11/11` zero-error PASS** on `claude-code`, and `0` server/wire errors on `codex` (`11/11` OK) and `opencode` (`11/11` OK). `hermes` completed `11/11` tasks `OK`, recording `11` expected `HTTP 400` responses only on its background session-title `response_format` request because multi-rank speculative decoding does not support `--guided` / `response_format` (`speculative decoding over ranks does not support formats or penalties`). The matrix report headline is `FAIL` (`44/77` protocol clean) due to `107` client-CLI `telemetry_egress_attempt` connections blocked by the macOS loopback sandbox (`codex`, `opencode`, `hermes`) plus the `11` expected `hermes` `response_format` `HTTP 400`s.
- **Automated sampling sweep (`sampling-sweep.py --preset quick`, 11 arms):** **`0.0%` repetition loops, `0.0%` truncations, `0.0%` unclosed `<think>`, and `0.0%` garbage** across all 11 arms; `T=0.6, top_p=0.95, top_k=20, min_p=0.1` tied the top composite score (`0.8292`, `91.7%` pass). 9 of 11 arms (including greedy and the shipped `T=0.6 / min_p=0.1`) scored `66.7%` on the unguided strict-JSON prompt check, while `T=0.8` and `T=1.0` with `min_p=0.1` scored `50.0%` (`0.7437` composite, `87.5%` pass). The sweep's automated gate printed `NO PASSING PROFILE FOUND` (`json_rate < 0.95` for every arm) because TP=2 + DFlash2 does not support `response_format` / `--guided`.
- **Speculative decoding over ranks (`TP=2` + `DFlash2`):** `tesserax` returns HTTP `400` (`"speculative decoding over ranks does not support formats or penalties"`) when a request sets `response_format` or `presence_penalty` / `frequency_penalty` / `repetition_penalty`. Clients requiring grammar-constrained `response_format` or penalties should omit those fields or run without speculative drafting.
- **Measured regressions vs. `v0.7.1`:** On this 2× RTX PRO 6000 (`gpu2,gpu3`) configuration, `C=4` concurrency (`337.8` vs `354.9 tok/s`, `-4.8%`) and `32K` cold prefill (`6,730` vs `7,192 tok/s`, `-6.4%`) measured lower than `v0.7.1`, while `C=1/2/8/16` decode/concurrency (`+2.6%` to `+37.6%`), `4K/8K/128K/256K` prefill (`+6.6%` to `+8.1%`), `1M` prefill (`+21.4%`), and RealMark (`+160.1 pts`) all improved.

## Other sizes

- Running on a single RTX PRO 6000 (96 GB)? See the [1× RTX PRO 6000](../1x/exlr8-tessera/README.md) recipe.
- Running on NVIDIA DGX Spark (GB10)? See the [1× DGX Spark](../../../dgx-spark/1x/exlr8-tessera/README.md) or [2× DGX Spark](../../../dgx-spark/2x/exlr8-tessera/README.md) recipes.
- Running on Apple Silicon? See the [1× Mac Studio](../../../mac-studio/1x/exlr8-tessera/README.md) recipe.

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `glm-5.3-flash-exlr8-tessera-2x-rtx-pro-6000` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) **`v0.7.4`** (`da7e82991f8dc15494a5ca7209ef753680c6743f` / `>=0.7.4`)
- Weights: [kindlingai/glm-5.3-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/v0.3) (`8e1c3b7d817f294734cdd9cc013f5a8b118f27b7`, `manifest = "bit349"`)
- Drafter: [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (`6cc6c481eee930a5139619ed919f78726371adbc`)

## License

Recipe files are Apache-2.0. GLM-5.3-Flash weights are licensed under MIT; [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) is licensed under CC BY-NC-ND 4.0.
