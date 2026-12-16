# GLM-5.3-Flash on 1× RTX PRO 6000 Blackwell (Tessera · EXLR8 bit201)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Z.ai GLM-5.3-Flash (320B-A18B MoE, Vision)** — EXLR8 `bit201` new weights (2.01 bpw routed experts + K4 shared experts, `fp8_g128` LM head, BF16 compute/operand/activations) on **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** with **full `1M` (`1,048,576`) per-chat context**, **`1M` (`1,048,576`) pooled INT4 NoPE MLA KV fully resident across `8` concurrent slots** (zero weight streaming), landmark prefix caching, guided decoding, Vision (`glm53v`), lossless `sm_120` `[lower].shape` tuning, and lossless `INT4_G32` adaptive **DFlash2** speculative decoding with coupled Gumbel draft sampling using [Tessera](https://github.com/kindlingai/tessera) `v0.7.3+` (**zero env vars required**).

## Results

Measured 2026-12-12 on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `sm_120`, 300 W stock TDP) on official `tesserax v0.7.3` (`f06c54f9af`) using `bench.py --effort low` (deltas vs prior `v0.7.0` recipe shown with trade-offs):

- **Decode (`C=1`, adaptive `INT4_G32` DFlash2):** **`246.1 tok/s`** code (`+1.2%` vs `v0.7.0` `243.2`), **`129.3 tok/s`** prose (`+2.1%` vs `126.6`), **`302.6 tok/s`** structured (`+2.3%` vs `295.9`), **`304.8 tok/s`** counting (`+2.8%` vs `296.6`). SparkDash `/metrics` spec delta: `74.20%` accept, `4.32 tok/step` (`6,550` steps).
- **Continuous-Batched Concurrency (`8` slots):** **`166.9 tok/s`** (`C=1`, `+4.1%`, `0.11 s` TTFT), **`231.2 tok/s`** (`C=2`, `-2.6%` agg, **`0.18 s`** TTFT p50 vs `0.45 s`), **`276.4 tok/s`** (`C=4`, **`+4.2%`** agg, `1.08 s` TTFT p50 vs `0.47 s`), **`359.4 tok/s`** (`C=8`, `-1.1%` agg, `1.01 s` TTFT p50 vs `0.52 s`).
- **Cold Prefill & Prefix Cache:** **`1,760 tok/s`** at 4K (`-34.3%` vs `2,677`; `2.37 s` cold including first tail-bucket CUDA graph capture; `0.09 s` cached), **`4,025 tok/s`** at 8K (`-2.6%` vs `4,132`; `2.03 s` cold / **`0.09 s`** cached), **`3,787 tok/s`** at 32K (`-6.2%` vs `4,036`; `8.66 s` cold / **`0.09 s`** cached), **`3,957 tok/s`** at 128K (`-0.5%` vs `3,976`; `33.10 s` cold / **`0.08 s`** cached for `130,913` cached tokens), **`3,995 tok/s`** at 256K (**`+5.8%`** vs `3,777`; `65.61 s` cold / **`0.09 s`** cached for `262,013` cached tokens), and **`3,213.3 tok/s`** at **`1M`** (`1,002,249` tok, **`+17.2%`** / **`-53.8 s`** faster than `v0.7.0`'s `2,740.9 tok/s`).
- **Memory & Headroom:** Single-boot VRAM progression across **1,163 continuous requests** (`0` dropped requests, `0` workload HTTP 5xx): **`90,638 MiB`** post-boot (`6,613 MiB` free), **`95,584 MiB`** post-SparkDash (`1,667 MiB` free), **`96,748 MiB`** post-RealMark (`503 MiB` free), **`96,894 MiB`** post-Vision (`357 MiB` free), **`97,028 MiB`** post-1M 6-needle (`223 MiB` free, after one graceful CUDA graph cache eviction when the `1,002,249`-tok request started), **`97,028 MiB`** post-5-min `C=2` soak (`223 MiB` free), and **`97,214 MiB`** post-Core 6 harness (`37 MiB` free, `0.04 GiB`). Full **`1M` per-chat context**, **`1M` resident INT4 KV (`8` slots)**, Vision, and `INT4_G32` DFlash2 stay fully resident (zero weight streaming; **`210/210`** `sm_120a` kernels OK with **`0` spills**).
- **Quality & Correctness:**
  - **Full-Vocab KL vs. Native BF16 (`32×2048`):** **`0.25288`** (`-10.6%` vs previous `0.28282` weights; **no precision reduction — BF16 compute/operand/activations kept**).
  - **Official RealMark (`C=1,2,4`):** **`2,645.0` (`B`)** (**`+21.2 pts`** vs `v0.7.0` `2,623.8`; `48/48` done, `0` errors, `0` loops; `C=1` **`2,386.5` / `79.3% C+`** at `1,841 t/s` prefill `-13.1%`, `C=2` **`2,640.3`** `-1.9%` / `89.2% B+` at `3,203 t/s` prefill `+7.9%`, `C=4` **`2,936.8` / `87.9% B+`** `-1.3 pp` match at `211.6 t/s` decode, **`64.1%`** DFlash2 acceptance at `T=0.8`, **`4,245 t/s`** `C=1` prefill floor `+4.4%`, **`4,433 t/s`** probe `+4.5%`).
  - **Long Context, Multimodal & Soak:** **`1M` 6-Needle Recall PASS (`6/6` exact JSON at `1,002,249` prompt tokens, `3,213.3 tok/s` prefill, `311.91 s` TTFT)**, **`128K` Needle PASS (`131,361` tok)**, **Vision Parity (`glm53v`) PASS (`3/3`: OCR `4.58 s` cold, geometry `0.81 s`, chart `0.54 s`)**, **Smoke PASS (`14/14`)**, **Prefix cache PASS (`425/426`)**, **Count-200 PASS (`3/3`)**, **`0` suspect**, **Guided JSON `HTTP 200`** (`10/11` spec accepted), **5-min `C=2` soak PASS (`249/249` OK, `0` errors, `57,589` completion tokens)**, and **Core 6 coding-agent matrix `109/110` (`99.1%`) tasks OK with `0` server errors** (`raw:all 33/33` PASS, `pi:all 33/33` PASS, `claude-code 11/11` PASS, `codex 11/11` tasks OK, `opencode 11/11` tasks OK, `hermes 10/11` tasks OK with 1 `escaping_edit` harness timeout at `180 s`).
  - **Sampling Defaults:** 66-arm `sampling-sweep.py` (without guided decoding) hit `95.8%` pass, `0.0%` repetition loops, `0.0%` truncation, and `0.0%` unclosed `<think>` (tied best composite `0.9146`) at `T=0.8, top_p=0.95, top_k=40, min_p=0.05`.

### Quantization Quality (Full-Vocab KL vs. Native BF16)

![GLM-5.3-Flash 84–186 GB Quantization Comparison (Full-Vocab KL, Top-1 Match, Perplexity Delta, and Per-Domain Breakdown)](docs/kl.png)

*Full-vocab KL of the unified new weights ([`kindlingai/glm-5.3-flash-exlr8-k2-k3-k4`](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/v0.3)) vs BF16; this recipe ships `bit201` from it.*

### Official RealMark (`C=1, 2, 4`)

![Official RealMark C=1,2,4 Card](docs/realmark.png)

Measured 2026-12-12 with official [RealMark](https://github.com/kindlingai/realmark) (`957f600d`, `--lanes 1 2 4 --probe`, `temperature server default`, `tool choice auto`, recipe default `default_reasoning_effort = "low"`) on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `300 W` stock TDP) running `tesserax v0.7.3` (`f06c54f9af`):

| Concurrency | RIPAL Score | Aggregate Decode | Prefill | Context | Done | Match | Prefix Cache | DFlash2 Accept |
|---|---|---|---|---|---|---|---|---|
| `C=1` | **`2,386.5`** | `117.0 t/s` (`117.0` / lane) | `1,841 t/s` | `96K` (`96K` / lane) | `16/16` | `79.3%` (`C+`) | `99.60%` | `60.9%` (`2.33 tok/step`) |
| `C=2` | **`2,640.3`** | `158.9 t/s` (`79.5` / lane) | `3,203 t/s` | `167K` (`83K` / lane) | `16/16` | **`89.2%` (`B+`)** | `99.51%` | `63.9%` (`2.25 tok/step`) |
| `C=4` | **`2,936.8`** | `211.6 t/s` (`52.9` / lane) | `2,559.9 t/s` | `312K` (`78K` / lane) | `16/16` | **`87.9%` (`B+`)** | `99.50%` | `67.9%` (`2.17 tok/step`) |
| **Overall** | **`2,645.0` (`B`)** | — | **`4,245 t/s` floor (`+0.09 s`)** | `312K` peak | **`48/48`** | `0` errors · `0` loops | **`99.54%`** | **`64.1%` (`2.25 tok/step`)** |

## Quickstart

1. Install **Tessera** (`tesserax v0.7.3+`) and clone this recipe:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | TESSERA_VERSION=0.7.3 sh
export PATH="$HOME/.local/bin:$PATH"
git clone https://github.com/kindlingai/recipes
cd recipes/glm-5.3-flash/rtx-pro-6000/1x/exlr8-tessera
```

2. Run directly with the pinned recipe (downloads `kindlingai/glm-5.3-flash-exlr8-k2-k3-k4@1d9fa2832184da76a0262f100caf67140db03bca` + `incoai/GLM-5.3-Flash-DFlash2@6cc6c481eee930a5139619ed919f78726371adbc` automatically, zero `HF_TOKEN` required):

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

Or download the pinned weights manually and launch with `--recipe .` (note: `--recipe .` is required to apply the `[lower].shape` `sm_120` kernel knobs, BF16 pins, `generation_config.json` defaults, and `dflash_config.quant = "int4_all"` — running plain CLI flags alone will omit `[lower].shape` and `dflash_config.quant`):

```bash
hf download kindlingai/glm-5.3-flash-exlr8-k2-k3-k4 \
  --revision 1d9fa2832184da76a0262f100caf67140db03bca \
  --local-dir ./glm-5.3-flash-exlr8
hf download incoai/GLM-5.3-Flash-DFlash2 \
  --revision 6cc6c481eee930a5139619ed919f78726371adbc \
  --local-dir ./glm-5.3-flash-dflash2

tesserax --recipe . --model ./glm-5.3-flash-exlr8 serve \
  --host 0.0.0.0 --port 8100 \
  --manifest bit201 \
  --draft ./glm-5.3-flash-dflash2 \
  --spec-adaptive \
  --head-dtype fp8_g128 \
  --dtype :operand=bf16 \
  --kv-dtype int4 \
  --max-model-len 1048576 \
  --kv-cache-tokens 1048576 \
  --slots 8 \
  --guided \
  --reuse-prefix \
  --default-reasoning-effort low \
  --sampling-defaults model \
  --served-model-name glm-5.3-flash
```

## What you need

- **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** (`sm_120`, 300 W stock TDP) with NVIDIA driver + **CUDA Toolkit** (`libnvrtc.so` for runtime kernel compilation)
- **~335 GB** free NVMe for the full multi-manifest `kindlingai/glm-5.3-flash-exlr8-k2-k3-k4` HF cache pulled by `tesserax --recipe` + DFlash2 (`~87.8 GB` weights resident in VRAM for `bit201` + `INT4_G32` DFlash2; `94.77 GB` total `tesserax size` need including `1M` INT4 KV and scratch)
- **Tessera** (`tesserax >= 0.7.3`, verified on `f06c54f9af`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `bit201` | New 2.01 bpw EXLR8 weights (`0.25288` KL vs BF16, `-10.6%` vs previous; no precision reduction, BF16 kept) |
| `--head-dtype` | `fp8_g128` | Native FP8 LM head (`+4.5%` C1 / `+5.1%` prose decode vs `mxfp8`) |
| `--dtype` | `:operand=bf16` | Keeps intermediate matmul operands in BF16 alongside BF16 compute/activations |
| `--kv-dtype` | `int4` | `int4_512` compressed NoPE MLA KV (`1M` resident fits inside 96 GB; `1M` FP8 KV exceeds 96 GB) |
| `--max-model-len` | `1048576` | Full native `1M` per-chat context (verified with `6/6` needles at `1,002,249` tok, `3,213.3 tok/s` prefill) |
| `--kv-cache-tokens` | `1048576` | `1M` resident INT4 KV pool with headroom for 8 slots, Vision (`glm53v`), and `1M` prefill |
| `--slots` | `8` | 8 concurrent continuous-batched slots (`276.4 tok/s` at `C=4`, `359.4 tok/s` at `C=8`) |
| `[lower].shape` (prefill) | `fast_group_index:pool_min_blocks=10`, `score_batch=256`, `tile_groups=256`, `batch:rows=2048`, `tail_fold=0`, `fast_mla_attend:kv_l1=1`, `picked_trellis_moe_prefill` (`down_acc=2`, `min_rows_per_expert=2`, `fused_cast=1`, `down_swizzle=4`, `down_pipe_w=1`, `down_btab_l1=1`), `cuda_mm_mxfp8_prefill` | Strictly lossless BF16 `sm_120` prefill tuning (`+17.2%` `1M` prefill, `+5.8%` `256K` prefill, `+4.4%` RealMark prefill floor, static 64 MiB GroupIndex scratch up to `1M`) |
| `[lower].shape` (decode/spec) | `cuda_mxfp8_decode`, `picked_trellis_decode` (incl. `rows=12..32` `atomic_mix=1`, `fc1_split_k_wide=2`, `compact_chunk=4`), `trellis_mma:splits,rows=12..32=8`, `cuda_mxfp8_verify` (incl. `evict=1`), `spec:gumbel_coupled=1`, `spec:draft_temp_cap=400` | Lossless `sm_120` decode/verify occupancy tuning + coupled Gumbel draft sampling (`+1.2%` to `+2.8%` `C=1` decode, `64.1%` RealMark accept at `T=0.8`) |
| `--spec-adaptive` | `true` | Adaptive `INT4_G32` `DFlash2` speculative decoding (lossless target output, `-568 MiB` VRAM vs BF16 draft) |
| `--guided` | `true` | Enables JSON schema / `response_format` guided decoding for coding-agent harnesses |
| `--reuse-prefix` | `true` | Host-backed landmark prefix cache reuse (`0.08–0.09 s` cached TTFT up to 256K; `99.54%` RealMark cache hit) |
| `--sampling-defaults` | `model` | Applies anti-loop defaults (`T=0.8`, `top_p=0.95`, `top_k=40`, `min_p=0.05`; `0.0%` loops across 66-arm sweep) when omitted |

## Other sizes

- Running on 2× RTX PRO 6000 or DGX Spark? See the [2× RTX PRO 6000](../../2x/exlr8-tessera/README.md), [1× DGX Spark](../../../dgx-spark/1x/exlr8-tessera/README.md), [2× DGX Spark](../../../dgx-spark/2x/exlr8-gr8/README.md), or [4× DGX Spark](../../../dgx-spark/4x/exlr8-vllm/README.md) recipes.

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.7.3` (`f06c54f9af836a3db6ce72f171008b6a52236af3`)
- Weights: [kindlingai/glm-5.3-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/v0.3) (`1d9fa2832184da76a0262f100caf67140db03bca`, `bit201`; measured on parent `8e1c3b7d`, only `bit414` and `README.md` added)
- Drafter: [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (`6cc6c481eee930a5139619ed919f78726371adbc`)

## License

Recipe files are Apache-2.0. GLM-5.3-Flash weights are licensed under MIT.
