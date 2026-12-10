# GLM-5.3-Flash on 2× RTX PRO 6000 Blackwell (Tessera · EXLR8 K4)

![Recipe Card](docs/card.png)

Native two-GPU CUDA tensor-parallel (`TP=2` over direct GPU P2P) inference for **Z.ai GLM-5.3-Flash (320B-A18B MoE)** — full **EXLR8 `k4`** (`4.00 bpw` routed + `K4` shared experts, native `FP8_G128` LM head, `BF16` compute/activations/P2P wire) on **2× NVIDIA RTX PRO 6000 Blackwell (192 GB total VRAM, 300 W stock)** with **full `1M` (`1,048,576`) per-chat context**, **`1M` pooled FP8 KV fully resident** (`16` concurrent slots, zero weight streaming), landmark prefix caching, adaptive **DFlash2** speculative decoding, and native **Vision (`glm53v`)** using [Tessera](https://github.com/kindlingai/tessera).

## Results

Measured 2026-12-09 on 2× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (`96 GB` each / `192 GB` total, `sm_120`, `300 W` stock TDP, direct GPU P2P) on stock `kindlingai/tessera` `main` (`8671a46a`, `>=0.6.8`) booted directly via `tesserax --recipe` with zero custom environment variables beyond GPU rank selection:

- **Decode (`C=1`, adaptive DFlash2):** **`301.0 tok/s`** code (`95% CI 281.7–327.0`, `60 ms` TTFT) · **`158.3 tok/s`** prose (`79 ms` TTFT) · **`365.3 tok/s`** structured (`61 ms` TTFT) · **`377.4 tok/s`** counting (`60 ms` TTFT).
- **Continuous-Batched Concurrency (mixed prompts):** **`204.9 tok/s`** (`C=1`) · **`287.4 tok/s`** (`C=2`) · **`341.4 tok/s`** (`C=3`) · **`362.0 tok/s`** (`C=4`) · **`469.8 tok/s`** (`C=8`) · **`623.0 tok/s`** (`C=16`, `0` failed).
- **Cold Prefill & Prefix Cache:** **`3,552 tok/s`** at 4K (`1.17 s` cold / **`0.06 s`** cached) · **`5,270 tok/s`** at 8K (`1.56 s` / **`0.06 s`**) · **`5,417 tok/s`** at 32K (`6.07 s` / **`0.06 s`**) · **`5,284 tok/s`** at 128K (`24.80 s` / **`0.06 s`**) · **`3,937 tok/s`** at 256K (`66.70 s` / **`0.09 s`** for `262,548` cached tokens).
- **RealMark `C=1, 2, 4`** (`reasoning_effort=low`, auto tool choice): **`2,862.3 B`** RIPAL score (`C=1` `2,545.8` `79.0% C+` · `C=2` `2,927.9` `81.9% B-` · `C=4` `3,146.2` at `304K` context / `88.9% B+`; `16/16` tasks completed per level, `C=1` prefill floor `5,811 tok/s + 0.08 s`).
- **Full-Vocab KL vs. Native BF16 (`65,504` held-out positions vs `zai-org/GLM-5.3-Flash-BF16@f9fed3bb`):**
  - Default (`FP8` KV, `BF16` wire): **`0.05824`** overall / **`0.04474`** in-mix (`92.61%` top-1, `99.67%` top-5, `PPL 2.959` vs teacher `2.925`).
  - `--profile int4-kv` (`INT4` KV, `BF16` wire): **`0.06207`** overall / **`0.04684`** in-mix (`92.47%` top-1, `99.64%` top-5, `PPL 2.975`).
  - *Why `BF16` P2P wire:* `--sum-wire fp8` degraded overall 2K KL by `+0.00654` (`0.05824 -> 0.06478`), so the recipe keeps lossless `BF16` all-reduce wire.
- **Long-Context, Vision & Agent Verification:**
  - **`1M` 6-Needle Recall (`1,002,249` tokens, 6 needles across 10%–90% depth):** **`6/6` PASS** (exact JSON recall, **`54.1 tok/s`** decode at 1M context, `760.8 tok/s` prefill).
  - **128K Needle & Stability:** 128K needle (`130,913` tok) **PASS**, smoke `14/14` **PASS**, count-to-200 `3/3` **PASS**, prefix cache `423/424` **PASS**, `0` suspect replies.
  - **Vision Parity (`glm53v` TP=2):** **`3/3` PASS** (OCR badge, color geometry, bar-chart reading).
  - **Multi-turn Coding-Agent Eval (`33` tasks, `C=4`, `T=0.0`):** `14/33` (`42.4%`) overall at `66.5 tok/s` effective (`3/3` `100%` long-context bug-hunt across `1.53M` prompt tokens, `6/6` `100%` agent stress, `0/34` `0.0%` patch apply failures, `0.97%` tool JSON error rate).
  - **Core 6 Agent Harnesses (`48` zero-telemetry runs):** **`48/48` (`100%`) tasks completed** across `raw` (`6/6` PASS), `pi` across all 3 wire protocols (`18/18` PASS), `claude-code` (`6/6` PASS), `codex` (`6/6` completed), `opencode` (`6/6` completed), and `hermes` (`6/6` completed).
- **Memory & Headroom:** `87,918 / 89,376 MiB` post-boot (`9.11 / 7.69 GiB` free) -> `92,880 / 93,956 MiB` peak (`4.27 / 3.22 GiB` free) across all 48 harness runs + `1,002,249`-token 6-needle recall on a single server boot (zero OOMs, zero weight streaming).

![Performance and KL Overview](docs/performance-overview.png)

## Quickstart

1. Install **Tessera** (`kindlingai/tessera` `main` `8671a46a+` / `>=0.6.8`) and clone this recipe:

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
# 2M (2,097,152) pooled INT4 KV cache (same 1M per-chat context, 2x resident KV capacity)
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
- **~160 GB** free NVMe for `k4` weights (`dense/` + `index` + `k4` files) + DFlash2 (`~2 GB`)
- **Tessera** `>=0.6.8` (`kindlingai/tessera` `main` `8671a46a+`)

## Settings

| `recipe.toml` key | Value | Purpose |
|---|---|---|
| `manifest` | `k4` | Full 4.00 bpw EXLR8 routed + K4 shared experts (`0.05824` overall / `0.04474` in-mix KL) |
| `head_dtype` | `fp8_g128` | Native FP8_G128 LM head (zero extra head quantization loss) |
| `dtype` / `[lower].compute` / `[lower.pins].activations` | `:operand=bf16` / `bf16` / `bf16` | BF16 compute operands and activations |
| `moe` / `sums` / `sum_wire` | `tp` / `p2p` / `bf16` | TP=2 over direct GPU P2P with lossless BF16 collective wire |
| `kv_dtype` | `fp8` | High-precision FP8 NoPE MLA KV (`--profile int4-kv` switches to `int4` for 2M pool) |
| `max_model_len` | `1048576` | Full native `1M` per-chat context (verified `6/6` at `1,002,249` tokens) |
| `kv_cache_tokens` | `1048576` | `1M` resident FP8 KV pool (`3.22 GiB` free at peak 1M context; `2,097,152` on `--profile int4-kv`) |
| `slots` | `16` | Up to 16 concurrent continuous-batched requests (`623.0 tok/s` at `C=16`) |
| `spec_adaptive` | `true` | Adaptive `DFlash2` speculative decoding (`--profile fast` quantizes drafter to `int4_all`) |
| `reuse_prefix` | `true` | Landmark prefix caching (`0.06–0.09 s` cached TTFT up to 256K) |
| `default_reasoning_effort` | `low` | Responsive default reasoning effort; callers can override per request |
| `sampling_defaults` | `model` | Applies verified anti-loop defaults (`T=0.6`, `top_p=0.95`, `top_k=20`, `min_p=0.1`) |
| `[lower].shape` | `ranks:own_rows=32`, `fast_group_index:pool_min_blocks=8`, `p2p_sum:{grid=64,collect_grid=64,threads=512}` | Tuned Blackwell TP=2 P2P and MoE routing shapes (`+25%` at `C=4`, `+23%–33%` on `PF4K/8K`) |

## Profiles

| Profile | KV Cache | Decode (Code / Prose) | C=16 Aggregate | Cold Prefill (32K / 128K / 256K) | 2K Full-Vocab KL (Overall / In-mix) |
|---|---|---|---|---|---|
| Default (`fp8` KV) | `1M` (`1,048,576`) FP8 | **`301.0` / `158.3`** tok/s | **`623.0`** tok/s | **`5,417` / `5,284` / `3,937`** tok/s | **`0.05824` / `0.04474`** (`92.61%` top-1) |
| `--profile int4-kv` | `2M` (`2,097,152`) INT4 | **`302.1` / `157.2`** tok/s | **`609.6`** tok/s | **`5,531` / `5,162` / `3,893`** tok/s | **`0.06207` / `0.04684`** (`92.47%` top-1) |
| `--profile fast` | `1M` (`1,048,576`) FP8 + INT4 DFlash2 | `294.9` / `159.3` tok/s | — | — | Lossless target (`0.05824` / `0.04474`, `-566 MiB` VRAM) |

## Other sizes

- Running on a single RTX PRO 6000 (96 GB)? See the [1× RTX PRO 6000](../1x/exlr8-tessera/README.md) recipe (`bit201-k4sh`, `1.31M` INT4 KV).
- Running on NVIDIA DGX Spark (GB10)? See the [1× DGX Spark](../../../dgx-spark/1x/exlr8-tessera/README.md) or [2× DGX Spark](../../../dgx-spark/2x/exlr8-gr8/README.md) recipes.

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `glm-5.3-flash-exlr8-tessera-2x-rtx-pro-6000` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`8671a46a` / `>=0.6.8`, including PRs [#2697](https://github.com/kindlingai/tessera/pull/2697), [#2738](https://github.com/kindlingai/tessera/pull/2738), [#2741](https://github.com/kindlingai/tessera/pull/2741), [#2742](https://github.com/kindlingai/tessera/pull/2742), [#2743](https://github.com/kindlingai/tessera/pull/2743))
- Weights: [kindlingai/glm-5.3-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4) (`ed2df048741ed387a9be5d43723057c843a3bcfd`)
- Drafter: [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (`6cc6c481eee930a5139619ed919f78726371adbc`)

## License

Recipe files are Apache-2.0. GLM-5.3-Flash weights are licensed under MIT.
