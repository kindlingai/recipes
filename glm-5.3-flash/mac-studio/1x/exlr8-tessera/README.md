# GLM-5.3-Flash on 1× Mac Studio (Tessera Metal 4 · EXLR8 bit429 / bit248)

![Recipe Card](docs/card.png)

Dual-tier native Apple Silicon Metal 4 recipe for **Z.ai GLM-5.3-Flash (320B-A18B MoE, Vision)** from the single unified EXLR8 new-weights repository [`kindlingai/glm-5.3-flash-exlr8-k2-k3-k4`](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4) (`@8e1c3b7d`) on **1× Mac Studio** using [Tessera](https://github.com/kindlingai/tessera) (`main` `8b8a52423`, `>=0.7.2`, **zero env vars required**):

- **256 / 512 GB Mac Studio (auto-selected flagship, `bit429`):** BF16 dense layers + 4.29 bpw routed experts (inherited weights-bundle KL **`0.04394`** 32-row / **`0.04313`** 64-row vs native BF16), full **`1M` (`1,048,576`) per-chat context**, **`2M` (`2,097,152`) pooled BF16 KV across `8` slots**, native MXFP8 adaptive **DFlash2**, guided decoding, landmark prefix caching, and **Vision (`glm53v`)** (`212.92 GB` / `198.29 GiB` total Metal need; `+44.78 GB` headroom inside the 240 GiB Metal working set on a 256 GB Mac Studio).
- **128 GB Mac Studio (default fallback, `bit248`):** MXFP8 dense layers + K6 shared experts + 2.48 bpw routed experts (inherited weights-bundle KL **`0.16886`** 32-row / **`0.16505`** 64-row vs native BF16), full **`1M` (`1,048,576`) per-chat context**, **`1M` (`1,048,576`) pooled INT4 NoPE MLA KV across `8` slots**, native MXFP8 adaptive **DFlash2**, guided decoding, landmark prefix caching, and **Vision (`glm53v`)** (`116.83 GB` / `108.81 GiB` total Metal need via `tesserax size`, sized for a 128 GB Mac Studio; benchmarked on 256 GB hardware with `--profile bit248`).

## Results

Measured 2026-12-12 on 1× Mac Studio (Apple M5 Ultra, `applegpu_g17d`, 80 GPU cores, Metal 4, 256 GB unified RAM / 240 GiB Metal working set, macOS 27.2) on `kindlingai/tessera` `main` **`8b8a52423`** using `bench.py --effort low` and official [RealMark](https://github.com/kindlingai/realmark) (`957f600d`, `--lanes 1 2 4 --probe`, server-default temperature, `default_reasoning_effort = "low"`):

### Dual-Tier Summary (`@8e1c3b7d`)

| Metric | **`bit429` (256/512 GB Auto)** | **`bit248` (128 GB Default)** |
|---|---:|---:|
| **Weights + KV + Scratch (`tesserax size`)** | `212.92 GB` (`198.29 GiB`) | `116.83 GB` (`108.81 GiB`) |
| **KV Pool / Max Context / Slots** | `2M` BF16 KV · `1M` ctx · `8` slots | `1M` INT4 KV · `1M` ctx · `8` slots |
| **Full-Vocab KL vs BF16 (inherited bundle)** | **`0.04394`** (32r) / **`0.04313`** (64r) | **`0.16886`** (32r) / **`0.16505`** (64r) |
| **Decode (`C=1`, code / prose / structured)** | **`100.8` / `56.0` / `123.6` tok/s** | **`95.0` / `57.2` / `120.8` tok/s** |
| **Decode Extra (`C=1`, counting)** | `118.1 tok/s` | `121.7 tok/s` |
| **Concurrency (`C=1 / 2 / 4 / 8` agg)** | **`73.6` / `88.2` / `92.9` / `126.6` tok/s** | **`74.2` / `91.6` / `99.0` / `123.7` tok/s** |
| **Cold Prefill (`8K / 32K / 128K`)** | `932` / `776` / `742 tok/s` | `1,059` / `1,008` / `954 tok/s` |
| **Cached TTFT (`8K / 32K / 128K`)** | **`0.27 s` / `0.35 s` / `0.38 s`** | **`0.27 s` / `0.29 s` / `0.45 s`** |
| **Official RealMark (`C=1,2,4` RIPAL)** | **`1,617.9` (`C+`)** (`C=4` `1,722.6` / `87.6% B+`) | **`1,570.8` (`B`)** (`C=4` `1,651.7` / `91.3% A-`) |
| **RealMark Prefix Cache / Spec Accept** | `96.48%` / `69.8%` (`48/48`, `0` errors) | `96.39%` / `67.9%` (`48/48`, `0` errors) |
| **128K Needle / Count-200 / Vision (`glm53v`)** | PASS (`130,952` tok) · `3/3` · `3/3` | PASS (`131,294` tok) · `3/3` · `3/3` |
| **Coding-Agent Harness & Stability** | **`110/110` (`100%`)** tasks OK · 5m `C=2` soak PASS | **`33/33` PASS** (`raw:all`) · `0.0%` loop sweep |

### Official RealMark (`C=1, 2, 4`)

- **`bit429` (256/512 GB Auto):** Overall **`1,617.9` (`C+`)** — `C=1` `1,462.3` (`55.0 t/s`, `95K`, `16/16`, `76.6% C`, `98.06%` cache); `C=2` `1,681.3` (`64.9 t/s` agg, `164K`, `16/16`, `75.1% C`, `96.67%` cache); `C=4` **`1,722.6`** (`74.6 t/s` agg, `306K`, `16/16`, **`87.6% B+`**, `95.20%` cache); `1,115 t/s + 0.22 s` C=1 prefill floor; `0` API errors.
- **`bit248` (128 GB Default):** Overall **`1,570.8` (`B`)** — `C=1` `1,388.2` (`50.4 t/s`, `96K`, `16/16`, `79.9% C+`, `98.08%` cache); `C=2` **`1,690.3`** (`65.0 t/s` agg, `167K`, `16/16`, **`87.9% B+`**, `96.73%` cache); `C=4` `1,651.7` (`66.5 t/s` agg, `305K`, `16/16`, **`91.3% A-`**, `94.78%` cache); `1,026 t/s + 0.23 s` C=1 prefill floor; `0` API errors.

### Quality, Harnesses & Peer Comparison

- **Sampling & Harnesses:** 11-arm unguided `sampling-sweep.py` (`--preset quick`) on `bit248` hit `0.0%` repetition loops, `0.0%` truncation, `0.0%` unclosed `<think>`, and `95.8%` pass (tied best composite `0.9146`, unguided JSON `83.3%` vs `95%` sweep gate) at the locked `T=0.8, top_p=0.95, top_k=40, min_p=0.05`. Under `macos-sandbox-exec`, `bit429` completed **`110/110` (`100%`)** harness tasks (`raw:all` `33/33 PASS`, `pi:all` `33/33 PASS`, `claude-code` `11/11 PASS`, `codex` / `opencode` / `hermes` `11/11` tasks OK with client-side `telemetry_egress_attempt` blocked by the OS sandbox and 1 model-side missing `pattern` arg on `hermes/parallel_inspect` turn 1 that recovered cleanly), and passed a 5-minute `C=2` multi-turn soak (`76/76` turns, `19,456` tok, `0` errors, `0` loops, `0` new swap).
- **Same-Machine Comparison (Apple M5 Ultra 256 GB, `bench.py --effort low`):**
  - vs. **Popular MLX 4-bit MTP Recipe:** `bit429` is faster on code (`100.8` vs `49.1 tok/s`, **`2.05×`**), structured (`123.6` vs `62.5 tok/s`, **`1.98×`**), counting (`118.1` vs `50.2 tok/s`, **`2.35×`**), concurrency (`C=1` `73.6` vs `29.5`; `C=8` `126.6` vs `46.2 tok/s`, **`2.74×`**), and `8K` cold prefill (`932` vs `708 tok/s`, **`1.32×`**), while the MLX 4-bit recipe is faster on prose (`81.0` vs `56.0 tok/s`) and `32K` cold prefill (`1,324` vs `776 tok/s`).
  - vs. **Popular MLX 2-bit MTP Recipe:** the MLX 2-bit recipe is faster on decode (`111.1` code, `87.5` prose, `125.0` structured, `123.4` counting tok/s), concurrency (`C=1/2/4/8` = `99.1 / 132.6 / 145.2 / 144.1 tok/s`), and cold prefill (`1,768 / 1,822 / 1,747 tok/s` at `8K/32K/128K`), while `bit248` (`2.48 bpw` + MXFP8 dense) and `bit429` (`4.29 bpw` + BF16 dense) trade raw low-bit speed for higher-precision EXLR8 weights (`0.16886` / `0.04394` inherited bundle KL vs native BF16), full `1M` context (`1M` INT4 / `2M` BF16 KV), Vision (`glm53v`), guided decoding, and verified coding-agent harness compatibility.
  - vs. **Popular GGUF Q4 Recipe:** `bit429` is **`1.6×` to `3.7×`** faster on decode (`100.8 / 56.0 / 123.6` vs `35.4 / 34.7 / 33.4 tok/s` for code / prose / structured; `C=8` `126.6` vs `100.1 tok/s`) and **`1.5–1.7×`** faster on cold prefill (`932 / 776 / 742` vs `539 / 521 / 479 tok/s` at `8K/32K/128K`).

## Quickstart

1. Install **Tessera** (`tesserax >= 0.7.2`, or build `kindlingai/tessera` `main >= 8b8a52423`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Raise macOS file-descriptor limit and launch directly with the pinned recipe (`tesserax` auto-selects `bit429` on `>= 200 GiB` Macs and `bit248` on `128 GB` Macs, downloading only the required shards anonymously from Hugging Face with zero `HF_TOKEN` required):

```bash
ulimit -n 65536
tesserax --recipe recipe.toml serve --host 0.0.0.0 --port 8100
```

To explicitly force a tier on a 256/512 GB Mac Studio:

```bash
# Force the 128 GB tier (bit248, 1M INT4 KV)
tesserax --recipe recipe.toml --profile bit248 serve --host 0.0.0.0 --port 8100

# Force the 256/512 GB flagship tier (bit429, 2M BF16 KV)
tesserax --recipe recipe.toml --profile bit429 serve --host 0.0.0.0 --port 8100
```

## What you need

- **1× Mac Studio (Apple Silicon, Metal 4, macOS 27.2+):**
  - **256 GB or 512 GB unified RAM** for auto-selected `bit429` (`212.92 GB` / `198.29 GiB` total Metal need including `2M` BF16 KV, `8` slots, Vision, and native MXFP8 DFlash2)
  - **128 GB unified RAM** for default `bit248` (`116.83 GB` / `108.81 GiB` total Metal need via `tesserax size` including `1M` INT4 KV, `8` slots, Vision, and native MXFP8 DFlash2; sized for 128 GB Mac Studio, benchmarked on 256 GB hardware with `--profile bit248`)
- **~300 GB free NVMe** (`bit248` selective HF cache) or **~380 GB free NVMe** (`bit429` selective HF cache) + DFlash2
- **Tessera** (`tesserax >= 0.7.2`, verified on `kindlingai/tessera` `main` `8b8a52423`)

## Settings

| Flag / Setting | `bit429` (256/512 GB Auto) | `bit248` (128 GB Default) | Purpose |
|---|---|---|---|
| `--manifest` | `bit429` | `bit248` | Unified EXLR8 new-weights tier (`0.04394` vs `0.16886` 32r KL vs BF16) |
| `[lower] compute` | `bf16` | `bf16` | Native Metal 4 BF16 compute (`barred = ["lanes_bf16"]`) |
| `--head-dtype` | `fp8_g128` | `fp8_g128` | Compact FP8 LM head with full output quality |
| `--kv-dtype` | `bf16` | `int4` | Lossless BF16 MLA KV on 256 GB; compact INT4 NoPE MLA KV on 128 GB |
| `--max-model-len` | `1048576` | `1048576` | Full native `1M` per-chat context |
| `--kv-cache-tokens` | `2097152` | `1048576` | `2M` pooled KV on 256 GB / `1M` pooled KV on 128 GB |
| `--slots` | `8` | `8` | 8 concurrent continuous-batched slots |
| `--max-batch-rows` | `4096` | `2048` | Full prefill batch width on 256 GB; halves scratch on 128 GB |
| `--spec-adaptive` | `true` | `true` | Native MXFP8 `DFlash2` adaptive speculation (uses PR #3062 MXFP8 Metal 4 kernels) |
| `--guided` | `true` | `true` | JSON schema / `response_format` guided decoding for coding agents |
| `--reuse-prefix` | `true` | `true` | Landmark prefix cache reuse (`0.27–0.45 s` cached TTFT up to 128K; `96.4%` RealMark hits) |
| `--default-reasoning-effort` | `low` | `low` | Concise thinking budget for fast interactive turnaround |
| `--sampling-defaults` | `model` | `model` | Anti-loop defaults (`T=0.8`, `top_p=0.95`, `top_k=40`, `min_p=0.05`; `0.0%` loops) |

## Other sizes

- Running on NVIDIA Blackwell GPUs? See the [1× RTX PRO 6000](../../../rtx-pro-6000/1x/exlr8-tessera/README.md), [2× RTX PRO 6000](../../../rtx-pro-6000/2x/exlr8-tessera/README.md), [1× DGX Spark](../../../dgx-spark/1x/exlr8-tessera/README.md), [2× DGX Spark](../../../dgx-spark/2x/exlr8-gr8/README.md), or [4× DGX Spark](../../../dgx-spark/4x/exlr8-vllm/README.md) recipes.

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`8b8a52423`, `>=0.7.2`)
- Weights: [kindlingai/glm-5.3-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4) (`8e1c3b7d817f294734cdd9cc013f5a8b118f27b7`, manifests `bit429` and `bit248`)
- Drafter: [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (`6cc6c481eee930a5139619ed919f78726371adbc`)

## License

Recipe files are Apache-2.0. GLM-5.3-Flash weights are licensed under MIT.
