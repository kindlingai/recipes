# GLM-5.3-Flash on 1× Mac Studio (Tessera Metal 4 · EXLR8 bit349 / bit248 / bit429)

![Recipe Card](docs/card.png)

Three-tier native Apple Silicon Metal 4 recipe for **Z.ai GLM-5.3-Flash (320B-A18B MoE, Vision)** from the single unified EXLR8 new-weights repository [`kindlingai/glm-5.3-flash-exlr8-k2-k3-k4`](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/v0.3) (`@1d9fa283`) on **1× Mac Studio** using [Tessera](https://github.com/kindlingai/tessera) (`main` `f6989493c`, `>=0.7.4`, **zero env vars required**):

- **256 GB Mac Studio (auto-selected flagship, `bit349`):** MXFP8 dense layers + K6 shared experts + 3.49 bpw routed experts (inherited weights-bundle KL **`0.06992`** 32-row FP8-KV reference vs native BF16; BF16 KV not separately measured), full **`1M` (`1,048,576`) per-chat context**, **`2M` (`2,097,152`) pooled BF16 KV across `8` slots**, native MXFP8 adaptive **DFlash2**, guided decoding, landmark prefix caching, and **Vision (`glm53v`)** (`177.42 GB` / `165.24 GiB` total Metal need; **`+80.28 GB` / `+74.76 GiB` headroom** inside the 240 GiB Metal working set on a 256 GB Mac Studio).
- **128 GB Mac Studio (default fallback, `bit248`):** MXFP8 dense layers + K6 shared experts + 2.48 bpw routed experts (inherited weights-bundle KL **`0.16886`** 32-row / **`0.16505`** 64-row vs native BF16), full **`1M` (`1,048,576`) per-chat context**, **`1M` (`1,048,576`) pooled INT4 NoPE MLA KV across `8` slots**, native MXFP8 adaptive **DFlash2**, guided decoding, landmark prefix caching, and **Vision (`glm53v`)** (`116.83 GB` / `108.81 GiB` total Metal need via `tesserax size`, sized for a 128 GB Mac Studio; benchmarked on 256 GB hardware with `--profile bit248`).
- **512 GB Mac Studio (auto-selected flagship, `bit429`):** BF16 dense layers + 4.29 bpw routed experts (inherited weights-bundle KL **`0.04394`** 32-row / **`0.04313`** 64-row vs native BF16), full **`1M` (`1,048,576`) per-chat context**, **`2M` (`2,097,152`) pooled BF16 KV across `8` slots**, `max_batch_rows = 4096`, native MXFP8 adaptive **DFlash2**, guided decoding, landmark prefix caching, and **Vision (`glm53v`)** (`212.92 GB` / `198.29 GiB` total Metal need; auto-selected on `>= 384 GiB` host RAM / `>= 320 GiB` Metal working set).

## Results

`bit349` and `bit248` were measured 2026-12-12 on 1× Mac Studio (Apple M5 Ultra, `applegpu_g17d`, 80 GPU cores, Metal 4, 256 GB unified RAM / 240 GiB Metal working set, macOS 27.2) on `kindlingai/tessera` `main` **`f6989493c`** (included in `v0.7.4`, containing merged Metal 4 PRs `#3101`, `#3103`, `#3106`, `#3117`, `#3120`) using `bench.py --effort low` and official [RealMark](https://github.com/kindlingai/realmark) (`957f600d`, `--lanes 1 2 4 --probe`, server-default temperature, `default_reasoning_effort = "low"`). The 512 GB `bit429` tier retains its verified `8b8a52423` baseline measurements from the same M5 Ultra host.

### Three-Tier Summary (`@8e1c3b7d`)

| Metric | **`bit349` (256 GB Auto)** | **`bit248` (128 GB Default)** | **`bit429` (512 GB Auto)\*** |
|---|---:|---:|---:|
| **Weights + KV + Scratch (`tesserax size`)** | `177.42 GB` (`165.24 GiB`) | `116.83 GB` (`108.81 GiB`) | `212.92 GB` (`198.29 GiB`) |
| **KV Pool / Max Context / Slots** | `2M` BF16 KV · `1M` ctx · `8` slots | `1M` INT4 KV · `1M` ctx · `8` slots | `2M` BF16 KV · `1M` ctx · `8` slots |
| **Full-Vocab KL vs BF16 (inherited bundle)** | **`0.06992`** (32r) | **`0.16886`** (32r) / **`0.16505`** (64r) | **`0.04394`** (32r) / **`0.04313`** (64r) |
| **Decode (`C=1`, code / prose / structured)** | **`98.8` / `54.9` / `122.9` tok/s** | **`101.3` / `58.0` / `126.9` tok/s** | `100.8` / `56.0` / `123.6` tok/s |
| **Decode Extra (`C=1`, counting)** | **`128.2 tok/s`** | **`126.9 tok/s`** | `118.1 tok/s` |
| **Concurrency (`C=1 / 2 / 4 / 8` agg)** | **`74.1` / `95.6` / `111.8` / `138.3` tok/s** | **`73.2` / `96.1` / `104.3` / `136.4` tok/s** | `73.6` / `88.2` / `92.9` / `126.6` tok/s |
| **Cold Prefill (`8K / 32K / 128K`)** | **`1,133` / `1,120` / `1,014` tok/s** | **`1,118` / `1,155` / `1,062` tok/s** | `932` / `776` / `742` tok/s |
| **Cached TTFT (`8K / 32K / 128K`)** | **`0.24 s` / `0.25 s` / `0.27 s`** | **`0.23 s` / `0.24 s` / `0.33 s`** | `0.27 s` / `0.35 s` / `0.38 s` |
| **Official RealMark (`C=1,2,4` RIPAL)** | **`1,633.0` (`B`)** (`C=4` **`1,829.2`** / `88.7% B+`) | **`1,640.7` (`B`)** (`C=4` **`1,823.7`** / `84.5% B`) | `1,617.9` (`C+`) (`C=4` `1,722.6` / `87.6% B+`) |
| **RealMark Prefix Cache / Spec Accept** | `96.45%` / `67.5%` (`48/48`, `0` errors) | `96.46%` / `67.5%` (`48/48`, `0` errors) | `96.48%` / `69.8%` (`48/48`, `0` errors) |
| **128K Needle / Count-200 / Vision (`glm53v`)** | PASS (`131,301` tok) · `3/3` · `3/3` | PASS (`131,200` tok) · `3/3` · `3/3` | PASS (`130,952` tok) · `3/3` · `3/3` |
| **Coding-Agent Harness & Stability** | **`110/110` (`100%`)** tasks OK · 5m `C=2` soak PASS | **`33/33` PASS** (`raw:all`) | `110/110` (`100%`) tasks OK · 5m `C=2` soak PASS |

\*`bit429` retains verified baseline measurements from `kindlingai/tessera` `main` `8b8a52423` (prior to Metal 4 PRs `#3101`–`#3120`); `bit349` and `bit248` were measured on `main` `f6989493c`.

### Official RealMark (`C=1, 2, 4`)

- **`bit349` (256 GB Auto, `f6989493c`):** Overall **`1,633.0` (`B`)** — `C=1` `1,461.1` (`54.4 t/s`, `95K`, `16/16`, `79% C+`, `98.07%` cache); `C=2` `1,629.3` (`66.6 t/s` agg, `166K`, `16/16`, **`87.5% B+`**, `96.86%` cache); `C=4` **`1,829.2`** (`77.9 t/s` agg, `305K`, `16/16`, **`88.7% B+`**, `94.81%` cache); `1,139 t/s + 0.21 s` C=1 prefill floor; `0` API errors.
- **`bit248` (128 GB Default, `f6989493c`):** Overall **`1,640.7` (`B`)** — `C=1` `1,504.4` (`53.8 t/s`, `98K`, `16/16`, **`85.3% B`**, `98.10%` cache); `C=2` `1,609.7` (`60.4 t/s` agg, `166K`, `16/16`, **`89.7% B+`**, `96.72%` cache); `C=4` **`1,823.7`** (`76.6 t/s` agg, `307K`, `16/16`, **`84.5% B`**, `94.93%` cache); `1,132 t/s + 0.21 s` C=1 prefill floor; `0` API errors.
- **`bit429` (512 GB Auto, `8b8a52423`):** Overall **`1,617.9` (`C+`)** — `C=1` `1,462.3` (`55.0 t/s`, `95K`, `16/16`, `76.6% C`, `98.06%` cache); `C=2` `1,681.3` (`64.9 t/s` agg, `164K`, `16/16`, `75.1% C`, `96.67%` cache); `C=4` `1,722.6` (`74.6 t/s` agg, `306K`, `16/16`, `87.6% B+`, `95.20%` cache); `1,115 t/s + 0.22 s` C=1 prefill floor; `0` API errors.

### Quality, Harnesses & Peer Comparison

![GLM-5.3-Flash 84–186 GB Quantization Comparison (Full-Vocab KL, Top-1 Match, Perplexity Delta, and Per-Domain Breakdown)](docs/kl.png)

*Full-vocab KL of the unified new weights ([`kindlingai/glm-5.3-flash-exlr8-k2-k3-k4`](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/v0.3)) vs BF16; this recipe ships `bit248` / `bit349` / `bit429` from it.*

- **Sampling & Harnesses:** Across an 11-arm unguided `sampling-sweep.py` (`--preset quick`) on `bit349`, all 11 arms hit `0.0%` repetition loops, `0.0%` truncation, `0.0%` unclosed `<think>`, and `0.0%` garbage, while all 11 arms missed the `95%` unguided JSON sweep gate (`NO PASSING PROFILE FOUND`; the locked upstream defaults `T=0.8, top_p=0.95, top_k=40, min_p=0.05` scored `87.5%` pass / `50.0%` unguided JSON / `0.7437` composite; guided JSON `response_format` smoke PASS). Under `macos-sandbox-exec` (5/6 Core 6 harnesses installed on host, `dsh` absent), `bit349` completed **`110/110` (`100%`)** harness tasks (`raw:all` `33/33 PASS`, `pi:all` `33/33 PASS`, `claude-code` `11/11 PASS`, `codex` / `opencode` / `hermes` `11/11` tasks OK with client-side `telemetry_egress_attempt` blocked by the OS sandbox and 1 model-side missing `pattern` arg on `hermes/parallel_inspect` turn 1 that recovered cleanly), and passed a 5-minute `C=2` multi-turn soak (`80/80` turns, `20,464` tok, `0` errors, `0` loops, `0` new swap, RSS delta `-3,336.2 MiB`). `bit248` passed `33/33` `raw:all` wire checks (`0` hard errors) and `3/3` Vision (`glm53v`).
- **Same-Machine Comparison (Apple M5 Ultra 256 GB, `bench.py --effort low`):**
  - vs. **Popular MLX 4-bit MTP Recipe:** `bit349` is faster on code (`98.8` vs `49.1 tok/s`, **`2.01×`**), structured (`122.9` vs `62.5 tok/s`, **`1.97×`**), counting (`128.2` vs `50.2 tok/s`, **`2.55×`**), concurrency (`C=1` `74.1` vs `29.5`; `C=8` `138.3` vs `46.2 tok/s`, **`2.99×`**), and `8K` cold prefill (`1,133` vs `708 tok/s`, **`1.60×`**), while the MLX 4-bit recipe is faster on prose (`81.0` vs `54.9 tok/s`) and `32K` cold prefill (`1,324` vs `1,120 tok/s`).
  - vs. **Popular MLX 2-bit MTP Recipe:** the MLX 2-bit recipe is faster on `code` (`111.1` vs `98.8` / `101.3 tok/s`), `prose` (`87.5` vs `54.9` / `58.0 tok/s`), concurrency (`C=1/2/4/8` = `99.1 / 132.6 / 145.2 / 144.1 tok/s`), and cold prefill (`1,768 / 1,822 / 1,747 tok/s` at `8K/32K/128K`), while both `bit349` (`128.2 tok/s`) and `bit248` (`126.9 tok/s`) beat it on `counting` (`123.4 tok/s`), and `bit248` (`126.9 tok/s`) also beats it on `structured` (`125.0 tok/s`) — while providing higher-precision EXLR8 weights (`0.16886` / `0.06992` inherited bundle KL vs native BF16), full `1M` context (`1M` INT4 / `2M` BF16 KV), Vision (`glm53v`), guided decoding, and verified coding-agent harness compatibility.
  - vs. **Popular GGUF Q4 Recipe:** `bit349` is **`1.6×` to `3.7×`** faster on decode (`98.8 / 54.9 / 122.9` vs `35.4 / 34.7 / 33.4 tok/s` for code / prose / structured; `C=8` `138.3` vs `100.1 tok/s`) and **`2.1×`** faster on cold prefill (`1,133 / 1,120 / 1,014` vs `539 / 521 / 479 tok/s` at `8K/32K/128K`).

## Quickstart

1. Install **Tessera** (`tesserax >= 0.7.4`, which includes `f6989493c` and all Metal 4 PRs `#3101`–`#3120`) and clone this recipe:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | TESSERA_VERSION=0.7.4 sh
export PATH="$HOME/.local/bin:$PATH"
git clone https://github.com/kindlingai/recipes
cd recipes/glm-5.3-flash/mac-studio/1x/exlr8-tessera
```

2. Raise macOS file-descriptor limit and launch directly with the pinned recipe (`tesserax` auto-selects `bit248` on `128 GB` Macs, `bit349` on `256 GB` Macs, and `bit429` on `512 GB` Macs, downloading only the required shards anonymously from Hugging Face with zero `HF_TOKEN` required):

```bash
ulimit -n 65536
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

To explicitly force a tier:

```bash
# Force the 128 GB tier (bit248, 1M INT4 KV)
tesserax --recipe . --profile bit248 serve --host 0.0.0.0 --port 8100

# Force the 256 GB flagship tier (bit349, 2M BF16 KV)
tesserax --recipe . --profile bit349 serve --host 0.0.0.0 --port 8100

# Force the 512 GB flagship tier (bit429, 2M BF16 KV)
tesserax --recipe . --profile bit429 serve --host 0.0.0.0 --port 8100
```

## What you need

- **1× Mac Studio (Apple Silicon, Metal 4, macOS 27.2+):**
  - **256 GB unified RAM** for auto-selected `bit349` (`177.42 GB` / `165.24 GiB` total Metal need including `2M` BF16 KV, `8` slots, Vision, and native MXFP8 DFlash2; `+80.28 GB` headroom inside the 240 GiB Metal working set)
  - **128 GB unified RAM** for default `bit248` (`116.83 GB` / `108.81 GiB` total Metal need via `tesserax size` including `1M` INT4 KV, `8` slots, Vision, and native MXFP8 DFlash2; sized for 128 GB Mac Studio, benchmarked on 256 GB hardware with `--profile bit248`)
  - **512 GB unified RAM** for auto-selected `bit429` (`212.92 GB` / `198.29 GiB` total Metal need including `2M` BF16 KV, `8` slots, `max_batch_rows = 4096`, Vision, and native MXFP8 DFlash2)
- **~300 GB free NVMe** (`bit248` or `bit349` selective HF cache) or **~380 GB free NVMe** (`bit429` selective HF cache) + DFlash2 (`2.34 GB`)
- **Tessera** (`tesserax >= 0.7.4`, verified on `kindlingai/tessera` `main` `f6989493c`)

## Settings

| Flag / Setting | `bit349` (256 GB Auto) | `bit248` (128 GB Default) | `bit429` (512 GB Auto) | Purpose |
|---|---|---|---|---|
| `--manifest` | `bit349` | `bit248` | `bit429` | Unified EXLR8 new-weights tier (`0.06992` / `0.16886` / `0.04394` 32r KL vs BF16) |
| `[lower] compute` | `bf16` | `bf16` | `bf16` | Native Metal 4 BF16 compute (`barred = ["lanes_bf16"]`) |
| `--head-dtype` | `fp8_g128` | `fp8_g128` | `fp8_g128` | Compact FP8 LM head with full output quality |
| `--kv-dtype` | `bf16` | `int4` | `bf16` | Lossless BF16 MLA KV on 256/512 GB; compact INT4 NoPE MLA KV on 128 GB |
| `--max-model-len` | `1048576` | `1048576` | `1048576` | Full native `1M` per-chat context |
| `--kv-cache-tokens` | `2097152` | `1048576` | `2097152` | `2M` pooled KV on 256/512 GB / `1M` pooled KV on 128 GB |
| `--slots` | `8` | `8` | `8` | 8 concurrent continuous-batched slots |
| `--max-batch-rows` | `2048` | `2048` | `4096` | Low-scratch prefill batch width on 128/256 GB; full 4096 rows on 512 GB |
| `--spec-adaptive` | `true` | `true` | `true` | Native MXFP8 `DFlash2` adaptive speculation (uses Metal 4 MXFP8 kernels) |
| `--guided` | `true` | `true` | `true` | JSON schema / `response_format` guided decoding for coding agents |
| `--reuse-prefix` | `true` | `true` | `true` | Landmark prefix cache reuse (`0.23–0.38 s` cached TTFT up to 128K; `96.5%` RealMark hits) |
| `--default-reasoning-effort` | `low` | `low` | `low` | Concise thinking budget for fast interactive turnaround |
| `--sampling-defaults` | `model` | `model` | `model` | Anti-loop defaults (`T=0.8`, `top_p=0.95`, `top_k=40`, `min_p=0.05`; `0.0%` loops) |

## Other sizes

- Running on NVIDIA Blackwell GPUs? See the [1× RTX PRO 6000](../../../rtx-pro-6000/1x/exlr8-tessera/README.md), [2× RTX PRO 6000](../../../rtx-pro-6000/2x/exlr8-tessera/README.md), [1× DGX Spark](../../../dgx-spark/1x/exlr8-tessera/README.md), [2× DGX Spark](../../../dgx-spark/2x/exlr8-tessera/README.md), or [4× DGX Spark](../../../dgx-spark/4x/exlr8-vllm/README.md) recipes.

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`f6989493c`, `>=0.7.4`)
- Weights: [kindlingai/glm-5.3-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/v0.3) (`1d9fa2832184da76a0262f100caf67140db03bca`, manifests `bit349`, `bit248`, and `bit429`; measured on parent `8e1c3b7d`, only `bit414` and `README.md` added)
- Drafter: [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (`6cc6c481eee930a5139619ed919f78726371adbc`)

## License

Recipe files are Apache-2.0. GLM-5.3-Flash weights are licensed under MIT.
