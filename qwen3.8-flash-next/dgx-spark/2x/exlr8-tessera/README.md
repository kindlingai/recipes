# Qwen3.8-Flash-Next on 2× DGX Spark TP=2 (Tessera · EXLR8 bit300 · 1M Context)

![Recipe Card](docs/card.png)

> **Release note:** This recipe targets the upcoming [Tessera](https://github.com/kindlingai/tessera) release (once the remaining Qwen 3.8 PRs merge). For Tessera `v0.4.15`, use the previous `v0.4.15` recipe revision on `main` with `drafter/dflash.q4_0.pack`.

Native tensor-parallel (`TP=2`) inference for **Qwen3.8-Flash-Next (EXLR8 `bit300`)** across **two NVIDIA DGX Sparks (256 GB unified memory total, 200 GbE RoCE)** using [Tessera](https://github.com/kindlingai/tessera) with full **1M-token single-request context (`1,048,576`)**, **7.86M pooled FP8 KV tokens across 30 slots**, and the **`bit300`-tuned DFlash2 drafter**.

## Results

![Qwen 3.8 Flash 1M Context Launch Hero](docs/qwen38-tp2-launch-hero.png)

- **1M-Context Needle-in-a-Haystack:** **`3/3 PASS`** at 50% depth with 100% cold prefill — 262K (`264,627` tok @ `3,642 tok/s` prefill / `46.4 tok/s` decode), 524K (`529,101` tok @ `2,834 tok/s` / `42.7 tok/s`), and **1M (`1,009,018` tok @ `2,030 tok/s` prefill / `46.8 tok/s` decode)**.
- **Cold Prefill (`8K / 32K / 128K`):** **`4,031 / 4,337 / 4,133 tok/s`** (**`+33.2% / +38.0% / +39.0%`** faster than `gr8 v1.2.0`; cached TTFT **`110.9 / 132.6 / 256.7 ms`**).
- **Single-Stream Decode (`gr8 bench/bench.py`, 3 runs, 0 failures):** Code **`156.3 tok/s`** (`+23.3%`), Structured **`212.7 tok/s`** (`+57.5%`), Counting **`220.8 tok/s`** (`+62.6%`), Prose `79.7 tok/s` (`-10.7%`).
- **Mixed Concurrency (`C=1 / 2 / 4 / 8`):** **`111.6 / 170.7 / 207.7 / 268.7 tok/s`** aggregate — wins at every concurrency level (`+5.6%` to `+13.2%` vs `gr8 v1.2.0`), with `400.1–416.8 tok/s` sustained (`614–640 tok/s` peak) on shallow `C=8` bursts.
- **128K Deep-Context Decode:** **`71.6 tok/s`** (**`1.93×`** vs `gr8 v1.2.0` `37.2 tok/s`).
- **Capacity & Boot:** **`1,048,576`** max single context (`4×` vs `gr8`), **`7,864,320`** pooled FP8 KV tokens across `30` slots (dynamically serving e.g. `7× 1M`, `15× 500K`, or `30× 256K`), booting ready in **`53.6 s` cold** (`13.4 s` load) / **`47.9 s` warm** (`11.2 s` load).

![Qwen 3.8 Flash 1M Context Speed Sheet](docs/qwen38-tp2-speed-sheet.png)

![Qwen 3.8 Flash Tessera vs gr8 v1.2.0](docs/qwen38-tp2-vs-baseline.png)

### Benchmark Summary (`gr8 bench/bench.py`, 3 Runs)

| Metric | `gr8 v1.2.0` (`bit300`, 256K cap, 8 slots) | Tessera (`bit300`, 1M ctx, 7.86M KV, 30 slots) | Delta |
|---|---:|---:|---:|
| **Decode — Code** | `126.8 tok/s` | **`156.3 tok/s`** | **`+23.3%`** |
| **Decode — Structured** | `135.1 tok/s` | **`212.7 tok/s`** | **`+57.5%`** |
| **Decode — Counting** | `135.8 tok/s` | **`220.8 tok/s`** | **`+62.6%`** |
| **Decode — Prose** | `89.2 tok/s` | `79.7 tok/s` | `-10.7%` |
| **Decode @ 128K Context** | `37.2 tok/s` | **`71.6 tok/s`** | **`1.93×`** |
| **Mixed Concurrency (`C=1 / 2 / 4 / 8`)** | `104.1 / 151.2 / 183.5 / 254.5` | **`111.6 / 170.7 / 207.7 / 268.7 tok/s`** | **`+5.6%` to `+13.2%`** |
| **Cold Prefill (`8K / 32K / 128K`)** | `3,027 / 3,142 / 2,973` | **`4,031 / 4,337 / 4,133 tok/s`** | **`+33.2%` to `+39.0%`** |
| **1M Needle Recall** | 256K cap | **`3/3 PASS`** (`262K / 524K / 1,009,018` tok @ `46.8 tok/s`) | **`4.0×` context** |
| **Boot Time (Cold / Warm Ready)** | — | **`53.6 s / 47.9 s`** (`13.4 s / 11.2 s` load) | — |

## Quickstart

1. Install the upcoming **Tessera** release binary on both DGX Sparks from [kindlingai/tessera](https://github.com/kindlingai/tessera/releases) once published.
2. Download [kindlingai/Qwen3.8-Flash-Next-exlr8](https://huggingface.co/kindlingai/Qwen3.8-Flash-Next-exlr8) (including `drafter/dflash2-bit300-exlr8/`) onto both nodes:

```bash
huggingface-cli download kindlingai/Qwen3.8-Flash-Next-exlr8 \
  --revision e5652b2880d380a31c007328292e89aacbd63415 \
  --local-dir ./Qwen3.8-Flash-Next-exlr8
```

3. Start rank 1 on **Node 2** and rank 0 (OpenAI-compatible API on `:8100`) on **Node 1** (replace `<NODE0_IP>`, `<NODE1_IP>`, and `<ROCE_VERBS_DEV>` with your ConnectX-7 RoCE IPs and verbs device list):

```bash
# On Node 2 (rank 1):
tessera-serve \
  --model ./Qwen3.8-Flash-Next-exlr8 \
  --manifest ./Qwen3.8-Flash-Next-exlr8/manifests/exlr8-manifest-bit300.json \
  --draft ./Qwen3.8-Flash-Next-exlr8/drafter/dflash2-bit300-exlr8 \
  --max-model-len 1048576 \
  --kv-cache-tokens 7864320 \
  --slots 30 \
  --kv-dtype fp8 \
  --max-batch-rows 2048 \
  --spec-adaptive \
  --spec-len 7 \
  --reuse-prefix \
  --sums arx \
  --sum-wire fp8 \
  --weight-dtype mxfp8 \
  --head-dtype int4_g32 \
  --dtype :operand=bf16 \
  --dtype :store=bf16 \
  --shape fast_qsa:fp8_score=1 \
  --peers <NODE0_IP>:29500,<NODE1_IP>:29500 \
  --verbs <ROCE_VERBS_DEV> \
  --rank 1

# On Node 1 (rank 0, serves OpenAI API on :8100):
tessera-serve \
  --model ./Qwen3.8-Flash-Next-exlr8 \
  --manifest ./Qwen3.8-Flash-Next-exlr8/manifests/exlr8-manifest-bit300.json \
  --draft ./Qwen3.8-Flash-Next-exlr8/drafter/dflash2-bit300-exlr8 \
  --max-model-len 1048576 \
  --kv-cache-tokens 7864320 \
  --slots 30 \
  --kv-dtype fp8 \
  --max-batch-rows 2048 \
  --spec-adaptive \
  --spec-len 7 \
  --reuse-prefix \
  --sums arx \
  --sum-wire fp8 \
  --weight-dtype mxfp8 \
  --head-dtype int4_g32 \
  --dtype :operand=bf16 \
  --dtype :store=bf16 \
  --shape fast_qsa:fp8_score=1 \
  --peers <NODE0_IP>:29500,<NODE1_IP>:29500 \
  --verbs <ROCE_VERBS_DEV> \
  --rank 0 \
  --host 0.0.0.0 --port 8100
```

## What you need

- **2× NVIDIA DGX Spark (GB10, 128 GB each, 256 GB total)** linked over ConnectX-7 200 GbE RoCE
- **~66 GB** free NVMe per node for EXLR8 `bit300` weights + `bit300`-tuned DFlash2 drafter (`~494 MB`)
- **Upcoming Tessera release** (`kindlingai/tessera`, pending merge of the remaining Qwen 3.8 PRs)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--max-model-len` | `1048576` | Full 1M-token single-request context |
| `--kv-cache-tokens` | `7864320` | 7.86M pooled FP8 KV tokens across slots (`7× 1M`, `15× 500K`, `30× 256K`) |
| `--slots` | `30` | Up to 30 concurrent request slots |
| `--kv-dtype` | `fp8` | FP8 KV cache |
| `--draft` | `./Qwen3.8-Flash-Next-exlr8/drafter/dflash2-bit300-exlr8` | `bit300`-tuned DFlash2 speculative drafter (`~494 MB`) |
| `--max-batch-rows` | `2048` | Prefill chunk / batch row cap |
| `--spec-adaptive --spec-len 7` | enabled (`7`) | Adaptive speculative decoding (`block_size=8`) |
| `--reuse-prefix` | enabled | Prefix KV cache reuse (`111–257 ms` cached TTFT) |
| `--sums arx --sum-wire fp8` | `arx` / `fp8` | RoCE ARX all-reduce with FP8 wire compression |
| `--weight-dtype mxfp8 --head-dtype int4_g32` | `mxfp8` / `int4_g32` | MXFP8 dense projections + INT4-g32 LM head |
| `--dtype :operand=bf16 --dtype :store=bf16` | `bf16` | BF16 activations & tensor store precision |
| `--shape fast_qsa:fp8_score=1` | enabled | FP8-scored fast QSA attention kernels (`0` runtime spills on `sm_121a`) |

## Quality

Honest, full-suite verification of EXLR8 `bit300` across frozen multi-benchmark task evals, teacher-forced KL divergence against full-precision BF16 logits, and SparkDash Quality & Tool evaluations:

### 862-Task Frozen Eval (TP=2)

| Model & Engine (TP=2) | Pooled (`862`) | HumanEval+ (`164`) | GSM8K (`250`) | MATH-500 (`250`) | GPQA Diamond (`198`) | Errors |
|---|---:|---:|---:|---:|---:|---:|
| **EXLR8 `bit300` (3.00-bit)** | **`85.61%`** (`738/862`) | **`95.12%`** (`156/164`) | `95.20%` (`238/250`) | **`91.60%`** (`229/250`) | `58.08%` (`115/198`) | `0` |
| vLLM NVFP4 (4-bit) | `86.77%` (`748/862`) | `93.90%` (`154/164`) | `97.20%` (`243/250`) | `92.40%` (`231/250`) | `60.61%` (`120/198`) | `0` |
| TensorFold v1.3.7 NVFP4 (4-bit) | `87.12%` (`751/862`) | `95.12%` (`156/164`) | `96.00%` (`240/250`) | `91.60%` (`229/250`) | `63.64%` (`126/198`) | `0` |

*Paired McNemar test vs vLLM NVFP4 TP=2: `-1.16 pp`, `p = 0.193` (not statistically significant; `94.4%` task agreement). EXLR8 `bit300` matches or exceeds 4-bit NVFP4 on HumanEval+ (`95.12%`) and MATH-500 (`91.60%`) while using 25% fewer bits per expert weight (`bit300` TP=1 anchor: `86.31%` pooled).*

### Teacher-Forced KL Divergence vs Full-Precision BF16 Reference

| Passage | EXLR8 `bit300` (3.00-bit) | NVIDIA NVFP4 (4-bit) | Comparison |
|---|---:|---:|---|
| **`code`** (`1,495` tok) | **`0.1081`** (`91.04%` top-1) | `0.1428` (`91.24%` top-1) | **`1.32×` lower KL** |
| **`long4k`** (`4,096` tok, crosses 2K sparse indexer) | **`0.1721`** (`89.01%` top-1) | `0.3124` (`86.89%` top-1) | **`1.82×` lower KL** |
| **`short`** (`65` tok) | `0.0685` (`93.85%` top-1) | **`0.0168`** (`98.46%` top-1) | NVFP4 lower on 65-tok prefix |

### SparkDash Quality v2 & Tool Eval (TP=1 `bit300`)

- **SparkDash Quality v2 (`1,238` items, 0 errors):** **`98.3%`** overall (`95% CI [97.7%, 98.9%]`) — QA `100%` (`150/150`), Reasoning `100%` (`200/200`), Arithmetic `99.0%` (`198/200`), Tracking `100%` scored (`161/161`), GSM8K `100%` scored (`187/187`), MMLU-Pro `90.8%` scored (`238/262`).
- **SparkDash Tool Eval (`regular`, `69` scenarios, 0 safety warnings):** **`88/100`** (`★★★★ Good`, `57` pass / `8` partial / `4` fail; `100%` across Tool Selection, Parameter Precision, Multi-Step Chains, Restraint & Refusal, Error Recovery, Structured Reasoning, Instruction Following, Code Patterns, and Creative Composition).

## Other sizes

- Running on a single Spark? See the [1× DGX Spark Tessera recipe](../../1x/exlr8-tessera/README.md).
- Looking for the Docker/gr8 variant? See [2× DGX Spark exlr8-gr8](../exlr8-gr8/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) — pending upcoming release (awaits merge of remaining Qwen 3.8 PRs; exact tag and commit will be pinned upon release)
- Weights: [kindlingai/Qwen3.8-Flash-Next-exlr8](https://huggingface.co/kindlingai/Qwen3.8-Flash-Next-exlr8) (`e5652b2880d380a31c007328292e89aacbd63415`, includes `drafter/dflash2-bit300-exlr8/`)

## License

Apache-2.0. Model weights remain subject to their upstream license.
