# Qwen4-35B-A3B on 2x NVIDIA DGX Spark (TP=2, Tessera + EXLR8 k4 + MTP-3)

![Recipe Card](docs/card.png)

Native tensor-parallel (`TP=2`) CUDA inference for **Qwen4-35B-A3B** (35B-A3B MoE, 40.96 GB host PLE n-gram table, native ViT vision encoder, and native 1M context) in EXLR8 `k4` (`4.00 bpw` `pmul1x-f16` routed experts, MXFP8 dense layers, INT4 head, BF16 operand compute) with **4M (`4x 1M`) pooled FP8 KV**, native **MTP-3** speculative decoding, and phase-aware model sampling defaults across **two NVIDIA DGX Sparks (256 GB unified memory total)** linked over dual-rail 200 GbE ConnectX-7 RoCEv2 (`--moe tp --sums arx --sum-wire fp8`) using stock [Tessera](https://github.com/kindlingai/tessera) (`v0.6.4+`).

## Results

Measured 2026-12-07 on 2x NVIDIA DGX Spark (GB10 `sm_121a`, 128 GB unified each, 256 GB total) over dual-rail 200 GbE ConnectX-7 RoCEv2 using stock `tesserax v0.6.4` (`2c2d9771ce6d298d34c3fbbe3187a43de88754a0`) booted via `tesserax --recipe` against a SHA256-verified local staged copy of the measured `2026-12-07` v4 snapshot of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` (re-pinned `2026-12-08` to weight-identical `@161790ba`; `315/315` `k4`+dense+PLE+common files verified against HF `SHA256SUMS`, `0` mismatches) with `--kernel-cache` and prewarmed PLE on both ranks (zero ad-hoc serving overrides beyond `recipe.toml`; `46.82 GB` / `43.61 GiB` per-rank unified need via `tesserax size`, `fits: true`, live `MemAvailable >= 64.82 GiB` on rank 0 / `66.67 GiB` on rank 1):

- **SparkDash Decode (`C=1`, greedy `T=0.0`, thinking OFF, 400 tokens, native MTP-3):** **`253.4 tok/s`** code (`62 ms` TTFT), **`204.6 tok/s`** structured (`16 ms` TTFT), **`182.9 tok/s`** JSON (`13 ms` TTFT), **`150.6 tok/s`** prose (`13 ms` TTFT); **`166.6 tok/s`** (`C=1`) / **`290.7 tok/s`** (`C=2`) structured at 32K context.
- **Continuous-Batched Concurrency (`0` failed streams; cumulative MTP accept across all SparkDash suites [decode, prefill, long quality, tool eval]: `70.98%` / `3.31 tok/step`):**
  - Structured: **`204.6`** (`C=1`) -> **`343.6`** (`C=2`) -> **`561.7`** (`C=4`, `101 ms` p50 TTFT) -> **`670.3 tok/s`** (`C=8`, `240 ms` p50 / `251 ms` mean TTFT)
  - JSON: **`182.9`** (`C=1`) -> **`304.8`** (`C=2`) -> **`422.0`** (`C=4`) -> **`589.7 tok/s`** (`C=8`)
  - Code: **`253.4`** (`C=1`) -> **`297.4`** (`C=2`) -> **`424.2`** (`C=4`) -> **`552.5 tok/s`** (`C=8`)
  - Prose: **`150.6`** (`C=1`) -> **`235.8`** (`C=2`) -> **`349.3`** (`C=4`) -> **`452.2 tok/s`** (`C=8`)
- **Cold Prefill (`cachedTokens=0`):** **`4,688 tok/s`** at 2K (`0.51 s`), **`4,326 tok/s`** at 8K (`1.97 s`), **`4,257 tok/s`** at 32K (`7.77 s`), **`3,991 tok/s`** at 128K (`32.91 s`).
- **Official RealMark (`C=1, 2, 4`, `--probe`, thinking OFF, server-default `T=0.7`):** **`2,505.8 B`** overall (`48/48` tasks done, `0` API errors) - `C=1`: **`2,130.7`** (`107.5 t/s` decode, 100K ctx, `75.9% C`); `C=2`: **`2,544.8`** (`160.1 t/s` agg, 174K ctx, `82.8% B-`); `C=4`: **`2,901.8`** (`205.0 t/s` agg, 322K ctx, **`93.6% A`**).
- **Quality & Agentic Verification:**
  - **SparkDash Quality v2 (greedy `T=0.0`, `C=8`, `1,238` attempted / `1,219` scored, `0` API errors):** **`97.0%`** reported score over scored items (`95% CI 96.1-97.8%`; QA `98.0%`, Reasoning `99.5%`, Arithmetic `99.5%`, State tracking `99.0%`, GSM8K `99.5%`, MMLU-Pro `86.3%`).
  - **SparkDash Tool Eval (`regular`, 69 scenarios, greedy `T=0.0`):** **`92.0 / 100` (Excellent)** (`59` pass, `9` partial, `1` fail, deployability `85.0`).
  - **Long-Context Needle Recall (`32K + 128K`):** **`100%`** (`6/6` passed, `96/96` keys found and grade correct, `0` errors).
  - **Server-Default Sampling Battery (locked TP=2 `tesserax --recipe serve`, zero sampling overrides sent, `12` unique prompts, two requests per prompt per thinking mode, no seed supplied = `48` trials):** **`47/48` (`97.9%`)** combined (`12/12` `100%` JSON, `0` loops, `0` garbage; thinking ON `23/24` [`95.8%`, `1` length truncation at `max_tokens=2048`, `24/24` returned nonempty reasoning and answer content]; thinking OFF `24/24` [`100.0%`, `0` truncations, `0/24` reasoning]; MTP-3 active `9,991/16,844` = `59.3%`).
  - **Functional, Kernel & Local-Recipe Checks:** 8K+ prefix cache **`99.45%`** hit (`11,633/11,697` tok, `3,026 ms -> 74 ms`), thinking ON/OFF toggle PASS, tool-call JSON PASS, ViT vision smoke test PASS (`'red'`), offline single-rank `tesserax --recipe check-kernels --arch sm_121 --max-spills 0` (without `--rank`/`--peers`) **`164/164`** OK with `0` spills, anonymous `tesserax --recipe size` PASS (`fits: true`), partial anonymous `tesserax --recipe fetch` (`dense/`, `experts/` `k4`, `manifests/`, configs + `2.8 GiB` PLE before WAN throttle, completed via LAN-seeded PLE from the weight-identical v4 snapshot), and local-recipe warm-cache `tesserax --recipe serve` (no `--model`, no ad-hoc flags) PASS (`17*23=391`, `11/17` accepted across 5 steps).
  - **Weight-Artifact 4-Suite Full-Vocab KL vs BF16 (reported on the pinned Hugging Face model card for EXLR8 `k4`, not measured in this TP=2 run):** `H2H 0.06138`, `WikiText 0.03335`, `Final 0.10810`, `Long-32K 0.02977`.

![RealMark C=1, 2, 4](docs/realmark.png)

![SparkDash Decode Structured](docs/sparkdash-decode-structured.png)

![SparkDash Decode Code](docs/sparkdash-decode-code.png)

![SparkDash Prefill](docs/sparkdash-prefill.png)

![SparkDash Quality v2](docs/sparkdash-quality.png)

![SparkDash Tool Eval](docs/sparkdash-tool-eval.png)

## Quickstart

1. Install **Tessera** (`v0.6.4+`) on both DGX Sparks:

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Fetch this recipe folder onto **both** DGX Sparks (once published on `main`, use `npx @kindlingai/recipe`; or clone `kindlingai/recipes` directly):

```bash
# On BOTH nodes (after recipe is published on main):
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-2x-spark && cd qwen4-35b-a3b-exlr8-tessera-2x-spark

# Or clone directly from GitHub on BOTH nodes:
git clone https://github.com/kindlingai/recipes.git && cd recipes/qwen4-35b-a3b/dgx-spark/2x/exlr8-tessera
```

3. Compact unified memory on both Sparks (recommended for optimal hugepage locality on GB10):

```bash
sudo tesserax compact-memory --force
```

4. Start **Rank 1** (worker) and **Rank 0** (coordinator serving OpenAI API on `:8100`) from the recipe directory on each node (Tessera automatically fetches the pinned Hugging Face weights; replace peer IPs and `--verbs` HCAs/GIDs from `show_gids` with your ConnectX-7 links):

```bash
# On Node 2 (Rank 1):
tesserax --recipe . serve \
  --rank 1 \
  --peers <NODE0_IP>:9000,<NODE1_IP>:9000 \
  --verbs <NODE1_HCA0>:<GID>,<NODE1_HCA1>:<GID>

# On Node 1 (Rank 0, serves OpenAI API on :8100):
tesserax --recipe . serve \
  --host 0.0.0.0 --port 8100 \
  --rank 0 \
  --peers <NODE0_IP>:9000,<NODE1_IP>:9000 \
  --verbs <NODE0_HCA0>:<GID>,<NODE0_HCA1>:<GID>
```

5. Send a test chat completion (omitted sampling parameters inherit `T=0.7`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.05` via `sampling_defaults = "model"`):

```bash
curl -s http://localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about local inference."}],
  "max_tokens": 512
}'
```

## What you need

- **2x NVIDIA DGX Spark (GB10, 128 GB unified memory each, 256 GB total)** linked over ConnectX-7 RoCEv2 (`sm_121`)
- **~67 GB (~62 GiB)** free local NVMe per node for the EXLR8 `k4` weights (including the `40.96 GB` PLE n-gram table)
- **Tessera** (`v0.6.4+`, `kindlingai/tessera`)

## Settings

| Flag / Setting | Value | Purpose |
|---|---|---|
| `manifest` | `k4` | EXLR8 `4.00 bpw` `pmul1x-f16` routed experts |
| `weight_dtype` | `mxfp8` | MXFP8 dense layers for high TP=2 throughput |
| `head_dtype` | `int4_g32` | INT4 group-32 language model head |
| `dtype` | `:operand=bf16` | BF16 operand compute on Blackwell Tensor Cores (compute operand dtype, distinct from KV/weight storage) |
| `kv_dtype` | `fp8` | FP8 KV cache (`4,194,304` pooled tokens = `4x 1M` across `8` slots) |
| `max_model_len` | `1048576` | Full native 1M context per request |
| `reuse_prefix` | `true` | Radix prefix caching for multi-turn agentic reuse |
| `mtp` | `3` | Native multi-token prediction (`MTP-3`) speculative decoding (note: do not add `guided = true` on TP=2; multi-rank speculative decoding rejects `--guided`) |
| `moe` / `sums` / `sum_wire` | `tp` / `arx` / `fp8` | Tensor-parallel MoE + GPU-direct RoCEv2 FP8 all-reduce |
| `sampling_defaults` | `model` | Phase-aware sampling defaults (`T=0.7`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.05`) |
| `[lower].shape` | `cuda_delta_rows:wy_min_rows=65` (`rows=17..64,chip=sm_121`) | Single-run isolation comparison (`C1`) vs two stock baselines (`A1`/`A2`): `+14.4%` C=8 code, `+11.3%` C=8 prose, `-2.0%` C=1 code (`0` spills in offline single-rank `sm_121` check) |

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores a large Layer-1 Per-Layer Embedding (PLE) n-gram table in host RAM / SSD (outside GPU VRAM). Two pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` trade host RAM and disk footprint against a small KL delta with `0 B` GPU VRAM change:

| Variant | Pinned revision | PLE table size (disk & host RAM) | Delta vs Full | GPU VRAM delta | Paired weights-bundle KL vs BF16 (`k4`) | Min `tesserax` |
|---|---|---:|---:|---:|---|---|
| **Full PLE (BF16)** | `@161790ba` (`main`) | `40.96 GB` (`38.15 GiB`) | baseline | `0 B` | WikiText `0.03335`, H2H `0.06138`, Final `0.10810` | `>=0.6.4` |
| **Small PLE (`nf4_row`)** | `@1466d791` (`small`) | `10.56 GB` (`9.83 GiB`) | **`-30.40 GB` (`-74.2%`)** | **`0 B`** | WikiText `0.03688` (`+0.00353`), H2H `0.06840` (`+0.00702`), Final `0.11736` (`+0.00926`) | `>=0.6.6` |

(Across `k4` and `k4.5` manifests, Small `nf4_row` PLE adds `+0.00353` to `+0.00407` WikiText KL, `+0.00702` to `+0.00902` H2H KL, and `+0.00926` to `+0.01350` held-out Final KL vs Full BF16 PLE.)

This 2x 128 GB DGX Spark recipe defaults to **Full PLE (`@161790ba`)** because each Spark has `128 GB` unified memory (`>=64.8 GiB` live `MemAvailable` per node during full benchmarks). To save `30.40 GB` of NVMe and unified RAM per node (for co-located services or smaller downloads, `~36.6 GB` per node instead of `~67 GB`), pass `--profile small` on both ranks (requires `tesserax >=0.6.6`):

```bash
tesserax --recipe . --profile small serve --rank <0|1> --peers <NODE0_IP>:9000,<NODE1_IP>:9000 --verbs <HCA0>:<GID>,<HCA1>:<GID>
```

## Other sizes

- Running on a single DGX Spark? See the [1x DGX Spark Tessera recipe](../../1x/exlr8-tessera/README.md).
- Running on a 32 GB desktop GPU? See the [1x RTX 5090 Tessera recipe](../../../rtx-5090/1x/exlr8-tessera/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) (`v0.6.4+` default, verified on `2c2d9771ce6d298d34c3fbbe3187a43de88754a0`; `v0.6.6+` required for `--profile small`)
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`161790ba2d977a2e954fbef3b63a50f693418761` default Full BF16 PLE, weight-identical to the measured `2026-12-07` v4 snapshot; `1466d79114ed2ba5f14226b1fa79220a3531eaf7` via `--profile small`)

## License

Recipe files are Apache-2.0. Model weights are governed by the upstream Qwen4 model license.
