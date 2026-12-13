# Qwen4-35B-A3B on 2x NVIDIA DGX Spark (Tessera v0.7.4 · EXLR8 k4 + DFlash2)

![Recipe Card](docs/card.png)

Native tensor-parallel (`TP=2`) CUDA inference for **Qwen4-35B-A3B** (35B-A3B MoE, 40.96 GB host PLE n-gram table, native ViT vision encoder, and native 1M context) in **EXLR8 `k4`** (`4.00 bpw` `pmul1x-f16` routed experts, native `Q8_0` dense layers and LM head, `BF16` compute/activations) with **6M (`6x 1M`, `+50%`) pooled FP8 KV** across **16 concurrent slots (`2x`)**, adaptive **DFlash2** speculative decoding with exact 0-TV Gumbel/suffix verification, and phase-aware model sampling defaults across **two NVIDIA DGX Sparks (256 GB unified memory total)** linked over dual-rail 200 GbE ConnectX-7 RoCEv2 (`--moe tp --sums arx --sum-wire fp8`) using stock [Tessera](https://github.com/kindlingai/tessera) (`v0.7.4+`).

## Results

Measured 2026-12-13 on 2x NVIDIA DGX Spark (GB10 `sm_121a`, 256 GB unified total, dual-rail 200 GbE RoCEv2) using stock `tesserax v0.7.4` (`da7e82991f`) with locked `recipe.toml` (`@73fae1d0` Full BF16 PLE + DFlash2 `@ec4c13c2`). Per-rank unified need is `58.38 GB` (`+67.38 GB` headroom, `fits: true`, `>=52.66 GiB` live `MemAvailable` with `+0 MiB` swap growth, `199/199` `sm_121a` kernels OK with `0/0 B` spills).

### Head-to-Head vs. Previous Build (Same 2x DGX Spark Hardware)

Both builds were measured back-to-back on the same 2x DGX Spark cluster using identical `bench.py` (`runs=6`, `--effort off`) and official RealMark (`ripal-v19` `957f600d`, `--lanes 1 2 4 --probe`, thinking OFF, server-default temperature: `T=0.8` shipped vs `T=0.7` previous):

| Metric | Shipped (`v0.7.4`, `@73fae1d0`, `Q8_0`, DFlash2) | Previous build (`v0.6.4`, `@161790ba`, MTP-3) | Delta |
|---|---:|---:|---:|
| **Pooled FP8 KV / Slots** | **`6M` (`6,291,456`) / `16` slots** | `4M` (`4,194,304`) / `8` slots | **`+50%` KV / `2x` slots** |
| **Full-Vocab KL vs. BF16 (`32x1024`)** | **`0.03168`** (`93.93%` top-1) | `0.05277` (`90.86%` top-1) | **`-40.0%` KL (`+3.07 pp` top-1)** |
| **Decode: Code (`C=1`, 95% CI)** | **`230.7 tok/s`** (`214.5-252.1`) | `178.2 tok/s` (`175.2-182.0`) | **`+29.5%`** |
| **Decode: Prose (`C=1`, 95% CI)** | `108.7 tok/s` (`104.7-113.0`) | `120.6 tok/s` (`117.4-124.5`) | `-9.9%` |
| **Decode: Structured (`C=1`, 95% CI)** | **`331.9 tok/s`** (`320.1-341.1`) | `193.0 tok/s` (`190.3-194.8`) | **`+72.0%`** |
| **Decode: Counting (`C=1`, 95% CI)** | **`318.7 tok/s`** (`317.2-320.1`) | `192.5 tok/s` (`191.6-193.1`) | **`+65.6%`** |
| **Concurrency: `C=1` / `C=2`** | **`156.6`** / **`229.8 tok/s`** | `144.7` / `203.4 tok/s` | **`+8.2%`** / **`+13.0%`** |
| **Concurrency: `C=4` / `C=8`** | `268.1` / `354.4 tok/s` | `288.8` / `379.8 tok/s` | `-7.2%` / `-6.7%` |
| **Concurrency: `C=16`** | **`482.4 tok/s`** (`43.6` / stream, `0` failed) | n/a (`8` slots max) | **New `2x` slot ceiling** |
| **Cold Prefill: `2K` / `8K`** | **`1,887`** / **`4,426 tok/s`** (`0.06 s` cached) | `1,078` / `2,681 tok/s` | **`+75.0%`** / **`+65.1%`** |
| **Cold Prefill: `32K` / `128K`** | **`5,195`** / **`5,969 tok/s`** (`0.06 s` cached) | `3,462` / `3,555 tok/s` | **`+50.1%`** / **`+67.9%`** |
| **RealMark (`C=1, 2, 4`, server-default `T=0.8` vs `T=0.7`)** | `2,256.9 B` (`C=1 1,928.0 / C=2 2,227.1 / C=4 2,677.2`) | `2,358.0 B` (`C=1 1,967.0 / C=2 2,330.6 / C=4 2,860.0`) | `-4.3%` (`-101.1 pts`) |
| **RealMark `C=1` Prefill Floor / Fixed** | **`6,485 t/s` + `0.11 s`** | `3,766 t/s` + `0.19 s` | **`+72.2%` floor / `-42%` fixed** |
| **RealMark Accuracy (Mean · `C=1 / C=2 / C=4`)** | **`85.9%` mean** (`87.6% / 82.7% / 87.4%`) | `84.9%` mean (`73.5% / 88.4% / 92.8%`) | **`+1.0 pp` mean** (`+14.1 / -5.7 / -5.4 pp`) |

*Note on speculative tradeoff:* DFlash2 delivers `75.02%` drafter acceptance (`3.54 tok/step`) across the full SparkDash bench run (`+29.5%` to `+72.0%` code/structured/counting decode and `+50%` to `+75%` cold prefill). On open-ended prose (`T=0`) and RealMark (`server-default T=0.8` vs the previous build's cooler `T=0.7`, yielding `44.33%` drafter accept, `avg_k=1.55`, and `2.50 ms/step` drafter pass), DFlash2 trails inline `v0.6.4` MTP-3 by `-9.9%` prose and `-4.3%` RealMark overall despite `+72.2%` higher prefill floor and `+1.0 pp` higher mean task match.

### Verification Highlights

- **Single-Boot Correctness & Long Context:** `128K` needle recall **PASS** (`131,092` tokens), `Count-200` **PASS** (`3/3` clean), prompt cache report **PASS** (`444/445` cached), `0` suspect replies, `0.06 s` cached TTFT from `2K` through `128K`, and `96.49%` overall cached token hit rate (`16,015,023 / 16,597,127`) across `48/48` RealMark tasks (`0` API errors).
- **Multimodal Vision & Stability Soak:** Vision **`3/3` PASS** (OCR badge `SPARK-429` in `1.10 s`, color geometry in `0.71 s`, bar chart comparison in `0.91 s`). 5-minute `C=2` mixed soak **PASS** (`128` requests, `48,077` completion tokens, `158.3 tok/s` aggregate, `0` errors, `0` loops, `+0 MiB` swap).
- **Sampling Sweep & Coding-Agent Harnesses (run on the same `v0.7.4` binary and `@73fae1d0` + DFlash2 weights at `8M` KV before locking `6M` KV and the Gumbel cap):**
  - `sampling-sweep.py` (`17` profiles, `9` passing): winner `T=0.8, top_p=0.95, top_k=20, min_p=0.05` (**`1.0000` composite**, `100.0%` pass, `100.0%` JSON, `0.0%` loops/truncations/think errors), paired with `think_temperature=1.0`.
  - `recipe-harness-tests` (zero-telemetry OS sandbox): `raw:all` **`33/33` PASS** (`0` errors); Core 6 matrix `pi:all` **`33/33` PASS** (`0` errors), `claude-code` **`11/11` PASS** (`0` errors), `codex` `11/11` tasks OK, `opencode` `10/11` tasks OK (`1` `long_context_tool` miss), `hermes` `11/11` tasks OK (`10` expected TP=2+spec `response_format` HTTP 400 on background session-title calls + `1` post-task timeout; client CLI telemetry egress blocked by sandbox); **`0` SSE, framing, tool-JSON, parser, or loop errors across all `110` scenarios**.
- **Cold Anonymous HF Pull & Small Profile:** Anonymous unauthenticated Hugging Face resolve/download verified on `@73fae1d0`, `@d3642c14`, and DFlash2 `@ec4c13c2` (empty `HOME`, no `HF_TOKEN`), with full anonymous fetch completed on `--profile small` + DFlash2 (`31 GiB` / `~33.3 GB` on disk, exit `0`). Live `--profile small` TP=2 decode verified (`245.7` code / `106.0` prose / `334.1` structured / `316.9` counting tok/s, `0` suspect replies).

![RealMark C=1, 2, 4](docs/realmark.png)

### Quantization Quality (Full-Vocab KL vs. BF16)

Measured against identical `248,320`-vocab BF16 reference logits (`Qwen/Qwen4-35B-A3B@c06f0c19`, reference PPL `4.431`) across `32x1024` held-out tokens (`16` WikiText-103 OOD + `16` Code, FP64-accumulated KL) using official decoders (`tesserax` `kl-eval` for EXLR8 and Qwen4-FP8; `llama.cpp b13088` for GGUF peers):

![Quantization Quality Comparison](docs/kl.png)

| Quantization | Disk Size (incl. PLE) | All-KL (lower is better) | Mass-Weighted KL | Top-1 Match | WikiText-103 KL | Code KL |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B-FP8 (native FP8) | `60.2 GB` (`37.4 GB` GPU) | `0.02244` | `0.01359` | `94.61%` | `0.03210` | `0.01277` |
| Qwen4-35B-A3B-FP8 (MXFP8 head) | `60.2 GB` (`37.4 GB` GPU) | `0.02688` | `0.01624` | `93.85%` | `0.03909` | `0.01467` |
| **EXLR8 `k4.5` Full PLE (`@73fae1d0`, MXFP8 head)** | `64.3 GB` (`23.3 GB` GPU) | **`0.02741`** | `0.01697` | **`94.39%`** | `0.03956` | `0.01527` |
| Unsloth `UD-Q4_K_XL` (GGUF) | `36.2 GB` | `0.03150` | `0.01952` | `93.66%` | `0.04585` | `0.01715` |
| **EXLR8 `k4` Native `Q8_0` (`@73fae1d0`, Shipped)** | **`62.3 GB` (`21.3 GB` GPU)** | **`0.03168`** | **`0.01959`** | **`93.93%`** | **`0.04653`** | **`0.01684`** |
| **EXLR8 `k4` Small PLE Native `Q8_0` (`@d3642c14`, `--profile small`)** | **`31.9 GB` (`21.3 GB` GPU)** | **`0.03425`** | **`0.02137`** | **`93.66%`** | **`0.05090`** | **`0.01759`** |
| Bartowski `Q4_K_M` (GGUF) | `37.3 GB` | `0.03730` | `0.02315` | `93.28%` | `0.05624` | `0.01836` |
| Unsloth `UD-IQ4_XS` (GGUF) | `32.0 GB` | `0.04237` | `0.02637` | `92.78%` | `0.06308` | `0.02166` |
| Previous build `k4` (`@161790ba`, MXFP8 head) | `65.6 GB` (`24.6 GB` GPU) | `0.04310` | `0.02700` | `92.51%` | `0.06283` | `0.02338` |
| Bartowski `IQ4_XS` (GGUF) | `32.2 GB` | `0.04314` | `0.02695` | `92.88%` | `0.06537` | `0.02091` |
| Unsloth `UD-Q3_K_XL` (GGUF) | `30.9 GB` | `0.04523` | `0.02868` | `92.46%` | `0.06775` | `0.02271` |
| Previous build `k4` (`@161790ba`, INT4 head) | `65.6 GB` (`24.6 GB` GPU) | `0.05277` | `0.03282` | `90.86%` | `0.07679` | `0.02875` |
| EXLR8 `k3` Full PLE (`@73fae1d0`, MXFP8 head) | `58.2 GB` (`17.3 GB` GPU) | `0.05910` | `0.03704` | `91.38%` | `0.09030` | `0.02789` |
| Unsloth `UD-Q2_K_XL` (GGUF) | `27.7 GB` | `0.07438` | `0.04841` | `90.38%` | `0.11410` | `0.03466` |
| Bartowski `Q3_K_M` (GGUF) | `29.7 GB` | `0.07829` | `0.04985` | `90.42%` | `0.12126` | `0.03533` |
| EXLR8 `k2` Full PLE (`@73fae1d0`, MXFP8 head) | `54.2 GB` (`13.2 GB` GPU) | `0.14524` | `0.09742` | `86.80%` | `0.22189` | `0.06859` |
| Bartowski `Q2_K` (GGUF) | `26.3 GB` | `0.18173` | `0.12252` | `85.90%` | `0.28294` | `0.08053` |

## Quickstart

1. Install **Tessera** (`v0.7.4`) on both DGX Sparks:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | TESSERA_VERSION=0.7.4 sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Fetch this recipe folder onto **both** DGX Sparks:

```bash
# On BOTH nodes:
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-2x-spark && cd qwen4-35b-a3b-exlr8-tessera-2x-spark

# Or clone directly from GitHub on BOTH nodes:
git clone https://github.com/kindlingai/recipes.git && cd recipes/qwen4-35b-a3b/dgx-spark/2x/exlr8-tessera
```

3. Compact unified memory on both Sparks (recommended for optimal hugepage locality on GB10):

```bash
sudo tesserax compact-memory --force
```

4. Start **Rank 1** (worker) and **Rank 0** (coordinator serving OpenAI API on `:8100`) from the recipe directory on each node (Tessera automatically fetches both the pinned target weights and DFlash2 drafter from Hugging Face; replace peer IPs and `--verbs` HCAs/GIDs from `show_gids` with your ConnectX-7 links):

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

5. Send a test chat completion (omitted sampling parameters inherit `T=0.8`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.05` via `sampling_defaults = "model"`):

```bash
curl -s http://localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about local inference."}],
  "max_tokens": 512
}'
```

## What you need

- **2x NVIDIA DGX Spark (GB10, 128 GB unified memory each, 256 GB total)** linked over dual-rail ConnectX-7 RoCEv2 (`sm_121`)
- **~63 GB** free local NVMe per node for the default EXLR8 `k4` weights (`21.3 GB`), `40.96 GB` BF16 PLE table, and `0.41 GB` DFlash2 drafter (`~32.3 GB` / `~31 GiB` per node with `--profile small`)
- **Tessera** (`v0.7.4+`, `kindlingai/tessera`)

## Settings

| Flag / Setting | Value | Purpose |
|---|---|---|
| `manifest` | `k4` | EXLR8 `4.00 bpw` `pmul1x-f16` routed experts (`0.03168` full-vocab KL vs BF16, `-40.0%` vs previous build) |
| Dense & LM head | Native `Q8_0` (checkpoint default) | Preserves full checkpoint precision on dense projections and LM head with `+0` extra VRAM over 6M fit |
| `[lower].compute` / `[lower.pins].activations` | `bf16` / `bf16` | BF16 compute and activation residency on Blackwell Tensor Cores |
| `kv_dtype` / `kv_cache_tokens` / `slots` | `fp8` / `6291456` / `16` | `6M` (`6x 1M`, `+50%`) pooled FP8 KV across `16` (`2x`) concurrent slots (`58.38 GB`/rank, `>=52.66 GiB` live `MemAvailable`, `+0 MiB` swap) |
| `max_model_len` / `max_batch_rows` | `1048576` / `4096` | Full native `1M` context per request and `4096`-row prefill/verify batching |
| `reuse_prefix` | `true` | Radix prefix caching (`0.06 s` cached TTFT to `128K`; `96.49%` cached token hit rate on RealMark) |
| `[weights].extra.draft` + `spec_adaptive` | `DFlash2-exlr8-k4@ec4c13c2` + `true` | Adaptive block-8 DFlash2 speculative decoding (`75.02%` accept / `3.54 tok/step` across the SparkDash bench run) |
| TP=2 + spec API constraint | No `response_format` or penalties | Multi-rank speculative decoding rejects requests carrying `response_format` or frequency/presence/repetition penalties with HTTP 400 (do not add `guided = true` on TP=2) |
| `[lower].shape` (spec) | `spec:suffix_max=128`, `spec:gumbel_coupled=1`, `spec:draft_temp_cap=400` | Exact 0-TV Gumbel-coupled verification + suffix-matching bypass |
| `[lower].shape` (`sm_121`) | `cuda_int8_g` (`fast_pipe=0`, `rn=2`, `swizzle=2/12`), `cuda_delta_dec_fast:v4_groups=6`, `picked_trellis:group_min_blocks=1` | `tesserax tune` verified `sm_121` TP=2 launch knobs (`199/199` kernels OK, `0/0 B` spills) |
| `moe` / `sums` / `sum_wire` | `tp` / `arx` / `fp8` | Tensor-parallel MoE + GPU-direct RoCEv2 FP8 all-reduce |
| `sampling_defaults` | `model` | Phase-aware defaults (`T=0.8`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.05`) verified at `1.0000` composite (`0%` loops, `100%` JSON) |

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores a Layer-1 Per-Layer Embedding (PLE) n-gram table in host memory/SSD outside GPU VRAM. Two pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` trade host RAM and disk footprint for a small KL delta with `0 B` GPU VRAM change:

| Variant | Pinned revision | PLE table size (disk & RAM) | Delta vs Full | Full-Vocab KL vs BF16 (`32x1024`) | Top-1 Match |
|---|---|---:|---:|---:|---:|
| **Full PLE (BF16, default)** | `@73fae1d0` (`main`) | `40.96 GB` (`38.15 GiB`) | baseline | **`0.03168`** (`mw 0.01959`) | **`93.93%`** |
| **Small PLE (`nf4_row`, `--profile small`)** | `@d3642c14` (`small`) | `10.56 GB` (`9.83 GiB`) | **`-30.40 GB` (`-74.2%`)** | **`0.03425`** (`+0.00257`, `mw 0.02137`) | **`93.66%`** |

This 2x 128 GB DGX Spark recipe defaults to **Full PLE (`@73fae1d0`)** (`>=52.66 GiB` live `MemAvailable` per node with `+0 MiB` swap under full `6M` KV load). To save `30.40 GB` of NVMe and unified RAM per node (`~32.3 GB` / `~31 GiB` download instead of `~63 GB`; verified live TP=2 decode `245.7` code / `106.0` prose / `334.1` structured / `316.9` counting tok/s, `0` spills), pass `--profile small` on both ranks:

```bash
tesserax --recipe . --profile small serve \
  --rank <0|1> \
  --peers <NODE0_IP>:9000,<NODE1_IP>:9000 \
  --verbs <HCA0>:<GID>,<HCA1>:<GID>
```

## Other sizes

- Running on a single DGX Spark? See the [1x DGX Spark EXLR8 recipe](../../1x/exlr8-tessera/README.md) or [1x DGX Spark BF16 recipe](../../1x/bf16-tessera/README.md).
- Running on a 96 GB workstation GPU? See the [1x RTX PRO 6000 recipe](../../../rtx-pro-6000/1x/exlr8-tessera/README.md).
- Running on a 32 GB desktop GPU? See the [1x RTX 5090 recipe](../../../rtx-5090/1x/exlr8-tessera/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) (`v0.7.4+`, verified on `da7e82991f8dc15494a5ca7209ef753680c6743f`)
- Target weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`73fae1d0c5861237fa3f8b046edf25f8b27bdb4f` default Full BF16 PLE; `d3642c1435a1e1c5e685a44bdb01bc6bf125c853` via `--profile small`)
- Speculative drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the upstream Qwen4 model license.
