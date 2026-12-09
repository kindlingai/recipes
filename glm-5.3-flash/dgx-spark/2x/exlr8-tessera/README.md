# GLM-5.3-Flash on 2× DGX Spark TP=2 (Tessera · EXLR8 k4)

![Recipe Card](docs/card.png)

Native tensor-parallel (`TP=2`) CUDA inference for **Z.ai GLM-5.3-Flash (320B-A18B MoE, native `glm53v` vision encoder, native 1M context)** across **2× NVIDIA DGX Spark (GB10, 256 GB unified total)** linked over dual-rail 200GbE ConnectX-7 RoCEv2 using stock [Tessera](https://github.com/kindlingai/tessera) (**zero env vars required**).

The default profile serves full-width **EXLR8 `k4`** (`4.00 bpw`, native `fp8_g128` LM head, BF16 compute/activations, BF16 ARX all-reduce wire) with **full `1M` (`1,048,576`) per-chat context**, **`2M` (`2,097,152`) pooled FP8 KV** across `8` concurrent slots (`+22.96 GiB` planned headroom / `19–20 GiB` live free per Spark), **DFlash2** speculative decoding, landmark prefix caching, and verified model sampling defaults (`T=0.8`, `top_p=0.95`, `top_k=20`, `min_p=0.0`).

Two built-in profiles require zero manual flag changes:
- **`--profile fast` (`bit349`, 3.49 bpw, 2M FP8 KV):** faster single-stream decode (**`83.3` code / `45.4` prose / `101.7` structured / `107.2` counting tok/s**) and **`123.8 tok/s` at `C=8`** (`+27.1%` over legacy `exlr8-gr8`, `+31.87 GiB` headroom/Spark) at `0.08392` KL vs native BF16.
- **`--profile bf16-kv` (`k4`, 1M lossless BF16 KV):** zero KV quantization drift (`0.00000` KL drift across 32K–1M context, `19–20 GiB` live free/Spark) at **`73.6` code / `115.8` `C=8` tok/s**.

## Results

Measured 2026-12-09 on 2× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GB unified each, 256 GB total) over dual-rail 200GbE ConnectX-7 RoCEv2 (`--moe tp --sums arx --sum-wire bf16`) on stock `kindlingai/tessera` `main` (`932a2e55`) using `bench.py --effort low --runs 3` (`0` suspect replies, `0` failed streams across all 3 profiles):

| Profile / Engine | Manifest (bpw) | KV Pool | Code C=1 | Prose C=1 | Struct C=1 | C=8 Agg | 128K Prefill | Full-Vocab KL | Need / Spark |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Default (`k4-2m-fp8`)** | **`k4` (4.00)** | **2M FP8** | **`71.1`** | **`42.4`** | **`95.4`** | **`116.6`** | **`1,600`** | **`0.05964`** | **`92.57 GiB`** |
| **`--profile fast`** | **`bit349` (3.49)** | **2M FP8** | **`83.3`** | **`45.4`** | **`101.7`** | **`123.8`** | **`1,622`** | **`0.08392`** | **`83.57 GiB`** |
| **`--profile bf16-kv`** | **`k4` (4.00)** | **1M BF16** | **`73.6`** | **`42.7`** | **`95.0`** | **`115.8`** | **`1,621`** | **`0.05964`** | **`92.72 GiB`** |
| Legacy `exlr8-gr8` (`v1.2.0` ref) | `bit349` (3.49) | 2M INT4 | `76.5` | `41.8` | `93.1` | `97.4`\* | `1,595` | `~0.0875`† | `~114 GiB` |

\*`gr8` `C=8` `97.4 tok/s` is with `TUNE=context` (`GR8_CP=1`); default `gr8` `TUNE=speed` caps at `C=4` (`82.9 tok/s`, `262K` max context). †`bit349` INT4 KV KL measured on the same `32×2048` benchmark (`0.0875` with MXFP8 head).

### Default: `k4` (4.00 bpw, 2M FP8 KV, 1M ctx, 8 slots, DFlash2) · `bench.py --full --runs 3`

- **Decode (`C=1`, `74.44%` DFlash2 accept / `3.80 tok/step`):** **`71.1 tok/s`** code (`CI 64.1–91.2`), **`42.4 tok/s`** prose (`40.9–45.7`), **`95.4 tok/s`** structured (`85.4–103.5`), **`98.4 tok/s`** counting (`94.2–101.8`).
- **Continuous-Batched Concurrency (`8` slots, `0` failed):** **`65.6`** (`C=1`), **`75.2`** (`C=2`), **`88.5`** (`C=4`), **`116.6`** (`C=8`, `+19.7%` vs legacy `gr8` `97.4`), **`117.0 tok/s`** (`C=16` queued).
- **Cold Prefill & Prefix Cache:** **`1,315 tok/s`** at 8K (`6.91 s` cold / **`0.28 s`** cached), **`1,666 tok/s`** at 32K (`19.76 s` / **`0.33 s`**), **`1,600 tok/s`** at 128K (`81.99 s` / **`0.51 s`**).
- **Sizing & Kernels (`tesserax size --rank 0 --peers ...`):** **`99.39 GB` (`92.57 GiB`)** per Spark (`78.04 GiB` weights + `12.48 GiB` 2M FP8 KV + `1.44 GiB` scratch + `0.61 GiB` load copy), **`+24.66 GB` (`+22.96 GiB`)** headroom (`fits=true`, `19–20 GiB` live free/Spark); `check-kernels --arch sm_121a`: **`234/235`** kernels `0` spills (only stock `tessera_group_pool` reports `16 B` lmem).
- **Quality & Agentic Verification:**
  - **GSM8K:** **`96.8%` (`242/250`)** · **HumanEval:** **`93.9%` (`154/164`)**
  - **Long-Context Needles (`4/4` PASS):** 32K (`32,717`), 128K (`131,238`), 256K (`262,481`), and **480K (`491,005` tok)** exact recall.
  - **Tool Calling, Vision & Stability:** 42K Toolcall determinism **`40/40` PASS (`0` diverged)**, Agent tools **`10/10` PASS**, Prefix cache **`424/425` PASS**, Count-200 **`5/5` PASS**, native `glm53v` Vision **`2/2` PASS**, `0` suspect replies.
  - **Shared 33-Task Coding & Agentic Eval:** **`23/33` (`69.7%`) pass@1** (`lcb_hard 7/12`, `polyglot_hard 7/12`, **`lc_bughunt 3/3 100%`**, **`agent_stress 6/6 100%`**; `42/42` patches applied with `0.0%` fail rate, `2/318` tool JSON errors `0.63%`, `1.83M` prompt tokens).
  - **Core 6 Coding-Agent Harness Matrix (zero-telemetry):** **`60/60` tasks `OK`** (`42/42` zero-error protocol PASS across `raw:all`, `pi:all`, and `claude-code`; `0` server/API errors on `codex` and `opencode`; see [Verification & Known Notes](#verification--known-notes)).

### `--profile fast`: `bit349` (3.49 bpw, 2M FP8 KV, 1M ctx, 8 slots, DFlash2) · `bench.py --runs 3`

- **Decode (`C=1`, `73.52%` DFlash2 accept / `4.33 tok/step`):** **`83.3 tok/s`** code (`+8.9%` vs `gr8` `76.5`), **`45.4 tok/s`** prose (`+8.6%` vs `gr8`), **`101.7 tok/s`** structured (`+9.2%` vs `gr8`), **`107.2 tok/s`** counting.
- **Concurrency (`0` failed):** **`54.6`** (`C=1`), **`75.2`** (`C=2`), **`88.9`** (`C=4`), **`123.8 tok/s`** (`C=8`, **`+27.1%`** vs `gr8` `97.4`).
- **Cold Prefill & Checks:** **`1,013 / 1,523 / 1,622 tok/s`** (8K/32K/128K; cached TTFT `0.25 / 0.28 / 0.54 s`), 128K Needle PASS (`130,668` tok), Count-200 `3/3` PASS, Prefix cache `424/425` PASS, `0` suspect.
- **Sizing:** **`89.73 GB` (`83.57 GiB`)** per Spark, **`+34.22 GB` (`+31.87 GiB`)** headroom (`28–30 GiB` live free/Spark); `242/243` kernels `0` spills.

### `--profile bf16-kv`: `k4` (4.00 bpw, 1M Lossless BF16 KV, 1M ctx, 8 slots, DFlash2) · `bench.py --runs 3`

- **Decode (`C=1`, `75.07%` DFlash2 accept / `4.31 tok/step`):** **`73.6 tok/s`** code, **`42.7 tok/s`** prose, **`95.0 tok/s`** structured, **`98.3 tok/s`** counting.
- **Concurrency & Prefill:** **`58.1 / 75.7 / 92.7 / 115.8 tok/s`** (`C=1/2/4/8`, `0` failed); **`1,401 / 1,652 / 1,621 tok/s`** cold prefill (8K/32K/128K; cached `0.27 / 0.33 / 0.49 s`).
- **Long-Context Lossless Quality:** **`0.00000`** KV quantization drift through 1M context, 128K Needle PASS (`131,327` tok), Count-200 `3/3` PASS, Prefix cache `426/427` PASS, **`lc_bughunt` `3/3` (`100%`)** (`0` tool JSON errors, `0` patch failures, `0` loops across `1.53M` prompt tokens).
- **Sizing:** **`99.56 GB` (`92.72 GiB`)** per Spark, **`+24.46 GB` (`+22.78 GiB`)** headroom (`19–20 GiB` live free/Spark).

![Full-Vocab KL Pareto & 2x Spark Width Ladder](docs/kl-pareto-and-widths.png)

### Honest Full-Vocab KL vs Native BF16 (Same-Teacher Provenance)

Measured over **65,504 held-out positions** (`32 × 2,048` leak-checked rows: `16` in-mix + `16` out-of-mix WikiText-103; exact 154,880-way FP32 KL) against native HF BF16 (`zai-org/GLM-5.3-Flash@f9fed3bb`; same-teacher quantizations only):

| Release / Manifest | Engine / Format | Head / KV | Overall KL | In-Mix KL | WikiText KL | Top-1 | PPL (`2.925` ref) |
|---|---|---|---:|---:|---:|---:|---:|
| Unsloth `UD-IQ2_XXS` | llama.cpp GGUF | — | `0.36556` | — | — | — | — |
| Bartowski `IQ2_XS` | llama.cpp GGUF | — | `0.36466` | — | — | — | — |
| Unsloth `UD-Q2_K_XL` | llama.cpp GGUF | — | `0.30456` | — | — | — | — |
| EXLR8 `bit201-k4sh` (1× Spark `fast`) | Tessera EXLR8 | `mxfp8` / `fp8` | `0.28104` | `0.1265` | `0.4355` | `83.14%` | `3.536 (+20.9%)` |
| Mia EXL3 `2.5bpw` | ExLlamaV3 | BF16 KV | `0.20925` | — | — | — | — |
| EXLR8 `bit248-opt` (1× Spark default) | Tessera EXLR8 | `mxfp8` / `fp8` | `0.20159` | `0.0985` | `0.3047` | `86.04%` | `3.304 (+12.9%)` |
| TensorFold MLX 4-bit | MLX | — | `0.11912` | — | — | — | — |
| EXLR8 `k3-k4sh` (3.01 bpw) | Tessera EXLR8 | `mxfp8` / `fp8` | `0.11037` | `0.0655` | `0.1553` | `89.62%` | `3.061 (+4.63%)` |
| **EXLR8 `bit349` (2× Spark `fast`)** | **Tessera EXLR8** | **`fp8_g128` / `fp8`** | **`0.08392`** | **`0.0517`** | **`0.1161`** | **`91.26%`** | **`3.014 (+3.04%)`** |
| Mia EXL3 `3.5bpw` | ExLlamaV3 | BF16 KV | `0.07321` | — | — | — | — |
| **EXLR8 `k4` (2× Spark default)** | **Tessera EXLR8** | **`fp8_g128` / `fp8`** | **`0.05964`** | **`0.0471`** | **`0.0722`** | **`92.49%`** | **`2.963 (+1.30%)`** |
| Mia EXL3 `4bpw-TF` | ExLlamaV3 | BF16 KV | `0.04505` | — | — | — | — |

![Exact Full-Vocab 128K Long-Context KV Drift](docs/long-context-kv-curve.png)

At **128K context** (exact 154,880-way FP32 KL vs same-weight lossless BF16 KV), `k4` FP8 KV cuts KV quantization drift by **`-14.1%` overall (`0.05408` vs `0.06299`)** and **`-22.0%` in the final 512 tokens (`0.11623` vs `0.14898`)** compared to INT4 KV; `--profile bf16-kv` eliminates KV drift completely (`0.00000`) with `19–20 GiB` free per Spark.

## Quickstart

1. Install **Tessera** (`v0.6.6+` / `main` `932a2e55+`) on **both** DGX Sparks:

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Fetch this recipe folder onto **both** DGX Sparks:

```bash
npx @kindlingai/recipe glm-5.3-flash-exlr8-tessera-2x-spark && cd glm-5.3-flash-exlr8-tessera-2x-spark
```

3. Compact unified memory on both Sparks (recommended for optimal hugepage locality on GB10):

```bash
sudo tesserax compact-memory --force
```

4. Start **Rank 1** (worker) and **Rank 0** (coordinator serving OpenAI API on `:8100`) from the recipe directory on each Spark. Tessera automatically fetches the pinned Hugging Face weights (`ed2df048`) and DFlash2 drafter (`6cc6c481`). Replace peer IPs and `--verbs` HCAs/GIDs from `show_gids` with your ConnectX-7 links:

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

Switch profiles on both ranks with `--profile fast` (`bit349`, 2M FP8 KV) or `--profile bf16-kv` (`k4`, 1M lossless BF16 KV):

```bash
tesserax --recipe . --profile fast serve --rank <0|1> --peers <NODE0_IP>:9000,<NODE1_IP>:9000 --verbs <HCA0>:<GID>,<HCA1>:<GID>
tesserax --recipe . --profile bf16-kv serve --rank <0|1> --peers <NODE0_IP>:9000,<NODE1_IP>:9000 --verbs <HCA0>:<GID>,<HCA1>:<GID>
```

5. Test chat completion (omitted sampling parameters automatically inherit `T=0.8`, `top_p=0.95`, `top_k=20`, `min_p=0.0`) and Vision (`glm53v`):

```bash
curl -s http://localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "glm-5.3-flash",
  "messages": [{"role": "user", "content": "Write a haiku about local inference."}],
  "max_tokens": 512
}'
```

## What you need

- **2× NVIDIA DGX Spark (GB10, 128 GB unified memory each, 256 GB total)** linked over dual-rail 200GbE ConnectX-7 RoCEv2 (`sm_121a`)
- **~340 GB** free local NVMe per node for the full K2/K3/K4 pack + DFlash2 (`~2.3 GB`), or **~170 GB** if fetching only the `k4` files
- **Tessera** (`v0.6.6+` / `kindlingai/tessera` `main` `932a2e55+`)

## Settings

| Setting (`recipe.toml`) | Default Value | Purpose |
|---|---|---|
| `manifest` | `k4` | EXLR8 `4.00 bpw` routed & shared experts (`bit349` in `--profile fast`) |
| LM head precision | native `fp8_g128` | Keeps the native `fp8_g128` head (`-0.0029` KL vs `mxfp8` head at `k4`, `0` throughput loss on TP=2) |
| `[lower] compute` / `activations` | `bf16` / `bf16` | Full BF16 Blackwell Tensor Core compute and activations |
| `kv_dtype` / `kv_cache_tokens` | `fp8` / `2097152` | `2M` pooled FP8 KV (`12.48 GiB`/rank; `bf16` / `1048576` in `--profile bf16-kv`) |
| `max_model_len` | `1048576` | Full native `1M` context per request |
| `slots` | `8` | `8` concurrent continuous-batched slots |
| `moe` / `sums` / `sum_wire` | `tp` / `arx` / `bf16` | Tensor-parallel MoE + dual-rail RoCEv2 GPU-direct BF16 all-reduce (`-0.0020` KL vs `fp8` wire) |
| `[weights].extra.draft` | `GLM-5.3-Flash-DFlash2` | DFlash2 block-8 speculative drafter (`73.5–75.1%` accept, `3.80–4.33 tok/step`) |
| `reuse_prefix` | `true` | Landmark prefix cache reuse (`0.25–0.54 s` cached TTFT up to 128K) |
| `default_reasoning_effort` | `low` | Default thinking budget balance for interactive and agentic workloads |
| `sampling_defaults` | `model` | Applies verified defaults (`T=0.8`, `top_p=0.95`, `top_k=20`, `min_p=0.0`) automatically when omitted |

## Profiles & Width Ladder

All six EXLR8 manifests fit comfortably in 2× DGX Spark unified memory with `2M` FP8 KV and DFlash2 (measured on `kindlingai/tessera` `b561cfc`, `fp8_g128` head, `wire=bf16`, `0` suspect):

| Manifest | bpw | Need / Spark | Code C=1 | Prose C=1 | C=8 Agg | DFlash2 Accept | Full-Vocab KL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `k2` | 2.00 | `57.01 GiB` | `101.3` | `51.1` | `197.5` | `66.7%` | `0.30352` |
| `bit201-k4sh` | 2.01 | `57.31 GiB` | `96.5` | `50.6` | `164.9` | `69.7%` | `0.28104` |
| `bit248-opt` | 2.48 | `65.55 GiB` | `90.1` | `47.8` | `152.6` | `68.2%` | `0.20159` |
| `k3-k4sh` | 3.01 | `74.85 GiB` | `86.2` | `47.1` | `141.8` | `70.1%` | `0.11037` |
| **`bit349` (`--profile fast`)** | **3.49** | **`83.57 GiB`** | **`77.8` (`83.3`\*)** | **`45.2` (`45.4`\*)** | **`125.4` (`123.8`\*)** | **`70.2%` (`73.5%`\*)** | **`0.08392`** |
| **`k4` (default)** | **4.00** | **`92.57 GiB`** | **`73.7` (`71.1`\*)** | **`41.9` (`42.4`\*)** | **`120.1` (`116.6`\*)** | **`71.2%` (`74.4%`\*)** | **`0.05964`** |
| **`k4` BF16 KV (`--profile bf16-kv`)** | **4.00** | **`92.72 GiB`** | **`73.9` (`73.6`\*)** | **`41.4` (`42.7`\*)** | **`121.9` (`115.8`\*)** | **`72.4%` (`75.1%`\*)** | **`0.05964`** |

\*Parenthesized values are the `--runs 3` final verification runs on `kindlingai/tessera` `932a2e55`.

**Why native `fp8_g128` head + `sum_wire = "bf16"`?** On TP=2, keeping the native `fp8_g128` LM head saves `-0.0029` KL at `k4` (`0.05964` vs `0.0625` with `mxfp8` head) and `-0.0030` KL at `bit349` (`0.08392` vs `0.0869`), while `sum_wire = "bf16"` saves another `-0.0020` KL vs `fp8` all-reduce wire (`0.0625` vs `0.0645`) with no measurable latency penalty over dual-rail 200GbE ConnectX-7 RoCEv2.

## Verification & Known Notes

- **Core 6 coding-agent harness matrix (`raw:all`, `pi:all`, `claude-code`, `codex`, `opencode`, `hermes`; 60 runs, OS zero-telemetry sandbox):** **`60/60` tasks completed `OK`**, with **`42/42` zero-error protocol PASS** on `raw:all` (`18/18` across OpenAI Chat, OpenAI Responses, and Anthropic Messages), `pi:all` (`18/18`), and `claude-code` (`6/6`). `codex` and `opencode` had `0` server/API errors (sandbox blocked client telemetry egress). `hermes` completed all `6/6` tasks `OK`, returning an expected `HTTP 400` only on its background session-title `response_format: json_schema` request because multi-rank speculative decoding does not support `--guided` / `response_format` constraints (`speculative decoding over ranks does not support formats or penalties`).
- **Sampling stability (`sampling-sweep.py`, 65 arms):** **`0.0%` loops, `0.0%` truncations, `0.0%` garbage, and `0.0%` unclosed `<think>` blocks** across all 65 arms (`1,560` completions); `json_recipe_patch` prompted plain text without `response_format` across arms including greedy.
- **16K `longreply` check:** In `bench.py --full`, `bench.py`'s optional `longreply` client script raised `IndexError('list index out of range')` while parsing a response; all other `bench.py --full` stages (`GSM8K`, `HumanEval`, `32K/128K/256K/480K` needles, `42K` toolcall, `10/10` agent tools, prefix cache, Count-200) passed cleanly.

## Other sizes

- Running on a single DGX Spark? See the [1× DGX Spark Tessera recipe](../../1x/exlr8-tessera/README.md) (`bit248-opt`, 1.31M INT4 KV, `54.4 tok/s` code).
- Running on a 96 GB workstation GPU? See the [1× RTX PRO 6000 Blackwell Tessera recipe](../../../rtx-pro-6000/1x/exlr8-tessera/README.md).
- Legacy Docker recipes on DGX Spark: [2× DGX Spark (`exlr8-gr8`)](../exlr8-gr8/README.md), [1× DGX Spark (`exlr8-gr8`)](../../1x/exlr8-gr8/README.md), or [4× DGX Spark (`exlr8-vllm`)](../../4x/exlr8-vllm/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) (`v0.6.6+`, verified on `main` `932a2e55bba5411d2ef95def88c0aa67ef3f7918`)
- Weights: [kindlingai/glm-5.3-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4) (`ed2df048741ed387a9be5d43723057c843a3bcfd`)
- Drafter: [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (`6cc6c481eee930a5139619ed919f78726371adbc`)

## License

Recipe files are Apache-2.0. GLM-5.3-Flash weights are licensed under MIT; [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) is licensed under CC BY-NC-ND 4.0.
