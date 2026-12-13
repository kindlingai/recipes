# GLM-5.3-Flash on 2× DGX Spark TP=2 (Tessera · EXLR8 bit429)

![Recipe Card](docs/card.png)

Native tensor-parallel (`TP=2`) CUDA inference for **Z.ai GLM-5.3-Flash (320B-A18B MoE, native `glm53v` vision encoder, native 1M context)** across **2× NVIDIA DGX Spark (GB10, 256 GB unified total)** linked over dual-rail 200GbE ConnectX-7 RoCEv2 using stock [Tessera](https://github.com/kindlingai/tessera) (**zero env vars required**).

The default profile serves the unified **EXLR8 `bit429`** new weights (`4.29 bpw` K4/K4.5 24L routed experts + K6 shared experts + **BF16 dense layers**, native `fp8_g128` LM head, BF16 compute/activations, BF16 ARX all-reduce wire) from [`kindlingai/glm-5.3-flash-exlr8-k2-k3-k4`](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/v0.3) (`@8e1c3b7d`) with **full `1M` (`1,048,576`) per-chat context**, **`2M` (`2,097,152`) pure FP8 KV** across `8` concurrent slots (`111.27 GB` / `103.63 GiB` per Spark, `+12.98 GB` sizing headroom, **`240/240` `0`-spill kernels**), **adaptive `INT4_G32` DFlash2** speculative decoding with exact 0-TV Gumbel coupling, landmark prefix caching, native **Vision (`glm53v`)**, and model sampling defaults (`T=0.8`, `top_p=0.95`, `top_k=20`, `min_p=0.0`).

Three built-in profiles require zero manual flag changes:
- **`--profile fast` (`bit349`, 3.49 bpw, 2M FP8 KV):** faster single-stream decode (**`86.3` code / `45.6` prose / `103.8` structured / `109.3` counting tok/s**), **`129.3 tok/s` at `C=8`**, and **`2,626 / 2,541 / 2,530 tok/s`** cold prefill (`8K/32K/128K`, `+29.42 GB` headroom/Spark, `22.11 GiB` free post-SparkDash) at `0.06992` inherited weights-bundle KL.
- **`--profile bf16-kv` (`bit429`, 1M lossless BF16 KV):** zero KV quantization drift (`0.00000` KV drift across full `1M` context, `+12.78 GB` headroom/Spark) at **`73.7` code / `110.1` `C=8` tok/s** and **`2,233 / 2,171 / 2,117 tok/s`** prefill.
- **`--profile int4-kv` (`bit429`, 4M INT4 MLA KV):** 4× full `1M` context KV pool (`4,194,304` tokens across `8` slots, `+10.70 GB` headroom/Spark) at **`72.7` code / `108.5` `C=8` tok/s** and **`2,290 / 2,236 / 2,256 tok/s`** prefill.

## Results

Measured 2026-12-12 on 2× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GB unified each, 256 GB total) over dual-rail 200GbE ConnectX-7 RoCEv2 (`--moe tp --sums arx --sum-wire bf16`) on stock `kindlingai/tessera` `main` `2f56e4bbd0acb4a452af450ae56b212691953215` (`v0.7.2-5-g2f56e4bbd`, includes PRs `#3088` and `#3091`) using `bench.py --effort low --runs 3` and `kindlingai/realmark` (`957f600d`); released **`v0.7.3`** (`f06c54f9af836a3db6ce72f171008b6a52236af3`) was additionally verified on 2× DGX Spark for `recipe` parse, byte-identical `size`, `check-kernels --arch sm_121a --max-spills 0` across all 4 profiles, and live TP=2 boot + 3-prompt smoke (`HTTP 200`, `68.3%` DFlash2 accept, `0 MiB` swap delta). Every profile passed with `0` suspect replies, `0` failed streams, `0` kernel spills, and `0 MiB` swap delta across SparkDash:

| Profile | Manifest (bpw) | KV Pool | Code C=1 | Prose C=1 | Struct C=1 | C=4 / C=8 Agg | 8K / 32K / 128K Prefill | Full-Vocab KL | Need / Spark |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Default (`bit429-2m-fp8`)** | **`bit429` (4.29)** | **2M FP8** | **`68.6`** | **`40.5`** | **`86.7`** | **`83.4` / `112.7`** | **`1,904` / `2,454` / `2,302`** | **`0.04356`**\* | **`103.63 GiB`** |
| **`--profile fast`** | **`bit349` (3.49)** | **2M FP8** | **`86.3`** | **`45.6`** | **`103.8`** | **`93.8` / `129.3`** | **`2,626` / `2,541` / `2,530`** | **`0.06992`**† | **`88.37 GiB`** |
| **`--profile bf16-kv`** | **`bit429` (4.29)** | **1M BF16** | **`73.7`** | **`38.6`** | **`87.2`** | **`82.9` / `110.1`** | **`2,233` / `2,171` / `2,117`** | **`0.04356`**‡ | **`103.79 GiB`** |
| **`--profile int4-kv`** | **`bit429` (4.29)** | **4M INT4** | **`72.7`** | **`38.6`** | **`88.7`** | **`82.1` / `108.5`** | **`2,290` / `2,236` / `2,256`** | `bit429` + INT4 KV§ | **`105.69 GiB`** |

\*Measured directly on 2× DGX Spark TP=2 (`kl-eval`, `32×2048` = `65,504` positions, `chunk=512`, `bit429`, native `fp8_g128` head, `fp8` KV, `sum_wire=bf16`, `bm=128`, `down_acc=2`, `down_swizzle=2`, barred MXFP8 kernels): **`0.04356`** overall (`CI [0.0362, 0.0522]`, `mw-KL 0.03911`, `in-mix 0.03637`, `WikiText-103 0.05074`, `93.67%` top-1, `99.74%` top-5, `PPL 2.926` vs BF16 `2.925` `[+0.02%]`, `+0.00037` vs `down_acc=0` control `0.04318`). `fast_mla_attend:fp8_q=1` was gated separately on the same harness (`0.04298`, `-0.00020` vs control). Weights-bundle `@8e1c3b7d` reference for `bit429`: `0.04394` (`32×2048`) / `0.04313` (`64×2048`).  
†Inherited `@8e1c3b7d` weights-bundle `32×2048` full-vocab KL (`fp8` KV, native `fp8_g128` head; not re-measured with 2× Spark TP=2 shapes).  
‡Lossless BF16 KV (`0.00000` KV quantization drift on `bit429` weights).  
§INT4 KV quantization delta was not separately re-measured on `bit429 @8e1c3b7d` (on `bit349 @8e1c3b7d` 2× RTX PRO 6000, INT4 KV added `+0.00207` KL vs FP8 KV).

### Default: `bit429` (4.29 bpw, BF16 dense, 2M FP8 KV, 1M ctx, 8 slots, DFlash2) · `bench.py --runs 3`

- **Decode (`C=1`, `77.26%` DFlash2 accept `16,498 / 21,355`, `4.19 tok/step`):** **`68.6 tok/s`** code (`CI 64.2–92.0`), **`40.5 tok/s`** prose (`37.9–46.0`), **`86.7 tok/s`** structured (`74.0–96.3`), **`91.2 tok/s`** counting (`90.6–92.4`).
- **Continuous-Batched Concurrency (`8` slots, `0` failed):** **`50.0`** (`C=1`), **`69.5`** (`C=2`), **`83.4`** (`C=4`), **`112.7 tok/s`** (`C=8`).
- **Cold Prefill & Prefix Cache:** **`1,904 tok/s`** at 8K (`4.33 s` cold / **`0.27 s`** cached), **`2,454 tok/s`** at 32K (`13.34 s` / **`0.25 s`**), **`2,302 tok/s`** at 128K (`56.93 s` / **`0.34 s`**).
- **Sizing, Memory & Kernels (`tesserax size`, `check-kernels --arch sm_121a --max-spills 0`):** **`111.27 GB` (`103.63 GiB`)** need per Spark (`84.76 GiB` weights + `12.48 GiB` 2M FP8 KV + `5.75 GiB` scratch + `0.63 GiB` load copy), **`+12.98 GB` (`+12.09 GiB`)** sizing headroom (`fits=true`), **`240/240` kernels `0` spills** (`NVRTC 13.0`). Single-boot memory timeline: `10.75 / 11.26 GiB` free post-boot → `6.70 / 7.33 GiB` post-SparkDash (`0 MiB` swap delta) → `6.46 / 7.29 GiB` post-Vision → `3.79 / 4.42 GiB` post-RealMark (`+0.9 GiB` host swap on rank 0) → `4.34 / 4.65 GiB` post-soak → `2.11 / 4.14 GiB` post-110-task Tier-4 harness (`+2.1 / +3.0 GiB` swap), with `0` OOMs and `0` API errors.
- **Correctness, Vision & Stability:** **`128K` needle PASS** (`131,061` tok, `0` suspect), Count-200 **`3/3` PASS**, prefix cache **`428/429` PASS**, native `glm53v` **Vision `3/3` PASS** (OCR badge `0.66 s`, color geometry `0.87 s`, bar chart `1.23 s`), and **5-minute `C=2` stability soak PASS** (`306.7 s`, `104` requests, `15,961` tokens, `52.0 tok/s` agg, `0` errors, `0` loops).

### Built-In Profiles (`fast`, `bf16-kv`, `int4-kv`) · `bench.py --runs 3`

- **`--profile fast` (`bit349`, 3.49 bpw, MXFP8 dense, 2M FP8 KV):** **`86.3`** code (`82.2–105.2`) / **`45.6`** prose (`44.9–46.2`) / **`103.8`** structured (`91.4–113.2`) / **`109.3`** counting (`108.6–109.7`) tok/s (`76.03%` DFlash2 accept, `4.28 tok/step`); `C=1/2/4/8` **`60.2 / 87.6 / 93.8 / 129.3 tok/s`**; cold prefill **`2,626 / 2,541 / 2,530 tok/s`** (`0.23 / 0.21 / 0.21 s` cached); `128K` needle PASS (`131,146` tok), Count-200 `3/3`, cache `424/425`; **`94.89 GB` (`88.37 GiB`)**/Spark (`+29.42 GB` headroom, `22.11 GiB` free post-T1, `0 MiB` swap delta, **`230/230` `0` spills**).
- **`--profile bf16-kv` (`bit429`, 1M lossless BF16 KV):** **`73.7`** code / **`38.6`** prose / **`87.2`** structured / **`89.8`** counting tok/s (`75.12%` accept, `4.28 tok/step`); `C=1/2/4/8` **`49.1 / 71.9 / 82.9 / 110.1 tok/s`**; cold prefill **`2,233 / 2,171 / 2,117 tok/s`** (`0.27 / 0.27 / 0.25 s` cached); `128K` needle PASS (`130,655` tok), Count-200 `3/3`, cache `427/428`; **`111.44 GB` (`103.79 GiB`)**/Spark (`+12.78 GB` headroom, `6.63 GiB` free post-T1, `0 MiB` swap delta, **`239/239` `0` spills**).
- **`--profile int4-kv` (`bit429`, 4M INT4 MLA KV):** **`72.7`** code / **`38.6`** prose / **`88.7`** structured / **`90.4`** counting tok/s (`76.60%` accept, `4.23 tok/step`); `C=1/2/4/8` **`50.0 / 68.6 / 82.1 / 108.5 tok/s`**; cold prefill **`2,290 / 2,236 / 2,256 tok/s`** (`0.28 / 0.26 / 0.26 s` cached); `128K` needle PASS (`131,054` tok), Count-200 `3/3`, cache `423/424`; **`113.49 GB` (`105.69 GiB`)**/Spark (`+10.70 GB` headroom, `4.54 GiB` free post-T1, `0 MiB` swap delta, **`240/240` `0` spills**).

### Quantization Quality (Full-Vocab KL)

![GLM-5.3-Flash 84–186 GB Quantization Comparison (Full-Vocab KL, Top-1 Match, Perplexity Delta, and Per-Domain Breakdown)](docs/kl.png)

## Quickstart

1. Install **Tessera** (`v0.7.3+`, required for `#3091` `bm=128` / `down_acc=2` prefill knobs) on **both** DGX Sparks:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | TESSERA_VERSION=0.7.3 sh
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

4. Fetch the pinned weights on both ranks (`kindlingai/glm-5.3-flash-exlr8-k2-k3-k4@8e1c3b7d` and `incoai/GLM-5.3-Flash-DFlash2@6cc6c481`), then start **Rank 1** (worker) and **Rank 0** (coordinator serving OpenAI API on `:8100`). Replace peer IPs and `--verbs` HCAs/GIDs from `show_gids` with your ConnectX-7 links:

```bash
# On both nodes (or pass --profile fast to also prefetch bit349 shards):
tesserax --recipe . fetch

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

Switch profiles on both ranks with `--profile fast`, `--profile bf16-kv`, or `--profile int4-kv`:

```bash
tesserax --recipe . --profile fast serve --rank <0|1> --peers <NODE0_IP>:9000,<NODE1_IP>:9000 --verbs <HCA0>:<GID>,<HCA1>:<GID>
tesserax --recipe . --profile bf16-kv serve --rank <0|1> --peers <NODE0_IP>:9000,<NODE1_IP>:9000 --verbs <HCA0>:<GID>,<HCA1>:<GID>
tesserax --recipe . --profile int4-kv serve --rank <0|1> --peers <NODE0_IP>:9000,<NODE1_IP>:9000 --verbs <HCA0>:<GID>,<HCA1>:<GID>
```

5. Test chat completion (omitted sampling parameters automatically inherit `T=0.8`, `top_p=0.95`, `top_k=20`, `min_p=0.0`) and Vision (`glm53v`):

```bash
curl -s http://localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "glm-5.3-flash",
  "messages": [{"role": "user", "content": "Write a concise Python binary search."}],
  "max_tokens": 512
}'
```

## What you need

- **2× NVIDIA DGX Spark (GB10, 128 GB unified memory each, 256 GB total)** linked over dual-rail 200GbE ConnectX-7 RoCEv2 (`sm_121a`)
- **~190 GB** free local NVMe per node for default `bit429` (`186.36 GB` / `173.56 GiB` selective fetch per Hugging Face manifest) + DFlash2 (`2.34 GB` / `2.18 GiB` = `188.70 GB` total), **`~290 GB`** (`289.16 GB`) for `--profile fast` (`bit349` alone), or **`~405 GB`** (`400.42 GB` / `372.92 GiB`) if fetching both `bit429` and `bit349`
- **Tessera** (`kindlingai/tessera` `v0.7.3+`; full Tiers 0–5 measured on `main` `2f56e4bbd`, `recipe`/`size`/`check-kernels`/TP=2 smoke verified on released `v0.7.3` `f06c54f9a`)

## Settings

| Setting (`recipe.toml`) | Default Value | Purpose |
|---|---|---|
| `manifest` | `bit429` | Unified `4.29 bpw` new weights (K4/K4.5 24L routed + K6 shared + BF16 dense; `bit349` in `--profile fast`) |
| `head_dtype` | `fp8_g128` | Native `fp8_g128` LM head (preserves full `0.04356` KL on TP=2) |
| `[lower] compute` / `activations` | `bf16` / `bf16` | Full BF16 Blackwell Tensor Core compute and activations |
| `[lower] barred` | `["tiled_32x32_w16_mxfp8", "bf16_64x64_mxfp8"]` | Avoids slower MXFP8 prefill kernels on 48-SM GB10 |
| `[lower] shape` (prefill) | `bm=128`, `down_acc=2`, `down_swizzle=4`, `fp8_q=1`, `kv_l1=1`, `score_batch=512`, `tile_groups=256` | Enables `#3091` WG2 `BM=128` MXFP8 MoE prefill + BF16 direct atomics (`down_acc=2` KL-gated at `down_swizzle=2`) and tuned MLA/indexer tiles |
| `[lower] shape` (TP=2 decode) | `mhc_post_rms:enable=0` (`rows=1..255`), `min_rows_per_expert=1` (`rows=33..127`), `ranks:own_rows=256` | Eliminates 1-CTA `mhc_post_rms` stall, `rows=33..63` unfused MoE dead zone, and `C=8` `reduce_scatter` skew |
| `kv_dtype` / `kv_cache_tokens` | `fp8` / `2097152` | `2M` pure FP8 KV (`12.48 GiB`/Spark; `1M` BF16 in `bf16-kv`, `4M` INT4 in `int4-kv`) |
| `max_model_len` / `max_batch_rows` | `1048576` / `8192` | Full native `1M` context per request with balanced `5.75 GiB` scratch footprint |
| `slots` | `8` | `8` concurrent continuous-batched slots |
| `moe` / `sums` / `sum_wire` | `tp` / `arx` / `bf16` | Tensor-parallel MoE + dual-rail RoCEv2 GPU-direct BF16 all-reduce |
| `[weights].extra.draft` | `GLM-5.3-Flash-DFlash2` (`quant="int4_all"`) | Adaptive `INT4_G32` DFlash2 (`spec_adaptive=true`, `gumbel_coupled=1`, `draft_temp_cap=400`, `75.1–77.3%` accept) |
| `reuse_prefix` | `true` | Landmark prefix cache reuse (`0.21–0.34 s` cached TTFT up to 128K; `96.42%` hit rate on RealMark) |
| `default_reasoning_effort` | `low` | Default thinking budget balance for interactive and agentic workloads |
| `sampling_defaults` | `model` | Applies `T=0.8`, `top_p=0.95`, `top_k=20`, `min_p=0.0` automatically when omitted |

## RealMark agentic load

![RealMark C=1, 2, 4 on 2× DGX Spark](docs/realmark.png)

Measured 2026-12-12 on the locked default profile (`kindlingai/tessera` `main` `2f56e4bbd`, EXLR8 `bit429`, `2M` pure FP8 KV, `8` slots, adaptive `int4_all` DFlash2, `reuse_prefix = true`, `default_reasoning_effort = "low"`) with `kindlingai/realmark` (`957f600d`, `--lanes 1 2 4 --probe`, server-default temperature): **RIPAL `1,482.5` Grade `B-`**, **`48/48` tasks completed**, **`0` API errors**, **`96.42%` prefix cache hits** (`14,350,178 / 14,882,942` prompt tokens across `197` records; `100%` probe cache hit), **`2,358 t/s` `C=1` prefill floor**, `2,133 t/s` probe fresh, `65.04%` DFlash2 acceptance (`25,736 / 39,568`), and `0.28 s` idle TTFT (note: `C=1`, `C=2`, and `C=4` logged `mix_valid=False` with input/output word ratios `2.49 / 2.48 / 2.33`, and `4` tasks across the 48 completions carried major-word-corruption footnotes, shown verbatim in the card above):

- **`C=1`:** **`1,214.4`** (`39.0 t/s` decode, `864.6 t/s` prefill, `95K` ctx, `16/16`, `77.5% C+`)
- **`C=2`:** **`1,505.8`** (`53.9 t/s` agg decode, `1,186.2 t/s` prefill, `165K` ctx, `16/16`, `77.3% C+`)
- **`C=4`:** **`1,781.8`** (`75.4 t/s` agg decode, `994.4 t/s` prefill, `305K` ctx, `16/16`, **`92% A-`**)

## Verification & Known Notes

- **Zero-telemetry coding-agent matrix (`recipe-harness-tests`, `raw:all` + 5/6 Core 6 harnesses; `dsh` absent on macOS test host):** **`110/110` tasks completed `OK` (`100%`)**. Protocol results were **`33/33` zero-error PASS** on `raw:all` (`openai_chat`, `openai_responses`, `anthropic_messages`), **`33/33` zero-error PASS** on `pi:all`, **`11/11` zero-error PASS** on `claude-code`, and `0` server/wire errors on `codex` (`11/11` OK) and `opencode` (`11/11` OK). `hermes` completed `11/11` tasks `OK`, recording `11` expected `HTTP 400` responses only on its background session-title `response_format` request because multi-rank speculative decoding does not support `--guided` / `response_format` (`speculative decoding over ranks does not support formats or penalties`), plus `1` self-corrected model-side `invalid_tool_schema`. The matrix report headline is **`FAIL` (`44/77` protocol clean)** due to `119` client-CLI `telemetry_egress_attempt` connections blocked by the macOS loopback sandbox (`codex`, `opencode`, `hermes`) plus the expected `hermes` `response_format` `HTTP 400`s.
- **Sampling sweep (`sampling-sweep.py --preset quick`, 11 arms):** **`0.0%` loops, `0.0%` truncations, and `0.0%` unclosed `<think>`** across all 11 arms, **but all 11 arms failed the `>=95%` unguided `json_rate` gate** (`NO PASSING PROFILE FOUND`: greedy and upstream `generation_config` scored `0.8292` with `91.7%` pass / `66.7%` unguided JSON; `T=0.6..1.0` arms scored `0.7437` with `87.5%` pass / `50.0%` unguided JSON). `T=0.8, top_p=0.95, top_k=20, min_p=0.0` is retained from verified Spark defaults.

## Other sizes

- Running on a single DGX Spark? See the [1× DGX Spark Tessera recipe](../../1x/exlr8-tessera/README.md) (`bit248`, `512K` FP8 KV, RIPAL `1,275.0 B`).
- Running on discrete workstation GPUs? See [1× RTX PRO 6000 Blackwell (Tessera)](../../../rtx-pro-6000/1x/exlr8-tessera/README.md) or [2× RTX PRO 6000 Blackwell (Tessera)](../../../rtx-pro-6000/2x/exlr8-tessera/README.md).
- Running on Apple Silicon? See [1× Mac Studio (Tessera)](../../../mac-studio/1x/exlr8-tessera/README.md).
- Legacy Docker recipes on DGX Spark: [2× DGX Spark (`exlr8-gr8`)](../exlr8-gr8/README.md), [1× DGX Spark (`exlr8-gr8`)](../../1x/exlr8-gr8/README.md), or [4× DGX Spark (`exlr8-vllm`)](../../4x/exlr8-vllm/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) (`v0.7.3+`; released `v0.7.3` `f06c54f9af836a3db6ce72f171008b6a52236af3` verified for `recipe`/`size`/`check-kernels`/TP=2 smoke; full Tiers 0–5 benchmarks measured on `main` `2f56e4bbd0acb4a452af450ae56b212691953215`, `v0.7.2-5-g2f56e4bbd`)
- Weights: [kindlingai/glm-5.3-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/v0.3) (`8e1c3b7d817f294734cdd9cc013f5a8b118f27b7`)
- Drafter: [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (`6cc6c481eee930a5139619ed919f78726371adbc`)

## License

Recipe files are Apache-2.0. GLM-5.3-Flash weights are licensed under MIT; [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) is licensed under CC BY-NC-ND 4.0.
