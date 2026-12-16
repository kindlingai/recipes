# GLM-5.3-Flash on 2× DGX Spark TP=2 (Tessera · EXLR8 bit429)

![Recipe Card](docs/card.png)

Native tensor-parallel (`TP=2`) CUDA inference for **Z.ai GLM-5.3-Flash (320B-A18B MoE, native `glm53v` vision encoder, native 1M context)** across **2× NVIDIA DGX Spark (GB10, 256 GB unified total)** linked over dual-rail 200GbE ConnectX-7 RoCEv2 using stock [Tessera](https://github.com/kindlingai/tessera) (**zero env vars required**).

The default profile serves the unified **EXLR8 `bit429`** new weights (`4.29 bpw` K4/K4.5 24L routed experts + K6 shared experts + **BF16 dense layers**, native `fp8_g128` LM head, BF16 compute/activations, BF16 ARX all-reduce wire) from [`kindlingai/glm-5.3-flash-exlr8-k2-k3-k4`](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/v0.3) (`@8e1c3b7d`) with **full `1M` (`1,048,576`) per-chat context**, **`2M` (`2,097,152`) pure FP8 KV** across `8` concurrent slots (`111.60 GB` / `103.94 GiB` per Spark on Tessera `v0.8.2`), **adaptive `INT4_G32` DFlash2** speculative decoding with exact 0-TV Gumbel coupling, **native TP=2 guided decoding (`guided = true`)**, **concurrent decode-friendly prefill chunking (`batch:prefill_rows = 1024`)**, landmark prefix caching, native **Vision (`glm53v`)**, and model sampling defaults (`T=0.8`, `top_p=0.95`, `top_k=20`, `min_p=0.0`).

Three built-in profiles require zero manual flag changes:
- **`--profile fast` (`bit349`, 3.49 bpw, 2M FP8 KV):** faster single-stream decode (**`84.5` code / `44.6` prose / `101.6` structured / `108.4` counting tok/s**), **`128.6 tok/s` at `C=8`**, and **`1,708 / 2,513 / 2,555 tok/s`** cold prefill (`8K/32K/128K`, `+28.74 GB` headroom/Spark, `21.46 GiB` free post-SparkDash) at `0.06992` inherited weights-bundle KL.
- **`--profile bf16-kv` (`bit429`, 1M lossless BF16 KV):** zero KV quantization drift (`0.00000` KV drift across full `1M` context, `+13.46 GB` headroom/Spark) at **`74.7` code / `106.4` `C=8` tok/s** and **`1,823 / 2,153 / 2,075 tok/s`** prefill.
- **`--profile int4-kv` (`bit429`, 4M INT4 MLA KV):** 4× full `1M` context KV pool (`4,194,304` tokens across `8` slots, `+11.15 GB` headroom/Spark) at **`70.4` code / `107.5` `C=8` tok/s** and **`1,855 / 2,228 / 2,201 tok/s`** prefill.

## Results

Measured 2026-12-13 on 2× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GB unified each, 256 GB total) over dual-rail 200GbE ConnectX-7 RoCEv2 (`--moe tp --sums arx --sum-wire bf16`) on **released `v0.7.3` `f06c54f9`** (`kindlingai/tessera` `v0.7.3` commit `f06c54f9af836a3db6ce72f171008b6a52236af3`, installed via the pinned Quickstart command below) using `bench.py --effort low --runs 3` across all 4 profiles, native `glm53v` Vision `3/3`, `tesserax size`, `check-kernels --arch sm_121a --max-spills 0`, and TP=2 full-vocab `32×2048` `kl-eval`. RealMark (`kindlingai/realmark` `957f600d`), sampling sweep, coding-agent harness matrix, and 5-minute soak below were measured 2026-12-12 on identical `recipe.toml` and weights pins using `main` `2f56e4bbd`. Every profile passed with `0` suspect replies, `0` failed streams, `0` kernel spills, and `0 MiB` swap delta across SparkDash:

| Profile | Manifest (bpw) | KV Pool | Code C=1 | Prose C=1 | Struct C=1 | C=4 / C=8 Agg | 8K / 32K / 128K Prefill | Full-Vocab KL | Need / Spark |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Default (`bit429-2m-fp8`)** | **`bit429` (4.29)** | **2M FP8** | **`71.8`** | **`37.3`** | **`88.0`** | **`82.3` / `113.4`** | **`2,343` / `2,447` / `2,215`** | **`0.04447`**\* | **`103.63 GiB`** |
| **`--profile fast`** | **`bit349` (3.49)** | **2M FP8** | **`84.5`** | **`44.6`** | **`101.6`** | **`94.5` / `128.6`** | **`1,708` / `2,513` / `2,555`** | **`0.06992`**† | **`88.37 GiB`** |
| **`--profile bf16-kv`** | **`bit429` (4.29)** | **1M BF16** | **`74.7`** | **`39.3`** | **`88.3`** | **`81.0` / `106.4`** | **`1,823` / `2,153` / `2,075`** | `bit429` + BF16 KV‡ | **`103.79 GiB`** |
| **`--profile int4-kv`** | **`bit429` (4.29)** | **4M INT4** | **`70.4`** | **`38.3`** | **`88.4`** | **`84.9` / `107.5`** | **`1,855` / `2,228` / `2,201`** | `bit429` + INT4 KV§ | **`105.69 GiB`** |

\*Measured directly on 2× DGX Spark TP=2 on **released `v0.7.3` `f06c54f9`** (`kl-eval`, `32×2048` = `65,504` positions, `chunk=512`, `bit429`, native `fp8_g128` head, `fp8` KV, `sum_wire=bf16`, full active `recipe.toml` `[lower]` stack including `bm=128`, `down_acc=2`, `down_swizzle=4`, `fp8_q=1`, `kv_l1=1`, `pre_bm=64`, `ranks:own_rows=256`, `scalar_wy=1`, `score_batch=512`, `tile_groups=256`, barred MXFP8 kernels): **`0.04447`** overall (`CI [0.0364, 0.0539]`, `mw-KL 0.03950`, `in-mix 0.03798`, `WikiText-103 0.05095`, `93.61%` top-1, `99.74%` top-5, `PPL 2.924` vs BF16 `2.925` `[-0.04%]`). On the exact `down_swizzle=2` parity harness (`bm=128`, `down_acc=2`, `down_swizzle=2`, barred MXFP8) on released `v0.7.3` `f06c54f9`: **`0.04344`** overall (`CI [0.0362, 0.0519]`, `mw-KL 0.03891`, `in-mix 0.03563`, `WikiText-103 0.05124`, `93.61%` top-1, `99.73%` top-5, `PPL 2.929` `[+0.13%]`, `-0.00012` vs `main` `2f56e4bbd`'s `0.04356`). Weights-bundle `@8e1c3b7d` reference for `bit429`: `0.04394` (`32×2048`) / `0.04313` (`64×2048`).  
†Inherited `@8e1c3b7d` weights-bundle `32×2048` full-vocab KL (`fp8` KV, native `fp8_g128` head; not re-measured with 2× Spark TP=2 shapes).  
‡Lossless BF16 KV (`0.00000` KV quantization drift on `bit429` weights; not separately re-measured in `kl-eval`; FP8 KV reference `0.04447` on full recipe stack).  
§INT4 KV quantization delta was not separately re-measured on `bit429 @8e1c3b7d` (on `bit349 @8e1c3b7d` 2× RTX PRO 6000, INT4 KV added `+0.00207` KL vs FP8 KV).

### Tessera `v0.8.2` Upgrade & Live 2× Spark A/B Verification (2026-12-16)

Rebased `recipe.toml` onto released **Tessera `v0.8.2`** (`73714f42`) with `batch:prefill_rows = 1024` (`#3270`), native TP=2+DFlash2 `guided = true` (`#3348`), and `v0.7.5+` GB10 `sm_121` kernel tuning (`down_btab_l1 = 0`, `mhc_post_rms:enable = 0` for `rows=1..512`, `fast_mla_attend_64:kv_l1 = 1`, `score_batch = 1024`, `trellis_turned:prefill_swizzle = 16`, `trellis_turned:splits,rows=1..1 = 3`). Direct side-by-side A/B on 2× DGX Spark TP=2 over dual-rail 200GbE ConnectX-7 RoCEv2 (`MTU 9000`, `v0.8.2`):

- **Concurrent decode during overlapping `14.6K` cold prefill (`batch:prefill_rows = 1024`):** max inter-token freeze dropped **`-78%`** from **`3,478.6 ms`** (`3` stalls > 1 s) to **`770.2 ms`** (**`0` stalls > 1 s**), while keeping active decode at `21.4 tok/s`.
- **Solo cold prefill & decode parity:** solo `58.4K` cold prefill improved **`+2.9%`** (`28,894 ms` / `2,020 tok/s` → **`28,078 ms` / `2,078 tok/s`**), solo `14.6K` prefill held parity (`6,731 ms` → `6,728 ms` / `2,173 tok/s`), matched 2-run code `C=1` improved `39.1` → **`41.9 tok/s`** (`+7.2%`), prose (`38.4 tok/s`) and structured (`71.8 tok/s`) held parity, and `C=4` server aggregate held parity (`89.0` → `88.0 tok/s`, `77.1 tok/s` client wall).
- **Native TP=2 guided decoding (`guided = true`):** strict `json_schema` completions pass natively over TP=2 + adaptive DFlash2 at **`48.1 tok/s`**, resolving the prior `v0.7.3` `HTTP 400` limitation on structured outputs.
- **Sizing (`tesserax v0.8.2 size`):** **`111.60 GB` (`103.94 GiB`)** need/Spark (`91.34 GB` weights + `13.40 GB` KV + `6.17 GB` scratch [unchanged] + `0.68 GB` load copy), with `8.85 / 9.67 GiB` free post-58K prefill. Full SparkDash, Vision, KL, and RealMark tables below retain their certified `v0.7.3` provenance on identical `@8e1c3b7d` weights and DFlash2 drafter.

### Default: `bit429` (4.29 bpw, BF16 dense, 2M FP8 KV, 1M ctx, 8 slots, DFlash2) · `bench.py --runs 3` (released `v0.7.3` `f06c54f9`)

- **Decode (`C=1`, `74.37%` DFlash2 accept `16,717 / 22,479`, `4.43 tok/step`):** **`71.8 tok/s`** code (`CI 70.6–73.4`), **`37.3 tok/s`** prose (`34.3–40.1`), **`88.0 tok/s`** structured (`76.8–96.6`), **`89.1 tok/s`** counting (`86.5–91.0`).
- **Continuous-Batched Concurrency (`8` slots, `0` failed):** **`50.3`** (`C=1`), **`69.6`** (`C=2`), **`82.3`** (`C=4`), **`113.4 tok/s`** (`C=8`).
- **Cold Prefill & Prefix Cache:** **`2,343 tok/s`** at 8K (`3.52 s` cold / **`0.28 s`** cached), **`2,447 tok/s`** at 32K (`13.37 s` / **`0.25 s`**), **`2,215 tok/s`** at 128K (`59.20 s` / **`0.25 s`**).
- **Sizing, Memory & Kernels (`tesserax size`, `check-kernels --arch sm_121a --max-spills 0`):** **`111.27 GB` (`103.63 GiB`)** need per Spark (`84.76 GiB` weights + `12.48 GiB` 2M FP8 KV + `5.75 GiB` scratch + `0.63 GiB` load copy), **`+14.56 GB` (`+13.56 GiB`)** sizing headroom (`fits=true`), **`240/240` kernels `0` spills** (`NVRTC 13.0`). Memory timeline on released `v0.7.3`: `10.57 / 11.77 GiB` free post-boot → `4.87 / 7.64 GiB` post-SparkDash (`0 MiB` swap delta) → `4.99 / 7.58 GiB` post-Vision (`0 MiB` swap delta). Prior full single-boot T1+Vision+RealMark+soak+Tier-4 endurance minimum on `main` `2f56e4bbd`: `2.11 / 4.14 GiB` free post-110-task Tier-4 harness, with `0` OOMs and `0` API errors.
- **Correctness, Vision & Stability:** **`128K` needle PASS** (`131,107` tok, `0` suspect), Count-200 **`3/3` PASS**, prefix cache **`421/422` PASS**, native `glm53v` **Vision `3/3` PASS** on released `v0.7.3` (OCR badge `8.64 s` cold vision compile, color geometry `0.90 s`, bar chart `1.12 s`), and **5-minute `C=2` stability soak PASS** (`2f56e4bbd`: `306.7 s`, `104` requests, `15,961` tokens, `52.0 tok/s` agg, `0` errors, `0` loops).

### Built-In Profiles (`fast`, `bf16-kv`, `int4-kv`) · `bench.py --runs 3` (released `v0.7.3` `f06c54f9`)

- **`--profile fast` (`bit349`, 3.49 bpw, MXFP8 dense, 2M FP8 KV):** **`84.5`** code (`79.9–104.9`) / **`44.6`** prose (`42.8–46.0`) / **`101.6`** structured (`89.3–111.4`) / **`108.4`** counting (`108.2–108.6`) tok/s (`76.82%` DFlash2 accept, `4.29 tok/step`); `C=1/2/4/8` **`60.1 / 80.1 / 94.5 / 128.6 tok/s`**; cold prefill **`1,708 / 2,513 / 2,555 tok/s`** (`0.24 / 0.21 / 0.30 s` cached); `128K` needle PASS (`131,149` tok), Count-200 `3/3`, cache `427/428`; **`94.89 GB` (`88.37 GiB`)**/Spark (`+28.74 GB` headroom, `21.46 GiB` free post-T1, `0 MiB` swap delta, **`230/230` `0` spills**).
- **`--profile bf16-kv` (`bit429`, 1M lossless BF16 KV):** **`74.7`** code (`71.9–91.5`) / **`39.3`** prose (`38.2–41.7`) / **`88.3`** structured (`77.8–95.8`) / **`88.8`** counting (`86.2–90.2`) tok/s (`75.81%` accept, `4.23 tok/step`); `C=1/2/4/8` **`48.0 / 70.0 / 81.0 / 106.4 tok/s`**; cold prefill **`1,823 / 2,153 / 2,075 tok/s`** (`0.27 / 0.26 / 0.25 s` cached); `128K` needle PASS (`131,111` tok), Count-200 `3/3`, cache `428/429`; **`111.44 GB` (`103.79 GiB`)**/Spark (`+13.46 GB` headroom, `5.30 GiB` free post-T1, `0 MiB` swap delta, **`239/239` `0` spills**).
- **`--profile int4-kv` (`bit429`, 4M INT4 MLA KV):** **`70.4`** code (`69.0–72.3`) / **`38.3`** prose (`35.9–42.8`) / **`88.4`** structured (`78.4–95.5`) / **`88.3`** counting (`86.0–90.0`) tok/s (`76.10%` accept, `4.30 tok/step`); `C=1/2/4/8` **`50.5 / 69.6 / 84.9 / 107.5 tok/s`**; cold prefill **`1,855 / 2,228 / 2,201 tok/s`** (`0.29 / 0.26 / 0.26 s` cached); `128K` needle PASS (`131,060` tok), Count-200 `3/3`, cache `426/427`; **`113.49 GB` (`105.69 GiB`)**/Spark (`+11.15 GB` headroom, `2.86 GiB` free post-T1, `0 MiB` swap delta, **`240/240` `0` spills**).

### Quantization Quality (Full-Vocab KL)

![GLM-5.3-Flash 84–186 GB Quantization Comparison (Full-Vocab KL, Top-1 Match, Perplexity Delta, and Per-Domain Breakdown)](docs/kl.png)

## Quickstart

1. Install **Tessera** (`v0.8.2+`, required for `#3270` `batch:prefill_rows` and `#3348` TP=2+DFlash2 `guided = true`) on **both** DGX Sparks:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | TESSERA_VERSION=0.8.2 sh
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
- **Tessera** (`kindlingai/tessera` `v0.8.2+`; `v0.8.2` `73714f42` verified for sizing, `batch:prefill_rows=1024` concurrent decode latency, native TP=2 `guided=true`, and 14.6K/58.4K prefill + decode A/B; full Tiers 0–1 across all 4 profiles, Vision `3/3`, and TP=2 full-vocab KL inherited from released `v0.7.3` `f06c54f9`; RealMark, sampling sweep, Tier-4 harness, and 5-min soak from `main` `2f56e4bbd`)

## Settings

| Setting (`recipe.toml`) | Default Value | Purpose |
|---|---|---|
| `manifest` | `bit429` | Unified `4.29 bpw` new weights (K4/K4.5 24L routed + K6 shared + BF16 dense; `bit349` in `--profile fast`) |
| `head_dtype` | `fp8_g128` | Native `fp8_g128` LM head (`0.04447` full-recipe / `0.04344` parity TP=2 KL on released `v0.7.3`) |
| `[lower] compute` / `activations` | `bf16` / `bf16` | Full BF16 Blackwell Tensor Core compute and activations |
| `[lower] barred` | `["tiled_32x32_w16_mxfp8", "bf16_64x64_mxfp8"]` | Avoids slower MXFP8 prefill kernels on 48-SM GB10 |
| `[lower] shape` (prefill) | `bm=128`, `down_acc=2`, `down_swizzle=4`, `down_btab_l1=0`, `fp8_q=1`, `fast_mla_attend_64:kv_l1=1`, `score_batch=1024`, `tile_groups=256`, `trellis_turned:prefill_swizzle=16` | Enables `#3091` WG2 `BM=128` MXFP8 MoE prefill + BF16 direct atomics (`down_acc=2`), direct-L2 book-table loads, and GB10 `sm_121` MLA/indexer/shared-expert tiles |
| `[lower] shape` (TP=2 decode & concurrency) | `batch:prefill_rows=1024`, `mhc_post_rms:enable=0` (`rows=1..512`), `min_rows_per_expert=1` (`rows=33..127`), `ranks:own_rows=256`, `trellis_turned:splits=3` (`rows=1..1`) | Caps concurrent prefill chunks during active decode (cutting max freeze `-78%` without capping solo `8192`-row prefill) and tunes TP=2 GB10 decode kernels |
| `guided` | `true` | Native structured outputs (`json_object` / `json_schema`) over TP=2 + adaptive DFlash2 (`v0.8.2+`, `#3348`) |
| `kv_dtype` / `kv_cache_tokens` | `fp8` / `2097152` | `2M` pure FP8 KV (`12.48 GiB`/Spark; `1M` BF16 in `bf16-kv`, `4M` INT4 in `int4-kv`) |
| `max_model_len` / `max_batch_rows` | `1048576` / `8192` | Full native `1M` context per request with balanced `5.75 GiB` scratch footprint |
| `slots` | `8` | `8` concurrent continuous-batched slots |
| `moe` / `sums` / `sum_wire` | `tp` / `arx` / `bf16` | Tensor-parallel MoE + dual-rail RoCEv2 GPU-direct BF16 all-reduce |
| `[weights].extra.draft` | `GLM-5.3-Flash-DFlash2` (`quant="int4_all"`) | Adaptive `INT4_G32` DFlash2 (`spec_adaptive=true`, `gumbel_coupled=1`, `draft_temp_cap=400`, `74.4–76.8%` accept) |
| `reuse_prefix` | `true` | Landmark prefix cache reuse (`0.21–0.30 s` cached TTFT up to 128K; `96.42%` hit rate on RealMark) |
| `default_reasoning_effort` | `low` | Default thinking budget balance for interactive and agentic workloads |
| `sampling_defaults` | `model` | Applies `T=0.8`, `top_p=0.95`, `top_k=20`, `min_p=0.0` automatically when omitted |

## RealMark agentic load

![RealMark C=1, 2, 4 on 2× DGX Spark](docs/realmark.png)

Measured 2026-12-12 on the locked default profile (`kindlingai/tessera` `main` `2f56e4bbd`, EXLR8 `bit429`, `2M` pure FP8 KV, `8` slots, adaptive `int4_all` DFlash2, `reuse_prefix = true`, `default_reasoning_effort = "low"`) with `kindlingai/realmark` (`957f600d`, `--lanes 1 2 4 --probe`, server-default temperature): **RIPAL `1,482.5` Grade `B-`**, **`48/48` tasks completed**, **`0` API errors**, **`96.42%` prefix cache hits** (`14,350,178 / 14,882,942` prompt tokens across `197` records; `100%` probe cache hit), **`2,358 t/s` `C=1` prefill floor**, `2,133 t/s` probe fresh, `65.04%` DFlash2 acceptance (`25,736 / 39,568`), and `0.28 s` idle TTFT (note: `C=1`, `C=2`, and `C=4` logged `mix_valid=False` with input/output word ratios `2.49 / 2.48 / 2.33`, and `4` tasks across the 48 completions carried major-word-corruption footnotes, shown verbatim in the card above):

- **`C=1`:** **`1,214.4`** (`39.0 t/s` decode, `864.6 t/s` prefill, `95K` ctx, `16/16`, `77.5% C+`)
- **`C=2`:** **`1,505.8`** (`53.9 t/s` agg decode, `1,186.2 t/s` prefill, `165K` ctx, `16/16`, `77.3% C+`)
- **`C=4`:** **`1,781.8`** (`75.4 t/s` agg decode, `994.4 t/s` prefill, `305K` ctx, `16/16`, **`92% A-`**)

## Verification & Known Notes

- **Zero-telemetry coding-agent matrix (`recipe-harness-tests`, `raw:all` + 5/6 Core 6 harnesses; `dsh` absent on macOS test host; measured on `2f56e4bbd` prior to `v0.8.2`):** **`110/110` tasks completed `OK` (`100%`)**. Protocol results were **`33/33` zero-error PASS** on `raw:all` (`openai_chat`, `openai_responses`, `anthropic_messages`), **`33/33` zero-error PASS** on `pi:all`, **`11/11` zero-error PASS** on `claude-code`, and `0` server/wire errors on `codex` (`11/11` OK) and `opencode` (`11/11` OK). On `v0.7.3`/`2f56e4bbd`, `hermes` completed `11/11` tasks `OK` with `11` expected `HTTP 400` responses on its background session-title `response_format` request because multi-rank speculative decoding did not yet support `--guided` / `response_format`; **Tessera `v0.8.2` (`#3348`) enables `guided = true` natively over TP=2 + DFlash2** (verified with strict `json_schema` returning `HTTP 200` at `48.1 tok/s`). The prior matrix report headline was **`FAIL` (`44/77` protocol clean)** due to `119` client-CLI `telemetry_egress_attempt` connections blocked by the macOS loopback sandbox (`codex`, `opencode`, `hermes`) plus those pre-`v0.8.2` `hermes` `HTTP 400`s.
- **Sampling sweep (`sampling-sweep.py --preset quick`, 11 arms):** **`0.0%` loops, `0.0%` truncations, and `0.0%` unclosed `<think>`** across all 11 arms, **but all 11 arms failed the `>=95%` unguided `json_rate` gate** (`NO PASSING PROFILE FOUND`: greedy and upstream `generation_config` scored `0.8292` with `91.7%` pass / `66.7%` unguided JSON; `T=0.6..1.0` arms scored `0.7437` with `87.5%` pass / `50.0%` unguided JSON). `T=0.8, top_p=0.95, top_k=20, min_p=0.0` is retained from verified Spark defaults.

## Other sizes

- Running on a single DGX Spark? See the [1× DGX Spark Tessera recipe](../../1x/exlr8-tessera/README.md) (`bit248`, `512K` FP8 KV, RIPAL `1,275.0 B`).
- Running on discrete workstation GPUs? See [1× RTX PRO 6000 Blackwell (Tessera)](../../../rtx-pro-6000/1x/exlr8-tessera/README.md) or [2× RTX PRO 6000 Blackwell (Tessera)](../../../rtx-pro-6000/2x/exlr8-tessera/README.md).
- Running on Apple Silicon? See [1× Mac Studio (Tessera)](../../../mac-studio/1x/exlr8-tessera/README.md).
- Legacy Docker recipes on DGX Spark: [2× DGX Spark (`exlr8-gr8`)](../exlr8-gr8/README.md), [1× DGX Spark (`exlr8-gr8`)](../../1x/exlr8-gr8/README.md), or [4× DGX Spark (`exlr8-vllm`)](../../4x/exlr8-vllm/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) (released **`v0.8.2`** `73714f42a7314370980f99fac662b37c3b572839`, Linux ARM64 binary SHA256 `3ecd30780f52014ec74245b368402c25d491be673437b1384347b6f735eb172a` — verified for `tesserax size`, `batch:prefill_rows=1024` concurrent decode stall A/B, native TP=2 `guided=true`, and 14.6K/58.4K prefill + decode A/B; prior full Tier 0–1 SparkDash across all 4 profiles, Vision `3/3`, and Default `bit429` TP=2 full-vocab KL inherited from released **`v0.7.3`** `f06c54f9af836a3db6ce72f171008b6a52236af3`, Linux ARM64 SHA256 `ef3686dcaa59f9c484de1abddc4e1f6f37b5bb2b1e18597cb896e4ae40a14fda`; RealMark, sampling sweep, Tier-4 harness, and 5-min soak from `main` `2f56e4bbd0acb4a452af450ae56b212691953215`)
- Weights: [kindlingai/glm-5.3-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/v0.3) (`8e1c3b7d817f294734cdd9cc013f5a8b118f27b7`)
- Drafter: [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (`6cc6c481eee930a5139619ed919f78726371adbc`)

## License

Recipe files are Apache-2.0. GLM-5.3-Flash weights are licensed under MIT; [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) is licensed under CC BY-NC-ND 4.0.
