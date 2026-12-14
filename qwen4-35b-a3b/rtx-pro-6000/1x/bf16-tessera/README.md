# Qwen4-35B-A3B on 1× RTX PRO 6000 Blackwell (Tessera · MXFP8 + DFlash2)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** — 35B-A3B MoE backbone (256 experts, 8 routed + 1 shared), 20B sharded PLE n-gram embedding table (mmap-backed in host RAM / NVMe), native BF16 vision tower (3D M-RoPE), and native 1,048,576-token hybrid Gated DeltaNet + Qwen Sparse Attention context — on **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** from official BF16 weights with load-time **MXFP8 repacking of dense linears, all 256 routed 3D MoE experts, and MXFP8 `lm_head`**, **DFlash2 speculative decoding** (`@ec4c13c2`), **scoped 0-spill `sm_120` shape tuning** (`223/223` kernels at `0/0 B` spills), **4.0M pooled FP8 KV across 16 slots** (optional **`--profile kv65m`** for **6.5M pooled NVFP4 KV across 16 slots**), `max_batch_rows = 4096`, `spec:suffix_max = 128`, stateful prefix reuse, guided decoding, and phase-aware sampling defaults (`min_p = 0.15`) in `recipe.toml` using official [Tessera `>=0.7.7`](https://github.com/kindlingai/tessera) (**zero env vars required**).

## Results

Measured `2026-12-14` on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `300 W` stock, `sm_120a`, Threadripper PRO 9955WX, 128 GB DDR5 host RAM, local NVMe) using official `bench.py --effort off --runs 6` (`--runs 3` on `--profile kv65m`) and `kindlingai/realmark` (`ripal-v19`) on official `tesserax v0.7.7` (`db19c14181fb73b92fc6e582f2fa30cfbdebe003`):

### Default (`DFlash2` · `MXFP8` Head · `4.0M` FP8 KV · `16` slots · `v0.7.7`)
- **Decode (`C=1`, warm PLE page cache):** **`579.4 tok/s`** code (`[535.0, 646.2]`, **`+13.3%`** vs `v0.7.0`), **`283.0 tok/s`** prose (`[274.9, 291.1]`, `+1.3%`), **`800.4 tok/s`** structured (`[759.9, 826.4]`, **`+26.5%`**), **`763.9 tok/s`** counting (`[754.8, 775.7]`, **`+24.6%`**; `40.5–52.7 ms` TTFT; **`76.06%`** `/metrics` spec accept [`36,068/47,419`, `3.66 tok/step`]).
- **Continuous-Batched Concurrency (`16` slots):** **`294.4` (`C=1`*) / `624.3` (`C=2`, `+31.5%`) / `693.2` (`C=4`, `+29.7%`) / `855.5` (`C=8`, `+21.1%`) / `981.3` (`C=16`, `+7.2%`) tok/s** aggregate.
- **Cold & Cached Prefill (`max_batch_rows = 4096`):** **`13,853 tok/s`** at 8K (**`+67.4%`** vs `v0.7.0`, `0.59 s`, `0.039 s` cached), **`15,599 tok/s`** at 32K (**`+48.1%`**, `2.11 s`, `0.038 s` cached), **`15,846 tok/s`** at 128K (**`+43.3%`**, `8.27 s`, **`0.040 s`** cached; post-prefill decode `214.3 / 231.3 / 208.1 tok/s`).
- **RealMark RIPAL (`C=1, 2, 4 --probe`, server-default temperature, `enable_thinking: false`):** **`3,359.4` Grade `B`** (**`+160.5 pts`** vs `v0.7.0`; **single run**, `48/48` tasks completed, `0` stopped runs, `0` API errors, **`96.43%` prefix cache** [`15,628,845/16,207,431` prompt tokens across `203` completions], **`16,476 t/s`** `C=1` prefill floor [`+44.3%`; probe `0.04 s + 13,355 t/s`], `47.0%` `/metrics` spec accept [`21,707/46,158`]): `C=1` **`3,029.5`** (`227.3 t/s` decode, `6,979 t/s` prefill, `101K` ctx, **`88.3% B+`**), `C=2` **`3,360.9`** (`329.3 t/s` agg, `9,407 t/s` prefill, `174K` ctx, **`81.3% B-`**), `C=4` **`3,723.7`** (**`461.2 t/s`** agg [`+28.9%`], `9,022 t/s` prefill, `321K` ctx, **`89.9% B+`**).
- **Full-vocab (248,320) FP64 KL vs native BF16 exact teacher (`tesserax v0.7.7 kl-eval`, `32×1024`, 16 Wiki + 16 Code, F32 activations, FP8 KV):** **`0.03562`** all-domain KL (`95%` CI `[0.02982, 0.04135]`; `mw-KL 0.01969`, Wiki `0.05036`, Code `0.02089`), **`92.98%` top-1**, **`99.79%` top-5**, **`+0.22%` ΔPPL** (`ΔCE +0.00215`). At `8×4096` (`--chunk 4096`), Blackwell `picked_bf16:mx8_tc=1` adds `ΔKL = +0.00248` (`0.03050 -> 0.03298`, 95% CI `[+0.00151, +0.00337]`, `93.44%` top-1) in exchange for `+7.2%..+9.7%` 32K–128K prefill; stock `v0.7.7` default kept.
- **Sizing, Zero-Spill & End-to-End Verification:** `tesserax v0.7.7 size` reports **`91.30 GB` (`85.03 GiB`)** need (`34.65 GiB` weights, `48.75 GiB` KV, `1.63 GiB` scratch, `+9.40 GiB` headroom; `size --boot` `57.5 s`, `peak_device_used = 91.04 GB`); **`check-kernels --arch sm_120a --max-spills 0` PASS (`223/223` at `0/0 B` spills)**. **128K Needle PASS (`131,185` tok)**, **Count-200 PASS (`3/3` clean)**, **Stateful Prefix Cache PASS (`446/447`)**, **`sampling-sweep.py`** `1.0000` composite winner at `T=0.7, min_p=0.15` (`24/24 PASS`, `100%` JSON, `0%` loops), **`recipe-harness-tests`** `raw:all` `33/33 PASS` (`0` hard errors across `openai_chat`/`openai_responses`/`anthropic_messages`) + Core 5 (`pi:all`, `claude-code`, `codex`, `opencode`, `hermes`) `77/77` tasks OK (`0` server/wire errors), **Vision `256×256` `3/3 PASS`**, **5-min `C=2` Soak PASS** (`439/439` OK, `0` errors, `0` loops, `546.1 tok/s` agg, `0 MiB` VRAM drift at `93,130 MiB` / `4.02 GiB` min free VRAM, `67°C`), and **Cold Anonymous HF Pull PASS** (`107 GB` empty `HOME` / no `HF_TOKEN`, ready in `206.1 s` [`472 s` incl. download], `"OK"` in `48 ms`).
- **\*Bench disclosure:** `bench.py` reported `RESULT: FAIL` solely due to a benign `U+FFFD` UTF-8 box-drawing (`─`) character split at `512`-token truncation in `1` code decode reply, `1` `C=1` stream (batch 0 ran at `594.7 tok/s` and was excluded, leaving batch 1 prose at `294.4 tok/s` as reported `C=1`), and `1` `C=8` stream (`0` HTTP or protocol errors).

### Optional High-Capacity NVFP4 KV (`--profile kv65m` · `6.5M` NVFP4 KV · `16` slots · `v0.7.7`)
- **`+62.5%` pooled KV capacity (`6,815,744` tokens)** across 16 slots at **`92.67 GB` (`86.31 GiB`)** sized need (`+8.12 GiB` headroom; `size --boot` `48.9 s`, `peak_device_used = 92.42 GB`; **`222/222` `0/0 B` spills PASS**; live `88,694 MiB` boot / `91,814 MiB` post-bench, `5.31 GiB` free).
- Verified `2026-12-14` on `tesserax v0.7.7` at `300 W` (`bench.py --effort off --runs 3`): **`631.8` code / `292.0` prose / `815.1` structured / `751.8` counting tok/s** (`75.24%` `/metrics` spec accept, `3.65 tok/step`), `C=1..16` **`314.9 / 830.6 / 659.3 / 839.3 / 983.5 tok/s`**, cold prefill **`14,029 / 14,090 / 14,797 tok/s`** (`0.04 s` cached 128K TTFT), **128K Needle PASS (`130,959` tok)**, **Count-200 `3/3` PASS**, **Prompt Cache `446/447` PASS**, and full-vocab 248K FP64 KL **`0.03952`** (`95%` CI `[0.03307, 0.04591]`, `92.65%` top-1, `+0.26%` ΔPPL). *(Same benign `U+FFFD` 512-tok box-drawing split flagged 1 decode, 1 C=1, and 1 C=2 stream; `0` HTTP/protocol errors.)*

| Config | Code / Prose / Structured / Counting (tok/s, C=1) | Prefill 8K / 32K / 128K (tok/s) | C=1 / C=2 / C=4 / C=8 / C=16 agg (tok/s) | RealMark RIPAL | Full-vocab KL vs BF16 |
|---|---:|---:|---:|---:|---:|
| `mxfp8-dflash2-4m-fp8` (default, `v0.7.7`, `4.0M` FP8 KV, `16` slots) | 579.4 / 283.0 / 800.4 / **763.9** | 13,853 / **15,599** / **15,846** | 294.4* / 624.3 / **693.2** / **855.5** / 981.3 | **3,359.4 B** | **0.03562** (`92.98%` top-1) |
| `mxfp8-dflash2-65m-nvfp4` (`--profile kv65m`, `v0.7.7`, `6.5M` NVFP4 KV, `16` slots) | **631.8** / **292.0** / **815.1** / 751.8 | **14,029** / 14,090 / 14,797 | **314.9*** / **830.6** / 659.3 / 839.3 / **983.5** | — | 0.03952 (`92.65%` top-1) |
| `mxfp8-4m-fp8` (non-spec reference, `v0.6.4`, `4M` FP8 KV, `8` slots) | 218.0 / 214.5 / 217.2 / 215.6 | 5,234 / 8,015 / 8,843 | 214.0 / 313.2 / 458.4 / 637.1 / n/a | — | — |

## Quickstart

1. Install official **Tessera** (`tesserax >=0.7.7`):

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Fetch and start this recipe directly (downloads pinned official `Qwen/Qwen4-35B-A3B@c06f0c19` BF16 weights + `DFlash2` drafter `@ec4c13c2` automatically with zero Hugging Face token required):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-bf16-tessera-1x-rtx-pro-6000 && cd qwen4-35b-a3b-bf16-tessera-1x-rtx-pro-6000
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

Or point `--model` at an existing local BF16 checkout:

```bash
tesserax --recipe . --model ./Qwen4-35B-A3B serve --host 0.0.0.0 --port 8100
```

To run with the optional **6.5M pooled NVFP4 KV** profile across 16 slots (`+62.5%` KV pool):

```bash
tesserax --recipe . --profile kv65m serve --host 0.0.0.0 --port 8100
```

## What you need

- **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** (`sm_120a`, `300 W` stock): `>= 85.03 GiB` free VRAM for default `4.0M` FP8 KV (`91.30 GB` sized need, `+9.40 GiB` headroom on an idle 96 GB card; `92.67 GB` / `86.31 GiB` for `--profile kv65m`)
- **~64–128 GB** host RAM + local NVMe (the 38.2 GiB sharded PLE n-gram table is mmap-backed from disk into host page cache; warm host RAM eliminates NVMe page-fault variance during decode)
- **~118 GB** free local NVMe for the official BF16 checkpoint (`105.84 GiB`) + DFlash2 drafter (`~2.4 GB`)
- **Tessera** `>=0.7.7` (`db19c14181fb73b92fc6e582f2fa30cfbdebe003` or later)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears and all 256 routed 3D MoE experts (`34.65 GiB` VRAM; `0.03562` full-vocab KL vs BF16 exact teacher) |
| `--head-dtype` | `mxfp8` | Full-precision Blackwell MXFP8 `lm_head` (`92.98%` top-1 agreement vs BF16 teacher) |
| `extra.draft` | `DFlash2-exlr8-k4@ec4c13c2` | DFlash2 speculative drafter (`76.06%` bench accept, `981.3 tok/s` `C=16`, `3,359.4 B` RealMark) |
| `[lower] compute` | `bf16` | BF16 Blackwell Tensor Core compute with default F32 activations (do **not** pin `activations = "bf16"` on Qwen4) |
| `[lower] shape` | `spec:suffix_max=128`, `flash_sunk_cuda:fp8_min_blocks,chip=sm_120=2`, 13 scoped `sm_120` decode/verify knobs | Zero-TV suffix speculative matching, zero-spill `sm_120a` FlashAttention (`223/223` `0/0 B` spills), and scoped `rows=1..256` 3D MXFP8 MoE (`cuda_picked_bf16`) + dense decode/verify tuning |
| `--kv-dtype` | `fp8` | FP8 KV cache for the 10 Qwen Sparse Attention layers (`48.75 GiB` for `4.0M` tokens; optional `nvfp4` `6.5M` via `--profile kv65m`) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `4194304` | `4.0M` pooled FP8 KV across 16 slots (`6,815,744` via `--profile kv65m`) |
| `--slots` | `16` | 16 concurrent continuous-batched slots |
| `--max-batch-rows` | `4096` | Prefill chunk size lifting 8K/32K/128K cold prefill to `13,853 / 15,599 / 15,846 tok/s` |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`96.43%` hit across RealMark; `0.040 s` cached 128K TTFT) |
| `--guided` | enabled | Native FSM guided decoding alongside DFlash2 |
| `--sampling-defaults` | `model` | Applies `T=0.7`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.15` from `[config."generation_config.json"]` when requests omit sampling params (`1.0000` sweep winner, `0%` loops) |

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× RTX PRO 6000 Blackwell (BF16→MXFP8 + DFlash2, tesserax v0.7.7)](docs/realmark.png)

Measured `2026-12-14` on the locked default recipe (`tesserax v0.7.7` `db19c141`, official `Qwen/Qwen4-35B-A3B` `@c06f0c19` repacked to MXFP8 dense/3D-MoE/head, DFlash2 `@ec4c13c2`, `4.0M` FP8 KV, `16` slots, `max_batch_rows = 4096`, `spec:suffix_max = 128`, scoped `sm_120` shape tuning, `min_p = 0.15`, `reuse_prefix = true`, `300 W` stock RTX PRO 6000 Blackwell) with `kindlingai/realmark` (`ripal-v19`, `--lanes 1 2 4 --probe`, server-default temperature, `enable_thinking: false`): **RIPAL `3,359.4` Grade `B`** (**`+160.5 pts`** vs `v0.7.0`, **single run**, `48/48` tasks completed across `C=1`, `C=2`, and `C=4`, `0` stopped runs, `0` API errors, **`96.43%` prefix cache hits** [`15,628,845/16,207,431` prompt tokens across `203` completions], **`16,476 t/s`** `C=1` prefill floor [`+44.3%`; probe `0.04 s + 13,355 t/s`], `C=1 3,029.5 [88.3% B+]`, `C=2 3,360.9 [81.3% B-]`, `C=4 3,723.7 [89.9% B+]`, `0.04 s` idle TTFT before / `0.05 s` after).

## Other sizes

- Want higher decode throughput and `5.5M` FP8 KV on the same 96 GB GPU? See the [1× RTX PRO 6000 EXLR8 k4 recipe](../exlr8-tessera/README.md).
- Want half the download (`56 GB` vs `112 GB`) and half the host RAM PLE (`20 GB` native FP8 PLE vs `41 GB` BF16 PLE) with lower KL (`0.02688`)? See the [1× RTX PRO 6000 FP8 Tessera recipe](../fp8-tessera/README.md).
- Running on a DGX Spark (128 GB unified memory)? See the [1× DGX Spark Tessera recipe](../../../dgx-spark/1x/bf16-tessera/README.md) or the [1× DGX Spark EXLR8 k4 recipe](../../../dgx-spark/1x/exlr8-tessera/README.md).
- Running on a 32 GB RTX 5090? See the [1× RTX 5090 EXLR8 k4 recipe](../../../rtx-5090/1x/exlr8-tessera/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) **`>=0.7.7`** (`db19c14181fb73b92fc6e582f2fa30cfbdebe003`)
- Weights: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`)
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
