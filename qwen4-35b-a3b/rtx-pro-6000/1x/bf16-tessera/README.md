# Qwen4-35B-A3B on 1× RTX PRO 6000 Blackwell (Tessera · MXFP8 + MTP-3)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** — 35B-A3B MoE backbone (256 experts, 8 routed + 1 shared), 20B sharded PLE n-gram embedding table (mmap-backed in host RAM / NVMe), native BF16 vision tower (3D M-RoPE), native MTP speculative drafter, and native 1,048,576-token hybrid Gated DeltaNet + Qwen Sparse Attention context — on **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** from official BF16 weights with load-time **MXFP8 repacking of both dense linears and all 256 routed 3D MoE experts**, **`int4_g32` LM head**, **3.5M pooled FP8 KV** (`8` slots), native **MTP-3 speculative decoding**, stateful prefix reuse, guided decoding, phase-aware sampling defaults, and 23 `,chip=sm_120`-scoped `[lower]` launch knobs in `recipe.toml` using stock [Tessera v0.6.4](https://github.com/kindlingai/tessera/releases/tag/v0.6.4) (**zero env vars required**).

## Results

Measured 2026-12-08 on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, 300 W stock, `sm_120a`, 128 GB host RAM, local NVMe) using official `bench.py --effort off` on stock `tesserax v0.6.4` (`2c2d9771ce6d298d34c3fbbe3187a43de88754a0`):

### Default (`MTP-3` · `3.5M` FP8 KV + Prefix Reuse + `int4_g32` Head)
- **Decode (`C=1`, warm PLE page cache):** **`324.9 tok/s`** code (`+10.0%` vs Dec 5 MTP-5 `295.4`, `3.0 ms/step`), **`252.1 tok/s`** prose (`+6.0%`), **`323.0 tok/s`** structured (`+8.5%`), **`328.2 tok/s`** counting (`+13.9%`; `43–44 ms` TTFT).
- **Continuous-Batched Concurrency (`0` failed):** **`291.8 tok/s`** (`C=1`, `+11.3%`), **`433.8 tok/s`** (`C=2`, `+7.2%`, `106 ms` p50 TTFT), **`526.3 tok/s`** (`C=4`, `+5.0%`, `171 ms` p50 TTFT), **`604.9 tok/s`** (`C=8`, `89.9 tok/s` per stream).
- **Cold & Cached Prefill:** **`4,962 tok/s`** at 8K (`1.66 s` cold / **`0.05 s`** cached), **`6,746 tok/s`** at 32K (`4.87 s` cold / **`0.07 s`** cached), **`8,165 tok/s`** at 128K (`16.07 s` cold / **`0.16 s`** cached); post-prefill decode **`137.4 / 131.3 / 135.1 tok/s`**.
- **Memory & Headroom:** **`83.5–85.5 / 95.6 GiB`** live VRAM (**`9.4–11.5 GiB`** free headroom) with **`3.5M` (`3,670,016`) FP8 KV** (`+16.7%` KV pool vs prior `3M`) + `MTP-3` + vision-bf16 loaded (`100.8 s` cold boot).
- **Quality & Correctness (`RESULT: PASS`):** **128K Needle PASS (`131,059` tok, exact recall)**, **Count-200 PASS (`3/3` clean)**, **Stateful Prefix Cache PASS (`445/446`)**, **0 suspect replies**, **0 failed streams**, **0/0 B register spills** (`check-kernels --arch sm_120a --max-spills 0`), **`sampling-sweep.py` PASS** (`100.0%` JSON, `0.0%` loops at `T=0.7, min_p=0.1` and `100.0%` pass at `T=0.6, min_p=0.1` / `greedy`).
- **RealMark RIPAL (`kindlingai/realmark` `957f600d`, `C=1, 2, 4 --probe`, `tesserax v0.6.4` `2c2d9771c`, server-default temperature, `enable_thinking: false`):** **`3,219.9` Grade `B+`** (`16/16` completed on all 3 lanes, `0` API errors, `92.94%` prefix cache hit rate across 275 completions, `47.5%` MTP-3 acceptance / `2.18 tok/step`, `7,794 t/s` `C=1` prefill floor): `C=1` **`3,039.6`** (`251.9 t/s` decode, `3,864 t/s` prefill, `109K` ctx, `93.9% A`), `C=2` **`3,135.0`** (`287.3 t/s` agg, `5,461 t/s` prefill, `173K` ctx, `74.1% C`), `C=4` **`3,503.1`** (`380.5 t/s` agg, `5,513 t/s` prefill, `321K` ctx, `93.4% A`).

### Non-MTP (`--mtp 0 --kv-cache-tokens 4194304`, `4M` FP8 KV + Prefix Reuse)
- **Decode (`C=1`):** **`218.0 tok/s`** code (`+3.3%` vs Dec 5 `211.0`, `4.6 ms/step`), **`214.5 tok/s`** prose (`+3.3%`), **`217.2 tok/s`** structured (`+4.0%`), **`215.6 tok/s`** counting (`+4.1%`; `43 ms` TTFT, `0–1%` spread).
- **Concurrency (`0` failed):** **`214.0 tok/s`** (`C=1`, `+4.6%`), **`313.2 tok/s`** (`C=2`, `+1.4%`), **`458.4 tok/s`** (`C=4`, `+4.6%`), **`637.1 tok/s`** (`C=8`, `84.0 tok/s` per stream).
- **Cold & Cached Prefill:** **`5,234 tok/s`** at 8K (`0.04 s` cached), **`8,015 tok/s`** at 32K (`+3.8%`, `0.06 s` cached), **`8,843 tok/s`** at 128K (`+4.1%`, **`0.14 s`** cached); post-prefill decode **`170.6 / 165.4 / 151.9 tok/s`**.
- **Memory & Boot:** **`82.7–84.4 / 95.6 GiB`** live VRAM (**`10.5–12.2 GiB`** free headroom), **`38.1 s` boot** (`23.0 s` ready — **`-74%`** vs Dec 5 `147.3 s`).
- **Quality & Correctness:** **128K Needle PASS (`131,183` tok)**, **Count-200 PASS (`3/3`)**, **Stateful Prefix Cache PASS (`437/438`)**, **GSM8K `97.6%` (`244/250`)**, **HumanEval `92.1%` (`151/164`)** on identical 3D MXFP8 weight path.

## Quickstart

1. Install **Tessera** (`tesserax >=0.6.4`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Download the pinned BF16 weights ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)):

```bash
hf download Qwen/Qwen4-35B-A3B \
  --revision c06f0c19d9411aba77f8d5948f69ae825c7161cb \
  --local-dir ./Qwen4-35B-A3B
```

3. Start the OpenAI-compatible server using this directory's `recipe.toml` (enables `MTP-3`, `3.5M` FP8 KV, `int4_g32` head, `guided = true`, model sampling defaults, and all 23 `sm_120`-scoped launch knobs automatically):

```bash
tesserax --recipe . --model ./Qwen4-35B-A3B serve --host 0.0.0.0 --port 8100
```

To run without speculative decoding for maximum `4M` FP8 KV capacity and peak `C=8` / `128K` prefill throughput (`218 tok/s` C=1, `637 tok/s` C=8, `8,843 tok/s` 128K prefill):

```bash
tesserax --recipe . --model ./Qwen4-35B-A3B serve --host 0.0.0.0 --port 8100 --mtp 0 --kv-cache-tokens 4194304
```

## What you need

- **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** (`sm_120a`)
- **~64–128 GB** host RAM + local NVMe (the 38.2 GiB sharded PLE n-gram table is mmap-backed from disk into host page cache; warm host RAM eliminates NVMe page-fault variance during decode)
- **~115 GB** free local NVMe for the official BF16 checkpoint (`105.84 GiB`)
- **Tessera** (`tesserax >=0.6.4`)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears and all 256 routed 3D MoE experts (`-31 GiB` VRAM vs BF16 MoE) |
| `--head-dtype` | `int4_g32` | Group-32 INT4 LM head (halves per-step vocab-projection bandwidth for `+6–10%` MTP decode and `+3–4%` non-MTP decode at both `T=0` and `T>0`) |
| `[lower] compute` | `bf16` | BF16 Blackwell Tensor Core activations |
| `[lower] barred` | `["cuda_mxfp8_decode"]` | Routes `sm_120a` dense MXFP8 decode onto `fast_gemv_mxfp8` (`M=1`) and `fast_mm_mxfp8` (`M=2..16`) |
| `[lower] shape` | 23 `,chip=sm_120` entries | Row- and chip-scoped launch knobs across `rows=1..1` (`cuda_picked_bf16`, `mxfp8_k32`) and `rows=2..16` (`cuda_picked_bf16`, `mxfp8_k32`, `fast_mm_mxfp8_sk`, `fast_mm_mxfp8_mx8_sk`, `cuda_delta_tree_wy`, `conv_silu_rms_cuda`), verified `0/0 B` spills |
| `--kv-dtype` | `fp8` | FP8 KV cache for the 10 Qwen Sparse Attention layers (`~10 GiB` per 1M tokens) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `3670016` | `3.5M` pooled FP8 KV capacity with `MTP-3` (`~9.4–11.5 GiB` free VRAM); pass `4194304` (`4M`) with `--mtp 0` |
| `--slots` | `8` | 8 concurrent continuous-batched slots |
| `--max-batch-rows` | `1024` | Prefill chunk size matching optimal grouped MXFP8 MoE throughput |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`0.14–0.16 s` cached 128K TTFT) |
| `--mtp` | `3` | Native Qwen4 MTP-3 speculative decoding (faster than MTP-5 adaptive across every workload and concurrency level on MXFP8) |
| `--guided` | enabled | Native FSM guided decoding (JSON / grammar constraints) |
| `--sampling-defaults` | `model` | Applies `T=0.7`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.1` from `[config."generation_config.json"]` when requests omit sampling params |

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× RTX PRO 6000 Blackwell](docs/realmark.png)

Measured 2026-12-09 on the locked default recipe (`tesserax v0.6.4` `2c2d9771c`, MXFP8 dense + 3D MoE, `int4_g32` head, `MTP-3`, `3.5M` FP8 KV, `8` slots, `reuse_prefix = true`, `300 W` stock RTX PRO 6000 Blackwell) with `kindlingai/realmark` (`957f600d`, `--lanes 1 2 4 --probe`, server-default temperature, `enable_thinking: false`): **RIPAL `3,219.9` Grade `B+`** (`48/48` tasks completed across `C=1`, `C=2`, and `C=4`, `0` API errors, `92.94%` prefix cache hits [`17,024,905/18,317,794` prompt tokens across 275 completions], `7,794 t/s` `C=1` prefill floor, `47.5%` MTP-3 acceptance [`28,299/59,628`, `2.18 tok/step`], `0.04 s` idle TTFT, `86.3 GiB` peak VRAM).

## Other sizes

- Running on a DGX Spark (128 GB unified memory)? See the [1× DGX Spark Tessera recipe](../../../dgx-spark/1x/bf16-tessera/README.md) or the [1× DGX Spark EXLR8 k4 recipe](../../../dgx-spark/1x/exlr8-tessera/README.md).
- Running on a 32 GB RTX 5090? See the [1× RTX 5090 EXLR8 k4 recipe](../../../rtx-5090/1x/exlr8-tessera/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) **`v0.6.4`** (`2c2d9771ce6d298d34c3fbbe3187a43de88754a0`)
- Weights: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
