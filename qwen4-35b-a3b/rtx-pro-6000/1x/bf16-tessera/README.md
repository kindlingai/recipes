# Qwen4-35B-A3B on 1× RTX PRO 6000 Blackwell (Tessera · MXFP8 + DFlash2)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** — 35B-A3B MoE backbone (256 experts, 8 routed + 1 shared), 20B sharded PLE n-gram embedding table (mmap-backed in host RAM / NVMe), native BF16 vision tower (3D M-RoPE), and native 1,048,576-token hybrid Gated DeltaNet + Qwen Sparse Attention context — on **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** from official BF16 weights with load-time **MXFP8 repacking of dense linears, all 256 routed 3D MoE experts, and MXFP8 `lm_head`**, **DFlash2 speculative decoding** (`@ec4c13c2`), **4.0M pooled FP8 KV across 16 slots** (optional **`--profile kv65m`** for **6.5M pooled NVFP4 KV across 16 slots**), stateful prefix reuse, guided decoding, phase-aware sampling defaults, and **12 ABBA-verified `,chip=sm_120`-scoped `[lower]` launch knobs** (no `barred` rules) in `recipe.toml` using official [Tessera `>=0.6.7`](https://github.com/kindlingai/tessera) (**zero env vars required**).

## Results

Measured `2026-12-09` on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `300 W` stock, `sm_120a`, 128 GB host RAM, local NVMe) using official `bench.py --effort off --runs 4` and `kindlingai/realmark` (`957f600d`) on official `tesserax v0.6.7` (`31368c402928ec562523e22d4db3b3b8bdb6f844`):

### Default (`DFlash2` · `MXFP8` Head · `4.0M` FP8 KV · `16` slots)
- **Decode (`C=1`, warm PLE page cache):** **`557.7 tok/s`** code (**`+71.7%`** vs prior `v0.6.4` MTP-3 `324.9`), **`261.3 tok/s`** prose (`+3.6%`), **`718.0 tok/s`** structured (**`2.22×`** vs `323.0`), **`674.5 tok/s`** counting (**`2.06×`** vs `328.2`; `43.5–44.2 ms` TTFT, `80.9%` DFlash2 acceptance).
- **Continuous-Batched Concurrency (`16` slots, `2×` prior capacity):** **`564.5 tok/s`** (`C=2`), **`604.1 tok/s`** (`C=4`), **`698.9 tok/s`** (`C=8`), **`705.1 tok/s`** (`C=16`). (`C=1` in `bench.py` reports prose-only `263.2 tok/s` because batch 0 at `521.4 tok/s` hit `bench.py`'s split-UTF-8 suspect-char regex on Qwen4's harmless BPE box-drawing comment token, not a server error.)
- **Cold & Cached Prefill (`max_batch_rows = 2048`):** **`6,322 tok/s`** at 8K (`+27.4%` vs `v0.6.4`, `0.04 s` cached), **`8,971 tok/s`** at 32K (`+33.0%`, `0.04 s` cached), **`9,673 tok/s`** at 128K (`+18.5%`, **`0.04 s`** cached).
- **RealMark RIPAL (`C=1, 2, 4 --probe`, server-default temperature, `enable_thinking: false`):** **`3,224.3` Grade `B`** (`48/48` tasks completed, `0` API errors, `96.18%` prefix cache [`14,513,000/15,089,877` prompt tokens across `190` completions], `10,872 t/s` `C=1` prefill floor [`10,784 t/s` probe], `41.6%` DFlash2 acceptance / `1.85 tok/step`): `C=1` **`2,859.1`** (`193.9 t/s` decode, `6,588 t/s` prefill, `101K` ctx, `85.9% B`), `C=2` **`3,213.1`** (`275.0 t/s` agg, `7,533 t/s` prefill, `173K` ctx, `70.5% C-`), `C=4` **`3,648.8`** (`392.0 t/s` agg, `8,038 t/s` prefill, `321K` ctx, **`94.1% A`**).
- **Memory & Boot:** `tesserax v0.6.7 size` reports **`90.96 GB` (`84.72 GiB`)** need (`34.65 GiB` weights, `48.75 GiB` KV, `1.31 GiB` scratch, `+9.71 GiB` headroom); live VRAM **`86,872 MiB` steady / `89,982 MiB` bench peak / `91,054 MiB` RealMark `C=4` peak** (`6.05–7.10 GiB` free), ready in **`39.6–40.1 s`** (`-60%` vs `v0.6.4` `100.8 s`).
- **Quality & Correctness:** **128K Needle PASS (`131,171` tok, exact recall)**, **Count-200 PASS (`3/3` clean)**, **Stateful Prefix Cache PASS (`446/447` in bench; `2,612/2,676 = 97.61%` in 2.6K probe)**, **Guided JSON PASS (`0.088 s`)**, **`64×64` Vision PASS (`"red"`)**, **`12/12` server-default sampling PASS**, **`sampling-sweep.py`** (`100%` greedy `12/12`, `91.7%` pass / `100%` JSON / `0%` garbage / `0%` unclosed think at `T=0.7/min_p=0.05`), and offline **`check-kernels --arch sm_120a`** (`184/187` kernels `0/0 B` spills; 3 stock `v0.6.7` kernels report `8–16 B` `lmem` under `ptxas 13.3`).

### Optional High-Capacity NVFP4 KV (`--profile kv65m` · `6.5M` NVFP4 KV · `16` slots)
- **Decode (`C=1`, `RESULT: PASS`, `0` suspect, `0` failed):** **`536.8 tok/s`** code, **`263.5 tok/s`** prose, **`704.9 tok/s`** structured, **`656.5 tok/s`** counting (`76.6%` DFlash2 accept, `3.54 tok/step`).
- **Concurrency (`0` failed):** **`352.3` (`C=1`) / `538.9` (`C=2`) / `577.1` (`C=4`) / `714.1` (`C=8`) / `892.0` (`C=16`, `+26.5%` vs FP8) tok/s**.
- **Cold Prefill:** **`7,496 tok/s`** (8K) / **`9,639 tok/s`** (32K) / **`10,006 tok/s`** (128K; `0.04 s` cached TTFT; post-prefill decode `112.2 / 108.2 / 121.8 tok/s`).
- **RealMark RIPAL (`C=1, 2, 4 --probe`):** **`3,105.3` Grade `B-`** (`48/48` tasks completed, `96.36%` prefix cache, `10,760 t/s` prefill floor; `C=1` `2,765.0` / `73.5% C`, `C=2` `3,099.8` / `86.3% B`, `C=4` `3,493.7` / `88.4% B+`).
- **Memory:** **`92.34 GB` (`86.00 GiB`)** sized need (`+8.43 GiB` headroom), live **`88,182 MiB` steady / `92,398 MiB` RealMark peak** (`4.74–5.62 GiB` free), `+62.5%` KV pool vs default `4.0M` FP8.

| Config | Code / Prose / Structured / Counting (tok/s, C=1) | Prefill 8K / 32K / 128K (tok/s) | C=1 / C=2 / C=4 / C=8 / C=16 agg (tok/s) | RealMark RIPAL | Live VRAM (steady / peak) |
|---|---:|---:|---:|---:|---:|
| `mxfp8-dflash2-4m-fp8` (default, `v0.6.7`, `4.0M` FP8 KV, `16` slots) | **557.7** / 261.3 / **718.0** / **674.5** | 6,322 / 8,971 / 9,673 | 263.2\* / **564.5** / **604.1** / 698.9 / 705.1 | **3,224.3 B** | 86,872 / 91,054 MiB |
| `mxfp8-dflash2-65m-nvfp4` (`--profile kv65m`, `v0.6.7`, `6.5M` NVFP4 KV, `16` slots) | 536.8 / **263.5** / 704.9 / 656.5 | **7,496** / **9,639** / **10,006** | **352.3** / 538.9 / 577.1 / **714.1** / **892.0** | 3,105.3 B- | 88,182 / 92,398 MiB |
| `mxfp8-4m-fp8` (non-spec reference, `v0.6.4`, `4M` FP8 KV, `8` slots) | 218.0 / 214.5 / 217.2 / 215.6 | 5,234 / 8,015 / 8,843 | 214.0 / 313.2 / 458.4 / 637.1 / n/a | — | 84,720 / 86,448 MiB |

*\*`C=1` prose-only average (`263.2 tok/s`); batch 0 (`521.4 tok/s` code) hit `bench.py`'s harmless BPE box-drawing comment regex.*

## Quickstart

1. Install official **Tessera** (`tesserax >=0.6.7`):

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

To run with the optional **6.5M pooled NVFP4 KV** profile across 16 slots (`+62.5%` KV pool, `892.0 tok/s` `C=16`, `10,006 tok/s` 128K prefill):

```bash
tesserax --recipe . --profile kv65m serve --host 0.0.0.0 --port 8100
```

## What you need

- **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** (`sm_120a`): `>= 84.72 GiB` free VRAM for default `4.0M` FP8 KV (`91,054 MiB` RealMark `C=4` peak), or `>= 86.00 GiB` for `--profile kv65m`
- **~64–128 GB** host RAM + local NVMe (the 38.2 GiB sharded PLE n-gram table is mmap-backed from disk into host page cache; warm host RAM eliminates NVMe page-fault variance during decode)
- **~118 GB** free local NVMe for the official BF16 checkpoint (`105.84 GiB`) + DFlash2 drafter (`~2.4 GB`)
- **Tessera** `>=0.6.7` (`31368c402928ec562523e22d4db3b3b8bdb6f844` or later)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears and all 256 routed 3D MoE experts (`-31 GiB` VRAM vs BF16 MoE; verified `97.6%` GSM8K / `92.1%` HumanEval) |
| `--head-dtype` | `mxfp8` | Full-precision Blackwell MXFP8 `lm_head` (upgrades from `int4_g32`, eliminating head KL tax while pairing cleanly with DFlash2) |
| `extra.draft` | `DFlash2-exlr8-k4@ec4c13c2` | DFlash2 speculative drafter (`80.9%` accept in `bench.py`, `+71.7%` code and `2.22×` structured decode vs prior `MTP-3`) |
| `[lower] compute` | `bf16` | BF16 Blackwell Tensor Core activations |
| `[lower] shape` | 12 `,chip=sm_120` entries | ABBA-verified `sm_120` launch knobs (`cuda_mxfp8_verify`, `cuda_picked_bf16`, `cuda_mxfp8_decode`, `fast_gemv_mxfp8`, `fast_mm_mxfp8`, `hc_post`, `mxfp8_k32`, `norm_gate`, `shared_mlp`) validated with DFlash2 attached (`634.12 -> 666.88` paired A/B). No `barred` rules (`barred = ["cuda_mxfp8_decode"]` regresses `v0.6.7` by `-6.9%` code and `-20%` 8K prefill). |
| `--kv-dtype` | `fp8` | FP8 KV cache for the 10 Qwen Sparse Attention layers (`48.75 GiB` for `4.0M` tokens; optional `nvfp4` `6.5M` via `--profile kv65m`) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `4194304` | `4.0M` pooled FP8 KV across 16 slots (`+14.3%` KV pool vs prior `3.5M`; `6,815,744` via `--profile kv65m`) |
| `--slots` | `16` | 16 concurrent continuous-batched slots (`2×` prior 8-slot limit) |
| `--max-batch-rows` | `2048` | Prefill chunk size boosting 8K/32K/128K prefill by `+18.5%` to `+33.0%` |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`97.61%` hit on 2.6K probe; `96.18%` across RealMark; `0.04 s` cached 128K TTFT) |
| `--guided` | enabled | Native FSM guided decoding (`json_schema` verified in `0.088 s` alongside DFlash2) |
| `--sampling-defaults` | `model` | Applies `T=0.7`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.05` from `[config."generation_config.json"]` when requests omit sampling params |

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× RTX PRO 6000 Blackwell (BF16→MXFP8 + DFlash2)](docs/realmark.png)

Measured `2026-12-09` on the locked default recipe (`tesserax v0.6.7` `31368c40`, official `Qwen/Qwen4-35B-A3B` `@c06f0c19` repacked to MXFP8 dense/3D-MoE/head, DFlash2 `@ec4c13c2`, `4.0M` FP8 KV, `16` slots, `max_batch_rows = 2048`, `12` `sm_120` knobs, `reuse_prefix = true`, `300 W` stock RTX PRO 6000 Blackwell) with `kindlingai/realmark` (`957f600d`, `--lanes 1 2 4 --probe`, server-default temperature, `enable_thinking: false`): **RIPAL `3,224.3` Grade `B`** (`48/48` tasks completed across `C=1`, `C=2`, and `C=4`, **`94.1% A`** at `C=4`, `0` API errors, `96.18%` prefix cache hits [`14,513,000/15,089,877` prompt tokens across `190` completions], `10,872 t/s` `C=1` prefill floor [`10,784 t/s` probe], `41.6%` DFlash2 acceptance [`20,519/49,315`, `1.85 tok/step`], `0.04 s` idle TTFT before / `0.06 s` after, `91,054 MiB` peak VRAM).

## Other sizes

- Want higher decode throughput (`681.3` code / `879.0` struct / `1,328.2` C=16 / RealMark `3,319.0 B+`) and `5.5M` FP8 KV on the same 96 GB GPU? See the [1× RTX PRO 6000 EXLR8 k4 recipe](../exlr8-tessera/README.md).
- Running on a DGX Spark (128 GB unified memory)? See the [1× DGX Spark Tessera recipe](../../../dgx-spark/1x/bf16-tessera/README.md) or the [1× DGX Spark EXLR8 k4 recipe](../../../dgx-spark/1x/exlr8-tessera/README.md).
- Running on a 32 GB RTX 5090? See the [1× RTX 5090 EXLR8 k4 recipe](../../../rtx-5090/1x/exlr8-tessera/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) **`>=0.6.7`** (`31368c402928ec562523e22d4db3b3b8bdb6f844`)
- Weights: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`)
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
