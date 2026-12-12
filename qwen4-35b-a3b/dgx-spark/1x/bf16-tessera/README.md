# Qwen4-35B-A3B on 1× DGX Spark / GB10 (Tessera · MXFP8 + MTP-3)

![Recipe Card](docs/card.png)

Native single-node CUDA inference for **Qwen4-35B-A3B** — 35B-A3B MoE backbone (256 experts, 8 routed + 1 shared), 20B sharded PLE n-gram embedding table (mmap-backed in unified RAM / NVMe), native BF16 vision tower (3D M-RoPE), native MTP speculative drafter, and native 1,048,576-token hybrid Gated DeltaNet + Qwen Sparse Attention context — on **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** directly from the official BF16 checkpoint with load-time **MXFP8 repacking of both dense linears and all 256 routed 3D MoE experts**, **`int4_g32` LM head**, **2M pooled FP8 KV** (`8` slots), native **MTP-3 speculative decoding**, stateful prefix reuse, guided decoding, phase-aware sampling defaults, and 37 `,chip=sm_121`-scoped `[lower]` launch knobs in `recipe.toml` using stock [Tessera v0.6.4](https://github.com/kindlingai/tessera/releases/tag/v0.6.4) (**zero env vars required**).

## Results

Measured 2026-12-08 on 1× NVIDIA DGX Spark (GB10, 128 GB unified / 123 GiB usable, `sm_121a`, local NVMe) using official `bench.py --effort off --prefill-sizes 8192,32768` on stock `tesserax v0.6.4` (`2c2d9771ce6d298d34c3fbbe3187a43de88754a0`):

### Default (`MTP-3` · `2M` FP8 KV + Prefix Reuse + `int4_g32` Head)
- **Decode (`C=1`, warm PLE page cache):** **`88.4 tok/s`** code (`+10.2%` vs Dec 5 MTP-5 `80.2`, `+59.0%` vs Dec 5 default `55.6`; `85.4–91.3` 95% CI, `11.2 ms/step`), **`71.0 tok/s`** prose (`+11.5%` vs Dec 5 MTP-5 `63.7`), **`87.1 tok/s`** structured (`+8.1%`), **`89.6 tok/s`** counting (`+12.8%`; `147–155 ms` TTFT, `1–4%` spread).
- **Continuous-Batched Concurrency:** **`80.9 tok/s`** (`C=1`, `+10.4%`), **`114.1 tok/s`** (`C=2`, `+10.7%`, `61.8 tok/s` per stream), **`122.9 tok/s`** (`C=4`, `35.6 tok/s` per stream), **`149.6 tok/s`** (`C=8`, `+5.4%`, `22.5 tok/s` per stream).
- **Cold & Cached Prefill:** **`1,339 tok/s`** at 8K (`6.13 s` cold / **`0.14 s`** cached), **`2,003 tok/s`** at 32K (`16.31 s` cold / **`0.17 s`** cached); post-prefill decode **`37.3 / 36.5 tok/s`**.
- **Memory & Headroom:** **`73–77 / 123 GiB`** unified RAM (`50 GiB` available post-boot / **`46 GiB`** available post-128K needle) with `2M` (`2,097,152`) FP8 KV + `MTP-3` + vision-bf16 loaded (`191.6 s` cold boot).
- **Quality & Correctness:** **128K Needle PASS (`131,131` tok, exact recall)**, **Count-200 PASS (`3/3` clean)**, **Stateful Prefix Cache PASS (`448/449`)**, **0 suspect replies** (`decode`/`correct`), **0/0 B register spills** (`check-kernels --arch sm_121a --max-spills 0`), **`sampling-sweep.py` PASS (`1.0000` composite — `100.0%` pass, `100.0%` JSON, `0.0%` loops, `0.0%` truncations at `T=0.7, top_p=0.95, top_k=20, min_p=0.05`, `max_tokens=2048`)**.
- **RealMark RIPAL (`kindlingai/realmark` `957f600d`, `C=1, 2, 4 --probe`, server-default temperature, `enable_thinking: false`):** **`1,811.1` Grade `B-`** (`16/16` completed on all 3 lanes, `0` API errors, `96.28%` prefix cache hit rate across 196 requests, `36.3%` MTP-3 acceptance / `2.07 tok/step`, `41.44 GiB` min `MemAvailable`): `C=1` **`1,566.1`** (`64.9 t/s` decode, `100K` ctx, `74.2% C`), `C=2` **`1,764.4`** (`80.0 t/s` agg, `173K` ctx, `76.0% C`), `C=4` **`2,149.8`** (`109.6 t/s` agg, `321K` ctx, `90.9% A-`).

### Adaptive MTP-5 (`--mtp 5 --spec-adaptive`, `2M` FP8 KV + Prefix Reuse)
- **Decode (`C=1`):** **`78.0 tok/s`** code, **`62.9 tok/s`** prose, **`85.3 tok/s`** structured, **`88.8 tok/s`** counting (`143–152 ms` TTFT).
- **Concurrency (`0` failed):** **`76.0 tok/s`** (`C=1`), **`96.9 tok/s`** (`C=2`), **`124.9 tok/s`** (`C=4`), **`150.7 tok/s`** (`C=8`, `23.3 tok/s` per stream).
- **Prefill & Memory:** `8K: 906 tok/s` (`0.14 s` cached TTFT), `32K: 2,074 tok/s` (`0.18 s` cached TTFT, `51.5 tok/s` decode after); **`73–78 / 123 GiB`** unified RAM (**`45–49 GiB`** available); `252.8 s` cold boot; **`RESULT: PASS`** across every check (**128K Needle PASS `131,274` tok**, **Count-200 PASS 3/3**, **Prefix Cache PASS `444/445`**, **0 suspect**, **0 failed streams**).

### Non-MTP (`--mtp 0`, `2M` FP8 KV + Prefix Reuse)
- For fastest boot (`76 s`), lowest memory (`71 / 123 GiB`, `52 GiB` available), and peak 32K prefill (`2,327 tok/s`, `0.17 s` cached TTFT, `52.7 tok/s` post-32K decode): **`59.5 tok/s`** code (`+7.0%` vs Dec 5 `55.6`), **`58.3 tok/s`** prose, **`59.4 tok/s`** structured, **`60.3 tok/s`** counting (`0–2%` spread).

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

3. Start the OpenAI-compatible server using this directory's `recipe.toml` (enables `MTP-3`, `2M` FP8 KV, `int4_g32` head, `guided = true`, model sampling defaults, and all 37 `sm_121`-scoped launch knobs automatically):

```bash
tesserax --recipe . --model ./Qwen4-35B-A3B serve --host 0.0.0.0 --port 8100
```

To override speculative depth (`--mtp 5 --spec-adaptive` or `--mtp 0` for non-MTP):

```bash
tesserax --recipe . --model ./Qwen4-35B-A3B serve --host 0.0.0.0 --port 8100 --mtp 0
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** (`sm_121a`)
- **~115 GB** free local NVMe for the official BF16 checkpoint (`105.84 GiB`, including the 38.2 GiB mmap-backed sharded PLE table)
- **Tessera** (`tesserax >=0.6.4`)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears and all 256 routed 3D MoE experts (`-31 GiB` RAM vs BF16 MoE) |
| `--head-dtype` | `int4_g32` | Group-32 INT4 LM head (halves per-step vocab-projection bandwidth for `+7%` non-MTP and `+10–13%` MTP-3 decode at both `T=0` and `T>0`) |
| `[lower] compute` | `bf16` | BF16 Blackwell Tensor Core activations |
| `[lower] shape` | 37 `,chip=sm_121` entries | Chip- and row-scoped GB10 launch knobs across dense/DeltaNet/narrow/multi/lanes decode, 3D MXFP8 MoE (`cuda_picked_bf16`) + `shared_mlp` (`rows=1..1`), `rows=2..16` MTP/concurrency (`cuda_delta_tree_wy`, `conv_silu_rms_cuda`), and `rows=17..1024` prefill (`fast_qsa_dense_attend`, `picked_bf16`), verified `0/0 B` spills |
| `--kv-dtype` | `fp8` | FP8 KV cache for the 10 Qwen Sparse Attention layers (`~10 GiB` per 1M tokens) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `2097152` | `2× 1M` pooled FP8 KV capacity leaving `~46–50 GiB` unified RAM available for OS + mmap PLE page cache |
| `--slots` | `8` | 8 concurrent continuous-batched slots |
| `--max-batch-rows` | `1024` | Prefill chunk size matching optimal grouped MXFP8 MoE throughput |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`0.14–0.17 s` cached TTFT) |
| `--mtp` | `3` | Native Qwen4 MTP-3 speculative decoding (`+10–13%` faster than MTP-5 adaptive across code/prose/C=2 with tighter `1–4%` CI spread and `-24%` boot time) |
| `--guided` | enabled | Native FSM guided decoding (JSON / grammar constraints) |
| `--sampling-defaults` | `model` | Applies `T=0.7`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.05` from `[config."generation_config.json"]` when requests omit sampling params |

> **Multi-turn & anti-spiral client tip:** Qwen4's upstream chat template defaults to `preserve_thinking=true` (retaining every prior turn's `<think>` block in context), and Tessera does not yet expose `preserve_thinking` or `presence_penalty` as recipe defaults. For long multi-turn sessions, pass `"chat_template_kwargs": {"preserve_thinking": false}` to avoid multi-turn `<think>` prompt bloat. For `presence_penalty`, upstream Qwen4 recommends `0.0` in thinking mode and `1.5` in non-thinking mode; if you hit endless repetition or overthinking spirals, raise `"presence_penalty"` (in `0–2`) per request, noting upstream's caveat that higher values can occasionally cause language mixing or a slight quality drop.

## RealMark agentic load

![RealMark C=1, 2, 4 on 1x DGX Spark](docs/realmark.png)

Measured on the locked default recipe (`tesserax v0.6.4` `2c2d9771c`, `MTP-3`, `int4_g32` head, `2M` FP8 KV, `8` slots, `reuse_prefix = true`, `guided = true`) with `kindlingai/realmark` (`957f600d`, `--lanes 1 2 4 --probe`, server-default temperature, `--extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'` per the thinking-model RealMark protocol): **RIPAL `1,811.1` Grade `B-`** (`16/16` tasks completed across `C=1`, `C=2`, and `C=4`, `0` API errors, `96.28%` prefix cache hits, `2,358 t/s` `C=1` prefill floor, `973,148 t/s` cached restore, `41.44 GiB` min host `MemAvailable`).

## Other sizes

- Want maximum throughput on DGX Spark using pre-quantized EXLR8 k4 + DFlash2? See the [1× DGX Spark EXLR8 k4 recipe](../exlr8-tessera/README.md).
- Running on a 96 GB workstation GPU? See the [1× RTX PRO 6000 Tessera recipe](../../../rtx-pro-6000/1x/bf16-tessera/README.md) (`324.9` code / `604.9` C=8 / `8,165` 128K prefill with `MTP-3` + `3.5M` FP8 KV).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) **`v0.6.4`** (`2c2d9771ce6d298d34c3fbbe3187a43de88754a0`)
- Weights: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
