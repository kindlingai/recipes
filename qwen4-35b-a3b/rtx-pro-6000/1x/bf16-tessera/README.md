# Qwen4-35B-A3B on 1× RTX PRO 6000 Blackwell (Tessera · MXFP8 + MTP)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** — 35B-A3B MoE backbone (256 experts, 8 routed + 1 shared), 20B sharded PLE n-gram embedding table (mmap-backed in host RAM / NVMe), native BF16 vision tower (3D M-RoPE), native MTP speculative drafter, and native 1,048,576-token hybrid Gated DeltaNet + Qwen Sparse Attention context — on **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** from official BF16 weights with load-time **MXFP8 repacking of both dense linears and all 256 routed 3D MoE experts**, **4M pooled FP8 KV** (`8` slots), stateful prefix reuse, `sm_120a`-tuned `[lower]` kernel dispatch in `recipe.toml`, and optional native **MTP-5 adaptive speculative decoding** using [Tessera](https://github.com/kindlingai/tessera) (**zero env vars required**).

## Results

Measured 2026-12-05 on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `sm_120a`, 128 GB host RAM, local NVMe) using `bench.py --effort off` on `kindlingai/tessera` `main` (`d99df69`):

### Default (`4M` FP8 KV + Prefix Reuse)
- **Decode (`C=1`, warm PLE page cache):** **`211.0 tok/s`** code (`+30.8%` vs v2), **`207.7 tok/s`** prose (`+32.8%`), **`208.9 tok/s`** structured (`+28.1%`), **`207.1 tok/s`** counting (`+27.8%`; `44 ms` TTFT, `4.8 ms/step`, `0–1%` spread).
- **Continuous-Batched Concurrency:** **`204.6 tok/s`** (`C=1`, `+27.5%`), **`308.9 tok/s`** (`C=2`, **`+128.3%`** vs v2 `135.3`), **`438.4 tok/s`** (`C=4`), **`659.0 tok/s`** (`C=8`, `198 ms` p50 / `216 ms` p90 TTFT, `85.7 tok/s` per stream).
- **Cold & Cached Prefill:** **`6,969 tok/s`** at 8K (`1.18 s` cold / **`0.04 s`** cached), **`7,723 tok/s`** at 32K (`4.25 s` cold / **`0.07 s`** cached), **`8,496 tok/s`** at 128K (`15.44 s` cold / **`0.18 s`** cached); post-prefill decode **`183.1 / 179.4 / 163.6 tok/s`** (**`3.37×`** v2 at 128K!).
- **Memory & Headroom:** **`84.4–86.2 / 94.97 GiB`** live VRAM (**`8.8–10.5 GiB`** free headroom) with **`4M` (`4,194,304`) FP8 KV** (`8` slots) + vision-bf16 loaded.
- **Quality & Correctness:** **GSM8K `97.6%` (`244/250`)**, **HumanEval `92.1%` (`151/164` — identical to BF16)**, **128K Needle PASS (`130,962` tok)**, **Count-200 PASS (3/3)**, **Stateful Prefix Cache PASS (`444/445`)**.

### Optional Native MTP-5 Adaptive (`--mtp 5 --spec-adaptive`, `3M` FP8 KV + Prefix Reuse)
- **Decode (`C=1`):** **`295.4 tok/s`** code (`3.4 ms/tok`, `+7.8%` vs v2), **`237.8 tok/s`** prose (**`+46.7%`** vs v2), **`297.7 tok/s`** structured (**`+19.4%`**), **`288.1 tok/s`** counting (`44–45 ms` TTFT).
- **Concurrency (`0` failed):** **`262.1 tok/s`** (`C=1`, `+25.2%`), **`404.7 tok/s`** (`C=2`, `+14.5%`), **`501.1 tok/s`** (`C=4`, `+7.9%`), **`620.6 tok/s`** (`C=8`, `104.2 tok/s` per stream).
- **Prefill & Long-Context Decode:** `32K: 7,799 tok/s` (`0.07 s` cached TTFT, `145.2 tok/s` decode after), `128K: 8,109 tok/s` (`0.17 s` cached TTFT, **`157.9 tok/s`** decode after — **`2.72×`** v2!); **`78.6–80.8 GiB`** VRAM (**`14.2–16.3 GiB`** free); **128K Needle PASS (`130,976` tok)**, **Count-200 PASS (3/3)**, **Stateful Prefix Cache PASS (`443/444`)**.

## Quickstart

1. Install **Tessera** (`kindlingai/tessera` `main` `d99df69+`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Download the pinned BF16 weights ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)):

```bash
hf download Qwen/Qwen4-35B-A3B \
  --revision c06f0c19d9411aba77f8d5948f69ae825c7161cb \
  --local-dir ./Qwen4-35B-A3B
```

3. Start the OpenAI-compatible server using this directory's `recipe.toml` (recommended — applies the `sm_120a` `[lower]` kernel dispatch and `max_rows=128` tuning automatically):

```bash
tesserax --recipe . --model ./Qwen4-35B-A3B serve --host 0.0.0.0 --port 8100
```

For maximum single-stream / low-batch speed (`295–298 tok/s` code/structured, `238 tok/s` prose, with stateful prefix reuse active), add `--mtp 5 --spec-adaptive --kv-cache-tokens 3145728`:

```bash
tesserax --recipe . --model ./Qwen4-35B-A3B serve --host 0.0.0.0 --port 8100 --mtp 5 --spec-adaptive --kv-cache-tokens 3145728
```

## What you need

- **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** (`sm_120a`)
- **~64–128 GB** host RAM + local NVMe (the 38.2 GiB sharded PLE n-gram table is mmap-backed from disk into host page cache; warm host RAM eliminates NVMe page-fault variance during decode)
- **~115 GB** free local NVMe for the official BF16 checkpoint (`105.84 GiB`)
- **Tessera** (`kindlingai/tessera` `main` `d99df69+`)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears, LM head, AND all 256 routed 3D MoE experts (`-31 GiB` VRAM vs BF16 MoE) |
| `[lower] compute` | `bf16` | BF16 Blackwell Tensor Core activations (`--dtype :operand=bf16`) |
| `[lower] barred` | `["cuda_mxfp8_decode"]` | Routes `sm_120a` dense MXFP8 decode onto `fast_gemv_mxfp8` (`M=1`) and `fast_mm_mxfp8` (`M=2..8`) |
| `[lower] shape` | `cuda_picked_bf16:max_rows = 128` | Keeps `C=4..8` MoE decode on register-pipelined `cuda_picked_mxfp8_gu`/`mix` (`+43%` at `C=8` over default `max_rows=48`) |
| `--kv-dtype` | `fp8` | FP8 KV cache for the 10 Qwen Sparse Attention layers (`~10 GiB` per 1M tokens) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `4194304` | `4M` (`4× 1M`) pooled FP8 KV capacity leaving `~8.8–10.5 GiB` free VRAM headroom (`3145728` with `--mtp 5`) |
| `--slots` | `8` | 8 concurrent continuous-batched slots |
| `--max-batch-rows` | `1024` | Prefill chunk size matching optimal grouped MXFP8 MoE throughput |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`0.17–0.18 s` cached 128K TTFT, works with and without `--mtp 5`) |
| `--mtp 5 --spec-adaptive` | optional | Native Qwen4 MTP speculative decoding (`295.4 tok/s` code, `237.8` prose, `297.7` structured, `288.1` counting) |

## Other sizes

- Running on a DGX Spark (128 GB unified memory)? See the [1× DGX Spark Tessera recipe](../../../dgx-spark/1x/bf16-tessera/README.md) (`2× 1M` FP8 KV, `55.6–57.3 tok/s` non-MTP, `80.2–80.6 tok/s` with MTP-5, `67–74 GiB` RAM).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`d99df696f4c1dc891d1fc05a8e74eea891dfe0e9`, includes PRs [#2092](https://github.com/kindlingai/tessera/pull/2092), [#2094](https://github.com/kindlingai/tessera/pull/2094), [#1993](https://github.com/kindlingai/tessera/pull/1993), [#2105](https://github.com/kindlingai/tessera/pull/2105), [#2107](https://github.com/kindlingai/tessera/pull/2107), [#2113](https://github.com/kindlingai/tessera/pull/2113))
- Weights: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
