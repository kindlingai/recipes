# Qwen4-35B-A3B on 1× DGX Spark (Tessera · MXFP8 + MTP)

![Recipe Card](docs/card.png)

Native single-Spark CUDA inference for **Qwen4-35B-A3B** — 35B-A3B MoE backbone (256 experts, 8 routed + 1 shared), 20B sharded PLE n-gram embedding table (mmap-backed from NVMe / unified RAM page cache), native BF16 vision tower (3D M-RoPE), native MTP speculative drafter, and native 1,048,576-token hybrid Gated DeltaNet + Qwen Sparse Attention context — on **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** from official BF16 weights with load-time **MXFP8 repacking of both dense linears and all 256 routed 3D MoE experts**, **2M (`2× 1M`) pooled FP8 KV** (`8` slots), stateful prefix reuse, GB10-tuned `[lower]` kernel dispatch in `recipe.toml`, and optional native **MTP-5 adaptive speculative decoding** using [Tessera](https://github.com/kindlingai/tessera) (**zero env vars required**).

## Results

Measured 2026-12-05 on 1× NVIDIA DGX Spark (GB10, 128 GB unified / 123 GiB usable, `sm_121a`, local NVMe) using `bench.py --effort off --prefill-sizes 8192,32768` on `kindlingai/tessera` `main` (`c084bbbd`):

### Default (`2M` FP8 KV + Prefix Reuse)
- **Decode (`C=1`):** **`55.6 tok/s`** code (`+8.8%` vs v2), **`55.7 tok/s`** prose (`+13.2%`), **`56.3 tok/s`** structured (`+7.4%`), **`57.3 tok/s`** counting (`+7.3%`; `143–149 ms` TTFT).
- **Continuous-Batched Concurrency:** **`56.2 tok/s`** (`C=1`), **`82.4 tok/s`** (`C=2`, **`+48.5%`** vs v2), **`108.5 tok/s`** (`C=4`, `+10.0%`), **`141.1 tok/s`** (`C=8`, `606 ms` p50 / `669 ms` p90 TTFT, `18.3 tok/s` per stream).
- **Cold & Cached Prefill:** **`2,027 tok/s`** at 8K (`4.05 s` cold / **`0.14 s`** cached, **`52.3 tok/s`** decode after), **`2,455 tok/s`** at 32K (`13.33 s` cold / **`0.17 s`** cached, **`51.9 tok/s`** decode after — **`+86%`** vs v2).
- **Memory & Verification:** **`67 / 123 GiB`** unified RAM (**`56 GiB` available**) with full **`2M` (`2,097,152`) FP8 KV** (`8` slots) + vision-bf16 loaded; **128K Needle PASS (`131,200` tok)**, **Count-200 PASS (3/3)**, **Stateful Prefix Cache PASS (`472/473`)**, **`0` suspect** in decode/correctness. *(The identical 3D MXFP8 weight path scores **97.6% GSM8K (`244/250`)** and **92.1% HumanEval (`151/164`)** — matching BF16.)*

### Optional Native MTP-5 Adaptive (`--mtp 5 --spec-adaptive`, `2M` FP8 KV + Prefix Reuse)
- **Decode (`C=1`):** **`80.2 tok/s`** code (`+44%` vs non-MTP, `+7.9%` vs v2 MTP-5), **`63.7 tok/s`** prose (`+12.1%` vs v2), **`80.6 tok/s`** structured, **`79.4 tok/s`** counting (`147–149 ms` TTFT).
- **Concurrency (`0` failed):** **`73.3 tok/s`** (`C=1`, `+21.2%` vs v2), **`103.1 tok/s`** (`C=2`), **`122.6 tok/s`** (`C=4`, `+11.6%`), **`141.9 tok/s`** (`C=8`, `21.9 tok/s` per stream).
- **Prefill & Memory:** `8K: 1,829 tok/s` (`0.15 s` cached TTFT, `51.8 tok/s` decode after), `32K: 2,173 tok/s` (`0.18 s` cached TTFT, `50.7 tok/s` decode after); **`74 / 123 GiB`** unified RAM at boot (**`48 GiB` free**, `44 GiB` available after 128K needle); **128K Needle PASS (`131,014` tok)**, **Count-200 PASS (3/3)**, **Stateful Prefix Cache PASS (`445/446`)**.

## Quickstart

1. Install **Tessera** (`kindlingai/tessera` `main` `c084bbbd+`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Download the pinned BF16 weights ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)):

```bash
hf download Qwen/Qwen4-35B-A3B \
  --revision c06f0c19d9411aba77f8d5948f69ae825c7161cb \
  --local-dir ./Qwen4-35B-A3B
```

3. Start the OpenAI-compatible server using this directory's `recipe.toml` (recommended — applies the GB10 `[lower]` kernel dispatch and shape tuning automatically):

```bash
tesserax --recipe . --model ./Qwen4-35B-A3B serve --host 0.0.0.0 --port 8100
```

For maximum single-stream and concurrent speed (`80.2–80.6 tok/s` code/structured, `141.9 tok/s` at `C=8`, with stateful prefix reuse active), add `--mtp 5 --spec-adaptive`:

```bash
tesserax --recipe . --model ./Qwen4-35B-A3B serve --host 0.0.0.0 --port 8100 --mtp 5 --spec-adaptive
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** (`sm_121a`)
- **~115 GB** free local NVMe for the official BF16 checkpoint (`105.84 GiB`, including the 38.2 GiB mmap-backed sharded PLE table)
- **Tessera** (`kindlingai/tessera` `main` `c084bbbd+`)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears, LM head, AND all 256 routed 3D MoE experts (`-31 GiB` RAM vs BF16 MoE) |
| `[lower] compute` | `bf16` | BF16 Blackwell Tensor Core activations (`--dtype :operand=bf16`) |
| `[lower] barred` | `["cuda_mxfp8_decode"]` | Routes GB10 dense MXFP8 decode onto `fast_gemv_mxfp8` (`M=1`) and `fast_mm_mxfp8` (`M=2..8`) |
| `[lower] shape` | GB10-tuned (`fast_gemv_mxfp8`, `delta`, `cuda_picked_bf16:max_rows=128`) | Tunes `rows=1..1` dense/DeltaNet launches and keeps `C=4..8` MoE decode on pipelined `cuda_picked_mxfp8_gu`/`mix` (`+14.7%` at `C=8`) |
| `--kv-dtype` | `fp8` | FP8 KV cache for the 10 Qwen Sparse Attention layers (`~10 GiB` per 1M tokens) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `2097152` | `2× 1M` pooled FP8 KV capacity leaving `~56 GiB` unified RAM free (`~44–48 GiB` with `--mtp 5`) for OS + PLE page cache |
| `--slots` | `8` | 8 concurrent continuous-batched slots |
| `--max-batch-rows` | `1024` | Prefill chunk size matching optimal grouped MXFP8 MoE throughput |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`0.17–0.18 s` cached 32K TTFT, works with and without `--mtp 5`) |
| `--mtp 5 --spec-adaptive` | optional | Native Qwen4 MTP speculative decoding (`80.2 tok/s` code, `63.7` prose, `80.6` structured, `79.4` counting, `141.9` at `C=8`) |

## Other sizes

- Running on a 96 GB workstation GPU? See the [1× RTX PRO 6000 Tessera recipe](../../../rtx-pro-6000/1x/bf16-tessera/README.md) (`4M` FP8 KV, `161.3–163.1 tok/s` non-MTP, `651.6 tok/s` at `C=8`, `274.1 tok/s` with MTP-5).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`c084bbbd3bb1d8cc601e2f6313477cee285a4ffb`, includes PRs [#2092](https://github.com/kindlingai/tessera/pull/2092), [#2094](https://github.com/kindlingai/tessera/pull/2094), [#2060](https://github.com/kindlingai/tessera/pull/2060), [#2089](https://github.com/kindlingai/tessera/pull/2089), [#2093](https://github.com/kindlingai/tessera/pull/2093), [#1908](https://github.com/kindlingai/tessera/pull/1908), [#1920](https://github.com/kindlingai/tessera/pull/1920), [#2020](https://github.com/kindlingai/tessera/pull/2020), [#2064](https://github.com/kindlingai/tessera/pull/2064), [#2069](https://github.com/kindlingai/tessera/pull/2069))
- Weights: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
