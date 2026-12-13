# Hy4-flash on 1× DGX Spark (Tessera · EXLR8 k4)

![Recipe Card](docs/card.png)

Native single-Spark CUDA inference for **Tencent Hy4-flash (220B-A12B)** — 155.5B MoE backbone (all-K4 EXLR8), 63.5B Engram table, 0.43B native BF16 vision tower, and 0.85B built-in **DFly2** speculative drafter — on **1× NVIDIA DGX Spark (GB10, 128 GB)** with **5M (`5× 1M`) pooled INT4 KV**, MXFP8 weights, BF16 compute, and continuous-batched **BatchDfly** using [Tessera](https://github.com/kindlingai/tessera) (**zero env vars required**).

## Results

Measured 2026-12-02 on 1× NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121`) using `bench.py --effort no_think`:

- **Decode (`C=1`, BatchDfly `k=5`, all-K4):** **`47.6 tok/s`** code, **`22.4 tok/s`** prose, **`59.9 tok/s`** structured, **`67.0 tok/s`** counting (`TTFT 240 ms`).
- **Continuous-Batched Concurrency:** **`32.9 tok/s`** (`C=1`), **`50.2 tok/s`** (`C=2`), **`49.4 tok/s`** (`C=4`), **`73.8 tok/s`** (`C=8`).
- **Cold Prefill:** **`809 tok/s`** at 8K (`10.16 s`), **`950 tok/s`** at 32K (`34.46 s`), **`936 tok/s`** at 128K (`140.09 s`).
- **Memory & Verification:** **`119–121 / 123 GiB`** unified RAM with full **`5M` (`5,242,880`) INT4 KV** (`5` slots) loaded; **128K Needle PASS (`130,984` tok)**, **Count-200 PASS (3/3)**, **`0` suspect**.

![KL Divergence vs VRAM](docs/kl-curve.png)

## Quickstart

1. Install **Tessera** (`kindlingai/tessera` `main` `a3bbeebd+` / `v0.5.1+`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Download the pinned EXLR8 weights ([kindlingai/Hy4-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Hy4-flash-exlr8-k2-k3-k4)):

```bash
hf download kindlingai/Hy4-flash-exlr8-k2-k3-k4 \
  --revision af09847afc180bef5394a763b49e130388eb2de3 \
  --local-dir ./Hy4-flash-exlr8
```

3. Start the OpenAI-compatible server (or pass `--recipe .` from this folder):

```bash
tesserax --model ./Hy4-flash-exlr8 serve \
  --host 0.0.0.0 --port 8100 \
  --manifest k4 \
  --weight-dtype mxfp8 \
  --dtype :operand=bf16 \
  --kv-dtype int4 \
  --max-model-len 1048576 \
  --kv-cache-tokens 5242880 \
  --slots 5 \
  --mtp 5 \
  --spec-len 5 \
  --served-model-name hy4-flash
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** (`sm_121`)
- **~175 GB** free local NVMe for `dense` + `index` + `k4` + `engram` (or ~252 GB for the full pack)
- **Tessera** (`kindlingai/tessera` `main` `a3bbeebd+` / `v0.5.1+`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | All-K4 routed & shared + MXFP8 dense (optional `--manifest bit350-v3` saves `~9 GB`) |
| `--weight-dtype` | `mxfp8` | MXFP8 dense weights for higher speed and lower memory footprint |
| `--dtype` | `:operand=bf16` | BF16 Blackwell Tensor Core activations |
| `--kv-dtype` | `int4` | INT4 MLA latent KV + FP8 GroupIndex cache (`~5.1 GiB` per 1M tokens) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `5242880` | `5× 1M` pooled INT4 KV capacity |
| `--slots` | `5` | 5 concurrent continuous-batched 1M slots |
| `--mtp` / `--spec-len` | `5` / `5` | Built-in 0.85B DFly2 continuous-batched drafter (`BatchDfly`, sliding ring) |

## Other sizes

- Running on a 96 GB workstation GPU? See the [1× RTX PRO 6000 Tessera recipe](../../../rtx-pro-6000/1x/exlr8-tessera/README.md) (`3× 1M` INT4 KV, `217.1 tok/s` code).
- Running across two DGX Sparks? See the [2× DGX Spark TP=2 Tessera recipe](../../2x/exlr8-tessera/README.md) (`11× 1M` INT4 KV, `71.7 tok/s` code).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`a3bbeebd988e7890d106cd37e9a40e9684524509` / `v0.5.1+`, includes PRs [#1741](https://github.com/kindlingai/tessera/pull/1741), [#1742](https://github.com/kindlingai/tessera/pull/1742), [#1743](https://github.com/kindlingai/tessera/pull/1743), [#1612](https://github.com/kindlingai/tessera/pull/1612), [#1694](https://github.com/kindlingai/tessera/pull/1694))
- Weights: [kindlingai/Hy4-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Hy4-flash-exlr8-k2-k3-k4) (`af09847afc180bef5394a763b49e130388eb2de3`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Tencent Hy License 1.0.
