# Hy4-flash on 1× RTX PRO 6000 Blackwell (Tessera · EXLR8 bit350-v3)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Tencent Hy4-flash (220B-A12B)** — 155.5B MoE backbone, 63.5B Engram table, 0.43B native BF16 vision tower, and 0.85B built-in **DFly2** speculative drafter — on **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** with **3M (`3× 1M`) pooled INT4 KV**, MXFP8 weights, BF16 compute, and continuous-batched **BatchDfly** using [Tessera](https://github.com/kindlingai/tessera) (**zero env vars required**).

## Results

Measured 2026-12-02 on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `sm_120`) using `bench.py --effort no_think`:

- **Decode (`C=1`, BatchDfly `k=5`):** **`217.1 tok/s`** code, **`99.5 tok/s`** prose, **`262.3 tok/s`** structured, **`290.7 tok/s`** counting (`TTFT 60 ms`).
- **Continuous-Batched Concurrency:** **`155.7 tok/s`** (`C=1`), **`223.4 tok/s`** (`C=2`), **`248.6 tok/s`** (`C=4`), **`308.2 tok/s`** (`C=8`).
- **Cold Prefill:** **`3,006 tok/s`** at 8K (`2.73 s`), **`3,700 tok/s`** at 32K (`8.85 s`), **`3,271 tok/s`** at 128K (`39.99 s`).
- **Memory & Headroom:** **`90,904–91,378 / 97,887 MiB`** live VRAM (**`5.7–6.2 GiB`** free headroom) with full **`3M` (`3,145,728`) INT4 KV** (`4` slots) + DFly2 + vision-bf16 loaded; zero prefill warm warnings.
- **Quality & Correctness:** **GSM8K `98.0%` (`245/250`)**, **HumanEval `95.7%` (`157/164`)**, **128K Needle PASS (`130,907` tok)**, **Count-200 PASS (3/3)**, **`0` suspect**.

![KL Divergence vs VRAM](docs/kl-curve.png)

## Quickstart

1. Install **Tessera** (`kindlingai/tessera` `main` `a3bbeebd+` / `v0.5.1+`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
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
  --manifest bit350-v3 \
  --weight-dtype mxfp8 \
  --dtype :operand=bf16 \
  --kv-dtype int4 \
  --max-model-len 1048576 \
  --kv-cache-tokens 3145728 \
  --slots 4 \
  --max-batch-rows 1024 \
  --mtp 5 \
  --spec-len 5 \
  --served-model-name hy4-flash
```

## What you need

- **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** (`sm_120`) with NVIDIA driver + **CUDA Toolkit** (`libnvrtc.so` for runtime kernel compilation)
- **~128 GB** host RAM (or fast local NVMe for the 84 GB Engram table)
- **~252 GB** free NVMe for the full EXLR8 pack (or ~147 GB for `dense` + `index` + `k3` + `k4` + `engram`)
- **Tessera** (`kindlingai/tessera` `main` `a3bbeebd+` / `v0.5.1+`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `bit350-v3` | Empirical KL-guided 3.50 bpw routed + K4 shared + MXFP8 dense |
| `--weight-dtype` | `mxfp8` | MXFP8 dense weights for ~7 GiB VRAM savings |
| `--dtype` | `:operand=bf16` | BF16 Blackwell Tensor Core activations |
| `--kv-dtype` | `int4` | INT4 MLA latent KV + FP8 GroupIndex cache (`~5.1 GiB` per 1M tokens) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `3145728` | `3× 1M` pooled INT4 KV capacity |
| `--slots` | `4` | 4 concurrent continuous-batched slots |
| `--max-batch-rows` | `1024` | Keeps prefill scratch inside 96 GB VRAM with zero warm warnings |
| `--mtp` / `--spec-len` | `5` / `5` | Built-in 0.85B DFly2 continuous-batched drafter (`BatchDfly`, sliding ring) |

## Other sizes

- Running on a single DGX Spark? See the [1× DGX Spark Tessera recipe](../../../dgx-spark/1x/exlr8-tessera/README.md) (`5× 1M` INT4 KV, `47.6 tok/s` code).
- Running across two DGX Sparks? See the [2× DGX Spark TP=2 Tessera recipe](../../../dgx-spark/2x/exlr8-tessera/README.md) (`11× 1M` INT4 KV, `71.7 tok/s` code).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`a3bbeebd988e7890d106cd37e9a40e9684524509` / `v0.5.1+`, includes PRs [#1741](https://github.com/kindlingai/tessera/pull/1741), [#1742](https://github.com/kindlingai/tessera/pull/1742), [#1743](https://github.com/kindlingai/tessera/pull/1743), [#1612](https://github.com/kindlingai/tessera/pull/1612), [#1694](https://github.com/kindlingai/tessera/pull/1694))
- Weights: [kindlingai/Hy4-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Hy4-flash-exlr8-k2-k3-k4) (`af09847afc180bef5394a763b49e130388eb2de3`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Tencent Hy License 1.0.
