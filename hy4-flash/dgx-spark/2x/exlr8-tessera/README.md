# Hy4-flash on 2× DGX Spark TP=2 (Tessera · EXLR8 k4)

![Recipe Card](docs/card.png)

Native tensor-parallel (`TP=2`) CUDA inference for **Tencent Hy4-flash (220B-A12B)** — 155.5B MoE backbone (all-K4 EXLR8), 63.5B Engram table, 0.43B native BF16 vision tower, and 0.85B built-in **DFly2** speculative drafter — across **two NVIDIA DGX Sparks (256 GB total)** linked over ConnectX-7 RoCEv2 (`--sums arx`) with **11M (`11× 1M`) pooled INT4 KV**, MXFP8 weights, BF16 compute, and continuous-batched **BatchDfly** using [Tessera](https://github.com/kindlingai/tessera) (**zero env vars required**).

## Results

Measured 2026-12-02 on 2× NVIDIA DGX Spark (GB10, 128 GB each, `sm_121`) over dual-lane 200GbE ConnectX-7 RoCEv2 (`--moe tp --sums arx`) using `bench.py --effort no_think` (benchmarked at `12× 1M` = `12,582,912` tokens, `122/123 GiB` per rank; recipe defaults to `11× 1M` for `~6.5 GiB` OS headroom/rank):

- **Decode (`C=1`, BatchDfly `k=5`, all-K4):** **`71.7 tok/s`** code, **`32.4 tok/s`** prose, **`92.7 tok/s`** structured, **`102.9 tok/s`** counting (`TTFT 160 ms`).
- **Continuous-Batched Concurrency (`BatchDfly`):** **`48.9 tok/s`** (`C=1`), **`81.5 tok/s`** (`C=2`), **`100.5 tok/s`** (`C=4`), **`122.5 tok/s`** (`C=8`, `0` failed, `1.05 s` p50 / `1.15 s` p90 TTFT).
- **Cold Prefill (flat scaling):** **`1,154 tok/s`** at 8K (`7.12 s`), **`1,508 tok/s`** at 32K (`21.70 s`), **`1,525 tok/s`** at 128K (`86.04 s`).
- **Verification:** **128K Needle PASS (`131,182` tok)**, **Count-200 PASS (3/3)**, **`0` suspect**.

![KL Divergence vs VRAM](docs/kl-curve.png)

## Quickstart

1. Install **Tessera** (`kindlingai/tessera` `main` `a3bbeebd+` / `v0.5.1+`) on both DGX Sparks:

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Download the pinned EXLR8 weights ([kindlingai/Hy4-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Hy4-flash-exlr8-k2-k3-k4)) onto both nodes:

```bash
hf download kindlingai/Hy4-flash-exlr8-k2-k3-k4 \
  --revision af09847afc180bef5394a763b49e130388eb2de3 \
  --local-dir ./Hy4-flash-exlr8
```

3. Start **Rank 1** (worker) and **Rank 0** (coordinator serving OpenAI API on `:8100`). Replace peer IPs and `--verbs` HCAs/GIDs (`show_gids`) with your ConnectX-7 links:

```bash
# On Node 2 (rank 1):
tesserax --model ./Hy4-flash-exlr8 serve \
  --manifest k4 --weight-dtype mxfp8 --dtype :operand=bf16 \
  --kv-dtype int4 --max-model-len 1048576 --kv-cache-tokens 11534336 --slots 11 \
  --mtp 5 --spec-len 5 --moe tp --sums arx \
  --rank 1 --peers <NODE0_IP>:29500,<NODE1_IP>:29500 \
  --verbs <NODE1_HCA0>:<GID>,<NODE1_HCA1>:<GID>

# On Node 1 (rank 0, serves OpenAI API on :8100):
tesserax --model ./Hy4-flash-exlr8 serve \
  --host 0.0.0.0 --port 8100 \
  --manifest k4 --weight-dtype mxfp8 --dtype :operand=bf16 \
  --kv-dtype int4 --max-model-len 1048576 --kv-cache-tokens 11534336 --slots 11 \
  --mtp 5 --spec-len 5 --moe tp --sums arx \
  --rank 0 --peers <NODE0_IP>:29500,<NODE1_IP>:29500 \
  --verbs <NODE0_HCA0>:<GID>,<NODE0_HCA1>:<GID> \
  --served-model-name hy4-flash
```

## What you need

- **2× NVIDIA DGX Spark (GB10, 128 GB each, 256 GB total)** linked over ConnectX-7 RoCEv2 (`sm_121`)
- **~175 GB** free local NVMe per node for `dense` + `index` + `k4` + `engram` (or ~252 GB for the full pack)
- **Tessera** (`kindlingai/tessera` `main` `a3bbeebd+` / `v0.5.1+`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | All-K4 routed & shared + MXFP8 dense (sharded TP=2 across 2 Sparks) |
| `--weight-dtype` | `mxfp8` | MXFP8 dense weights for faster TP=2 decode and extra KV headroom |
| `--dtype` | `:operand=bf16` | BF16 Blackwell Tensor Core activations |
| `--kv-dtype` | `int4` | INT4 MLA latent KV + FP8 GroupIndex cache (`~5.1 GiB` per 1M tokens) |
| `--max-model-len` | `1048576` | Full native 1M context per slot |
| `--kv-cache-tokens` | `11534336` | `11× 1M` pooled INT4 KV capacity (`~6.5 GiB` OS headroom/rank; `12× 1M` also fits) |
| `--slots` | `11` | 11 concurrent continuous-batched 1M slots |
| `--mtp` / `--spec-len` | `5` / `5` | Built-in 0.85B DFly2 continuous-batched drafter (`BatchDfly`, sliding ring) |
| `--moe` / `--sums` | `tp` / `arx` | Tensor-parallel MoE sharding + GPU-direct RoCEv2 all-reduce (`--verbs`) |

## Other sizes

- Running on a single Spark? See the [1× DGX Spark Tessera recipe](../../1x/exlr8-tessera/README.md) (`5× 1M` INT4 KV, `47.6 tok/s` code).
- Running on a 96 GB workstation GPU? See the [1× RTX PRO 6000 Tessera recipe](../../../rtx-pro-6000/1x/exlr8-tessera/README.md) (`3× 1M` INT4 KV, `217.1 tok/s` code).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`a3bbeebd988e7890d106cd37e9a40e9684524509` / `v0.5.1+`, includes PRs [#1741](https://github.com/kindlingai/tessera/pull/1741), [#1742](https://github.com/kindlingai/tessera/pull/1742), [#1743](https://github.com/kindlingai/tessera/pull/1743), [#1612](https://github.com/kindlingai/tessera/pull/1612), [#1694](https://github.com/kindlingai/tessera/pull/1694))
- Weights: [kindlingai/Hy4-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Hy4-flash-exlr8-k2-k3-k4) (`af09847afc180bef5394a763b49e130388eb2de3`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Tencent Hy License 1.0.
