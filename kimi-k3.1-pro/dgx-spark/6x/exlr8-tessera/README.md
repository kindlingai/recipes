# Kimi-K3.1-Pro on 6x DGX Spark TP=6 (Tessera · EXLR8 k1p5)

![Recipe Card](docs/card.png)

Native tensor-parallel (`TP=6`) CUDA inference for **Moonshot AI Kimi-K3.1-Pro (2.8T total / 104B active MoE)** across **6x NVIDIA DGX Spark (GB10, 768 GB unified total)** linked over 200GbE ConnectX-7 RoCEv2 (`--moe tp --sums arx --sum-wire fp8`) using [Tessera](https://github.com/kindlingai/tessera) (`v0.6.3+`) with EXLR8 `k1p5` (1.5 bpw routed experts, 2.0 bpw shared experts, MXFP8 dense, INT4 head, BF16 compute), **4x 112K pooled INT4 KV** (`114,688` max context per slot, zero history cuts), prefix cache reuse, verified anti-loop sampling defaults, and the **DSpark** speculative drafter (`Inferact/Kimi-K3.1-Pro-DSpark`).

## Results

Measured on 6x NVIDIA DGX Spark (GB10, 128 GB unified each, `sm_121a`, `199/199` offline kernels compiled with `0` spills) over dual-rail 200GbE ConnectX-7 RoCEv2 (`--moe tp --sums arx --sum-wire fp8`) using `tesserax` built from `kindlingai/tessera` tag `v0.6.3` (`1422f5598`) and locally materialized copies of the pinned HF target (`84b2e312`) and DSpark drafter (`50f5a10c`) weights (all 6 nodes verified `383/383` target files and drafter SHA-256 identical to HF), with the exact `[lower]`, `[serve]`, and `[config."generation_config.json"]` settings in `recipe.toml`:

- **Official RealMark (`ripal-v19`, `C=1, 2, 4`, final locked boot at server-default sampling `t=0.6, top_p=0.95, top_k=20, min_p=0.05`, `enable_thinking=false`):** **RIPAL `1,033.6 A+`** (`100%` match `A+` on observed work across all three concurrency levels, `0` API errors, `0` history cuts, `100%` prefix cache hit `73,179/73,243` restored in `0.61s` with 1-token blocks):
  - **`C=1`:** Score `771.7`, decode `27.3 tok/s`, prefill `339.4 tok/s`, `103K` context, `15/16` completed before time cap (`~621.5s` projected full batch; `100%` match `A+` on observed work)
  - **`C=2`:** Score `1,076.6`, aggregate decode `41.9 tok/s` (`20.9` per lane), prefill `318.3 tok/s`, `181K` total context, `16/16` completed (`100%` match `A+`)
  - **`C=4`:** Score `1,328.9`, aggregate decode `58.2 tok/s` (`14.5` per lane), prefill `301.9 tok/s`, `332K` total context, `16/16` completed (`100%` match `A+`)
- **Tool Eval (`regular`, 69 scenarios, final locked boot at `T=0` greedy, `enable_thinking=false`, `seed=42`):** **`92/100` (5-star Excellent)** (`60` pass, `7` partial, `2` fail, `0` safety warnings).
- **SparkDash Decode, Cold Prefill & 32K Recall (`T=0` greedy, same `v0.6.3` `1422f5598` build, weights, and 9 `[lower].shape` knobs from the prior boot before enabling `sampling_defaults = "model"`):**
  - **Decode (`T=0`, `enable_thinking=false`):** `prose` `29.8 / 37.2 / 49.3 tok/s` (`C=1/2/4`), `code` `52.2 / 60.9 / 87.3 tok/s`, `json` `41.1 / 74.6 / 98.9 tok/s`, `structured` `57.2 / 97.4 / 146.4 tok/s` (`52.7 tok/s` at 32K context, `384 ms` TTFT).
  - **Cold Prefill (uncached):** `674 tok/s` (2K), `626 tok/s` (8K), `599 tok/s` (32K), `577 tok/s` (64K).
  - **Long-Context 32K Recall (SparkDash Quality v2, `T=0`, `seed=1234`):** **`100%`** (`3/3` passed, `48/48` keys found, `48/48` grades correct).
- **Sampling Sweep (`sampling-sweep.py`, `12` prompts x `2` seeds = `24` trials per mode):** `temperature=0.6`, `top_p=0.95`, `top_k=20`, `min_p=0.05` passed **`24/24` (`100%`)**, `100%` JSON validity, and **`0/24` repetition loops** in both thinking-ON and thinking-OFF modes (compared with `1/24` / `4.2%` loops when `min_p` is omitted).
- **Memory Fit & Headroom (`tesserax size`):** `need = 109,491,691,728 B` (`101.97 GiB` per node: `94.50 GiB` weights, `5.98 GiB` 4x 112K INT4 KV, `1.20 GiB` scratch, `0.29 GiB` load copy; `fits: true`, `17.26 GiB` sizing headroom). Observed lowest `MemAvailable` across all 6 nodes during the final locked Tool Eval + RealMark `C=1, 2, 4` run: `2.95 to 4.02 GiB` (`0` OOMs).
- **EXLR8 `k1p5` Bundle Logit KL vs Upstream Reference:** Inherited bundle-level evaluation of `kindlingai/Kimi-K3.1-Pro-exlr8-k1p5` against upstream `moonshotai/Kimi-K3.1-Pro` (`80aff651`) reference logits (not re-scored through this MXFP8/INT4-head/INT4-KV/DSpark runtime):
  - Held-out (`40 x 2048`): mean KL `0.101669` / median `0.009268` (`91.793%` top-1, PPL `2.2435`)
  - 4K Sparse DSA (`16 x 4096`): mean KL `0.055065` / median `0.006997` (`92.924%` top-1, PPL `2.2249`)

## Quickstart

1. Install **Tessera** (`v0.6.3+`) on all six DGX Sparks:

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Run directly with this recipe on each node (downloads pinned `kindlingai/Kimi-K3.1-Pro-exlr8-k1p5` and `Inferact/Kimi-K3.1-Pro-DSpark` automatically). Replace `<NODE0_IP>..<NODE5_IP>` with your 200GbE fabric IPs and `<HCA0>:<GID>,<HCA1>:<GID>` (`show_gids`) with each node's ConnectX-7 RoCEv2 interfaces:

```bash
# On Ranks 1..5 (workers, replacing <RANK> and per-node --verbs):
tesserax --recipe kindling:kimi-k3.1-pro:cuda:6x serve \
  --rank <RANK> \
  --peers <NODE0_IP>:9000,<NODE1_IP>:9000,<NODE2_IP>:9000,<NODE3_IP>:9000,<NODE4_IP>:9000,<NODE5_IP>:9000 \
  --verbs <HCA0>:<GID>,<HCA1>:<GID>

# On Rank 0 (coordinator, serves OpenAI API on :8100):
tesserax --recipe kindling:kimi-k3.1-pro:cuda:6x serve \
  --host 0.0.0.0 --port 8100 \
  --rank 0 \
  --peers <NODE0_IP>:9000,<NODE1_IP>:9000,<NODE2_IP>:9000,<NODE3_IP>:9000,<NODE4_IP>:9000,<NODE5_IP>:9000 \
  --verbs <HCA0>:<GID>,<HCA1>:<GID>
```

To verify memory sizing on each node before booting:

```bash
tesserax --recipe kindling:kimi-k3.1-pro:cuda:6x size \
  --rank 0 \
  --peers <NODE0_IP>:9000,<NODE1_IP>:9000,<NODE2_IP>:9000,<NODE3_IP>:9000,<NODE4_IP>:9000,<NODE5_IP>:9000
```

## What you need

- **6x NVIDIA DGX Spark (GB10, 128 GB unified each, 768 GB total)** linked over 200GbE ConnectX-7 RoCEv2 (`sm_121`)
- **~625 GB (~582 GiB)** free local NVMe per node (`564 GiB` / `605 GB` EXLR8 `k1p5` weights + `4.6 GiB` / `5.0 GB` DSpark drafter = `~610 GB` / `~568 GiB` raw shards plus metadata and cache headroom)
- **Tessera** (`kindlingai/tessera` `v0.6.3+`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k1p5` | EXLR8 v4: 1.5 bpw routed experts + 2.0 bpw shared experts |
| `--weight-dtype` | `mxfp8` | MXFP8 dense weights for faster TP=6 decode and extra KV headroom |
| `--head-dtype` | `int4_g32` | INT4 group-32 LM head to save unified memory for full 4x 112K KV |
| `--dtype` | `:operand=bf16` | BF16 Blackwell Tensor Core activations |
| `--kv-dtype` | `int4` | INT4 MLA latent KV cache (`4x 112K` untruncated concurrent slots) |
| `--max-model-len` | `114688` | 112K per-slot context (fits full RealMark `C=1, 2, 4` without history cuts) |
| `--slots` / `--max-batch-rows` | `4` / `512` | 4 concurrent slots with 512-row chunked prefill |
| `--moe` / `--sums` / `--sum-wire` | `tp` / `arx` / `fp8` | Tensor-parallel MoE + GPU-direct RoCEv2 all-reduce with FP8 wire compression |
| `--draft` | `Kimi-K3.1-Pro-DSpark` | DSpark speculative drafter with online TTT (`ttt_lr=200`, `ttt_every=4`, `suffix_min=2`) |
| `--attic` / `--reads` / `--read-threads` | `true` / `direct` / `2` | Display carveout lender + direct I/O weight loading to avoid Linux page-cache spikes |
| `--reuse-prefix` | `true` | Prefix cache reuse across multi-turn agentic sessions |
| `--sampling-defaults` | `model` (`t=0.6`, `top_p=0.95`, `top_k=20`, `min_p=0.05`) | Sampling sweep winner (`0/24` loops, `100%` JSON per mode in thinking-ON & OFF) |

## Other sizes

- No other hardware sizes are currently published for Kimi-K3.1-Pro.

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.6.3` (`1422f5598`, includes PRs [#2381](https://github.com/kindlingai/tessera/pull/2381) and [#2382](https://github.com/kindlingai/tessera/pull/2382))
- Weights: [kindlingai/Kimi-K3.1-Pro-exlr8-k1p5](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5) (`84b2e312cd722750104c1730ec89d468ef56760b`)
- Drafter: [Inferact/Kimi-K3.1-Pro-DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) (`50f5a10c9385fb9a225c534dda8f7a1f5ae87110`)

## License

Recipe files are Apache-2.0. Kimi-K3.1-Pro model weights are distributed under the upstream Kimi K3.1-Pro License.
