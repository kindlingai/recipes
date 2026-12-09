# Amazon Ergo on 4× DGX Spark (Tessera · EXLR8 2.5 · EP=4)

![Recipe Card](docs/card.png)

Native multi-node inference for **Amazon Ergo** in **EXLR8 2.5** on **four NVIDIA DGX Sparks (GB10)** with [Tessera](https://github.com/kindlingai/tessera) `>=0.6.6`. Experts are split across the four nodes (expert-parallel MoE over RoCE). Dense layers and the LM head use MXFP8 with BF16 compute; the KV cache and the RoCE wire use FP8. The co-located adaptive DFlash drafter is enabled by default. The recipe serves **10 concurrent slots at 128K context** (`1,310,720` pooled FP8 KV tokens).

## Results

Measured on four NVIDIA DGX Sparks over ConnectX-7 RoCEv2 with official `tesserax v0.6.6` (`ea686aa`), booted from this `recipe.toml` with no custom environment variables.

- **SparkDash decode (`C=1`):** **`36.52 tok/s`** code · **`33.80 tok/s`** structured · `30.87 tok/s` JSON · `23.54 tok/s` prose.
- **Concurrency (structured aggregate):** `51.27 tok/s` at `C=2` · `76.54 tok/s` at `C=4` · **`92.30 tok/s`** at `C=8`.
- **Cold prefill:** `1,155.55` (1K) · `1,280.23` (2K) · **`1,343.39`** (4K) · `1,315.47` (8K) · `1,307.50` (16K) · `1,310.22` (32K) · `1,292.02` (64K) tok/s.
- **RealMark `C=1, 2, 4`** (`enable_thinking=false`, auto tool choice): **`1,153.1 A`** RIPAL score; `C=1` `860.7` (`100%` A+), `C=2` `1,199.1` (`99.9%` A), `C=4` `1,485.3` (`99.8%` A); `48/48` tasks, `0` errors.
- **Quality:** SparkDash Quality v2 **`95%`** (`1,238` items; QA `86%`, Reasoning `98%`, Arithmetic `96.5%`, State tracking `99.5%`, GSM8K `99.5%`, MMLU-Pro `90.5%`) · SparkDash Tool Eval **`93 / 100`** (`69` scenarios: `62` pass, `4` partial, `3` fail).
- **Memory:** lowest free memory `9.28 GiB` per Spark during the benchmark.

## Quickstart

1. On **each** of the four DGX Sparks, install official **Tessera** `v0.6.6` or later and fetch this recipe:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
git clone https://github.com/kindlingai/recipes
cd recipes/amazon-ergo/dgx-spark/4x/exlr8-tessera
```

2. Start one rank per node. All precision, KV, drafter and MoE settings come from `recipe.toml`, so you pass only the cluster topology. Use the same `--peers` list on all four nodes and fill in your own addresses, RDMA device names and GIDs:

```bash
# Nodes 2, 3 and 4: --rank 1, 2 and 3
tesserax --recipe . serve --rank <1|2|3> \
  --peers <IP0>:29500,<IP1>:29500,<IP2>:29500,<IP3>:29500 \
  --verbs <HCA0>:<GID>,<HCA1>:<GID>

# Node 1 (rank 0) serves the OpenAI-compatible API
tesserax --recipe . serve --rank 0 --host 0.0.0.0 --port 8100 \
  --peers <IP0>:29500,<IP1>:29500,<IP2>:29500,<IP3>:29500 \
  --verbs <HCA0>:<GID>,<HCA1>:<GID>
```

3. Send a test chat completion to rank 0 (omitted sampling parameters inherit `temperature=0.6, top_p=0.95, top_k=20, min_p=0.1` via `sampling_defaults = "model"`):

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "amazon-ergo-gb10x4",
  "messages": [{"role": "user", "content": "Write a haiku about local inference."}],
  "max_tokens": 512
}'
```

## What you need

- **4× NVIDIA DGX Spark (GB10, 128 GB unified memory)** connected over RoCE (ConnectX-7).
- **Tessera** `>=0.6.6` on every node (verified on official `v0.6.6`, `ea686aa`).
- The pinned weights download automatically on first start; the drafter ships in the same repository.

## Settings

| `recipe.toml` key | Value | Purpose |
|---|---|---|
| `manifest` | `exlr8-2p5` | EXLR8 2.5 width profile |
| `weight_dtype` / `head_dtype` | `mxfp8` | MXFP8 dense projections and LM head |
| `dtype` / `[lower.pins].activations` | `:operand=bf16` / `bf16` | BF16 compute operands and activations |
| `draft` | `auto` | Co-located adaptive DFlash drafter |
| `kv_dtype` | `fp8` | FP8 KV cache |
| `sum_wire` | `fp8` | FP8 collective wire format over RoCE |
| `moe` / `sums` | `ep` / `arx` | Expert-parallel MoE with RoCE collectives |
| `max_model_len` | `131072` | 128K context per request |
| `slots` | `10` | Up to 10 concurrent continuous-batched requests (`1,310,720` FP8 KV tokens) |
| `max_batch_rows` | `2048` | Prefill chunk size |
| `reuse_prefix` | `true` | Reuses shared prompt prefixes across requests |
| `sampling_defaults` | `model` | Applies the `[config."generation_config.json"]` sampling values when requests omit them |

## Other sizes

This is the only Amazon Ergo recipe in this repository. It needs all four DGX Sparks and does not run on fewer nodes.

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `amazon-ergo-exlr8-tessera-4x-spark` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.6` (official `v0.6.6`, `ea686aa`)
- Weights: [kindlingai/amazon-ergo-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/amazon-ergo-exlr8-k2-k3-k4) (`bea3476608623dd7b089842d7b1eb17557299d22`)

## License

Recipe files use the repository's MIT license. Model weights remain subject to their upstream license.
