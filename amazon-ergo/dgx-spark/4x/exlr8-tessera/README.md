# Amazon Ergo on 4× DGX Spark TP=4 (Tessera · EXLR8)

![Recipe Card](docs/card.png)

Full 64-layer Amazon Ergo on four NVIDIA DGX Sparks with [Tessera](https://github.com/kindlingai/tessera), [EXLR8 K2 weights](https://huggingface.co/kindlingai/amazon-ergo-exlr8-k2-k3-k4), automatic drafter, FP8 KV, and stock expert-parallel MoE. This recipe serves 32 concurrent 64K slots on four nodes over 200 GbE RoCE.

## Results

Measured 2026-12-03 on four NVIDIA DGX Sparks with pure Tessera `origin/main` `f70689a9548c8182112e49dd3a032c2f03015a3c`, stock `recipe.toml` (`--manifest k2 --weight-dtype mxfp8 --head-dtype mxfp8 --dtype :operand=bf16 --dtype @activation=bf16 --kv-dtype fp8 --sum-wire fp8 --moe ep --sums arx --draft auto --max-model-len 65536 --slots 32`), and no custom environment variables. Decode and prefill below come from the official SparkDash run; the 32-stream capacity smoke is a separate run on the same stock configuration. Rates are tokens per second (tok/s).

### Decode

Aggregate decode tok/s for the official SparkDash workloads (400 output tokens per request):

| Workload | C=1 | C=2 | C=4 | C=8 |
|---|---:|---:|---:|---:|
| Structured | 36.75 | 60.86 | 89.56 | 120.43 |
| Code | 33.56 | 49.19 | 63.22 | 98.26 |
| JSON | 30.79 | 50.56 | 69.31 | 95.52 |
| Prose | 30.53 | 41.42 | 63.18 | 86.95 |

At 32K context, the cached structured workload measured **45.94 tok/s** at C=1 and **61.94 tok/s** aggregate at C=2. These are cached-context results, not cold prefill.

### Cold prefill

Each point used three uncached samples (`0` cached tokens); prompt-token counts include chat formatting.

| Target prompt | Actual prompt tokens | Prefill tok/s | Mean TTFT |
|---|---:|---:|---:|
| 1K | 1,099 | 1,175.88 | 1.31 |
| 2K | 2,125 | 1,348.59 | 1.95 |
| 4K | 4,173 | 1,395.56 | 3.37 |
| 8K | 8,271 | 1,367.85 | 6.42 |
| 16K | 16,461 | 1,377.49 | 12.33 |
| 32K | 32,841 | 1,357.83 | 24.56 |

### Capacity

| Item | Measured result |
|---|---:|
| Context per slot | 65,536 tokens |
| Concurrent slots | 32 × 64K |
| FP8 KV pool | 2,097,152 tokens (2.10M) |
| 32-stream capacity smoke | 32/32 completed; 201.70 aggregate tok/s |
| Minimum free memory | 9.34 GiB per Spark |

### Quality

**Long context:** SparkDash Quality v2 passed 3/3 at 32K, finding **48/48 keys** with **0 stale**. A separate passkey needle test passed **3/3** at **19,393**, **34,941**, and **34,940** actual prompt tokens. The longest tested prompt was 34,941 tokens; this is not a 60K recall claim.

**BF16-Gold KL:** lower is closer to the BF16-Gold output distribution. All four candidates used the same 80×4096-token evaluation.

| Candidate | Overall mean KL, 80 rows | In-mix mean KL, 64 rows | WikiText mean KL, 16 rows |
|---|---:|---:|---:|
| MXFP4 | 0.021725 | 0.016961 | 0.040780 |
| EXLR8 K3 | 0.024417 | 0.016306 | 0.056861 |
| TFQ-Balanced | 0.028897 | 0.017866 | 0.073019 |
| **EXLR8 K2 (this recipe)** | **0.072768** | **0.041240** | **0.198883** |

EXLR8 K2 (used by this 4× Spark recipe to fit 32× 64K FP8 KV slots within 128 GB/node) has 93.441% in-mix Top-1 agreement and +2.424% in-mix perplexity versus BF16-Gold. EXLR8 K3 has the lowest in-mix KL of the four; MXFP4 has the lowest overall and WikiText KL.

![BF16-Gold quality comparison](docs/ergo-quality-h2h.png)

Optional `--moe tp` on the same four-node build measured structured decode **50.98 / 99.30 / 126.78 tok/s** at C=1/4/8, code C=1 **43.40 tok/s**, and cached 32K structured C=2 **72.46 tok/s**.
At cold 32K prefill, TP measured **1,052.18 tok/s** vs stock EP **1,357.83 tok/s** (about 23% lower); the recipe defaults to EP.

## Quickstart

Install Tessera from `origin/main` at commit `f70689a9548c8182112e49dd3a032c2f03015a3c` (or a release with `--recipe kindling:` support) on all four nodes. All precision, KV, drafter, and MoE flags live in `recipe.toml`, so you only pass cluster topology (`--rank`, `--peers`, `--verbs`):

```bash
# On nodes 2, 3 and 4: set --rank to 1, 2 and 3 respectively.
tesserax --recipe ./amazon-ergo/dgx-spark/4x/exlr8-tessera serve \
  --rank <THIS_NODE_RANK> \
  --peers <NODE0_ADDRESS>:29500,<NODE1_ADDRESS>:29500,<NODE2_ADDRESS>:29500,<NODE3_ADDRESS>:29500 \
  --verbs <LOCAL_HCA>:<GID>

# On node 1 (rank 0, OpenAI-compatible API):
tesserax --recipe ./amazon-ergo/dgx-spark/4x/exlr8-tessera serve \
  --host <BIND_ADDRESS> --port 8100 \
  --rank 0 \
  --peers <NODE0_ADDRESS>:29500,<NODE1_ADDRESS>:29500,<NODE2_ADDRESS>:29500,<NODE3_ADDRESS>:29500 \
  --verbs <LOCAL_HCA>:<GID>
```

Or run directly with local weights downloaded from Hugging Face (`kindlingai/amazon-ergo-exlr8-k2-k3-k4` @ `b80b78b09a996972c7fe2a2900161cc4e1a27d84`) using the equivalent explicit flags:

```bash
huggingface-cli download kindlingai/amazon-ergo-exlr8-k2-k3-k4 \
  --revision b80b78b09a996972c7fe2a2900161cc4e1a27d84 \
  --local-dir ./amazon-ergo-exlr8-k2-k3-k4

tesserax --model ./amazon-ergo-exlr8-k2-k3-k4 serve \
  --host <BIND_ADDRESS> --port 8100 \
  --manifest k2 --weight-dtype mxfp8 --head-dtype mxfp8 \
  --dtype :operand=bf16 --dtype @activation=bf16 \
  --draft auto --kv-dtype fp8 --sum-wire fp8 \
  --max-model-len 65536 --slots 32 --moe ep --sums arx \
  --rank 0 \
  --peers <NODE0_ADDRESS>:29500,<NODE1_ADDRESS>:29500,<NODE2_ADDRESS>:29500,<NODE3_ADDRESS>:29500 \
  --verbs <LOCAL_HCA>:<GID>
```

## What you need

- Four NVIDIA DGX Sparks with a 200 GbE RoCE link.
- Tessera at commit `f70689a9548c8182112e49dd3a032c2f03015a3c` on each node.
- [EXLR8 Amazon Ergo weights](https://huggingface.co/kindlingai/amazon-ergo-exlr8-k2-k3-k4) at revision `b80b78b09a996972c7fe2a2900161cc4e1a27d84` on each node. The drafter is included in the same repository under `drafter/`.

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--rank` / `--peers` | Four nodes | Four-node tensor parallelism |
| `--manifest` | `k2` | EXLR8 K2 width profile (121.1 GB `need`, fits 128 GB Spark with 32× 64K slots) |
| `--weight-dtype` / `--head-dtype` | `mxfp8` | Blackwell MXFP8 dense projections and LM head |
| `--dtype` | `:operand=bf16`, `@activation=bf16` | BF16 compute operands and activations |
| `--draft` | `auto` | Auto-discover the co-located drafter |
| `--kv-dtype` | `fp8` | FP8 KV cache |
| `--sum-wire` | `fp8` | FP8 collective wire format over RoCE |
| `--slots` | `32` | 32 concurrent 64K slots |
| `--max-model-len` | `65536` | 64K context |
| `--moe` / `--sums` | `ep` / `arx` | Expert-parallel MoE with RoCE collectives |

## Other sizes

This recipe covers the four-node EP configuration. The optional TP mode is not benchmarked here.

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) — `origin/main` at `f70689a9548c8182112e49dd3a032c2f03015a3c`.
- Weights: [kindlingai/amazon-ergo-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/amazon-ergo-exlr8-k2-k3-k4) — revision `b80b78b09a996972c7fe2a2900161cc4e1a27d84`.

## License

Recipe files use the repository's MIT license. Model weights remain subject to their upstream license.
