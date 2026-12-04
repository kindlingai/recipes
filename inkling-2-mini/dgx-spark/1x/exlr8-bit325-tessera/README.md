# Inkling-2-Mini EXLR8 bit325 on 1× DGX Spark (Tessera · BF16 KV · DFlash2)

![Inkling-2-Mini bit325 on 1× DGX Spark: decode, prefill and concurrency](docs/card.png)

Native [Tessera](https://github.com/kindlingai/tessera) CUDA serving of **Inkling-2-Mini** in **EXLR8 `bit325`**
(3.25-bit routed experts, the default width of
[kindlingai/inkling-2-mini-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-k2-k3-k4)) on one
**DGX Spark (GB10, 128 GB)**: 8 slots of 131,072 tokens with BF16 KV, and the bundled 279 MB **DFlash2** drafter
(`dflash2-melded.safetensors`) with adaptive verify lengths. It trades the 1M context of the
[bit225 recipe](../exlr8-tessera/README.md) for bit325 weights with lower KL against BF16 (model card: 0.015 mean KL
for bit325; 0.037 for the standalone bit225 pack that recipe uses).

## Results

**87.5 tok/s code, 62.1 prose and 139.1 structured in one stream, 241.8 tok/s total at 8 streams, 1,711 tok/s cold
8K prefill and 0.27 s to the first token for a repeated 8K prompt.**

Measured 2026-12-04 on one DGX Spark (shared box, GPU clocks as the box set them) with Tessera `v0.5.6` built from
source (`3d177e76`), serving this folder's `recipe.toml` with local weights. Harness: gr8's
[`bench/bench.py`](https://github.com/kindlingai/gr8/tree/main/bench) (`ccce11ed`), default level without its gr8
smoke stage (`--stages info,decode,concurrency,prefill,correct`), one fresh boot. All speeds in tok/s.

| Decode, 1 stream, T=0 | tok/s (95% CI) |
|---|---:|
| code (up to 512 tokens) | 87.5 (78.9–97.7) |
| prose (up to 512 tokens) | 62.1 (59.5–64.8) |
| structured (up to 512 tokens) | 139.1 (130.3–148.5) |
| counting (up to 2,048 tokens) | 149.2 (147.0–151.4) |

| Streams at once | total | per stream | TTFT p50 |
|---:|---:|---:|---:|
| 1 | 72.5 | 71.6 | 0.18 s |
| 2 | 117.1 | 70.4 | 0.49 s |
| 4 | 138.5 | 42.0 | 0.62 s |
| 8 | 241.8 | 38.2 | 0.60 s |

| Prefill | cold tok/s | cold TTFT | repeat TTFT (tokens reused) |
|---:|---:|---:|---:|
| 8K | 1,711 | 4.77 s | 0.27 s (8,100 of 8,164) |
| 32K | 1,886 | 17.35 s | 0.25 s (32,665 of 32,729) |

Checks: count to 200 clean 3/3, prompt cache 443 of 444 tokens, no suspect characters. `bench.py` skips the 128K
prefill and the 128K needle: both need `max_context` of at least 132,072.

**Memory:** `tesserax size` needs 59.5 GB (weights 14.9 GB, KV 39.1 GB, scratch 4.6 GB, load copy 0.9 GB).
`MemAvailable` went from 119.5 GiB before boot to 64.7 GiB at ready and about 62 GiB at the lowest.

## Quickstart

1. Install Tessera `v0.5.6` or newer:

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Serve this folder. The first start downloads the pinned weights and the drafter, about 31 GB (29 GiB as measured
   on a DGX Spark): about 50 minutes at 10 MB/s, 5 minutes at 100 MB/s. Later starts load from the cache:

```bash
npx @kindlingai/recipe inkling-2-mini-exlr8-bit325-tessera-1x-spark && cd inkling-2-mini-exlr8-bit325-tessera-1x-spark
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

With weights already on disk, add `--model <dir>`. Without the recipe file, the same server is:

```bash
tesserax --model ./inkling-2-mini-exlr8-k2-k3-k4 serve --host 0.0.0.0 --port 8100 \
  --served-model-name inkling-2-mini --manifest bit325 --max-model-len 131072 --slots 8 --kv-dtype bf16 \
  --draft auto --spec-adaptive --reuse-prefix
```

3. Send one request. Inkling thinks before it answers, so leave room for both:

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "inkling-2-mini",
  "messages": [{"role": "user", "content": "Write a haiku about a small computer."}],
  "max_tokens": 1024
}'
```

## What you need

- One DGX Spark or another GB10 box (128 GB unified memory), with no other model running on it. `tesserax size`
  puts the recipe at 59.5 GB.
- About 32 GB of free disk for the weights.
- Tessera `v0.5.6` or newer, CUDA build.

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `bit325` | EXLR8 3.25-bit routed experts |
| `--max-model-len` / `--slots` | `131072` / `8` | 8 requests at once, each up to 131,072 tokens of prompt and reply |
| `--kv-dtype` | `bf16` | BF16 KV cache, set explicitly rather than left to the engine default |
| `--draft` | `auto` | The bundled DFlash2 drafter in the model folder |
| `--spec-adaptive` | on | Per round, the server picks how many draft tokens to verify for each slot |
| `--reuse-prefix` | on | A request that repeats a cached prompt prefix reuses it and prefills only the rest |

## Requests the drafter refuses

Speculation over several slots refuses some requests:

- a JSON output format (`response_format`, or the Responses API's `text.format`);
- non-default presence, frequency, repetition, thinking or sequence penalties, and an active `think_end_boost`;
- `min_tokens` above 0.

The server does not start with `--guided` or `--prefix-marks`. Forced `tool_choice` still works where the model has a
tool-call prefix. Command-line flags add to the recipe's and cannot remove `draft`, so for such workloads serve a copy
of `recipe.toml` without `draft` and `spec_adaptive`, with `--guided` for structured output.

## The drafter's gain

The same flags without `draft` and `spec_adaptive`, same build, harness and box, one boot (tok/s):

| Workload | this recipe | no drafter | gain |
|---|---:|---:|---:|
| decode code | 87.5 | 40.0 | +119 % |
| decode prose | 62.1 | 39.9 | +56 % |
| decode structured | 139.1 | 39.7 | +250 % |
| decode counting | 149.2 | 39.2 | +281 % |
| 1 / 2 / 4 / 8 streams, total | 72.5 / 117.1 / 138.5 / 241.8 | 39.8 / 60.0 / 84.8 / 129.5 | +82 / +95 / +63 / +87 % |
| cold prefill 8K / 32K | 1,711 / 1,886 | 1,738 / 1,876 | −2 / +1 % |

Without the drafter `MemAvailable` bottomed out at about 67 GiB, so the drafter costs about 5 GiB.

## Earlier paired runs

Inkling's `generation_config.json` samples at temperature 1; Tessera's chat endpoint uses T=0 when a request gives no
temperature. At T=1 the drafter gains less than at T=0. Paired runs of this recipe's settings with and without the
drafter on our own harness (ABBA legs, one GB10, 2026-12-04, Tessera built at `9374e54a` on `main` `2673b4b9`, which
`v0.5.6` contains; those legs also set `--tune` and `--max-connections 32` and did not set `reuse_prefix`, so these
numbers do not compare with Results):

| Workload, T=1 (tok/s) | no drafter | drafter | gain | est. tokens per step |
|---|---:|---:|---:|---:|
| 1 stream, 1K-token prompt | 37.97 | 48.83 | +28.6 % | 2.01 |
| 1 stream, `prose` chat set | 39.87 | 52.55 | +31.8 % | 2.06 |
| 1 stream, `agent` chat set | 40.94 | 88.73 | +116.7 % | 4.60 |
| 8 streams × 5,000-token prompts, total | 114.09 | 141.47 | +24.0 % | 2.92 |
| 8 streams, `agent` chat set, total | 106.85 | 174.43 | +63.2 % | 3.53 |

Batched greedy output varies from run to run, with or without the drafter: greedy text of 24 prompts × 32 tokens,
8 at a time, matched a first no-drafter run in 16/24 to 19/24 with the drafter and 17/24 in a second no-drafter run.

## Other sizes

- **1M context, bit225 weights:** [inkling-2-mini-exlr8-tessera-1x-spark](../exlr8-tessera/README.md)
- **gr8 engine:** [inkling-2-mini-exlr8-1x-spark](../exlr8-gr8/README.md)
- **Apple Silicon, one slot (measured on an M5 Max):**
  [inkling-2-mini-exlr8-bit325-tessera-1x-mac-studio](../../../mac-studio/1x/exlr8-bit325-tessera/README.md)

## Help

Ask on Discord (https://discord.gg/8EAvYPV2rE) or open an issue in the recipes repo
(https://github.com/kindlingai/recipes/issues) with `inkling-2-mini-exlr8-bit325-tessera-1x-spark` in the title.

## Engine pin

| | |
|---|---|
| engine | [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.5.6` ([`3d177e76`](https://github.com/kindlingai/tessera/commit/3d177e76ce673f0278d032acb9bc520db5583c98)) or newer |
| weights | [kindlingai/inkling-2-mini-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-k2-k3-k4/commit/a29a38d931bb06eacd10059f372932fb3a749019) (`a29a38d9`), manifest `bit325` |

## License

MIT, see [LICENSE](../../../../LICENSE). The model has its own licence: see the model page.
