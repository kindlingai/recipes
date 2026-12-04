# Inkling-2-Mini EXLR8 bit325 on 1× Mac Studio (Apple Silicon) (Tessera Metal · DFlash2)

![Inkling-2-Mini bit325 on Apple Silicon, measured on an M5 Max: decode and prefill](docs/card.png)

Native [Tessera](https://github.com/kindlingai/tessera) Metal serving of **Inkling-2-Mini** in **EXLR8 `bit325`**
(3.25-bit routed experts from
[kindlingai/inkling-2-mini-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-k2-k3-k4)) on an
**Apple Silicon Mac with 64 GB or more**, measured on a MacBook Pro with M5 Max and 128 GB: one slot of 131,072 tokens
and the bundled 279 MB **DFlash2** drafter with an adaptive draft length. With one slot the drafter accepts requests
that it refuses over several slots (non-default penalties, `min_tokens`), and `--guided` may be added for JSON output.

## Results

**131.7 tok/s code, 93.3 prose and 167.8 structured in one stream, and 967 tok/s cold 8K prefill, at a 28.0 GiB peak
footprint.**

Measured 2026-12-04 on a MacBook Pro (Apple M5 Max, 128 GB) with Tessera `v0.5.6` built from source (`3d177e76`),
serving this recipe with local weights. The measured `recipe.toml` also set `reuse_prefix = true`, which the one-slot
drafter path ignores (see below); the file here drops that line, and its serving settings are otherwise
the same. Harness: gr8's
[`bench/bench.py`](https://github.com/kindlingai/gr8/tree/main/bench) (`ccce11ed`), default level without its gr8
smoke stage (`--stages info,decode,concurrency,prefill,correct --streams 1`), one fresh boot. All speeds in tok/s.

| Decode, 1 stream, T=0 | tok/s (95% CI) |
|---|---:|
| code (up to 512 tokens) | 131.7 (122.8–143.4) |
| prose (up to 512 tokens) | 93.3 (90.2–96.2) |
| structured (up to 512 tokens) | 167.8 (153.9–183.0) |
| counting (up to 2,048 tokens) | 190.2 (188.1–192.2) |

| Streams at once | total | per stream | TTFT p50 |
|---:|---:|---:|---:|
| 1 | 101.8 | 100.4 | 0.19 s |

| Prefill | cold tok/s | cold TTFT |
|---:|---:|---:|
| 8K | 967 | 8.43 s |
| 32K | 856 | 38.21 s |

Checks: count to 200 clean 3/3, no suspect characters. One slot serves one request at a time, so there is no 2, 4 or
8 stream row. `bench.py` skips the 128K prefill and the 128K needle: both need `max_context` of at least 132,072.
Its prompt cache check reports 0 of 438 tokens cached, and a repeated prompt takes as long as a cold one (8.21 s and 37.40 s): in Tessera
`v0.5.6` the one-slot drafter path does not reuse prompt prefixes, so every turn of a chat prefills in full. That
check is the one line `bench.py` marks FAIL.

**Memory:** `tesserax size` needs 30.2 GB (30,155,697,664 bytes: weights 14.9 GB, KV 9.8 GB, scratch 4.6 GB, load
copy 0.9 GB). The server's physical footprint (`vmmap`) was 27.6 GiB at ready and 28.0 GiB at most.

## Quickstart

1. Install Tessera `v0.5.6` or newer:

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Serve this folder. The first start downloads the pinned weights and the drafter, about 31 GB (29 GiB, measured on
   a DGX Spark): about 50 minutes at 10 MB/s, 5 minutes at 100 MB/s. Later starts load from the cache:

```bash
npx @kindlingai/recipe inkling-2-mini-exlr8-bit325-tessera-1x-mac-studio
cd inkling-2-mini-exlr8-bit325-tessera-1x-mac-studio
tesserax --recipe . serve --host 127.0.0.1 --port 8100
```

With weights already on disk, add `--model <dir>`. Without the recipe file, the same server is:

```bash
tesserax --model ./inkling-2-mini-exlr8-k2-k3-k4 serve --host 127.0.0.1 --port 8100 \
  --served-model-name inkling-2-mini --manifest bit325 --max-model-len 131072 --slots 1 \
  --draft auto --spec-adaptive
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

- An Apple Silicon Mac with 64 GB or more of unified memory. `tesserax size` puts the recipe at 30.2 GB. Measured
  only on a MacBook Pro with M5 Max and 128 GB: the speeds above are that machine's.
- About 32 GB of free disk for the weights.
- Tessera `v0.5.6` or newer for macOS.

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `bit325` | EXLR8 3.25-bit routed experts |
| `--max-model-len` / `--slots` | `131072` / `1` | One request at a time, up to 131,072 tokens of prompt and reply |
| `--draft` | `auto` | The bundled DFlash2 drafter in the model folder |
| `--spec-adaptive` | on | Each round, the draft length follows recent acceptance and the cost of a step |

## Request limits

- JSON output (`response_format`, or the Responses API's `text.format`) needs `--guided`, which this recipe does not
  set. The Tessera source allows `--guided` with the drafter and one slot: `tesserax --recipe . serve --host 127.0.0.1 --port 8100 --guided`. That
  combination is not measured here.
- `--prefix-marks` does not start with the drafter at any slot count.
- With more than one slot the drafter also refuses non-default penalties, an active `think_end_boost` and
  `min_tokens` above 0, and the server does not start with `--guided`: see the
  [DGX Spark recipe](../../../dgx-spark/1x/exlr8-bit325-tessera/README.md).

## Earlier paired runs

Runs of this recipe's settings with and without `--draft auto --spec-adaptive` on the same Mac (2026-12-04, Tessera
built at `9f8ab7ac`, whose code is `main` `d0441dbe`, which `v0.5.6` contains; our own harness with replies of up to
256 tokens, so these numbers do not compare with Results). Inkling's `generation_config.json` samples at temperature 1; Tessera's chat endpoint uses T=0 when a
request gives no temperature.

| Workload (tok/s) | no drafter | drafter | gain | est. tokens per step |
|---|---:|---:|---:|---:|
| corpus 1K, greedy | 60.7 | 135.1 | +122 % | 4.13 |
| corpus 8K, greedy | 56.3 | 119.4 | +112 % | 3.94 |
| corpus 1K, T=1 | 58.7 | 71.7 | +22 % | 1.89 |
| `prose` chat set, greedy | 64.3 | 100.4 | +56 % | 2.57 |
| `prose` chat set, T=1 | 62.3 | 79.9 | +28 % | 2.19 |
| `agent` chat set, T=1 | 63.2 | 118.6 | +88 % | 4.21 |
| `codechat` chat set, T=1 | 62.3 | 112.1 | +80 % | 3.45 |

Median time to the first token was close with and without the drafter: 0.95 / 7.52 / 34.44 s against 0.91 / 7.36 /
34.07 s at 1K / 8K / 32K. Greedy output can differ from decoding without the drafter.

## Other sizes

- **DGX Spark, 8 slots with BF16 KV and prefix reuse:**
  [inkling-2-mini-exlr8-bit325-tessera-1x-spark](../../../dgx-spark/1x/exlr8-bit325-tessera/README.md)
- **Mac mini M4, bit225, 4 slots sharing a 256K pool:**
  [inkling-2-mini-exlr8-tessera-1x-mac-mini-m4](../../../mac-mini-m4/1x/exlr8-tessera/README.md)
- **Mac mini M4 Pro, bit225, 4 slots at 32K:**
  [inkling-2-mini-exlr8-tessera-1x-mac-mini-m4-pro](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md)

## Help

Ask on Discord (https://discord.gg/8EAvYPV2rE) or open an issue in the recipes repo
(https://github.com/kindlingai/recipes/issues) with `inkling-2-mini-exlr8-bit325-tessera-1x-mac-studio` in the title.

## Engine pin

| | |
|---|---|
| engine | [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.5.6` ([`3d177e76`](https://github.com/kindlingai/tessera/commit/3d177e76ce673f0278d032acb9bc520db5583c98)) or newer |
| weights | [kindlingai/inkling-2-mini-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-k2-k3-k4/commit/a29a38d931bb06eacd10059f372932fb3a749019) (`a29a38d9`), manifest `bit325` |

## License

MIT, see [LICENSE](../../../../LICENSE). The model has its own licence: see the model page.
