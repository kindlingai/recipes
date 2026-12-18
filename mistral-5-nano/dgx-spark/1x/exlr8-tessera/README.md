# Mistral 5 Nano EXLR8 on 1× DGX Spark (Tessera v0.8.10)

![Recipe Card](docs/card.png)

Native single-node CUDA inference for **Mistral 5 Nano (95B-A7B hybrid-attention MoE)** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) paired with the **EXLR8 dense overlay** (`kindlingai/mistral-5-nano-95b-dense-exlr8`), `INT4_G32` LM head, built-in **MTP-3** speculative decoding, **`4M` (`4,194,304`) pooled FP8 KV** across `16` concurrent slots up to `1M` context, prefix reuse, guided JSON decoding, and native **Tekken v15** reasoning and tool calling on **1× NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121a`)** with official promoted stable **Tessera `v0.8.10`**.

## Results

Measured 2026-12-18 on 1× NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121a`) with official released **`tesserax v0.8.10`** (`94e64725d`, SHA256-verified).

| Metric | Prior v1 (`v0.8.7` MXFP8 · BF16 KV) | **v2 (`v0.8.10` EXLR8 · FP8 KV · MTP-3)** | Delta |
|---|---:|---:|---:|
| **Decode — Code (`C=1`)** | `39.75 tok/s` | **`75.29 tok/s`** (`70.4–81.0`, `tau = 2.49`) | **`+89.4%`** |
| **Decode — Prose (`C=1`)** | — | **`68.08 tok/s`** (`66.51–69.02`, `tau = 2.14`) | — |
| **Concurrency — `C=4` aggregate** | `99.48 tok/s` (`25.97/req`) | **`161.88 tok/s`** (`45.45/req`, wall `6.33 s`) | **`+62.7%`** |
| **Warm ~8K Prefill (`7,745` tok)** | `1,971.9 tok/s` | **`2,224.8 tok/s`** (`2,312.8 / 2,136.7`; `1,759.6` 3-run mean incl. `829.3` cold compile) | **`+12.8%`** |
| **Tekken v15 Gate (7 checks)** | `7/7 PASS` (`97.34%` cache) | **`7/7 PASS`** (`2,341 / 2,405 = 97.34%` prefix cache) | Parity |
| **GOLD KL Gate (20 prompts, 5,958 pos)** | Reference (`0.0000`) | **`TARGET_PASS`** (`mean KL = 0.00663`, `4K KL = 0.00142`, `97.82%` top-1, `ΔNLL = 0.00457`) | Near-lossless |
| **Kernel Spills (`check-kernels sm_121a`)** | — | **`195/195 PASS`** (`0` failed, `0` spills) | Clean |
| **Sized Footprint / Live Min `MemAvailable`** | `104.08 GiB` / `9.45 GiB` | **`80.09 GiB`** (`+37.22 GiB` sizing) / **`12.45 GiB`** live (`0` OOM, `65.0°C`, `0` throttle) | `+3.00 GiB` free |

## Quickstart

1. Install official **Tessera `v0.8.10`**:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | TESSERA_VERSION=0.8.10 sh
export PATH="$HOME/.local/bin:$PATH"
git clone https://github.com/kindlingai/recipes
cd recipes/mistral-5-nano/dgx-spark/1x/exlr8-tessera
```

2. Serve directly from the recipe directory (downloads the pinned base weights and `1.49 GB` EXLR8 dense overlay automatically):

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100 --served-model-name mistral-5-nano
```

3. Verify the endpoint:

```bash
curl -s http://127.0.0.1:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "mistral-5-nano",
  "messages": [{"role": "user", "content": "Write a concise Python binary search."}],
  "max_tokens": 512
}'
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified)** (`sm_121a`)
- **~65 GB** free NVMe (`63.33 GB` base weights + `1.49 GB` EXLR8 dense overlay)
- **Tessera** (`kindlingai/tessera` `>=0.8.10`, pinned `TESSERA_VERSION=0.8.10`)

## Settings

| Flag / Setting | Value | Purpose |
|---|---|---|
| `[weights.extra].dense_overlay` | `kindlingai/mistral-5-nano-95b-dense-exlr8@dc27400b` | Compressed EXLR8 dense layers (nearly lossless: `0.00663` mean KL) |
| `--weight-dtype` | `mxfp8` | MXFP8 residual weights over native MXFP4 MoE experts |
| `--head-dtype` | `int4_g32` | Low-bandwidth INT4 G32 LM head (`fast_mm_int4` tuned for `sm_121`) |
| `--kv-dtype` | `fp8` | Pooled FP8 KV (`5,760 B/tok` linear slope with MTP-3) |
| `--max-model-len` | `1048576` | Full native `1M` per-request context |
| `--kv-cache-tokens` | `4194304` | `4M` pooled FP8 KV (`12.45 GiB` min live `MemAvailable`, `0` OOM) |
| `--slots` | `16` | `16` concurrent continuous-batched slots |
| `--mtp` | `3` | Built-in multi-token prediction (`spec:depth_probe=0`, `spec:batch_depth=2`) |
| `--no-host-embed` | `true` | Keeps embedding table resident on device |
| `--reuse-prefix` | `true` | Prefix cache reuse (`97.34%` hit rate on Tekken gate) |
| `--guided` | `true` | Strict JSON schema / grammar-constrained decoding |
| `--sampling-defaults` | `model` | Model defaults (`temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005`) |

## Other sizes

- Need higher throughput and `8M` pooled FP8 KV? See [2× DGX Spark TP=2 (EXLR8 Tessera)](../../2x/exlr8-tessera/README.md).
- Prefer lossless BF16 KV without the EXLR8 overlay? See [1× DGX Spark (MXFP8 Tessera)](../mxfp8-tessera/kindling.json) or [2× DGX Spark TP=2 (MXFP8 Tessera)](../../2x/mxfp8-tessera/kindling.json).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) official released **`v0.8.10`** (`94e64725d`, `TESSERA_VERSION=0.8.10`, `tesserax >= 0.8.10`)
- Base weights: [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`734979ee6f2e51b194a223139ce58b00f7a6dde2`)
- Dense overlay: [kindlingai/mistral-5-nano-95b-dense-exlr8](https://huggingface.co/kindlingai/mistral-5-nano-95b-dense-exlr8) (`dc27400bdb22c24484fe6bb0a39b113f4e76c88b`)

## License

Recipe files are Apache-2.0. Model weights follow the upstream license on Hugging Face.
