# Mistral 5 Flash 422B EXLR8 on 2× DGX Spark TP=2 (Tessera v0.8.10)

![Recipe Card](docs/card.png)

Native two-node tensor-parallel (`TP=2`, `moe = "tp"`, `sums = "arx"`, `sum_wire = "fp8"` over 200G ConnectX-7 RoCEv2) CUDA inference for **Mistral 5 Flash (422B-A24B hybrid-attention MoE)** via the **EXLR8** quantized release (`kindlingai/mistral-5-flash-422b-exlr8`, default `k2` manifest), `INT4_G32` LM head, built-in **MTP-3** speculative decoding, **`1.5M` (`1,572,864`) pooled FP8 KV per rank** across `16` concurrent slots up to `1M` context, direct reads, prefix reuse, guided JSON decoding, and native **Tekken v15** reasoning and tool calling on **2× NVIDIA DGX Spark (GB10, 128 GB unified each, `sm_121a`)** with official **Tessera `v0.8.10`**.

## Results

Measured 2026-12-19 on 2× NVIDIA DGX Spark (GB10, 128 GB unified each, `sm_121a`, dual-rail 200G ConnectX-7 RoCEv2 ARX FP8 wire) with official released **`tesserax v0.8.10`** (`94e64725d`) across all 5 EXLR8 manifests. Every arm passed `7/7` Tekken v15 checks and `8/8` greedy quality A/B against a live 4× DGX Spark TP=4 MXFP4 reference with `0` OOMs.

| Manifest / Config | Pooled FP8 KV | Sized Weights/Rank | C=1 Code | C=1 Prose | C=4 Agg (`per-stream`) | C=8 Agg | 8K / 32K Cold Prefill | Quality vs 4× MXFP4 | Live Min Free/Rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`k2` + MTP-3 (default)** | **`1.5M`** | `64.15 GiB` | `36.93 tok/s` | `40.81 tok/s` | `85.66` (`23.17`) | `123.90 tok/s` | `1,308 / 1,335 tok/s` | `8/8` (`7/8` exact) | **`24.59 GiB`** |
| `k2` + MTP-2 | `1.5M` | `64.15 GiB` | `35.33 tok/s` | `40.05 tok/s` | `84.26` (`23.27`) | `122.72 tok/s` | `1,293 / 1,325 tok/s` | `8/8` (`7/8` exact) | `25.05 GiB` |
| `k1p5` + MTP-2 | `2.0M` | `52.33 GiB` | **`40.48 tok/s`** | **`42.71 tok/s`** | **`89.52`** (`24.63`) | **`134.80 tok/s`** | **`1,323 / 1,356 tok/s`** | `8/8` (`7/8` exact) | **`32.82 GiB`** |
| `bit225` + MTP-2 | `1.5M` | `70.05 GiB` | `37.56 tok/s` | `39.03 tok/s` | `78.48` (`22.36`) | `120.29 tok/s` | `1,271 / 1,308 tok/s` | `8/8` (`7/8` exact) | `18.99 GiB` |
| **`bit250` + MTP-3** | `1.0M` | `75.96 GiB` | `39.97 tok/s` | `38.93 tok/s` | `77.88` (`21.28`) | `113.08 tok/s` | `1,239 / 1,262 tok/s` | `8/8` (`7/8` exact) | `17.93 GiB` |
| `bit250` + MTP-2 | `1.0M` | `75.96 GiB` | `39.61 tok/s` | `39.05 tok/s` | `77.81` (`20.83`) | `111.59 tok/s` | `1,241 / 1,260 tok/s` | `8/8` (`7/8` exact) | `18.18 GiB` |
| `bit275` + MTP-2 | `1.0M` | `81.87 GiB` | `37.32 tok/s` | `38.28 tok/s` | `73.31` (`20.21`) | `109.00 tok/s` | `1,226 / 1,236 tok/s` | `8/8` (`6/8` exact) | `12.21 GiB` |

## Quickstart

1. Install official **Tessera `v0.8.10`** on both Sparks:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | TESSERA_VERSION=0.8.10 sh
export PATH="$HOME/.local/bin:$PATH"
git clone https://github.com/kindlingai/recipes
cd recipes/mistral-5-flash/dgx-spark/2x/exlr8-tessera
```

2. Launch rank 1 on node 2 and rank 0 on node 1 over 200G RoCEv2 (replace peer IPs and `:GID` selectors to match your RoCE subnet):

```bash
# Node 2 (rank 1)
tesserax --recipe . serve --rank 1 --peers <NODE1_RDMA_IP>:7340,<NODE2_RDMA_IP>:7340 --verbs rocep1s0f0,roceP2p1s0f0

# Node 1 (rank 0 — serves OpenAI API on :8100)
tesserax --recipe . serve --host 0.0.0.0 --port 8100 --served-model-name mistral-5-flash \
  --rank 0 --peers <NODE1_RDMA_IP>:7340,<NODE2_RDMA_IP>:7340 --verbs rocep1s0f0,roceP2p1s0f0
```

3. Verify the endpoint on node 1:

```bash
curl -s http://127.0.0.1:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "mistral-5-flash",
  "messages": [{"role": "user", "content": "Write a concise Python binary search."}],
  "max_tokens": 512
}'
```

To switch manifests on the fly without editing `recipe.toml`, pass `--manifest bit250 --kv-cache-tokens 1048576` (higher bit-width) or `--manifest k1p5 --kv-cache-tokens 2097152` (maximum throughput and 2M KV headroom).

## What you need

- **2× NVIDIA DGX Spark (GB10, 128 GB unified each)** (`sm_121a`) connected over **200G ConnectX-7 RoCEv2**
- **~135 GB** free NVMe per node for the default `k2` manifest (`~109 GB` for `k1p5`, `~158 GB` for `bit250`)
- **Tessera** (`kindlingai/tessera` `>=0.8.10`, pinned `TESSERA_VERSION=0.8.10`)

## Settings

| Flag / Setting | Value | Purpose |
|---|---|---|
| `[weights].hf` / `manifest` | `kindlingai/mistral-5-flash-422b-exlr8@27301235` / `k2` | 2.00 bpw EXLR8 Flash 422B release (`8/8` quality vs 4× MXFP4) |
| `--moe` / `--sums` / `--sum-wire` | `tp` / `arx` / `fp8` | Tensor-parallel MoE with 2-lane ARX FP8 all-reduce over 200G RoCEv2 |
| `--weight-dtype` / `--head-dtype` | `mxfp8` / `int4_g32` | MXFP8 dense/residuals + low-bandwidth INT4 G32 LM head (`fast_mm_int4` tuned) |
| `--kv-dtype` | `fp8` | Pooled FP8 KV (`1.5M` tokens per rank = `12.71 GiB`) |
| `--max-model-len` / `--kv-cache-tokens` | `1048576` / `1572864` | `1M` per-chat context, `1.5M` pooled FP8 KV per rank (`24.59 GiB` min free) |
| `--slots` / `--mtp` / `--reads` | `16` / `3` / `direct` | `16` concurrent slots, built-in MTP-3 (beats MTP-2 across all metrics), direct reads |
| `--no-host-embed` / `--reuse-prefix` / `--guided` | `true` / `true` / `true` | Device-resident embeddings, `97.1%` prefix reuse, strict JSON decoding |
| `--sampling-defaults` | `model` | Model defaults (`temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005`) |

## Other sizes

- Running on 4× DGX Spark with full MXFP4 experts and lossless BF16 KV? See [4× DGX Spark TP=4 (MXFP8 Tessera)](../../4x/mxfp8-tessera/kindling.json).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) official released **`v0.8.10`** (`94e64725d`, `TESSERA_VERSION=0.8.10`, `tesserax >= 0.8.10`)
- Weights: [kindlingai/mistral-5-flash-422b-exlr8](https://huggingface.co/kindlingai/mistral-5-flash-422b-exlr8) (`27301235d8bedbdb7d6519d2c9831ba389eeb4e0`, default `manifest = "k2"`)

## License

Recipe files are Apache-2.0. Model weights follow the upstream license on Hugging Face.
