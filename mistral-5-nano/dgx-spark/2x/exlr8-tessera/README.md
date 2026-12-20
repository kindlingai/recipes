# Mistral 5 Nano EXLR8 on 2× DGX Spark TP=2 (Tessera v0.8.10)

![Recipe Card](docs/card.png)

Native two-node tensor-parallel (`TP=2`, `moe = "tp"`, `sums = "arx"`, `sum_wire = "fp8"` over 200G ConnectX-7 RoCEv2) CUDA inference for **Mistral 5 Nano (95B-A7B hybrid-attention MoE)** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) paired with the **EXLR8 dense overlay** (`kindlingai/mistral-5-nano-95b-dense-exlr8`), `INT4_G32` LM head, built-in **MTP-2** speculative decoding, **`8M` (`8,388,608`) pooled FP8 KV per rank** across `16` concurrent slots up to `1M` context, direct reads, prefix reuse, guided JSON decoding, and native **Tekken v15** reasoning and tool calling on **2× NVIDIA DGX Spark (GB10, 128 GB unified each, `sm_121a`)** with official promoted stable **Tessera `v0.8.10`**.

## Results

Measured 2026-12-18 on 2× NVIDIA DGX Spark (GB10, 128 GB unified each, `sm_121a`, 200G ConnectX-7 RoCEv2 ARX FP8 wire) with official released **`tesserax v0.8.10`** (`94e64725d`, SHA256-verified).

| Metric | Prior v1 (`v0.8.7` MXFP8 · BF16 KV) | **v2 (`v0.8.10` EXLR8 · FP8 KV · MTP-2)** | Delta |
|---|---:|---:|---:|
| **Decode — Code (`C=1`)** | `59.27 tok/s` | **`128.74 tok/s`** (`119.57–145.36`, `tau = 2.33`) | **`+117.2% (2.17×)`** |
| **Decode — Prose (`C=1`)** | — | **`126.53 tok/s`** (`124.61–128.92`, `tau = 2.15`) | — |
| **Concurrency — `C=4` aggregate** | `162.44 tok/s` (`42.99/req`) | **`231.30 tok/s`** (`69.84/req`, wall `4.43 s`) | **`+42.4%`** |
| **Warm ~8K Prefill (`7,741` tok)** | `2,411.4 tok/s` | **`2,958.0 tok/s`** (`2,952.4 / 2,963.5`; `2,255.0` 3-run mean incl. `849.0` cold compile) | **`+22.7%`** |
| **Tekken v15 Gate (7 checks)** | `7/7 PASS` (`97.34%` cache) | **`7/7 PASS`** (`2,341 / 2,405 = 97.34%` prefix cache) | Parity |
| **GOLD KL Gate (20 prompts, 5,958 pos)** | Reference (`0.0000`) | **`TARGET_PASS`** (`mean KL = 0.00667`, `4K KL = 0.00119`, `97.70%` top-1, `ΔNLL = 0.00323`) | Near-lossless |
| **Kernel Spills (`check-kernels sm_121a`)** | — | **`195/195 PASS`** (`0` failed, `0` spills) | Clean |
| **Sized Footprint / Live Min `MemAvailable`** | `100.12 GiB` / `11.46 GiB` | **`78.34 GiB/rank`** (`+39.40 GiB` sizing) / **`22.98 GiB`** (`22 GiB` rank 1, `0` OOM, `56.0°C`) | **`+11.52 GiB`** free |

## Quickstart

1. Install official **Tessera `v0.8.10`** on both Sparks:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | TESSERA_VERSION=0.8.10 sh
export PATH="$HOME/.local/bin:$PATH"
git clone https://github.com/kindlingai/recipes
cd recipes/mistral-5-nano/dgx-spark/2x/exlr8-tessera
```

2. Launch rank 1 on node 2 and rank 0 on node 1 over 200G RoCEv2 (replace peer IPs and `:GID` selectors to match your RoCE subnet):

```bash
# Node 2 (rank 1)
tesserax --recipe . serve --rank 1 --peers <NODE1_RDMA_IP>:7340,<NODE2_RDMA_IP>:7340 --verbs rocep1s0f0,roceP2p1s0f0

# Node 1 (rank 0 — serves OpenAI API on :8100)
tesserax --recipe . serve --host 0.0.0.0 --port 8100 --served-model-name mistral-5-nano \
  --rank 0 --peers <NODE1_RDMA_IP>:7340,<NODE2_RDMA_IP>:7340 --verbs rocep1s0f0,roceP2p1s0f0
```

3. Verify the endpoint on node 1:

```bash
curl -s http://127.0.0.1:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "mistral-5-nano",
  "messages": [{"role": "user", "content": "Write a concise Python binary search."}],
  "max_tokens": 512
}'
```

## What you need

- **2× NVIDIA DGX Spark (GB10, 128 GB unified each)** (`sm_121a`) connected over **200G ConnectX-7 RoCEv2**
- **~65 GB** free NVMe per node (`63.33 GB` base weights + `1.49 GB` EXLR8 dense overlay)
- **Tessera** (`kindlingai/tessera` `>=0.8.10`, pinned `TESSERA_VERSION=0.8.10`)

## Settings

| Flag / Setting | Value | Purpose |
|---|---|---|
| `[weights.extra].dense_overlay` | `kindlingai/mistral-5-nano-95b-dense-exlr8@dc27400b` | Compressed EXLR8 dense layers (nearly lossless: `0.00667` mean KL) |
| `--moe` / `--sums` / `--sum-wire` | `tp` / `arx` / `fp8` | Tensor-parallel MoE with 2-lane ARX FP8 all-reduce over 200G RoCEv2 |
| `--weight-dtype` / `--head-dtype` | `mxfp8` / `int4_g32` | MXFP8 residuals + low-bandwidth INT4 G32 LM head (`fast_mm_int4` tuned) |
| `--kv-dtype` | `fp8` | Pooled FP8 KV (`5,760 B/tok` linear slope per rank with MTP-2) |
| `--max-model-len` / `--kv-cache-tokens` | `1048576` / `8388608` | `1M` per-chat context, `8M` pooled FP8 KV per rank (`22.98 GiB` min free) |
| `--slots` / `--mtp` / `--reads` | `16` / `2` / `direct` | `16` concurrent slots, built-in MTP-2 (`128.74` Code / `126.53` Prose C=1), direct reads |
| `--no-host-embed` / `--reuse-prefix` / `--guided` | `true` / `true` / `true` | Device-resident embeddings, `97.34%` prefix reuse, strict JSON decoding |
| `--sampling-defaults` | `model` | Model defaults (`temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005`) |
| `zskip_max_layers` / `zskip_ks(1..3)` / `down_mix_max_rows` / `dmix_min_rows` | `64` / `16` / `64` / `128` | Covers all 28 target + MTP MoE layers with tuned decode split-K (`+5.5%` Code / `+9.9%` Prose C=1, `+14.6%` C=8 in controlled A/B; `22.4–22.5 GiB` min free) |

## Other sizes

- Running on a single Spark? See [1× DGX Spark (EXLR8 Tessera)](../../1x/exlr8-tessera/README.md).
- Prefer lossless BF16 KV without the EXLR8 overlay? See [2× DGX Spark TP=2 (MXFP8 Tessera)](../mxfp8-tessera/kindling.json) or [1× DGX Spark (MXFP8 Tessera)](../../1x/mxfp8-tessera/kindling.json).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) official released **`v0.8.10`** (`94e64725d`, `TESSERA_VERSION=0.8.10`, `tesserax >= 0.8.10`)
- Base weights: [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`734979ee6f2e51b194a223139ce58b00f7a6dde2`)
- Dense overlay: [kindlingai/mistral-5-nano-95b-dense-exlr8](https://huggingface.co/kindlingai/mistral-5-nano-95b-dense-exlr8) (`dc27400bdb22c24484fe6bb0a39b113f4e76c88b`)

## License

Recipe files are Apache-2.0. Model weights follow the upstream license on Hugging Face.
