# Mistral 5 Flash (MTP-2 + FP8 KV) on 4× DGX Spark TP=4 (Tessera v0.8.10)

![Recipe Card](docs/card.png)

Native four-node tensor-parallel (`TP=4`, `moe = "tp"`, `sums = "arx"`, `sum_wire = "fp8"` over 200G ConnectX-7 RoCEv2) CUDA inference for **Mistral 5 Flash (422B-A24B hybrid-attention MoE)** (`mistralai/NemoChonk-Flash-422B-A24B-Preview`) with `INT4_G32` LM head, built-in **MTP-2** speculative decoding, **`2M` (`2,097,152`) pooled FP8 KV** across `16` concurrent slots up to `1M` context, direct reads, `sm_121a` `zskip_max_layers = 24` MoE tuning, prefix reuse, guided JSON decoding, and native **Tekken v15** reasoning and tool calling on **4× NVIDIA DGX Spark (GB10, 128 GB unified each, `sm_121a`)** with official released **Tessera `v0.8.10`**.

## Results

Measured 2026-12-18 on 4× NVIDIA DGX Spark (GB10, 128 GB unified each, `sm_121a`, dual-rail 200G ConnectX-7 RoCEv2 ARX FP8 wire) with official released **`tesserax v0.8.10`** (`94e64725d`, SHA256-verified).

| Metric | Prior v1 (`v0.8.7` BF16 KV · no MTP) | **Tuned (`v0.8.10` FP8 KV · MTP-2 · `zskip=24`)** | Delta |
|---|---:|---:|---:|
| **Decode — Code (`C=1`)** | `30.27 tok/s` | **`59.50 tok/s`** (`56.28–63.08`, mean `59.62`) | **`+96.6% (1.97×)`** |
| **Decode — Prose (`C=1`)** | — | **`56.63 tok/s`** (`56.49–61.29`, mean `58.14`) | — |
| **Concurrency — `C=4` aggregate** | `78.73 tok/s` (`21.07/req`) | **`103.90 tok/s`** (`28.61/req`, wall `9.86 s`) | **`+32.0%`** |
| **Concurrency — `C=8` aggregate** | — | **`141.61 tok/s`** (`20.07/req`, wall `14.46 s`) | — |
| **Cold ~8K Prefill (`7,944` tok)** | `1,470.9 tok/s` (`7,741` tok) | **`1,600.2 tok/s`** (`4.96 s` TTFT) | **`+8.8%`** |
| **Cold ~32K Prefill (`31,974` tok)** | — | **`1,679.3 tok/s`** (`19.04 s` TTFT) | — |
| **Tekken v15 Gate (7 checks)** | `7/7 PASS` (`97.34%` cache) | **`7/7 PASS`** (`2,141 / 2,205 = 97.1%` prefix cache) | Parity |
| **Accuracy Suite (8 prompts)** | — | **`8/8 PASS (100%)`** | Clean |
| **Sized Footprint (`tesserax size`)** | `99.51 GiB/rank` | **`85.21 GiB/rank`** (`91,493,384,864 B`) | **`-14.30 GiB/rank`** |
| **Observed Min Live `MemAvailable`** | `10.79 GiB` | **`9.7–10.2 GiB/rank`** (post-step-1 `zskip=24`, `0` OOM) | Safe |

## Quickstart

### 1. Install Tessera (`>=0.8.10`) on all four Sparks

```bash
curl -LsSf https://tessera.kindlingai.dev/install | TESSERA_VERSION=0.8.10 sh
export PATH="$HOME/.local/bin:$PATH"
```

### 2. Clone the recipe & start rank 0 + ranks 1–3

```bash
git clone https://github.com/kindlingai/recipes
cd recipes/mistral-5-flash/dgx-spark/4x/mxfp8-mtp-tessera
```

Start rank 0 first (binds the rendezvous TCP port and serves the OpenAI API on `:8100`):

```bash
tesserax --recipe . serve \
  --rank 0 \
  --peers <NODE1_IP>:29581,<NODE2_IP>:29581,<NODE3_IP>:29581,<NODE4_IP>:29581 \
  --verbs rocep1s0f0,roceP2p1s0f0 \
  --host 0.0.0.0 --port 8100 --served-model-name mistral-5-flash
```

Then start ranks 1, 2, and 3 on the worker Sparks (`--rank 1`, `--rank 2`, `--rank 3` with the same `--peers` and `--verbs`):

```bash
tesserax --recipe . serve \
  --rank 1 \
  --peers <NODE1_IP>:29581,<NODE2_IP>:29581,<NODE3_IP>:29581,<NODE4_IP>:29581 \
  --verbs rocep1s0f0,roceP2p1s0f0
```

> Wait for `curl -sf http://127.0.0.1:8100/health` to return HTTP `200` on rank 0 (`/v1/models` can answer before load/compile finishes). The first request triggers one-time step-1 `zskip=24` MoE repacking (~1.5 s).

### 3. Test the endpoint

```bash
curl -s http://127.0.0.1:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "mistral-5-flash",
  "messages": [{"role": "user", "content": "Write a concise Python LRU cache."}],
  "max_tokens": 256
}'
```

## What you need

- **4× NVIDIA DGX Spark (GB10, 128 GB unified RAM each, `sm_121a`)** connected via 200GbE ConnectX-7 RoCEv2 (`memlock unlimited`)
- **~250 GiB** free local NVMe per node (`241 GiB` base checkpoint, `reads = "direct"`)
- **Tessera** (`kindlingai/tessera` `>=0.8.10`, pinned `TESSERA_VERSION=0.8.10`)

## Settings

| Flag / Setting | Value | Purpose |
|---|---|---|
| `--moe` / `--sums` / `--sum-wire` | `tp` / `arx` / `fp8` | Tensor-parallel MoE with 2-lane ARX FP8 all-reduce over 200G RoCEv2 (`ep`/`ep+16` regressed C=1/C=4/C=8) |
| `--weight-dtype` / `--head-dtype` | `mxfp8` / `int4_g32` | MXFP8 dense weights + low-bandwidth INT4 G32 LM head (`fast_mm_int4` tuned) |
| `--kv-dtype` / `--kv-cache-tokens` | `fp8` / `2097152` | `2M` pooled FP8 KV (2× 1M context) across `16` slots (`16.51 GiB/rank`), leaving headroom for `zskip=24` |
| `--mtp` / `spec:batch_depth` | `2` / `2` | Built-in MTP-2 speculative decoding (`59.50` Code / `56.63` Prose C=1; `103.9` C=4; `141.6` C=8) |
| `cuda_ds41_pmx4:zskip_max_layers` | `24` | Repacks 24 of 36 MoE layers (~`0.81 GiB`/layer/rank) for `+10–13%` decode while keeping `9.7–10.2 GiB` live free/rank |
| `down_mix_max_rows` / `dmix_min_rows` | `64` / `128` | Tuned `sm_121a` MoE down-projection dispatch thresholds (`dmix_bn256 = 2`) |
| `--no-host-embed` / `--reads` | `true` / `direct` | Device-resident embeddings and direct NVMe reads |
| `--reuse-prefix` / `--guided` | `true` / `true` | `97.1%` prefix cache reuse and strict JSON grammar decoding |
| `--sampling-defaults` | `model` | Model defaults (`temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005`) |

## Other sizes

- Prefer lossless BF16 KV without MTP or INT4 head? See [4× DGX Spark TP=4 (MXFP8 BF16-KV Tessera)](../mxfp8-tessera/kindling.json).
- Looking for a faster small model on 1× or 2× Sparks? See [Mistral 5 Nano](../../../../mistral-5-nano/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) official released **`v0.8.10`** (`94e64725d`, `TESSERA_VERSION=0.8.10`, `tesserax >= 0.8.10`)
- Base weights: [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) (`418b84aa0a1f4c912fe220f544f515a44b259389`)

## License

Recipe files are Apache-2.0. Model weights follow the upstream license on Hugging Face.
