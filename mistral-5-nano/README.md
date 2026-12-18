# Mistral 5 Nano (95B-A7B) — Kindling Recipes

![Mistral 5 Nano (95B-A7B) Recipe Card](dgx-spark/2x/exlr8-tessera/docs/card.png)

Verified inference recipes for **Mistral 5 Nano (95B-A7B)** across supported hardware. Every recipe pins the engine version, Hugging Face weights, and tested launch flags — **model weights download automatically on first launch**.

## Model & Weight Downloads (Hugging Face)

- **Weights:** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
- **Dense Overlay:** [`kindlingai/mistral-5-nano-95b-dense-exlr8`](https://huggingface.co/kindlingai/mistral-5-nano-95b-dense-exlr8)

## Available Recipes

| Hardware | Engine | C1 Decode (tok/s) | C4 Decode (tok/s) | Build / Notes | Recipe |
|---|---|---:|---:|---|---|
| **1x DGX Spark (GB10)** | tessera | 75.3 | 161.9 | 1x Spark · EXLR8 Dense Overlay · 4M FP8 KV · MTP-3 · 16 slots · 1M context · Guided | [`mistral-5-nano-exlr8-tessera-1x-spark`](dgx-spark/1x/exlr8-tessera/README.md) |
| **1x DGX Spark (GB10)** | tessera | 39.8 | 99.5 | 1x Spark · MXFP8 · 5M BF16 KV · 16 slots · 1M context · Guided | [`mistral-5-nano-tessera-1x-spark`](dgx-spark/1x/mxfp8-tessera) |
| **2x DGX Spark (GB10)** | tessera | 128.7 | 231.3 | 2x Spark TP=2 · ARX FP8 · EXLR8 Dense Overlay · 8M FP8 KV · MTP-2 · 16 slots · 1M context · Guided | [`mistral-5-nano-exlr8-tessera-2x-spark`](dgx-spark/2x/exlr8-tessera/README.md) |
| **2x DGX Spark (GB10)** | tessera | 59.3 | 162.4 | 2x Spark TP=2 · ARX FP8 · MXFP8 · 7M BF16 KV · 16 slots · 1M context · Guided | [`mistral-5-nano-tessera-2x-spark`](dgx-spark/2x/mxfp8-tessera) |

## Quickstart (Starting from Scratch)

### 1. Install Tessera (if you don't have it yet)

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

### 2. Clone the recipe & serve (downloads weights automatically)

```bash
git clone https://github.com/kindlingai/recipes
```

**Single-node (1x DGX Spark (GB10) — see [`dgx-spark/1x/exlr8-tessera`](dgx-spark/1x/exlr8-tessera/README.md)):**

```bash
cd recipes/mistral-5-nano/dgx-spark/1x/exlr8-tessera
tesserax --recipe . serve --host 0.0.0.0 --port 8100 --served-model-name mistral-5-nano
```

**Multi-node (2x DGX Spark (GB10) — full RoCEv2 flags in [`dgx-spark/2x/exlr8-tessera`](dgx-spark/2x/exlr8-tessera/README.md)):**

```bash
cd recipes/mistral-5-nano/dgx-spark/2x/exlr8-tessera
# Worker node(s) (rank 1..N-1):
tesserax --recipe . serve --rank 1 --peers <NODE1_IP>:7340,<NODE2_IP>:7340 --verbs rocep1s0f0,roceP2p1s0f0
# Head node (rank 0 — serves OpenAI API on :8100):
tesserax --recipe . serve --host 0.0.0.0 --port 8100 --served-model-name mistral-5-nano --rank 0 --peers <NODE1_IP>:7340,<NODE2_IP>:7340 --verbs rocep1s0f0,roceP2p1s0f0
```

### 3. Test the OpenAI-compatible endpoint

```bash
curl -s http://127.0.0.1:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "mistral-5-nano",
  "messages": [{"role": "user", "content": "Write a concise Python binary search."}],
  "max_tokens": 256
}'
```

## More

- Full scoreboard & all models: [kindlingai/recipes](../README.md)
- Engine source & releases: [kindlingai/tessera](https://github.com/kindlingai/tessera)
- Issues & support: [kindlingai/recipes/issues](https://github.com/kindlingai/recipes/issues)
