# Mistral 5 Flash (422B-A24B) — Kindling Recipes

![Mistral 5 Flash (422B-A24B) Recipe Card](dgx-spark/4x/mxfp8-tessera/docs/card.png)

Verified inference recipes for **Mistral 5 Flash (422B-A24B)** across supported hardware. Every recipe pins the engine version, Hugging Face weights, and tested launch flags — **model weights download automatically on first launch**.

## Model & Weight Downloads (Hugging Face)

- **Weights:** [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)

## Available Recipes

| Hardware | Engine | C1 Decode (tok/s) | C4 Decode (tok/s) | Build / Notes | Recipe |
|---|---|---:|---:|---|---|
| **4x DGX Spark (GB10)** | tessera | 30.3 | 78.7 | 4x Spark TP=4 · ARX FP8 · MXFP8 · 2.5M BF16 KV · 16 slots · 1M context · Guided | [`mistral-5-flash-tessera-4x-spark`](dgx-spark/4x/mxfp8-tessera) |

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

**Multi-node (4x DGX Spark (GB10) — full RoCEv2 flags in [`dgx-spark/4x/mxfp8-tessera`](dgx-spark/4x/mxfp8-tessera)):**

```bash
cd recipes/mistral-5-flash/dgx-spark/4x/mxfp8-tessera
# Worker node(s) (rank 1..N-1):
tesserax --recipe . serve --rank 1 --peers <NODE1_IP>:7340,<NODE2_IP>:7340,<NODE3_IP>:7340,<NODE4_IP>:7340 --verbs rocep1s0f0,roceP2p1s0f0
# Head node (rank 0 — serves OpenAI API on :8100):
tesserax --recipe . serve --host 0.0.0.0 --port 8100 --served-model-name mistral-5-flash --rank 0 --peers <NODE1_IP>:7340,<NODE2_IP>:7340,<NODE3_IP>:7340,<NODE4_IP>:7340 --verbs rocep1s0f0,roceP2p1s0f0
```

### 3. Test the OpenAI-compatible endpoint

```bash
curl -s http://127.0.0.1:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "mistral-5-flash",
  "messages": [{"role": "user", "content": "Write a concise Python binary search."}],
  "max_tokens": 256
}'
```

## More

- Full scoreboard & all models: [kindlingai/recipes](../README.md)
- Engine source & releases: [kindlingai/tessera](https://github.com/kindlingai/tessera)
- Issues & support: [kindlingai/recipes/issues](https://github.com/kindlingai/recipes/issues)
