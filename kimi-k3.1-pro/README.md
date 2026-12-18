# Kimi-K3.1-Pro (2.8T-A104B) — Kindling Recipes

![Kimi-K3.1-Pro (2.8T-A104B) Recipe Card](dgx-spark/4x/exlr8-tessera/docs/card.png)

Verified inference recipes for **Kimi-K3.1-Pro (2.8T-A104B)** across supported hardware. Every recipe pins the engine version, Hugging Face weights, and tested launch flags — **model weights download automatically on first launch**.

## Model & Weight Downloads (Hugging Face)

- **Weights:** [`kindlingai/kimi-k3.1-pro-exlr8`](https://huggingface.co/kindlingai/kimi-k3.1-pro-exlr8)
- **Draft:** [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark)
- **Weights:** [`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5`](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5)

## Available Recipes

| Hardware | Engine | C1 Decode (tok/s) | C4 Decode (tok/s) | Build / Notes | Recipe |
|---|---|---:|---:|---|---|
| **4x DGX Spark (GB10)** | tessera | 21.9 | 59.8 | TP=4 · EXLR8 K1.0+K3 · DSpark · 196K int4 KV (4x128K) | [`kimi-k3.1-pro-exlr8-tessera-4x-spark`](dgx-spark/4x/exlr8-tessera) |
| **6x DGX Spark (GB10)** | tessera | 52.2 | 58.2 | TP=6 · EXLR8 k1p5 · MXFP8 dense · 4x 112K INT4 KV · DSpark | [`kimi-k3.1-pro-exlr8-tessera-6x-spark`](dgx-spark/6x/exlr8-tessera/README.md) |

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

**Multi-node (4x DGX Spark (GB10) — full RoCEv2 flags in [`dgx-spark/4x/exlr8-tessera`](dgx-spark/4x/exlr8-tessera)):**

```bash
cd recipes/kimi-k3.1-pro/dgx-spark/4x/exlr8-tessera
# Worker node(s) (rank 1..N-1):
tesserax --recipe . serve --rank 1 --peers <NODE1_IP>:7340,<NODE2_IP>:7340,<NODE3_IP>:7340,<NODE4_IP>:7340 --verbs rocep1s0f0,roceP2p1s0f0
# Head node (rank 0 — serves OpenAI API on :8100):
tesserax --recipe . serve --host 0.0.0.0 --port 8100 --served-model-name kimi-k3.1-pro --rank 0 --peers <NODE1_IP>:7340,<NODE2_IP>:7340,<NODE3_IP>:7340,<NODE4_IP>:7340 --verbs rocep1s0f0,roceP2p1s0f0
```

### 3. Test the OpenAI-compatible endpoint

```bash
curl -s http://127.0.0.1:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "kimi-k3.1-pro",
  "messages": [{"role": "user", "content": "Write a concise Python binary search."}],
  "max_tokens": 256
}'
```

## More

- Full scoreboard & all models: [kindlingai/recipes](../README.md)
- Engine source & releases: [kindlingai/tessera](https://github.com/kindlingai/tessera)
- Issues & support: [kindlingai/recipes/issues](https://github.com/kindlingai/recipes/issues)
