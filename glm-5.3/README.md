# GLM-5.3 (744B) — Kindling Recipes

![GLM-5.3 (744B) Recipe Card](dgx-spark/2x/exlr8-gr8/docs/card.png)

Verified inference recipes for **GLM-5.3 (744B)** across supported hardware. Every recipe pins the engine version, Hugging Face weights, and tested launch flags — **model weights download automatically on first launch**.

## Model & Weight Downloads (Hugging Face)

- **Weights:** [`kindlingai/glm-5.3-exlr8-k2-k3-k4`](https://huggingface.co/kindlingai/glm-5.3-exlr8-k2-k3-k4)
- **Draft:** [`kindlingai/glm-5.3-kfly`](https://huggingface.co/kindlingai/glm-5.3-kfly)
- **Vision Path:** [`kindlingai/glm-5.3-vision`](https://huggingface.co/kindlingai/glm-5.3-vision)

## Available Recipes

| Hardware | Engine | C1 Decode (tok/s) | C4 Decode (tok/s) | Build / Notes | Recipe |
|---|---|---:|---:|---|---|
| **2x DGX Spark (GB10)** | gr8 v1.6.0 | 47 | 49.5 | TP=2 · SSD KV | [`glm-5.3-exlr8-2x-spark`](dgx-spark/2x/exlr8-gr8/README.md) |
| **3x DGX Spark (GB10)** | gr8 v1.1.1 | 51.6 | 77.5 | TP=3 | [`glm-5.3-exlr8-3x-spark`](dgx-spark/3x/exlr8-gr8/README.md) |
| **4x Dgx Spark** | gr8 v1.2.0 | 67.5 | 75.3 | TP=4 · FP8 KV | [`glm-5.3-exlr8-fp8kv-4x-spark`](dgx-spark/4x/exlr8-fp8kv-gr8/README.md) |
| **4x DGX Spark (GB10)** | gr8 v1.6.0 | 67.1 | 89.1 | TP=4 | [`glm-5.3-exlr8-4x-spark`](dgx-spark/4x/exlr8-gr8/README.md) |
| **4x ASUS GX10 / DGX Spark (GB10)** | gr8 v1.1.1 | 60.8 | 62.3 | TP=4 | [`glm-5.3-exlr8-k4-4x-spark`](dgx-spark/4x/exlr8-k4-gr8/README.md) |
| **4x DGX Spark (GB10)** | tessera | 44.6 | 69.7 | TP=4 · EXLR8 bit387 · KFly · Vision · 160K FP8 KV | [`glm-5.3-exlr8-tessera-4x-spark`](dgx-spark/4x/exlr8-tessera/README.md) |
| **5x DGX Spark (GB10)** | gr8 v1.1.1 | 68.9 | 104.2 | TP=5 | [`glm-5.3-exlr8-5x-spark`](dgx-spark/5x/exlr8-gr8/README.md) |
| **6x Dgx Spark** | gr8 v1.2.0 | 78 | 101.3 | TP=6 · bit325 FP8 KV | [`glm-5.3-exlr8-fp8kv-6x-spark`](dgx-spark/6x/exlr8-fp8kv-gr8/README.md) |
| **6x DGX Spark (GB10)** | gr8 v1.6.0 | 78.8 | 119.5 | TP=6 | [`glm-5.3-exlr8-6x-spark`](dgx-spark/6x/exlr8-gr8/README.md) |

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

**Multi-node (4x DGX Spark (GB10) — full RoCEv2 flags in [`dgx-spark/4x/exlr8-tessera`](dgx-spark/4x/exlr8-tessera/README.md)):**

```bash
cd recipes/glm-5.3/dgx-spark/4x/exlr8-tessera
# Worker node(s) (rank 1..N-1):
tesserax --recipe . serve --rank 1 --peers <NODE1_IP>:7340,<NODE2_IP>:7340,<NODE3_IP>:7340,<NODE4_IP>:7340 --verbs rocep1s0f0,roceP2p1s0f0
# Head node (rank 0 — serves OpenAI API on :8100):
tesserax --recipe . serve --host 0.0.0.0 --port 8100 --served-model-name glm-5.3 --rank 0 --peers <NODE1_IP>:7340,<NODE2_IP>:7340,<NODE3_IP>:7340,<NODE4_IP>:7340 --verbs rocep1s0f0,roceP2p1s0f0
```

### 3. Test the OpenAI-compatible endpoint

```bash
curl -s http://127.0.0.1:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "glm-5.3",
  "messages": [{"role": "user", "content": "Write a concise Python binary search."}],
  "max_tokens": 256
}'
```

### Docker / `gr8` Recipes

```bash
npx @kindlingai/recipe glm-5.3-exlr8-2x-spark
cd glm-5.3-exlr8-2x-spark
```

Then follow [`dgx-spark/2x/exlr8-gr8`](dgx-spark/2x/exlr8-gr8/README.md) (edit `.env`, then `docker compose up -d`).

## More

- Full scoreboard & all models: [kindlingai/recipes](../README.md)
- Engine source & releases: [kindlingai/tessera](https://github.com/kindlingai/tessera)
- Issues & support: [kindlingai/recipes/issues](https://github.com/kindlingai/recipes/issues)
