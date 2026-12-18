# GLM-5.3-Flash (320B-A18B) — Kindling Recipes

![GLM-5.3-Flash (320B-A18B) Recipe Card](dgx-spark/2x/exlr8-gr8/docs/card.png)

Verified inference recipes for **GLM-5.3-Flash (320B-A18B)** across supported hardware. Every recipe pins the engine version, Hugging Face weights, and tested launch flags — **model weights download automatically on first launch**.

## Model & Weight Downloads (Hugging Face)

- **Weights:** [`kindlingai/glm-5.3-flash-exlr8-k2-k3-k4`](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4)
- **Draft:** [`incoai/GLM-5.3-Flash-DFlash2`](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)

## Available Recipes

| Hardware | Engine | C1 Decode (tok/s) | C4 Decode (tok/s) | Build / Notes | Recipe |
|---|---|---:|---:|---|---|
| **1x Dgx Spark** | gr8 v1.2.0 | 53.8 | 53.4 | TP=1 | [`glm-5.3-flash-exlr8-1x-spark`](dgx-spark/1x/exlr8-gr8/README.md) |
| **1x DGX Spark (GB10)** | tessera | 50.5 | 65.8 | Default · EXLR8 bit248 (2.48 bpw) · 512K FP8 KV · 8 slots · DFlash2 · Vision | [`glm-5.3-flash-exlr8-tessera-1x-spark`](dgx-spark/1x/exlr8-tessera/README.md) |
| **2x Dgx Spark** | gr8 v1.2.0 | 76.5 | 82.9 | TP=2 | [`glm-5.3-flash-exlr8-2x-spark`](dgx-spark/2x/exlr8-gr8/README.md) |
| **2x DGX Spark (GB10)** | tessera | 71.7 | 91.6 | Default · EXLR8 bit429 (4.29 bpw) · 2M FP8 KV · 8 slots · DFlash2 · Guided · Vision | [`glm-5.3-flash-exlr8-tessera-2x-spark`](dgx-spark/2x/exlr8-tessera/README.md) |
| **1x Mac Studio (Apple Silicon)** | tessera | 98.8 | 111.8 | 256 GB Auto · EXLR8 bit349 · 2M BF16 KV · 8 slots · DFlash2 | [`glm-5.3-flash-exlr8-tessera-1x-mac-studio`](mac-studio/1x/exlr8-tessera/README.md) |
| **1x RTX PRO 6000 Blackwell (96 GB)** | tessera | 246.1 | 276.4 | EXLR8 bit201 · 1M ctx · 1M INT4 KV · 8 slots · DFlash2 | [`glm-5.3-flash-exlr8-tessera-1x-rtx-pro-6000`](rtx-pro-6000/1x/exlr8-tessera/README.md) |
| **2x RTX PRO 6000 Blackwell (96 GB)** | tessera | 303.5 | 402.3 | Default · EXLR8 bit414 · 768K FP8 KV · 16 slots · DFlash2 · Vision | [`glm-5.3-flash-exlr8-tessera-2x-rtx-pro-6000`](rtx-pro-6000/2x/exlr8-tessera/README.md) |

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
cd recipes/glm-5.3-flash/dgx-spark/1x/exlr8-tessera
tesserax --recipe . serve --host 0.0.0.0 --port 8100 --served-model-name glm-5.3-flash
```

**Multi-node (2x DGX Spark (GB10) — full RoCEv2 flags in [`dgx-spark/2x/exlr8-tessera`](dgx-spark/2x/exlr8-tessera/README.md)):**

```bash
cd recipes/glm-5.3-flash/dgx-spark/2x/exlr8-tessera
# Worker node(s) (rank 1..N-1):
tesserax --recipe . serve --rank 1 --peers <NODE1_IP>:7340,<NODE2_IP>:7340 --verbs rocep1s0f0,roceP2p1s0f0
# Head node (rank 0 — serves OpenAI API on :8100):
tesserax --recipe . serve --host 0.0.0.0 --port 8100 --served-model-name glm-5.3-flash --rank 0 --peers <NODE1_IP>:7340,<NODE2_IP>:7340 --verbs rocep1s0f0,roceP2p1s0f0
```

### 3. Test the OpenAI-compatible endpoint

```bash
curl -s http://127.0.0.1:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "glm-5.3-flash",
  "messages": [{"role": "user", "content": "Write a concise Python binary search."}],
  "max_tokens": 256
}'
```

### Docker / `gr8` Recipes

```bash
npx @kindlingai/recipe glm-5.3-flash-exlr8-1x-spark
cd glm-5.3-flash-exlr8-1x-spark
```

Then follow [`dgx-spark/1x/exlr8-gr8`](dgx-spark/1x/exlr8-gr8/README.md) (edit `.env`, then `docker compose up -d`).

## More

- Full scoreboard & all models: [kindlingai/recipes](../README.md)
- Engine source & releases: [kindlingai/tessera](https://github.com/kindlingai/tessera)
- Issues & support: [kindlingai/recipes/issues](https://github.com/kindlingai/recipes/issues)
