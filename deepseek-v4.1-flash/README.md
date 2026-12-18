# DeepSeek-V4.1-Flash (763B) — Kindling Recipes

![DeepSeek-V4.1-Flash (763B) Recipe Card](dgx-spark/4x/exlr8-gr8/docs/card.png)

Verified inference recipes for **DeepSeek-V4.1-Flash (763B)** across supported hardware. Every recipe pins the engine version, Hugging Face weights, and tested launch flags — **model weights download automatically on first launch**.

## Model & Weight Downloads (Hugging Face)

- **Weights:** [`kindlingai/deepseek-v4.1-flash-exlr8-native`](https://huggingface.co/kindlingai/deepseek-v4.1-flash-exlr8-native)

## Available Recipes

| Hardware | Engine | C1 Decode (tok/s) | C4 Decode (tok/s) | Build / Notes | Recipe |
|---|---|---:|---:|---|---|
| **4x Dgx Spark** | gr8 v1.3.1 | 137.5 | — | TP=4 | [`deepseek-v4.1-flash-exlr8-4x-spark`](dgx-spark/4x/exlr8-gr8/README.md) |

## Quickstart (Starting from Scratch)

### Fetch a recipe & launch with Docker Compose

```bash
npx @kindlingai/recipe deepseek-v4.1-flash-exlr8-4x-spark
cd deepseek-v4.1-flash-exlr8-4x-spark
```

Then follow [`dgx-spark/4x/exlr8-gr8`](dgx-spark/4x/exlr8-gr8/README.md) (edit `.env`, then `docker compose up -d`).

## More

- Full scoreboard & all models: [kindlingai/recipes](../README.md)
- Engine source & releases: [kindlingai/tessera](https://github.com/kindlingai/tessera)
- Issues & support: [kindlingai/recipes/issues](https://github.com/kindlingai/recipes/issues)
