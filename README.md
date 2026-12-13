# Kindling recipes

Launch recipes for serving large models on DGX Spark (GB10) boxes and single GPUs: each one pins an engine, a
checkpoint and the settings we measured, with the numbers in its `kindling.json`. The tables below and the cards on
[kindlingai.dev](https://www.kindlingai.dev) are both generated from those files.

## Run a recipe

```bash
npx @kindlingai/recipe glm-5.3-exlr8-3x-spark    # writes ./glm-5.3-exlr8-3x-spark with only that recipe, .env ready to edit
npx @kindlingai/recipe --list                     # every recipe id
```

Then follow the recipe's own README (usually: edit `.env`, `docker compose up -d`). A native Tessera recipe may hold only `recipe.toml` and `kindling.json`; run it with `tesserax --recipe <dir>`. `--history` also brings the
recipe's git history (the folder's commits only); `npx @kindlingai/recipe --help` has the rest.

Without Node, a sparse clone fetches one folder:

```bash
git clone --filter=blob:none --sparse https://github.com/kindlingai/recipes && cd recipes
git sparse-checkout set glm-5.3/dgx-spark/3x/exlr8-gr8 && cd glm-5.3/dgx-spark/3x/exlr8-gr8
```

## Scoreboard

<!-- recipes:index:start -->
<!-- Written by tools/build_index.py from each recipe's kindling.json and models.json. Edits here are overwritten. -->

91 recipes across 23 models and 14 hardware targets. Default config per recipe, all speeds in tok/s: **C1 Decode** is single-session decode (code workload), **C4 Decode** is 4-session aggregate decode (per-stream in parentheses when measured, or closest measured concurrency), **Prefill** is cold prefill at 8K (other prompt length noted), and **Max context** is the longest request (tokens).

| Model | Size | Hardware | C1 Decode | C4 Decode | Prefill | Max context | Engine | Build | Recipe | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| [**Amazon Ergo**](amazon-ergo/dgx-spark/4x/exlr8-tessera) | – | 4× DGX Spark (GB10) | 36.5 | 76.5 | 1,315.5 | 131,072 | tessera | Stock EP · EXLR8 2.5 · 1.31M FP8 KV · DFlash | [`amazon-ergo-exlr8-tessera-4x-spark`](amazon-ergo/dgx-spark/4x/exlr8-tessera) | stable |
| [**DeepSeek-V4.1-Flash**](deepseek-v4.1-flash/dgx-spark/4x/exlr8-gr8) | 763B | 4× DGX Spark (GB10) | 137.5 | 202.9 (C8) | 7,720 (32K) | 327,670 | gr8 v1.3.1 | exlr8 native, fp8 KV, fast mode | [`deepseek-v4.1-flash-exlr8-4x-spark`](deepseek-v4.1-flash/dgx-spark/4x/exlr8-gr8) | stable |
| [**Drama 3**](drama-3/dgx-spark/1x/exlr8-gr8) | 35.9B-A3.0B | 1× DGX Spark (GB10) | 83.2 | 175.2 (43.8/s) | – | 4,096 | gr8 v1.7.0 | exlr8 bit300, native CUDA TTS + codec | [`drama-3-exlr8-1x-spark`](drama-3/dgx-spark/1x/exlr8-gr8) | stable |
| [**Drama 3**](drama-3/dgx-spark/1x/exlr8-tessera) | 35.9B-A3.0B | 1× DGX Spark (GB10) | – | – | – | 4,096 | tessera | Tessera CUDA, exlr8 bit300, text to speech | [`drama-3-exlr8-tessera-1x-spark`](drama-3/dgx-spark/1x/exlr8-tessera) | stable |
| [**EmbeddingGemma 2**](embeddinggemma-2/dgx-spark/1x/exlr8-tessera) | 740M | 1× DGX Spark (GB10) | – | – | – | 1,024 | tessera | Tessera CUDA · exlr8 K4, 768-dim text embeddings | [`embeddinggemma-2-exlr8-tessera-1x-dgx-spark`](embeddinggemma-2/dgx-spark/1x/exlr8-tessera) | experimental |
| [**EmbeddingGemma 2**](embeddinggemma-2/mac-mini-m4/1x/exlr8-tessera) | 740M | 1× Mac mini (M4) | – | – | – | 1,024 | tessera | Tessera Metal · exlr8 K4, 768-dim text embeddings | [`embeddinggemma-2-exlr8-tessera-1x-mac-mini-m4`](embeddinggemma-2/mac-mini-m4/1x/exlr8-tessera) | experimental |
| [**EmbeddingGemma 2**](embeddinggemma-2/strix-halo/1x/exlr8-tessera) | 740M | 1× Strix Halo (Ryzen AI Max+ 395) | – | – | – | 1,024 | tessera | Tessera ROCm · exlr8 K4, 768-dim text embeddings | [`embeddinggemma-2-exlr8-tessera-1x-strix-halo`](embeddinggemma-2/strix-halo/1x/exlr8-tessera) | experimental |
| [**GLM-5.3**](glm-5.3/dgx-spark/2x/exlr8-gr8) | 744B | 2× DGX Spark (GB10) | 47 | 49.5 (14.6/s) | 443 | 172,032 | gr8 v1.6.0 | exlr8 bit225, 4-bit MLA latent KV, INT4 DFlash + 48 GB SSD KV | [`glm-5.3-exlr8-2x-spark`](glm-5.3/dgx-spark/2x/exlr8-gr8) | stable |
| [**GLM-5.3**](glm-5.3/dgx-spark/3x/exlr8-gr8) | 744B | 3× DGX Spark (GB10) | 51.6 | 77.5 (27.4/s) | 764 | 393,210 | gr8 v1.1.1 | exlr8 bit273, int4 KV, 384K context | [`glm-5.3-exlr8-3x-spark`](glm-5.3/dgx-spark/3x/exlr8-gr8) | stable |
| [**GLM-5.3**](glm-5.3/dgx-spark/4x/exlr8-fp8kv-gr8) | 744B | 4× DGX Spark (GB10) | 67.5 | 75.3 (23.1/s) | 1,686 | 655,346 | gr8 v1.2.0 | exlr8 bit325, pure FP8 KV, 640K pool, uncapped exact MoE | [`glm-5.3-exlr8-fp8kv-4x-spark`](glm-5.3/dgx-spark/4x/exlr8-fp8kv-gr8) | stable |
| [**GLM-5.3**](glm-5.3/dgx-spark/4x/exlr8-gr8) | 744B | 4× DGX Spark (GB10) | 67.1 | 89.1 (27.7/s) | 1,448 | 1,048,576 | gr8 v1.6.0 | exlr8 bit325, int4 KV, 1M context, DFlash2 drafter | [`glm-5.3-exlr8-4x-spark`](glm-5.3/dgx-spark/4x/exlr8-gr8) | stable |
| [**GLM-5.3**](glm-5.3/dgx-spark/4x/exlr8-k4-gr8) | 744B | 4× DGX Spark (GB10) | 60.8 | 62.3 (20.4/s) | 1,530 | 442,354 | gr8 v1.1.1 | exlr8 bit387 (K4), int4 KV, pure quality | [`glm-5.3-exlr8-k4-4x-spark`](glm-5.3/dgx-spark/4x/exlr8-k4-gr8) | stable |
| [**GLM-5.3**](glm-5.3/dgx-spark/4x/exlr8-tessera) | 744B | 4× DGX Spark (GB10) | 44.6 | 69.7 (20.6/s) | 1,750.3 | 163,840 | tessera | EXLR8 bit387 · TP=4 · 160K FP8 KV · KFly · Vision | [`glm-5.3-exlr8-tessera-4x-spark`](glm-5.3/dgx-spark/4x/exlr8-tessera) | stable |
| [**GLM-5.3**](glm-5.3/dgx-spark/5x/exlr8-gr8) | 744B | 5× DGX Spark (GB10) | 68.9 | 104.2 (36.6/s) | 1,937 | 983,034 | gr8 v1.1.1 | exlr8 bit325, int4 KV, 983K context | [`glm-5.3-exlr8-5x-spark`](glm-5.3/dgx-spark/5x/exlr8-gr8) | stable |
| [**GLM-5.3**](glm-5.3/dgx-spark/6x/exlr8-fp8kv-gr8) | 744B | 6× DGX Spark (GB10) | 78 | 101.3 (31.9/s) | 2,016 | 1,048,576 | gr8 v1.2.0 | exlr8 bit325, pure FP8 KV, 1.51M pool (1M ctx), uncapped exact MoE | [`glm-5.3-exlr8-fp8kv-6x-spark`](glm-5.3/dgx-spark/6x/exlr8-fp8kv-gr8) | stable |
| [**GLM-5.3**](glm-5.3/dgx-spark/6x/exlr8-gr8) | 744B | 6× DGX Spark (GB10) | 78.8 | 119.5 (41.2/s) | 2,296 | 1,048,576 | gr8 v1.6.0 | exlr8 bit325, int4 KV, 1M context (2.18M pool) | [`glm-5.3-exlr8-6x-spark`](glm-5.3/dgx-spark/6x/exlr8-gr8) | stable |
| [**GLM-5.3-Flash**](glm-5.3-flash/dgx-spark/1x/exlr8-gr8) | 320B-A18B | 1× DGX Spark (GB10) | 53.8 | 53.4 | 995 | 262,144 | gr8 v1.2.0 | exlr8 bit201, int4 KV | [`glm-5.3-flash-exlr8-1x-spark`](glm-5.3-flash/dgx-spark/1x/exlr8-gr8) | stable |
| [**GLM-5.3-Flash**](glm-5.3-flash/dgx-spark/1x/exlr8-tessera) | 320B-A18B | 1× DGX Spark (GB10) | 53.2 | 68.1 (24.6/s) | 1,120 | 524,288 | tessera | Tessera v0.7.2 · EXLR8 bit248 · 512K FP8 KV · 8 slots · DFlash2 · Vision (fast: bit201, 2M FP8 KV) | [`glm-5.3-flash-exlr8-tessera-1x-spark`](glm-5.3-flash/dgx-spark/1x/exlr8-tessera) | stable |
| [**GLM-5.3-Flash**](glm-5.3-flash/dgx-spark/2x/exlr8-gr8) | 320B-A18B | 2× DGX Spark (GB10) | 76.5 | 82.9 | 1,670 | 262,144 | gr8 v1.2.0 | exlr8 bit349, int4 KV | [`glm-5.3-flash-exlr8-2x-spark`](glm-5.3-flash/dgx-spark/2x/exlr8-gr8) | stable |
| [**GLM-5.3-Flash**](glm-5.3-flash/dgx-spark/2x/exlr8-tessera) | 320B-A18B | 2× DGX Spark (GB10) | 71.8 | 82.3 (31.7/s) | 2,343 | 1,048,576 | tessera | Tessera · TP=2 EXLR8 bit429 · 2M FP8 KV · DFlash2 · Vision (fast: bit349; bf16-kv; int4-kv) | [`glm-5.3-flash-exlr8-tessera-2x-spark`](glm-5.3-flash/dgx-spark/2x/exlr8-tessera) | stable |
| [**GLM-5.3-Flash**](glm-5.3-flash/dgx-spark/4x/exlr8-vllm) | 320B-A18B | 4× DGX Spark (GB10) | 117.3 | 148 | 4,934 (32K) | 524,288 | vllm | NVFP4 | [`glm-5.3-flash-exlr8-gx10`](glm-5.3-flash/dgx-spark/4x/exlr8-vllm) | external |
| [**GLM-5.3-Flash**](glm-5.3-flash/mac-studio/1x/exlr8-tessera) | 320B-A18B | 1× Mac Studio (Apple Silicon) | 98.8 | 111.8 (37.1/s) | 1,133 | 1,048,576 | tessera | Tessera Metal 4 · EXLR8 bit349 (256 GB), bit248 (128 GB) & bit429 (512 GB), 1M ctx, DFlash2, Vision | [`glm-5.3-flash-exlr8-tessera-1x-mac-studio`](glm-5.3-flash/mac-studio/1x/exlr8-tessera) | stable |
| [**GLM-5.3-Flash**](glm-5.3-flash/rtx-pro-6000/1x/exlr8-tessera) | 320B-A18B | 1× RTX PRO 6000 Blackwell (96 GB) | 246.1 | 276.4 (97/s) | 4,025 | 1,048,576 | tessera | Tessera · EXLR8 bit201, 1M ctx / 1M INT4 KV, 8 slots, DFlash2 | [`glm-5.3-flash-exlr8-tessera-1x-rtx-pro-6000`](glm-5.3-flash/rtx-pro-6000/1x/exlr8-tessera) | stable |
| [**GLM-5.3-Flash**](glm-5.3-flash/rtx-pro-6000/2x/exlr8-tessera) | 320B-A18B | 2× RTX PRO 6000 Blackwell (96 GB) | 328.7 | 337.8 (134.7/s) | 7,497 | 1,048,576 | tessera | Tessera v0.7.4 · EXLR8 bit349 · 2M FP8 KV · DFlash2 · Vision | [`glm-5.3-flash-exlr8-tessera-2x-rtx-pro-6000`](glm-5.3-flash/rtx-pro-6000/2x/exlr8-tessera) | stable |
| [**Hy4-flash**](hy4-flash/dgx-spark/1x/exlr8-tessera) | 220B-A12B | 1× DGX Spark (GB10) | 47.6 | 49.4 (17.6/s) | 809 | 1,048,576 | tessera | Tessera · EXLR8 k4, 5M INT4 KV, BatchDfly | [`hy4-flash-exlr8-tessera-1x-spark`](hy4-flash/dgx-spark/1x/exlr8-tessera) | stable |
| [**Hy4-flash**](hy4-flash/dgx-spark/2x/exlr8-tessera) | 220B-A12B | 2× DGX Spark (GB10) | 71.7 | 100.5 (34.8/s) | 1,154 | 1,048,576 | tessera | Tessera · TP=2 EXLR8 k4, 11M INT4 KV, BatchDfly | [`hy4-flash-exlr8-tessera-2x-spark`](hy4-flash/dgx-spark/2x/exlr8-tessera) | stable |
| [**Hy4-flash**](hy4-flash/mac-studio/1x/exlr8-tessera) | 220B-A12B | 1× Mac Studio (Apple Silicon) | 104.9 | 132.6 (47.8/s) | 1,029 | 1,048,576 | tessera | Tessera Metal · EXLR8 k4, 4M BF16 KV, DFly2 MTP-5 Adaptive (256 GB Mac Studio) | [`hy4-flash-exlr8-tessera-1x-mac-studio`](hy4-flash/mac-studio/1x/exlr8-tessera) | stable |
| [**Hy4-flash**](hy4-flash/rtx-pro-6000/1x/exlr8-tessera) | 220B-A12B | 1× RTX PRO 6000 Blackwell (96 GB) | 217.1 | 248.6 (104.9/s) | 3,006 | 1,048,576 | tessera | Tessera · EXLR8 bit350-v3, 3M INT4 KV, BatchDfly | [`hy4-flash-exlr8-tessera-1x-rtx-pro-6000`](hy4-flash/rtx-pro-6000/1x/exlr8-tessera) | stable |
| [**Inkling-2-Mini**](inkling-2-mini/dgx-spark/1x/exlr8-bit325-tessera) | 26.4B-A3.4B | 1× DGX Spark (GB10) | 87.5 | 138.5 (42/s) | 1,711 | 131,072 | tessera | Tessera · EXLR8 bit325, BF16 KV, DFlash2, 8× 128K | [`inkling-2-mini-exlr8-bit325-tessera-1x-spark`](inkling-2-mini/dgx-spark/1x/exlr8-bit325-tessera) | stable |
| [**Inkling-2-Mini**](inkling-2-mini/dgx-spark/1x/exlr8-gr8) | 26.4B-A3.4B | 1× DGX Spark (GB10) | 109.3 | 200.6 (67.3/s) | 3,328 | 1,048,576 | gr8 v1.7.1 | exlr8 bit225, DFlash, FP8 KV (1M / 2.62M pool) | [`inkling-2-mini-exlr8-1x-spark`](inkling-2-mini/dgx-spark/1x/exlr8-gr8) | stable |
| [**Inkling-2-Mini**](inkling-2-mini/dgx-spark/1x/exlr8-tessera) | 26.4B-A3.4B | 1× DGX Spark (GB10) | 90.8 | 231.8 (57.9/s) | 2,830 | 1,048,576 | tessera | Tessera · EXLR8 bit225, 1M ctx, FP8 KV, DFlash | [`inkling-2-mini-exlr8-tessera-1x-spark`](inkling-2-mini/dgx-spark/1x/exlr8-tessera) | stable |
| [**Inkling-2-Mini**](inkling-2-mini/mac-mini-m4/1x/exlr8-tessera) | 26.4B-A3.4B | 1× Mac mini (M4) | 35.2 | 40.9 (12.4/s) | 194.2 (4,715) | 262,144 | tessera | Tessera Metal · EXLR8 bit225, DFlash, Vision | [`inkling-2-mini-exlr8-tessera-1x-mac-mini-m4`](inkling-2-mini/mac-mini-m4/1x/exlr8-tessera) | stable |
| [**Inkling-2-Mini**](inkling-2-mini/mac-mini-m4-pro/1x/exlr8-tessera) | 26.4B-A3.4B | 1× Mac mini (M4 Pro) | 34.3 | 61.6 (15.4/s) | – | 32,768 | tessera | Tessera Metal · EXLR8 bit225, DFlash | [`inkling-2-mini-exlr8-tessera-1x-mac-mini-m4-pro`](inkling-2-mini/mac-mini-m4-pro/1x/exlr8-tessera) | stable |
| [**Inkling-2-Mini**](inkling-2-mini/mac-studio/1x/exlr8-bit325-tessera) | 26.4B-A3.4B | 1× Mac Studio (Apple Silicon) | 131.7 | – | 967 | 131,072 | tessera | Tessera Metal · EXLR8 bit325, DFlash2, 1× 128K (measured on M5 Max) | [`inkling-2-mini-exlr8-bit325-tessera-1x-mac-studio`](inkling-2-mini/mac-studio/1x/exlr8-bit325-tessera) | stable |
| [**Inkling-2-Mini**](inkling-2-mini/rtx-5090/1x/exlr8-gr8) | 26.4B-A3.4B | 1× RTX 5090 | 328.1 | 777 (213.8/s) | 9,580 | 65,536 | gr8 main@2c221e9 | exlr8, DFlash, 262K KV | [`inkling-2-mini-exlr8-1x-rtx5090`](inkling-2-mini/rtx-5090/1x/exlr8-gr8) | stable |
| [**Inkling-2-Mini**](inkling-2-mini/rtx-5090/1x/exlr8-tessera) | 26.4B-A3.4B | 1× RTX 5090 | 363.8 | 554.4 (176.7/s) | 17,785 | 1,048,576 | tessera | Tessera · EXLR8 bit225, FP8 KV, 1M Context, DFlash | [`inkling-2-mini-exlr8-tessera-1x-rtx5090`](inkling-2-mini/rtx-5090/1x/exlr8-tessera) | stable |
| [**Kimi-K3.1-Pro**](kimi-k3.1-pro/dgx-spark/6x/exlr8-tessera) | 2.8T-A104B | 6× DGX Spark (GB10) | 52.2 | 58.2 (14.5/s) | 626 | 114,688 | tessera | Tessera · TP=6 EXLR8 k1p5, MXFP8 dense, 4x 112K INT4 KV, DSpark | [`kimi-k3.1-pro-exlr8-tessera-6x-spark`](kimi-k3.1-pro/dgx-spark/6x/exlr8-tessera) | stable |
| [**Nemotron 3.5 Bolt 74B-A9B**](nemotron-3.5-bolt/rtx-5090/1x/nvidia-24gb-vllm) | 74B-A9B | 1× RTX 5090 | 218 (512 tokens) | – | 6,277 | 262,144 | vllm v0.34.0 | NVIDIA 24GB checkpoint, fp8 KV, DFlash drafter | [`nemotron-3.5-bolt-rtx5090`](nemotron-3.5-bolt/rtx-5090/1x/nvidia-24gb-vllm) | stable |
| [**Nemotron-3.5-Parse**](nemotron-3.5-parse/dgx-spark/1x/exlr8-tessera) | 630M | 1× DGX Spark (GB10) | – | – | – | – | tessera | Tessera CUDA, exlr8 K4, document parsing | [`nemotron-3.5-parse-exlr8-tessera-1x-spark`](nemotron-3.5-parse/dgx-spark/1x/exlr8-tessera) | stable |
| [**Nemotron 3.5 Super VL 120B-A12B**](nemotron-3.5-super-vl/dgx-spark/1x/nvfp4-vllm) | 120B-A12B | 1× DGX Spark (GB10) | 40.9 (tg128) | – | 3,058 | – | vllm v0.34.0 | NVFP4, DFlash LiLiCorr drafter | [`nemotron-3.5-super-vl-dgx-spark`](nemotron-3.5-super-vl/dgx-spark/1x/nvfp4-vllm) | stable |
| [**Qwen3-ASR-1.7B**](qwen3-asr-1.7b/rtx-2080/1x/exlr8-tessera) | 1.7B | 1× RTX 2080 | – | – | – | 2,048 | tessera | Tessera CUDA · exlr8 K4, speech recognition | [`qwen3-asr-1.7b-exlr8-tessera-1x-rtx2080`](qwen3-asr-1.7b/rtx-2080/1x/exlr8-tessera) | stable |
| [**Qwen3-TTS-12Hz-1.7B-Base**](qwen3-tts-1.7b-base/dgx-spark/1x/exlr8-tessera) | 1.7B | 1× DGX Spark (GB10) | – | – | – | – | tessera | Tessera CUDA, exlr8 K4, text to speech | [`qwen3-tts-1.7b-base-exlr8-tessera-1x-spark`](qwen3-tts-1.7b-base/dgx-spark/1x/exlr8-tessera) | stable |
| [**Qwen3-VL-Embedding-2B**](qwen3-vl-embedding-2b/dgx-spark/1x/exlr8-gr8) | 2B | 1× DGX Spark (GB10) | 4,167.4 (embed) | 14,567.8 (C8 embed) | – | 16,384 | gr8 v1.5.0 | exlr8 K4, multimodal embeddings | [`qwen3-vl-embedding-2b-exlr8-1x-spark`](qwen3-vl-embedding-2b/dgx-spark/1x/exlr8-gr8) | stable |
| [**Qwen3-VL-Embedding-2B**](qwen3-vl-embedding-2b/dgx-spark/1x/exlr8-tessera) | 2B | 1× DGX Spark (GB10) | – | – | – | 32,768 | tessera | Tessera CUDA · exlr8 K4, multimodal embeddings | [`qwen3-vl-embedding-2b-exlr8-tessera-1x-spark`](qwen3-vl-embedding-2b/dgx-spark/1x/exlr8-tessera) | experimental |
| [**Qwen3-VL-Embedding-2B**](qwen3-vl-embedding-2b/mac-mini-m4/1x/exlr8-tessera) | 2B | 1× Mac mini (M4) | – | – | – | 32,768 | tessera | Tessera Metal · exlr8 K4, multimodal embeddings | [`qwen3-vl-embedding-2b-exlr8-tessera-1x-mac-mini-m4`](qwen3-vl-embedding-2b/mac-mini-m4/1x/exlr8-tessera) | experimental |
| [**Qwen3-VL-Embedding-2B**](qwen3-vl-embedding-2b/strix-halo/1x/exlr8-tessera) | 2B | 1× Strix Halo (Ryzen AI Max+ 395) | – | – | – | 32,768 | tessera | Tessera ROCm · exlr8 K4, multimodal embeddings | [`qwen3-vl-embedding-2b-exlr8-tessera-1x-strix-halo`](qwen3-vl-embedding-2b/strix-halo/1x/exlr8-tessera) | experimental |
| [**Qwen3-VL-Embedding-8B**](qwen3-vl-embedding-8b/dgx-spark/1x/exlr8-gr8) | 8B | 1× DGX Spark (GB10) | 1,563.1 (embed) | 3,544.8 (C8 embed) | – | 16,384 | gr8 v1.5.0 | exlr8 K4, multimodal embeddings | [`qwen3-vl-embedding-8b-exlr8-1x-spark`](qwen3-vl-embedding-8b/dgx-spark/1x/exlr8-gr8) | stable |
| [**Qwen3-VL-Embedding-8B**](qwen3-vl-embedding-8b/dgx-spark/1x/exlr8-tessera) | 8B | 1× DGX Spark (GB10) | – | – | – | 32,768 | tessera | Tessera CUDA · exlr8 K4, multimodal embeddings | [`qwen3-vl-embedding-8b-exlr8-tessera-1x-spark`](qwen3-vl-embedding-8b/dgx-spark/1x/exlr8-tessera) | experimental |
| [**Qwen3-VL-Embedding-8B**](qwen3-vl-embedding-8b/mac-mini-m4/1x/exlr8-tessera) | 8B | 1× Mac mini (M4) | – | – | – | 32,768 | tessera | Tessera Metal · exlr8 K4, multimodal embeddings | [`qwen3-vl-embedding-8b-exlr8-tessera-1x-mac-mini-m4`](qwen3-vl-embedding-8b/mac-mini-m4/1x/exlr8-tessera) | experimental |
| [**Qwen3-VL-Embedding-8B**](qwen3-vl-embedding-8b/strix-halo/1x/exlr8-tessera) | 8B | 1× Strix Halo (Ryzen AI Max+ 395) | 1,226.2 (embed) | 1,807.3 (451.8/s) | – | 32,768 | tessera | Tessera ROCm · exlr8 K4, multimodal embeddings | [`qwen3-vl-embedding-8b-exlr8-tessera-1x-strix-halo`](qwen3-vl-embedding-8b/strix-halo/1x/exlr8-tessera) | stable |
| [**Qwen3.8-27B**](qwen3.8-27b/mac-mini-m4/1x/exlr8-tessera) | 27B | 1× Mac mini (M4) | 15.3 | 24.3 (6.1/s) | 46.4 (648) | 262,144 | tessera | Tessera Metal · EXLR8 bit235, MTP, Vision | [`qwen3.8-27b-exlr8-tessera-1x-mac-mini-m4`](qwen3.8-27b/mac-mini-m4/1x/exlr8-tessera) | stable |
| [**Qwen3.8-Flash-Next**](qwen3.8-flash-next/dgx-spark/1x/exlr8-gr8) | 180B-A6B | 1× DGX Spark (GB10) | 114.2 | 120.5 (38.2/s) | 2,204 | 262,144 | gr8 main@fa5d82d | exlr8, DFlash + MTP=3, 256K | [`qwen3.8-flash-next-exlr8-1x-spark`](qwen3.8-flash-next/dgx-spark/1x/exlr8-gr8) | stable |
| [**Qwen3.8-Flash-Next**](qwen3.8-flash-next/dgx-spark/1x/exlr8-tessera) | 180B-A6B | 1× DGX Spark (GB10) | 79 | 129.1 (32.3/s) | 3,149 | 262,144 | tessera | Tessera · EXLR8 3.00-bit, FP8 KV, DFlash2, 18 slots | [`qwen3.8-flash-next-exlr8-tessera-1x-spark`](qwen3.8-flash-next/dgx-spark/1x/exlr8-tessera) | stable |
| [**Qwen3.8-Flash-Next**](qwen3.8-flash-next/dgx-spark/2x/exlr8-gr8) | 180B-A6B | 2× DGX Spark (GB10) | 126.8 | 183.5 (56.6/s) | 3,027 | 262,144 | gr8 v1.2.0 | exlr8, MTP=3, 256K | [`qwen3.8-flash-next-exlr8-2x-spark`](qwen3.8-flash-next/dgx-spark/2x/exlr8-gr8) | stable |
| [**Qwen3.8-Flash-Next**](qwen3.8-flash-next/dgx-spark/2x/exlr8-tessera) | 180B-A6B | 2× DGX Spark (GB10) | 156.1 | 199.9 (50/s) | 2,716 | 262,144 | tessera | Tessera · EXLR8 3.00-bit, TP=2, FP8 KV, DFlash2, 30× 262K | [`qwen3.8-flash-next-exlr8-tessera-2x-spark`](qwen3.8-flash-next/dgx-spark/2x/exlr8-tessera) | stable |
| [**Qwen3.8-Flash-Next**](qwen3.8-flash-next/rtx-5090/1x/exlr8-gr8) | 180B-A6B | 1× RTX 5090 | 171.1 | – | – | 40,960 | gr8 v1.3.1 | exlr8 K3 bit300, hybrid GPU + host RAM, MTP=4 | [`qwen3.8-flash-next-exlr8-1x-gpu`](qwen3.8-flash-next/rtx-5090/1x/exlr8-gr8) | experimental |
| [**Qwen3.8-Flash-Next**](qwen3.8-flash-next/v100/4x/exlr8-tessera) | 180B-A6B | 4× V100-SXM2 (32 GB) | 139.2 | – | 1,758.5 (3,060) | 262,144 | tessera | Tessera · EXLR8 3.00-bit, FP8 KV, DFlash2, 256K ctx (4× 32 GB V100) | [`qwen3.8-flash-next-exlr8-tessera-4x-v100`](qwen3.8-flash-next/v100/4x/exlr8-tessera) | experimental |
| [**Qwen4-35B-A3B**](qwen4-35b-a3b/dgx-spark/1x/bf16-tessera) | 35B-A3B | 1× DGX Spark (GB10) | 141.6 | 140.3 (47.3/s) | 3,207 | 1,048,576 | tessera | Tessera · MXFP8 (Dense + 3D MoE), INT4 Head, DFlash2, 3M FP8 KV | [`qwen4-35b-a3b-bf16-tessera-1x-spark`](qwen4-35b-a3b/dgx-spark/1x/bf16-tessera) | stable |
| [**Qwen4-35B-A3B**](qwen4-35b-a3b/dgx-spark/1x/exlr8-tessera) | 35B-A3B | 1× DGX Spark (GB10) | 146.3 | 487.2 | 6,182 | 1,048,576 | tessera | Tessera · EXLR8 k4, MXFP8 dense+head, 4.19M FP8 KV, DFlash2 | [`qwen4-35b-a3b-exlr8-tessera-1x-spark`](qwen4-35b-a3b/dgx-spark/1x/exlr8-tessera) | stable |
| [**Qwen4-35B-A3B**](qwen4-35b-a3b/dgx-spark/1x/fp8-tessera) | 35B-A3B | 1× DGX Spark (GB10) | 116.8 | 135.2 (52.7/s) | 3,327 | 1,048,576 | tessera | Tessera · FP8→MXFP8 (56 GB / 20 GB FP8 PLE), DFlash2, 4.0M FP8 KV | [`qwen4-35b-a3b-fp8-tessera-1x-spark`](qwen4-35b-a3b/dgx-spark/1x/fp8-tessera) | stable |
| [**Qwen4-35B-A3B**](qwen4-35b-a3b/dgx-spark/2x/exlr8-tessera) | 35B-A3B | 2× DGX Spark (GB10) | 230.7 | 268.1 (97.3/s) | 4,426 | 1,048,576 | tessera | Tessera · TP=2 EXLR8 k4, Q8_0 dense, DFlash2, 6M FP8 KV | [`qwen4-35b-a3b-exlr8-tessera-2x-spark`](qwen4-35b-a3b/dgx-spark/2x/exlr8-tessera) | stable |
| [**Qwen4-35B-A3B**](qwen4-35b-a3b/mac-16gb/1x/exlr8-tessera) | 35B-A3B | 1× Apple Silicon Mac (16 GB) | 32.3 | 40.5 (C2) | 202 | 65,536 | tessera | Tessera Metal · EXLR8 k2, INT4_G32 dense, Q4_0 head, 64K FP8 KV (16 GB Mac, text-only) | [`qwen4-35b-a3b-exlr8-tessera-1x-mac-16gb`](qwen4-35b-a3b/mac-16gb/1x/exlr8-tessera) | stable |
| [**Qwen4-35B-A3B**](qwen4-35b-a3b/mac-mini-m4/1x/exlr8-tessera) | 35B-A3B | 1× Mac mini (M4) | – | – | – | 131,072 | tessera | Tessera Metal · EXLR8 k2, Q4_0 head, 128K FP8 KV (24 GB Mac) | [`qwen4-35b-a3b-exlr8-tessera-1x-mac-mini-m4`](qwen4-35b-a3b/mac-mini-m4/1x/exlr8-tessera) | experimental |
| [**Qwen4-35B-A3B**](qwen4-35b-a3b/mac-mini-m4-pro/1x/exlr8-tessera) | 35B-A3B | 1× Mac mini (M4 Pro) | 34.5 | 81.8 (20.4/s) | 438 | 262,144 | tessera | Tessera Metal · EXLR8 k3, Q4_0 head, 256K FP8 KV (32-48 GB Mac) | [`qwen4-35b-a3b-exlr8-tessera-1x-mac-mini-m4-pro`](qwen4-35b-a3b/mac-mini-m4-pro/1x/exlr8-tessera) | experimental |
| [**Qwen4-35B-A3B**](qwen4-35b-a3b/mac-studio/1x/bf16-tessera) | 35B-A3B | 1× Mac Studio (Apple Silicon) | 88.6 | 212.3 | 3,788 | 1,048,576 | tessera | Tessera Metal · Official BF16 (MXFP8 head), 1M BF16 KV, Prefix Reuse + MTP-3 (128-256 GB Mac Studio) | [`qwen4-35b-a3b-bf16-tessera-1x-mac-studio`](qwen4-35b-a3b/mac-studio/1x/bf16-tessera) | stable |
| [**Qwen4-35B-A3B**](qwen4-35b-a3b/mac-studio/1x/exlr8-tessera) | 35B-A3B | 1× Mac Studio (Apple Silicon) | 102.2 | 284.3 | 3,688 | 1,048,576 | tessera | Tessera Metal · EXLR8 k4, Q4_0 head, 1M BF16 KV, Prefix Reuse + MTP-3 (64-256 GB Mac) | [`qwen4-35b-a3b-exlr8-tessera-1x-mac-studio`](qwen4-35b-a3b/mac-studio/1x/exlr8-tessera) | stable |
| [**Qwen4-35B-A3B**](qwen4-35b-a3b/rtx-3090/1x/exlr8-tessera) | 35B-A3B | 1× RTX 3090 (24 GB) | 199.6 | 178.3 | 3,798 (2K) | 262,144 | tessera | Tessera · EXLR8 bit250, INT4 head, MTP-2, 256K FP8 KV (24 GB RTX) | [`qwen4-35b-a3b-exlr8-tessera-1x-rtx3090`](qwen4-35b-a3b/rtx-3090/1x/exlr8-tessera) | experimental |
| [**Qwen4-35B-A3B**](qwen4-35b-a3b/rtx-3090/2x/exlr8-tessera) | 35B-A3B | 2× RTX 3090 (24 GB) | 161.3 (prose) | – | 5,539.3 (3,030) | 8,192 | tessera | Tessera · EXLR8 k4, INT4 head, FP8 KV, MTP-1, 8K ctx (2× 24 GB RTX) | [`qwen4-35b-a3b-exlr8-tessera-2x-rtx3090`](qwen4-35b-a3b/rtx-3090/2x/exlr8-tessera) | experimental |
| [**Qwen4-35B-A3B**](qwen4-35b-a3b/rtx-4080/1x/exlr8-tessera) | 35B-A3B | 1× RTX 4080 (16 GB) | – | – | – | 131,072 | tessera | Tessera · EXLR8 k2, INT4 head, 128K FP8 KV (16 GB RTX) | [`qwen4-35b-a3b-exlr8-tessera-1x-rtx4080`](qwen4-35b-a3b/rtx-4080/1x/exlr8-tessera) | experimental |
| [**Qwen4-35B-A3B**](qwen4-35b-a3b/rtx-5090/1x/exlr8-small-tessera) | 35B-A3B | 1× RTX 5090 | 711.3 | 958.3 | 9,880 | 163,840 | tessera | Tessera · EXLR8 k4 Small PLE, MXFP8, DFlash2, 160K FP8 KV (32 GB RTX) | [`qwen4-35b-a3b-exlr8-small-tessera-1x-rtx5090`](qwen4-35b-a3b/rtx-5090/1x/exlr8-small-tessera) | stable |
| [**Qwen4-35B-A3B**](qwen4-35b-a3b/rtx-5090/1x/exlr8-tessera) | 35B-A3B | 1× RTX 5090 | 694.2 | 972.9 | 9,911 | 163,840 | tessera | Tessera · EXLR8 k4, MXFP8, DFlash2, 160K FP8 KV (32 GB RTX) | [`qwen4-35b-a3b-exlr8-tessera-1x-rtx5090`](qwen4-35b-a3b/rtx-5090/1x/exlr8-tessera) | stable |
| [**Qwen4-35B-A3B**](qwen4-35b-a3b/rtx-pro-6000/1x/bf16-tessera) | 35B-A3B | 1× RTX PRO 6000 Blackwell (96 GB) | 511.2 | 534.6 (184.8/s) | 8,275 | 1,048,576 | tessera | Tessera · MXFP8 (Dense + 3D MoE + Head), DFlash2, 4.0M FP8 KV | [`qwen4-35b-a3b-bf16-tessera-1x-rtx-pro-6000`](qwen4-35b-a3b/rtx-pro-6000/1x/bf16-tessera) | stable |
| [**Qwen4-35B-A3B**](qwen4-35b-a3b/rtx-pro-6000/1x/exlr8-tessera) | 35B-A3B | 1× RTX PRO 6000 Blackwell (96 GB) | 690.3 | 789.2 (306.8/s) | 9,120 | 1,048,576 | tessera | Tessera · EXLR8 k4, MXFP8, DFlash2, 5.5M FP8 KV (96 GB RTX PRO) | [`qwen4-35b-a3b-exlr8-tessera-1x-rtx-pro-6000`](qwen4-35b-a3b/rtx-pro-6000/1x/exlr8-tessera) | stable |
| [**Qwen4-35B-A3B**](qwen4-35b-a3b/rtx-pro-6000/1x/fp8-tessera) | 35B-A3B | 1× RTX PRO 6000 Blackwell (96 GB) | 541.8 | 598.6 (196.1/s) | 7,347 | 1,048,576 | tessera | Tessera · FP8→BF16 Dense + MXFP8 MoE (56 GB / 20 GB FP8 PLE), DFlash2, 4.0M FP8 KV | [`qwen4-35b-a3b-fp8-tessera-1x-rtx-pro-6000`](qwen4-35b-a3b/rtx-pro-6000/1x/fp8-tessera) | stable |
| [**Qwen4-35B-A3B**](qwen4-35b-a3b/strix-halo/1x/exlr8-tessera) | 35B-A3B | 1× Strix Halo (Ryzen AI Max+ 395) | – | – | – | 1,048,576 | tessera | Tessera ROCm · EXLR8 k4, INT4 head, 2M FP8 KV, DFlash2 | [`qwen4-35b-a3b-exlr8-tessera-1x-strix-halo`](qwen4-35b-a3b/strix-halo/1x/exlr8-tessera) | experimental |
| [**Qwen4-35B-A3B**](qwen4-35b-a3b/v100/4x/exlr8-tessera) | 35B-A3B | 4× V100-SXM2 (32 GB) | 106 (prose) | – | 2,823.7 (3,030) | 8,192 | tessera | Tessera · EXLR8 k4, INT4 head, FP8 KV, MTP-1, 8K ctx (4× 32 GB V100) | [`qwen4-35b-a3b-exlr8-tessera-4x-v100`](qwen4-35b-a3b/v100/4x/exlr8-tessera) | experimental |
| [**Sage-S2.1-Flash**](sage-s2.1-flash/dgx-spark/2x/exlr8-gr8) | 320B-A18B | 2× DGX Spark (GB10) | 55.1 | 79.8 | 1,832 | 262,144 | gr8 v1.2.0 | exlr8 k4, int4 KV | [`sage-s2.1-flash-exlr8-2x-spark`](sage-s2.1-flash/dgx-spark/2x/exlr8-gr8) | stable |
| [**Sage-S2.1-Flash**](sage-s2.1-flash/dgx-spark/4x/exlr8-gr8) | 320B-A18B | 4× DGX Spark (GB10) | 88 | 127.5 | 2,999 | 262,144 | gr8 v1.2.0 | exlr8 k4, int4 KV | [`sage-s2.1-flash-exlr8-4x-spark`](sage-s2.1-flash/dgx-spark/4x/exlr8-gr8) | stable |
| [**Step-5 Preview**](step-5-preview/dgx-spark/4x/nvfp4-vllm) | 600B-A27B | 4× DGX Spark (GB10) | 27.9 | 62.9 (16.3/s) | 1,317.1 | 589,824 | vllm | NVFP4, staged FP8 KV, MTP3, 576K context | [`step5-tp4-gb10-recipe`](step-5-preview/dgx-spark/4x/nvfp4-vllm) | experimental |
| [**YOLO26s-Pose**](yolo26s-pose/cpu-arm64/1x/fp32-tessera) | 10.4M | 1× ARM64 CPU (NEON) | 5.4 img/s (186.7 ms) | 5.7 img/s (C2) | – | – | tessera | Tessera CPU ARM64 · FP32, 640px | [`yolo26s-pose-fp32-tessera-1x-cpu-arm64`](yolo26s-pose/cpu-arm64/1x/fp32-tessera) | stable |
| [**YOLO26s-Pose**](yolo26s-pose/cpu-x86-64/1x/fp32-tessera) | 10.4M | 1× x86-64 CPU (AVX2 / AVX-512) | 30.5 img/s (32.2 ms) | 33.4 img/s (C2) | – | – | tessera | Tessera CPU x86-64 · FP32, 640px | [`yolo26s-pose-fp32-tessera-1x-cpu-x86-64`](yolo26s-pose/cpu-x86-64/1x/fp32-tessera) | stable |
| [**YOLO26s-Pose**](yolo26s-pose/dgx-spark/1x/fp16-tessera) | 10.4M | 1× DGX Spark (GB10) | 81.9 img/s (10.3 ms) | 217.5 img/s (17 ms) | – | – | tessera | Tessera CUDA · FP16 weights + FP16 activations, 640px | [`yolo26s-pose-fp16-tessera-1x-spark`](yolo26s-pose/dgx-spark/1x/fp16-tessera) | stable |
| [**YOLO26s-Pose**](yolo26s-pose/mac-studio/1x/fp16-tessera) | 10.4M | 1× Mac Studio (Apple Silicon) | 57 img/s (13.7 ms) | 132 img/s (29.5 ms) | – | – | tessera | Tessera Metal · FP16 weights + FP16 activations, 640px | [`yolo26s-pose-fp16-tessera-1x-mac-studio`](yolo26s-pose/mac-studio/1x/fp16-tessera) | stable |
| [**YOLO26s-Pose**](yolo26s-pose/rtx-2080/1x/fp16-tessera) | 10.4M | 1× RTX 2080 | 84.6 img/s (11.6 ms) | 151.5 img/s (25.3 ms) | – | – | tessera | Tessera CUDA · FP16 weights + FP16 activations, 640px | [`yolo26s-pose-fp16-tessera-1x-rtx2080`](yolo26s-pose/rtx-2080/1x/fp16-tessera) | stable |
| [**YOLO26s-Pose**](yolo26s-pose/strix-halo/1x/fp16-tessera) | 10.4M | 1× Strix Halo (Ryzen AI Max+ 395) | 119.1 img/s (8.2 ms) | 231.8 img/s (16.4 ms) | – | – | tessera | Tessera ROCm · FP16 weights + FP16 activations, 640px | [`yolo26s-pose-fp16-tessera-1x-strix-halo`](yolo26s-pose/strix-halo/1x/fp16-tessera) | stable |
| [**YOLOE-26L**](yoloe-26l/cpu-arm64/1x/fp32-tessera) | 25M+63M | 1× ARM64 CPU (NEON) | 2 img/s (496.7 ms) | 2 img/s (C2) | – | – | tessera | Tessera CPU ARM64 · FP32, 640px | [`yoloe-26l-fp32-tessera-1x-cpu-arm64`](yoloe-26l/cpu-arm64/1x/fp32-tessera) | stable |
| [**YOLOE-26L**](yoloe-26l/cpu-x86-64/1x/fp32-tessera) | 25M+63M | 1× x86-64 CPU (AVX2 / AVX-512) | 12.1 img/s (82.1 ms) | 12.4 img/s (C2) | – | – | tessera | Tessera CPU x86-64 · FP32, 640px | [`yoloe-26l-fp32-tessera-1x-cpu-x86-64`](yoloe-26l/cpu-x86-64/1x/fp32-tessera) | stable |
| [**YOLOE-26L**](yoloe-26l/dgx-spark/1x/fp16-tessera) | 25M+63M | 1× DGX Spark (GB10) | 51.3 img/s (19 ms) | 132.4 img/s (25.4 ms) | – | – | tessera | Tessera CUDA · FP16 weights + FP16 activations, 640px | [`yoloe-26l-fp16-tessera-1x-spark`](yoloe-26l/dgx-spark/1x/fp16-tessera) | stable |
| [**YOLOE-26L**](yoloe-26l/mac-studio/1x/fp16-tessera) | 25M+63M | 1× Mac Studio (Apple Silicon) | 40.7 img/s (24.5 ms) | 52.1 img/s (75.7 ms) | – | – | tessera | Tessera Metal · FP16 weights + FP16 activations, 640px | [`yoloe-26l-fp16-tessera-1x-mac-studio`](yoloe-26l/mac-studio/1x/fp16-tessera) | stable |
| [**YOLOE-26L**](yoloe-26l/rtx-2080/1x/fp16-tessera) | 25M+63M | 1× RTX 2080 | 58.9 img/s (16.9 ms) | 88.8 img/s (43.1 ms) | – | – | tessera | Tessera CUDA · FP16 weights + FP16 activations, 640px | [`yoloe-26l-fp16-tessera-1x-rtx2080`](yoloe-26l/rtx-2080/1x/fp16-tessera) | stable |
| [**YOLOE-26L**](yoloe-26l/strix-halo/1x/fp16-tessera) | 25M+63M | 1× Strix Halo (Ryzen AI Max+ 395) | 67.3 img/s (14.9 ms) | 112.4 img/s (34.9 ms) | – | – | tessera | Tessera ROCm · FP16 weights + FP16 activations, 640px | [`yoloe-26l-fp16-tessera-1x-strix-halo`](yoloe-26l/strix-halo/1x/fp16-tessera) | stable |

<!-- recipes:index:end -->

## Layout

Each recipe is a folder `<model>/<hardware>/<count>x/<variant>/`:

| Level | What | Examples |
|---|---|---|
| model | the upstream model, lowercased | `glm-5.3`, `glm-5.3-flash`, `deepseek-v4.1-flash` |
| hardware | a key of [`hardware.json`](hardware.json) | `dgx-spark` (DGX Spark, ASUS GX10: any GB10), `rtx-5090` |
| count | boxes or GPUs of the default config | `1x` … `6x` |
| variant | `<quant>[-<tag>]-<engine>` | `exlr8-gr8`, `exlr8-k4-gr8`, `nvfp4-vllm` |

A recipe that runs at several sizes lives under its default size; the others are configs in its `kindling.json`, shown
as tabs on its card. Every recipe also has a stable `id` (its old repo name for recipes that had one), used for the
CLI and its tags `<id>/<name>`.

Root files:

| Path | |
|---|---|
| [`index.json`](index.json) | generated: every recipe's `kindling.json` with its path, id, hardware, status and last-change date. The site reads it. |
| [`hardware.json`](hardware.json) | hardware slugs and their display names |
| [`managed.json`](managed.json) | the folders Kindling generates; only the release bot changes them ([CONTRIBUTING](CONTRIBUTING.md#managed-recipes)) |
| [`models.json`](models.json) | model slugs and their parameter sizes for the scoreboard |
| [`schema/`](schema/) | `kindling.v1.json` (a recipe) and `index.v1.json` |
| [`tools/`](tools/) | the index builder, the pin checker, the recipe linter, the card drawer, the repo adopter |
| [`cli/`](cli/) | `@kindlingai/recipe`, the npx tool |

## Adding a recipe

Add a folder at its path with a `kindling.json` ([schema](schema/kindling.v1.json)) and open a pull request. CI
validates it and shows the tables it would produce; after the merge a bot commit updates `index.json` and the tables
above, and the site shows the card within about ten minutes. Nothing else changes: no site PR, no new repo. Folders
listed in `managed.json` are generated and are not edited by hand.
[CONTRIBUTING.md](CONTRIBUTING.md) has the details (pins, tags, adopting an existing repo).

## License

MIT ([LICENSE](LICENSE)), except folders with their own LICENSE.
