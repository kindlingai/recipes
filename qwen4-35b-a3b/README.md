# Qwen4-35B-A3B — Kindling Recipes

![Qwen4-35B-A3B Recipe Card](dgx-spark/2x/exlr8-tessera/docs/card.png)

Verified inference recipes for **Qwen4-35B-A3B** across supported hardware. Every recipe pins the engine version, Hugging Face weights, and tested launch flags — **model weights download automatically on first launch**.

## Model & Weight Downloads (Hugging Face)

- **Weights:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **Draft:** [`kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4`](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4)
- **Weights:** [`kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4`](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4)
- **Weights:** [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)

## Available Recipes

| Hardware | Engine | C1 Decode (tok/s) | C4 Decode (tok/s) | Build / Notes | Recipe |
|---|---|---:|---:|---|---|
| **1x DGX Spark (GB10)** | tessera | 141.6 | 162.5 | MXFP8 (Dense + 3D MoE + Head) · DFlash2 · 3.0M FP8 KV · 16 slots | [`qwen4-35b-a3b-bf16-tessera-1x-spark`](dgx-spark/1x/bf16-tessera/README.md) |
| **1x DGX Spark (GB10)** | tessera | 69.9 | 163.9 | 1x DGX Spark / bit555 + MXFP8 / BF16 KV (16 slots, 1M ctx) / MTP-3 | [`qwen4-35b-a3b-exlr8-tessera-1x-spark`](dgx-spark/1x/exlr8-tessera/README.md) |
| **1x DGX Spark (GB10)** | tessera | 117.7 | 138.1 | FP8→MXFP8 (3D MoE + Head) · DFlash2 · 4.0M FP8 KV · 16 slots | [`qwen4-35b-a3b-fp8-tessera-1x-spark`](dgx-spark/1x/fp8-tessera/README.md) |
| **2x DGX Spark (GB10)** | tessera | 233.6 | 285.2 | TP=2 · EXLR8 k4 · Native Q8_0 · DFlash2 · 6M FP8 KV · 16 slots | [`qwen4-35b-a3b-exlr8-tessera-2x-spark`](dgx-spark/2x/exlr8-tessera/README.md) |
| **1x Apple Silicon Mac (16 GB)** | tessera | 35.8 | — | Metal · EXLR8 k2 · INT4_G32 dense · 64K FP8 KV · 2 slots (text-only) | [`qwen4-35b-a3b-exlr8-tessera-1x-mac-16gb`](mac-16gb/1x/exlr8-tessera/README.md) |
| **1x Mac mini (M4)** | tessera | 65.6 | — | Metal · EXLR8 bit275 · DFlash2 · 128K FP8 KV · 2 slots | [`qwen4-35b-a3b-exlr8-tessera-1x-mac-mini-m4`](mac-mini-m4/1x/exlr8-tessera/README.md) |
| **1x Mac mini (M4 Pro)** | tessera | 34.5 | 81.8 | Metal · EXLR8 k3 · 256K FP8 KV · 4 slots | [`qwen4-35b-a3b-exlr8-tessera-1x-mac-mini-m4-pro`](mac-mini-m4-pro/1x/exlr8-tessera/README.md) |
| **1x Mac Studio (Apple Silicon)** | tessera | 248.6 | 277.6 | Metal 4 · Official BF16 (MXFP8 head) · DFlash2 Adaptive · 2M BF16 KV · 8 slots | [`qwen4-35b-a3b-bf16-tessera-1x-mac-studio`](mac-studio/1x/bf16-tessera/README.md) |
| **1x Mac Studio (Apple Silicon)** | tessera | 263.6 | 242.8 | Metal 4 · EXLR8 k4 (Q8_0 dense/head) · DFlash2 Adaptive · 2M BF16 KV · 8 slots | [`qwen4-35b-a3b-exlr8-tessera-1x-mac-studio`](mac-studio/1x/exlr8-tessera/README.md) |
| **1x RTX 3090 (24 GB)** | tessera | 199.6 | 178.3 | EXLR8 bit250 · INT4 head · MTP-2 · 256K FP8 KV · 4 slots | [`qwen4-35b-a3b-exlr8-tessera-1x-rtx3090`](rtx-3090/1x/exlr8-tessera/README.md) |
| **2x RTX 3090 (24 GB)** | tessera | 161.3 | — | TP=2 · EXLR8 k4 · MTP-1 · 8K ctx · 2 slots | [`qwen4-35b-a3b-exlr8-tessera-2x-rtx3090`](rtx-3090/2x/exlr8-tessera/README.md) |
| **1x RTX 4080 (16 GB)** | tessera | — | — | EXLR8 k2 · INT4 head · 128K FP8 KV · 1 slot | [`qwen4-35b-a3b-exlr8-tessera-1x-rtx4080`](rtx-4080/1x/exlr8-tessera/README.md) |
| **1x RTX 5090 (32 GB)** | tessera | 711.3 | 958.3 | EXLR8 k4 Small PLE · MXFP8 · DFlash2 · 160K FP8 KV | [`qwen4-35b-a3b-exlr8-small-tessera-1x-rtx5090`](rtx-5090/1x/exlr8-small-tessera/README.md) |
| **1x RTX 5090 (32 GB)** | tessera | 205.3 | 419.2 | 1x RTX 5090 / k4 + MXINT8 + Q8_0 / FP8 KV (4x160K) / MTP-3 | [`qwen4-35b-a3b-exlr8-tessera-1x-rtx5090`](rtx-5090/1x/exlr8-tessera/README.md) |
| **1x RTX PRO 6000 Blackwell (96 GB)** | tessera | 579.4 | 693.2 | MXFP8 (Dense + 3D MoE + Head) · DFlash2 · 4.0M FP8 KV · 16 slots | [`qwen4-35b-a3b-bf16-tessera-1x-rtx-pro-6000`](rtx-pro-6000/1x/bf16-tessera/README.md) |
| **1x RTX PRO 6000 Blackwell (96 GB)** | tessera | 734.5 | 848.8 | EXLR8 k4 · MXFP8 · DFlash2 · 5.25M FP8 KV · 16 slots | [`qwen4-35b-a3b-exlr8-tessera-1x-rtx-pro-6000`](rtx-pro-6000/1x/exlr8-tessera/README.md) |
| **1x RTX PRO 6000 Blackwell (96 GB)** | tessera | 502.8 | 605.3 | FP8→BF16 Dense + MXFP8 3D MoE/Head · DFlash2 · 4.0M FP8 KV · 16 slots | [`qwen4-35b-a3b-fp8-tessera-1x-rtx-pro-6000`](rtx-pro-6000/1x/fp8-tessera/README.md) |
| **1x Strix Halo (Ryzen AI Max+ 395)** | tessera | 52.4 | 134.5 | ROCm gfx1151 · EXLR8 k4 · Native Q8_0 · DFlash2 · 4M FP8 KV · 16 slots | [`qwen4-35b-a3b-exlr8-tessera-1x-strix-halo`](strix-halo/1x/exlr8-tessera/README.md) |
| **4x V100** | tessera | 106 | — | TP=4 · EXLR8 k4 · MTP-1 · 8K ctx · 2 slots | [`qwen4-35b-a3b-exlr8-tessera-4x-v100`](v100/4x/exlr8-tessera/README.md) |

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
cd recipes/qwen4-35b-a3b/dgx-spark/1x/exlr8-tessera
tesserax --recipe . serve --host 0.0.0.0 --port 8100 --served-model-name qwen4-35b-a3b
```

**Multi-node (2x DGX Spark (GB10) — full RoCEv2 flags in [`dgx-spark/2x/exlr8-tessera`](dgx-spark/2x/exlr8-tessera/README.md)):**

```bash
cd recipes/qwen4-35b-a3b/dgx-spark/2x/exlr8-tessera
# Worker node(s) (rank 1..N-1):
tesserax --recipe . serve --rank 1 --peers <NODE1_IP>:7340,<NODE2_IP>:7340 --verbs rocep1s0f0,roceP2p1s0f0
# Head node (rank 0 — serves OpenAI API on :8100):
tesserax --recipe . serve --host 0.0.0.0 --port 8100 --served-model-name qwen4-35b-a3b --rank 0 --peers <NODE1_IP>:7340,<NODE2_IP>:7340 --verbs rocep1s0f0,roceP2p1s0f0
```

### 3. Test the OpenAI-compatible endpoint

```bash
curl -s http://127.0.0.1:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a concise Python binary search."}],
  "max_tokens": 256
}'
```

## More

- Full scoreboard & all models: [kindlingai/recipes](../README.md)
- Engine source & releases: [kindlingai/tessera](https://github.com/kindlingai/tessera)
- Issues & support: [kindlingai/recipes/issues](https://github.com/kindlingai/recipes/issues)
