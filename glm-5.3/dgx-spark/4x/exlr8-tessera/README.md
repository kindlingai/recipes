# GLM-5.3 on 4× DGX Spark (Tessera · EXLR8 bit387 · TP=4)

![Recipe Card](docs/card.png)

Native multi-node inference for **GLM-5.3** in **EXLR8 `bit387`** on **four NVIDIA DGX Sparks (GB10)** with [Tessera](https://github.com/kindlingai/tessera) `>=0.6.12`. All 78 layers run tensor-parallel (`TP=4`) over dual-rail ConnectX-7 RoCEv2 (`arx`) with pure FP8 KV cache (`163,840` pooled tokens across `8` concurrent slots) and FP8 collective wire format. The recipe bundles the **KFly** speculative drafter (`kindlingai/glm-5.3-kfly`) with automatic target-vocab pairing and the **GLM-5.3 vision encoder** (`kindlingai/glm-5.3-vision`).

## Results

Measured on four NVIDIA DGX Sparks over dual-rail ConnectX-7 RoCEv2 with Tessera `>=0.6.12`, booted directly from this `recipe.toml` with zero custom environment variables.

- **Decode (`C=1`, KFly speculative):** **`44.6 tok/s`** code (`47.6 tok/s` peak) · **`37.2 tok/s`** prose · **`59.7 tok/s`** structured (`60.3 tok/s` peak) · **`99.5 tok/s`** counting (`101.8 tok/s` peak).
- **Concurrency (aggregate, 256 tok/stream):** `46.3 tok/s` at `C=1` · `50.0 tok/s` at `C=2` · `69.7 tok/s` at `C=4` · **`85.2 tok/s`** at `C=8`.
- **Cold prefill:** **`1,750.3 tok/s`** at 8K (`1,780.7 tok/s` peak, cached TTFT `0.067s`) · **`1,488.2 tok/s`** at 32K (cached TTFT `0.060s`) · **`1,365.6 tok/s`** at 128K (cached TTFT `0.209s`, 128K needle `AURORA-5183-COBALT` pass).
- **Multimodal vision:** `3/3` RGB classification smoke pass (`283–339 ms`).
- **Memory:** `10.07–11.46 GiB` free per Spark after boot; **`7.45 GiB`** lowest free memory across all four Sparks under 128K prefill and `C=8` load.

## Quickstart

1. On **each** of the four DGX Sparks, install official **Tessera** `v0.6.12` or later:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Start one rank per node directly from the Kindling recipe index. All manifest, precision, KV, wire, kernel shape, drafter, vision, and sampling settings come from `recipe.toml`, so you pass only your cluster topology:

```bash
# Nodes 2, 3 and 4: --rank 1, 2 and 3
tesserax --recipe kindling:glm-5.3:4x serve --rank <1|2|3> \
  --peers <IP0>:29500,<IP1>:29500,<IP2>:29500,<IP3>:29500 \
  --verbs <HCA0>:<GID>,<HCA1>:<GID>

# Node 1 (rank 0) serves the OpenAI-compatible API
tesserax --recipe kindling:glm-5.3:4x serve --rank 0 --host 0.0.0.0 --port 8100 \
  --peers <IP0>:29500,<IP1>:29500,<IP2>:29500,<IP3>:29500 \
  --verbs <HCA0>:<GID>,<HCA1>:<GID>
```

3. Send a test chat completion to rank 0 (omitted sampling parameters inherit `temperature=1.0, top_p=0.95` via `sampling_defaults = "model"`):

```bash
curl -sf http://127.0.0.1:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "glm-5.3",
  "messages": [{"role": "user", "content": "Say hello."}],
  "max_tokens": 32
}'
```

## What you need

- **4× NVIDIA DGX Spark (GB10, 128 GB unified memory)** connected over RoCEv2 (ConnectX-7).
- **Tessera** `>=0.6.12` on every node.
- The pinned base weights (`kindlingai/glm-5.3-exlr8-k2-k3-k4`), KFly drafter (`kindlingai/glm-5.3-kfly`), and vision tower (`kindlingai/glm-5.3-vision`) download automatically on first start (or run `tesserax --recipe kindling:glm-5.3:4x fetch` first).

## Settings

| `recipe.toml` key | Value | Purpose |
|---|---|---|
| `manifest` | `bit387` | EXLR8 3.87-bit width profile |
| `moe` / `sums` | `tp` / `arx` | Tensor-parallel MoE with RoCEv2 ARX collectives |
| `sum_wire` | `fp8` | FP8 collective wire format over RoCEv2 |
| `kv_dtype` | `fp8` | FP8 KV cache |
| `max_model_len` | `163840` | Up to 160K context per request |
| `kv_cache_tokens` | `163840` | 160K pooled FP8 KV cache (`7.80 GB` per node) |
| `slots` | `8` | Up to 8 concurrent continuous-batched requests |
| `max_batch_rows` | `8192` | Prefill chunk size |
| `reuse_prefix` | `true` | Reuses shared prompt prefixes across requests |
| `sampling_defaults` | `model` | Applies `[config."generation_config.json"]` (`temperature=1.0, top_p=0.95`) when omitted |
| `[weights].extra` | `draft` + `vision_path` | Automatically fetches KFly drafter and GLM-5.3 vision encoder |
| `[config."draft/config.json".target_vocab]` | pinned SHA-256 pair | Automatically overlays the drafter's target vocabulary shard against the unmodified base checkpoint |
| `shape` | 5 GB10 `mx8_f16` / `fp8_q` knobs | Enables FP8-Q MLA and MXFP8-F16 trellis prefill kernels on GB10 (`sm_121`) |

## Other sizes

See sibling GLM-5.3 DGX Spark recipes in `glm-5.3/dgx-spark/` for 2×, 3×, 4× (`gr8`), 5×, and 6× clusters. This `exlr8-tessera` recipe targets 4× 128 GB DGX Sparks (`~105 GiB` per node) and does not run on fewer nodes.

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `glm-5.3-exlr8-tessera-4x-spark` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.12`
- Weights: [kindlingai/glm-5.3-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-exlr8-k2-k3-k4) (`8e56f83ceae3a35cc465c544f5fbaf71e8a6c789`)
- Drafter: [kindlingai/glm-5.3-kfly](https://huggingface.co/kindlingai/glm-5.3-kfly) (`6392786fb596d94af7b4241b1d969dc74f10313b`)
- Vision: [kindlingai/glm-5.3-vision](https://huggingface.co/kindlingai/glm-5.3-vision) (`e480535d39975357ccbb7a4398707363ca4b0c5a`)

## License

Recipe files use the repository's MIT license. Model weights remain subject to their upstream license.
