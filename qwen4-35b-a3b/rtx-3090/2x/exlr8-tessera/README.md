# Qwen4-35B-A3B EXLR8 k4 on 2× RTX 3090 (24 GB, TP=2)

![Recipe Card](docs/card.png)

Native tensor-parallel (`TP=2`) CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, auto host-RAM PLE n-gram table, BF16 vision tower, and native MTP drafter) in calibrated **EXLR8** (`mul1` codebook) across **two 24 GB NVIDIA RTX 3090s** linked by NVLink P2P, with [Tessera](https://github.com/kindlingai/tessera) (`>=0.6.6`). The 4 bpw **`k4`** manifest fits an **`8K` (`8192`)** FP8 KV pool across `2` slots in **`14.2 GiB`** (GPU 1) + **`13.3 GiB`** (GPU 2) with **MTP-1**, and the 40.96 GB BF16 PLE stays in host RAM (`min_host_gib = 56.0` auto-selects Full PLE on `>=64 GB` hosts; Small `10.56 GB` `nf4_row` PLE on 16-48 GB hosts).

## Results

Measured `2026-12-07` live on a 2× NVIDIA GeForce RTX 3090 node (`24,576 MiB` each, Ampere `sm_86`, NVLink P2P `25.00 GB/s`, `250 W` power limit) with Tessera `6c26fe26` (branch build `feat/qwen4-mtp-tp-shard`, parent `3e6f077e`) on the local `qwen4-35b-a3b-exlr8-k4` snapshot (`sha256sum -c SHA256SUMS` OK; Full `40.96 GB` BF16 PLE in host RAM), `--manifest k4 --kv-dtype fp8 --max-model-len 8192 --slots 2`, two ranks (`--rank 0/1 --peers 127.0.0.1:9200,127.0.0.1:9201`), all-reduce over GPU P2P, single stream, temp `0`, streaming, warm runs (second run onward):

- **Default (`k4`, MTP-1, `8K` FP8 KV / `2` slots):** **`5,539.3 tok/s`** prefill at `3,030` prompt tokens, **`5,399.5 / 5,516.2 tok/s`** at `7,030`; **`192.1 / 197.3 tok/s`** decode on a `59`-token structured answer (primes), **`161.3 / 161.4 tok/s`** on a `512`-token essay, **`175.2 tok/s`** on a `512`-token counting answer. Live VRAM: **`14.2 GiB`** (GPU 1) + **`13.3 GiB`** (GPU 2). Speculative stats: primes `26` steps / `46` drafted / `33` accepted; essay `297` / `306` / `213`. MTP-1 costs ~`10%` prefill and buys **`+58%`** `TG 59` / **`+29%`** `TG 512` essay.
- **No MTP (`k4`, `8K` FP8 KV / `2` slots):** **`6,183.7 tok/s`** prefill at `3,030`, **`6,076.5 tok/s`** at `7,030`; **`121.6 / 123.9 tok/s`** decode on the `59`-token primes answer, **`125.0 / 125.4 tok/s`** on the `512`-token essay. Live VRAM: **`12.3 GiB`** (GPU 1) + **`11.5 GiB`** (GPU 2).
- **Production default (`k4`, MTP-4, `256K` context / `2` slots, `2026-12-09`):** one llama-benchy run of the `stan-dev__cmdstanpy-783` trace (`67,030` prompt tokens, `c1`, `0` warmup, greedy `temp 0` / `top_p 1.0`, cap `128`, `--no-cache`, latency-mode api): **`4,733 tok/s`** prefill, **`87.7 tok/s`** decode (peak `88.0`). Boot `64.9 s`; resident **`~17.9 GiB`** (GPU 1) + **`~17.1 GiB`** (GPU 2). Single run, mostly-cold path: the standard PP/TG shapes above were **not** re-measured at MTP-4 / 256K.
- **Correctness:** `List the first five prime numbers, comma separated. Then say DONE.` → `2, 3, 5, 7, 11\n\nDONE`, byte-identical to the V100 TP=2 result; speculative stats identical across platforms (`26 / 46 / 33`). Two concurrent requests (`2` slots) complete together.
- **Boot:** cold (empty kernel cache) `3 m 33 s`, warm (68 MB / 217 files) `22.5 s`; `loaded target + mtp (layer 40, depth 1, slots 2)` in `149.5 s` per rank. No `stays whole` and no replicated-embedding warning at TP=2.
- **Validation (`tesserax v0.6.6`, `2026-12-09`):** this recipe booted on the same node via `tesserax --recipe . serve` (two ranks, both GPUs visible): `sums over direct GPU P2P` (`25.00 GB/s`), `loaded target + mtp (layer 40, depth 1, slots 2)` in `198.8 s`, `ready` in `264.7 s` cold; `/v1/models` reports `qwen4-35b-a3b` / `max_model_len 8192`; the primes smoke `2, 3, 5, 7, 11 DONE` PASS (spec `28 / 46 / 31`).
- **Sizing (`tesserax v0.6.6 size`, RTX 3090):** `15,047,487,488 B` (`15.05 GB` / `14.01 GiB`) per rank (`weights 13,677,224,960 B` + `KV 226,757,632 B` + `scratch 1,143,504,896 B`), `fits: true`, `9.98 GB` headroom.

## Quickstart

1. Install **Tessera** `v0.6.6` or later on the box (`v0.6.6+` required for `min_host_gib` auto-selection, Small `nf4_row` PLE `@1466d791`, and `sampling_defaults = "model"`):

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Fetch this recipe and start one rank per GPU (`tesserax` downloads only the `k4` expert shards, shared `dense/`, `ple/`, and the `k4` manifest: `61.83 GB` Full PLE on `>=64 GB` host RAM, or `~31.4 GB` Small PLE on 16-48 GB host RAM):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-2x-rtx3090 && cd qwen4-35b-a3b-exlr8-tessera-2x-rtx3090
tesserax --recipe . fetch
```

```bash
# GPU 1 (rank 1):
TESSERA_DEVICE=1 tesserax --recipe . serve --rank 1 --peers 127.0.0.1:9200,127.0.0.1:9201

# GPU 0 (rank 0, serves the OpenAI API on :8100):
TESSERA_DEVICE=0 tesserax --recipe . serve --host 0.0.0.0 --port 8100 --rank 0 --peers 127.0.0.1:9200,127.0.0.1:9201
```

3. Send a test chat completion:

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "List the first five prime numbers, comma separated. Then say DONE."}],
  "max_tokens": 64,
  "temperature": 0
}'
```

## What you need

- **2× NVIDIA RTX 3090 (24 GB each)** linked by NVLink P2P (Ampere `sm_86`); the recipe runs `TP=2`, one rank per GPU.
- **~62 GB (~58 GiB)** free local NVMe for the EXLR8 `k4` weights including the `40.96 GB` BF16 PLE (or `~32 GB` with `--profile small`).
- **>=56 GiB host RAM** for the Full BF16 PLE (test host: `93 GB`); 16-48 GB hosts get the Small `nf4_row` PLE.
- **Tessera** `>=0.6.6` (`kindlingai/tessera`).

## Settings

`tesserax --recipe . serve` reads [recipe.toml](recipe.toml); the active lines are the exact settings the Results numbers were measured with.

| Setting | Value | Purpose |
|---|---|---|
| `manifest` | `k4` | EXLR8 `4.00 bpw` routed experts |
| `head_dtype` | model default (`int4_g32`) | INT4 group-32 language-model head |
| `kv_dtype` | `fp8` | FP8 KV pool |
| `max_model_len` | `8192` | `8K` context per request |
| `slots` | `2` | Two concurrent requests sharing the KV pool |
| `mtp` | `1` | Native MTP-1 speculative decoding (measured default) |
| `sampling_defaults` | `model` | Model sampling defaults when a request omits them (`T=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`) |
| `[lower].compute` | `bf16` | BF16 operand compute on Ampere Tensor Cores |
| `[profile.full]` | `min_host_gib = 56.0` | Auto-selects Full `40.96 GB` BF16 PLE `@161790ba` on `>=64 GB` hosts |
| `[profile.small]` | `--profile small` | Small `10.56 GB` `nf4_row` PLE `@1466d791` (requires `>=0.6.6`) |

For the production default (`MTP-4`, `256K` context), pass `--mtp 4 --max-model-len 262144` on both ranks; only the stanpy c1 trace is measured at that config (see Results).

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores a large Layer-1 Per-Layer Embedding (PLE) n-gram table in host RAM / SSD (outside GPU VRAM). Two pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` trade host RAM and disk footprint against a small KL delta with `0 B` GPU VRAM change:

| Variant | Pinned revision | PLE table size (disk & host RAM) | Delta vs Full | GPU VRAM delta | Paired weights-bundle KL vs BF16 (`k4`) | Min `tesserax` |
|---|---|---:|---:|---:|---|---|
| **Full PLE (BF16)** | `@161790ba` (`main`) | `40.96 GB` (`38.15 GiB`) | baseline | `0 B` | WikiText `0.03335`, H2H `0.06138`, Final `0.10810` | `>=0.6.4` |
| **Small PLE (`nf4_row`)** | `@1466d791` (`small`) | `10.56 GB` (`9.83 GiB`) | **`-30.40 GB` (`-74.2%`)** | **`0 B`** | WikiText `0.03688` (`+0.00353`), H2H `0.06840` (`+0.00702`), Final `0.11736` (`+0.00926`) | `>=0.6.6` |

This 2×3090 recipe defaults to **Full PLE (`@161790ba`)** on hosts with `>=56 GiB` RAM. To save `30.40 GB` of NVMe and host RAM per node, pass `--profile small` on both ranks (requires `tesserax >=0.6.6`):

```bash
TESSERA_DEVICE=0 tesserax --recipe . --profile small serve --host 0.0.0.0 --port 8100 --rank 0 --peers 127.0.0.1:9200,127.0.0.1:9201
```

## Other sizes

- **Single 24 GB RTX GPU (`k3`, 256K):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../1x/exlr8-tessera/README.md)
- **Single 32 GB RTX GPU (`k4`, 256K + MTP-4):** [1× RTX 5090 (32 GB) EXLR8 `k4`](../../../rtx-5090/1x/exlr8-tessera/README.md)
- **DGX Spark:** [1× DGX Spark (`k4`, 2M FP8 KV, 8 slots)](../../../dgx-spark/1x/exlr8-tessera/README.md), [2× DGX Spark TP=2 (`k4`, MTP-3, 4M FP8 KV)](../../../dgx-spark/2x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-2x-rtx3090` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.6` (required for `min_host_gib` auto-selection, Small `nf4_row` PLE `@1466d791`, single-file v4 `.safetensors` manifests, and `sampling_defaults = "model"`; `tessera.bytes` sized on `v0.6.6` `ea686aa67400fc4b26d9cf547b2e05e7946ea582`)
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`161790ba2d977a2e954fbef3b63a50f693418761` auto-selected Full BF16 PLE on `>=64 GB` host RAM; `1466d79114ed2ba5f14226b1fa79220a3531eaf7` auto-selected Small `nf4_row` PLE on 16-48 GB host RAM; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
