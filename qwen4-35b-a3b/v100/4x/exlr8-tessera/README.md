# Qwen4-35B-A3B EXLR8 k4 on 4× V100-SXM2 (32 GB) (TP=4)

![Recipe Card](docs/card.png)

Native tensor-parallel (`TP=4`) CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, auto host-RAM PLE n-gram table, BF16 vision tower, and native MTP drafter) in calibrated **EXLR8** (`mul1` codebook) across **four 32 GB NVIDIA Tesla V100-SXM2s** (`sm_70`, NVLink P2P), with [Tessera](https://github.com/kindlingai/tessera). The 4 bpw **`k4`** manifest fits an **`8K` (`8192`)** FP8 KV pool across `2` slots at **`9.4 GiB`** per rank with **MTP-1**, and the 40.96 GB BF16 PLE stays in host RAM (auto-selected on `>=56 GiB` hosts; Small `10.56 GB` `nf4_row` PLE on 16-48 GB hosts).

## Results

Measured `2026-12-07` live on a 4× NVIDIA Tesla V100-SXM2-32GB node (`32,768 MiB` each, `sm_70`, NVLink P2P `25.00 GB/s`, `300 W` power limit) with Tessera `6c26fe26` (branch build `feat/qwen4-mtp-tp-shard`, parent `3e6f077e`) on the local `qwen4-35b-a3b-exlr8-k4` snapshot (Full `40.96 GB` BF16 PLE in host RAM), `--manifest k4 --kv-dtype fp8 --max-model-len 8192 --slots 2`, four ranks (`--rank 0..3 --peers 127.0.0.1:9200..9203`), all-reduce over GPU P2P, single stream, temp `0`, streaming, warm runs (second run onward):

- **Default (`k4`, MTP-1, `8K` FP8 KV / `2` slots):** **`2,823.7 tok/s`** prefill at `3,030` prompt tokens, **`2,511.5 tok/s`** at `7,030`; **`123.2 tok/s`** decode on a `59`-token structured answer (primes), **`106.0 tok/s`** on a `512`-token essay, **`105.0 tok/s`** on a `512`-token counting answer. MTP-1 costs ~`41%` prefill vs no-MTP and buys **`+44%`** `TG 59` / **`+24%`** `TG 512` essay. Speculative stats: primes `26` steps / `46` drafted / `33` accepted; essay `292 / 304 / 218`.
- **No MTP (`k4`, `8K` FP8 KV / `2` slots):** **`4,526.9 tok/s`** prefill at `3,030`, **`4,549.0 tok/s`** at `7,030`; **`85.9 tok/s`** decode on the `59`-token primes answer, **`85.7 tok/s`** on the `512`-token essay, **`82.3 tok/s`** on counting.
- **Correctness:** `List the first five prime numbers, comma separated. Then say DONE.` → `2, 3, 5, 7, 11\n\nDONE`, byte-identical to the V100 TP=2 and 3090 TP=2 results; speculative stats identical across platforms (`26 / 46 / 33`).
- **Live VRAM (`2026-12-09`, `8K` ctx, MTP-1):** **`9.9 GiB`** (rank 0) + **`9.1 GiB`** (ranks 1-3).
- **Sizing (`tesserax size`, V100-SXM2-32GB, TP=4):** `10,043,280,896 B` (`10.04 GB` / `9.36 GiB`) per rank (`weights 8,630,141,952 B` + `KV 269,634,048 B` + `scratch 1,143,504,896 B`), fits with `21.5 GiB` headroom.
- **Validation (`2026-12-09`):** this recipe booted via `tesserax --recipe . serve` on the same node (four ranks, all GPUs visible, NVRTC container): health after `60 s` on the warm kernel cache, `sums over direct GPU P2P` (`25.00 GB/s`), `/v1/models` reports `qwen4-35b-a3b` / `max_model_len 8192`; the primes smoke `2, 3, 5, 7, 11 DONE` PASS (spec `28 / 46 / 31`).

## Quickstart

1. Install **Tessera** `v0.6.7` or later on the box (`>=0.6.7` required for the sm_70 kernels and the MTP TP shard — unreleased at recipe publication; this recipe was measured with the `6c26fe26` branch build):

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Fetch this recipe and start one rank per GPU (rank 0 serves the OpenAI API on `:8100`):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-4x-v100 && cd qwen4-35b-a3b-exlr8-tessera-4x-v100
tesserax --recipe . fetch
```

```bash
TESSERA_DEVICE=0 tesserax --recipe . serve --host 0.0.0.0 --port 8100 --rank 0 --peers 127.0.0.1:9200,127.0.0.1:9201,127.0.0.1:9202,127.0.0.1:9203
TESSERA_DEVICE=1 tesserax --recipe . serve --rank 1 --peers 127.0.0.1:9200,127.0.0.1:9201,127.0.0.1:9202,127.0.0.1:9203
TESSERA_DEVICE=2 tesserax --recipe . serve --rank 2 --peers 127.0.0.1:9200,127.0.0.1:9201,127.0.0.1:9202,127.0.0.1:9203
TESSERA_DEVICE=3 tesserax --recipe . serve --rank 3 --peers 127.0.0.1:9200,127.0.0.1:9201,127.0.0.1:9202,127.0.0.1:9203
```

3. Send a test chat completion:

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "List the first five prime numbers, comma separated. Then say DONE."}],
  "max_tokens": 160,
  "temperature": 0
}'
```

## What you need

- **4× NVIDIA Tesla V100-SXM2-32GB** (`sm_70`, NVLink P2P); the recipe runs `TP=4`, one rank per GPU.
- **~62 GB (~58 GiB)** free local NVMe for the EXLR8 `k4` weights including the `40.96 GB` BF16 PLE (or `~32 GB` with `--profile small`).
- **>=56 GiB host RAM** for the Full BF16 PLE; 16-48 GB hosts get the Small `nf4_row` PLE.
- **Tessera** `>=0.6.7` (`kindlingai/tessera`). A CUDA toolkit with NVRTC must be on the library path (the engine JIT-compiles the sm_70 kernels; a host without NVRTC falls back to host all-reduce and refuses to load).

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
| `[profile.full]` | `min_host_gib = 56.0` | Auto-selects Full `40.96 GB` BF16 PLE `@161790ba` on `>=56 GiB` hosts |
| `[profile.small]` | `--profile small` | Small `10.56 GB` `nf4_row` PLE `@1466d791` |

To run without the drafter (prefill-only workload), pass `--mtp` `auto`→omitted on all ranks (see `k4-nomtp-8k`).

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores a large Layer-1 Per-Layer Embedding (PLE) n-gram table in host RAM / SSD (outside GPU VRAM). Two pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` trade host RAM and disk footprint against a small KL delta with `0 B` GPU VRAM change:

| Variant | Pinned revision | PLE table size (disk & host RAM) | Delta vs Full | GPU VRAM delta | Paired weights-bundle KL vs BF16 (`k4`) | Min `tesserax` |
|---|---|---:|---:|---:|---|---|
| **Full PLE (BF16)** | `@161790ba` (`main`) | `40.96 GB` (`38.15 GiB`) | baseline | `0 B` | WikiText `0.03335`, H2H `0.06138`, Final `0.10810` | `>=0.6.4` |
| **Small PLE (`nf4_row`)** | `@1466d791` (`small`) | `10.56 GB` (`9.83 GiB`) | **`-30.40 GB` (`-74.2%`)** | **`0 B`** | WikiText `0.03688` (`+0.00353`), H2H `0.06840` (`+0.00702`), Final `0.11736` (`+0.00926`) | `>=0.6.6` |

This 4×V100 recipe auto-selects the variant from host RAM (`min_host_gib = 56.0`); pass `--profile small` on all ranks to force the Small PLE.

## Other sizes

- **Two 24 GB RTX 3090s:** [2× RTX 3090 (24 GB) EXLR8 `k4`](../../rtx-3090/2x/exlr8-tessera/README.md)
- **Single 24 GB RTX GPU (`k3`, 256K):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../../rtx-3090/1x/exlr8-tessera/README.md)
- **DGX Spark:** [1× DGX Spark (`k4`, 2M FP8 KV, 8 slots)](../../../dgx-spark/1x/exlr8-tessera/README.md), [2× DGX Spark TP=2 (`k4`, MTP-3, 4M FP8 KV)](../../../dgx-spark/2x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-4x-v100` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.7` (required for the sm_70 attention/linear kernels and the MTP TP shard; `tessera.bytes` sized on a V100-SXM2-32GB; measured with the `6c26fe26` branch build, `2026-12-07`)
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`161790ba2d977a2e954fbef3b63a50f693418761` auto-selected Full BF16 PLE on `>=56 GiB` host RAM; `1466d79114ed2ba5f14226b1fa79220a3531eaf7` auto-selected Small `nf4_row` PLE on 16-48 GB host RAM; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
