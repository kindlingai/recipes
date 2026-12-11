# Qwen4-35B-A3B EXLR8 bit250 + MTP-2 on 1× RTX 3090 (24 GB)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, auto host-RAM PLE n-gram table: 40.96 GB BF16 on >=64 GB host RAM or 10.56 GB `nf4_row` on 16-48 GB hosts, BF16 vision tower, and native MTP drafter) in calibrated **EXLR8** (`mul1` codebook) on **1× 24 GB NVIDIA RTX GPU** (RTX 3090, RTX 3090 Ti, or RTX 4090) with [Tessera](https://github.com/kindlingai/tessera). The 3 bpw **`k3`** default fits a full **`256K` (`262,144`)** pooled FP8 KV cache across `4` slots in **`21,376 MiB`** live VRAM (`+3.12 GiB` free on 24 GiB), while the 2.50 bpw **`bit250`** manifest fits **`256K` / `4` slots + native `--mtp 2`** in **`22,566 MiB`** live VRAM (`+1.96 GiB` free, **`199.6 tok/s`** code). The PLE table stays in host RAM or NVMe without occupying GPU VRAM (`min_host_gib = 56.0` auto-selects Full `40.96 GB` BF16 PLE on `>=64 GB` hosts and Small `10.56 GB` `nf4_row` PLE on 16-48 GB hosts).

## Results

Measured `2026-12-04` live on 1× NVIDIA GeForce RTX 3090 (`24,576 MiB` VRAM, Ampere `sm_86`, PCIe 4.0 x16, local NVMe, warm host PLE page cache) with Tessera `main` (including PRs `#1929`, `#1932`, `#1942`, `#1943`) on the historical `2026-12-04` snapshot of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4`, `--kv-dtype fp8 --head-dtype int4_g32 --dtype :operand=bf16 --max-batch-rows 1024`, greedy `temperature=0` (`17*23=391` parity PASS across all 4 configs):

- **Default 256K MTP-2 (`bit250`, `2.50 bpw`, `256K` FP8 KV / `4` slots + `--mtp 2 --spec-adaptive`):** **`199.6 tok/s`** code (`201.0` peak), **`181.3 tok/s`** prose (`183.1` peak), **`178.3 tok/s`** `C=4` aggregate, **`3,798 / 4,242 tok/s`** prefill (2K/32K), **`123.4 tok/s`** decode at 32K. Live VRAM: **`22,128 MiB`** idle / **`22,566 MiB`** post-32K (**`+1.96 GiB`** free; `tesserax v0.5.7 size`: `22.78 GB` / `21.21 GiB` discrete).
- **Optional `k3` (`--profile k3` / `--profile k3-small`, non-MTP, `256K` FP8 KV / `4` slots + `--reuse-prefix`):** **`126.3 tok/s`** code (`126.4` peak), **`126.4 tok/s`** prose (`126.5` peak), **`202.9 tok/s`** `C=4` aggregate, **`3,883 / 4,498 tok/s`** prefill (2K/32K), **`129.4 / 90.1 tok/s`** decode at 2K/32K. Live VRAM: **`21,190 MiB`** idle / **`21,376 MiB`** post-32K (**`+3.12 GiB`** free; `tesserax v0.5.7 size`: `21.80 GB` / `20.30 GiB` discrete).
- **Pure `k3` + `--mtp 2` (`128K` FP8 KV / `4` slots):** **`194.1 tok/s`** code (`198.7` peak), **`184.3 tok/s`** prose (`184.8` peak), **`165.4 tok/s`** `C=4` aggregate. Live VRAM: **`22,460 MiB`** idle / **`22,612 MiB`** post-32K (**`+1.92 GiB`** free; `tesserax v0.5.7 size`: `23.13 GB` / `21.54 GiB` discrete).
- **High-headroom `k2` + `--mtp 2` (`256K` FP8 KV / `4` slots):** **`200.6 tok/s`** code, **`155.4 tok/s`** prose (`156.5` peak), **`180.1 tok/s`** `C=4` aggregate, **`3,819 / 4,321 tok/s`** prefill (2K/32K), **`220.0 / 127.7 tok/s`** decode at 2K/32K. Live VRAM: **`20,206 MiB`** idle / **`20,652 MiB`** post-32K (**`+3.83 GiB`** free; `tesserax v0.5.7 size`: `20.76 GB` / `19.34 GiB` discrete).
- **Paired full-vocab BF16 KL (`64` rows, `102,291` pos, `V = 248,320`; historical `2026-12-04` baseline KL):**
  - `k3` default: **`mw-KL 0.0893`** (live RTX 3090 cross-check **`0.0888`**, `92.93%` top-1), WikiText-2 KL `0.0887`, PPL `7.226` (`+0.74%`). With 3090 serving flags (`--kv-dtype fp8 --head-dtype int4_g32 --dtype :operand=bf16`): **`mw-KL 0.0963`** (live RTX 3090 **`0.0953`**, `92.05%` top-1; `rows=1` decode `91.89%`), WikiText-2 KL `0.1079`, PPL `7.359` (`+2.59%`).
  - `bit250` default (`down=K3` all 40 layers, `gate/up=K3` top-10 layers `16, 21, 25, 27–33`, recovering `56.9%` of the K2-to-K3 WikiText-2 KL gap for `50%` of the bits): **`mw-KL 0.1725`** (`89.89%` top-1), WikiText-2 KL `0.1522`, PPL `7.395` (`+3.09%`). With 3090 flags: **`mw-KL 0.1793`** (`89.69%` top-1), WikiText-2 KL `0.1715`, PPL `7.538` (`+5.09%`).
  - `k2` default: **`mw-KL 0.2394`** (`87.89%` top-1), WikiText-2 KL `0.2359`, PPL `7.412` (`+3.33%`).
- **Verification (`@161790ba`, `2026-12-08` re-pin):** Re-pinned to `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4@161790ba2d977a2e954fbef3b63a50f693418761` (all 11 0.25-step EXLR8 v4 `.safetensors` manifests `2.00` to `4.50` bpw, `+0 B` extra GPU VRAM at load; weight-identical to the measured v4 snapshot; requires `tesserax >=0.6.4`; Small `@1466d791` requires `>=0.6.6`). HF weights-bundle KL vs BF16 (Q8_0 body/embed/head, BF16 decay/PLE; not measured on served `int4_g32`/`fp8` stack): `k3` WikiText `0.06917` (`89.67%`), H2H `0.08787` (`89.75%`), Final `0.16579` (`87.81%`); `bit250` WikiText `0.10982` (`86.79%`), H2H `0.12249` (`87.46%`), Final `0.24814` (`84.80%`); `k2` WikiText `0.17418` (`83.80%`), H2H `0.16832` (`85.06%`), Final `0.35148` (`81.93%`). `448/448` `SHA256SUMS`, live CUDA parity against the measured v4 snapshot, and stock Tessera `v0.6.4` load and greedy generation checks PASS on `@161790ba`. Live RTX 3090 speed/VRAM tables above reflect the historical `2026-12-04` run; marked `experimental` pending full `bench.py` (`structured`, 128K needle).

| Config | Manifest | Context / KV / Slots | Live VRAM (post-32K / free) | Code C=1 (med / pk) | Prose C=1 (med / pk) | Prefill 2K / 32K (tok/s) | C=4 agg (tok/s) |
|---|---|---|---:|---:|---:|---:|---:|
| `bit250-i4head-mtp2-256k-s4` (default) | `bit250` | 256K / 256K / 4 | 22,566 MiB (+1.96 GiB) | **199.6** / 201.0 | 181.3 / 183.1 | 3,798 / 4,242 | 178.3 |
| `k3-i4head-256k-fp8` (`--profile k3`) | `k3` | 256K / 256K / 4 | 21,376 MiB (+3.12 GiB) | 126.3 / 126.4 | 126.4 / 126.5 | 3,883 / **4,498** | **202.9** |
| `k3-i4head-mtp2-128k-s4` (`--mtp 2`) | `k3` | 128K / 128K / 4 | 22,612 MiB (+1.92 GiB) | **194.1** / 198.7 | 184.3 / 184.8 | – | 165.4 |
| `k2-i4head-mtp2-256k-s4` (`--mtp 2`) | `k2` | 256K / 256K / 4 | 20,652 MiB (+3.83 GiB) | **200.6** / 200.6 | 155.4 / 156.5 | 3,819 / 4,321 | 180.1 |

## Quickstart

1. Install **Tessera** `v0.6.6` or later (`v0.6.6+` required for `min_host_gib` auto-selection and Small `nf4_row` PLE `@1466d791`):

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Fetch this recipe and start the server (`tesserax` downloads only the `k3` expert shards, shared `dense/`, `ple/`, and the `k3` manifest: `61.83 GB` Full PLE on `>=64 GB` host RAM, or `~31.4 GB` Small PLE on 16-48 GB host RAM):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-rtx3090 && cd qwen4-35b-a3b-exlr8-tessera-1x-rtx3090
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

Or let Tessera select the 24 GB CUDA `k3` tier automatically from `kindlingai/recipes`:

```bash
tesserax --recipe kindling:qwen4-35b-a3b serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion:

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about local inference."}],
  "max_tokens": 128
}'
```

To download only `k3` manually and launch directly:

```bash
hf download kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4 \
  --revision 161790ba2d977a2e954fbef3b63a50f693418761 \
  --exclude "experts/*.k2.safetensors" \
  --exclude "experts/*.k4.safetensors" \
  --exclude "experts/*.k4p5.safetensors" \
  --local-dir ./Qwen4-35B-A3B-exlr8-k2-k3-k4

tesserax --model ./Qwen4-35B-A3B-exlr8-k2-k3-k4 serve \
  --host 0.0.0.0 --port 8100 \
  --served-model-name qwen4-35b-a3b \
  --manifest k3 \
  --head-dtype int4_g32 \
  --dtype :operand=bf16 \
  --kv-dtype fp8 \
  --max-model-len 262144 \
  --kv-cache-tokens 262144 \
  --slots 4 \
  --max-batch-rows 1024 \
  --reuse-prefix
```

## What you need

- **1× 24 GB NVIDIA RTX GPU** (RTX 3090, RTX 3090 Ti, or RTX 4090; Ampere `sm_86` or Ada `sm_89`)
- **16-48 GB host RAM** (auto-selects Small `10.56 GB` `nf4_row` PLE `@1466d791`) or **64 GB+ host RAM** (auto-selects Full `40.96 GB` BF16 PLE `@161790ba` via `min_host_gib = 56.0`)
- **~32 GB** free local NVMe for Small PLE (`~31.4 GB` via `tesserax --recipe`) or **~62 GB** for Full PLE (`61.83 GB` for `k3` + `dense/` + `ple/` + `k3` manifest; manual `hf download` above pulls all 11 manifests, `64.69 GB`; ~`68 GB` for `bit250` Full; `106.98 GB` for all 11 widths Full)
- **Tessera** `>=0.6.6` (required for `min_host_gib` auto-selection, Small `nf4_row` PLE, single-file v4 `.safetensors` manifests, and `sampling_defaults = "model"`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `bit250` | Default 2.50 bpw `mul1` routed experts that fit `256K` + `--mtp 2` on 24 GB; switch to `--profile k3` (`--manifest k3` without MTP) or `--manifest k2` for extra headroom |
| `--head-dtype` | `int4_g32` | Group-32 INT4 `lm_head` (`0.29 GB` vs `1.02 GB` BF16), faster and smaller than `mxfp8` on `sm_86` |
| `--dtype` | `:operand=bf16` | BF16 Tensor Core activations (`[lower] compute = "bf16"` in `recipe.toml`) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`~3.06 GiB` for 256K pooled tokens across 4 slots) |
| `--max-model-len` | `262144` | Full 256K context per request |
| `--kv-cache-tokens` | `262144` | Required with `--slots 4` at 256K so all 4 slots share one 256K paged FP8 KV pool (`22,566 MiB` live VRAM with MTP-2) |
| `--slots` | `4` | Up to 4 concurrent continuous-batched streams |
| `--max-batch-rows` | `1024` | Prefill chunk size |
| `--mtp` | `2` | Native 2-step MTP speculative decoding with `--spec-adaptive` (`199.6 tok/s` code, `181.3 tok/s` prose) |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots |

## Ampere and Ada flag notes

- **Always pass `--kv-cache-tokens` when using `--slots 4` at `256K` or `128K`.** Omitting `--kv-cache-tokens` attempts to reserve `4× max_model_len` tokens and exceeds 24 GiB VRAM.
- **Do not pass `--weight-dtype mxfp8` on Ampere (`sm_86`) or Ada (`sm_89`).** Native MXFP8 Tensor Cores require Blackwell (`sm_120+`). Keeping dense weights in BF16 is faster on RTX 3090 and RTX 4090.
- **Do not pass `--dtype :store=bf16` on Tessera `v0.5.7` with `< sm_120` GPUs.** On `v0.5.7`, `ptr_cast_bf16` requires `sm_120+` and crashes at startup on Ampere/Ada. [kindlingai/tessera#1927](https://github.com/kindlingai/tessera/pull/1927) fixes this on `main` (where `bit250` `256K / 4 slots + --mtp 2` with `--dtype :store=bf16` reaches `201.6` code / `200.1` prose tok/s in `22,480 MiB`).
- **Enabling native `--mtp 2` at full `256K` (`4` slots) on 24 GB:** Use **`--manifest bit250`** (`22,566 MiB` live VRAM, `+1.96 GiB` free, `199.6 tok/s` code; omit `--reuse-prefix`, which is inactive under `--mtp`):
  ```bash
  tesserax --recipe . serve --host 0.0.0.0 --port 8100 \
    --manifest bit250 --mtp 2 --spec-adaptive
  ```
  To stay on pure `k3` with `--mtp 2` (`22,612 MiB` live VRAM, `+1.92 GiB` free, `194.1 tok/s` code), use `128K`:
  ```bash
  tesserax --recipe . serve --host 0.0.0.0 --port 8100 \
    --max-model-len 131072 --kv-cache-tokens 131072 --mtp 2 --spec-adaptive
  ```
  For maximum headroom at `256K` / `4` slots + `--mtp 2` (`20,652 MiB` live VRAM, `+3.83 GiB` free, `200.6 tok/s` code), pass `--manifest k2 --mtp 2 --spec-adaptive`.

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores a large Layer-1 Per-Layer Embedding (PLE) n-gram table in host RAM / SSD (outside GPU VRAM). Two pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` trade host RAM and disk footprint against a small KL delta with `0 B` GPU VRAM change:

| Variant | Pinned revision | PLE table size (disk & host RAM) | Delta vs Full | GPU VRAM delta | Paired weights-bundle KL vs BF16 (`k4`) | Min `tesserax` |
|---|---|---:|---:|---:|---|---|
| **Full PLE (BF16)** | `@161790ba` (`main`) | `40.96 GB` (`38.15 GiB`) | baseline | `0 B` | WikiText `0.03335`, H2H `0.06138`, Final `0.10810` | `>=0.6.4` |
| **Small PLE (`nf4_row`)** | `@1466d791` (`small`) | `10.56 GB` (`9.83 GiB`) | **`-30.40 GB` (`-74.2%`)** | **`0 B`** | WikiText `0.03688` (`+0.00353`), H2H `0.06840` (`+0.00702`), Final `0.11736` (`+0.00926`) | `>=0.6.6` |

(Across `k4` and `k4.5` manifests, Small `nf4_row` PLE adds `+0.00353` to `+0.00407` WikiText KL, `+0.00702` to `+0.00902` H2H KL, and `+0.00926` to `+0.01350` held-out Final KL vs Full BF16 PLE.)

This recipe auto-selects by host RAM (`min_host_gib = 56.0` in `recipe.toml`): machines with `>=64 GB` host RAM automatically pick **`--profile full`** (`@161790ba`, `40.96 GB` BF16 PLE), while 16-48 GB hosts automatically pick **`--profile small`** (`@1466d791`, `10.56 GB` `nf4_row` PLE) to use less host RAM for the PLE table. Override explicitly with `--profile full` or `--profile small`. The Small default was not benchmarked on this hardware; the results above are Full PLE runs.

## Other sizes

- **16 GB RTX GPU (`k2`):** [1× RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md) (`15.91 GB` / `14.82 GiB`, 128K FP8 KV)
- **32 GB RTX GPU (`k4`):** [1× RTX 5090 (32 GB) EXLR8 `k4`](../../../rtx-5090/1x/exlr8-tessera/README.md) (`26.59 GB` / `24.77 GiB`, 256K FP8 KV + MTP-4)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`2M` FP8 KV, 8 slots, `58.5–85.5 tok/s`)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32–48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64–128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-rtx3090` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.6` (required for `min_host_gib` auto-selection, Small `nf4_row` PLE `@1466d791`, single-file v4 `.safetensors` manifests, and `sampling_defaults = "model"`; `tessera.bytes` sized on `v0.5.7` `21fe40bd`)
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`161790ba2d977a2e954fbef3b63a50f693418761` auto-selected Full BF16 PLE on `>=64 GB` host RAM; `1466d79114ed2ba5f14226b1fa79220a3531eaf7` auto-selected Small `nf4_row` PLE on 16-48 GB host RAM; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
