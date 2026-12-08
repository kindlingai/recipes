# Tencent Hy4-flash EXLR8 k4 on 1× Mac Studio (Apple Silicon)

![Recipe Card](docs/card.png)

Native Apple Silicon Metal 4 inference for **Tencent Hy4-flash** (220B-A12B hybrid 12-layer DSA + 30-layer SWA MoE, 512 routed experts top-16, 63.5B host-mmap Engram table, BF16 vision tower, built-in 5-layer DFly2 speculative drafter, and native 1M context) in calibrated **EXLR8 `k4`** (`pmcgx` codebook) sized for the **256 GB Mac Studio** (measured on Apple M5 Ultra) with [Tessera](https://github.com/kindlingai/tessera). The 4 bpw `k4` tier uses `94.50 GB` Metal device memory (`98.88 GB` RSS) at boot with dynamic paged **`4M` (`4× 1M`) pooled BF16 KV** (`1M` max context, `8` slots; `145.6 GiB` worst-case when all 4× 1M sessions are full, still keeping the `79 GiB` Engram table hot in 256 GB RAM).

## Results

Measured `2026-12-07` on **1× Mac Studio (Apple M5 Ultra, `applegpu_g17d`, 80-core GPU, Metal 4 `tensor_ops`, 256 GB unified / 240 GB working set, 1,228 GB/s)** with Tessera (`main` `5a746cc0`) and `kindlingai/Hy4-flash-exlr8-k2-k3-k4` (`--manifest k4`, `e423a851`) using `gr8` `bench.py --effort no_think`:

| Mode (`4M` BF16 KV, `8` slots) | Cold boot | Decode `C=1` (code / prose / struct / count) | Concurrency (`C=1 / C=2 / C=4 / C=8`) | Cold prefill (`8K / 32K / 128K`) | Post-prefill decode (`8K / 32K / 128K`) | Metal `size` (boot / full 4M) |
|---|---:|---|---|---|---|---:|
| **Default (DFly2 MTP-5 adaptive)** | `67.8 s` | `104.9 / 50.1 / 134.8 / 142.6 tok/s` (`145–153 ms` TTFT) | `72.9 / 100.8 / 132.6 / 145.3 tok/s` | `1,029 / 1,104 / 1,021 tok/s` | `41.0 / 37.9 / 32.7 tok/s` | `94.50 GB` / `156.3 GB` |
| **Non-spec (`--mtp 0`, `rows=1` tuned)** | `17.8 s` | `39.76 tok/s` (`25.1 ms` TTFT, thinking prose) | `C=4`: `110.08 tok/s` | `1,093.2 tok/s` (`11.8K`) | `34.56 tok/s` (`11.8K`) | `92.28 GB` |

- **End-to-end Metal 4 speedup vs pre-hillclimb `main` (`4d128621`):**
  - 11.8K decode: `0.72 -> 34.56 tok/s` non-spec (**`48.0x`**), `1.73 -> 47.89 tok/s` MTP-5 (**`27.7x`**).
  - 11.8K prefill: `~460 -> 1,113.8 tok/s` (**`2.42x`**; `1,021 tok/s` sustained at `128K` context).
  - `C=4` MTP-5 aggregate: `~53.6 -> 132.6 tok/s` (`no_think` mixed) / `105–110 tok/s` (thinking).
- **Correctness & verification (`bench.py` + E2E):**
  - **128K needle-in-a-haystack (`130,947` prompt tok):** **PASS** (`0` suspect replies).
  - **Count-to-200 stability:** **PASS (3/3 clean)**.
  - **`T=0` determinism:** **PASS (3/3 bit-exact)** (`hash 75108282a4d3`).
  - **`sampling-sweep.py`:** `t=0.6, top_p=0.95, top_k=20, min_p=0.05` achieved `0.8625` composite (`91.7%` pass, `100.0%` JSON validity, `0.0%` truncation, `0.0%` unclosed think) vs upstream `generation_config.json` (`0.7667` / `83.3%` pass / `16.7%` truncation).

### Full 1M context

Measured `2026-12-07` on the same Mac Studio with this recipe unchanged (Tessera `main` `73fa48e4`, which contains `5a746cc0`). Each session: a `~1.04M`-token code document with a passphrase at 15% depth, then a follow-up turn on the same document for a `512`-token reply. One run per row.

| Sessions at 1M | Needle | First token | Prompt reading | Reply speed at 1M | Memory |
|---|---|---|---|---:|---|
| 1 | **PASS** (`1,039,180` tok) | `2,787 s` (46.5 min) | `372.9 tok/s` | `15.15 tok/s` | `104.9 GiB` peak RSS, swap `30 MB` |
| 4 at once | **PASS 4/4** (`1,039,402`–`1,040,067` tok) | `2,978` / `5,816` / `8,696` / `21,450 s` | one prompt at a time (`~350–370 tok/s` each in turn) | `0.84`–`1.05 tok/s` | `129.7 GiB` wired with the full `4M` pool, swap `41 MB` |

- **Long prompts are read one session at a time.** With 4 sessions at 1M, the last user waited `5.96 h` for a first token, and replies run at about `1 tok/s` while another 1M prompt is being read.
- **Follow-up turns re-read the whole prompt.** The follow-up turns reported `0` cached tokens, so every turn of a 1M chat costs a full read (`~46 min` alone).

## Quickstart

1. Install **Tessera** (`tesserax-darwin-arm64`, built from `main` `5a746cc0+`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Fetch this recipe and start the server (`tesserax` downloads `k4` experts, shared `dense/`, `dfly/`, and `engram/`, ~170 GB on internal SSD):

```bash
npx @kindlingai/recipe hy4-flash-exlr8-tessera-1x-mac-studio && cd hy4-flash-exlr8-tessera-1x-mac-studio
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion:

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "hy4-flash",
  "messages": [{"role": "user", "content": "Write a haiku about Apple Silicon."}],
  "max_tokens": 128
}'
```

## What you need

- **1× Mac Studio with 256 GB unified memory** for full **`4M` (`4× 1M`) pooled BF16 KV** (`145.6 GiB` full-pool max) with the entire `79 GiB` Engram table hot in OS page cache.
- **~175 GB** free space on internal Apple NVMe SSD (`k4` + `dense/` + `dfly/` + `engram/`).
- **Tessera** (`tesserax-darwin-arm64`, `main` `5a746cc0+`).

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `[lower] compute` | `bf16` | Activates Metal 4 `matmul2d` (`tensor_mm_metal`, `mla_tx_512`, `mla_tx32_512`, `stacked_metal`) and `fewrow_metal` BF16 |
| `[lower] barred` | `["lanes_bf16"]` | Keeps dense BF16 decode on native `lanes_metal_bf16` (including `lm_mrow5/6` for MTP-5 verification) |
| `[lower] shape` | Chip-scoped `rows=1` + `metal_replay` (`applegpu_g17d`) | `+8.8%` single-row non-spec decode tuning + reduced Metal command-buffer stalls without regressing MTP-5 (`rows=6..24`) |
| `--manifest` | `k4` | Calibrated 4 bpw `pmcgx` routed experts |
| `--kv-dtype` | `bf16` | Lossless Metal BF16 paged KV (`+0.68 GB` vs FP8 at 128K; `+11.3%` faster 11.8K decode and exact 128K needle recall) |
| `--max-model-len` / `--kv-cache-tokens` | `1048576` / `4194304` | Full native `1M` context per slot with `4M` (`4× 1M`) pooled BF16 KV across `8` concurrent slots (`94.50 GB` boot / `156.3 GB` full pool) |
| `--mtp 5` / `--spec-adaptive` | enabled | Native 5-layer DFly2 speculative decoding with adaptive speculation length |
| `--no-host-embed` | enabled | GPU-resident embeddings eliminating per-step host copy |
| `--sampling-defaults` | `model` | Applies swept `[config."generation_config.json"]` (`t=0.6, top_p=0.95, top_k=20, min_p=0.05`) when requests omit sampling params |

## Other sizes

- **96 GB Workstation GPU (`bit350-v3`):** [1× RTX PRO 6000 Blackwell Tessera recipe](../../../rtx-pro-6000/1x/exlr8-tessera/README.md) (`3× 1M` INT4 KV, `217.1 tok/s` code).
- **128 GB DGX Spark (`k4`):** [1× DGX Spark Tessera recipe](../../../dgx-spark/1x/exlr8-tessera/README.md) (`5× 1M` INT4 KV, `47.6 tok/s` code).
- **256 GB 2× DGX Spark (`k4`, TP=2):** [2× DGX Spark TP=2 Tessera recipe](../../../dgx-spark/2x/exlr8-tessera/README.md) (`11× 1M` INT4 KV, `71.7 tok/s` code).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `hy4-flash-exlr8-tessera-1x-mac-studio` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`5a746cc0`, `tesserax-darwin-arm64`; includes merged Metal 4 & M5 Ultra PRs `#2383`, `#2384`, `#2393`, `#2395`, `#2397`, `#2399`, `#2400`, `#2406`, `#2409`, `#2419`)
- Weights: [kindlingai/Hy4-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Hy4-flash-exlr8-k2-k3-k4) (`e423a8517d2ea804d40bece8ec4929e6ff7f73b9`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Tencent Hy License 1.0.
