# Qwen4-35B-A3B EXLR8 k4 on 1× RTX PRO 6000 Blackwell (96 GB)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, host-resident PLE n-gram table, BF16 vision tower, native 1M context) in **EXLR8 `k4`** (`4.00 bpw`, `pmul1x-f16` codebook) with **DFlash2** speculative decoding (`@ec4c13c2`), Blackwell **MXFP8** dense linears and **MXFP8 `lm_head`**, **5.5M pooled FP8 KV across 16 slots**, and **15 ABBA-verified `sm_120`-scoped launch knobs** sized for **1× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`)** with official [Tessera](https://github.com/kindlingai/tessera) `>=0.6.7`.

This recipe automatically selects the right host PLE table for your machine's system RAM: hosts with `>= 64 GB` RAM (`min_host_gib = 56.0`) auto-select **`--profile full`** (`40.96 GB` BF16 PLE, `@161790ba`), while `16–48 GB` hosts fall back to **`--profile small`** (`10.56 GB` `nf4_row` PLE, `@1466d791`). Both options use the exact same **`92.77 GB` (`86.40 GiB`)** discrete VRAM footprint (`86.96 GiB` steady / `90.16 GiB` bench peak / `91.05 GiB` RealMark `C=4` peak, `+8.02 GiB` `tesserax size` headroom). For ultra-high KV capacity, optional **`--profile kv85m`** (`--profile kv85m-small`) provides **8.5M pooled NVFP4 KV across 16 slots** (`+54.5%` KV pool) in `91.13 GB` (`84.88 GiB`).

## Results

Benchmarked and verified `2026-12-09` on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `sm_120`, `300 W` stock power limit, 128 GB host RAM, local NVMe, `100.0%` RAM-resident Full PLE) with official `tesserax v0.6.7` (`31368c402928ec562523e22d4db3b3b8bdb6f844`) and `bench.py --effort off` on the locked `recipe.toml` (`[profile.full]` `@161790ba` + DFlash2 `@ec4c13c2`):

- **Default `5.5M` FP8 KV + DFlash2 (`k4-mxfp8-dflash2-55m-fp8`, `16` slots, `max_batch_rows = 2048`, `15` `sm_120` knobs, `guided = true`, `4` runs, `RESULT: PASS`):** **`681.3 tok/s`** code (`[602.7, 777.1]`, `+2.9%` vs `v0.6.6`, `3.31×` non-spec), **`292.0 tok/s`** prose (`[268.6, 319.1]`, `+7.0%` vs `v0.6.6`, `1.43×` non-spec), **`879.0 tok/s`** structured (`[857.0, 893.0]`, `+1.3%` vs `v0.6.6`, `4.19×` non-spec), and **`834.0 tok/s`** counting (`30.5–31.6 ms` TTFT). Continuous-batched concurrency (`0` failed streams across all lanes): **`407.0` (`C=1`) / `653.7` (`C=2`) / `793.2` (`C=4`) / `1,088.9` (`C=8`) / `1,328.2` (`C=16`) tok/s** aggregate (`231.6 tok/s` per stream at `C=8`, `122.2 tok/s` per stream at `C=16`). Cold prefill (`cachedTokens=0`): **`7,926 tok/s`** at 8K (`0.02 s` cached), **`10,710 tok/s`** at 32K (`0.02 s` cached), and **`11,262 tok/s`** at 128K (`0.03 s` cached). Across `bench.py`, `/metrics` recorded **`32,872` accepted / `46,576` drafted tokens (`70.6%` acceptance, `3.74 tok/step`)**. Ready in `25.4–27.6 s` at **`89,048 MiB` steady / `92,324 MiB` bench peak / `93,232 MiB` RealMark `C=4` peak VRAM** (`3.92–4.81 GiB` free).
- **RealMark RIPAL (`kindlingai/realmark` `957f600d`, `C=1, 2, 4 --probe`, `tesserax v0.6.7` `31368c40`, Full PLE auto-selected, server-default temperature, `enable_thinking: false`):** **`3,319.0` Grade `B+`** (**`+186.1` points and up a full grade vs `v0.6.6`'s `3,132.9 B`**; `48/48` tasks completed across all 3 lanes, `0` API errors, `96.48%` prefix cache hit rate [`15,849,274/16,426,757` prompt tokens across `205` completions], `41.3%` DFlash2 acceptance / `1.99 tok/step`, `12,192 t/s` `C=1` prefill floor [`12,262 t/s` probe]): `C=1` **`2,899.3`** (`197.8 t/s` decode, `7,271 t/s` prefill, `102K` ctx, **`90.7% A-`**), `C=2` **`3,362.3`** (`324.8 t/s` agg, `9,386 t/s` prefill, `174K` ctx, **`86.1% B`**), `C=4` **`3,750.6`** (`459.1 t/s` agg, `10,374 t/s` prefill, `324K` ctx, **`88.5% B+`**).
- **Optional `8.5M` NVFP4 KV (`--profile kv85m`, `16` slots, `max_batch_rows = 2048`):** `+54.5%` pooled KV capacity (`8,912,896` tokens) in `91.13 GB` (`84.88 GiB`) sized VRAM (`+9.55 GiB` headroom), reaching `680.8` code / `281.9` prose / `818.5–872.1` structured / `795.9–815.0` counting tok/s, **`1,383.1 tok/s`** at `C=16`, and **`8,156 / 10,768 / 11,415 tok/s`** cold prefill (`128K` needle PASS). Kept opt-in rather than default because official RealMark `C=1` stopped at `89K` (`7/16`, `79.4% C+`) after two `max_tokens` loops under NVFP4 KV quantization, whereas default `5.5M` FP8 KV passed `48/48` tasks at `3,319.0 Grade B+`.
- **Correctness, Guided FSM, Vision, Prefix Reuse & Sampling (`v0.6.7`, locked recipe server):** **128K Needle-in-a-Haystack** (`130,970` prompt tokens) **PASS**, **Count-to-200** **`3/3` PASS**, **Prompt cache** **`475/476` PASS**, **`0` suspect characters**. Dedicated functional probes verified `guided = true` strict `json_schema` (`{"status": "ok", "count": 42}` in `0.074 s`), `64×64` solid-red **Vision** (`"Red"`), and `~2.6K` **`--reuse-prefix`** (`2,612/2,676 = 97.61%` cached). A 12-trial zero-override server-default sampling check passed **`12/12`**, and official `sampling-sweep.py` (`qwen4` preset, `max_tokens=2048`) scored **`100%` greedy (`12/12`)** and **`91.7%` pass (`22/24`)**, **`100%` JSON valid**, **`0%` garbage**, **`0%` unclosed think** at `T=0.7/top_p=0.95/top_k=20/min_p=0.05`.
- **Sizing, anonymous HF reachability & compiler audit (`tesserax v0.6.7`):** `tesserax --recipe <local dir> --profile full size` reports **`92.77 GB` (`86.40 GiB`)** discrete VRAM need (`19.01 GiB` weights, `66.58 GiB` KV, `0.81 GiB` scratch; `fits=true`, `+8.02 GiB` headroom), and `--profile kv85m` sizes at **`91.13 GB` (`84.88 GiB`, `+9.55 GiB` headroom)**. Anonymous zero-token HTTP `200` reachability was verified for all three pinned HF revisions (`@161790ba`, `@1466d791`, `@ec4c13c2`). Offline `check-kernels --arch sm_120a` (`nvrtc 13.3 / ptxas 13.3`) reported **`162/165` kernels at `0/0 B` spills** (3 stock `v0.6.7` kernels report `8–16 B` `lmem` under `ptxas 13.3`: `cuda_flash_sunk_128_fp8`, `fa2_packed_d80`, `mk_hc_m4`).
- **Served-config KL vs BF16 Gold (`--weight-dtype mxfp8 --head-dtype mxfp8`):** `H2H` **`0.07322`** (`90.67%` top-1), `WikiText` **`0.04298`** (`91.25%`), `Final` **`0.12578`** (`89.63%`); MXFP8 `lm_head` recovers `87–91%` of the `int4_g32` head KL tax for `+227.3 MiB` VRAM while also outperforming `int4_g32` on decode speed.

| Config | Code / Prose / Structured / Counting (tok/s, C=1) | Prefill 8K / 32K / 128K (tok/s) | C=1 / C=2 / C=4 / C=8 / C=16 agg (tok/s) | RealMark RIPAL | Live VRAM (steady / peak) |
|---|---:|---:|---:|---:|---:|
| `k4-mxfp8-dflash2-55m-fp8` (default, `v0.6.7`, `5.5M` FP8 KV, `16` slots) | **681.3** / **292.0** / **879.0** / **834.0** | 7,926 / 10,710 / 11,262 | **407.0** / 653.7 / **793.2** / 1,088.9 / 1,328.2 | **3,319.0 B+** | 89,048 / 93,232 MiB |
| `k4-mxfp8-dflash2-85m-nvfp4` (`--profile kv85m`, `v0.6.7`, `8.5M` NVFP4 KV, `16` slots) | 680.8 / 281.9 / 818.5 / 795.9 | 8,156 / 10,768 / 11,415 | 395.0 / **657.3** / 769.4 / **1,183.8** / **1,383.1** | 2,667.7 C+ *(C=1 stopped)* | 90,618 / 92,040 MiB |
| `k4-mxfp8-mtp3-5m-fp8` (native `MTP-3`, `v0.6.6`, `5M` FP8 KV, `8` slots) | 398.3 / 261.8 / 437.5 / 431.3 | 6,670 / 8,944 / 10,420 | 315.6 / 484.5 / 605.9 / 848.3 / n/a | — | 89,818 / 91,924 MiB |
| `k4-mxfp8-55m-fp8` (non-spec, `v0.6.6`, `5.5M` FP8 KV, `8` slots) | 205.9 / 204.6 / 209.6 / 207.7 | **9,110** / **11,465** / **11,771** | 204.1 / 322.7 / 485.0 / 748.1 / n/a | — | 87,606 / 89,302 MiB |

## Quickstart

1. Install official **Tessera** `v0.6.7` or later:

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Fetch and start this RTX PRO 6000 recipe (Tessera auto-selects Full PLE on `>= 64 GB` RAM hosts or Small PLE on `16–48 GB` RAM hosts, and pulls only `k4` shards + DFlash2 drafter; no Hugging Face token required):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-rtx-pro-6000 && cd qwen4-35b-a3b-exlr8-tessera-1x-rtx-pro-6000
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion (omitted sampling parameters automatically inherit `temperature=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` via `sampling_defaults = "model"`):

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about local inference."}],
  "max_tokens": 512
}'
```

To run with the optional **8.5M pooled NVFP4 KV** capacity profile across 16 slots (`91.13 GB` / `84.88 GiB` VRAM need; default `5.5M` FP8 KV is recommended for 80–100K exact retrieval):

```bash
tesserax --recipe . --profile kv85m serve --host 0.0.0.0 --port 8100
# Or with Small PLE (16-48 GB host RAM):
tesserax --recipe . --profile kv85m-small serve --host 0.0.0.0 --port 8100
```

## What you need

- **1× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`)**: `>= 86.40 GiB` free VRAM for default `5.5M` FP8 KV (`93,232 MiB` peak under `C=4 324K` RealMark load), or `>= 84.88 GiB` free VRAM for `--profile kv85m`
- **Host RAM**: `64 GB+` for automatic Full PLE (`40.96 GB` BF16; warm RAM eliminates NVMe page-fault variance during decode) or `16–48 GB` for automatic Small PLE (`10.56 GB` `nf4_row`)
- **Free local NVMe**: `~70 GB` for Full PLE (`@161790ba` + DFlash2) or `~36 GB` for Small PLE (`@1466d791` + DFlash2); do not serve the PLE table over NFS
- **Tessera** `>=0.6.7` (`31368c402928ec562523e22d4db3b3b8bdb6f844` or later)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4.00 bpw `pmul1x-f16` routed experts (`16.11 GB`) via `manifests/exlr8-manifest-k4.safetensors` |
| `extra.draft` | `DFlash2-exlr8-k4@ec4c13c2` | DFlash2 speculative drafter (`70.6%` acceptance, `3.74 tok/step` across `bench.py`; `3.3–4.2×` C=1 decode vs non-spec) |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell (`sm_120`) |
| `--head-dtype` | `mxfp8` | Blackwell MXFP8 `lm_head` (recovers `87–91%` of `int4_g32` head KL tax for `+227.3 MiB` VRAM and runs faster than `int4_g32`) |
| `[lower].compute` | `bf16` | BF16 Blackwell Tensor Core activations |
| `[lower].shape` | 15 `sm_120`-scoped knobs | ABBA-verified `sm_120` knobs (`cuda_mxfp8_verify`, `picked_trellis_decode`, `conv_rows_cuda`, `fast_mm_mxfp8_sk`, `fast_qsa_dense_attend`, `picked_trellis_moe_prefill`, `hc_post`, `mxfp8_k32`, `norm_gate`, `shared_mlp`) validated with DFlash2 attached (`863.31 -> 874.93` paired A/B) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 Qwen Sparse Attention layers (`66.58 GiB` for `5.5M` tokens; optional `nvfp4` via `--profile kv85m`) |
| `--max-model-len` | `1048576` | Full native 1M context per request |
| `--kv-cache-tokens` | `5767168` | `5.5M` pooled FP8 KV across 16 slots (`92.77 GB` / `86.40 GiB` sized; `+8.02 GiB` headroom) |
| `--slots` | `16` | Up to 16 concurrent continuous-batched requests (`1,328.2 tok/s` aggregate at `C=16`) |
| `--max-batch-rows` | `2048` | Prefill chunk size (`+42.5%` warm 8K prefill vs `1024`; `12,192 t/s` RealMark `C=1` prefill floor) |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`97.61%` hit on 2.6K probe; `96.48%` across RealMark; `0.03 s` cached 128K TTFT) |
| `--guided` | enabled | Enables Tessera's guided FSM path (`json_schema` strict output verified in `0.074 s` alongside DFlash2) |
| `--sampling-defaults` | `model` | Applies `T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` from `[config."generation_config.json"]` when requests omit sampling params |

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores its Layer-1 Per-Layer Embedding (PLE) n-gram table in host RAM / NVMe (outside GPU VRAM). Two pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` trade host RAM and disk footprint against a small KL delta with `0 B` GPU VRAM change:

| Variant | Pinned revision | PLE table size (disk & host RAM) | Delta vs Full | GPU VRAM delta | Paired weights-bundle KL vs BF16 (`k4`) | Min `tesserax` |
|---|---|---:|---:|---:|---|---|
| **Full PLE (BF16)** | `@161790ba` (`main`) | `40.96 GB` (`38.15 GiB`) | baseline | `0 B` | WikiText `0.03335`, H2H `0.06138`, Final `0.10810` | `>=0.6.4` |
| **Small PLE (`nf4_row`)** | `@1466d791` (`small`) | `10.56 GB` (`9.83 GiB`) | **`-30.40 GB` (`-74.2%`)** | **`0 B`** | WikiText `0.03688` (`+0.00353`), H2H `0.06840` (`+0.00702`), Final `0.11736` (`+0.00926`) | `>=0.6.6` |

This recipe auto-selects by host RAM (`min_host_gib = 56.0` in `recipe.toml`): machines with `>= 64 GB` RAM automatically pick **`--profile full`** (`@161790ba`), while `16–48 GB` RAM hosts automatically fall back to **`--profile small`** (`@1466d791`). Override explicitly with `--profile full`, `--profile small`, `--profile kv85m`, or `--profile kv85m-small`.

Note: this folder intentionally omits the `"tessera"` auto-pick block in `kindling.json` because Tessera's registry auto-picker does not filter by GPU architecture (`128 GB` DGX Spark `sm_121` and `141 GB` H200 `sm_90` would otherwise match a `92.77 GB` `sm_120` discrete-VRAM entry). Run this folder directly (`tesserax --recipe . serve`).

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× RTX PRO 6000 Blackwell (EXLR8 k4 + DFlash2)](docs/realmark.png)

Measured `2026-12-09` on the locked default recipe (`tesserax v0.6.7` `31368c40`, EXLR8 `k4` routed experts, Blackwell MXFP8 dense + MXFP8 head, DFlash2 `@ec4c13c2`, auto-selected Full BF16 PLE `@161790ba`, `5.5M` FP8 KV, `16` slots, `max_batch_rows = 2048`, `15` `sm_120` knobs, `reuse_prefix = true`, `300 W` stock RTX PRO 6000 Blackwell) with `kindlingai/realmark` (`957f600d`, `--lanes 1 2 4 --probe`, server-default temperature, `enable_thinking: false`): **RIPAL `3,319.0` Grade `B+`** (`+186.1` points and up a grade vs `v0.6.6`'s `3,132.9 B`; `48/48` tasks completed across `C=1`, `C=2`, and `C=4`, `0` API errors, `96.48%` prefix cache hits [`15,849,274/16,426,757` prompt tokens across `205` completions], `12,192 t/s` `C=1` prefill floor [`12,262 t/s` probe], `41.3%` DFlash2 acceptance [`26,755/64,832`, `1.99 tok/step`], `0.03 s` idle TTFT before / `0.04 s` after, `93,232 MiB` peak VRAM).

## Other sizes

- **96 GB RTX PRO 6000 (Official BF16 -> MXFP8):** [1× RTX PRO 6000 BF16 Tessera recipe](../bf16-tessera/README.md)
- **32 GB RTX 5090 (`k4`):** [1× RTX 5090 (32 GB) EXLR8 `k4`](../../../rtx-5090/1x/exlr8-tessera/README.md) (`160K` NVFP4 KV, DFlash2, `604.1` struct / `410.1` code tok/s) and [Small PLE variant](../../../rtx-5090/1x/exlr8-small-tessera/README.md)
- **24 GB RTX 3090 (`k3`):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md) (`256K` FP8 KV)
- **16 GB RTX 4080 (`k2`):** [1× RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md) (`128K` FP8 KV)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`2M` FP8 KV, DFlash2) and [2× DGX Spark EXLR8 `k4`](../../../dgx-spark/2x/exlr8-tessera/README.md)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [16 GB Mac (`k2`)](../../../mac-16gb/1x/exlr8-tessera/README.md), [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32–48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64–128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-rtx-pro-6000` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.7` (`31368c402928ec562523e22d4db3b3b8bdb6f844`; full 4-run `bench.py`, official RealMark `C=1, 2, 4 --probe` [`kindlingai/realmark` `957f600d`], guided JSON, `64×64` Vision, `2.6K` prefix reuse, 12-trial server-default sampling, `sampling-sweep.py`, sizing, and `sm_120a` `check-kernels` verified live on `v0.6.7`).
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`161790ba2d977a2e954fbef3b63a50f693418761` Full PLE / `1466d79114ed2ba5f14226b1fa79220a3531eaf7` Small PLE; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
