# Qwen4-35B-A3B EXLR8 k4 on 1× RTX PRO 6000 Blackwell (96 GB)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, host-resident PLE n-gram table, BF16 vision tower, native 1M context) in **EXLR8 `k4`** (`4.00 bpw`, `pmul1x-f16` codebook) with **DFlash2** speculative decoding (`@ec4c13c2`), Blackwell **MXFP8** dense linears and **MXFP8 `lm_head`**, **5.5M pooled FP8 KV across 16 slots** (`+57.1%` KV capacity vs the BF16 PRO 6000 default `3.5M` and `2×` slots), and 5 `sm_120`-scoped launch knobs sized for **1× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`)** with official [Tessera](https://github.com/kindlingai/tessera) `>=0.6.6`.

This recipe automatically selects the right host PLE table for your machine's system RAM: hosts with `>= 64 GB` RAM (`min_host_gib = 56.0`) auto-select **`--profile full`** (`40.96 GB` BF16 PLE, `@161790ba`), while `16–48 GB` hosts fall back to **`--profile small`** (`10.56 GB` `nf4_row` PLE, `@1466d791`). Both options use the exact same **`93.31 GB` (`86.90 GiB`)** discrete VRAM footprint (`89,180 MiB` boot / `92,572 MiB` peak, `+7.58 GiB` `tesserax size` headroom). For ultra-high KV capacity, optional **`--profile kv8m`** (`--profile kv8m-small`) provides **8M pooled NVFP4 KV across 16 slots** in `87.00 GB` (`81.03 GiB`).

## Results

Benchmarked and verified `2026-12-08` on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `sm_120`, `300 W` stock power limit, 128 GB host RAM, local NVMe, `100.0%` RAM-resident Full PLE in `0.7 s`) with official released `tesserax v0.6.6` (`ea686aa67400fc4b26d9cf547b2e05e7946ea582`) and `bench.py --effort off` on the locked `recipe.toml` (`[profile.full]` `@161790ba` + DFlash2 `@ec4c13c2`):

- **Default `5.5M` FP8 KV + DFlash2 (`k4-mxfp8-dflash2-55m-fp8`, `16` slots, `max_batch_rows = 2048`, `guided = true`, `4` runs, `RESULT: PASS`):** **`662.2 tok/s`** code (`[631.3, 725.8]`, `3.22×` non-spec), **`272.9 tok/s`** prose (`[261.8, 283.3]`, `1.33×` non-spec), **`867.8 tok/s`** structured (`[860.5, 877.0]`, `4.14×` non-spec), and **`828.1 tok/s`** counting (`31–37 ms` TTFT). Continuous-batched concurrency (`0` failed streams across all lanes): **`415.5` (`C=1`) / `615.8` (`C=2`) / `768.6` (`C=4`) / `1,085.5` (`C=8`) / `1,396.3` (`C=16`) tok/s** aggregate (`240.3 tok/s` per stream at `C=8`, `143.1 tok/s` per stream at `C=16`). Cold prefill (`cachedTokens=0`): **`8,091 tok/s`** at 8K (`1.01 s` cold / **`0.03 s`** cached), **`11,237 tok/s`** at 32K (`2.91 s` cold / **`0.05 s`** cached), and **`11,953 tok/s`** at 128K (`10.96 s` cold / **`0.14 s`** cached; `+46.4%` vs BF16 PRO 6000 default `8,165 tok/s`). Across `bench.py`, `/metrics` recorded **`33,631` accepted / `47,899` drafted tokens (`70.2%` acceptance, `3.94 tok/step` across `11,450` verify steps)**. Ready in `86 s` at **`89,180 MiB` boot / `92,572 MiB` peak VRAM** (`4,739 MiB` free of `97,887 MiB`).
- **Correctness, Guided FSM, Vision, Prefix Reuse & Sampling (`v0.6.6`, locked recipe server):** **128K Needle-in-a-Haystack** (`130,874` prompt tokens) **PASS**, **Count-to-200** **`3/3` PASS**, **Prompt cache** **`476/477` PASS**, **`0` suspect characters**. Dedicated functional probes on the same locked server verified `guided = true` strict `json_schema` (`{"status": "ok", "count": 42}` in `0.12 s`), `64×64` solid-red **Vision** (`"Red"`), and `~2.6K` **`--reuse-prefix`** (`2,612/2,676 = 97.61%` cached, `0.59 s -> 0.10 s`). A 12-trial zero-override server-default sampling check (`6` prompts × thinking ON and OFF, `max_tokens=2048`) passed **`12/12`** (`0` errors, `12/12` `finish_reason="stop"`, JSON exact match). Official `sampling-sweep.py` (`qwen4` preset, `T=0.7/top_p=0.95/top_k=20/min_p=0.05`, `n=24`, `max_tokens=2048`) scored **`91.7%` pass (`22/24`)**, **`100%` JSON valid**, **`0%` garbage**, **`0%` unclosed think** (vs greedy `83.3%` pass; `1/24` `code_lru` heuristic loop flag with `finish_reason=stop`).
- **Sizing, anonymous HF reachability & compiler audit (`tesserax v0.6.6`):** `tesserax --recipe <local dir> size` reports **`93.31 GB` (`86.90 GiB`)** discrete VRAM need (`19.01 GiB` weights, `66.58 GiB` KV, `1.31 GiB` scratch; `fits=true`, `+7.58 GiB` headroom), and `--profile kv8m` (`8M` NVFP4 KV / `16` slots) sizes at **`87.00 GB` (`81.03 GiB`, `+13.46 GiB` headroom)**. Anonymous zero-token HTTP `200` reachability was verified for all three pinned HF revisions (`@161790ba`, `@1466d791`, `@ec4c13c2`). Offline `check-kernels --arch sm_120a` (`nvrtc 13.3 / ptxas 13.3`) reported **`174/178` kernels at `0` spills** (4 stock `v0.6.6` kernels report `8–16 B` `lmem` under `ptxas 13.3`: `cuda_flash_sunk_128_fp8`, `cuda_mxfp8_128_epi`, `cuda_mxfp8_128_plain`, `mk_hc_m4`).
- **Served-config KL vs BF16 Gold (`--weight-dtype mxfp8 --head-dtype mxfp8`):** `H2H` **`0.07322`** (`90.67%` top-1), `WikiText` **`0.04298`** (`91.25%`), `Final` **`0.12578`** (`89.63%`); MXFP8 `lm_head` recovers `87–91%` of the `int4_g32` head KL tax for `+227.3 MiB` VRAM while also outperforming `int4_g32` on decode speed.
- **RealMark RIPAL (`kindlingai/realmark` `957f600d`, `C=1, 2, 4 --probe`, `tesserax v0.6.6` `ea686aa6`, Full PLE auto-selected, server-default temperature, `enable_thinking: false`):** **`3,132.9` Grade `B`** (`16/16` completed on all 3 lanes, `0` API errors, `96.37%` prefix cache hit rate across 201 completions, `44.7%` DFlash2 acceptance / `1.72 tok/step`, `13,069 t/s` `C=1` prefill floor): `C=1` **`2,736.4`** (`184.0 t/s` decode, `5,666 t/s` prefill, `102K` ctx, `89.5% B+`), `C=2` **`3,082.4`** (`291.5 t/s` agg, `5,292 t/s` prefill, `174K` ctx, `80.5% B-`), `C=4` **`3,645.7`** (`462.6 t/s` agg, `4,941 t/s` prefill, `321K` ctx, `86.6% B`).

| Config (`v0.6.6 ea686aa`) | Code / Prose / Structured / Counting (tok/s, C=1) | Prefill 8K / 32K / 128K (tok/s) | C=1 / C=2 / C=4 / C=8 / C=16 agg (tok/s) | Live VRAM (boot / peak) |
|---|---:|---:|---:|---:|
| `k4-mxfp8-dflash2-55m-fp8` (default, `DFlash2`, `5.5M` FP8 KV, `16` slots) | **662.2** / **272.9** / **867.8** / **828.1** | 8,091 / 11,237 / **11,953** | **415.5** / **615.8** / **768.6** / **1,085.5** / **1,396.3** | 89,180 / 92,572 MiB |
| `k4-mxfp8-mtp3-5m-fp8` (native `MTP-3`, `5M` FP8 KV, `8` slots) | 398.3 / 261.8 / 437.5 / 431.3 | 6,670 / 8,944 / 10,420 | 315.6 / 484.5 / 605.9 / 848.3 / n/a | 89,818 / 91,924 MiB |
| `k4-mxfp8-55m-fp8` (non-spec, `5.5M` FP8 KV, `8` slots) | 205.9 / 204.6 / 209.6 / 207.7 | **9,110** / **11,465** / 11,771 | 204.1 / 322.7 / 485.0 / 748.1 / n/a | 87,606 / 89,302 MiB |

## Quickstart

1. Install official **Tessera** `v0.6.6` or later:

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

To run with the optional **8M pooled NVFP4 KV** profile across 16 slots (`87.00 GB` / `81.03 GiB` VRAM need):

```bash
tesserax --recipe . --profile kv8m serve --host 0.0.0.0 --port 8100
# Or with Small PLE (16-48 GB host RAM):
tesserax --recipe . --profile kv8m-small serve --host 0.0.0.0 --port 8100
```

## What you need

- **1× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`)**: `>= 86.90 GiB` free VRAM for default `5.5M` FP8 KV (`92,572 MiB` live peak), or `>= 81.03 GiB` free VRAM for `--profile kv8m`
- **Host RAM**: `64 GB+` for automatic Full PLE (`40.96 GB` BF16; warm RAM eliminates NVMe page-fault variance during decode) or `16–48 GB` for automatic Small PLE (`10.56 GB` `nf4_row`)
- **Free local NVMe**: `~70 GB` for Full PLE (`@161790ba` + DFlash2) or `~36 GB` for Small PLE (`@1466d791` + DFlash2); do not serve the PLE table over NFS
- **Tessera** `>=0.6.6` (`ea686aa67400fc4b26d9cf547b2e05e7946ea582` or later)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4.00 bpw `pmul1x-f16` routed experts (`16.11 GB`) via `manifests/exlr8-manifest-k4.safetensors` |
| `extra.draft` | `DFlash2-exlr8-k4@ec4c13c2` | DFlash2 speculative drafter (`70.2%` acceptance, `3.94 tok/step` across `bench.py`; `3.2–4.1×` C=1 decode vs non-spec) |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell (`sm_120`) |
| `--head-dtype` | `mxfp8` | Blackwell MXFP8 `lm_head` (recovers `87–91%` of `int4_g32` head KL tax for `+227.3 MiB` VRAM and runs faster than `int4_g32`) |
| `[lower].compute` | `bf16` | BF16 Blackwell Tensor Core activations |
| `[lower].shape` | 5 `sm_120`-scoped knobs | Tunes `cuda_mxfp8_verify` (`min_groups=384, target_groups=564`, `rows=2..16`) and `picked_trellis_decode` (`max_rows=16, fc1_split_k=4` for `rows=2..16`; `max_rows=32` for `rows=17..64`) for RTX PRO 6000's 188 SMs |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 Qwen Sparse Attention layers (`66.58 GiB` for `5.5M` tokens; optional `nvfp4` via `--profile kv8m`) |
| `--max-model-len` | `1048576` | Full native 1M context per request |
| `--kv-cache-tokens` | `5767168` | `5.5M` pooled FP8 KV across 16 slots (maximum clean FP8 KV capacity under `tesserax v0.6.6`'s 90% free-VRAM guard; `93.31 GB` / `86.90 GiB` sized) |
| `--slots` | `16` | Up to 16 concurrent continuous-batched requests (`1,396.3 tok/s` aggregate at `C=16`) |
| `--max-batch-rows` | `2048` | Prefill chunk size boosting 32K/128K prefill to `11,237 / 11,953 tok/s` |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`97.61%` hit on 2.6K probe; `0.14 s` cached 128K TTFT) |
| `--guided` | enabled | Enables Tessera's guided FSM path (`json_schema` strict output verified alongside DFlash2) |
| `--sampling-defaults` | `model` | Applies `T=0.7, think_temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` from `[config."generation_config.json"]` when requests omit sampling params |

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores its Layer-1 Per-Layer Embedding (PLE) n-gram table in host RAM / NVMe (outside GPU VRAM). Two pinned revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` trade host RAM and disk footprint against a small KL delta with `0 B` GPU VRAM change:

| Variant | Pinned revision | PLE table size (disk & host RAM) | Delta vs Full | GPU VRAM delta | Paired weights-bundle KL vs BF16 (`k4`) | Min `tesserax` |
|---|---|---:|---:|---:|---|---|
| **Full PLE (BF16)** | `@161790ba` (`main`) | `40.96 GB` (`38.15 GiB`) | baseline | `0 B` | WikiText `0.03335`, H2H `0.06138`, Final `0.10810` | `>=0.6.4` |
| **Small PLE (`nf4_row`)** | `@1466d791` (`small`) | `10.56 GB` (`9.83 GiB`) | **`-30.40 GB` (`-74.2%`)** | **`0 B`** | WikiText `0.03688` (`+0.00353`), H2H `0.06840` (`+0.00702`), Final `0.11736` (`+0.00926`) | `>=0.6.6` |

This recipe auto-selects by host RAM (`min_host_gib = 56.0` in `recipe.toml`): machines with `>= 64 GB` RAM automatically pick **`--profile full`** (`@161790ba`), while `16–48 GB` RAM hosts automatically fall back to **`--profile small`** (`@1466d791`). Override explicitly with `--profile full`, `--profile small`, `--profile kv8m`, or `--profile kv8m-small`.

Note: this folder intentionally omits the `"tessera"` auto-pick block in `kindling.json` because Tessera's registry auto-picker does not filter by GPU architecture (`128 GB` DGX Spark `sm_121` and `141 GB` H200 `sm_90` would otherwise match a `93.31 GB` `sm_120` discrete-VRAM entry). Run this folder directly (`tesserax --recipe . serve`).

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× RTX PRO 6000 Blackwell (EXLR8 k4 + DFlash2)](docs/realmark.png)

Measured 2026-12-09 on the locked default recipe (`tesserax v0.6.6` `ea686aa6`, EXLR8 `k4` routed experts, Blackwell MXFP8 dense + MXFP8 head, DFlash2 `@ec4c13c2`, auto-selected Full BF16 PLE `@161790ba`, `5.5M` FP8 KV, `16` slots, `reuse_prefix = true`, `300 W` stock RTX PRO 6000 Blackwell) with `kindlingai/realmark` (`957f600d`, `--lanes 1 2 4 --probe`, server-default temperature, `enable_thinking: false`): **RIPAL `3,132.9` Grade `B`** (`48/48` tasks completed across `C=1`, `C=2`, and `C=4`, `0` API errors, `96.37%` prefix cache hits [`15,468,450/16,050,601` prompt tokens across 201 completions], `13,069 t/s` `C=1` prefill floor, `44.7%` DFlash2 acceptance [`20,003/44,733`, `1.72 tok/step`], `0.03 s` idle TTFT, `91.4 GiB` peak VRAM, `292.3 W` peak).

## Other sizes

- **96 GB RTX PRO 6000 (Official BF16 -> MXFP8):** [1× RTX PRO 6000 BF16 Tessera recipe](../bf16-tessera/README.md) (`3.5M` FP8 KV default with `MTP-3`, `8` slots, `324.9` code / `252.1` prose / `323.0` structured tok/s)
- **32 GB RTX 5090 (`k4`):** [1× RTX 5090 (32 GB) EXLR8 `k4`](../../../rtx-5090/1x/exlr8-tessera/README.md) (`160K` NVFP4 KV, DFlash2, `604.1` struct / `410.1` code tok/s) and [Small PLE variant](../../../rtx-5090/1x/exlr8-small-tessera/README.md)
- **24 GB RTX 3090 (`k3`):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md) (`256K` FP8 KV)
- **16 GB RTX 4080 (`k2`):** [1× RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md) (`128K` FP8 KV)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`2M` FP8 KV, DFlash2) and [2× DGX Spark EXLR8 `k4`](../../../dgx-spark/2x/exlr8-tessera/README.md)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [16 GB Mac (`k2`)](../../../mac-16gb/1x/exlr8-tessera/README.md), [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32–48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64–128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-rtx-pro-6000` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.6` (`ea686aa67400fc4b26d9cf547b2e05e7946ea582`; full 4-run `bench.py` decode/concurrency `C=1..16`/prefill/correctness, guided JSON, `64×64` Vision, `2.6K` prefix reuse, 12-trial server-default sampling, `sampling-sweep.py`, sizing, and `sm_120a` `check-kernels` verified live on `v0.6.6`).
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`161790ba2d977a2e954fbef3b63a50f693418761` Full PLE / `1466d79114ed2ba5f14226b1fa79220a3531eaf7` Small PLE; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
