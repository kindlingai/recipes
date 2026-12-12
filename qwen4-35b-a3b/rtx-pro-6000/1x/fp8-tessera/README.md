# Qwen4-35B-A3B FP8 on 1× RTX PRO 6000 Blackwell (Tessera · BF16 Dense + MXFP8 MoE + DFlash2)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** from the official **`Qwen/Qwen4-35B-A3B-FP8`** checkpoint (`~56 GB` download and **`~20 GB` native FP8 PLE host RAM** — half the disk and host RAM of the `112 GB` BF16 checkpoint) keeping all 24 dense and attention linears in **native BF16** while repacking all 256 routed 3D MoE experts and `lm_head` to **Blackwell MXFP8**, paired with **DFlash2 speculative decoding** (`@ec4c13c2`), **4.0M pooled FP8 KV across 16 slots** (optional **`--profile kv60m`** for **6.0M pooled NVFP4 KV across 16 slots**), `max_batch_rows = 4096`, Blackwell `sm_120` tuned decode/verify kernels, `spec:suffix_max = 128`, stateful prefix reuse, guided decoding, and sweep-verified model sampling defaults (`min_p = 0.15`) on **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** using [Tessera `main`](https://github.com/kindlingai/tessera) at **`ffe47db2c`** or later (`v0.7.1-48-gffe47db2c`, **zero env vars required**).

## Results

Measured `2026-12-12` on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB / `97,887 MiB`, `300 W` stock, `sm_120a`, Threadripper PRO 9955WX, 128 GB DDR5 host RAM, local NVMe) using official `bench.py --streams 1,2,4,8,16 --effort off --runs 3`, `kindlingai/realmark` (`9ee7e1f`), `sampling-sweep.py`, `recipe-harness-tests`, and full-vocab 248K FP64 `kl-eval` on Tessera `main` **`ffe47db2cb4f150f374ba16f2dc998ebffc243e1`** (with sizing recorded on ancestor `29968d0a7` and KL on ancestor `c3949acf9`, both identical in weights/KV/precision layout):

- **Decode (`C=1`, warm native FP8 PLE page cache):** **`541.8 tok/s`** code (`[517.1, 559.5]`, `-2.0%` vs v0.7.0 `552.8`), **`282.3 tok/s`** prose (`[261.4, 296.9]`, `-1.0%` vs `285.2`), **`699.9 tok/s`** structured (`[691.7, 707.2]`, **`+8.6%`** vs `644.4`), **`649.5 tok/s`** counting (`[644.3, 653.1]`, **`+4.0%`** vs `624.6`; `42.1–43.2 ms` TTFT; `/metrics` spec delta `30,129/38,073` = `79.1%` accept, `3.34 tok/step` across `12,894` verify steps).
- **Continuous-Batched Concurrency (`16` slots):** **`297.2`** (`C=1`, `+0.7%` vs v0.7.0 `295.2`) / **`563.8`** (`C=2`, **`+14.8%`** vs `491.1`) / **`598.6`** (`C=4`, **`+11.6%`** vs `536.6`) / **`776.4`** (`C=8`, **`+9.8%`** vs `707.3`) / **`968.7`** (`C=16`, **`+10.1%`** vs `879.6`) **tok/s** aggregate (`137.8 tok/s` per stream at `C=8`, `84.6 tok/s` per stream at `C=16`).
- **Cold & Cached Prefill (`max_batch_rows = 4096`):** **`7,347 tok/s`** at 8K (`-10.1%` vs v0.7.0 `8,176`; `0.039 s` cached), **`10,959 tok/s`** at 32K (**`+7.2%`** vs `10,221`; `0.038 s` cached), **`12,501 tok/s`** at 128K (**`+13.3%`** vs `11,036`; **`0.042 s`** cached; post-prefill decode `114.0 / 126.1 / 115.5 tok/s`).
- **RealMark RIPAL (`C=1, 2, 4 --probe`, server-default temperature, `enable_thinking: false`):** **`3,205.1` Grade `B`** (**`+81.5 pts`** vs v0.7.0 `3,123.6 B-`; `48/48` tasks completed, `0` API errors, **`0` repetition loops**, `99.46%` prefix cache [`12,308,538/12,375,601` prompt tokens across `152` completions], `13,631 t/s` `C=1` prefill floor [`11,445 t/s` probe]): `C=1` **`2,944.6`** (`215.3 t/s` decode, `6,293 t/s` prefill, `100K` ctx, `73.6% C`), `C=2` **`3,212.4`** (`268.0 t/s` agg, `7,678 t/s` prefill, `174K` ctx, **`87.0% B+`**), `C=4` **`3,480.8`** (`351.7 t/s` agg, `6,935 t/s` prefill, `321K` ctx, **`92.6% A-`**). *Full run disclosure:* a prior `min_p = 0.05` run on the same `ffe47db2c` binary (before Tier 3 bumped `min_p` to `0.15`) scored `3,386.2 Grade B+` (`48/48` completed, `0` API errors, `1` `C=4` loop on `L2/T4`).
- **Full-vocab (248,320) FP64 KL vs native BF16 exact teacher (`tesserax kl-eval` on ancestor `c3949acf9`, `32×1024`, 16 Wiki + 16 Code, F32 activations):** **`0.02688`** all-domain KL with default FP8 KV (**`-25.3%`** vs v0.7.0 `0.03597`, beating v0.7.0 BF16→MXFP8 `0.03346` at half the disk and host RAM; `95%` CI `[0.02206, 0.03161]`; Wiki `0.03909`, Code `0.01467`; `mw-KL 0.01624`; **`93.85%` top-1**, **`99.83%` top-5**, **`+0.24%` ΔPPL**). Optional `--profile kv60m` (NVFP4 KV) measures **`0.03189`** (**`-22.0%`** vs v0.7.0 `0.04086`; `95%` CI `[0.02650, 0.03696]`, `93.28%` top-1, `+0.23%` ΔPPL).
- **Memory, Correctness, Harnesses, Soak & Compiler Audit:**
  - `tesserax size` (ancestor `29968d0a7`, identical weights/KV/scratch layout) reports **`93.03 GB` (`86.64 GiB`)** need (`36.26 GiB` weights, `48.75 GiB` KV, `1.63 GiB` scratch; `+7.79 GiB` headroom on an idle 96 GB card). Optional `--profile kv60m` (`6.0M` NVFP4 KV) booted live on `ffe47db2c` with `0` prefill warm warnings (`86,498 MiB` VRAM / `11.12 GiB` free, `7,813 / 10,774 / 12,330 tok/s` cold prefill, 128K needle PASS, `471/472` cache PASS).
  - **128K Needle PASS (`131,137` tok)**, **Count-200 PASS (`3/3` clean)**, **Stateful Prefix Cache PASS (`475/476`)**, **`0` suspect decode replies**, **`sampling-sweep.py`** `1.0000` winner (`T=0.7, top_p=0.95, top_k=20, min_p=0.15`; `100%` pass, `100%` JSON, `0%` loops vs `4.2%` at `min_p=0.05`). *Bench disclosure:* `bench.py` reported `RESULT: FAIL (1 streams, 8 streams)` because 1 of 2 streams at `C=1` and 1 of 16 at `C=8` (each truncated at `max_tokens = 512`) matched the `suspect characters` regex `[가-힣\uFFFD]`.
  - **Coding-Agent Harnesses (`recipe-harness-tests`, zero-telemetry sandbox):** `raw:all` **`33/33` PASS** (`0` hard errors, `0` egress) across `openai_chat`, `openai_responses`, and `anthropic_messages`; Core 5/6 (`pi:all`, `claude-code`, `codex`, `opencode`, `hermes`; `dsh` not installed) **`77/77` tasks OK** (`100%`) with **`0` engine/wire/SSE/tool/JSON/parser/loop errors** (`pi:all` `33/33` PASS, `claude-code` `11/11` PASS; `codex`/`opencode`/`hermes` `33/33` tasks OK with `107` third-party CLI update/catalog egress attempts blocked by sandbox).
  - **Vision, Soak, Cold HF Pull & Spills (`ffe47db2c`):** Vision **`2/2` accurate** (DFlash2 active); 5-min `C=4` soak **`776/776` OK** (`139,040` tokens in `301.0 s`, `0` errors, `0` loops, VRAM flat `93,046–93,186 MiB`, `0 MiB` swap growth); cold anonymous HF pull (empty `HOME`, no `HF_TOKEN`) ready in `286 s` (`HTTP 200`); offline `check-kernels --max-spills 0` (`nvrtc 13.0` / `ptxas` CUDA 13) **`225/225` `sm_120a`** and **`226/226` `sm_121a`** `0/0 B` spills.

| Config | Code / Prose / Structured / Counting (tok/s, C=1) | Prefill 8K / 32K / 128K (tok/s) | C=1 / C=2 / C=4 / C=8 / C=16 agg (tok/s) | RealMark RIPAL | Full-vocab KL vs BF16 |
|---|---:|---:|---:|---:|---:|
| `fp8-mxfp8-dflash2-4m-fp8` (default, `main ffe47db2c`, `4.0M` FP8 KV, `16` slots) | **541.8** / **282.3** / **699.9** / **649.5** | **7,347** / **10,959** / **12,501** | **297.2** / **563.8** / **598.6** / **776.4** / **968.7** | **3,205.1 B** | **0.02688** (`93.85%` top-1) |

## Quickstart

1. Build **Tessera** from `main` at **`ffe47db2c`** or later (post-`v0.7.1`; requires Rust toolchain + CUDA 13 toolkit until the next tagged release ships these changes):

```bash
git clone https://github.com/kindlingai/tessera && cd tessera
git checkout ffe47db2cb4f150f374ba16f2dc998ebffc243e1
cargo build --release -p tessera-cli --bin tesserax --features cuda
install -Dm755 target/release/tesserax "$HOME/.local/bin/tesserax"
export PATH="$HOME/.local/bin:$PATH"
```

*(Once a tagged Tessera release containing `ffe47db2c` is published, `curl -LsSf https://tessera.kindlingai.dev/install | sh` will install it directly.)*

2. Fetch and start this recipe directly (downloads pinned official `Qwen/Qwen4-35B-A3B-FP8@96ea0a85` weights + `DFlash2` drafter `@ec4c13c2` automatically with zero Hugging Face token required):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-fp8-tessera-1x-rtx-pro-6000 && cd qwen4-35b-a3b-fp8-tessera-1x-rtx-pro-6000
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion:

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about local inference."}],
  "max_tokens": 512
}'
```

To run with the optional **6.0M pooled NVFP4 KV** profile across 16 slots (`+50%` KV pool, `0.03189` full-vocab KL):

```bash
tesserax --recipe . --profile kv60m serve --host 0.0.0.0 --port 8100
```

## What you need

- **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** (`sm_120a`): `>= 86.64 GiB` free VRAM for default `4.0M` FP8 KV (`93.03 GB` sized need, `+7.79 GiB` headroom on an idle 96 GB card)
- **~32–64 GB** host RAM + local NVMe (the native `20 GB` FP8 PLE n-gram table is half the size of the `41 GB` BF16 PLE table, fitting comfortably in 32–64 GB RAM machines)
- **~60 GB** free local NVMe for the official FP8 checkpoint (`56 GB`) + DFlash2 drafter (`~2.4 GB`)
- **Tessera** `main` at **`ffe47db2cb4f150f374ba16f2dc998ebffc243e1`** or later (`v0.7.1-48-gffe47db2c`)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `--weight-dtype` | `mxfp8` | Keeps all 24 dense/attention linears in native BF16 while repacking all 256 routed 3D MoE experts to Blackwell MXFP8 (`36.26 GiB` VRAM while preserving native `20 GB` FP8 host PLE; `-25.3%` KL vs v0.7.0) |
| `--head-dtype` | `mxfp8` | Blackwell MXFP8 `lm_head` (`0.02688` full-vocab KL, `93.85%` top-1 vs BF16 exact teacher) |
| `extra.draft` | `DFlash2-exlr8-k4@ec4c13c2` | DFlash2 speculative drafter (`541.8` code / `699.9` struct / `968.7` C=16 tok/s; `79.1%` accept / `3.34 tok/step`) |
| `[lower] compute` | `bf16` | BF16 Blackwell Tensor Core compute with default F32 activations (do **not** pin `activations = "bf16"` on Qwen4) |
| `[lower] shape` | `spec:suffix_max = 128` + scoped `sm_120` kernels | Zero-TV suffix speculative matching + `sm_120`-scoped `cuda_picked_bf16` (`max_rows=512, rows=2..256`), `cuda_bf16_multi` (`rows=1..16`), and `cuda_gdn_ab` (`rows=1..16`) decode/verify kernels (`0/0 B` spills) |
| `--kv-dtype` | `fp8` | FP8 KV cache for the 10 Qwen Sparse Attention layers (`48.75 GiB` for `4.0M` tokens; optional `nvfp4` `6.0M` via `--profile kv60m`) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `4194304` | `4.0M` pooled FP8 KV across 16 slots (`6,291,456` via `--profile kv60m`) |
| `--slots` | `16` | 16 concurrent continuous-batched slots |
| `--max-batch-rows` | `4096` | Prefill chunk size (`7,347 / 10,959 / 12,501 tok/s` at 8K/32K/128K; `13,631 t/s` RealMark `C=1` prefill floor) |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`99.46%` hit across RealMark; `0.042 s` cached 128K TTFT) |
| `--guided` | enabled | Native FSM guided decoding alongside DFlash2 |
| `--sampling-defaults` | `model` | Applies `T=0.7`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.15` from `[config."generation_config.json"]` |

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× RTX PRO 6000 Blackwell (FP8→BF16 Dense + MXFP8 MoE + DFlash2, Tessera main ffe47db2c)](docs/realmark.png)

Measured `2026-12-12` on the locked default recipe (Tessera `main` `ffe47db2c`, official `Qwen/Qwen4-35B-A3B-FP8` `@96ea0a85` keeping native BF16 dense/attention linears + MXFP8 3D MoE/head, DFlash2 `@ec4c13c2`, `4.0M` FP8 KV, `16` slots, `max_batch_rows = 4096`, `spec:suffix_max = 128`, scoped `sm_120` decode/verify shape, `reuse_prefix = true`, `min_p = 0.15`, `300 W` stock RTX PRO 6000 Blackwell) with `kindlingai/realmark` (`9ee7e1f`, `--lanes 1 2 4 --probe`, server-default temperature, `enable_thinking: false`): **RIPAL `3,205.1` Grade `B`** (`48/48` tasks completed across `C=1`, `C=2`, and `C=4`, `0` API errors, `0` repetition loops, `99.46%` prefix cache hits [`12,308,538/12,375,601` prompt tokens across `152` completions], `13,631 t/s` `C=1` prefill floor [`11,445 t/s` probe], `C=1 2,944.6 [73.6% C]`, `C=2 3,212.4 [87.0% B+]`, `C=4 3,480.8 [92.6% A-]`, `0.04 s` idle TTFT before / `0.05 s` after).

## Other sizes

- Want maximum throughput and `5.5M` FP8 KV on the same 96 GB GPU? See the [1× RTX PRO 6000 EXLR8 k4 recipe](../exlr8-tessera/README.md).
- Want the full BF16 checkpoint (`112 GB` disk / `41 GB` BF16 PLE)? See the [1× RTX PRO 6000 BF16 Tessera recipe](../bf16-tessera/README.md).
- Running on a DGX Spark (128 GB unified memory)? See the [1× DGX Spark Tessera recipe](../../../dgx-spark/1x/bf16-tessera/README.md) or the [1× DGX Spark EXLR8 k4 recipe](../../../dgx-spark/1x/exlr8-tessera/README.md).
- Running on a 32 GB RTX 5090? See the [1× RTX 5090 EXLR8 k4 recipe](../../../rtx-5090/1x/exlr8-tessera/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-fp8-tessera-1x-rtx-pro-6000` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) **`main`** at **`ffe47db2cb4f150f374ba16f2dc998ebffc243e1`** (`v0.7.1-48-gffe47db2c`) or later
- Weights: [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (`96ea0a8503cae69ab63ba4710bce595e50d2998e`)
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8).
