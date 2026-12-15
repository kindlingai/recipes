# Qwen4-35B-A3B FP8 on 1× RTX PRO 6000 Blackwell (Tessera · BF16 Dense + MXFP8 MoE + DFlash2)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** from the official **`Qwen/Qwen4-35B-A3B-FP8`** checkpoint (`~56 GB` download and **`~20 GB` native FP8 PLE host RAM** — half the disk and host RAM of the `112 GB` BF16 checkpoint) keeping all 24 dense and attention linears in **native BF16** while repacking all 256 routed 3D MoE experts and `lm_head` to **Blackwell MXFP8**, paired with **DFlash2 speculative decoding** (`@ec4c13c2`), **4.0M pooled FP8 KV across 16 slots** (optional **`--profile kv60m`** for **6.0M pooled NVFP4 KV across 16 slots**), `max_batch_rows = 4096`, **25 `sm_120`-scoped zero-spill tuned kernels** (`228/228` kernels at `0/0 B` spills, including `cuda_decode_sunk` split-K attention unblocking for DFlash2 `C >= 2`), `spec:suffix_max = 128`, stateful prefix reuse, guided decoding, and sweep-verified model sampling defaults (`T = 0.7`, `think_temperature = 1.0`, `top_p = 0.95`, `top_k = 20`, `min_p = 0.1`) on **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** using official [Tessera `v0.8.0`](https://github.com/kindlingai/tessera/releases/tag/v0.8.0) (`cebe80fc7` or later, **zero env vars required**).

## Results

Measured `2026-12-14` on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB / `97,887 MiB`, `300 W` stock, `sm_120a`, Threadripper PRO 9955WX, 128 GB DDR5 host RAM, local NVMe) using official `tesserax v0.8.0` (`cebe80fc73e289796c940bb5f0e2ec3f3ba96d00`, `SHA-256 29767a5a...`) with `bench.py --streams 1,2,4,8,16 --effort off --runs 6`, `kindlingai/realmark` (`1809867`, `ripal-v19`), `kindlingai/businessmark` (`9739e2f`), `sampling-sweep.py`, `recipe-harness-tests` (`c822f22`), and full-vocab 248K FP64 `kl-eval` on locked `recipe.toml` (`SHA-256 5a2bb713...`):

- **Decode (`C=1`, warm native FP8 PLE page cache):** **`502.8 tok/s`** code (`[457.8, 564.0]`), **`262.7 tok/s`** prose (`[255.7, 272.2]`, **`+32.1%`** vs same-SHA `v0.8.0` no-drafter control `198.9 tok/s`), **`692.8 tok/s`** structured (`[661.7, 710.6]`), **`675.8 tok/s`** counting (`[669.4, 682.7]`; `38–39 ms` median TTFT; `/metrics` spec delta `35,634/45,576` = **`78.19%` accept**, **`3.55 tok/step`** across `13,949` verify steps).
- **Continuous-Batched Concurrency (`16` slots, `0` failed streams across `C=1..16`):** **`380.2`** (`C=1`, `422.8` each) / **`577.3`** (`C=2`, `364.5` each) / **`605.3`** (`C=4`, `196.9` each) / **`795.0`** (`C=8`, `146.1` each) / **`1,077.3`** (`C=16`, `97.5` each, **`+11.2%`** vs prior `ffe47db2c` `968.7`) **tok/s** aggregate.
- **Cold & Cached Prefill (`max_batch_rows = 4096`):** **`7,955 tok/s`** at 8K (**`+8.3%`** vs `ffe47db2c` `7,347`; `0.036 s` cached), **`11,570 tok/s`** at 32K (**`+5.6%`** vs `10,959`; `0.033 s` cached), **`13,593 tok/s`** at 128K (**`+8.7%`** vs `12,501`; **`0.038 s`** cached; post-prefill decode `107.4 / 105.8 / 91.2 tok/s`).
- **RealMark RIPAL (`C=1, 2, 4 --probe`, server-default temperature, `enable_thinking: false`, official `v0.8.0`):** **`3,221.7` Grade `B`** (`48/48` load-completed, `0` API errors, `0` response failures, `1` `C=4` loop on `L3/T4`, **`96.39%`** overall prefix cache [`15,356,303/15,931,977` across `200` completions] / **`99.48%`** measured-lanes cache [`12,846,211/12,913,527`], `12/12` `100%` probe cache hit, **`14,376 t/s`** `C=1` prefill floor [`+5.5%`], **`13,861 t/s`** probe [`+21.1%`], `0.04 s` before / `0.05 s` after idle TTFT): `C=1` **`2,954.6`** (`218.1 t/s` decode, `6,752 t/s` prefill, `100K` ctx, `76.6% C`), `C=2` **`3,139.4`** (`286.2 t/s` agg, `9,396 t/s` prefill, `174K` ctx, **`84.5% B`**), `C=4` **`3,605.2`** (`402.5 t/s` agg, `6,051 t/s` prefill, `321K` ctx, **`90.1% A-`**). An unprobed `v0.8.0` screen on the same locked recipe scored **`3,276.3 Grade B`** (`48/48`, `0` API errors, **`0` loops**: `C=2 302.7 t/s`, `C=4 411.0 t/s` — **`+201.6 pts`** vs `3,074.7 B` before adding `cuda_decode_sunk:max_rows,rows=16..64=65` + `split_cap,rows=1..16=48`).
- **BusinessMark Agentic Benchmark (`kindlingai/businessmark` `9739e2f`, `T=0.7, top_p=0.95, top_k=20, min_p=0.1`, `--preserve-reasoning`, `0` API errors):**
  - **Full (`24×3 = 72` episodes, `C=6`):** **Solved `pass^3` `9/24` (`37.5%`)**, **Quality `90.58% ± 3.79%`**, **Speed `44.8`** (`101.6` out tok/s, median `337.7 s/task`, `73.6%` pass [`53/72`], `54.2%` `pass^3`, **`0.0%` hard-fail**, **`97.99%` cache** [`139.96M/142.83M`], `9,220` tool calls).
  - **Light (`bm-light-v1`, `6×1`, `C=4`):** **`93.49%` Light / `94.24% ± 3.4` predicted Quality** (`5/6` pass, `4/6` `100%`, `0.0%` hard-fail, `94.54%` cache, `130.6` out tok/s, `6.3 min` wall / `20.5 min` serial).
  - *(BusinessMark, Tier 4 harnesses, Vision, and 5-min soak ran on pre-tag `main` `aa6700cc` with the pre-unlock `arm0_locked` shape — `aa6700cc..cebe80fc7` contains zero `1x sm_120` CUDA changes, and `arm1_dec65` adds only the two `cuda_decode_sunk` split-K scheduling knobs; `sampling-sweep.py` ran on `547440e4b` `arm2_super_notwy`.)*
- **Full-vocab (248,320) FP64 KL vs native BF16 exact teacher (`kl-eval` on locked `arm1_dec65` shapes):**
  - `32×1024` (`--chunk 256`, `--act-dtype f32`): **`0.03094`** locked FP8 KV (`95%` CI `[0.02513, 0.03677]`, Wiki `0.04551`, Code `0.01637`, `mw-KL 0.01717`, **`93.73%` top-1**, **`99.79%` top-5**, **`+0.01%` ΔPPL**; stock shapes `0.02730` [`93.94%` top-1, `+0.04%` ΔPPL], paired `ΔKL +0.00364` because `mx8_tc_min_rpe = 1` engages Blackwell `mma_mx8` at `--chunk 256`). Optional `--profile kv60m` (NVFP4 KV) measures **`0.03491`** (`[0.02885, 0.04104]`, `92.92%` top-1, `+0.15%` ΔPPL).
  - `8×4096` (`--chunk 4096`, `kl-eval` default `bf16` `--act-dtype` probing the `rows = 4096` prefill `mx8_tc` crossover): **`0.02407`** locked (`94.19%` top-1, `99.87%` top-5) vs `0.02205` with `mx8_tc = 0` (paired `ΔKL +0.00202`).
- **Memory, Correctness, Harnesses, Soak, Cold Pull & Compiler Audit:**
  - `tesserax size` (`v0.8.0`): default **`93.03 GB` (`86.64 GiB`)** need (`36.26 GiB` weights, `48.75 GiB` KV, `1.63 GiB` scratch; `+8.36 GB` / `+7.79 GiB` headroom; live `89,034 MiB` boot / `93,376 MiB` post-RealMark [`3.78 GiB` free]); optional `--profile kv60m` (`6.0M` NVFP4 KV) sizes at **`90.37 GB` (`84.16 GiB`)** (`+11.02 GB` / `+10.26 GiB` headroom; live `86,498 MiB` boot / `89,322 MiB` post-bench, `13,268 tok/s` 128K prefill, `114.2 tok/s` post-128K decode, `128K` needle PASS `131,321` tok, `Count-200 3/3`, `cache 475/476`).
  - **128K Needle PASS (`131,280` tok)**, **Count-200 PASS (`3/3` clean)**, **Stateful Prefix Cache PASS (`447/448`)**, **`sampling-sweep.py`** (`547440e4b`) tied `1.0000` PASS at `T=0.7, top_p=0.95, top_k=20, min_p=0.1` (`24/24` PASS, `100%` JSON, `0%` loops/truncs; locked with `think_temperature=1.0`). *Bench disclosure:* `bench.py` reported raw `RESULT: FAIL (suspect characters)` solely from 1 `decode/code` reply containing the known reproducible upstream `U+FFFD` replacement character inside a `U+2500` box-drawing comment (`0` HTTP errors, `0` failed concurrency streams).
  - **Coding-Agent Harnesses (`recipe-harness-tests` `c822f22`, zero-telemetry OS sandbox, `C=2`):** `raw:all` **`33/33` PASS** (`0` hard errors, `0` egress) across `openai_chat`, `openai_responses`, and `anthropic_messages`; Core 5/6 (`pi:all`, `claude-code`, `codex`, `opencode`, `hermes`; `dsh` not installed) **`77/77` tasks OK (`100%`)** with **`0` Tessera wire/engine/SSE/tool/JSON/parser/loop errors** (`pi:all` `33/33` PASS, `claude-code` `11/11` PASS; `104` third-party CLI `telemetry_egress_attempt` blocked by sandbox).
  - **Vision, Soak, Cold HF Pull & Spills:** Vision **`3/3` PASS** (DFlash2 active); 5-min `C=2` soak **`251/251` OK** (`94,098` tok in `302.7 s`, `310.8 tok/s` agg, `0` errors, `0` loops, **`0 MiB` VRAM drift** at `95,064 MiB`, `74°C` max); cold anonymous HF pull (`v0.8.0`, empty `HOME`, unset `HF_TOKEN`) **PASS** (`60.60 GB` anonymous `tesserax fetch` in `330 s`, cold kernel compile + boot ready in `231 s` wall / `202.4 s` engine, `/v1/chat/completions` HTTP `200` `"OK"` with `vision: true` and DFlash2 active); offline `check-kernels --arch sm_120a --max-spills 0` (`ptxas` CUDA 13) **`228/228` default** and **`227/227` `kv60m`** at **`0/0 B` spills**.

| Config | Code / Prose / Structured / Counting (tok/s, C=1) | Prefill 8K / 32K / 128K (tok/s) | C=1 / C=2 / C=4 / C=8 / C=16 agg (tok/s) | RealMark RIPAL | BusinessMark Full | Full-vocab KL vs BF16 |
|---|---:|---:|---:|---:|---:|---:|
| `fp8-mxfp8-dflash2-4m-fp8` (default, `v0.8.0`, `4.0M` FP8 KV, `16` slots) | **502.8** / **262.7** / **692.8** / **675.8** | **7,955** / **11,570** / **13,593** | **380.2** / **577.3** / **605.3** / **795.0** / **1,077.3** | **3,221.7 B** (`3,276.3` unprobed) | **90.58%** (`9/24` `pass^3`) | **0.03094** (`93.73%` top-1) |

## Quickstart

1. Install official **Tessera** (`tesserax >= 0.8.0`):

```bash
curl -LsSf https://tessera.kindlingai.dev/install | sh
export PATH="$HOME/.local/bin:$PATH"
```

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

To run with the optional **6.0M pooled NVFP4 KV** profile across 16 slots (`+50%` KV pool, `90.37 GB` VRAM need, `0.03491` full-vocab KL):

```bash
tesserax --recipe . --profile kv60m serve --host 0.0.0.0 --port 8100
```

## What you need

- **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** (`sm_120a`) with NVIDIA driver + **CUDA Toolkit** (`libnvrtc.so` for runtime kernel compilation): `>= 86.64 GiB` free VRAM for default `4.0M` FP8 KV (`93.03 GB` sized need, `+7.79 GiB` headroom on an idle 96 GB card)
- **~32–64 GB** host RAM + local NVMe (the native `20 GB` FP8 PLE n-gram table is half the size of the `41 GB` BF16 PLE table, fitting comfortably in 32–64 GB RAM machines)
- **~60 GB** free local NVMe for the official FP8 checkpoint (`56 GB`) + DFlash2 drafter (`~2.4 GB`)
- **Tessera** **`v0.8.0`** (`cebe80fc73e289796c940bb5f0e2ec3f3ba96d00`) or later

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `--weight-dtype` | `mxfp8` | Keeps all 24 dense/attention linears in native BF16 while repacking all 256 routed 3D MoE experts to Blackwell MXFP8 (`36.26 GiB` VRAM while preserving native `20 GB` FP8 host PLE) |
| `--head-dtype` | `mxfp8` | Blackwell MXFP8 `lm_head` (`0.03094` locked / `0.02730` stock 248K KL, `93.73%` top-1 vs BF16 exact teacher) |
| `extra.draft` | `DFlash2-exlr8-k4@ec4c13c2` | DFlash2 speculative drafter (`502.8` code / `262.7` prose [`+32.1%` vs no-drafter] / `692.8` struct / `1,077.3` C=16 tok/s; `78.19%` accept / `3.55 tok/step`) |
| `[lower] compute` | `bf16` | BF16 Blackwell Tensor Core compute with default F32 activations (do **not** pin `activations = "bf16"` on Qwen4) |
| `[lower] shape` | `spec:suffix_max = 128` + 24 scoped `sm_120` kernels | Zero-TV suffix speculative matching + `sm_120`-scoped `flash_sunk_cuda:fp8_min_blocks = 2` (0-spill), `cuda_decode_sunk:max_rows,rows=16..64 = 65` + `split_cap,rows=1..16 = 48` (unblocks 192-CTA split-K attention for DFlash2 `C>=2`, `+201.6` RealMark pts), `cuda_picked_bf16`, `cuda_bf16_multi`, `cuda_gdn_ab`, `cuda_delta_dec_fast`, and `picked_bf16` TC crossover (`228/228` kernels `0/0 B` spills) |
| `--kv-dtype` | `fp8` | FP8 KV cache for the 10 Qwen Sparse Attention layers (`48.75 GiB` for `4.0M` tokens; optional `nvfp4` `6.0M` via `--profile kv60m`) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `4194304` | `4.0M` pooled FP8 KV across 16 slots (`6,291,456` via `--profile kv60m`) |
| `--slots` | `16` | 16 concurrent continuous-batched slots |
| `--max-batch-rows` | `4096` | Prefill chunk size (`7,955 / 11,570 / 13,593 tok/s` at 8K/32K/128K; `14,376 t/s` RealMark `C=1` prefill floor) |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`96.39%` overall / `99.48%` measured across RealMark; `97.99%` across BusinessMark Full; `0.038 s` cached 128K TTFT) |
| `--guided` | enabled | Native FSM guided decoding alongside DFlash2 |
| `--sampling-defaults` | `model` | Applies `T=0.7`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.1` from `[config."generation_config.json"]` |

## RealMark agentic load

![RealMark C=1, 2, 4 on 1× RTX PRO 6000 Blackwell (FP8→BF16 Dense + MXFP8 MoE + DFlash2, Tessera v0.8.0)](docs/realmark.png)

Measured `2026-12-14` on the locked default recipe (official `tesserax v0.8.0` `cebe80fc7`, official `Qwen/Qwen4-35B-A3B-FP8` `@96ea0a85`, DFlash2 `@ec4c13c2`, `4.0M` FP8 KV, `16` slots, `max_batch_rows = 4096`, `25` scoped `sm_120` zero-spill shape entries, `reuse_prefix = true`, `min_p = 0.1`, `300 W` stock RTX PRO 6000 Blackwell) with `kindlingai/realmark` (`1809867`, `ripal-v19`, `--lanes 1 2 4 --probe`, server-default temperature, `enable_thinking: false`): **RIPAL `3,221.7` Grade `B`** (`48/48` load-completed across `C=1`, `C=2`, and `C=4`, `0` API errors, `0` response failures, `1` `C=4` loop on `L3/T4`, `96.39%` overall / `99.48%` measured prefix cache [`15,356,303/15,931,977` across `200` completions], `12/12` `100%` probe cache hit, **`14,376 t/s`** `C=1` prefill floor [`13,861 t/s` probe], `C=1 2,954.6 [218.1 t/s, 76.6% C]`, `C=2 3,139.4 [286.2 t/s, 84.5% B]`, `C=4 3,605.2 [402.5 t/s, 90.1% A-]`, `0.04 s` idle TTFT before / `0.05 s` after). An unprobed `v0.8.0` screen on the same locked recipe scored **`3,276.3 Grade B`** (`48/48`, `0` API errors, `0` loops, `C=2 302.7 t/s`, `C=4 411.0 t/s`).

## BusinessMark agentic benchmark

Evaluated with `kindlingai/businessmark` (`9739e2f`) using the recipe's locked sampling defaults (`temperature = 0.7`, `top_p = 0.95`, `top_k = 20`, `min_p = 0.1`, `--preserve-reasoning`) with **`0` API errors** across all episodes:

| Suite | Episodes | Solved (`pass^k >= 0.95`) | Quality | Speed | Pass Rate | Hard-Fail | Prefix Cache |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BusinessMark Full (`24×3`, `C=6`)** | 72 | **9/24 (`37.5%`)** | **90.58% ± 3.79%** | **44.8** (`101.6` out tok/s) | 73.6% (`53/72`) | **0.0%** | **97.99%** |
| **BusinessMark Light (`6×1`, `C=4`)** | 6 | **4/6 (`66.7%`)** | **93.49%** (`94.24% ± 3.4` pred) | **77.4** (`130.6` out tok/s) | 83.3% (`5/6`) | **0.0%** | **94.54%** |

Domain subscores (Full `24×3`): Agency Ops `95.60%`, Local SEO & Search Ops `94.92%`, Accounting `94.37%`, Client Web Delivery `92.63%`, Appointment Setting `83.59%`, Network Security `82.36%`.

## Other sizes

- Want maximum throughput and `5.25M` FP8 KV on the same 96 GB GPU? See the [1× RTX PRO 6000 EXLR8 k4 recipe](../exlr8-tessera/README.md).
- Want the full BF16 checkpoint (`112 GB` disk / `41 GB` BF16 PLE)? See the [1× RTX PRO 6000 BF16 Tessera recipe](../bf16-tessera/README.md).
- Running on a DGX Spark (128 GB unified memory)? See the [1× DGX Spark Tessera recipe](../../../dgx-spark/1x/bf16-tessera/README.md) or the [1× DGX Spark EXLR8 k4 recipe](../../../dgx-spark/1x/exlr8-tessera/README.md).
- Running on a 32 GB RTX 5090? See the [1× RTX 5090 EXLR8 k4 recipe](../../../rtx-5090/1x/exlr8-tessera/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-fp8-tessera-1x-rtx-pro-6000` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) **`v0.8.0`** (`cebe80fc73e289796c940bb5f0e2ec3f3ba96d00`) or later
- Weights: [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (`96ea0a8503cae69ab63ba4710bce595e50d2998e`)
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8).
