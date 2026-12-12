# Qwen4-35B-A3B on 1× DGX Spark / GB10 (Tessera · MXFP8 + DFlash2)

![Recipe Card](docs/card.png)

Native single-node CUDA inference for **Qwen4-35B-A3B** — 35B-A3B MoE backbone (256 experts, 8 routed + 1 shared), 20B sharded PLE n-gram embedding table (mmap-backed in unified RAM / NVMe), native BF16 vision tower (3D M-RoPE), and native 1,048,576-token hybrid Gated DeltaNet + Qwen Sparse Attention context — on **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** directly from the official unmodified BF16 checkpoint with load-time **MXFP8 repacking of both dense linears and all 256 routed 3D MoE experts**, **`int4_g32` LM head**, **DFlash2 speculative decoding** (`spec:suffix_max = 128`), **3.0M pooled FP8 KV** (`16` slots, optional `--profile kv6m` for **6.0M NVFP4 KV**), `max_batch_rows = 4096`, stateful prefix reuse, guided decoding, and phase-aware model sampling defaults using stock [Tessera v0.7.2](https://github.com/kindlingai/tessera/releases/tag/v0.7.2) (**zero legacy `sm_121` kernel overrides and zero env vars required**).

## Results

Measured 2026-12-12 on 1× NVIDIA DGX Spark (GB10, 128 GB unified / 123 GiB usable, `sm_121a`, local NVMe) using official `bench.py --effort off --streams 1,2,4,8,16` on stock `tesserax v0.7.2` (`e798c2714c015e7439565c445de73d67eaf764f3`):

### Default (`DFlash2` · `3.0M` FP8 KV · `16` slots · `int4_g32` Head)
- **Decode (`C=1`, `T=0`, warm PLE page cache, vs shipped `v0.6.4` MTP-3):** **`141.6 tok/s`** code (`+60.2%` vs `88.4`; `129.9–156.5` 95% CI, `7.3 ms/step`), **`67.2 tok/s`** prose (`-5.4%` vs `71.0`; `64.8–70.1` 95% CI; `+11.1%` vs `v0.7.2` no-drafter `60.5`), **`204.0 tok/s`** structured (`+134.2%` vs `87.1`), **`197.5 tok/s`** counting (`+120.4%` vs `89.6`; `165–173 ms` TTFT; `76.2%` speculative acceptance across `35,484/46,568` draft tokens and `13,059` verify steps = `3.72 tok/step`).
- **Continuous-Batched Concurrency:** **`94.1 tok/s`** (`C=1`, `+16.3%`), **`152.3 tok/s`** (`C=2`, `+33.5%`, `95.4 tok/s` per stream), **`140.3 tok/s`** (`C=4`, 1 stream flagged for split-UTF-8 box-drawing char at token 512), **`212.5 tok/s`** (`C=8`, `+42.0%` vs `149.6`, `41.2 tok/s` per stream), **`260.9 tok/s`** (`C=16`, `23.2 tok/s` per stream).
- **Cold & Cached Prefill:** **`3,207 tok/s`** at 8K (`+139.5%` vs `1,339`; `2.55 s` cold / **`0.12 s`** cached), **`3,923 tok/s`** at 32K (`+95.9%` vs `2,003`; `8.36 s` cold / **`0.13 s`** cached), **`4,027 tok/s`** at 128K (`32.59 s` cold / **`0.13 s`** cached); post-prefill decode **`44.5 / 48.8 / 49.2 tok/s`**.
- **Memory & Headroom:** **`73.19 GiB`** sized (`34.43 GiB` weights + `36.86 GiB` KV + `1.63 GiB` scratch + `0.27 GiB` `load_copy`; `42.92 GiB` sized headroom, **`35.3 GiB`** min `MemAvailable` during full `bench.py`, `59 s` warm boot).
- **Quality, KL & Correctness:**
  - **128K Needle PASS (`130,971` tok, exact recall)**, **Count-200 PASS (`3/3` clean)**, **Stateful Prefix Cache PASS (`445/446`)**.
  - **Exact 248,320-way FP64 KL (`32×1024` Wiki+Code vs BF16 exact):** **`0.04288`** `[0.03563, 0.04973]` (`wiki 0.06131`, `code 0.02445`, `top-1 91.55%`, `top-5 99.65%`, `dPPL +1.00%`; `+0.00942` paired vs `mxfp8` head `0.03346`).
  - **Kernel Spill Audit (`check-kernels --arch sm_121 --max-spills 0`):** **`238/238` kernels, `0/0 B` spills**.
  - **`sampling-sweep.py` PASS (`qwen4` preset, `max_tokens=2048`):** Best region of a **17-cell `T` (`0.6–1.0`) × `min_p` grid** (`8/16` completed cells passed gate; 17th cell did not complete; `1.0000` composite [`100.0%` pass, `100.0%` JSON, `0.0%` loops] plateau across `T=0.8, top_p=0.95, top_k=20, min_p={0.0, 0.05, 0.1}`) -> locked `T=0.8, min_p=0.05`.
  - **Coding-Agent Wire Matrix (`recipe-harness-tests` on locked `T=0.8` `recipe.toml`, zero-telemetry sandbox):** `raw:all` **`PASS` (`33/33`, `0` hard errors)** across Chat, Responses, and Anthropic Messages; Core 5/6 (`pi:all`, `claude-code`, `codex`, `opencode`, `hermes` at `C=4`; `dsh` not installed on test host) **harness verdict `FAIL` on protocol `43/77`** — all **`77/77` tasks completed (`100%`)**, the `33` `codex`/`hermes`/`opencode` runs failed only on sandbox-blocked 3rd-party CLI telemetry egress (`135` blocks), and `1` `pi:anthropic_messages` run hit `unclosed_reasoning` (orphan leading `</think>` token before valid `tool_use`).
  - **Vision Parity PASS (`2/2` PNG `image_url`, run during `T=0.7` cert pass)**, **Cold Anonymous HF Pull PASS** (locked `T=0.8` `recipe.toml`, `empty HOME`, no `HF_TOKEN`: `197 s` fetch BF16+DFlash2, `229 s` cold boot, live completion OK), and **5-min `C=2` Stability Soak PASS** (run during `T=0.7` cert pass: `198` requests, `37,314` completion tokens, `0` errors, `0` loops, `MemAvailable 35.47 -> 35.80 GiB`, `0` swap growth).
- **RealMark RIPAL (`ripal-v19`, `C=1, 2, 4 --probe`, server-default `T=0.7` measured before the sampling sweep locked `T=0.8`, `enable_thinking: false`):** **`1,796.7` Grade `B`** (`16/16` completed on all 3 lanes, `0` API errors, **`96.34%`** prefix cache hit rate across `200` requests, **`4,275 t/s`** `C=1` prefill floor [`+81.3%` vs `2,358`], `45.3%` spec accept / `2.85 tok/step`, `30.42 GiB` min `MemAvailable`): `C=1` **`1,553.8`** (`59.0 t/s` decode, `2,167 t/s` prefill, `100K` ctx, `76.1% C`), `C=2` **`1,744.6`** (`74.4 t/s` agg, `3,014 t/s` prefill, `174K` ctx, `86.2% B`), `C=4` **`2,139.5`** (`106.8 t/s` agg, `2,687 t/s` prefill, `321K` ctx, `91.3% A-`). Compared to the shipped `v0.6.4` run (`1,811.1` RIPAL, `64.9 t/s` `C=1` decode, `41.44 GiB` min `MemAvailable`), overall RIPAL and `C=1` decode (`-9.1%`) are slightly lower under a newer RealMark harness (`ripal-v19` vs `957f600d`, so grades aren't directly comparable across versions), and `MemAvailable` reflects the larger `3.0M` KV pool + DFlash2.

### Optional 6.0M NVFP4 KV Profile (`--profile kv6m`, `16` slots)
- Doubles KV capacity to **`6,291,456` tokens** (`6× 1M` pooled) in `82.60 GiB` sized (`34.43` weights + `46.28` KV + `1.63` scratch + `0.27` `load_copy`; `26.2 GiB` min `MemAvailable`) with virtually identical speed: **`143.7 tok/s`** code (`1` code reply flagged split-UTF-8 box-drawing char at token 512, `0` HTTP/server errors), **`66.2 tok/s`** prose, **`C=1/2/4/8/16`: `92.9 / 147.0 / 163.7 / 208.2 / 259.8 tok/s`** (`0` failed streams), **`3,190 / 3,867 / 4,035 tok/s`** at `8K / 32K / 128K` prefill (`0.13 s` cached TTFT), and exact 248K FP64 KL **`0.04809`** (`+0.00521` paired vs FP8 KV, `top-1 91.20%`, `top-5 99.61%`, `dPPL +1.25%`).

## Quickstart

1. Install **Tessera** (`tesserax >=0.7.2`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Serve directly from this recipe (pulls both the pinned BF16 checkpoint and pinned DFlash2 drafter automatically):

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

Or enable the optional **6.0M NVFP4 KV** profile (`+100%` KV capacity):

```bash
tesserax --recipe . --profile kv6m serve --host 0.0.0.0 --port 8100
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** (`sm_121a`)
- **~117 GB** free local NVMe for the official BF16 checkpoint (`105.84 GiB`, including the 38.2 GiB mmap-backed sharded PLE table) + DFlash2 drafter (`~1.2 GiB`)
- **Tessera** (`tesserax >=0.7.2`)

## Settings

| Setting | Value | Purpose |
|---|---|---|
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears and all 256 routed 3D MoE experts |
| `--head-dtype` | `int4_g32` | Group-32 INT4 LM head (`+13.3%` code / `+4.0%` prose / `+18.2%` post-128K vs `mxfp8` head on GB10 at `+0.0094` KL) |
| `[weights].extra` | `DFlash2-exlr8-k4` | Pinned external DFlash2 speculative drafter (`+60.2%` code, `+134.2%` structured, `-5.4%` prose vs shipped `v0.6.4` MTP-3; `+11.1%` prose vs `v0.7.2` no-drafter) |
| `[lower] compute` | `bf16` | BF16 Blackwell Tensor Core activations (uses native `v0.7.2` BM=4 grouped MXFP8 decode and `mma_mx8` MoE prefill — zero legacy kernel overrides) |
| `[lower] shape` | `spec:suffix_max = 128` | 0-TV suffix speculative matching (`+9.0%` code, `+7.5%` C=1, `+5.5%` C=8, `+3.5%` C=16) |
| `--kv-dtype` | `fp8` (`nvfp4` in `kv6m`) | FP8 KV cache for the 10 Qwen Sparse Attention layers (`3.0M` tokens default, `6.0M` with `--profile kv6m`) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `3145728` (`6291456` in `kv6m`) | `3× 1M` pooled FP8 KV (`+50%` vs `v0.6.4`) leaving `35.3 GiB` min `MemAvailable` for OS + mmap PLE page cache |
| `--slots` | `16` | 16 concurrent continuous-batched slots (`2×` vs `v0.6.4`) |
| `--max-batch-rows` | `4096` | Prefill chunk size matching `v0.7.2` `mma_mx8` grouped MXFP8 MoE throughput |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`0.12–0.13 s` cached TTFT, `96.34%` RealMark hit rate) |
| `--guided` | enabled | Native FSM guided decoding (JSON / grammar constraints) |
| `--sampling-defaults` | `model` | Applies `T=0.8`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.05` from `[config."generation_config.json"]` when requests omit sampling params |

## RealMark agentic load

![RealMark C=1, 2, 4 on 1x DGX Spark](docs/realmark.png)

Measured on the default recipe (`tesserax v0.7.2` `e798c2714`, DFlash2 + `spec:suffix_max = 128`, `int4_g32` head, `3.0M` FP8 KV, `16` slots, `reuse_prefix = true`, `guided = true`) at **server-default `T=0.7` (measured before the sampling sweep locked `T=0.8`)** with `kindlingai/realmark` (`ripal-v19`, `--lanes 1 2 4 --probe`, `--extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'`): **RIPAL `1,796.7` Grade `B`** (`16/16` tasks completed across `C=1`, `C=2`, and `C=4`, `0` API errors, `96.34%` prefix cache hits across `200` requests, `4,275 t/s` `C=1` prefill floor, `30.42 GiB` min host `MemAvailable`).

## Other sizes

- Want maximum throughput on DGX Spark using pre-quantized EXLR8 k4 + DFlash2? See the [1× DGX Spark EXLR8 k4 recipe](../exlr8-tessera/README.md).
- Running on a 96 GB workstation GPU? See the [1× RTX PRO 6000 Tessera recipe](../../../rtx-pro-6000/1x/bf16-tessera/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) **`v0.7.2`** (`e798c2714c015e7439565c445de73d67eaf764f3`)
- Weights: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`)
- Drafter: [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
