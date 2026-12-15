# Qwen4-35B-A3B EXLR8 k2 on 1× Apple Silicon Mac (16 GB)

![Recipe Card](docs/card.png)

Native Apple Silicon Metal inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, Small `10.56 GB` `nf4_row` PLE n-gram table by default via `@1466d791` with optional `40.96 GB` BF16 PLE via `--profile full`, text-only by default via `--vision-path off`) in calibrated **EXLR8 `k2`** with **`int4_g32` dense projections**, **`q4_0` unembed head**, and **host-streamed `embed_tokens`**, engineered and certified on **`tesserax v0.7.7`** to fit cleanly inside stock **16 GB Apple Silicon Macs** (Mac mini M4 16 GB, MacBook Pro M2 / M3 / M4 16 GB, MacBook Air 16 GB) with [Tessera](https://github.com/kindlingai/tessera) and **Tessera.app**.

## Results

Certified `2026-12-14` on a physical **Apple M4 Mac mini** (`applegpu_g16g`, 10-core Metal 4 GPU, `120 GB/s`, macOS 26.6.2) under the strict stock 16 GB macOS Metal working-set cap (`TESSERA_MEMORY=11453246122` = `11.45 GB` / `10.67 GiB`) with official release **`tesserax v0.7.7`** (`db19c1418`, `aarch64-macos`) on the locked `recipe.toml` (`@1466d791` Small `10.56 GB` `nf4_row` PLE default):

### Single-stream decode (`bench.py` `6ea97ff`, `T=0`, 6 runs, `--effort off`, 95% CI)

| Profile (10-core Apple M4, strict 16 GB cap) | Code C=1 | Prose C=1 | Structured C=1 | Counting *(extra)* | Median TTFT |
|---|---:|---:|---:|---:|---:|
| **Default (`64K` FP8 KV, 2 slots, undrafted)** | **35.8** (35.6–35.9) | **37.2** (37.1–37.3) | **37.0** (36.9–37.2) | **36.6** (36.5–36.6) | `465–481 ms` |
| **`--profile dflash` (`28K` FP8 KV, `int4_all` DFlash2)** | **75.2** (67.9–85.7) *(+110%)* | **36.7** (35.2–38.4) *(-1.3%)* | **102.4** (98.4–105.4) *(+177%)* | **96.8** (95.6–98.0) *(+165%)* | `470–495 ms` |

- **vs prior `v0.6.6` default on the same M4 (`32.3 / 32.0 / 31.9` tok/s, `40.5` C=2, `202 / 200` prefill):** `tesserax v0.7.7` default delivers **`+10.8%` code**, **`+16.3%` prose**, **`+16.0%` structured**, **`+18.3%` C=2**, and **`+30.7%–+32.0%` cold prefill**.
- **Speculative acceptance (`--profile dflash`, `/metrics` delta across `bench.py`):** **`81.90%`** (`15,033 / 18,356` draft tokens accepted across `4,478` verify steps = **`4.36 tok/step`**, `706` adaptive skip steps). Kept opt-in because prose is `-1.3%` (`36.7` vs `37.2`, overlapping 95% CI) and context is `28K` vs `64K` default.
- **4-boot interleaved ABBA (`["block_metal:small_n,rows=1..1", 8192]` vs stock `v0.7.7`):** zero-overlap C=1 gains on **code `+1.86%`** (`36.70 -> 37.39`), **prose `+2.04%`** (`36.50 -> 37.24`), and **`C=1` `+1.84%`** (`36.54 -> 37.21`) with `C=2` `-0.53%` (`49.25 -> 48.98`). Copying Mac Studio's `picked_trellis_metal:group_min_rows=128` regressed 10-core M4 (`-14.5%` code / `-18.5%` C=1 on `dflash`) and was rejected.

### Concurrency & cold prefill (`bench.py` `6ea97ff`, Apple M4, strict 16 GB cap)

| Profile | `C=1` Agg (per-stream, TTFT p50) | `C=2` Agg (per-stream, TTFT p50) | Cold Prefill 8K (cached TTFT, dec) | Cold Prefill 32K (cached TTFT, dec) |
|---|---:|---:|---|---|
| **Default (`64K` FP8 KV)** | **36.2** (36.2, `0.491 s`) | **47.9** (27.7, `0.811 s`) | **264 tok/s** (`31.11 s` / `0.41 s` cached, `34.1` dec) | **264 tok/s** (`124.13 s` / `0.39 s` cached, `34.9` dec) |
| **`--profile dflash` (`28K` FP8 KV)** | **47.3** (50.3, `0.494 s`) | **62.1** (37.8, `0.765 s`) | **272 tok/s** (`30.21 s` / `0.39 s` cached, `33.7` dec) | — *(exceeds `28K` ctx)* |

- **124K salted needle recall (`--profile ctx128k`, `128K` INT4 KV):** **PASS** (`COBALT-FALCON-9472` recalled at `123,803` prompt tokens, `15.0%` depth, `209.7 tok/s` cold INT4-KV prefill in `590.5 s`).

### Quality, agent benchmarks & end-to-end verification

- **Memory fit (`tesserax v0.7.7 size --boot`, strict `11.45 GB` cap):** Default needs **`11.13 GB`** (`11,132,104,192 B`: `9.71 GB` weights, `1.00 GB` `64K` FP8 KV, `0.14 GB` scratch, `0.29 GB` load copy; **`+321 MB`** static headroom, **`10.45 GB`** boot peak / **`+1.00 GB`** boot headroom, `10.18 s` load, `9.54 GiB` live `/v1/models` resident, **`0` fallback sites**; paged KV boots at `32,768` rows and expands on demand to `65,536`). All 6 profiles fit `<= 11.45 GB` (see [Profiles](#profiles)).
- **BusinessMark Light (`kindlingai/businessmark` `9739e2f`, `bm-light-v1`, `6×1`, `T=0.7 / top_p=0.95 / top_k=20 / min_p=0.1`, `--preserve-reasoning`):**
  - **`--profile ctx128k` (`C=2`):** **`53.98%` Light / `78.28%` (`±3.4` pts) predicted full Quality**, **`0` API errors** (`6/6` episodes scored, `3/6` pass, `2/6` solved `>= 0.95`, `0%` hard fail, `0` `unsafe_action`, `68.97%` raw task mean, `94.36%` prompt cache hit rate [`2.98M / 3.16M`], `19.7` output tok/s, `211.9 min` wall, `68 / 584` [`11.6%`] hallucinated tool args). Per-task scores: `bm-acct-03` **`0.948`** (`PASS`, `76` tools), `bm-sec-03` **`1.000`** (`PASS`, `91` tools), `bm-web-03` **`1.000`** (`PASS`, `143` tools), `bm-web-01` raw `0.900` (`128/133` checks, `156` tools, zeroed to `0.0` in `bm-light-v1` on `critical_failed`), `bm-appt-03` `0.185` & `bm-ops-02` `0.105` (`empty_response` after `3×` `32K` thinking turns).
  - **Default `64K` note:** Scored `bm-acct-03 = 1.000` (`76` tools) before hitting `HTTP 400` (`33,696` prompt + `32,768` `max_tokens` = `66,464 > 65,536`). Use **`--profile ctx128k`** for agent loops that request `max_tokens = 32768` over long multi-turn histories.
- **RealMark (`kindlingai/realmark` `9ee7e1f`, `enable_thinking: false`, server-default `T=0.7`):**
  - Default `64K` `--probe-only`: **PASS** (`14/14` API checks, `16/16` idle `0.46 s`, `35.9 t/s` dec, `C=1 35 t/s`; RealMark's `70.9K` prime exceeds `64K` -> `HTTP 400`).
  - `--profile ctx128k` `--probe`: **PASS** (`14/14` API, `16/16` idle `0.48 s`, `70,917`-tok prime in `330.63 s` + `103K` depth in `151.03 s`, `100%` prefix cache hit in `0.68 s`, `0.38 s + 266 t/s [220 at 71K]`, `36.4 t/s` dec). Official `C=1` warmup stopped (`0/16`, `0` server errors) because cold `70.9K` INT4-KV prefill on 10-core M4 (~`330 s`) exceeded RealMark's fixed `60 s` response deadline twice.
- **Sampling hygiene (`sampling-sweep.py --preset qwen4`):** Across the 17-arm flat sweep, every `min_p=0.05` arm looped (`4.2%`), while `min_p >= 0.1` at `T >= 0.7` had `0.0%` loops. Locked server-default split **`T=0.7 / think_temperature=1.0 / top_p=0.95 / top_k=20 / min_p=0.1`** **PASSED** (`gate_ok=true`, `0.9250` composite, `91.7%` pass, **`100.0%` strict JSON [`6/6`]**, **`0.0%` loops**, **`0.0%` think errors**, `8.3%` trunc [`2` `prose_prefix_cache`]).
- **Coding-agent harness matrix (`recipe-harness-tests` `c822f22`, `macos-sandbox-exec`):** Default `raw:all` **`33/33` PASS** (`0` errors) and `--profile dflash` `raw:all` **`33/33` PASS** (`0` errors). Default Core 5 (`--forced-context-chars 32000`, `420 s` cap; `dsh` not installed): **`70/77` (`90.9%`) tasks OK** (combined `103/110 = 93.6%`), **`0`** server/wire/SSE/JSON/parser/loop errors — `pi:all` `30/33` (`3` timeout), `claude-code` `10/11` (`1` timeout `escaping_edit`), `codex` `11/11` OK (`33` OS-blocked client telemetry egress + `1` timeout), `opencode` `10/11` OK (`44` egress + `1` timeout `multi_file_bugfix`), `hermes` `9/11` OK (`72` egress + `2` local CLI startup deadline crashes at `0` turns).
- **Multimodal, compact smoke, soak & cold anonymous pull:** `--profile vision` **`3/3` PASS** (OCR `MAC16-V077-OK` `1.89 s`, color geometry `1.33 s`, bar chart `B` `2.95 s`, `9.98 GB` resident); `--profile compact` live chat smoke **PASS** (`10.17 GB` resident); 5-min `C=2` default soak **PASS** (`86/86` OK, `15,365` tok in `316.09 s`, `48.61` agg tok/s, `0` errors, `0` loops; post-soak RSS `6.72 GiB`, swap `838.62 MB`); cold anonymous HF pull + boot + `/v1/models` **PASS** (empty `HOME`, zero `HF_TOKEN`, `38 GB` `.cache/tessera`, `486 s` pull+ready, `14.65 s` load / `16.8 s` ready, `10.24 GB` resident; HTTP 200 chat smoke returned a model refusal to the `ANON-PULL-OK` prompt string).
- **Inherited weights-bundle KL vs BF16 (`V = 248,320`):** Published `@small` (`10.56 GB` `nf4_row` PLE) `k2` BF16-dense reference: `WikiText 0.17493`, `H2H 0.16956` (`85.25%` top-1), `Final 0.35597` (Full BF16 PLE `k2` paired `mw-KL 0.2394`, `87.89%` top-1, WikiText-2 PPL `7.412`; `INT4_G32` dense + `Q4_0` head + FP8 KV on Metal was not separately KL-measured).
- **M2 compatibility:** Does **not** set `[lower] compute = "bf16"` so Apple M2 (`applegpu_g14g`/`g14s`, `msl_bfloat = false`) stays supported (live M2 Max compatibility previously verified on `applegpu_g14s` with `0` fallbacks).

## Quickstart

1. Install **Tessera** `v0.7.7` or later (`tesserax-darwin-arm64`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Fetch this recipe and start the server (`tesserax` downloads only `k2` experts, shared `dense/`, and Small `10.56 GB` `nf4_row` `ple/` — measured `38 GB` in `.cache/tessera` on a cold anonymous pull):

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-mac-16gb && cd qwen4-35b-a3b-exlr8-tessera-1x-mac-16gb
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

Or let Tessera select the matching Apple Silicon RAM tier automatically (`16 GB` -> `mac-16gb`, `24 GB` -> `mac-mini-m4`, `32–48 GB` -> `mac-mini-m4-pro`, `64–256 GB` -> `mac-studio`):

```bash
tesserax --recipe kindling:qwen4-35b-a3b serve --host 0.0.0.0 --port 8100
```

Optional profiles on the same recipe folder:

```bash
# 2-3x faster code & structured decode with adaptive DFlash2 (11.43 GB, 28K FP8 KV, 2 slots):
tesserax --recipe . --profile dflash serve --host 0.0.0.0 --port 8100

# 128K context via INT4 KV for long agent sessions (11.34 GB, 128K INT4 KV, 2 slots):
tesserax --recipe . --profile ctx128k serve --host 0.0.0.0 --port 8100

# Extra headroom for heavy laptop multitasking (10.67 GB, 32K FP8 KV, 1 slot):
tesserax --recipe . --profile compact serve --host 0.0.0.0 --port 8100

# Multimodal vision enabled (11.36 GB, 16K FP8 KV, 1 slot + BF16 ViT):
tesserax --recipe . --profile vision serve --host 0.0.0.0 --port 8100

# Full 40.96 GB BF16 PLE (@161790ba, NVMe-streamed, +30.40 GB SSD):
tesserax --recipe . --profile full serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion:

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about running a 35B MoE in 16 GB."}],
  "max_tokens": 128
}'
```

## What you need

- **1× Apple Silicon Mac with 16 GB unified memory** (certified on 10-core Apple M4 under strict `11.45 GB` Metal working-set cap; compatible with 16 GB Mac mini M4, MacBook Pro M2 / M3 / M4, MacBook Air, and iMac)
- **`>= 42 GB` free space** on fast internal Apple NVMe SSD (`38 GB` measured on cold anonymous HF pull for default `k2` + `dense/` + `10.56 GB` Small `nf4_row` `ple/`; `~40 GB` with `--profile dflash`; `~70 GB` free for `--profile full` with `40.96 GB` BF16 `ple/`)
- **Tessera** `v0.7.7` or later (`tesserax-darwin-arm64`) or **Tessera.app**

## Settings

| Setting (`recipe.toml`) | Value | Purpose |
|---|---|---|
| `weights.hf` | `@1466d791` | Pre-Q8 Small `10.56 GB` `nf4_row` PLE edition; keeps BF16 dense projections so `tesserax` repacks them to `int4_g32` (`11.13 GB` total vs `11.47 GB` before KV on `@d3642c14` `Q8_0`) |
| `serve.manifest` | `k2` | 2 bpw `mul1` routed experts (`8.06 GB`) |
| `serve.weight_dtype` | `int4_g32` | Repacks aligned BF16 dense projections (`3.57 GB -> 1.00 GB`, saving `2.56 GB`) on Metal |
| `serve.head_dtype` | `q4_0` | Group-32 `Q4_0` unembed head (`0.29 GB` vs `1.02 GB` BF16), also shrinking `load_copy` to `0.29 GB` |
| Host `embed_tokens` | default on | Streams `embed_tokens` (`1.02 GB`) from host/NVMe with zero quality loss |
| `serve.vision_path` | `off` | Skips the `0.91 GB` BF16 ViT tower by default (re-enable via `--profile vision`) |
| `serve.kv_dtype` | `fp8` | Native Metal FP8 paged KV cache (`1.00 GB` at `64K` tokens; boots at `32K` rows and grows on demand to `64K`) |
| `serve.max_model_len` / `kv_cache_tokens` | `65536` | `64K` context window (`28K` in `dflash`, `128K` INT4 KV in `ctx128k`, `32K` in `compact`, `16K` in `vision`) |
| `serve.slots` / `max_batch_rows` | `2` / `256` | Up to 2 concurrent streams (`47.9` agg tok/s default, `62.1` on `dflash`) with `143 MB` Metal scratch |
| `serve.reuse_prefix` | `true` | Prefix KV reuse (`0.39–0.41 s` cached TTFT at `8K–32K`; `94.36%` prompt cache on BusinessMark Light) |
| `serve.guided` | `true` | Enables grammar / JSON-schema guided decoding |
| `lower.shape` | `block_metal:small_n,rows=1..1 = 8192` | 4-boot ABBA-verified `+1.9%` M4 C=1 decode win scoped strictly to `rows=1..1` so C=2, prefill, and DFlash2 verify stay untouched |
| `serve.sampling_defaults` | `model` | Loads verified split `T=0.7`, `think_temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.1` (`0.0%` loops, `100.0%` strict JSON) |

**Client tips for multi-turn & thinking sessions:**
- To avoid `<think>` prompt bloat across long multi-turn chats, pass `"chat_template_kwargs": {"preserve_thinking": false}` per request.
- Upstream Qwen4 recommends `presence_penalty = 0.0` in thinking mode (`1.5` in non-thinking mode); raising `presence_penalty` (`0–2`) helps break repetition or overthinking spirals at the risk of occasional language mixing or a slight quality drop.

## Profiles

All 6 profiles in `recipe.toml` fit inside the stock `11.45 GB` (`10.67 GiB`) 16 GB Apple Silicon Metal working-set limit:

| Profile | Manifest / Extras | Context & KV | Slots | Static need (`size`) | Boot peak (`size --boot`) | Headroom vs `11.45 GB` | Best for |
|---|---|---|---:|---:|---:|---:|---|
| *(default)* | `k2` · Small `nf4_row` PLE (`@1466d791`) | `64K` FP8 KV | 2 | **11.13 GB** | **10.45 GB** (`10.18 s`) | `+321 MB` static (`+1.00 GB` boot) | Balanced daily coding & chat (`64K` ctx, `0` fallbacks) |
| `--profile dflash` | `k2` + `int4_all` DFlash2 (`@ec4c13c2`, adaptive) | `28K` FP8 KV | 2 | **11.43 GB** | **11.15 GB** (`14.29 s`) | `+22.5 MB` static (`+307 MB` boot) | `2.1–2.8×` faster code (`75.2`), JSON/structured (`102.4`), `C=2` (`62.1`) |
| `--profile ctx128k` | `k2` · Small `nf4_row` PLE | `128K` INT4 KV | 2 | **11.34 GB** | **10.30 GB** (`10.06 s`) | `+111 MB` static (`+1.15 GB` boot) | Long single-session context & agent loops with `max_tokens=32768` |
| `--profile compact` | `k2` · Small `nf4_row` PLE | `32K` FP8 KV | 1 | **10.67 GB** | **10.38 GB** (`9.89 s`) | **`+786 MB`** static (`+1.07 GB` boot) | Heavy desktop / browser multitasking alongside local inference |
| `--profile vision` | `k2` + full BF16 ViT (`vision_path="auto"`) | `16K` FP8 KV | 1 | **11.36 GB** | **11.08 GB** (`10.21 s`) | `+91 MB` static (`+376 MB` boot) | Image OCR, charts, and multimodal prompts (`3/3` PASS) |
| `--profile full` | `k2` · Full `40.96 GB` BF16 PLE (`@161790ba`) | `64K` FP8 KV | 2 | **11.13 GB** *(static sized)* | — *(not boot-smoked)* | `+321 MB` static | Higher PLE fidelity (`+30.40 GB` NVMe SSD, streamed on demand) |

*(Note: Never stack `--mtp` with `--profile dflash` on Qwen4 DeltaNet layers.)*

## Apple Silicon RAM tiers and how 16 GB fit works

Why `@1466d791` instead of the newer `@d3642c14` (`Q8_0` dense/head) revision used by `24 GB+` Macs? On `tesserax v0.7.7`, the weight repacker only repacks BF16 dense projections to `int4_g32` (`q8_0` tensors are loaded as-is), which pushes `@d3642c14` to `11.47 GB` **before KV cache** — over the `11.45 GB` 16 GB Mac ceiling. Pinning `@1466d791` keeps byte-identical `k2` routed experts and `10.56 GB` Small PLE while repacking BF16 dense projections to `int4_g32` + `q4_0` head (`11.13 GB` including `64K` FP8 KV):

| Unified RAM | Metal working set | Auto-selected tier | `tesserax size` need | PLE placement |
|---:|---:|---|---:|---|
| **16 GB** | **~11.45 GB** | **`k2` + `int4_g32`** (`mac-16gb`) | **11.13 GB** (`64K` FP8 KV, 2 slots, text-only; opt-in `dflash`/`ctx128k`/`vision`) | Streamed on demand from internal NVMe |
| 24 GB | ~19.07 GB | **`bit275` (`Q8_0`)** (`mac-mini-m4`) | 18.95 GB (`128K` FP8 KV, 2 slots, DFlash2, Vision) | Streamed on demand from internal NVMe |
| 32 / 36 / 48 GB | ~26.8–38.6 GB | **`k3`** (`mac-mini-m4-pro`) | 21.28 GB (`256K` FP8 KV, 4 slots, Vision) | Partial OS page cache + internal NVMe |
| 64 / 96 / 128 / 256 GB | ~51.5–257 GB | **`k4` (`Q8_0`)** (`mac-studio`) | 38.90 GB (`64 GB` small) / 51.06 GB (`96–128 GB`) / 75.90 GB (`192 GB+`, `2M` BF16 KV, 8 slots, DFlash2) | Hot OS page cache (`100%` RAM-resident on `96 GB+`) |

Keep the weights directory on fast internal Apple NVMe SSD rather than an external USB drive so Layer-1 PLE n-gram and `embed_tokens` lookups stay low-latency.

## Host RAM options (Full vs Small PLE)

Qwen4-35B-A3B stores a large Layer-1 Per-Layer Embedding (PLE) n-gram table in host RAM / SSD (outside GPU VRAM). Two pinned pre-Q8 revisions of `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` trade host/disk footprint against a small KL delta with `0 B` Metal working-set change:

| Variant | Pinned revision | PLE table size (disk & host RAM) | Delta vs Full | GPU VRAM delta | Published `k4` KL vs BF16 (`WikiText` / `H2H` / `Final`) | Min `tesserax` |
|---|---|---:|---:|---:|---|---|
| **Full PLE (BF16)** | `@161790ba` (`--profile full`) | `40.96 GB` (`38.15 GiB`) | baseline | `0 B` | `0.03335` / `0.06138` / `0.10810` | `>=0.7.7` |
| **Small PLE (`nf4_row`)** | `@1466d791` *(default)* | `10.56 GB` (`9.83 GiB`) | **`-30.40 GB` (`-74.2%`)** | **`0 B`** | `0.03688` / `0.06840` / `0.11736` | `>=0.7.7` |

This 16 GB Mac recipe defaults to **Small PLE (`@1466d791`)** and was benchmarked end-to-end on that default to save `30.40 GB` of internal SSD and memory pressure under 16 GB unified memory. Pass `--profile full` to use the Full `40.96 GB` BF16 PLE table (`@161790ba`, NVMe-streamed, same `11.13 GB` static Metal need; static-sized only on `v0.7.7`). Note that on tool-calling agents, Full BF16 PLE produces fewer hallucinated tool arguments than `nf4_row` PLE when internal SSD space permits.

## Other sizes

- **24 GB Apple Silicon (`bit275`, `Q8_0` dense + DFlash2 + Vision):** [1× Mac mini (M4) EXLR8 `bit275`](../../../mac-mini-m4/1x/exlr8-tessera/README.md) (`18.95 GB`, `128K` FP8 KV, DFlash2, Vision)
- **32–48 GB Apple Silicon (`k3`):** [1× Mac mini (M4 Pro) EXLR8 `k3`](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md) (`21.28 GB`, `256K` FP8 KV, 4 slots, Vision)
- **64–256 GB Apple Silicon (`k4`, `Q8_0` dense + DFlash2):** [1× Mac Studio EXLR8 `k4`](../../../mac-studio/1x/exlr8-tessera/README.md) (`38.90 GB` small / `51.06 GB` full / `75.90 GB` `2M` BF16 KV, 8 slots, DFlash2, Vision)
- **NVIDIA RTX GPUs (`k2` / `bit250` / `k4`):** [16 GB RTX 4080 (`k2`)](../../../rtx-4080/1x/exlr8-tessera/README.md), [24 GB RTX 3090 (`bit250`)](../../../rtx-3090/1x/exlr8-tessera/README.md), [32 GB RTX 5090 (`k4`)](../../../rtx-5090/1x/exlr8-tessera/README.md), [96 GB RTX PRO 6000 (`k4`)](../../../rtx-pro-6000/1x/exlr8-tessera/README.md)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) / [2× DGX Spark EXLR8 `k4`](../../../dgx-spark/2x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-mac-16gb` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.7.7` (`tesserax-darwin-arm64`; certified on official release `v0.7.7` `db19c14181fb73b92fc6e582f2fa30cfbdebe003`)
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`1466d79114ed2ba5f14226b1fa79220a3531eaf7` default Small `nf4_row` PLE; `161790ba2d977a2e954fbef3b63a50f693418761` via `--profile full`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)
- Drafter (`--profile dflash`): [kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4) (`ec4c13c2345b646b92a2dcff0f6715f6da517fb8`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
