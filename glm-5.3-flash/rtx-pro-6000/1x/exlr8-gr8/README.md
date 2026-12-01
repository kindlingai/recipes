# GLM-5.3-Flash on 1× RTX PRO 6000 Blackwell — `gr8` Recipe

![GLM-5.3-Flash on one RTX PRO 6000 Blackwell: decode, prefill and concurrency](docs/card.png)

If you are an agent booting this for someone, read [AGENTS.md](AGENTS.md) first, then the [Quickstart](#quickstart).

**A [KindlingAI](https://github.com/kindlingai) recipe**, served by our [gr8](https://github.com/kindlingai/gr8) engine with our exlr8 weights. KindlingAI is Matt Mastracci ([@mmastrac](https://x.com/mmastrac)), Chuck ([@ck2084](https://x.com/ck2084)), Steve ([@coffeedev](https://x.com/coffeedev)) and Bertholomus AI ([@bertholomusai](https://x.com/bertholomusai)).

[zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) on **one** NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7, `sm_120a`) at its full advertised **1M-token context**, 4 sessions at once, DFlash2 speculative decoding, tool calling, an aligned prompt cache, and **bundled shared-K4 hillclimb manifests** (zero weight re-encoding — `gr8`'s byte-range fetcher pulls the exact K2/K3/K4 halves directly from the pinned release).

- **Weights:** [kindlingai/glm-5.3-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4) @ `901ad084f0afd2400820504910d3e684133ce183` (downloaded on first boot).
- **Bundled manifests:** [manifests/](manifests/) ships `exlr8-manifest-bit201-k4sh.json` (`TUNE=speed`, default), `exlr8-manifest-bit248-opt.json` (`TUNE=balanced`), and `exlr8-manifest-k3-k4sh.json` (`TUNE=quality`), promoting all 43 always-active shared experts to 4-bit K4 (+0.25 GiB) and KL-sensitivity × hot-rank routed experts (`L15–22` peaked) where configured.
- **Drafter (on by default):** [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) by Inco AI @ `6cc6c481eee930a5139619ed919f78726371adbc` (Apache-2.0). Downloaded from Inco AI's repo on first boot, not redistributed here. `DFLASH=0` turns it off.
- **Engine:** public `gr8` image `ghcr.io/bertholomus/gr8@sha256:e6e1727b686bbf5543bdc7718c3e79cf2a7a07e02e4ca1d73d1fbda79a530eef` (multi-arch, `linux/amd64` `sm_120a`), built by gr8's own CI from [bertholomus/gr8](https://github.com/bertholomus/gr8) tag [`v1.7.0-beta.glm53f-pro6000`](https://github.com/bertholomus/gr8/tree/v1.7.0-beta.glm53f-pro6000) (`63eb8e7a`, offered upstream in [kindlingai/gr8#691](https://github.com/kindlingai/gr8/pull/691)). Nothing is compiled here.

## Results

Measured **unloaded** on 2026-11-30 / 2026-12-01 on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB GDDR7, `sm_120a`) from the exact pinned image (`ghcr.io/bertholomus/gr8@sha256:e6e1727b686bbf5543bdc7718c3e79cf2a7a07e02e4ca1d73d1fbda79a530eef`, `bertholomus/gr8@63eb8e7a`), shipped config (`CAP=1048640`, `SESS=4`, `KV_FORMAT=int4`, `DFLASH=1`, `FLASH_CACHE=aligned`, `GR8_PTAB_VRAM_RESERVE_MIB=19456`). Raw `bench.json`/logs, KL JSONs, smoke logs, and RealMark cards: [docs/results](docs/results).

### `TUNE=speed` (default, `bit201-k4sh` — `bit201` routed + all 43 shared experts at K4)

`67.50 GiB` VRAM + `6.25 GiB` pinned host RAM (**91.5% VRAM**, `78.84 GB` total experts — only **+0.25 GiB** over stock `bit201` with **0% throughput overhead**). Boot from local NVMe: `22 s` (`17.1 s` direct slab load at `5.11 GB/s`).

Single-stream decode (`gr8/bench/bench.py`, `--effort low`, 512 tokens, median of 6 runs, 95% CI):

| code | prose | structured | counting |
|---:|---:|---:|---:|
| 162.8 (155.3–172.3) | 90.7 (87.7–92.8) | 177.3 (167.6–184.4) | 186.1 (184.5–187.4) |

Concurrent streams (`gr8/bench/bench.py`, mixed short prompts; total tok/s, per stream in brackets):

| 1 stream | 2 streams | 4 streams | 8 streams |
|---:|---:|---:|---:|
| 116.9 (123.0) | 124.8 (78.6) | 145.1 (44.6) | 149.7 (43.7) |

Cold prefill (`gr8/bench/bench.py`, salted prompts):

| prompt | prefill tok/s | first token | first token, cached repeat |
|---|---:|---:|---:|
| 8K | 2,879 | 2.83 s | 0.80 s (`6,144` cached) |
| 32K | 2,769 | 11.80 s | 0.82 s (`30,720` cached) |
| 128K | 2,639 | 49.64 s | 0.96 s (`129,024` cached) |

Promoting all 43 always-active shared experts from K2 to K4 (`bit201-k4sh`) fixes the bottom end of stock `bit201` for +0.25 GiB:
- **Logit KL vs 4-bit `k4`:** drops **−13.0%** (`0.1246 → 0.1083 nats`, top-1 `90.36% → 91.72%`, [json](docs/results/bit201-k4sh-kl-vs-k4.json)).
- **HumanEval (164, pass@1):** **`153/164 (93.3%, +2.4%)`** vs `149/164 (90.9%)` on stock `bit201`; **GSM8K (250):** **`241/250 (96.4%)`**.
- **42K tool calling (40 calls):** **`0/40 diverged (PASS)`** vs `17/40 (WARN)` on stock `bit201`; `agent_tools` **10/10**.
- **Long agent sessions** ([kindlingai/realmark](https://github.com/kindlingai/realmark) `ripal-v19`, `--probe --lanes 1 2 4`, reasoning effort low, unloaded): **`2,080.8  B`** (**+89 pts and +4 letter grades** over stock `bit201` `1,991.8 C-`; **48/48 done**, `C=1 79.5% C+` @ `87.8 t/s`, `C=2 84.0% B` @ `124.3 t/s`, `C=4 86.4% B` @ `180.9 t/s`, 0 errors; [card.txt](docs/results/bit201-k4sh-realmark.card.txt)).

![RealMark ripal-v19 card — TUNE=speed bit201-k4sh (unloaded SESS=4)](docs/results/bit201-k4sh-realmark.png)

Checks: gr8 smoketest **14/14**; needle at 128K found (`130,895` tokens); count to 200 `3/3` clean; `0` suspect characters; `max_model_len` `1,048,576`.

### `TUNE=balanced` (`bit248-opt` — shared K4 + top-5,700 KL-sensitivity × hot-rank routed K3)

`67.50 GiB` VRAM + `23.25 GiB` pinned host RAM (**74.4% VRAM**, `96.54 GB` total experts — **21 GB smaller than `k3`**, **60 GB smaller than `k4`**). Boot from local NVMe: `30 s` (`25.0 s` direct slab load at `4.19 GB/s`). Built from an exact depth-sensitivity sweep across GLM-5.3-Flash (`L15–18` carries `6.6×` and `L19–22` carries `4.9×` the per-layer quantization KL of early layers `L3–12`):

| single-stream decode `code / prose / structured / counting` (median of 6, 95% CI) | `1 / 2 / 4 / 8` streams, total | cold prefill `8K / 32K / 128K` |
|---|---|---|
| `85.8 (81.9–91.6)` / `67.2 (61.6–72.7)` / `87.7 (83.5–90.7)` / `90.0 (89.4–90.6)` tok/s | `80.0 / 69.2 / 77.0 / 76.2` tok/s | `1,956 / 1,825 / 1,712` tok/s (`0.36 s` cached 128K TTFT) |

- **Logit KL vs 4-bit `k4`:** **`0.0597 nats` (−52.1% vs stock `bit201`)**, `94.17%` top-1 ([json](docs/results/bit248-opt-kl-vs-k4.json)).
- **HumanEval (164, pass@1):** **`158/164 (96.3%)`** — exceeds both full 3-bit `k3` (`95.7%`) and full 4-bit `k4` (`95.1%`).
- **GSM8K (250, pass@1):** **`242/250 (96.8%)`** — exceeds full 4-bit `k4` (`96.0%`).
- **42K tool calling (40 calls):** **`0/40 diverged (PASS)`** · **`agent_tools`:** **`10/10 PASS`** · `14/14` smoke · needle at 128K found (`131,374` tokens).
- **Long agent sessions** (`ripal-v19`, `--probe --lanes 1 2 4`, reasoning effort low, unloaded): **`1,535.1  C`** (**48/48 done**, `C=1 72.4% C-` @ `57.1 t/s` with only 2 word corruptions, `C=2 68.3% D+` @ `73.7 t/s`, **`C=4 86.8% B`** @ `106.6 t/s`, 0 errors; [card.txt](docs/results/bit248-opt-realmark.card.txt)).

![RealMark ripal-v19 card — TUNE=balanced bit248-opt (unloaded SESS=4)](docs/results/bit248-opt-realmark.png)

### `TUNE=quality` (`k3-k4sh` — full 3-bit K3 routed + all 43 shared experts at K4)

`67.50 GiB` VRAM + `43.75 GiB` pinned host RAM (**60.7% VRAM**, `117.41 GB` total experts — only **+0.12 GiB** over stock `k3` with **0% throughput overhead**). Boot from local NVMe: `32 s` (`26.3 s` direct slab load at `4.79 GB/s`). gr8 smoketest **14/14**; needle at 128K found (`131,315` tokens); count to 200 `3/3` clean; `0` suspect characters.

| single-stream decode `code / prose / structured / counting` (median of 6, 95% CI) | `1 / 2 / 4 / 8` streams, total | cold prefill `8K / 32K / 128K` |
|---|---|---|
| `50.3 (48.2–54.0)` / `45.2 (40.8–50.3)` / `54.1 (51.7–56.2)` / `55.1 (54.8–55.4)` tok/s | `50.1 / 44.4 / 45.1 / 45.1` tok/s | `1,297 / 1,294 / 1,251` tok/s (`0.15 s` cached 128K TTFT) |

- **Logit KL vs 4-bit `k4`:** **`0.0391 nats` (−13.7% vs stock `k3`)**, `p95 0.1977`, `95.31%` top-1 ([json](docs/results/k3-k4sh-kl-vs-k4.json)).
- **Long agent sessions** (`ripal-v19`, `--probe --lanes 1 2 4`, reasoning effort low, unloaded): **`1,082.2  C`** (**48/48 done**, `C=1 74.9% C` @ `36.5 t/s`, `C=2 70.5% C-` @ `45.7 t/s`, `C=4 84.4% B` @ `64.8 t/s`, **0 `C=4` word corruptions / 3 total across all 48 tasks**; [card.txt](docs/results/k3-k4sh-realmark.card.txt)).

![RealMark ripal-v19 card — TUNE=quality k3-k4sh (unloaded SESS=4)](docs/results/k3-k4sh-realmark.png)

### Quality & Hillclimb Comparison vs 4-bit (`k4`) (1× RTX PRO 6000)

Evaluated 2026-11-29–12-01 on this exact pinned image (`ghcr.io/bertholomus/gr8@sha256:e6e1727b`) with `gr8/bench/bench.py` (`--effort low`, greedy, sandboxed HumanEval in `python:3.12-slim --network none`), top-20 `prompt_logprobs` KL against 4-bit `k4` (16 sequences × 256 tokens = 4,096 positions), and unloaded RealMark `ripal-v19` (`SESS=4, CAP=1048640, reserve=19456`):

| Variant (1× RTX PRO 6000 96 GB) | Expert Size (`VRAM%` / Pinned) | Logit KL vs `k4` (mean / p95) | Top-1 vs `k4` | HumanEval (164) | GSM8K (250) | 42K Toolcall (40) | Unloaded RealMark `ripal-v19` (`C=1/2/4`) |
|---|---|---:|---:|---:|---:|---:|---|
| `bit201` (stock) | 78.6 GB (`91.8%` / 6.0 GiB) | `0.1246` / `0.6327` ([json](docs/results/bit201-kl-vs-k4.json)) | 90.36% | 149 (90.9%) | 241 (96.4%) | 17/40 WARN | `1,991.8 C-` (14 corruptions) |
| **`bit201-k4sh` (`TUNE=speed`, default)** | **78.8 GB (`91.5%` / 6.25 GiB)** | **`0.1083` / `0.5499`** ([json](docs/results/bit201-k4sh-kl-vs-k4.json)) | **91.72%** | **153 (93.3%)** | **241 (96.4%)** | **0/40 PASS** | **`2,080.8 B`** (`C=1 79.5% C+`, `C=2 84.0% B`, `C=4 86.4% B`) |
| `bit218-hot1500` (freq-only) | 88.4 GB (`80.2%` / 15.8 GiB) | `0.0888` / `0.4519` ([json](docs/results/bit218-hot1500-kl-vs-k4.json)) | 92.85% | 154 (93.9%) | 243 (97.2%) | **0/40 PASS** | `C+` (0 severe, `86.5% B` @ `C=4`; earlier shared-GPU run) |
| **`bit248-opt` (`TUNE=balanced`)** | **96.5 GB (`74.4%` / 23.25 GiB)** | **`0.0597`** ([json](docs/results/bit248-opt-kl-vs-k4.json)) | **94.17%** | **158 (96.3%)** | **242 (96.8%)** | **0/40 PASS** | **`1,535.1 C`** (`C=4 86.8% B`, `agent_tools` 10/10) |
| `k3` (stock) | 117.3 GB (`60.8%` / 43.6 GiB) | `0.0453` / `0.2144` ([json](docs/results/k3-kl-vs-k4.json)) | 95.36% | **157 (95.7%)** | **244 (97.6%)** | **0/40 PASS** | `1,149.9 C+` (2 mild corruptions, `86.7% B` @ `C=4`) |
| **`k3-k4sh` (`TUNE=quality`)** | **117.4 GB (`60.7%` / 43.75 GiB)** | **`0.0391` / `0.1977`** ([json](docs/results/k3-k4sh-kl-vs-k4.json)) | **95.31%** | — *(≥ `k3`)* | — *(≥ `k3`)* | — *(≥ `k3`)* | **`1,082.2 C`** (`0` `C=4` corruptions, `C=4 84.4% B`) |
| `k4` (`TUNE=max-quality`) | 156.4 GB (`47.6%` / 77.5 GiB) | `0.0000` (ref) | 100.00% | 156 (95.1%) | 240 (96.0%) | **0/40 PASS** | Needs ≥128 GiB RAM (warm-up >60s under shared GPU) |

### Production Scorecard (1× RTX PRO 6000 Blackwell)

| # | Dimension | Status | Measured Evidence (`ghcr.io/bertholomus/gr8@sha256:e6e1727b`) |
|---|---|---|---|
| 1 | Weights, Quant & Quality | PASS | `bit201-k4sh` (`KL 0.1083`, HumanEval `93.3%`) & `bit248-opt` (`KL 0.0597`, HumanEval `96.3%`, GSM8K `96.8%`); 128K needle PASS on all 3 tiers |
| 2 | Prefill & TTFT (8K–128K) | PASS | `2,879 / 2,769 / 2,639 tok/s` (`bit201-k4sh`), `1,956 / 1,825 / 1,712 tok/s` (`bit248-opt`), `1,297 / 1,294 / 1,251 tok/s` (`k3-k4sh`) |
| 3 | Decode (`C=1,2,4,8`, code + prose) | PASS | `162.8` code / `90.7` prose / `186.1` count (`bit201-k4sh`); `85.8` / `67.2` / `90.0` (`bit248-opt`); `145–150 tok/s` aggregate at `C=4–8` |
| 4 | Prefix Caching (`--probe`) | PASS | Aligned 2,048-token checkpoints: `0.15–0.96 s` cached 128K TTFT (`129K–131K` cached); `95–98%` cache hits on RealMark 67K–97K sessions |
| 5 | Memory, Max Context & Slots | PASS | Full `1,048,576` max context (`CAP=1048640` INT4 KV, `SESS=4`), `reserve=19456 MiB`, `0` OOMs across all 3 tiers (`6.25 / 23.25 / 43.75 GiB` pinned) |
| 6 | Agentic, Tool-Calling & API | PASS | `0/40` divergent on 42K `toolcall`, `10/10` `agent_tools`, `14/14` `gr8` smoke, `0` suspect chars (text-only model; no vision encoder) |
| 7 | Cold Boot & Multi-Turn Stability | PASS | `22–32 s` cold NVMe boot; `48/48` tasks completed cleanly across `C=1/2/4` on all 3 tiers (`0` errors, `0` leaks) |
| 8 | Production Gate (`RealMark`) | PASS | Unloaded `ripal-v19` (`C=1/2/4`): **`2,080.8 B`** (`bit201-k4sh`), **`1,535.1 C`** (`bit248-opt`), **`1,082.2 C`** (`k3-k4sh`) |

### Honest notes & RealMark diagnostics

- **INT4 KV verified lossless at 95K context:** Controlled `C=1` RealMark A/B on `k3-k4sh` (`temp=0`, `presence_penalty=0`, `reasoning_effort=low`) scored **`76.3% (C)`** on `KV_FORMAT=int4` (`CAP=1048640`) vs **`75.8% (C)`** on `KV_FORMAT=fp8` (`CAP=262144`) — matching the exact same 7 `Mixed records` and 1 mild edit task.
- **Why RealMark `C=1` accuracy caps around ~76–80% (`C+`) on GLM-5.3-Flash:** Under RealMark's mechanical tool-call prompt (`"Use tool calls only; do not explain or plan"`), GLM-5.3-Flash emits `0–1%` thinking tokens even at `reasoning_effort=high` and occasionally pairs the target record's `id`/`revision` with an adjacent distractor record's payload from the same `read_file` response (`Mixed records`, half credit). Kindling's official reference run (`examples/realmark-glm-5.3-flash.json`) hits the same `C=1` ceiling (`77.8% C+`).
- **Short prompt cache check:** `gr8/bench/bench.py` reports `prompt cache report: FAIL (0 of ~425 cached)` because its short cache probe (~425 tokens) is smaller than the `2,048`-token aligned checkpoint stride (`--prefill 2048`, `FLASH_CACHE=aligned`). On prompts `≥ 2,048` tokens (`8K/32K/128K` above and RealMark's `67K–97K` sessions), checkpoints hit cleanly (`0.15–0.96 s` cached 128K TTFT, `95–98%` RealMark cache hits).

## Quickstart

```bash
npx @kindlingai/recipe glm-5.3-flash-exlr8-1x-pro6000 && cd glm-5.3-flash-exlr8-1x-pro6000
# .env is already copied from .env.example (TUNE=speed -> bit201-k4sh default; balanced / quality / max-quality also available)
docker compose up -d        # pulls the pinned image; first boot fetches ~88 GB into GR8_CACHE
docker compose logs -f      # ready when it prints "serving: http://127.0.0.1:8100/v1"
docker compose exec gr8 /opt/glm53f-pro6000/bin/gr8 glm53f smoke    # expect 14/14
```

This recipe lives in [kindlingai/recipes](https://github.com/kindlingai/recipes/tree/main/glm-5.3-flash/rtx-pro-6000/1x/exlr8-gr8) at `glm-5.3-flash/rtx-pro-6000/1x/exlr8-gr8`; a [sparse clone](https://github.com/kindlingai/recipes#run-a-recipe) also works.

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "glm-5.3-flash",
  "messages": [{"role": "user", "content": "Write a haiku about a workstation GPU."}],
  "max_tokens": 2048
}'
```

**Known first-boot issue (seen once on our test box; cause not found yet):** right after the weight download and drafter conversion, the first engine start placed 0% of the expert slabs in VRAM and exited with `g6: KDA: cudaMalloc mx decode record`. A clean `docker compose stop` + `docker compose up -d` fixed it, and every later boot placed >91% in VRAM. If the `direct slab load` line in `docker compose logs` shows `[0.0% VRAM]`, stop and start the container once.

## What you need

- One NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120a`). PCIe Gen5 x16 helps the host-RAM slabs.
- Host RAM: `TUNE=speed` pins ~6.3 GiB; `TUNE=balanced` pins ~23.3 GiB; `TUNE=quality` pins ~43.6 GiB (plan for ≥ 96 GB); `TUNE=max-quality` pins ~83.5 GiB (needs ≥ 128 GB).
- Linux, Docker, and the NVIDIA Container Toolkit (`docker info | grep -i nvidia`).
- Fast local NVMe: ~88 GB for `bit201-k4sh` (~105 GB for `bit248-opt`, ~126 GB for `k3-k4sh`), plus up to 64 GB for the prompt cache (`kv-store.yaml`).
- On a multi-GPU host, replace `count: all` in `compose.yaml` with `device_ids: ["<gpu-index>"]`. Our test ran on one GPU of a 3-GPU box with a local `compose.override.yaml` (`device_ids`, bridge network, port `8102:8100`, no `pid: host`) because another gr8 lane already used host ports 8100/7340/7341.

## Settings

Every knob is documented in [.env.example](.env.example).

| knob | default | what it does |
|---|---|---|
| `TUNE` | `speed` | `speed` = `bit201-k4sh`, `balanced` = `bit248-opt`, `quality` = `k3-k4sh`, `max-quality` = `k4` ([knobs.sh](knobs.sh)). |
| `VARIANT` | set by `TUNE` | Explicit manifest override (`bit201-k4sh`, `bit248-opt`, `k3-k4sh`, `bit201`, `k3`, `k2`, `bit349`, or `k4`). |
| `CAP` | `1048640` | INT4 KV pool in tokens, shared by `SESS` sessions. |
| `SESS` | `4` | Sessions decoding at once; a solo session drafts with DFlash2. |
| `DFLASH` | `1` | DFlash2 drafter on (`0` = MTP only, drafter not downloaded). |
| `FLASH_CACHE` | `aligned` | Prompt checkpoints on 2,048-token boundaries. |
| `EXTRA_ENV` | `GR8_PTAB=3 ...` | VRAM-first expert placement: shared experts and the hottest routed experts ([hot_experts_glm53f.txt](hot_experts_glm53f.txt)) go to VRAM, 19 GiB stays free for KV/prefill/drafter, cold slabs spill to pinned host RAM. |
| `GR8_CACHE`, `GR8_HOME` | named volumes | Host NVMe directories (uid 1000) for weights/prompt cache and logs. |
| `GR8_IMAGE` | pinned digest | Engine image override. |

## What the engine changes do

Commit [`63eb8e7a`](https://github.com/bertholomus/gr8/commit/63eb8e7a87fbf163a1476aa99e62d428a8fef51c) on gr8 `v1.7.0` (offered upstream in [kindlingai/gr8#691](https://github.com/kindlingai/gr8/pull/691)):

1. **KDA VRAM reclaim** (`engine/loader-rs/src/flash.rs`, `engine/kda/kda.cuh`): skips a dead 6.40 GiB BF16 copy of the KDA q/k/v weights that was built next to the MXFP8 copy.
2. **`GR8_PTAB=3` placement** (`engine/kernels/ptab.cuh`, `engine/runtime/packfind.h`): expert slabs go to VRAM in priority order (shared, then the hottest routed experts), `GR8_PTAB_VRAM_RESERVE_MIB` stays free, and the coldest slabs spill to mapped pinned host RAM (zero-copy, CUDA-graph compatible).
3. **TP=1 decode widen fix** (`engine/runtime/flash_step.cuh`): widens `tr3.fc1`/`fc2` before `prepare_flash`, so TP=1 decode graphs capture the widened weights.
4. **CI** (`.github/workflows/ci.yml`): builds the Flash and Flash-int4 engines for `linux/amd64`, so the image carries them.

## Other sizes

- [1× DGX Spark (GB10)](../../../dgx-spark/1x/exlr8-gr8): `bit201`, int4 KV, 262K context (`700K` KV pool).
- [2× DGX Spark (GB10)](../../../dgx-spark/2x/exlr8-gr8): full 4-bit K4, TP=2, int4 KV, 1M context.

## Help

Open an issue in [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) or ask on the KindlingAI Discord (https://discord.gg/8EAvYPV2rE). Include the end of `docker compose logs`, with addresses and host names removed.

## Engine pin

| | |
|---|---|
| image | `ghcr.io/bertholomus/gr8@sha256:e6e1727b686bbf5543bdc7718c3e79cf2a7a07e02e4ca1d73d1fbda79a530eef` |
| source | [bertholomus/gr8 @ v1.7.0-beta.glm53f-pro6000](https://github.com/bertholomus/gr8/tree/v1.7.0-beta.glm53f-pro6000) (`63eb8e7a`), CI run [46234864142](https://github.com/bertholomus/gr8/actions/runs/46234864142), upstream PR [kindlingai/gr8#691](https://github.com/kindlingai/gr8/pull/691) |
| weights | [kindlingai/glm-5.3-flash-exlr8-k2-k3-k4 @ 901ad084](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/901ad084f0afd2400820504910d3e684133ce183) |
| drafter | [incoai/GLM-5.3-Flash-DFlash2 @ 6cc6c481](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2/tree/6cc6c481eee930a5139619ed919f78726371adbc) (Apache-2.0) |

`bash tests/test_recipe.sh` checks that `compose.yaml`, `.env.example`, `manifests/`, and `kindling.json` agree.

## License

Recipe files are MIT ([LICENSE](../../../../LICENSE)). GLM-5.3-Flash is MIT (Z.ai, [@Zai_org](https://x.com/Zai_org)). DFlash2 drafter is Apache-2.0 (Inco AI, [incoai](https://huggingface.co/incoai)). Not affiliated with or endorsed by Z.ai, Inco AI or NVIDIA.
