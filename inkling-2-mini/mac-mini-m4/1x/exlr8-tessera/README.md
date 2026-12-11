# Inkling-2-Mini EXLR8 bit225 on 1× Mac mini (M4)

![Recipe Card](docs/card.png)

Native Apple Silicon Metal inference (text + multimodal vision) for **Thinking Machines Lab Inkling-2-Mini (`26.4B-A3.4B` looped MoE, 24 physical / 48 virtual layers, 1M native context)** in **EXLR8 `bit225`** on a stock **24 GB Apple Mac mini (M4)** using [Tessera](https://github.com/kindlingai/tessera) with `262,144`-token FP8 paged KV cache, `4` concurrent slots, multi-turn prefix caching (`--reuse-prefix`), the bundled `inkling2_vision` ViT tower, and the bundled `279 MB` **DFlash** speculative drafter (`--draft <model-dir> --spec-adaptive`).

## Results

Speed, needle, vision, memory, and 1,362-task eval values below were measured on revision `13a7cf93` on a stock 24 GB Apple Mac mini (M4, `120 GB/s`, `19.07 GB` Metal working set) on full `262K` KV + `4` slots with Tessera Metal (`#1536`–`#1540`, `#1586`, `#1588`); pinned revision `98e823b4` keeps the same `+0 B` footprint and improves KL to `0.031172`:

- **Single-Stream Decode (`C = 1`, `n = 5/3` medians):** **`35.2 tok/s`** code (`33.43–40.14`, `4.10` accept/step), **`26.2 tok/s`** prose (`25.49–28.86`, `2.59` accept/step), **`30.8 tok/s`** structured JSON (`30.66–31.86`, `3.14` accept/step), **`36.5 tok/s`** math (`36.40–38.80`, `4.03` accept/step), **`26.4 tok/s`** CJK (`26.27–28.78`, `2.54` accept/step).
- **Concurrent Batched Decode (`C = 1..4` & `6`-on-`4`):** **`34.0 tok/s`** (`C = 1`, `36.7/s` per-user) → **`30.8 tok/s`** (`C = 2`, `17.9/s` median) → **`40.9 tok/s`** (`C = 4`, `12.4/s` median); `6/6` queued requests complete cleanly on `4` slots at **`42.3 tok/s`** aggregate.
- **Context & Prefill:** Full **`262,144`-token** FP8 paged KV pool fits cleanly inside `19.07 GB` Metal working set with target + DFlash drafter + vision tower loaded (`tesserax size`: `weights 11.39 GB + KV 5.48 GB + scratch 1.18 GB + load_copy 0.93 GB = 18.99 GB <= 19.07 GB`, `fits: true`, `+83.9 MB` headroom). Cold prefill: **`194.2 tok/s`** at `4,715` tok, **`172.6 tok/s`** at `9,395` tok, **`166.7 tok/s`** at `36,976` tok (`37K` needle recall **PASS**).
- **Multimodal Vision (`inkling2_vision` on `262K` KV + `4` slots):** Passed all multimodal checks with zero OOM or swap spike: synthetic shapes (`2.85 s`, `43.3 tok/s`), transparent RGBA checkerboard (`3.64 s`, `30.4 tok/s`), multi-image comparison (`3.90 s`), `docs/card.png` OCR (`10.83 s`), and `1920×1080` 1080p (`17.38 s`, `1,329` prompt tok).
- **Multi-Turn Prefix Caching (`--reuse-prefix`):** **`100%`** prefix hit on `3,395`-token multi-turn continuation, cutting warm TTFT from **`18.16 s → 0.51 s → 0.32 s`** (**`56.1×`** faster).
- **Quality & Stability:** **`10/10 PASS`** Known-Answer QA (`31.5–42.9 tok/s`, live Python execution & strict JSON checks), **`3/3 PASS`** `forge engine dialect-probe` (`chat_clean`, `forced_tool_call`, `sse_stream_clean`), **`2/2 PASS`** tool calling (`finish_reason="tool_calls"`), `95/95` `SHA256SUMS` verified, EXLR8 `bit225` eval **`KL 0.031172`** vs BF16 (`98e823b4`; **`93.10%`** across 1,362 tasks measured on revision `13a7cf93`), and **`20/20 OK`, `0` errors** in sustained `90s` `C = 2` soak.

## Quickstart

1. Build **Tessera** with PRs `#1537`, `#1540`, `#1586`, and `#1588` on top of `main` (Metal is the default backend on macOS):

```bash
cargo build --release --bin tesserax
```

2. Download the EXLR8 `bit225` weights (includes the bundled `279 MB` `dflash2-melded.safetensors` drafter and `422` `model.visual.*` vision tensors) from [kindlingai/inkling-2-mini-exlr8-bit225](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-bit225) (`15.81 GB` on disk):

```bash
hf download kindlingai/inkling-2-mini-exlr8-bit225 \
  --revision 98e823b483cd0edaf7ed964300615d1625388f9b \
  --local-dir ./inkling-2-mini-exlr8-bit225
```

3. Launch the OpenAI-compatible server on port `8100` (or run `./serve.sh` / `tesserax --recipe ./recipe.toml`):

```bash
tesserax --model ./inkling-2-mini-exlr8-bit225 serve \
  --host 0.0.0.0 --port 8100 \
  --served-model-name inkling-2-mini \
  --head-dtype q4_0 \
  --kv-dtype fp8 \
  --max-model-len 262144 \
  --kv-cache-tokens 262144 \
  --slots 4 \
  --max-batch-rows 512 \
  --reuse-prefix \
  --shape lanes_metal:mrow_simds=2 \
  --shape lanes_metal:wide_simds=4 \
  --draft ./inkling-2-mini-exlr8-bit225 --spec-adaptive
```

## What you need

- **1× Apple Mac mini (M4, 24 GB+ unified memory)** (works on any 24 GB+ Apple Silicon Mac)
- **16 GB** free disk space (`15.81 GB` weights + bundled DFlash drafter)
- **Tessera** ([kindlingai/tessera](https://github.com/kindlingai/tessera), macOS Metal build)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--head-dtype` | `q4_0` | Group-32 Q4_0 unembed head (`259 MB` vs `922 MB` BF16, aligned to `k = 2304`; 64-col `M=3..8` MMA) |
| `--kv-dtype` | `fp8` | Native Metal FP8 E4M3 paged KV cache (`flash_sunk_metal` & `sunk_dec_metal`) |
| `--max-model-len` / `--kv-cache-tokens` | `262144` / `262144` | `256K` paged KV pool inside `24 GB` unified memory (`5.48 GB` KV) |
| `--slots` / `--max-batch-rows` | `4` / `512` | Up to 4 concurrent streams with `tiled_64x64` + MMA trellis prefill (`194.2 tok/s` at 4K) |
| `--reuse-prefix` | enabled | Exact-tail multi-turn prefix caching (`100%` hit, `18.16 s → 0.32 s` warm TTFT) |
| `--shape` | `lanes_metal:mrow_simds=2`, `wide_simds=4` | Higher M4 occupancy for `bf16` projections (`C=4` agg `40.9 tok/s`) |
| `--draft` / `--spec-adaptive` | `<model-dir>` / enabled | Bundled `279 MB` `dflash2-melded.safetensors` with `embed_norm` + `valid_vocab` |

### Vision support

`model-nonexperts.safetensors` bundles all `422` `model.visual.*` vision tensors. With Tessera `#1586` (`inkling2_vision`), multimodal OpenAI `image_url` prompts (RGBA checkerboard alpha compositing, bicubic-fit native resolution up to `1080p+`, and multi-image chats) run natively alongside the full `262K` FP8 KV pool and `4` slots without extra weight downloads.

## Other sizes

- Running on a Mac mini M4 Pro (64 GB)? See [Inkling-2-Mini on 1× Mac mini (M4 Pro)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md).
- Running on DGX Spark or RTX 5090? See [1× DGX Spark](../../../dgx-spark/1x/exlr8-tessera/README.md) and [1× RTX 5090](../../../rtx-5090/1x/exlr8-tessera/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) Metal backend with merged PRs [#1536](https://github.com/kindlingai/tessera/pull/1536) (`Inkling2Offer::mixed_widths`), [#1538](https://github.com/kindlingai/tessera/pull/1538) (`MeldedOffer` + `embed_norm` + `q4_0` draft head repack), [#1539](https://github.com/kindlingai/tessera/pull/1539) (uniform PMCGX FP16 MMA trellis kernels), plus [#1537](https://github.com/kindlingai/tessera/pull/1537) (`flash_sunk_metal`/`sunk_dec_metal` FP8 + paged KV), [#1540](https://github.com/kindlingai/tessera/pull/1540) (coalesced `Q4_0` & 64-col `M=3..8` MMA `block_metal`), [#1586](https://github.com/kindlingai/tessera/pull/1586) (`inkling2_vision` multimodal ViT), and [#1588](https://github.com/kindlingai/tessera/pull/1588) (`tiled` 64x64 `apple9` prefill).
- Weights: [kindlingai/inkling-2-mini-exlr8-bit225](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-bit225) (`98e823b483cd0edaf7ed964300615d1625388f9b`).

## License

MIT (recipe). Model weights remain subject to their upstream Thinking Machines Lab license.
