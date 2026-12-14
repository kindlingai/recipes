# Agent Notes

## Hardware, RAM & Disk Preflight

- Native Tessera (`tesserax`) CUDA binary recipe for 1x NVIDIA DGX Spark (GB10, 128 GB unified memory, `sm_121a`); requires `tesserax >=0.7.7` (verified on official tagged `v0.7.7`, `db19c14181fb`, `SHA256SUMS` verified).
- `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4@73fae1d0c5861237fa3f8b046edf25f8b27bdb4f` is a multi-manifest EXLR8 release with native `Q8_0` dense linears and LM head, BF16 embeddings, FP8 vision, and `4.00 bpw` `k4` routed experts. Keep `manifest = "k4"` set in `recipe.toml` so `tesserax` fetches only the `k4` expert shards (`59 GB` / `62,951,348,812 B` total cold anonymous cache on disk including the DFlash2 drafter) alongside shared `dense/`, `manifests/exlr8-manifest-k4.safetensors`, and host-resident `ple/`. Preserve `[profile.small]` (`@d3642c1435a1e1c5e685a44bdb01bc6bf125c853`, `10.56 GB` `nf4_row` PLE, verified on `v0.7.7` at `4.19M` KV / `16` slots).
- Before serving, compact unified memory (`sudo tesserax compact-memory --force`) and verify sizing (`tesserax --recipe . size` -> `need = 74,952,339,584 B` / `74.95 GB`, `fits = true`). Reported headroom (`51.50 GB`) excludes the `40.96 GB` mmap Full BF16 PLE (`~10.54 GB` worst-case if fully resident); live 5s monitoring verified `min MemAvailable = 29.69 GiB` across the full `v0.7.7` certification (`668` samples, max swap `299.5 MiB`, PSI full `+0.39 s`, zero OOM).

## Readiness & Serving Settings

- Launch with `tesserax --recipe . serve --host 0.0.0.0 --port 8100` (or add `--profile small` for `10.56 GB` PLE). Wait for `ready:` in the server log, then verify readiness via `curl -sf http://127.0.0.1:8100/health` and confirm the served model id `qwen4-35b-a3b` via `curl -sf http://127.0.0.1:8100/v1/models`.
- Speculative decoding uses the DFlash2 block drafter `kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4@ec4c13c2345b646b92a2dcff0f6715f6da517fb8` pinned in `[weights].extra.draft` with `spec_adaptive = true` and `spec:suffix_max = 128` (`block 8`, `16` slots). Do not set `mtp` alongside `--draft` (DeltaNet slot-state rewind is incompatible with stacked MTP + DFlash2) and do not enable `spec:gumbel_coupled = 1` on 1x Spark (regressed RealMark `-101.7` points in 3-arm gating).
- Do not override `weight_dtype` or `head_dtype`: native `Q8_0` dense linears and LM head are stored directly in `@73fae1d0` / `@d3642c14` (`-40.0%` 248K-vocab KL vs `@161790ba` INT4 head) and eliminate the legacy `mxfp8` prefill spill. `check-kernels --arch sm_121a --max-spills 0` passes `202/202` `sm_121a` kernels with `0/0 B` spills on both default and `--profile small`.
- Keep `[lower] compute = "bf16"`, `[lower.pins] activations = "bf16"`, `max_batch_rows = 4096`, `kv_cache_tokens = 4194304` (`4.19M` FP8 KV), `slots = 16`, `guided = true`, `reuse_prefix = true`, and the 6 `[lower].shape` entries (5 `,chip=sm_121` launch knobs + `spec:suffix_max = 128`).
- `sampling_defaults = "model"` applies `[config."generation_config.json"]` (`temperature = 0.8, think_temperature = 1.0, top_p = 0.95, top_k = 20, min_p = 0.15`) automatically when requests omit sampling parameters. Direct `--model` launches skip this overlay, the `[lower].shape` overrides, and `[weights].extra.draft`; always launch via `--recipe .` for measured performance and sampling behavior.

## Maintenance & Verification

- Keep `recipe.toml`, `kindling.json`, `README.md`, `.env.example`, and `docs/card.png` synchronized on exact 40-char HF commit SHAs and measured `v0.7.7` receipts. Never commit root `index.json` or root `README.md`.
- Run `python3 tools/build_index.py --check`, `python3 tools/check_pin.py`, `python3 tools/lint_recipe.py --strict qwen4-35b-a3b/dgx-spark/1x/exlr8-tessera`, `python3 tools/check_tesserax.py`, and `python3 tools/card.py qwen4-35b-a3b/dgx-spark/1x/exlr8-tessera` before opening or updating any PR.
