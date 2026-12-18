# Agent Notes
- Native Tessera binary recipe (no Docker image required).
- Draft update targeting the upcoming Tessera release once the remaining Qwen 3.8 PRs merge; keep `TESSERA_VERSION` and engine pin synchronized once tagged.
- Keep EXLR8 `bit300` + `drafter/dflash2-bit300-exlr8` + 1M single-request context (`7,864,320` pooled FP8 KV, `30` slots) + `--shape fast_qsa:fp8_score=1` flags synchronized with `kindling.json`.
- Never hand-edit root `index.json` or root `README.md`; CI regenerates them on merge.
