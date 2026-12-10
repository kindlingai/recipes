# Agent Notes

- Native Tessera (`tesserax`) tensor-parallel (`TP=4`) recipe for GLM-5.3 Golden EXLR8 (`bit387`) with KFly speculative drafting and vision across four NVIDIA DGX Sparks over RoCEv2.
- Boot each node directly with `tesserax --recipe kindling:glm-5.3:4x serve --rank <n> --peers ... --verbs ...` (or `--recipe .` from this folder); all manifest, precision, KV, wire, kernel shape, drafter, vision, and sampling flags live in `recipe.toml`.
- `[weights].extra` fetches `kindlingai/glm-5.3-kfly` and `kindlingai/glm-5.3-vision` automatically; `[config."draft/config.json".target_vocab]` pairs the drafter's target vocabulary override with the unmodified base checkpoint automatically (requires `tesserax >=0.6.12`).
- Keep `recipe.toml`, `README.md`, `kindling.json`, `.env.example`, and generated `docs/card.png` synchronized. Do not edit `index.json` or the root `README.md` in PRs.
