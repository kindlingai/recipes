# Agent Notes

- Native Tessera (`tesserax`) expert-parallel recipe for four NVIDIA DGX Sparks over RoCEv2; boot each node with `tesserax --recipe . serve --rank <n> --peers ... --verbs ...`.
- The pinned Hugging Face revision includes the drafter (`draft = "auto"`); do not add a separate drafter repository or path.
- Keep `recipe.toml`, `README.md`, `kindling.json` and generated `docs/card.png` synchronized.
