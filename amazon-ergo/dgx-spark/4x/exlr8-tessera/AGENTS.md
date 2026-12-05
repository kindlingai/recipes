# Agent Notes

- Native Tessera (`tesserax`) TP=4 recipe for four NVIDIA DGX Sparks over RoCEv2. Use Tessera `origin/main` at `f70689a9548c8182112e49dd3a032c2f03015a3c`.
- The pinned Hugging Face revision includes the drafter. Use `--draft auto`; do not add a separate drafter repository or path.
- `recipe.toml` carries the exact measured stock flags (`--manifest k2 --weight-dtype mxfp8 --head-dtype mxfp8 --dtype :operand=bf16 --dtype @activation=bf16 --kv-dtype fp8 --sum-wire fp8 --moe ep --sums arx --draft auto --max-model-len 65536 --slots 32`) with no custom environment variables.
- Keep `recipe.toml`, `README.md`, `kindling.json` (including `tessera.bytes` from `tesserax --recipe <dir> size`), and generated `docs/card.png` synchronized; regenerate the card with `python3 tools/card.py amazon-ergo/dgx-spark/4x/exlr8-tessera`.
