# Agent notes for this repository

## Engine vocabulary

- Workloads, backends, the `[serve]` keys a shared recipe may set and the `[weights.extra]` companions come from tessera's `cli.json`: `tools/vocab.py` reads `tesserax --cli-json`, a `--cli-json FILE`, or the pinned `tools/tessera-cli.json` (the cli.json asset of the tesserax release `.github/actions/tesserax` pins; CI fails when it is stale).
- Do not hand-write a list of workloads, backends or serve keys in `tools/` or anywhere else: import `vocab`. Reviews reject hand lists, and `tools/check_vocab_literals.sh` fails CI on any literal holding three or more workload names outside generated files and tests.
- `tools/lint_recipe.py` keeps only the value rules for the keys tessera value-checks (`CHECKED_SERVE`); they follow tessera and the cli repo's shared `tests/recipe_vectors`. To pick up a new engine key, bump the tesserax pin and `tools/tessera-cli.json` together.
