# Contributing

## Share a recipe or a tuned overlay

Keep it in your own public repository. [PUBLISHING.md](PUBLISHING.md) shows the layout and the command that runs it.
You need no review from us, and people can use it as soon as you push.

To propose it for the official recipes, open an issue here with:

- the `git+<url>#<commit>[:<folder>]` address, pinned to a full commit
- the hardware and the `tesserax` version you tested
- how many sessions you ran at once and how full each one was

A maintainer copies a good overlay into the official recipe with your numbers unchanged and credits you in its `note`.
Please do not open a pull request that edits `<model>/model.json`, `<model>/overlays.json` or a v1 `recipe.toml` folder.
CI rejects the first two, and v1 folders are no longer read. If you already have one open, move its settings to your own
repository and link the address in the pull request.

## Model and overlay documents (Recipes v2)

Every model in this repository is defined by two schema v2 JSON documents under `<model>/`:

- `<model>/model.json` — model metadata, variants, pinned weights, and optional components ([schema](schema/model.v2.json)).
- `<model>/overlays.json` — per-backend and per-architecture settings, including sessions and KV size ([schema](schema/model.v2.json)).

### Release-bot ownership

`<model>/model.json` and `<model>/overlays.json` are generated and published by Kindling's release process:

- Only authentic release pull requests from `kindling-release-bot[bot]` on a same-repo `mirror/<64-hex-release-id>` branch may add or update `<model>/model.json` or `<model>/overlays.json`.
- Non-release pull requests may not add, modify, rename, or delete `<model>/model.json` or `<model>/overlays.json`. The `validate` job in [.github/workflows/index.yml](.github/workflows/index.yml) enforces this with [tools/guard_managed.py](tools/guard_managed.py) read from the base branch.
- Release pull requests never delete model documents; a retired variant keeps its entry with `"status": "retired"`.
- Report a problem with a model or overlay in an issue.

### Generated index files

Do not edit or commit regenerated `index.v2.json`, `overlays.v2.json`, or the generated model table in `README.md` in pull requests. The Index workflow validates every document and shows the resulting table in the PR job summary, then regenerates and commits `index.v2.json`, `overlays.v2.json`, and `README.md` on `main` after merge.

## Tooling, schema, and workflow changes

Pull requests touching `tools/`, `schema/`, `.github/`, `cli/`, or documentation are reviewed by repository maintainers (see [.github/CODEOWNERS](.github/CODEOWNERS)).

### Engine vocabulary

Workloads, backends, allowed `[serve]` keys, and companion weight keys come from Tessera's `cli.json` via [tools/vocab.py](tools/vocab.py). Do not commit a copy of `cli.json` or hand-write workload/backend lists in `tools/` — [tools/check_vocab_literals.sh](tools/check_vocab_literals.sh) fails CI on hand-written workload lists.

### Validating locally

```bash
pip install -r tools/requirements.txt
python3 tools/v2.py
python3 tools/build_index.py --check
python3 -m unittest discover -s tools
sh tools/check_vocab_literals.sh
```
