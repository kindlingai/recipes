# @kindlingai/recipe (retired — v1 recipes only)

> **Status: retired for current `main`.** Recipes v1 (`index.json` and per-hardware folders) have been retired in favor
> of Recipes v2 (`index.v2.json` and `overlays.v2.json`). Use the `kindling` CLI (which resolves Recipes v2 from
> `index.v2.json`) or launch models directly with `tesserax --recipe kindling:<model> serve`.

`@kindlingai/recipe` fetches historical v1 recipes from commits of
[kindlingai/recipes](https://github.com/kindlingai/recipes) that still contain `index.json`, using `--ref <commit>`:

```bash
npx @kindlingai/recipe --ref <v1-commit> --list
npx @kindlingai/recipe --ref <v1-commit> <id>
```

Running against current `main` (which has no `index.json`) exits with guidance pointing to the `kindling` CLI and
`--ref <commit>`.

| Option | |
|---|---|
| `<id\|path> [dir]` | the historical v1 recipe, by id or path; `dir` defaults to `./<id>` and must be empty or absent |
| `--history` | make `<dir>` a git repo of the recipe's own history, the folder as its root |
| `--ref <ref>` | a historical branch, tag, or commit of kindlingai/recipes containing `index.json` |
| `--repo <url>` | a fork or local clone of kindlingai/recipes |

## How it works

It needs git and Node 18 or newer, and has no dependencies. It reads `index.json` from a shallow, blobless clone of
the requested `--ref`, finds the v1 recipe, sparse-checks-out only its folder, and moves it into place. `--history`
clones the full history and runs `git filter-branch --subdirectory-filter` on the folder.

## Development

```bash
sh smoke.sh   # verifies retirement guidance against current main plus historical v1 fixture checks
```

Releases: bump `version` in `package.json`, merge, then push a tag `cli/v<version>`; `.github/workflows/cli.yml`
runs the smoke test and publishes to npm with provenance.
