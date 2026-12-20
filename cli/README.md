# @kindlingai/recipe

Fetch one model recipe folder (`model.json` and `overlays.json`) from
[kindlingai/recipes](https://github.com/kindlingai/recipes) into a folder of its own.

To resolve and launch a model directly without downloading its folder, use `tesserax --recipe kindling:<model> serve`
or the `kindling` CLI.

```bash
npx @kindlingai/recipe --list              # list every available v2 model: id, workload, variants, title
npx @kindlingai/recipe qwen4-35b-a3b       # fetches ./qwen4-35b-a3b (model.json and overlays.json)
```

Historical v1 commits that still contain `index.json` remain accessible via `--ref <commit>`:

```bash
npx @kindlingai/recipe --ref <v1-commit> --list
npx @kindlingai/recipe --ref <v1-commit> <id>
```

| Option | |
|---|---|
| `<id> [dir]` | the v2 model id (or historical v1 id/path with `--ref`); `dir` defaults to `./<id>` and must be empty or absent |
| `--list` | list every available model: `id`, `workload`, `variants`, `title` |
| `--history` | make `<dir>` a git repo of the recipe's own history, the folder as its root |
| `--ref <ref>` | a branch, tag, or commit of kindlingai/recipes (default: its default branch) |
| `--repo <url>` | a fork or local clone of kindlingai/recipes |

## How it works

It needs git and Node 18 or newer, and has no dependencies. It reads `index.v2.json` (falling back to historical
`index.json` when `--ref` points to a pre-v2 commit) from a shallow, blobless clone of kindlingai/recipes, validates
the model id, sparse-checks-out only its folder, and moves it into place. `--history` clones the full history and runs
`git filter-branch --subdirectory-filter` on the folder.

## Development

```bash
sh smoke.sh   # verifies v2 list/fetch/history, invalid id rejection, and historical v1 fixture checks
```

Releases: bump `version` in `package.json`, merge, then push a tag `cli/v<version>`; `.github/workflows/cli.yml`
runs the smoke test and publishes to npm with provenance.
