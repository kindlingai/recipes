# Publish your own recipe

You can keep a recipe in your own public git repository. Anyone can then run it with one command, and `tesserax` serves
the sessions and KV size you wrote.

## Layout

Use one folder per model, as in this repository. [`examples/recipes-repo`](examples/recipes-repo) is a complete example.

```
qwen3-0.6b-demo/
  model.json       what the model is: weights, variants, context limit, sampling defaults
  overlays.json    how to run it on given hardware (optional)
```

A repository with one model can keep both files at its root.

Both files follow [`schema/model.v2.json`](schema/model.v2.json). Keep the `$schema` line from the example and your
editor will check the files as you type.

## model.json

A new model needs:

- `model`: an `id`, a `title`, the `workload`, a `default_model_name` and the longest context it supports
  (`native_max_model_len`)
- weights pinned to a Hugging Face commit, `owner/name@<40 digits>`
- at least one entry in `variants`
- sampling defaults under `base.config."generation_config.json"`, unless the weights repository has a
  `generation_config.json`. With neither, the model runs with greedy sampling.

`size` is optional. Add it if you measured it with `tesserax size`, and leave it out if you did not.

With no overlay for a machine, the model runs one session with 128K of context, or the model's own limit if that is
lower.

## overlays.json

Add an entry for each machine you tuned. State all four KV settings:

```json
{
  "for": { "variant": "bf16", "memory_gb": 32 },
  "note": "How you measured it.",
  "serve": { "slots": 2, "kv_cache_tokens": 81920, "max_model_len": 40960, "kv_dtype": "fp8" },
  "kv": { "max_slots": 2 }
}
```

- `slots` is the number of sessions. They share the `kv_cache_tokens` pool.
- `max_model_len` is the longest context one session can reach.
- `memory_gb` is the least installed memory the entry applies to. The largest value a machine meets wins.
- `max_slots` is the most sessions you tested.

`tesserax` 0.8.20 and newer serve these numbers as written. Older versions change them to fit free memory, so set
`"min_tesserax": ">=0.8.20"` in `base`.

For the official recipes, the pool is a multiple of 131,072 tokens (or `slots` times the model's limit), and two or more
sessions get at least 131,072 tokens each (or the model's limit). Follow the same rules if you want your overlay
copied here.

## Test it

A local folder works like a published one:

```bash
tesserax --recipe ./qwen3-0.6b-demo recipe    # print the settings this machine gets
tesserax --recipe ./qwen3-0.6b-demo serve
```

Fill every session to its share of the pool at the same time. Check that memory holds and that
`tessera:preemptions_total` on `/metrics` stays at 0. Put the hardware, the `tesserax` version and the result in `note`.

## Run it from git

The address is `git+<url>#<commit, tag or branch>[:<folder>]`:

```bash
tesserax --recipe "git+https://github.com/you/recipes#main:qwen3-0.6b-demo" serve
kindling serve "git+https://github.com/you/recipes#main:qwen3-0.6b-demo"
```

Leave out `:<folder>` when `model.json` is at the root. `tesserax` prints the commit it used. Share the address with
that commit if everyone must get the same files, and use it when you start several machines as one cluster, because a
branch can move between two starts.

To run your overlay on an official model, publish `<model>/overlays.json` alone:

```bash
tesserax --recipe kindling:qwen4-35b-a3b --recipe-overlay "git+https://github.com/you/recipes#main" serve
```

Tags, branches and folders need a `tesserax` newer than 0.8.20, and `git+` addresses need a `kindling` newer than 0.8.4.
Older `tesserax` versions accept a full commit of a repository with `model.json` at its root.

## What a git recipe cannot do

`tesserax` checks files from git before it uses them. It refuses scripts, local weight paths and any serve option
outside its safe list. A recipe cannot set environment variables. `tesserax --cli-json` lists the options under
`recipe`.

## Get it into the official recipes

Open an issue in this repository with the `git+` address, pinned to a commit, and the hardware you tested on. A
maintainer copies a good overlay into the official recipe with your numbers unchanged and credits you in `note`. See
[CONTRIBUTING.md](CONTRIBUTING.md).
