#!/bin/sh
# Usage: cli/smoke.sh [recipes-repo]   (default: this checkout; it needs full history for --history)
#
# Runs the CLI against a clone of kindlingai/recipes the way a user would: list, fetch one recipe, fetch one with its
# history, and refuse an unknown id. It then runs a throwaway repo shaped like a generated (managed) tessera recipe,
# which is recipe.toml, kindling.json and docs/*.png with no README, compose file or .env.example, and a retired one.
# CI runs it before publishing (.github/workflows/cli.yml).
set -eu
cli=$(cd "$(dirname "$0")" && pwd)/bin/recipe.js
repo=${1:-$(cd "$(dirname "$0")/.." && pwd)}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"

if [ -f "$repo/index.json" ]; then
  node "$cli" --repo "$repo" --list > list.txt
  id=$(awk 'NR == 1 { print $1 }' list.txt)
  path=$(awk 'NR == 1 { print $NF }' list.txt)
  echo "list: $(wc -l < list.txt | tr -d ' ') recipes, first $id ($path)"

  node "$cli" --repo "$repo" "$id" > /dev/null
  [ -f "$id/kindling.json" ] || { echo "fetch: $id/kindling.json missing"; exit 1; }
  [ ! -e "$id/.git" ] || { echo "fetch: $id should not be a git repo"; exit 1; }
  if [ -f "$id/.env.example" ]; then cmp -s "$id/.env.example" "$id/.env" || { echo "fetch: .env is not .env.example"; exit 1; }; fi
  mkdir ref && git -C "$repo" archive HEAD "$path" | tar -x -C ref
  diff -r -x .env "ref/$path" "$id" > /dev/null || { echo "fetch: $id differs from $path at HEAD"; exit 1; }
  echo "fetch: $id matches $path"

  node "$cli" --repo "$repo" --history "$path" hist > /dev/null
  [ "$(git -C hist rev-parse --abbrev-ref HEAD)" = main ] || { echo "history: not on main"; exit 1; }
  [ -z "$(git -C hist status --porcelain)" ] || { echo "history: work tree not clean"; exit 1; }
  [ "$(git -C hist rev-parse HEAD:kindling.json)" = "$(git -C "$repo" rev-parse "HEAD:$path/kindling.json")" ] \
    || { echo "history: kindling.json is not the repo's"; exit 1; }
  echo "history: $(git -C hist rev-list --count HEAD) commits"

  if node "$cli" --repo "$repo" no-such-recipe 2> err.txt; then echo "unknown id: exit 0"; exit 1; fi
  grep -q "no recipe no-such-recipe" err.txt || { echo "unknown id: $(cat err.txt)"; exit 1; }
  echo "unknown id: refused"
else
  if node "$cli" --repo "$repo" --list > /dev/null 2> retired-list.err; then
    echo "retired repo --list: expected non-zero exit"; exit 1
  fi
  grep -q "index.v2.json" retired-list.err || { echo "retired repo --list missing v2 guidance: $(cat retired-list.err)"; exit 1; }
  grep -q "kindling" retired-list.err || { echo "retired repo --list missing kindling CLI guidance: $(cat retired-list.err)"; exit 1; }
  grep -q -- "--ref" retired-list.err || { echo "retired repo --list missing --ref guidance: $(cat retired-list.err)"; exit 1; }

  if node "$cli" --repo "$repo" glm-5.3-exlr8-3x-spark > /dev/null 2> retired-fetch.err; then
    echo "retired repo fetch: expected non-zero exit"; exit 1
  fi
  grep -q "index.v2.json" retired-fetch.err || { echo "retired repo fetch missing v2 guidance: $(cat retired-fetch.err)"; exit 1; }
  grep -q -- "--ref" retired-fetch.err || { echo "retired repo fetch missing --ref guidance: $(cat retired-fetch.err)"; exit 1; }
  echo "retired repo: actionable v2 + --ref guidance ok"
fi

# A generated recipe: fetched whole, no .env made, the hint names tesserax and no README; a retired one still resolves.
fix="$work/fixture"
mkdir -p "$fix/demo/rtx-5090/1x/exlr8-tessera/docs" "$fix/demo/dgx-spark/1x/exlr8-tessera"
printf 'name = "demo"\n' > "$fix/demo/rtx-5090/1x/exlr8-tessera/recipe.toml"
printf '{}\n' > "$fix/demo/rtx-5090/1x/exlr8-tessera/kindling.json"
printf 'png' > "$fix/demo/rtx-5090/1x/exlr8-tessera/docs/bench.png"
printf 'name = "old"\n' > "$fix/demo/dgx-spark/1x/exlr8-tessera/recipe.toml"
printf '{}\n' > "$fix/demo/dgx-spark/1x/exlr8-tessera/kindling.json"
cat > "$fix/index.json" <<'JSON'
{"version": 1, "recipes": [
 {"id": "demo-live", "path": "demo/rtx-5090/1x/exlr8-tessera", "url": "https://example.invalid/live", "model": "demo",
  "hardware": "rtx-5090", "hardware_name": "RTX 5090", "count": 1, "status": "stable", "kindling": {"title": "Demo"}},
 {"id": "demo-old", "path": "demo/dgx-spark/1x/exlr8-tessera", "url": "https://example.invalid/old", "model": "demo",
  "hardware": "dgx-spark", "hardware_name": "DGX Spark", "count": 1, "status": "retired", "kindling": {"title": "Old"}}]}
JSON
g="git -C $fix -c user.name=smoke -c user.email=smoke@example.invalid"
git -C "$fix" init -q -b main
$g add -A && $g commit -q -m "release one"
printf 'name = "demo2"\n' > "$fix/demo/rtx-5090/1x/exlr8-tessera/recipe.toml"
$g commit -q -am "release two"

node "$cli" --repo "$fix" --list > flist.txt
grep -q '^demo-live ' flist.txt || { echo "generated: demo-live is not listed"; exit 1; }
if grep -q demo-old flist.txt; then echo "generated: a retired recipe is listed"; exit 1; fi
node "$cli" --repo "$fix" demo-live gen > gen.txt
for f in recipe.toml kindling.json docs/bench.png; do [ -f "gen/$f" ] || { echo "generated: gen/$f missing"; exit 1; }; done
[ ! -e gen/.env ] || { echo "generated: a .env appeared without .env.example"; exit 1; }
grep -q 'tesserax --recipe' gen.txt || { echo "generated: no tesserax hint"; cat gen.txt; exit 1; }
if grep -q 'README' gen.txt; then echo "generated: the hint names a README that is not there"; exit 1; fi
node "$cli" --repo "$fix" demo/rtx-5090/1x/exlr8-tessera/ genpath > /dev/null
[ -f genpath/recipe.toml ] || { echo "generated: fetch by path failed"; exit 1; }
node "$cli" --repo "$fix" demo-old old > /dev/null 2> old.err
grep -q 'demo-old is retired' old.err || { echo "generated: retired notice missing"; exit 1; }
[ -f old/recipe.toml ] || { echo "generated: a retired recipe cannot be fetched"; exit 1; }
node "$cli" --repo "$fix" --history demo-live genhist > /dev/null
[ "$(git -C genhist rev-list --count HEAD)" = 2 ] || { echo "generated: history lost a release"; exit 1; }
[ -f genhist/recipe.toml ] && [ ! -e genhist/demo ] || { echo "generated: history is not re-rooted at the folder"; exit 1; }
echo "generated: list, fetch, retired and history ok"
echo smoke OK
