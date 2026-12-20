#!/bin/sh
# Usage: cli/smoke.sh [recipes-repo]   (default: this checkout; it needs full history for --history)
#
# Runs the CLI against a clone of kindlingai/recipes the way a user would: --help, --version, invalid id rejection,
# v2 list, fetch one model folder, fetch one with its history, and refuse an unknown id. It then verifies a malicious
# v2 index id is rejected and runs a throwaway historical v1 repo fixture.
# CI runs it before publishing (.github/workflows/cli.yml).
set -eu
cli=$(cd "$(dirname "$0")" && pwd)/bin/recipe.js
pkg=$(cd "$(dirname "$0")" && pwd)/package.json
repo=${1:-$(cd "$(dirname "$0")/.." && pwd)}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"

node "$cli" --help > help.txt
grep -q "index.v2.json" help.txt || { echo "help: missing index.v2.json: $(cat help.txt)"; exit 1; }
grep -q "id, workload, variants, title" help.txt || { echo "help: missing v2 --list columns: $(cat help.txt)"; exit 1; }
if grep -q "\.env\.example" help.txt; then echo "help: stale .env.example text remained"; exit 1; fi

want_ver=$(node -p "require(process.argv[1]).version" "$pkg")
have_ver=$(node "$cli" --version)
[ "$have_ver" = "$want_ver" ] || { echo "version: got $have_ver, want $want_ver"; exit 1; }
echo "help & version ($have_ver): ok"

for bad_id in "../escape" "foo/../bar" "/abs/path" 'bad\id' "." ".."; do
  if node "$cli" --repo "$repo" "$bad_id" > /dev/null 2> bad.err; then
    echo "invalid id $bad_id: expected non-zero exit"; exit 1
  fi
  grep -q "invalid model id" bad.err || { echo "invalid id $bad_id: unexpected error: $(cat bad.err)"; exit 1; }
done
if node "$cli" --repo "$repo" --ref=--bad --list > /dev/null 2> badref.err; then
  echo "invalid --ref: expected non-zero exit"; exit 1
fi
grep -q "invalid --ref" badref.err || { echo "invalid --ref: unexpected error: $(cat badref.err)"; exit 1; }
echo "invalid id & option rejection: ok"

if [ -f "$repo/index.v2.json" ]; then
  node "$cli" --repo "$repo" --list > list.txt
  [ -s list.txt ] || { echo "v2 list: empty"; exit 1; }
  id=$(awk 'NR == 1 { print $1 }' list.txt)
  echo "v2 list: $(wc -l < list.txt | tr -d ' ') models, first $id"

  node "$cli" --repo "$repo" "$id" > fetch.txt
  [ -f "$id/model.json" ] || { echo "v2 fetch: $id/model.json missing"; exit 1; }
  [ ! -e "$id/.git" ] || { echo "v2 fetch: $id should not be a git repo"; exit 1; }
  grep -q "tesserax --recipe kindling:$id serve" fetch.txt || { echo "v2 fetch: missing tesserax hint"; cat fetch.txt; exit 1; }
  mkdir ref && git -C "$repo" archive HEAD "$id" | tar -x -C ref
  diff -r "ref/$id" "$id" > /dev/null || { echo "v2 fetch: $id differs from $id at HEAD"; exit 1; }
  echo "v2 fetch: $id matches HEAD:$id"

  node "$cli" --repo "$repo" --history "$id" hist > /dev/null
  [ "$(git -C hist rev-parse --abbrev-ref HEAD)" = main ] || { echo "v2 history: not on main"; exit 1; }
  [ -z "$(git -C hist status --porcelain)" ] || { echo "v2 history: work tree not clean"; exit 1; }
  [ "$(git -C hist rev-parse HEAD:model.json)" = "$(git -C "$repo" rev-parse "HEAD:$id/model.json")" ] \
    || { echo "v2 history: model.json is not the repo's"; exit 1; }
  echo "v2 history: $(git -C hist rev-list --count HEAD) commits"

  if node "$cli" --repo "$repo" no-such-recipe 2> err.txt; then echo "unknown id: exit 0"; exit 1; fi
  grep -q "no recipe no-such-recipe" err.txt || { echo "unknown id: $(cat err.txt)"; exit 1; }
  if node "$cli" --repo "$repo" "foo/bar" 2> slash.err; then echo "v2 slash id: exit 0"; exit 1; fi
  grep -q "invalid model id" slash.err || { echo "v2 slash id: $(cat slash.err)"; exit 1; }
  if node "$cli" --repo "$repo" constructor 2> proto.err; then echo "v2 prototype id: exit 0"; exit 1; fi
  grep -q "no recipe constructor" proto.err || { echo "v2 prototype id: $(cat proto.err)"; exit 1; }
  echo "v2 unknown & invalid ids: refused"
elif [ -f "$repo/index.json" ]; then
  node "$cli" --repo "$repo" --list > list.txt
  id=$(awk 'NR == 1 { print $1 }' list.txt)
  path=$(awk 'NR == 1 { print $NF }' list.txt)
  echo "v1 list: $(wc -l < list.txt | tr -d ' ') recipes, first $id ($path)"
fi

# A historical v1 generated recipe fixture: fetched whole, no .env made, the hint names tesserax and no README;
# a retired one still resolves.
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
grep -q '^demo-live ' flist.txt || { echo "v1 fixture: demo-live is not listed"; exit 1; }
if grep -q demo-old flist.txt; then echo "v1 fixture: a retired recipe is listed"; exit 1; fi
node "$cli" --repo "$fix" demo-live gen > gen.txt
for f in recipe.toml kindling.json docs/bench.png; do [ -f "gen/$f" ] || { echo "v1 fixture: gen/$f missing"; exit 1; }; done
[ ! -e gen/.env ] || { echo "v1 fixture: a .env appeared without .env.example"; exit 1; }
grep -q 'tesserax --recipe' gen.txt || { echo "v1 fixture: no tesserax hint"; cat gen.txt; exit 1; }
if grep -q 'README' gen.txt; then echo "v1 fixture: the hint names a README that is not there"; exit 1; fi
node "$cli" --repo "$fix" demo/rtx-5090/1x/exlr8-tessera/ genpath > /dev/null
[ -f genpath/recipe.toml ] || { echo "v1 fixture: fetch by path failed"; exit 1; }
node "$cli" --repo "$fix" demo-old old > /dev/null 2> old.err
grep -q 'demo-old is retired' old.err || { echo "v1 fixture: retired notice missing"; exit 1; }
[ -f old/recipe.toml ] || { echo "v1 fixture: a retired recipe cannot be fetched"; exit 1; }
node "$cli" --repo "$fix" --history demo-live genhist > /dev/null
[ "$(git -C genhist rev-list --count HEAD)" = 2 ] || { echo "v1 fixture: history lost a release"; exit 1; }
[ -f genhist/recipe.toml ] && [ ! -e genhist/demo ] || { echo "v1 fixture: history is not re-rooted at the folder"; exit 1; }
echo "v1 fixture: list, fetch, retired and history ok"

# A mixed-revision repo containing BOTH index.v2.json and index.json (like pre-retirement commits):
# v2 models resolve from index.v2.json while explicit historical v1 IDs and paths still resolve from index.json.
mixed="$work/mixed"
mkdir -p "$mixed/v2-demo" "$mixed/legacy/dgx-spark/4x/exlr8-tessera"
printf '{"schema":"2.0.0","kind":"model","model":{"id":"v2-demo","title":"V2 Demo","workload":"llm"}}\n' > "$mixed/v2-demo/model.json"
printf 'name = "legacy"\n' > "$mixed/legacy/dgx-spark/4x/exlr8-tessera/recipe.toml"
printf 'SECRET=1\n' > "$work/outside.env"
ln -s "$work/outside.env" "$mixed/legacy/dgx-spark/4x/exlr8-tessera/.env.example"
cat > "$mixed/index.v2.json" <<'JSON'
{"schema":"2.0.0","models":{"v2-demo":{"model":{"id":"v2-demo","title":"V2 Demo","workload":"llm"},"variants":[{"name":"k4","status":"stable"}]}}}
JSON
cat > "$mixed/index.json" <<'JSON'
{"version":1,"recipes":[{"id":"legacy-4x-spark","path":"legacy/dgx-spark/4x/exlr8-tessera","url":"https://example.invalid/legacy","model":"legacy","hardware":"dgx-spark","hardware_name":"DGX Spark","count":4,"status":"stable","kindling":{"title":"Legacy"}}]}
JSON
gm="git -C $mixed -c user.name=smoke -c user.email=smoke@example.invalid"
git -C "$mixed" init -q -b main
$gm add -A && $gm commit -q -m "mixed"
node "$cli" --repo "$mixed" v2-demo mixed-v2 > /dev/null
[ -f mixed-v2/model.json ] || { echo "mixed: v2 fetch failed"; exit 1; }
node "$cli" --repo "$mixed" legacy-4x-spark mixed-v1 > /dev/null
[ -f mixed-v1/recipe.toml ] || { echo "mixed: historical v1 id failed"; exit 1; }
[ ! -e mixed-v1/.env ] || { echo "mixed: symlinked .env.example should not be copied"; exit 1; }
node "$cli" --repo "$mixed" legacy/dgx-spark/4x/exlr8-tessera mixed-v1-path > /dev/null
[ -f mixed-v1-path/recipe.toml ] || { echo "mixed: historical v1 path failed"; exit 1; }
ln -s "$work/nowhere" "$work/dangling-dest"
if node "$cli" --repo "$mixed" v2-demo "$work/dangling-dest" > /dev/null 2> sym.err; then
  echo "dangling symlink dest: expected non-zero exit"; exit 1
fi
grep -q "not a directory" sym.err || { echo "dangling symlink dest: $(cat sym.err)"; exit 1; }
echo "mixed revision & symlink guards: ok"

# A malicious index containing traversal or .git path components is refused.
mal="$work/malicious"
mkdir -p "$mal/ok"
printf 'bad\n' > "$mal/ok/model.json"
cat > "$mal/index.json" <<'JSON'
{"version":1,"recipes":[{"id":"bad-git","path":"ok/.git","url":"https://example.invalid/bad","model":"ok","hardware":"x","hardware_name":"X","count":1,"status":"stable","kindling":{"title":"Bad"}}]}
JSON
gmal="git -C $mal -c user.name=smoke -c user.email=smoke@example.invalid"
git -C "$mal" init -q -b main
$gmal add -A && $gmal commit -q -m "malicious"
if node "$cli" --repo "$mal" bad-git mal-out > /dev/null 2> mal.err; then
  echo "malicious .git path: expected non-zero exit"; exit 1
fi
grep -q "invalid index recipe path" mal.err || { echo "malicious .git path: $(cat mal.err)"; exit 1; }
echo "malicious index: refused"

# A repo with neither index.v2.json nor index.json fails cleanly.
empty="$work/empty"
mkdir -p "$empty"
git -C "$empty" init -q -b main
printf 'hi\n' > "$empty/README.md"
git -C "$empty" -c user.name=smoke -c user.email=smoke@example.invalid add -A
git -C "$empty" -c user.name=smoke -c user.email=smoke@example.invalid commit -q -m "empty"
if node "$cli" --repo "$empty" --list > /dev/null 2> empty.err; then
  echo "empty repo: expected non-zero exit"; exit 1
fi
grep -q "neither index.v2.json nor index.json" empty.err || { echo "empty repo: unexpected error: $(cat empty.err)"; exit 1; }
echo "empty repo: refused"
echo smoke OK
