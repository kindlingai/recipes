#!/usr/bin/env bash
# Static checks: compose renders, knobs.sh resolves every TUNE and bundled manifest, pins agree across files.
set -euo pipefail
cd "$(dirname "$0")/.."
fail() { echo "FAIL: $*" >&2; exit 1; }
cp .env.example /tmp/recipe-test.env
for t in speed balanced quality max-quality; do
  v=$(env -i TUNE=$t bash -c '. ./knobs.sh >/dev/null; echo "$VARIANT"')
  case "$t:$v" in
    speed:bit201-k4sh|balanced:bit248-opt|quality:k3-k4sh|max-quality:k4) echo "ok TUNE=$t -> $v" ;;
    *) fail "TUNE=$t -> '$v'" ;;
  esac
done
for t in speed balanced quality; do
  p=$(env -i TUNE=$t RECIPE_DIR=. bash -c '. ./knobs.sh >/dev/null; echo "$VARIANT"')
  [ -f "$p" ] || fail "bundled manifest for TUNE=$t missing: $p"
  python3 - "$p" <<'PY' || fail "invalid manifest JSON: $p"
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("format") == "exlr8-v2-manifest" and d.get("set_id") and len(d.get("layers", {})) == 43, list(d.keys())
PY
  echo "ok bundled manifest $t -> $p"
done
v=$(env -i bash -c '. ./knobs.sh >/dev/null; echo "$VARIANT"'); [ "$v" = bit201-k4sh ] || fail "default TUNE -> '$v' (want bit201-k4sh)"
grep -q '^TUNE=speed$' .env.example || fail ".env.example default is not TUNE=speed"
grep -q './manifests:/opt/glm53f-pro6000/manifests:ro' compose.yaml || fail "compose.yaml missing ./manifests mount"
img=$(grep -oE 'ghcr.io/[a-z0-9/._-]+@sha256:[0-9a-f]{64}' compose.yaml | head -1); [ -n "$img" ] || fail "compose.yaml image not digest-pinned"
python3 - "$img" <<'PY' || fail "kindling.json engine image != compose.yaml"
import json,sys
d=json.load(open("kindling.json")); e=d["engine"]
assert f'{e["image"]}@{e["image_digest"]}' == sys.argv[1] or e["image"] == sys.argv[1], (e, sys.argv[1])
PY
m=$(grep -oE '^MODEL=.*@[0-9a-f]{40}$' .env.example | sed 's/.*@//'); python3 -c "import json,sys;assert json.load(open('kindling.json'))['weights_commit']=='$m'" || fail "weights pin mismatch"
grep -q '6cc6c481eee930a5139619ed919f78726371adbc' .env.example || fail "drafter not pinned to the Apache-2.0 commit"
! grep -rIl -E '/home/|/tank/|192\.168\.|frankennas|home-one' --exclude-dir=.git --exclude=test_recipe.sh . || fail "private path or host name in tree"
echo "ALL PASS"
