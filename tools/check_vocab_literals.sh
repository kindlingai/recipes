#!/bin/sh
# Fail on a hand-written list of tessera workloads: a literal holding three or more quoted workload names in a row
# (one line or several, separated by commas, spaces or `|`). Workloads come from tessera's cli.json through
# tools/vocab.py; generated files, the pinned cli.json and tests are exempt.
#   sh tools/check_vocab_literals.sh
set -eu
cd "$(dirname "$0")/.."
command -v rg > /dev/null || { echo 'check_vocab_literals: needs ripgrep (rg)' >&2; exit 2; }
names=$(python3 -c 'import sys; sys.path.insert(0, "tools"); import vocab; print("|".join(sorted(vocab.load().workloads)))')
q="[\"'\`]"
if rg -n -U --no-heading "(?:${q}(?:${names})${q}[\\s,|]*){3}" \
    -g '!tools/tessera-cli.json' -g '!index.json' -g '!index.v2.json' -g '!overlays.v2.json' \
    -g '!tools/test_*.py' -g '!**/node_modules/**'; then
  echo 'check_vocab_literals: a literal above lists tessera workloads by hand; read them from tools/vocab.py' \
    '(tessera cli.json) instead' >&2
  exit 1
fi
echo 'check_vocab_literals: no hand-written workload lists'
