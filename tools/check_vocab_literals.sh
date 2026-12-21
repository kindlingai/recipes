#!/bin/sh
# Fail on a hand-written list of tessera workloads: a literal holding three or more quoted workload names in a row
# (one line or several, separated by commas, spaces or `|`). Workloads come from tessera's cli.json through
# tools/vocab.py; generated files and tests are exempt.
#   sh tools/check_vocab_literals.sh
set -eu
cd "$(dirname "$0")/.."
exec python3 - <<'PY'
import fnmatch
import os
import re
import subprocess
import sys

sys.path.insert(0, "tools")
import vocab

names = "|".join(re.escape(w) for w in sorted(vocab.load().workloads))
pattern = re.compile(rf'(?:["\'`](?:{names})["\'`][\s,|]*){{3}}')
exempt = ("index.v2.json", "overlays.v2.json", "tools/test_*.py", "*/node_modules/*", "node_modules/*")

try:
    paths = subprocess.check_output(["git", "ls-files", "-z"], text=True).split("\0")
except Exception:
    paths = [
        os.path.relpath(os.path.join(root, f), ".")
        for root, dirs, files in os.walk(".")
        for f in files
        if ".git" not in root.split(os.sep)
    ]

hits = []
for rel in paths:
    if not rel or any(fnmatch.fnmatch(rel, pat) for pat in exempt) or not os.path.isfile(rel):
        continue
    try:
        text = open(rel, "r", encoding="utf-8").read()
    except (OSError, UnicodeDecodeError):
        continue
    for m in pattern.finditer(text):
        line_no = text.count("\n", 0, m.start()) + 1
        snippet = m.group(0).splitlines()[0]
        hits.append(f"{rel}:{line_no}:{snippet}")

if hits:
    print("\n".join(hits))
    print(
        "check_vocab_literals: a literal above lists tessera workloads by hand; "
        "read them from tools/vocab.py (tessera cli.json) instead",
        file=sys.stderr,
    )
    sys.exit(1)

print("check_vocab_literals: no hand-written workload lists")
PY
