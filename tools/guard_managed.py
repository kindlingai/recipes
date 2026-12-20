#!/usr/bin/env python3
"""Guard schema v2 model documents so only release-bot PRs can write them and release PRs preserve compatibility.

  python3 tools/guard_managed.py --base REV [--head REV] [--repo DIR] [--author LOGIN --head-repo OWNER/NAME
      --base-repo OWNER/NAME --head-ref BRANCH]

Compares REV...HEAD of the repo (a pull request). CI runs the copy of this script that is on the base branch, never
the one in the pull request.

A release pull request is: authored by kindling-release-bot[bot], from a branch of this repo named mirror/<64 hex>
(the release id). It may add or update <model>/model.json and <model>/overlays.json (schema v2). It may not delete
anything, break compatibility (changing model.id or deleting/renaming existing variants, components, or rungs), or
touch any other path (the Index workflow writes index.v2.json, overlays.v2.json, and the README table after the merge).

Every other pull request may not add, modify, rename, or delete <model>/model.json, <model>/overlays.json,
index.v2.json, or overlays.v2.json.
"""
import argparse
import json
import re
import subprocess
import sys

BOT = 'kindling-release-bot[bot]'
BRANCH = re.compile(r'^mirror/([0-9a-f]{64})\Z')
V2_DOC = re.compile(r'^[a-z0-9][a-z0-9.-]*/(model|overlays)\.json\Z')
NOT_MODELS = {'tools', 'schema', 'cli', 'template'}
GENERATED_INDEX = frozenset({'index.v2.json', 'overlays.v2.json'})
README_START = '<!-- recipes:index:start -->'
README_END = '<!-- recipes:index:end -->'
MODES = ('100644',)


def _readme_generated_block(text):
    if text is None:
        return None
    a, b = text.find(README_START), text.find(README_END)
    if a < 0 or b < a:
        return None
    return text[a:b + len(README_END)]


def is_v2_doc(path):
    return bool(V2_DOC.match(path)) and path.split('/')[0] not in NOT_MODELS


class Repo:
    def __init__(self, root):
        self.root = root

    def git(self, *args):
        r = subprocess.run(['git', *args], cwd=self.root, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f'guard_managed: git {" ".join(args)}: {r.stderr.strip()}')
        return r.stdout

    def show(self, rev, path):
        r = subprocess.run(['git', 'show', f'{rev}:{path}'], cwd=self.root, capture_output=True, text=True)
        return r.stdout if r.returncode == 0 else None

    def changes(self, base, head):
        """{path: (status, new mode)} for base...head, renames shown as a delete and an add."""
        out = self.git('diff', '--raw', '--no-renames', '-z', f'{base}...{head}').split('\0')
        found = {}
        for meta, path in zip(out[0::2], out[1::2]):
            old, new, _, _, status = meta[1:].split(' ')
            found[path] = (status, new)
        return found


def compat_problems(path, was_text, now_text):
    """Compatibility violations when a release PR updates an existing v2 model.json or overlays.json."""
    if was_text is None or now_text is None:
        return []
    try:
        was = json.loads(was_text)
    except ValueError:
        return []
    try:
        now = json.loads(now_text)
    except ValueError as e:
        return [f'{path}: invalid JSON: {e}']
    if not isinstance(was, dict) or not isinstance(now, dict):
        return []

    bad = []
    if path.endswith('/overlays.json'):
        was_mid = was.get('model_id')
        now_mid = now.get('model_id')
        if was_mid is not None and now_mid != was_mid:
            bad.append(f'{path}: model_id changed from {was_mid!r} to {now_mid!r}; model ids are permanent')
        return bad

    if not path.endswith('/model.json'):
        return bad

    was_id = (was.get('model') or {}).get('id') if isinstance(was.get('model'), dict) else None
    now_id = (now.get('model') or {}).get('id') if isinstance(now.get('model'), dict) else None
    if was_id is not None and now_id != was_id:
        bad.append(f'{path}: model.id changed from {was_id!r} to {now_id!r}; model ids are permanent')

    was_variants = [v['name'] for v in (was.get('variants') or []) if isinstance(v, dict) and isinstance(v.get('name'), str)]
    now_variants = {v['name'] for v in (now.get('variants') or []) if isinstance(v, dict) and isinstance(v.get('name'), str)}
    for vn in was_variants:
        if vn not in now_variants:
            bad.append(f'{path}: variant {vn!r} was removed or renamed; keep it with status "retired" instead')

    was_comps = {
        c['name']: c for c in (was.get('components') or [])
        if isinstance(c, dict) and isinstance(c.get('name'), str)
    }
    now_comps = {
        c['name']: c for c in (now.get('components') or [])
        if isinstance(c, dict) and isinstance(c.get('name'), str)
    }
    for cn, wc in sorted(was_comps.items()):
        if cn not in now_comps:
            bad.append(f'{path}: component {cn!r} was removed; existing component names are permanent')
            continue
        was_rungs = [r['name'] for r in (wc.get('ladder') or []) if isinstance(r, dict) and isinstance(r.get('name'), str)]
        now_rungs = {r['name'] for r in (now_comps[cn].get('ladder') or []) if isinstance(r, dict) and isinstance(r.get('name'), str)}
        for rn in was_rungs:
            if rn not in now_rungs:
                bad.append(f'{path}: component {cn!r} rung {rn!r} was removed; existing rung names are permanent')

    return bad


def guard(repo, base, head, author=None, head_repo=None, base_repo=None, head_ref=None):
    """Problems with the change base...head as strings; empty when it is allowed."""
    changes = repo.changes(base, head)
    m = BRANCH.match(head_ref or '')
    if author == BOT and m and head_repo and head_repo == base_repo:
        bad = []
        for path, (status, mode) in sorted(changes.items()):
            if status == 'D':
                bad.append(f'{path}: a release never deletes; retire the variant (status retired) and keep the document')
            elif mode not in MODES:
                bad.append(f'{path}: mode {mode} is not a regular file')
            elif not is_v2_doc(path):
                bad.append(f'{path}: not a path a release changes')
            else:
                bad += compat_problems(path, repo.show(base, path), repo.show(head, path))
        return bad
    bad = []
    for path in sorted(changes):
        if is_v2_doc(path):
            bad.append(
                f'{path}: schema v2 model documents are generated by a Kindling release; '
                'change their private source instead'
            )
        elif path in GENERATED_INDEX:
            bad.append(f'{path}: generated by the Index workflow on main; do not modify in a pull request')
        elif path == 'README.md':
            was_block = _readme_generated_block(repo.show(base, path))
            now_block = _readme_generated_block(repo.show(head, path))
            if was_block is not None and now_block != was_block:
                bad.append(
                    f'{path}: the generated model table between {README_START} and {README_END} '
                    'is written by the Index workflow on main; do not modify it in a pull request'
                )
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--base', required=True)
    ap.add_argument('--head', default='HEAD')
    ap.add_argument('--repo', default='.')
    ap.add_argument('--author')
    ap.add_argument('--head-repo')
    ap.add_argument('--base-repo')
    ap.add_argument('--head-ref')
    a = ap.parse_args()
    bad = guard(Repo(a.repo), a.base, a.head, a.author, a.head_repo, a.base_repo, a.head_ref)
    for b in bad:
        print(f'::error::{b}')
    print(f'guard_managed: {"FAIL" if bad else "ok"}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
