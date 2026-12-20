#!/usr/bin/env python3
"""Guard release-bot PRs and managed v1 folders, and keep what consumers rely on from changing.

  python3 tools/guard_managed.py --base REV [--head REV] [--repo DIR] [--author LOGIN --head-repo OWNER/NAME
      --base-repo OWNER/NAME --head-ref BRANCH]

Compares REV...HEAD of the repo (a pull request). CI runs the copy of this script that is on the base branch, never
the one in the pull request. managed.json (when present) is read from the base, so a change cannot widen its own
allowance.

A release pull request is: authored by kindling-release-bot[bot], from a branch of this repo named mirror/<64 hex>
(the release id). It may write a model's <model>/model.json and <model>/overlays.json (schema v2) without requiring
managed.json. While managed.json still exists on the base branch, a release may also change managed.json, the files
recipe.toml, kindling.json and docs/*.png (not docs/card.png) of folders whose managed.json value is that release id,
and add keys to models.json and hardware.json. It may not delete anything, remove a managed.json key, or touch any
other path (the Index workflow writes the generated index files and README tables after the merge).

Every other (maintainer) pull request may never add, modify, rename, or delete <model>/model.json or
<model>/overlays.json (only authentic release PRs write them). To retire v1, a maintainer PR may remove complete v1
<model>/<hardware>/<count>x/<variant>/ folders, models.json, hardware.json, index.json, and managed.json — deleting
managed.json is only allowed when every managed v1 folder listed in base managed.json is also completely deleted in
the same PR. Modifying managed.json, editing or partially deleting a listed v1 folder, or altering/removing a
models.json or hardware.json entry used by a remaining listed folder remains forbidden.
"""
import argparse
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import managed  # noqa: E402
except ImportError:
    managed = None

BOT = 'kindling-release-bot[bot]'
BRANCH = re.compile(r'^mirror/([0-9a-f]{64})$')
RELEASE_FILE = re.compile(r'^(recipe\.toml|kindling\.json|docs/[A-Za-z0-9][A-Za-z0-9._-]*\.png)$')
V2_DOC = re.compile(r'^[a-z0-9][a-z0-9.-]*/(model|overlays)\.json$')
NOT_MODELS = {'tools', 'schema', 'cli', 'template'}
REGISTRIES = {'models.json': 0, 'hardware.json': 1}  # file -> index of the folder segment that keys it
MODES = ('100644', '000000')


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

    def has_files(self, rev, prefix):
        """True when rev has any tracked file under prefix/."""
        return bool(self.git('ls-tree', '--name-only', rev, f'{prefix}/').strip())

    def changes(self, base, head):
        """{path: (status, new mode)} for base...head, renames shown as a delete and an add."""
        out = self.git('diff', '--raw', '--no-renames', '-z', f'{base}...{head}').split('\0')
        found = {}
        for meta, path in zip(out[0::2], out[1::2]):
            old, new, _, _, status = meta[1:].split(' ')
            found[path] = (status, new)
        return found


def folder(path):
    parts = path.split('/')
    return '/'.join(parts[:4]) if len(parts) >= 4 else None


def registry(repo, rev, name):
    text = repo.show(rev, name)
    if text is None:
        return {}
    try:
        doc = json.loads(text)
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


def used_keys(paths):
    """{registry file: keys that some managed folder uses}."""
    return {name: {p.split('/')[i] for p in paths} for name, i in REGISTRIES.items()}


def registry_problems(repo, base, head, paths, allowed_new):
    """Changes to models.json and hardware.json. Entries a managed folder (in paths) uses are frozen. Other entries
    change only by a release, which may add keys in allowed_new[file] (None: nothing may change)."""
    bad = []
    used = used_keys(paths)
    for name in REGISTRIES:
        was_text, now_text = repo.show(base, name), repo.show(head, name)
        if paths and was_text is not None and now_text is None:
            bad.append(f'{name} cannot be deleted while managed v1 folders still exist')
            continue
        was, now = registry(repo, base, name), registry(repo, head, name)
        if was is None or now is None:
            bad.append(f'{name} must be a JSON object')
            continue
        for key in sorted(set(was) | set(now)):
            if key in was and key in now and was[key] == now[key]:
                continue
            if key in used[name]:
                bad.append(f'{name}: {key!r} belongs to a managed recipe and changes only with a release')
            elif allowed_new is None:
                continue  # an unrelated entry: a hand-written recipe's business
            elif key in was:
                bad.append(f'{name}: {key!r} exists; a release only adds entries')
            elif key not in allowed_new[name]:
                bad.append(f'{name}: {key!r} is not used by a folder of this release')
    return bad


def compat_problems(rel, was_k, now_k, was_t, now_t):
    """What a consumer selects by, for a folder that exists before and after: it must not move."""
    bad = []
    if was_k.get('id') != now_k.get('id'):
        bad.append(f'{rel}: recipe id {was_k.get("id")!r} became {now_k.get("id")!r}; ids are permanent')
    lost = {c.get('id') for c in was_k.get('configs') or []} - {c.get('id') for c in now_k.get('configs') or []}
    if lost:
        bad.append(f'{rel}: configs {sorted(lost)} were dropped; benchmark history keeps its config ids')
    lost = set(was_t.get('profile') or {}) - set(now_t.get('profile') or {})
    if lost:
        bad.append(f'{rel}: profiles {sorted(lost)} were dropped; --profile selectors keep working')
    a, b = was_k.get('tessera') or {}, now_k.get('tessera') or {}
    for key, default in (('backend', None), ('arch', None), ('auto_select', True)):
        if a.get(key, default) != b.get(key, default):
            bad.append(f'{rel}: tessera.{key} {a.get(key, default)!r} became {b.get(key, default)!r}; '
                       'selection by machine would change, so add a new variant folder instead')
    return bad


def v2_doc_problems(changes):
    """Non-release PRs may never add, modify, rename, or delete <model>/(model|overlays).json."""
    return [
        f'{path}: schema v2 model documents are generated by a Kindling release; '
        'change their private source instead'
        for path in sorted(changes) if is_v2_doc(path)
    ]


def v2_release_problems(changes):
    """Release PR rules once managed.json is gone: only <model>/model.json and <model>/overlays.json."""
    bad = []
    for path, (status, mode) in sorted(changes.items()):
        if status == 'D':
            bad.append(f'{path}: a release never deletes; retire the variant (status retired) and keep the document')
        elif mode not in MODES:
            bad.append(f'{path}: mode {mode} is not a regular file')
        elif not is_v2_doc(path):
            bad.append(f'{path}: not a path a release changes')
    return bad


def guard(repo, base, head, author=None, head_repo=None, base_repo=None, head_ref=None):
    """Problems with the change base...head as strings; empty when it is allowed."""
    changes = repo.changes(base, head)
    m = BRANCH.match(head_ref or '')
    is_release = bool(author == BOT and m and head_repo and head_repo == base_repo)

    was_text = repo.show(base, 'managed.json')
    if was_text is None:
        if is_release:
            return v2_release_problems(changes)
        bad = v2_doc_problems(changes)
        now_text = repo.show(head, 'managed.json')
        if now_text is not None and managed is not None:
            try:
                now_paths = managed.parse(now_text)
            except managed.ManagedError as x:
                return bad + [str(x)]
            if now_paths:
                bad.append('managed.json is changed only by a release pull request '
                           '(kindling-release-bot, branch mirror/<id>)')
        return bad

    try:
        was_paths = managed.parse(was_text)
    except managed.ManagedError as x:
        return [f'base: {x}']

    now_text = repo.show(head, 'managed.json')
    if is_release:
        if now_text is None:
            return ['managed.json is deleted']
        try:
            now_paths = managed.parse(now_text)
        except managed.ManagedError as x:
            return [str(x)]
        every = set(was_paths) | set(now_paths)
        touched = {}
        for path in changes:
            if (rel := folder(path)) in every:
                touched.setdefault(rel, []).append(path)
        return release_problems(repo, base, head, changes, was_paths, now_paths, touched, m.group(1))

    bad = v2_doc_problems(changes)
    if now_text is None:
        now_paths = {}
        still_present = sorted(rel for rel in was_paths if repo.has_files(head, rel))
        if still_present:
            bad.append(
                f'managed.json cannot be deleted while managed v1 folders still exist '
                f'({still_present[0]}; remove all {len(still_present)} managed folder(s) in the same PR)'
            )
    else:
        try:
            now_paths = managed.parse(now_text)
        except managed.ManagedError as x:
            return bad + [str(x)]
        if 'managed.json' in changes:
            bad.append('managed.json is changed only by a release pull request (kindling-release-bot, branch mirror/<id>)')

    every = set(was_paths) | set(now_paths)
    touched = {}
    for path in changes:
        if (rel := folder(path)) in every:
            touched.setdefault(rel, []).append(path)

    for rel, paths in sorted(touched.items()):
        if all(changes[p][0] == 'D' for p in paths) and not repo.has_files(head, rel):
            continue  # complete deletion of a v1 managed folder (retiring v1)
        bad.append(f'{rel} is generated by a Kindling release; change its private source, not {paths[0]}')

    remaining = {rel for rel in every if repo.has_files(head, rel)}
    return bad + registry_problems(repo, base, head, remaining, None)


def release_problems(repo, base, head, changes, was_paths, now_paths, touched, release):
    bad = []
    for path, (status, mode) in sorted(changes.items()):
        if status == 'D':
            bad.append(f'{path}: a release never deletes; retire the recipe (status retired) and keep the folder')
        elif mode not in MODES:
            bad.append(f'{path}: mode {mode} is not a regular file')
    bumped = {p for p, r in now_paths.items() if was_paths.get(p) != r}
    for rel in sorted(set(was_paths) - set(now_paths)):
        bad.append(f'managed.json: {rel} was removed; managed paths are kept')
    for rel in sorted(bumped):
        if now_paths[rel] != release:
            bad.append(f'managed.json: {rel} is set to {now_paths[rel][:12]}, this release is {release[:12]}')
    for rel in sorted(set(now_paths) - set(was_paths)):
        bad += [f'{rel}: {m}' for m in new_folder_problems(repo, base, head, rel)]

    for rel, paths in sorted(touched.items()):
        if now_paths.get(rel) != release:
            bad.append(f'{rel}: changed, but managed.json does not assign it to release {release[:12]}')
            continue
        for path in paths:
            if not RELEASE_FILE.match(path[len(rel) + 1:]) or path.endswith('docs/card.png'):
                bad.append(f'{path}: a release writes recipe.toml, kindling.json and docs/*.png (not card.png) only')
        bad += [f'{rel}: {m}' for m in managed.dir_problems(repo.show(head, f'{rel}/kindling.json'),
                                                            repo.show(head, f'{rel}/recipe.toml'))]
        was_k, now_k = repo.show(base, f'{rel}/kindling.json'), repo.show(head, f'{rel}/kindling.json')
        was_t, now_t = repo.show(base, f'{rel}/recipe.toml'), repo.show(head, f'{rel}/recipe.toml')
        if was_k and now_k and was_t and now_t:
            try:
                bad += compat_problems(rel, json.loads(was_k), json.loads(now_k), tomllib.loads(was_t),
                                       tomllib.loads(now_t))
            except (ValueError, tomllib.TOMLDecodeError):
                pass  # dir_problems already reported what does not parse

    allowed = {'managed.json', *REGISTRIES}
    for path in sorted(changes):
        if path not in allowed and folder(path) not in touched and not is_v2_doc(path):
            bad.append(f'{path}: not a path a release changes')
    new = used_keys(bumped)
    return bad + registry_problems(repo, base, head, set(was_paths), new)


def new_folder_problems(repo, base, head, rel):
    """A folder joining managed.json must be a tessera recipe that was never a compose or external recipe."""
    old = repo.show(base, f'{rel}/kindling.json')
    bad = []
    if old is not None:
        try:
            k = json.loads(old)
        except ValueError:
            return ['an unreadable kindling.json is already there; repair it before adopting the folder']
        if k.get('status') == 'external' or not isinstance(k.get('tessera'), dict):
            bad.append('an external or compose recipe stays unmanaged')
    if repo.show(base, f'{rel}/compose.yaml') is not None:
        bad.append('has a compose.yaml and stays unmanaged')
    if repo.show(head, f'{rel}/kindling.json') is None or repo.show(head, f'{rel}/recipe.toml') is None:
        bad.append('joins managed.json without kindling.json and recipe.toml')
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
