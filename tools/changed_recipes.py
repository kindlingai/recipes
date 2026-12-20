#!/usr/bin/env python3
"""Pick the v2 models a CI run covers, as a JSON list.

  python3 tools/changed_recipes.py --base REV   models with a file changed since REV (git diff REV...HEAD)
  python3 tools/changed_recipes.py --all        every v2 model
  python3 tools/changed_recipes.py --id ID      the model whose folder / id is ID (a dispatch)

Prints a check=<json> line (append it to $GITHUB_OUTPUT) listing the v2 model folder names.
A change to tools/, schema/, or recipes.yml selects every model for check.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SHARED = ('tools/', 'schema/', '.github/workflows/recipes.yml', '.github/actions/tesserax/')


def models(root=None):
    base = Path(root) if root is not None else ROOT
    return {slug: base / slug / 'model.json' for slug in v2.model_dirs(base)}


def select(root=None, base_rev=None, all_models_flag=False, model_id=None):
    base = Path(root) if root else ROOT
    all_models = models(base)
    if all_models_flag:
        check_dirs = set(all_models)
    elif model_id:
        check_dirs = {model_id} & set(all_models)
        if not check_dirs:
            raise SystemExit(f'changed_recipes: no model has id {model_id}')
    else:
        changed = subprocess.run(['git', 'diff', '--name-only', f'{base_rev}...HEAD'], cwd=base, check=True,
                                 capture_output=True, text=True).stdout.splitlines()
        touched = {p.split('/')[0] for p in changed if '/' in p} & set(all_models)
        shared = any(p.startswith(SHARED) for p in changed)
        check_dirs = set(all_models) if shared else touched
    return sorted(check_dirs)


def touched_models(root=None, base_rev=None, all_models_flag=False, model_id=None):
    base = Path(root) if root else ROOT
    all_models = models(base)
    if all_models_flag:
        return []
    if model_id:
        return [model_id] if model_id in all_models else []
    changed = subprocess.run(['git', 'diff', '--name-only', f'{base_rev}...HEAD'], cwd=base, check=True,
                             capture_output=True, text=True).stdout.splitlines()
    return sorted({p.split('/')[0] for p in changed if '/' in p} & set(all_models))


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--base')
    g.add_argument('--all', action='store_true')
    g.add_argument('--id')
    args = ap.parse_args()

    check = select(ROOT, base_rev=args.base, all_models_flag=args.all, model_id=args.id)
    touched = touched_models(ROOT, base_rev=args.base, all_models_flag=args.all, model_id=args.id)
    print(f'check={json.dumps(check)}')
    print(f'touched={json.dumps(touched)}')


if __name__ == '__main__':
    main()
