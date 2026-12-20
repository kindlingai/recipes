#!/usr/bin/env python3
"""Validate recipe.toml files (base + every named profile + direct .toml path) with a real tesserax binary.

  python3 tools/check_tesserax.py --bin /path/to/tesserax [DIR ...]

Without DIRs, checks every active (non-external, non-retired) recipe that has a recipe.toml.
Runs with an isolated empty HOME, TESSERA_BACKEND=cpu, and unset HF_TOKEN so local state and GPU probes never mask parse/schema errors.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _active_tessera_dirs():
    out = []
    for kf in sorted(ROOT.glob('*/*/*/*/kindling.json')):
        rel = kf.parent.relative_to(ROOT).as_posix()
        try:
            status = json.loads(kf.read_text()).get('status')
        except (OSError, json.JSONDecodeError):
            status = None
        if status in ('external', 'retired'):
            continue
        if (kf.parent / 'recipe.toml').is_file():
            out.append(rel)
    return out


def _clean_env(empty_home):
    env = {k: v for k, v in os.environ.items() if k not in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN')}
    env['HOME'] = str(empty_home)
    env['TESSERA_RECIPES'] = str(Path(empty_home) / '.cache' / 'tessera')
    env['TESSERA_BACKEND'] = 'cpu'
    return env


def check_dir(binary, rel, root=None, env=None):
    """Return list of error strings for one recipe folder; empty means pass."""
    base = Path(root) if root is not None else ROOT
    d = base / rel
    rt = d / 'recipe.toml'
    if not rt.is_file():
        return []
    try:
        doc = tomllib.loads(rt.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        return [f'recipe.toml does not parse: {e}']

    profiles = sorted(doc['profile']) if isinstance(doc.get('profile'), dict) else []
    invocations = [
        ('base', [str(binary), '--recipe', str(d), 'recipe', '--json']),
        ('file', [str(binary), '--recipe', str(rt), 'recipe', '--json']),
    ]
    for name in profiles:
        invocations.append((f'profile:{name}', [str(binary), '--recipe', str(d), '--profile', name, 'recipe', '--json']))

    errors = []
    for label, cmd in invocations:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=30)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip().splitlines()
            msg = detail[-1] if detail else f'exit {proc.returncode}'
            errors.append(f'tesserax ({label}) failed: {msg}')
            continue
        try:
            parsed = json.loads(proc.stdout)
        except json.JSONDecodeError as e:
            errors.append(f'tesserax ({label}) returned invalid JSON: {e}')
            continue
        if not isinstance(parsed, dict) or not parsed.get('name'):
            errors.append(f'tesserax ({label}) output missing recipe name')
    return errors


def main():
    ap = argparse.ArgumentParser(description='Validate recipe.toml files with tesserax')
    ap.add_argument('--bin', required=True, help='path to tesserax binary')
    ap.add_argument('dirs', nargs='*', help='recipe folders to check (default: all active Tessera recipes)')
    args = ap.parse_args()

    binary = Path(args.bin)
    if not binary.is_file():
        raise SystemExit(f'check_tesserax: binary not found: {binary}')

    dirs = args.dirs or _active_tessera_dirs()
    checked = 0
    failed = 0
    with tempfile.TemporaryDirectory(prefix='tesserax-ci-') as tmp:
        env = _clean_env(tmp)
        for rel in dirs:
            kf = ROOT / rel / 'kindling.json'
            if kf.is_file():
                try:
                    status = json.loads(kf.read_text()).get('status')
                except (OSError, json.JSONDecodeError):
                    status = None
                if status in ('external', 'retired'):
                    continue
            if not (ROOT / rel / 'recipe.toml').is_file():
                continue
            checked += 1
            errs = check_dir(binary, rel, root=ROOT, env=env)
            for err in errs:
                print(f'::error file={rel}/recipe.toml::{err}')
                failed += 1
            if not errs:
                print(f'tesserax: {rel}: ok')

    print(f'check_tesserax: {checked} recipe(s) checked, {failed} error(s)')
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
