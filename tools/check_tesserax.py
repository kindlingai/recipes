#!/usr/bin/env python3
"""Validate v2 model directories (model.json + overlays.json + every active variant) with a real tesserax binary.

  python3 tools/check_tesserax.py --bin /path/to/tesserax [DIR ...]

Without DIRs, checks every v2 model folder (<model>/model.json).
Runs with an isolated empty HOME, TESSERA_BACKEND=cpu, and unset HF_TOKEN so local state and GPU probes never mask
parse/schema/resolution errors.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def _v2_model_dirs(root=None):
    base = Path(root) if root is not None else ROOT
    out = []
    for mf in sorted(base.glob('*/model.json')):
        slug = mf.parent.name
        if slug in v2.NOT_MODELS or slug.startswith('.'):
            continue
        out.append(slug)
    return out


def _clean_env(empty_home):
    env = {k: v for k, v in os.environ.items() if k not in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN')}
    env['HOME'] = str(empty_home)
    env['TESSERA_RECIPES'] = str(Path(empty_home) / '.cache' / 'tessera')
    env['TESSERA_BACKEND'] = 'cpu'
    return env


def _concrete_arch(glob):
    return glob.replace('*', '0') if isinstance(glob, str) else None


def check_dir(binary, rel, root=None, env=None):
    """Return list of error strings for one v2 model folder; empty means pass."""
    base = Path(root) if root is not None else ROOT
    d = base / rel
    mf = d / 'model.json'
    if not mf.is_file():
        return [f'{rel}/model.json not found']
    try:
        doc = json.loads(mf.read_text())
    except (OSError, ValueError) as e:
        return [f'model.json does not parse: {e}']
    if not isinstance(doc, dict):
        return ['model.json must be a JSON object']

    model_id = (doc.get('model') or {}).get('id') if isinstance(doc.get('model'), dict) else None
    ov_backends = []
    of = d / 'overlays.json'
    if of.is_file():
        try:
            odoc = json.loads(of.read_text())
            if isinstance(odoc, dict) and isinstance(odoc.get('overlays'), dict):
                ov_backends = sorted(odoc['overlays'])
        except (OSError, ValueError) as e:
            return [f'overlays.json does not parse: {e}']

    default_backend = ov_backends[0] if ov_backends else None
    base_args = ['recipe', '--json', '--vram-gib', '2048', '--host-gib', '2048']
    if default_backend:
        base_args += ['--backend', default_backend]

    invocations = [
        ('base', [str(binary), '--recipe', str(d), *base_args], False),
        ('file', [str(binary), '--recipe', str(mf), *base_args], False),
    ]
    for var in doc.get('variants') or []:
        if not isinstance(var, dict) or var.get('status') == 'retired':
            continue
        vname = var.get('name')
        if not isinstance(vname, str):
            continue
        req = var.get('requires') if isinstance(var.get('requires'), dict) else {}
        backend = req.get('backend') or default_backend
        arch = _concrete_arch(req.get('arch'))
        cmd = [str(binary), '--recipe', str(d), '--variant', vname, 'recipe', '--json',
               '--vram-gib', '2048', '--host-gib', '2048']
        if backend:
            cmd += ['--backend', backend]
        if arch:
            cmd += ['--arch', arch]
        invocations.append((f'variant:{vname}', cmd, True))

    errors = []
    for label, cmd, require_recipe in invocations:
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
            continue
        if model_id and parsed.get('name') != model_id:
            errors.append(f'tesserax ({label}) returned name {parsed.get("name")!r}, expected {model_id!r}')
        if require_recipe and parsed.get('weights') is None:
            notes = parsed.get('notes') if isinstance(parsed.get('notes'), list) else []
            gated_upgrade = any(isinstance(n, dict) and n.get('kind') == 'upgrade_tesserax' for n in notes)
            if not gated_upgrade:
                errors.append(f'tesserax ({label}) resolved no recipe (notes: {notes})')
    return errors


def main():
    ap = argparse.ArgumentParser(description='Validate v2 model directories with tesserax')
    ap.add_argument('--bin', required=True, help='path to tesserax binary')
    ap.add_argument('dirs', nargs='*', help='v2 model folders to check (default: all v2 models)')
    args = ap.parse_args()

    binary = Path(args.bin)
    if not binary.is_file():
        raise SystemExit(f'check_tesserax: binary not found: {binary}')

    dirs = args.dirs or _v2_model_dirs(ROOT)
    checked = 0
    failed = 0
    with tempfile.TemporaryDirectory(prefix='tesserax-ci-') as tmp:
        env = _clean_env(tmp)
        for rel in dirs:
            if not (ROOT / rel / 'model.json').is_file():
                continue
            checked += 1
            errs = check_dir(binary, rel, root=ROOT, env=env)
            for err in errs:
                print(f'::error file={rel}/model.json::{err}')
                failed += 1
            if not errs:
                print(f'tesserax: {rel}: ok')

    print(f'check_tesserax: {checked} model(s) checked, {failed} error(s)')
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
