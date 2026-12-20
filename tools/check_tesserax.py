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
DEFAULT_BACKEND = 'cuda'


def _clean_env(empty_home):
    env = {k: v for k, v in os.environ.items() if k not in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN')}
    env['HOME'] = str(empty_home)
    env['TESSERA_RECIPES'] = str(Path(empty_home) / '.cache' / 'tessera')
    env['TESSERA_BACKEND'] = 'cpu'
    return env


def _glob_match(pattern, text):
    """Case-insensitive `*`-glob match (matching tessera resolve.js::globMatch)."""
    p = pattern.lower()
    t = text.lower()
    pi = ti = 0
    star_p = -1
    star_t = 0
    while ti < len(t):
        if pi < len(p) and p[pi] == t[ti]:
            pi += 1
            ti += 1
        elif pi < len(p) and p[pi] == '*':
            star_p = pi
            pi += 1
            star_t = ti
        elif star_p != -1:
            pi = star_p + 1
            star_t += 1
            ti = star_t
        else:
            return False
    while pi < len(p) and p[pi] == '*':
        pi += 1
    return pi == len(p)


def _pick_concrete_arch(arch_globs, req_arch):
    """Pick a concrete device_arch string matching req_arch (if any) and every glob in arch_globs."""
    globs = [g for g in arch_globs if isinstance(g, str)]
    if isinstance(req_arch, str):
        globs.append(req_arch)
    if not globs:
        return None
    candidates = []
    for g in sorted(globs, key=lambda s: (s.count('*'), -len(s))):
        candidates.append(g.replace('*', '0'))
        candidates.append(g.replace('*', ''))
    for cand in candidates:
        if cand and all(_glob_match(g, cand) for g in globs):
            return cand
    return globs[-1].replace('*', '0')


def _leaf_overlay_paths(odoc):
    """Return sorted list of (backend, arch_globs, chain_nodes) for every leaf overlay node."""
    if not isinstance(odoc, dict):
        return []
    root_ov = odoc.get('overlays')
    if not isinstance(root_ov, dict):
        return []
    leaves = []

    def walk(node, backend, arch_globs, chain):
        if not isinstance(node, dict):
            return
        cur_chain = chain + [node]
        children = node.get('overlays')
        if isinstance(children, dict) and children:
            for k in sorted(children):
                walk(children[k], backend, arch_globs + (k,), cur_chain)
        else:
            leaves.append((backend, arch_globs, cur_chain))

    for backend in sorted(root_ov):
        walk(root_ov[backend], backend, (), [])
    return leaves


def _node_fabric_targets(variant, chain_nodes):
    """Return applicable (nodes, fabric) pairs for variant along chain_nodes."""
    vname = variant['name']
    has_1x_size = isinstance(variant.get('size'), dict) and (variant['size'].get('device_bytes') or 0) > 0
    fabrics = {None}
    multi_nodes = set()
    scoped_patches = []

    for node in chain_nodes:
        for sp in node.get('scoped') or []:
            if not isinstance(sp, dict):
                continue
            scope = sp.get('for') if isinstance(sp.get('for'), dict) else {}
            if 'variant' in scope and vname not in v2._names(scope['variant']):
                continue
            scoped_patches.append(sp)
            for f in v2._names(scope.get('fabric')):
                if isinstance(f, str):
                    fabrics.add(f)
            for n in v2._names(scope.get('nodes')):
                if isinstance(n, int) and n > 1:
                    multi_nodes.add(n)

    targets = []
    sorted_fabrics = sorted(fabrics, key=lambda x: '' if x is None else str(x))
    for f in sorted_fabrics:
        if has_1x_size or any(
            v2._scope_matches(sp.get('for'), vname, 1, f)
            and isinstance(sp.get('size'), dict)
            and (sp['size'].get('device_bytes') or 0) > 0
            for sp in scoped_patches
        ):
            targets.append((1, f))

    for n in sorted(multi_nodes):
        for f in sorted_fabrics:
            has_mn_size = any(
                isinstance(sp.get('for'), dict)
                and 'nodes' in sp['for']
                and v2._scope_matches(sp['for'], vname, n, f)
                and isinstance(sp.get('size'), dict)
                and (sp['size'].get('device_bytes') or 0) > 0
                for sp in scoped_patches
            )
            if has_mn_size:
                targets.append((n, f))

    return targets or [(1, None)]


def _target_args(backend, arch=None, nodes=1, fabric=None):
    args = ['recipe', '--json', '--vram-gib', '2048', '--host-gib', '2048']
    if backend:
        args += ['--backend', backend]
    if arch:
        args += ['--arch', arch]
    if nodes and nodes > 1:
        args += ['--gpus', str(nodes)]
    if fabric:
        args += ['--fabric', fabric]
    return args


def _variant_targets(variant, leaves):
    """Enumerate representative (backend, arch, nodes, fabric) targets for one active variant."""
    req = variant.get('requires') if isinstance(variant.get('requires'), dict) else {}
    req_arch = req.get('arch')
    targets = []
    seen = set()

    for backend, arch_globs, chain_nodes in leaves:
        if not v2._variant_matches_node(variant, backend, arch_globs):
            continue
        arch = _pick_concrete_arch(arch_globs, req_arch)
        for nodes, fabric in _node_fabric_targets(variant, chain_nodes):
            key = (backend, arch, nodes, fabric)
            if key not in seen:
                seen.add(key)
                targets.append(key)

    if not targets:
        backend = req.get('backend') or DEFAULT_BACKEND
        arch = _pick_concrete_arch((), req_arch)
        targets.append((backend, arch, 1, None))

    return targets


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
    odoc = None
    of = d / 'overlays.json'
    if of.is_file():
        try:
            odoc = json.loads(of.read_text())
        except (OSError, ValueError) as e:
            return [f'overlays.json does not parse: {e}']

    leaves = _leaf_overlay_paths(odoc)
    if leaves:
        first_backend, first_globs, _ = leaves[0]
        base_args = _target_args(first_backend, _pick_concrete_arch(first_globs, None))
    else:
        base_args = _target_args(DEFAULT_BACKEND)

    invocations = [
        ('base', [str(binary), '--recipe', str(d), *base_args], None),
        ('file', [str(binary), '--recipe', str(mf), *base_args], None),
    ]
    for var in doc.get('variants') or []:
        if not isinstance(var, dict) or var.get('status') == 'retired':
            continue
        vname = var.get('name')
        if not isinstance(vname, str):
            continue
        for backend, arch, nodes, fabric in _variant_targets(var, leaves):
            cmd = [str(binary), '--recipe', str(d), '--variant', vname,
                   *_target_args(backend, arch, nodes, fabric)]
            desc = backend + (f'/{arch}' if arch else '')
            if nodes > 1:
                desc += f'/{nodes}x'
            if fabric:
                desc += f'/{fabric}'
            invocations.append((f'variant:{vname}@{desc}', cmd, vname))

    errors = []
    for label, cmd, require_variant in invocations:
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
        if require_variant is not None:
            chosen = parsed.get('chosen')
            resolved_ok = (
                isinstance(chosen, dict)
                and chosen.get('variant') == require_variant
                and parsed.get('weights') is not None
            )
            if not resolved_ok:
                notes = parsed.get('notes') if isinstance(parsed.get('notes'), list) else []
                gated_upgrade = any(
                    isinstance(n, dict)
                    and n.get('kind') == 'upgrade_tesserax'
                    and n.get('variant') == require_variant
                    for n in notes
                )
                if not gated_upgrade:
                    got_var = chosen.get('variant') if isinstance(chosen, dict) else None
                    errors.append(
                        f'tesserax ({label}) did not resolve variant {require_variant!r} '
                        f'(chosen={got_var!r}, notes={notes})'
                    )
    return errors


def main():
    ap = argparse.ArgumentParser(description='Validate v2 model directories with tesserax')
    ap.add_argument('--bin', required=True, help='path to tesserax binary')
    ap.add_argument('dirs', nargs='*', help='v2 model folders to check (default: all v2 models)')
    args = ap.parse_args()

    binary = Path(args.bin)
    if not binary.is_file():
        raise SystemExit(f'check_tesserax: binary not found: {binary}')

    dirs = args.dirs or v2.model_dirs(ROOT)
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
