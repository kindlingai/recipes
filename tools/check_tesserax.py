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
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BACKEND = 'cuda'
SEMVER_RE = re.compile(r'(\d+\.\d+\.\d+)')


def _probe_bin_version(binary, env=None):
    """Parse X.Y.Z from `tesserax --version`, or None if unavailable."""
    try:
        proc = subprocess.run([str(binary), '--version'], capture_output=True, text=True, env=env, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    m = SEMVER_RE.search(proc.stdout or proc.stderr or '')
    return v2.parse_semver(m.group(1)) if m else None


def _active_chain_for_version(chain_nodes, bin_version):
    """Truncate chain_nodes before the first overlay node whose min_tesserax exceeds bin_version."""
    if bin_version is None:
        return chain_nodes
    active = []
    for node in chain_nodes:
        gate = v2._parse_gate_ver(node.get('min_tesserax')) if isinstance(node, dict) else None
        if gate is not None and bin_version < gate:
            break
        active.append(node)
    return active


def _clean_env(empty_home):
    env = {k: v for k, v in os.environ.items() if k not in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN')}
    env['HOME'] = str(empty_home)
    env['TESSERA_RECIPES'] = str(Path(empty_home) / '.cache' / 'tessera')
    env['TESSERA_BACKEND'] = 'cpu'
    return env


def _pick_concrete_arch(arch_globs, req_arch, forbidden=()):
    """Pick a concrete non-empty device_arch matching req_arch (if any) and every glob in arch_globs without sibling shadowing."""
    patterns = [g for g in arch_globs if isinstance(g, str)]
    if isinstance(req_arch, str) and req_arch:
        patterns.append(req_arch)
    if not patterns:
        return None
    return v2.glob_intersection_witness(patterns, forbidden=forbidden, allow_empty=False)


def _overlay_paths(odoc):
    """Return sorted list of (backend, arch_globs, chain_nodes, forbidden) for every overlay node."""
    paths = [
        (backend, arch_globs, [pn for _, pn in chain], forbidden)
        for backend, arch_globs, chain, forbidden in v2.iter_overlay_paths(odoc)
    ]
    paths.sort(key=lambda item: (item[0], item[1]))
    return paths


def _node_fabric_targets(variant, chain_nodes):
    """Return applicable (nodes, fabric) pairs for variant along chain_nodes."""
    return v2.node_fabric_targets(variant, chain_nodes) or [(1, None)]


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


def _variant_targets(variant, paths, bin_version=None, base_gate=None):
    """Enumerate representative (backend, arch, nodes, fabric) targets across reachable terminal overlay nodes."""
    req = variant.get('requires') if isinstance(variant.get('requires'), dict) else {}
    req_arch = req.get('arch')
    var_gate = variant.get('min_tesserax') if isinstance(variant, dict) else None
    targets = []
    seen = set()

    for backend, arch_globs, chain_nodes, forbidden in paths:
        active_chain = _active_chain_for_version(chain_nodes, bin_version)
        if len(active_chain) < len(chain_nodes):
            continue
        if not v2._variant_matches_node(variant, backend, arch_globs, forbidden):
            continue
        last_node = chain_nodes[-1]
        inherited_gate = v2._max_gate_ver(
            base_gate, var_gate, *(n.get('min_tesserax') for n in chain_nodes if isinstance(n, dict)),
        )
        if not v2._node_is_reachable_terminal(last_node, arch_globs, req_arch, forbidden, inherited_gate):
            continue
        children = last_node.get('overlays') if isinstance(last_node.get('overlays'), dict) else {}
        active_children = tuple(
            k for k, c in children.items()
            if isinstance(c, dict)
            and (
                bin_version is None
                or v2._parse_gate_ver(c.get('min_tesserax')) is None
                or bin_version >= v2._parse_gate_ver(c.get('min_tesserax'))
            )
        )
        if arch_globs or req_arch:
            arch = _pick_concrete_arch(arch_globs, req_arch, tuple(forbidden) + active_children)
            if arch is None:
                continue
        else:
            arch = None
        for nodes, fabric in _node_fabric_targets(variant, active_chain):
            key = (backend, arch, nodes, fabric)
            if key not in seen:
                seen.add(key)
                targets.append(key)

    if not targets:
        backend = req.get('backend') or DEFAULT_BACKEND
        arch = _pick_concrete_arch((), req_arch)
        targets.append((backend, arch, 1, None))

    return targets


def check_dir(binary, rel, root=None, env=None, bin_version=None):
    """Return list of error strings for one v2 model folder; empty means pass."""
    if bin_version is None:
        bin_version = _probe_bin_version(binary, env=env)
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

    paths = _overlay_paths(odoc)
    base_gate = (doc.get('base') or {}).get('min_tesserax') if isinstance(doc.get('base'), dict) else None
    if paths:
        first_backend, first_globs, _, first_forb = paths[0]
        base_args = _target_args(first_backend, _pick_concrete_arch(first_globs, None, first_forb))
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
        for backend, arch, nodes, fabric in _variant_targets(var, paths, bin_version=bin_version, base_gate=base_gate):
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
                # Engines up to 0.8.19 do not offer a variant without a measured size.
                not_offered = any(
                    isinstance(n, dict)
                    and n.get('kind') in ('upgrade_tesserax', 'missing_size')
                    and n.get('variant') == require_variant
                    for n in notes
                )
                if not not_offered:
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
        bin_version = _probe_bin_version(binary, env=env)
        for rel in dirs:
            if not (ROOT / rel / 'model.json').is_file():
                continue
            checked += 1
            errs = check_dir(binary, rel, root=ROOT, env=env, bin_version=bin_version)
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
