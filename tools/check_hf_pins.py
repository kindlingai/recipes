#!/usr/bin/env python3
"""Verify every pinned Hugging Face repo/SHA, weight file, EXLR8 manifest, and gated flag in v2 models anonymously.

  python3 tools/check_hf_pins.py [--workers 4] [DIR ...]

Without DIRs, checks every v2 model folder (<model>/model.json + optional <model>/overlays.json).
Never sends Authorization / HF_TOKEN so private weights fail immediately (HTTP 401/403 or API private flag),
and force-pushed or missing SHAs fail immediately (HTTP 404). Verifies `bool(hf.gated) == bool(model.gated)` so
ungated models never point at gated HF repos and gated models declare `model.gated: true`. Retries transient
429/5xx/network errors. Peer-to-peer-only weights (`weights.magnet` without `weights.hf`) have their magnet URI
syntax validated and skip Hugging Face API checks.
"""
import argparse
import concurrent.futures
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
HF_API = 'https://huggingface.co/api/models/{repo}/revision/{sha}'
HF_PIN = re.compile(r'^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+@[0-9a-f]{40}\Z')
REVISION_PIN = re.compile(r'^[A-Za-z0-9._-][A-Za-z0-9._/-]*\Z')
EXTRA_KEY = re.compile(r'^[a-z][a-z0-9_]*\Z')
WEIGHT_EXTS = ('.safetensors', '.bin', '.pt', '.pth', '.ckpt', '.pack')
TRANSIENT_HTTP = frozenset({408, 429, 500, 502, 503, 504})


def _v2_model_dirs(root=None):
    base = Path(root) if root is not None else ROOT
    out = []
    for mf in sorted(base.glob('*/model.json')):
        slug = mf.parent.name
        if slug in v2.NOT_MODELS or slug.startswith('.'):
            continue
        out.append(slug)
    return out


def _names(spec):
    if spec is None:
        return []
    return list(spec) if isinstance(spec, list) else [spec]


def _patch_str(table, key, inherited):
    if not isinstance(table, dict) or key not in table:
        return inherited
    val = table[key]
    return val if isinstance(val, str) else None


def collect_checks(rel, root=None):
    """Extract (file_name, where, repo, sha, manifest, weight_file, is_extra, model_gated) checks from one v2 model."""
    base = Path(root) if root is not None else ROOT
    d = base / rel
    mf = d / 'model.json'
    if not mf.is_file():
        return [], [(f'{rel}/model.json', 'model.json not found')]
    try:
        mdoc = json.loads(mf.read_text())
    except (OSError, ValueError) as e:
        return [], [(f'{rel}/model.json', f'model.json does not parse: {e}')]
    if not isinstance(mdoc, dict):
        return [], [(f'{rel}/model.json', 'model.json must be a JSON object')]

    model_gated = bool((mdoc.get('model') or {}).get('gated')) if isinstance(mdoc.get('model'), dict) else False
    checks = []
    seen_checks = set()
    errors = []

    def add_ref(doc_name, where, ref, manifest=None, weight_file=None, is_extra=False):
        if not isinstance(ref, str) or not HF_PIN.match(ref):
            errors.append((f'{rel}/{doc_name}', f'`{where}` ({ref!r}) is not pinned as `<owner>/<repo>@<40 hex commit>`'))
            return
        repo, sha = ref.split('@', 1)
        dedup = (repo, sha, manifest, weight_file, is_extra, model_gated)
        if dedup in seen_checks:
            return
        seen_checks.add(dedup)
        checks.append((doc_name, where, repo, sha, manifest, weight_file, is_extra, model_gated))

    def check_p2p_fields(doc_name, weights, prefix):
        if not isinstance(weights, dict):
            return
        if 'magnet' in weights and weights['magnet'] is not None:
            mag = weights['magnet']
            if not isinstance(mag, str) or not v2.MAGNET_URI.match(mag):
                errors.append((f'{rel}/{doc_name}', f'`{prefix}magnet` ({mag!r}) is not a valid peer-to-peer magnet URI'))
        if 'revision' in weights and weights['revision'] is not None:
            rev = weights['revision']
            if not isinstance(rev, str) or not REVISION_PIN.match(rev) or '..' in rev:
                errors.append((f'{rel}/{doc_name}', f'`{prefix}revision` ({rev!r}) is not a valid revision pin'))
        if 'extra_magnets' in weights and weights['extra_magnets'] is not None:
            em = weights['extra_magnets']
            if not isinstance(em, dict):
                errors.append((f'{rel}/{doc_name}', f'`{prefix}extra_magnets` must be an object'))
            else:
                for k, mag in sorted(em.items()):
                    if not EXTRA_KEY.match(k):
                        errors.append((f'{rel}/{doc_name}', f'`{prefix}extra_magnets.{k}` has invalid key name {k!r}'))
                    if not isinstance(mag, str) or not v2.MAGNET_URI.match(mag):
                        errors.append((f'{rel}/{doc_name}', f'`{prefix}extra_magnets.{k}` ({mag!r}) is not a valid magnet URI'))

    def check_extra(doc_name, weights, prefix):
        if not isinstance(weights, dict):
            return
        extra = weights.get('extra')
        if isinstance(extra, dict):
            for k, ref in sorted(extra.items()):
                if ref is not None:
                    add_ref(doc_name, f'{prefix}extra.{k}', ref, is_extra=True)

    base_tbl = mdoc.get('base') if isinstance(mdoc.get('base'), dict) else {}
    base_weights = base_tbl.get('weights') if isinstance(base_tbl.get('weights'), dict) else {}
    base_serve = base_tbl.get('serve') if isinstance(base_tbl.get('serve'), dict) else {}
    base_hf = base_weights.get('hf') if isinstance(base_weights.get('hf'), str) else None
    base_manifest = base_serve.get('manifest') if isinstance(base_serve.get('manifest'), str) else None
    base_file = base_weights.get('file') if isinstance(base_weights.get('file'), str) else None

    if 'hf' in base_weights and base_weights['hf'] is not None and not isinstance(base_weights['hf'], str):
        add_ref('model.json', 'base.weights.hf', base_weights['hf'])
    check_extra('model.json', base_weights, 'base.weights.')
    check_p2p_fields('model.json', base_weights, 'base.weights.')

    raw_variants = mdoc.get('variants') if isinstance(mdoc.get('variants'), list) else []
    active_variants = [v for v in raw_variants if isinstance(v, dict) and v.get('status') != 'retired']
    components = [c for c in (mdoc.get('components') or []) if isinstance(c, dict)]

    # Track per-variant effective (hf, manifest, file) for overlays.json resolution
    variant_eff = {}

    if not active_variants and base_hf:
        add_ref('model.json', 'base.weights.hf', base_hf, manifest=base_manifest, weight_file=base_file)

    for v in active_variants:
        vname = str(v.get('name', '?'))
        vw = v.get('weights') if isinstance(v.get('weights'), dict) else {}
        vs = v.get('serve') if isinstance(v.get('serve'), dict) else {}
        v_hf = _patch_str(vw, 'hf', base_hf)
        v_manifest = _patch_str(vs, 'manifest', base_manifest)
        v_file = _patch_str(vw, 'file', base_file)
        variant_eff[vname] = (v_hf, v_manifest, v_file)

        if 'hf' in vw and vw['hf'] is not None:
            add_ref('model.json', f'variants.{vname}.weights.hf', vw['hf'], manifest=v_manifest, weight_file=v_file)
        elif v_hf is not None:
            add_ref('model.json', f'variants.{vname}.weights.hf', v_hf, manifest=v_manifest, weight_file=v_file)
        check_extra('model.json', vw, f'variants.{vname}.weights.')
        check_p2p_fields('model.json', vw, f'variants.{vname}.weights.')

        for c in components:
            cname = str(c.get('name', '?'))
            for_v = (c.get('for') or {}).get('variant') if isinstance(c.get('for'), dict) else None
            if for_v is not None and vname not in _names(for_v):
                continue
            for r in c.get('ladder') or []:
                if not isinstance(r, dict):
                    continue
                rname = str(r.get('name', '?'))
                rw = r.get('weights') if isinstance(r.get('weights'), dict) else {}
                rs = r.get('serve') if isinstance(r.get('serve'), dict) else {}
                r_manifest = _patch_str(rs, 'manifest', v_manifest)
                r_file = _patch_str(rw, 'file', v_file)
                if 'hf' in rw and rw['hf'] is not None:
                    add_ref(
                        'model.json',
                        f'components.{cname}.ladder.{rname}.weights.hf',
                        rw['hf'],
                        manifest=r_manifest,
                        weight_file=r_file,
                    )
                check_extra('model.json', rw, f'components.{cname}.ladder.{rname}.weights.')
                check_p2p_fields('model.json', rw, f'components.{cname}.ladder.{rname}.weights.')

    # Also check any component rungs not matched by active variants (e.g. standalone extra pins)
    for c in components:
        cname = str(c.get('name', '?'))
        for r in c.get('ladder') or []:
            if not isinstance(r, dict):
                continue
            rname = str(r.get('name', '?'))
            rw = r.get('weights') if isinstance(r.get('weights'), dict) else {}
            rs = r.get('serve') if isinstance(r.get('serve'), dict) else {}
            if 'hf' in rw and rw['hf'] is not None and not active_variants:
                add_ref(
                    'model.json',
                    f'components.{cname}.ladder.{rname}.weights.hf',
                    rw['hf'],
                    manifest=_patch_str(rs, 'manifest', base_manifest),
                    weight_file=_patch_str(rw, 'file', base_file),
                )
            check_extra('model.json', rw, f'components.{cname}.ladder.{rname}.weights.')
            check_p2p_fields('model.json', rw, f'components.{cname}.ladder.{rname}.weights.')

    # Walk overlays.json if present
    of = d / 'overlays.json'
    if of.is_file():
        try:
            odoc = json.loads(of.read_text())
        except (OSError, ValueError) as e:
            errors.append((f'{rel}/overlays.json', f'overlays.json does not parse: {e}'))
            odoc = None
        if isinstance(odoc, dict):
            def walk_overlay(node, path, inh_hf, inh_manifest, inh_file):
                if not isinstance(node, dict):
                    return
                nw = node.get('weights') if isinstance(node.get('weights'), dict) else {}
                ns = node.get('serve') if isinstance(node.get('serve'), dict) else {}
                check_extra('overlays.json', nw, f'{path}.weights.')
                check_p2p_fields('overlays.json', nw, f'{path}.weights.')

                cur_hf = _patch_str(nw, 'hf', inh_hf)
                cur_manifest = _patch_str(ns, 'manifest', inh_manifest)
                cur_file = _patch_str(nw, 'file', inh_file)

                node_changed = ('hf' in nw) or ('file' in nw) or ('manifest' in ns)
                if node_changed:
                    targets = list(variant_eff.items()) if variant_eff else [(None, (base_hf, base_manifest, base_file))]
                    for _vn, (v_hf, v_manifest, v_file) in targets:
                        eff_hf = cur_hf if cur_hf is not None else v_hf
                        eff_manifest = cur_manifest if cur_manifest is not None else v_manifest
                        eff_file = cur_file if cur_file is not None else v_file
                        if 'hf' in nw and nw['hf'] is not None:
                            add_ref('overlays.json', f'{path}.weights.hf', nw['hf'], manifest=eff_manifest, weight_file=eff_file)
                        elif eff_hf is not None:
                            add_ref('overlays.json', f'{path}.weights.hf', eff_hf, manifest=eff_manifest, weight_file=eff_file)

                for idx, sp in enumerate(node.get('scoped') or []):
                    if not isinstance(sp, dict):
                        continue
                    sp_path = f'{path}.scoped[{idx}]'
                    sw = sp.get('weights') if isinstance(sp.get('weights'), dict) else {}
                    ss = sp.get('serve') if isinstance(sp.get('serve'), dict) else {}
                    check_extra('overlays.json', sw, f'{sp_path}.weights.')
                    check_p2p_fields('overlays.json', sw, f'{sp_path}.weights.')

                    sp_changed = ('hf' in sw) or ('file' in sw) or ('manifest' in ss)
                    if sp_changed:
                        scope_vs = _names((sp.get('for') or {}).get('variant')) if isinstance(sp.get('for'), dict) else []
                        if scope_vs:
                            targets = [(vn, variant_eff.get(vn, (base_hf, base_manifest, base_file))) for vn in scope_vs]
                        elif variant_eff:
                            targets = list(variant_eff.items())
                        else:
                            targets = [(None, (base_hf, base_manifest, base_file))]
                        for _vn, (v_hf, v_manifest, v_file) in targets:
                            eff_hf = _patch_str(sw, 'hf', cur_hf if cur_hf is not None else v_hf)
                            eff_manifest = _patch_str(ss, 'manifest', cur_manifest if cur_manifest is not None else v_manifest)
                            eff_file = _patch_str(sw, 'file', cur_file if cur_file is not None else v_file)
                            if 'hf' in sw and sw['hf'] is not None:
                                add_ref('overlays.json', f'{sp_path}.weights.hf', sw['hf'], manifest=eff_manifest, weight_file=eff_file)
                            elif eff_hf is not None:
                                add_ref('overlays.json', f'{sp_path}.weights.hf', eff_hf, manifest=eff_manifest, weight_file=eff_file)

                for k, child in (node.get('overlays') or {}).items():
                    walk_overlay(child, f'{path}.overlays.{k}', cur_hf, cur_manifest, cur_file)

            for backend, node in (odoc.get('overlays') or {}).items():
                walk_overlay(node, f'overlays.{backend}', None, None, None)

    return checks, errors


def fetch_repo(repo, sha, retries=4, timeout=20, opener=None, sleep=time.sleep):
    """Fetch (siblings, gated) for (repo, sha) anonymously. Raises RuntimeError on failure."""
    url = HF_API.format(repo=repo, sha=sha)
    open_url = opener or urllib.request.urlopen
    last_err = None
    for attempt in range(max(1, retries)):
        req = urllib.request.Request(url, headers={'User-Agent': 'kindling-recipes-ci'})
        try:
            with open_url(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode('utf-8'))
            if not isinstance(data, dict):
                raise RuntimeError(f'{repo}@{sha}: unexpected HF API response')
            if data.get('private'):
                raise RuntimeError(f'{repo}@{sha}: private repository (anonymous pull denied)')
            siblings = {s['rfilename'] for s in data.get('siblings', []) if isinstance(s, dict) and 'rfilename' in s}
            return siblings, data.get('gated', False)
        except urllib.error.HTTPError as e:
            code = e.code
            e.close()
            if code in (401, 403):
                raise RuntimeError(f'{repo}@{sha}: anonymous pull denied (HTTP {code}; private or gated)') from e
            if code == 404:
                raise RuntimeError(f'{repo}@{sha}: not found (HTTP 404; missing repo or unreachable commit)') from e
            last_err = f'{repo}@{sha}: HTTP {code}'
            if code not in TRANSIENT_HTTP or attempt + 1 == retries:
                raise RuntimeError(last_err) from e
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
            last_err = f'{repo}@{sha}: {e}'
            if attempt + 1 == retries:
                raise RuntimeError(last_err) from e
        sleep(min(2.0 ** attempt, 10.0))
    raise RuntimeError(last_err or f'{repo}@{sha}: failed')


def verify_siblings(where, repo, sha, siblings, hf_gated=False, model_gated=False,
                    manifest=None, file_name=None, is_extra=False):
    """Validate weight presence, gated agreement, manifest resolution, and optional weights.file."""
    errors = []
    if not is_extra:
        if bool(hf_gated) != bool(model_gated):
            if bool(hf_gated):
                errors.append(
                    f'`{where}` ({repo}@{sha}): repository is gated on Hugging Face '
                    f'(gated={hf_gated!r}), but model.gated is false'
                )
            else:
                errors.append(
                    f'`{where}` ({repo}@{sha}): repository is not gated on Hugging Face, '
                    'but model.gated is true'
                )
    elif bool(hf_gated) and not bool(model_gated):
        errors.append(
            f'`{where}` ({repo}@{sha}): extra repository is gated on Hugging Face '
            f'(gated={hf_gated!r}), but model.gated is false'
        )
    if not any(name.endswith(WEIGHT_EXTS) for name in siblings):
        errors.append(f'`{where}` ({repo}@{sha}): repository has no recognized weight files')
    if manifest:
        m_json = f'manifests/exlr8-manifest-{manifest}.json'
        m_safe = f'manifests/exlr8-manifest-{manifest}.safetensors'
        has_json = m_json in siblings
        has_safe = m_safe in siblings
        if has_json and has_safe:
            errors.append(f'`{where}` ({repo}@{sha}): ambiguous manifest `{manifest}` (both .json and .safetensors exist)')
        elif not has_json and not has_safe:
            errors.append(f'`{where}` ({repo}@{sha}): manifest `{manifest}` not found ({m_json} or {m_safe})')
    if file_name and file_name not in siblings:
        errors.append(f'`{where}` ({repo}@{sha}): weights.file `{file_name}` not found in repository')
    return errors


def check_dirs(dirs, root=None, workers=4, fetcher=None):
    """Check all given v2 model directories; return ([(file_rel, error_message)], n_unique_refs)."""
    base = Path(root) if root is not None else ROOT
    fetch = fetcher or fetch_repo
    all_checks = []
    errors = []
    unique_refs = set()

    for rel in dirs:
        checks, parse_errs = collect_checks(rel, root=base)
        errors.extend(parse_errs)
        for item in checks:
            all_checks.append((rel, *item))
            unique_refs.add((item[2], item[3]))

    results = {}
    if unique_refs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = {pool.submit(fetch, repo, sha): (repo, sha) for repo, sha in sorted(unique_refs)}
            for fut in concurrent.futures.as_completed(futs):
                key = futs[fut]
                try:
                    results[key] = (fut.result(), None)
                except Exception as e:  # noqa: BLE001
                    results[key] = (None, str(e))

    for rel, doc_name, where, repo, sha, manifest, weight_file, is_extra, model_gated in all_checks:
        info, fetch_err = results[(repo, sha)]
        if fetch_err:
            errors.append((f'{rel}/{doc_name}', f'`{where}`: {fetch_err}'))
        else:
            siblings, hf_gated = info
            for err in verify_siblings(
                where, repo, sha, siblings, hf_gated=hf_gated, model_gated=model_gated,
                manifest=manifest, file_name=weight_file, is_extra=is_extra,
            ):
                errors.append((f'{rel}/{doc_name}', err))

    return errors, len(unique_refs)


def main():
    ap = argparse.ArgumentParser(description='Verify pinned Hugging Face repos, manifests, and gated flags anonymously')
    ap.add_argument('--workers', type=int, default=4, help='max concurrent HF API requests (default: 4)')
    ap.add_argument('dirs', nargs='*', help='v2 model folders to check (default: all v2 models)')
    args = ap.parse_args()

    dirs = args.dirs or _v2_model_dirs(ROOT)
    errors, n_refs = check_dirs(dirs, root=ROOT, workers=args.workers)
    for file_rel, err in errors:
        print(f'::error file={file_rel}::{err}')
    print(f'check_hf_pins: {len(dirs)} model(s), {n_refs} unique HF pin(s), {len(errors)} error(s)')
    if errors:
        sys.exit(1)


if __name__ == '__main__':
    main()
