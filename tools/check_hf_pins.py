#!/usr/bin/env python3
"""Verify every pinned Hugging Face repo/SHA, weight file, and EXLR8 manifest is reachable anonymously,
and validate peer-to-peer magnet URIs in recipe.toml.

  python3 tools/check_hf_pins.py [--workers 4] [DIR ...]

Without DIRs, checks every active (non-external, non-retired) recipe that has a recipe.toml.
Never sends Authorization / HF_TOKEN so private or gated weights fail immediately (HTTP 401/403 or API gated/private flags),
and force-pushed or missing SHAs fail immediately (HTTP 404). Retries transient 429/5xx/network errors.
Peer-to-peer-only recipes (using `weights.magnet` without `weights.hf`) have their magnet URI syntax validated and skip
Hugging Face API checks.
"""
import argparse
import concurrent.futures
import json
import sys
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

import managed

ROOT = Path(__file__).resolve().parent.parent
HF_API = 'https://huggingface.co/api/models/{repo}/revision/{sha}'
WEIGHT_EXTS = ('.safetensors', '.bin', '.pt', '.pth', '.ckpt', '.pack')
TRANSIENT_HTTP = {408, 429, 500, 502, 503, 504}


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


def _effective_manifest(base_serve, profile):
    unset = {k.replace('-', '_') for k in (profile.get('unset') or []) if isinstance(k, str)}
    p_serve = profile.get('serve') if isinstance(profile.get('serve'), dict) else {}
    if 'manifest' in p_serve:
        return p_serve['manifest'] if isinstance(p_serve['manifest'], str) else None
    if 'manifest' in unset:
        return None
    val = base_serve.get('manifest') if isinstance(base_serve, dict) else None
    return val if isinstance(val, str) else None


def collect_checks(rel, root=None):
    """Extract (where, repo, sha, manifest, file_name) checks from one recipe.toml."""
    base = Path(root) if root is not None else ROOT
    rt = base / rel / 'recipe.toml'
    if not rt.is_file():
        return [], []
    try:
        doc = tomllib.loads(rt.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        return [], [f'recipe.toml does not parse: {e}']

    checks = []
    errors = []

    def add_ref(where, ref, manifest=None, file_name=None):
        if not isinstance(ref, str) or not managed.HF_PIN.match(ref):
            errors.append(f'`{where}` ({ref!r}) is not pinned as `<owner>/<repo>@<40 hex commit>`')
            return
        repo, sha = ref.split('@', 1)
        checks.append((where, repo, sha, manifest, file_name))

    def check_magnet(where, ref):
        if not isinstance(ref, str) or not managed.MAGNET_URI.match(ref):
            errors.append(f'`{where}` ({ref!r}) is not a valid peer-to-peer magnet URI')

    def check_p2p_fields(weights, prefix):
        if 'magnet' in weights:
            check_magnet(f'{prefix}magnet', weights['magnet'])
        if 'revision' in weights:
            rev = weights['revision']
            if not isinstance(rev, str) or not managed.REVISION_PIN.match(rev):
                errors.append(f'`{prefix}revision` ({rev!r}) must be a non-empty revision pin matching `^[A-Za-z0-9._/-]+$`')
        if 'extra_magnets' in weights:
            extra_mags = weights['extra_magnets']
            if not isinstance(extra_mags, dict):
                errors.append(f'`{prefix}extra_magnets` must be a table mapping component names to peer-to-peer magnet URIs')
            else:
                for name, ref in sorted(extra_mags.items()):
                    if not managed.EXTRA_KEY.match(name):
                        errors.append(f'`{prefix}extra_magnets.{name}` has invalid key name {name!r}')
                    check_magnet(f'{prefix}extra_magnets.{name}', ref)

    base_weights = doc.get('weights') if isinstance(doc.get('weights'), dict) else {}
    base_serve = doc.get('serve') if isinstance(doc.get('serve'), dict) else {}
    base_manifest = base_serve.get('manifest') if isinstance(base_serve.get('manifest'), str) else None
    base_file = base_weights.get('file') if isinstance(base_weights.get('file'), str) else None

    if 'hf' in base_weights:
        add_ref('weights.hf', base_weights['hf'], manifest=base_manifest, file_name=base_file)
    if isinstance(base_weights.get('extra'), dict):
        for name, ref in sorted(base_weights['extra'].items()):
            add_ref(f'weights.extra.{name}', ref)
    check_p2p_fields(base_weights, 'weights.')

    profiles = doc.get('profile') if isinstance(doc.get('profile'), dict) else {}
    for pname, profile in sorted(profiles.items()):
        if not isinstance(profile, dict):
            continue
        p_weights = profile.get('weights') if isinstance(profile.get('weights'), dict) else {}
        p_manifest = _effective_manifest(base_serve, profile)
        p_file = p_weights.get('file') if isinstance(p_weights.get('file'), str) else base_file
        if 'hf' in p_weights:
            add_ref(f'profile.{pname}.weights.hf', p_weights['hf'], manifest=p_manifest, file_name=p_file)
        elif 'hf' in base_weights and (p_manifest != base_manifest or p_file != base_file):
            add_ref(f'profile.{pname}.weights.hf', base_weights['hf'], manifest=p_manifest, file_name=p_file)
        if isinstance(p_weights.get('extra'), dict):
            for name, ref in sorted(p_weights['extra'].items()):
                add_ref(f'profile.{pname}.weights.extra.{name}', ref)
        check_p2p_fields(p_weights, f'profile.{pname}.weights.')

    return checks, errors


def fetch_siblings(repo, sha, retries=4, timeout=20, opener=None, sleep=time.sleep):
    """Fetch sibling filenames for (repo, sha) anonymously. Raises RuntimeError on failure."""
    url = HF_API.format(repo=repo, sha=sha)
    open_url = opener or urllib.request.urlopen
    last_err = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={'User-Agent': 'kindling-recipes-ci'})
        try:
            with open_url(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode('utf-8'))
            if not isinstance(data, dict):
                raise RuntimeError(f'{repo}@{sha}: unexpected HF API response')
            if data.get('private'):
                raise RuntimeError(f'{repo}@{sha}: private repository (anonymous pull denied)')
            gated = data.get('gated')
            if gated:
                raise RuntimeError(f'{repo}@{sha}: gated repository (gated={gated!r}; anonymous pull denied)')
            return {s['rfilename'] for s in data.get('siblings', []) if isinstance(s, dict) and 'rfilename' in s}
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise RuntimeError(f'{repo}@{sha}: anonymous pull denied (HTTP {e.code}; private or gated)') from e
            if e.code == 404:
                raise RuntimeError(f'{repo}@{sha}: not found (HTTP 404; missing repo or unreachable commit)') from e
            last_err = f'{repo}@{sha}: HTTP {e.code}'
            if e.code not in TRANSIENT_HTTP or attempt + 1 == retries:
                raise RuntimeError(last_err) from e
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
            last_err = f'{repo}@{sha}: {e}'
            if attempt + 1 == retries:
                raise RuntimeError(last_err) from e
        sleep(min(2.0 ** attempt, 10.0))
    raise RuntimeError(last_err or f'{repo}@{sha}: failed')


def verify_siblings(where, repo, sha, siblings, manifest=None, file_name=None):
    """Validate weight presence, manifest resolution (matching tessera manifest.rs), and optional weights.file."""
    errors = []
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
    """Check all given recipe directories; return list of (rel, error_message) pairs."""
    base = Path(root) if root is not None else ROOT
    fetch = fetcher or fetch_siblings
    all_checks = []
    errors = []
    unique_refs = set()

    for rel in dirs:
        kf = base / rel / 'kindling.json'
        if kf.is_file():
            try:
                status = json.loads(kf.read_text()).get('status')
            except (OSError, json.JSONDecodeError):
                status = None
            if status in ('external', 'retired'):
                continue
        checks, parse_errs = collect_checks(rel, root=base)
        for err in parse_errs:
            errors.append((rel, err))
        for item in checks:
            all_checks.append((rel, *item))
            unique_refs.add((item[1], item[2]))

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

    for rel, where, repo, sha, manifest, file_name in all_checks:
        siblings, fetch_err = results[(repo, sha)]
        if fetch_err:
            errors.append((rel, f'`{where}`: {fetch_err}'))
        else:
            for err in verify_siblings(where, repo, sha, siblings, manifest=manifest, file_name=file_name):
                errors.append((rel, err))

    return errors, len(unique_refs)


def main():
    ap = argparse.ArgumentParser(description='Verify pinned Hugging Face repos and manifests anonymously')
    ap.add_argument('--workers', type=int, default=4, help='max concurrent HF API requests (default: 4)')
    ap.add_argument('dirs', nargs='*', help='recipe folders to check (default: all active Tessera recipes)')
    args = ap.parse_args()

    dirs = args.dirs or _active_tessera_dirs()
    errors, n_refs = check_dirs(dirs, root=ROOT, workers=args.workers)
    for rel, err in errors:
        print(f'::error file={rel}/recipe.toml::{err}')
    print(f'check_hf_pins: {len(dirs)} recipe(s), {n_refs} unique HF pin(s), {len(errors)} error(s)')
    if errors:
        sys.exit(1)


if __name__ == '__main__':
    main()
