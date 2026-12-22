#!/usr/bin/env python3
"""Verify every pinned Hugging Face repo/SHA, weight file, EXLR8 manifest, and gated flag in v2 models anonymously.

  python3 tools/check_hf_pins.py [--workers 4] [DIR ...]

Without DIRs, checks every v2 model folder (<model>/model.json + optional <model>/overlays.json).
Never sends Authorization / HF_TOKEN so private weights fail immediately (HTTP 401/403 or API private flag),
and force-pushed or missing SHAs fail immediately (HTTP 404). Verifies `bool(hf.gated) == bool(model.gated)` so
ungated models never point at gated HF repos and gated models declare `model.gated: true`. Warns when a chat model's
weights repo has no generation_config.json and the recipe sets no sampling defaults (tesserax then samples greedily).
Retries transient 429/5xx/network errors. Peer-to-peer-only weights (`weights.magnet` without `weights.hf`) have their magnet URI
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
COMPANION_MANIFEST_KEY = {
    'asr': 'asr_manifest',
    'tts': 'tts_manifest',
    'diarizer': 'diarizer_manifest',
}


def _companion_manifest(extra_key, serve):
    """Return the effective companion manifest name for `weights.extra.<extra_key>`, or None."""
    if not isinstance(serve, dict):
        return None
    mkey = COMPANION_MANIFEST_KEY.get(extra_key.replace('-', '_'))
    if not mkey:
        return None
    for sk, val in serve.items():
        if sk.replace('-', '_') == mkey:
            return val if isinstance(val, str) else None
    return None


def _iter_raw_weights_patches(mdoc, odoc):
    """Yield (doc_name, where, weights_dict) for every raw weights table in model.json and overlays.json."""
    base = mdoc.get('base')
    if isinstance(base, dict) and isinstance(base.get('weights'), dict):
        yield 'model.json', 'base', base['weights']
    for v in mdoc.get('variants') or []:
        if not isinstance(v, dict) or v.get('status') == 'retired':
            continue
        if isinstance(v.get('weights'), dict):
            yield 'model.json', f'variants.{v.get("name", "?")}', v['weights']
    for c in mdoc.get('components') or []:
        if not isinstance(c, dict):
            continue
        cname = c.get('name', '?')
        for r in c.get('ladder') or []:
            if isinstance(r, dict) and isinstance(r.get('weights'), dict):
                yield 'model.json', f'components.{cname}.ladder.{r.get("name", "?")}', r['weights']
    if isinstance(odoc, dict):
        for _, _, chain, _ in v2.iter_overlay_paths(odoc):
            path, node = chain[-1]
            if isinstance(node.get('weights'), dict):
                yield 'overlays.json', path, node['weights']
            for idx, sp in enumerate(node.get('scoped') or []):
                if isinstance(sp, dict) and isinstance(sp.get('weights'), dict):
                    yield 'overlays.json', f'{path}.scoped[{idx}]', sp['weights']


def collect_checks(rel, root=None):
    """Extract (file_name, where, repo, sha, manifest, weight_file, is_extra, model_gated, no_sampling) checks from one v2 model."""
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

    odoc = None
    errors = []
    seen_errors = set()

    def add_error(doc_name, msg):
        item = (f'{rel}/{doc_name}', msg)
        if item not in seen_errors:
            seen_errors.add(item)
            errors.append(item)

    of = d / 'overlays.json'
    if of.is_file():
        try:
            odoc = json.loads(of.read_text())
        except (OSError, ValueError) as e:
            add_error('overlays.json', f'overlays.json does not parse: {e}')
            odoc = None

    meta = mdoc['model'] if isinstance(mdoc.get('model'), dict) else {}
    model_gated = bool(meta.get('gated'))
    generates = meta.get('workload') in ('llm', 'live')
    checks = []
    seen_checks = set()
    covered_refs = set()

    def add_ref(doc_name, where, ref, manifest=None, weight_file=None, is_extra=False, no_sampling=False):
        if not isinstance(ref, str) or not HF_PIN.match(ref):
            add_error(doc_name, f'`{where}` ({ref!r}) is not pinned as `<owner>/<repo>@<40 hex commit>`')
            return
        repo, sha = ref.split('@', 1)
        covered_refs.add((repo, sha))
        dedup = (repo, sha, manifest, weight_file, is_extra, model_gated, no_sampling)
        if dedup in seen_checks:
            return
        seen_checks.add(dedup)
        checks.append((doc_name, where, *dedup))

    def check_p2p_fields(doc_name, weights, prefix):
        if not isinstance(weights, dict):
            return
        if 'magnet' in weights and weights['magnet'] is not None:
            mag = weights['magnet']
            if not isinstance(mag, str) or not v2.MAGNET_URI.match(mag):
                add_error(doc_name, f'`{prefix}magnet` ({mag!r}) is not a valid peer-to-peer magnet URI')
        if 'revision' in weights and weights['revision'] is not None:
            rev = weights['revision']
            if not isinstance(rev, str) or not REVISION_PIN.match(rev) or '..' in rev:
                add_error(doc_name, f'`{prefix}revision` ({rev!r}) is not a valid revision pin')
        if 'extra_magnets' in weights and weights['extra_magnets'] is not None:
            em = weights['extra_magnets']
            if not isinstance(em, dict):
                add_error(doc_name, f'`{prefix}extra_magnets` must be an object')
            else:
                for k, mag in sorted(em.items()):
                    if not EXTRA_KEY.match(k):
                        add_error(doc_name, f'`{prefix}extra_magnets.{k}` has invalid key name {k!r}')
                    if not isinstance(mag, str) or not v2.MAGNET_URI.match(mag):
                        add_error(doc_name, f'`{prefix}extra_magnets.{k}` ({mag!r}) is not a valid magnet URI')

    def check_effective_state(doc_name, where, state):
        weights = state.get('weights') if isinstance(state.get('weights'), dict) else {}
        serve = state.get('serve') if isinstance(state.get('serve'), dict) else {}
        manifest = serve.get('manifest') if isinstance(serve.get('manifest'), str) else None
        weight_file = weights.get('file') if isinstance(weights.get('file'), str) else None
        if 'hf' in weights:
            no_sampling = (
                generates
                and 'generation_config.json' not in (state.get('config') or {})
                and serve.get('sampling_defaults') != 'greedy'
            )
            add_ref(
                doc_name, f'{where}.weights.hf', weights['hf'], manifest=manifest, weight_file=weight_file,
                no_sampling=no_sampling,
            )
        extra = weights.get('extra')
        if isinstance(extra, dict):
            for k, ref in sorted(extra.items()):
                add_ref(
                    doc_name,
                    f'{where}.weights.extra.{k}',
                    ref,
                    manifest=_companion_manifest(k, serve),
                    is_extra=True,
                )

    # 1. Effective merged (weights, serve) in exact resolver order: base -> variant -> applicable component rungs
    for _, label, state in v2.iter_model_states(mdoc):
        check_effective_state('model.json', label, state)

    # 2. Effective merged (weights, serve) with overlay paths + matching scoped patches
    if isinstance(odoc, dict):
        for label, state in v2.iter_overlay_states(mdoc, odoc):
            check_effective_state('overlays.json', label, state)

    # 3. Validate P2P fields and catch any raw HF pin overridden or unreachable in effective states
    for doc_name, where, weights in _iter_raw_weights_patches(mdoc, odoc):
        check_p2p_fields(doc_name, weights, f'{where}.weights.')
        if 'hf' in weights and weights['hf'] is not None:
            ref = weights['hf']
            if not isinstance(ref, str) or not HF_PIN.match(ref):
                add_ref(doc_name, f'{where}.weights.hf', ref)
            else:
                repo, sha = ref.split('@', 1)
                if (repo, sha) not in covered_refs:
                    add_ref(doc_name, f'{where}.weights.hf', ref)
        extra = weights.get('extra')
        if isinstance(extra, dict):
            for k, ref in sorted(extra.items()):
                if ref is None:
                    continue
                if not isinstance(ref, str) or not HF_PIN.match(ref):
                    add_ref(doc_name, f'{where}.weights.extra.{k}', ref, is_extra=True)
                else:
                    repo, sha = ref.split('@', 1)
                    if (repo, sha) not in covered_refs:
                        add_ref(doc_name, f'{where}.weights.extra.{k}', ref, is_extra=True)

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


def check_dirs(dirs, root=None, workers=4, fetcher=None, warnings=None):
    """Check all given v2 model directories; return ([(file_rel, error_message)], n_unique_refs).

    Appends (file_rel, message) to `warnings` when given.
    """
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

    warned = set()
    for rel, doc_name, where, repo, sha, manifest, weight_file, is_extra, model_gated, no_sampling in all_checks:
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
            if (
                warnings is not None and no_sampling and 'generation_config.json' not in siblings
                and (rel, repo, sha) not in warned
            ):
                warned.add((rel, repo, sha))
                warnings.append((
                    f'{rel}/{doc_name}',
                    f'`{where}` ({repo}@{sha}): repository has no generation_config.json and the recipe sets no '
                    'config."generation_config.json", so tesserax samples greedily',
                ))

    return errors, len(unique_refs)


def main():
    ap = argparse.ArgumentParser(description='Verify pinned Hugging Face repos, manifests, and gated flags anonymously')
    ap.add_argument('--workers', type=int, default=4, help='max concurrent HF API requests (default: 4)')
    ap.add_argument('dirs', nargs='*', help='v2 model folders to check (default: all v2 models)')
    args = ap.parse_args()

    dirs = args.dirs or v2.model_dirs(ROOT)
    warnings = []
    errors, n_refs = check_dirs(dirs, root=ROOT, workers=args.workers, warnings=warnings)
    for file_rel, msg in warnings:
        print(f'::warning file={file_rel}::{msg}')
    for file_rel, err in errors:
        print(f'::error file={file_rel}::{err}')
    print(f'check_hf_pins: {len(dirs)} model(s), {n_refs} unique HF pin(s), {len(errors)} error(s)')
    if errors:
        sys.exit(1)


if __name__ == '__main__':
    main()
