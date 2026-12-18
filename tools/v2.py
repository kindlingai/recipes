#!/usr/bin/env python3
"""Validate schema v2 model.json and overlays.json files and assemble index.v2.json / overlays.v2.json.

Implements JSON Schema Draft 2020-12 validation against schema/model.v2.json plus all 10
cross-field rules documented in schema/model.v2.json's $comment.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = 'kindlingai/recipes'
SCHEMA_PATH = ROOT / 'schema' / 'model.v2.json'
INDEX_V2 = ROOT / 'index.v2.json'
OVERLAYS_V2 = ROOT / 'overlays.v2.json'
NOT_MODELS = {'tools', 'schema', 'cli', 'template'}
RESOLVER_SERVE_KEYS = ('max_model_len', 'kv_cache_tokens', 'slots', 'kv_dtype')
SEMVER_RE = re.compile(r'^(\d+)\.(\d+)\.(\d+)$')
MAGNET_URI = re.compile(
    r'^magnet:\?([^\s]*&)?xt=urn:(btmh:1220[0-9a-fA-F]{64}|btih:([0-9a-fA-F]{40}|[A-Za-z2-7]{32}))(&[^\s]*)?\Z'
)


def _has_weights_pin(weights):
    if not isinstance(weights, dict):
        return False
    if weights.get('hf'):
        return True
    mag = weights.get('magnet')
    return isinstance(mag, str) and bool(MAGNET_URI.match(mag))


def parse_semver(v):
    m = SEMVER_RE.match(str(v or ''))
    return tuple(int(g) for g in m.groups()) if m else None


def load_v2_validator(schema_path=None):
    from jsonschema import Draft202012Validator

    path = Path(schema_path) if schema_path else SCHEMA_PATH
    schema = json.loads(path.read_text())
    Draft202012Validator.check_schema(schema)
    schema_version = schema['$defs']['schema_version']['const']
    return Draft202012Validator(schema), schema_version


def globs_overlap(a, b):
    """True if some string can match both `*`-globs (case-insensitive) via DP over NFA product."""
    pa = a.lower()
    pb = b.lower()
    memo = {}

    def dfs(i, j):
        key = (i, j)
        if key in memo:
            return memo[key]
        memo[key] = False
        if i == len(pa) and j == len(pb):
            memo[key] = True
            return True
        if i < len(pa) and pa[i] == '*':
            if dfs(i + 1, j):
                memo[key] = True
                return True
            if j < len(pb) and pb[j] != '*' and dfs(i, j + 1):
                memo[key] = True
                return True
        if j < len(pb) and pb[j] == '*':
            if dfs(i, j + 1):
                memo[key] = True
                return True
            if i < len(pa) and pa[i] != '*' and dfs(i + 1, j):
                memo[key] = True
                return True
        if i < len(pa) and j < len(pb):
            if pa[i] == '*' and pb[j] == '*':
                if dfs(i + 1, j + 1):
                    memo[key] = True
                    return True
            elif pa[i] == pb[j] and dfs(i + 1, j + 1):
                memo[key] = True
                return True
        return False

    return dfs(0, 0)


def _names(spec):
    if spec is None:
        return []
    return list(spec) if isinstance(spec, list) else [spec]


def _check_schema_ver(doc, schema_version, label):
    have = parse_semver(doc.get('schema'))
    limit = parse_semver(schema_version)
    if have and limit and have > limit:
        return [f'{label}: schema {doc.get("schema")} is higher than schema_version {schema_version}']
    return []


def check_model_doc(doc, validator, schema_version, evidence_dir=None, gatekeepers=None):
    """Validate one model.json document against schema + cross-field rules."""
    problems = [
        f'{"/".join(str(p) for p in e.absolute_path) or "(root)"}: {e.message}'
        for e in sorted(validator.iter_errors(doc), key=lambda e: list(e.absolute_path))
    ]
    if doc.get('kind') != 'model':
        problems.append(f'kind: expected "model", got {doc.get("kind")!r}')
    if problems:
        return problems

    # Rule 10: schema <= schema_version
    problems += _check_schema_ver(doc, schema_version, 'model')

    # Rule 1: unique variant names, component names, and rung names within a component
    variants = doc.get('variants') or []
    seen_v = set()
    for v in variants:
        n = v['name']
        if n in seen_v:
            problems.append(f'variants: duplicate variant name {n!r}')
        seen_v.add(n)

    components = doc.get('components') or []
    seen_c = set()
    for c in components:
        cn = c['name']
        if cn in seen_c:
            problems.append(f'components: duplicate component name {cn!r}')
        seen_c.add(cn)
        seen_r = set()
        for r in c.get('ladder') or []:
            rn = r['name']
            if rn in seen_r:
                problems.append(f'components.{cn}: duplicate rung name {rn!r}')
            seen_r.add(rn)
        # Rule 5: variant names in component.for.variant
        for vn in _names((c.get('for') or {}).get('variant')):
            if vn not in seen_v:
                problems.append(f'components.{cn}.for.variant: unknown variant {vn!r}')

    # Rule 3: every non-retired variant has a size or an evidence file, never both
    ev_dir = Path(evidence_dir) if evidence_dir else None
    for v in variants:
        if v.get('status') == 'retired':
            continue
        has_size = 'size' in v
        has_ev = bool(ev_dir and ev_dir.is_dir() and list(ev_dir.glob(f'{v["name"]}.*.json')))
        if has_size and has_ev:
            problems.append(f'variants.{v["name"]}: has both inline size and evidence file(s)')
        elif not has_size and not has_ev:
            problems.append(f'variants.{v["name"]}: non-retired variant needs size or evidence file')

    # Rule 4: kv ladder/opt_in disjoint, all dtypes have bytes_per_token, min_kv in ladder
    kv = doc.get('kv')
    if kv:
        ladder = kv.get('ladder') or []
        opt_in = kv.get('opt_in') or []
        bpt = kv.get('bytes_per_token') or {}
        overlap = set(ladder) & set(opt_in)
        if overlap:
            problems.append(f'kv: dtypes in both ladder and opt_in: {sorted(overlap)}')
        for dt in list(ladder) + list(opt_in):
            if dt not in bpt:
                problems.append(f'kv.bytes_per_token: missing slope for {dt!r}')
        for v in variants:
            mk = v.get('min_kv')
            if mk is not None and mk not in ladder:
                problems.append(f'variants.{v["name"]}.min_kv: {mk!r} is not in kv.ladder {ladder}')

    # Rule 6: each variant resolves to a weights pin (weights.hf or peer-to-peer weights.magnet):
    # its own, base's, or every rung of a matching required component's.
    base_has_pin = _has_weights_pin((doc.get('base') or {}).get('weights'))
    for v in variants:
        if v.get('status') == 'retired':
            continue
        if base_has_pin or _has_weights_pin(v.get('weights')):
            continue
        req_provides = False
        for c in components:
            if not c.get('required'):
                continue
            for_v = (c.get('for') or {}).get('variant')
            if for_v is not None and v['name'] not in _names(for_v):
                continue
            ladder = c.get('ladder') or []
            if ladder and all(_has_weights_pin(r.get('weights')) for r in ladder):
                req_provides = True
                break
        if not req_provides:
            problems.append(f'variants.{v["name"]}: resolves to no weights.hf or weights.magnet pin')

    # Rule 7: target_context >= min_context
    model_meta = doc.get('model') or {}
    min_ctx = model_meta.get('min_context', 131072)
    target_ctx = model_meta.get('target_context', 262144)
    if target_ctx < min_ctx:
        problems.append(f'model: target_context ({target_ctx}) is below min_context ({min_ctx})')

    # Rule 9: context_exception.approved_by is a gatekeeper (when gatekeeper set is provided)
    exc = model_meta.get('context_exception')
    if exc and gatekeepers is not None and exc.get('approved_by') not in gatekeepers:
        problems.append(f'model.context_exception.approved_by: {exc.get("approved_by")} is not a recipe gatekeeper')

    return problems


def _walk_overlay_node(node, path, model_doc, variant_names, has_kv, effective_kv, problems):
    # Rule 4 (overlay kv): disjoint ladder/opt_in and all dtypes have bytes_per_token
    nkv = node.get('kv')
    cur_kv = {
        'ladder': list(effective_kv['ladder']),
        'opt_in': list(effective_kv['opt_in']),
        'bytes_per_token': dict(effective_kv['bytes_per_token']),
    }
    if nkv:
        if 'ladder' in nkv:
            cur_kv['ladder'] = list(nkv['ladder'])
        if 'opt_in' in nkv:
            cur_kv['opt_in'] = list(nkv['opt_in'])
        if 'bytes_per_token' in nkv:
            cur_kv['bytes_per_token'].update(nkv['bytes_per_token'])
        overlap = set(cur_kv['ladder']) & set(cur_kv['opt_in'])
        if overlap:
            problems.append(f'{path}.kv: dtypes in both ladder and opt_in: {sorted(overlap)}')
        for dt in list(cur_kv['ladder']) + list(cur_kv['opt_in']):
            if dt not in cur_kv['bytes_per_token']:
                problems.append(f'{path}.kv.bytes_per_token: missing slope for {dt!r}')

    # Rule 8: no resolver-owned serve knobs when model has kv
    if has_kv:
        serve = node.get('serve') or {}
        for k in RESOLVER_SERVE_KEYS:
            if k in serve:
                problems.append(f'{path}.serve.{k}: resolver owns {k} when model has a kv table')

    # Rule 5 & 8 on scoped patches
    for idx, sp in enumerate(node.get('scoped') or []):
        sp_path = f'{path}.scoped[{idx}]'
        for vn in _names((sp.get('for') or {}).get('variant')):
            if vn not in variant_names:
                problems.append(f'{sp_path}.for.variant: unknown variant {vn!r}')
        if has_kv:
            serve = sp.get('serve') or {}
            for k in RESOLVER_SERVE_KEYS:
                if k in serve:
                    problems.append(f'{sp_path}.serve.{k}: resolver owns {k} when model has a kv table')
        if sp.get('kv'):
            skv = sp['kv']
            eff = {
                'ladder': list(skv['ladder']) if 'ladder' in skv else list(cur_kv['ladder']),
                'opt_in': list(skv['opt_in']) if 'opt_in' in skv else list(cur_kv['opt_in']),
                'bytes_per_token': {**cur_kv['bytes_per_token'], **(skv.get('bytes_per_token') or {})},
            }
            ov = set(eff['ladder']) & set(eff['opt_in'])
            if ov:
                problems.append(f'{sp_path}.kv: dtypes in both ladder and opt_in: {sorted(ov)}')
            for dt in list(eff['ladder']) + list(eff['opt_in']):
                if dt not in eff['bytes_per_token']:
                    problems.append(f'{sp_path}.kv.bytes_per_token: missing slope for {dt!r}')

    # Rule 2: sibling overlay keys must not overlap
    children = node.get('overlays') or {}
    keys = list(children.keys())
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if globs_overlap(a, b):
                problems.append(f'{path}.overlays: sibling keys {a!r} and {b!r} can match the same device_arch')
    for k, child in children.items():
        _walk_overlay_node(child, f'{path}.overlays.{k}', model_doc, variant_names, has_kv, cur_kv, problems)


def check_overlays_doc(doc, model_doc, validator, schema_version):
    """Validate one overlays.json document against schema + cross-field rules against its model.json."""
    problems = [
        f'{"/".join(str(p) for p in e.absolute_path) or "(root)"}: {e.message}'
        for e in sorted(validator.iter_errors(doc), key=lambda e: list(e.absolute_path))
    ]
    if doc.get('kind') != 'overlays':
        problems.append(f'kind: expected "overlays", got {doc.get("kind")!r}')
    if problems:
        return problems

    # Rule 10
    problems += _check_schema_ver(doc, schema_version, 'overlays')

    model_id = (model_doc.get('model') or {}).get('id')
    if doc.get('model_id') != model_id:
        problems.append(f'model_id: {doc.get("model_id")!r} does not match model.json id {model_id!r}')

    variant_names = {v['name'] for v in model_doc.get('variants') or []}
    has_kv = 'kv' in model_doc
    base_kv = {
        'ladder': list((model_doc.get('kv') or {}).get('ladder') or []),
        'opt_in': list((model_doc.get('kv') or {}).get('opt_in') or []),
        'bytes_per_token': dict((model_doc.get('kv') or {}).get('bytes_per_token') or {}),
    }

    for backend, node in (doc.get('overlays') or {}).items():
        _walk_overlay_node(node, f'overlays.{backend}', model_doc, variant_names, has_kv, base_kv, problems)

    return problems


def collect_v2(root=None):
    """Discover, validate, and collect all v2 model.json and overlays.json files under root."""
    base = Path(root) if root else ROOT
    validator, schema_version = load_v2_validator(base / 'schema' / 'model.v2.json')
    models = {}
    overlays = {}
    problems = []

    for mf in sorted(base.glob('*/model.json')):
        slug = mf.parent.name
        if slug in NOT_MODELS or slug.startswith('.'):
            continue
        try:
            mdoc = json.loads(mf.read_text())
        except ValueError as e:
            problems.append(f'{slug}/model.json: not JSON: {e}')
            continue
        bad = check_model_doc(mdoc, validator, schema_version, evidence_dir=mf.parent / 'evidence')
        problems += [f'{slug}/model.json: {b}' for b in bad]
        if not bad:
            mid = mdoc['model']['id']
            if mid != slug:
                problems.append(f'{slug}/model.json: model.id {mid!r} does not match folder {slug!r}')
            else:
                models[mid] = mdoc

        of = mf.parent / 'overlays.json'
        if of.is_file():
            try:
                odoc = json.loads(of.read_text())
            except ValueError as e:
                problems.append(f'{slug}/overlays.json: not JSON: {e}')
                continue
            if not bad:
                obad = check_overlays_doc(odoc, mdoc, validator, schema_version)
                problems += [f'{slug}/overlays.json: {b}' for b in obad]
                if not obad:
                    overlays[odoc['model_id']] = odoc

    for of in sorted(base.glob('*/overlays.json')):
        slug = of.parent.name
        if slug in NOT_MODELS or slug.startswith('.'):
            continue
        if not (of.parent / 'model.json').is_file():
            problems.append(f'{slug}/overlays.json: has no companion model.json')

    return schema_version, models, overlays, problems


def index_v2_text(schema_version, models):
    doc = {
        'schema': schema_version,
        'repo': REPO,
        'models': {k: models[k] for k in sorted(models)},
    }
    return json.dumps(doc, indent=2, ensure_ascii=False) + '\n'


def overlays_v2_text(schema_version, overlays):
    doc = {
        'schema': schema_version,
        'repo': REPO,
        'overlays': {k: overlays[k] for k in sorted(overlays)},
    }
    return json.dumps(doc, indent=2, ensure_ascii=False) + '\n'


def main():
    schema_version, models, overlays, problems = collect_v2(ROOT)
    for p in problems:
        print(f'v2: {p}', file=sys.stderr)
    if problems:
        sys.exit(1)
    print(f'v2: {len(models)} model(s), {len(overlays)} overlay(s) ok (schema {schema_version})')


if __name__ == '__main__':
    main()
