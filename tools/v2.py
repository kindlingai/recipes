#!/usr/bin/env python3
"""Validate schema v2 model.json and overlays.json files and assemble index.v2.json / overlays.v2.json.

Implements JSON Schema Draft 2020-12 validation against schema/model.v2.json, all cross-field
rules documented in schema/model.v2.json's $comment, and tessera's shared-recipe security rules
([serve] allowlist / value-checked knobs and [weights.extra]/[weights.extra_magnets] companions
read from tessera's cli.json via tools/vocab.py).
"""
import argparse
from collections import deque
import copy
import itertools
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vocab  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPO = 'kindlingai/recipes'
SCHEMA_PATH = ROOT / 'schema' / 'model.v2.json'
INDEX_V2 = ROOT / 'index.v2.json'
OVERLAYS_V2 = ROOT / 'overlays.v2.json'
NOT_MODELS = {'tools', 'schema', 'cli', 'template'}
RESOLVER_SERVE_KEYS = ('max_model_len', 'kv_cache_tokens', 'slots', 'kv_dtype')
SEMVER_RE = re.compile(r'^([0-9]+)\.([0-9]+)\.([0-9]+)\Z')
MAGNET_URI = re.compile(
    r'^magnet:\?([^\s]*&)?xt=urn:(btmh:1220[0-9a-fA-F]{64}|btih:([0-9a-fA-F]{40}|[A-Za-z2-7]{32}))(&[^\s]*)?\Z'
)
LIVE_COMPONENT = re.compile(r'\A[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z')
LIVE_ASR_KNOBS = ('asr_manifest', 'asr_batch', 'asr_priority')
LIVE_TTS_KNOBS = ('tts_manifest', 'tts_slots', 'tts_context', 'live_tts_ahead_ms')
LIVE_SPEECH_KNOBS = ('voc_strides', 'codec_path')
LIVE_PIN_RE = re.compile(
    r'\A[A-Za-z0-9._-]*[A-Za-z0-9_-][A-Za-z0-9._-]*/[A-Za-z0-9._-]*[A-Za-z0-9_-][A-Za-z0-9._-]*@[0-9a-fA-F]{40}\Z'
)
KV_BYTES_RE = re.compile(r'\A(?:\d+(?:\.\d+)?|\.\d+)[MGT]\Z')
U32_MAX = (1 << 32) - 1
VISION_PATH_VALUES = frozenset({'auto', 'off', 'none'})


def model_dirs(root=None):
    """Sorted list of v2 model folder names under root (each containing model.json)."""
    base = Path(root) if root is not None else ROOT
    return [
        mf.parent.name
        for mf in sorted(base.glob('*/model.json'))
        if mf.parent.name not in NOT_MODELS and not mf.parent.name.startswith('.')
    ]


def _live_pin(spec):
    """tessera live::pin: owner/name@<40 hex>, with no path steps."""
    return isinstance(spec, str) and bool(LIVE_PIN_RE.match(spec))


def _live_problem(serve, extra):
    """Why tesserax refuses this flat recipe's live settings, or None (tessera live::check)."""
    serve = serve if isinstance(serve, dict) else {}
    extra = extra if isinstance(extra, dict) else {}
    serve_keys = {k.replace('-', '_') for k in serve}
    extra_keys = {k.replace('-', '_') for k in extra}
    if len(serve_keys) != len(serve) or len(extra_keys) != len(extra):
        return 'repeats a serve or extra option (as both `-` and `_` spellings)'
    has = lambda names: any(n in serve_keys for n in names)
    task = next((v for k, v in serve.items() if k.replace('-', '_') == 'task'), None)
    if task != 'live':
        if has(LIVE_ASR_KNOBS) or has(LIVE_TTS_KNOBS) or extra_keys & {'asr', 'tts'}:
            return 'sets live options (asr_*/tts_* knobs or an asr/tts companion) without `serve.task = "live"`'
        return None
    if 'asr' not in extra_keys:
        return 'a live recipe needs a `weights.extra.asr` companion'
    for k, spec in extra.items():
        if k.replace('-', '_') in ('asr', 'tts', 'vad') and not _live_pin(spec):
            return f'live companion `weights.extra.{k}` is not `owner/name@<40 hex commit>`'
    if 'tts' not in extra_keys and (
        has(LIVE_TTS_KNOBS) or has(LIVE_SPEECH_KNOBS) or extra_keys & set(LIVE_SPEECH_KNOBS)
    ):
        return 'live speech options (tts_* knobs, voc_strides, codec_path) need a `weights.extra.tts` companion'
    return None


def merge_patch(base, patch):
    """Merge a v2 recipe patch into base (matching resolve.js::mergePatch).

    Objects merge key-by-key, arrays and scalars replace, and None deletes a key.
    """
    if not isinstance(patch, dict):
        return copy.deepcopy(patch)
    out = copy.deepcopy(base) if isinstance(base, dict) else {}
    for k, v in patch.items():
        if v is None:
            out.pop(k, None)
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_patch(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def apply_recipe_patch(state, patch, keys=('weights', 'serve')):
    """Apply a patch dict's `weights` and `serve` tables onto state (matching resolve.js::applyRecipePatch)."""
    out = {k: copy.deepcopy(state[k]) for k in keys if k in state}
    if not isinstance(patch, dict):
        return out
    for k in keys:
        if k not in patch:
            continue
        v = patch[k]
        if v is None:
            out.pop(k, None)
        else:
            merged = merge_patch(out.get(k), v)
            if k == 'weights' and isinstance(merged, dict):
                for sub in ('extra', 'extra_magnets'):
                    if isinstance(merged.get(sub), dict) and not merged[sub]:
                        del merged[sub]
            if isinstance(merged, dict) and not merged:
                out.pop(k, None)
            else:
                out[k] = merged
    return out


# Value rules for the [serve] keys tessera value-checks in a shared recipe (cli.json recipe.remote_checked),
# matching tessera frontend/recipe/src/lib.rs safe_serve_entry and live.rs knob. Which keys exist comes from
# cli.json via tools/vocab.py; a value-checked key with no rule here fails validation until one is added.

def _kv_bytes_ok(s):
    return bool(KV_BYTES_RE.match(s)) and float(s[:-1]) > 0


def _kv_store_item(raw):
    """Security guard for published kv_store values: allow only off/none, ram:/mem: tiers, or spare_ram cache."""
    if not isinstance(raw, str) or raw.lstrip().startswith('@'):
        return False
    disabled = tiers = False
    for entry in (e.strip() for e in raw.strip().split(';') if e.strip()):
        if entry in ('none', 'off'):
            disabled = True
            continue
        head, *rest = [p.strip() for p in entry.split(',')]
        kvs = [p.partition('=') for p in rest if p]
        if any(not eq for _, eq, _ in kvs):
            return False
        opts = {k.strip(): v.strip() for k, _, v in kvs}
        if head.startswith('cache:'):
            if not head[6:].strip() or opts.get('kind') != 'spare_ram':
                return False
            if any(k not in ('kind', 'floor') for k in opts) or ('floor' in opts and not _kv_bytes_ok(opts['floor'])):
                return False
        elif head in ('ram:', 'mem:'):
            if 'size' not in opts or not _kv_bytes_ok(opts['size']):
                return False
            if any(k not in ('size', 'keep', 'name', 'persist', 'spare_ram_cache', 'spare_ram_floor') for k in opts):
                return False
            if opts.get('persist') not in (None, 'off', 'false') or opts.get('spare_ram_cache') not in (None, 'off', 'false'):
                return False
            if opts.get('keep') not in (None, 'system', 'sessions', 'all') or ('name' in opts and not opts['name']):
                return False
            if 'spare_ram_floor' in opts and not _kv_bytes_ok(opts['spare_ram_floor']):
                return False
            tiers = True
        else:
            return False
    return not (disabled and tiers)


def _kv_store_ok(val):
    if val is False:
        return True
    if isinstance(val, list):
        return all(_kv_store_item(item) for item in val)
    return _kv_store_item(val)


def _int_in(lo):
    def _check(v):
        if isinstance(v, bool):
            return False
        if isinstance(v, int):
            return lo <= v <= U32_MAX
        if isinstance(v, float):
            return math.isfinite(v) and v.is_integer() and lo <= int(v) <= U32_MAX
        return False

    return _check


_component = (lambda v: isinstance(v, str) and bool(LIVE_COMPONENT.match(v)),
              'invalid manifest name {val!r}; must be a single path component')
_positive = (_int_in(1), f'{{val!r}}; must be a positive integer (1..={U32_MAX})')
CHECKED_SERVE = {
    'draft': (lambda v: v is False or v == 'auto',
              'non-keyword value {val!r}; use `"auto"` (the bundled drafter) or `false` '
              '(pin a drafter repo under `weights.extra`)'),
    'vision_path': (lambda v: v is False or (isinstance(v, str) and v in VISION_PATH_VALUES),
                    'non-keyword value {val!r}; use `"auto"`, `"off"`, `"none"` or `false` '
                    '(pin extra repos under `weights.extra`)'),
    'kv_store': (_kv_store_ok, '{val!r}; published recipes only allow `false`, `off`, `none`, or `ram:`/`mem:` tiers'),
    'asr_manifest': _component,
    'tts_manifest': _component,
    'asr_batch': _positive,
    'tts_slots': _positive,
    'tts_context': _positive,
    'live_tts_ahead_ms': (_int_in(0), f'{{val!r}}; must be a non-negative integer (0..={U32_MAX})'),
    'asr_priority': (lambda v: isinstance(v, bool), '{val!r}; must be a boolean'),
}


def _check_patch_security(patch, path, engine, problems):
    """Check [serve] allowlist/value rules and [weights.extra]/[weights.extra_magnets] companion allowlist."""
    if engine is None or not isinstance(patch, dict):
        return
    weights = patch.get('weights')
    if isinstance(weights, dict):
        companions = engine.serve_extra
        for table in ('extra', 'extra_magnets'):
            mapping = weights.get(table)
            if isinstance(mapping, dict):
                for k in sorted(mapping):
                    if k.replace('-', '_') not in companions:
                        problems.append(
                            f'{path}.weights.{table}.{k}: not a companion tesserax accepts in a shared recipe '
                            f'({", ".join(sorted(companions))})'
                        )
    serve = patch.get('serve')
    if isinstance(serve, dict):
        for key, val in serve.items():
            norm = key.replace('-', '_')
            if norm in engine.serve_checked:
                if val is None:
                    continue  # null deletes an inherited key in a v2 patch
                rule = CHECKED_SERVE.get(norm)
                if rule is None:
                    problems.append(
                        f'{path}.serve.{key}: value-checked by tesserax, and v2.py has no rule for it yet '
                        '(add one to CHECKED_SERVE)'
                    )
                elif not rule[0](val):
                    problems.append(f'{path}.serve.{key}: ' + rule[1].format(val=val))
            elif norm not in engine.serve_allow:
                problems.append(
                    f'{path}.serve.{key}: disallowed serve key; leave host/path/network/code flags to explicit CLI flags'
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


def glob_match(pattern, text):
    """Case-insensitive `*`-glob match (matching tessera resolve.js::globMatch)."""
    rx = '.*'.join(re.escape(part) for part in pattern.lower().split('*'))
    return re.fullmatch(rx, text.lower(), re.DOTALL) is not None


def glob_specificity(pattern):
    """Count literal characters in a `*`-glob (matching resolve.js::globSpecificity)."""
    return sum(1 for c in pattern if c != '*')


def _outranks_glob(a, b):
    """True if overlay sibling `a` beats `b` in resolve.js when both match the same arch."""
    return (-glob_specificity(a), a) < (-glob_specificity(b), b)


def _glob_eps(pat, mask):
    i = 0
    n = len(pat)
    while i < n:
        if ((mask >> i) & 1) and pat[i] == '*':
            mask |= 1 << (i + 1)
        i += 1
    return mask


def _glob_step(pat, mask, ch):
    nxt = 0
    for i, c in enumerate(pat):
        if (mask >> i) & 1:
            if c == '*':
                nxt |= 1 << i
            elif c == ch:
                nxt |= 1 << (i + 1)
    return _glob_eps(pat, nxt)


def glob_intersection_witness(patterns, forbidden=(), allow_empty=True):
    """Return a shortest string matching every glob in `patterns` and none in `forbidden`, or None."""
    reqs = tuple(p.lower() for p in patterns if isinstance(p, str))
    forbs = tuple(p.lower() for p in forbidden if isinstance(p, str))
    req_start = tuple(_glob_eps(p, 1) for p in reqs)
    forb_start = tuple(_glob_eps(p, 1) for p in forbs)

    def accepted(rm, fm):
        return (
            all((m >> len(p)) & 1 for m, p in zip(rm, reqs))
            and not any((m >> len(p)) & 1 for m, p in zip(fm, forbs))
        )

    if allow_empty and accepted(req_start, forb_start):
        return ''

    literals = sorted({c for p in reqs + forbs for c in p if c != '*'})
    filler = next((c for c in '0123456789abcdefghijklmnopqrstuvwxyz_' if c not in literals), '\x01')
    alphabet = literals + [filler]

    start = (req_start, forb_start)
    visited = {start}
    q = deque([(req_start, forb_start, '')])
    while q:
        rm, fm, s = q.popleft()
        for ch in alphabet:
            nrm = tuple(_glob_step(p, m, ch) for p, m in zip(reqs, rm))
            if any(m == 0 for m in nrm):
                continue
            nfm = tuple(_glob_step(p, m, ch) for p, m in zip(forbs, fm))
            ns = s + ch
            if accepted(nrm, nfm):
                return ns
            state = (nrm, nfm)
            if state not in visited:
                visited.add(state)
                q.append((nrm, nfm, ns))
    return None


def globs_overlap(a, b):
    """True if some string can match both `*`-globs (case-insensitive)."""
    return glob_intersection_witness((a, b)) is not None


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


def _apply_kv_patch(cur_kv, patch):
    eff = {
        'ladder': [dt for dt in cur_kv['ladder'] if isinstance(dt, str)],
        'opt_in': [dt for dt in cur_kv['opt_in'] if isinstance(dt, str)],
        'bytes_per_token': {k: v for k, v in cur_kv['bytes_per_token'].items() if isinstance(k, str)},
    }
    if not isinstance(patch, dict):
        return eff
    if 'ladder' in patch and isinstance(patch['ladder'], list):
        eff['ladder'] = [dt for dt in patch['ladder'] if isinstance(dt, str)]
    if 'opt_in' in patch and isinstance(patch['opt_in'], list):
        eff['opt_in'] = [dt for dt in patch['opt_in'] if isinstance(dt, str)]
    if 'bytes_per_token' in patch and isinstance(patch['bytes_per_token'], dict):
        for k, v in patch['bytes_per_token'].items():
            if isinstance(k, str):
                eff['bytes_per_token'][k] = v
    return eff


def _variant_matches_node(variant, backend, arch_globs, forbidden=()):
    req = variant.get('requires')
    if not isinstance(req, dict):
        return not arch_globs or glob_intersection_witness(arch_globs, forbidden) is not None
    req_backend = req.get('backend')
    if req_backend and req_backend != backend:
        return False
    req_arch = req.get('arch')
    patterns = list(arch_globs) + ([req_arch] if isinstance(req_arch, str) and req_arch else [])
    if patterns and glob_intersection_witness(patterns, forbidden) is None:
        return False
    return True


def _parse_gate_ver(gate):
    if not isinstance(gate, str):
        return None
    s = gate.strip()
    if s.startswith('>='):
        s = s[2:].strip()
    return parse_semver(s)


def _max_gate_ver(*gates):
    best = None
    for g in gates:
        v = _parse_gate_ver(g)
        if v is not None and (best is None or v > best):
            best = v
    return best


def _node_is_reachable_terminal(node, arch_globs, req_arch, forbidden, inherited_gate=None):
    """True if some concrete machine matching (arch_globs, req_arch) stops at `node` without descending."""
    children = node.get('overlays')
    if not isinstance(children, dict) or not children:
        return True
    patterns = list(arch_globs) + ([req_arch] if isinstance(req_arch, str) and req_arch else [])
    # resolve.js stops at the backend root when device_arch is empty, so an unconstrained root is terminal.
    if not patterns:
        return True
    ungated = []
    gated = []
    for k, c in children.items():
        if not isinstance(c, dict):
            continue
        cg = _parse_gate_ver(c.get('min_tesserax'))
        # A child whose gate is already guaranteed by the inherited base/variant/ancestor gates cannot be skipped.
        if cg is not None and (inherited_gate is None or cg > inherited_gate):
            gated.append(k)
        else:
            ungated.append(k)
    if glob_intersection_witness(patterns, tuple(forbidden) + tuple(ungated), allow_empty=False) is not None:
        return True
    for g in gated:
        higher_ungated = tuple(u for u in ungated if _outranks_glob(u, g))
        if glob_intersection_witness(patterns + [g], tuple(forbidden) + higher_ungated, allow_empty=False) is not None:
            return True
    return False


def _pos_int(val):
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return val > 0
    if isinstance(val, float):
        return math.isfinite(val) and val.is_integer() and val > 0
    return False


def node_fabric_targets(variant, chain_nodes):
    """Return applicable (nodes, fabric) pairs with a valid size for variant along chain_nodes."""
    if not isinstance(variant, dict):
        return [(1, None)]
    vname = variant.get('name')
    size = variant.get('size')
    # Inline 1x size (positive device_bytes) or evidence-backed variant (no inline size dict) can run at 1x.
    has_1x_size = (size is None) or (isinstance(size, dict) and _pos_int(size.get('device_bytes')))
    fabrics = {None}
    multi_nodes = set()
    scoped_patches = []

    for node in chain_nodes:
        for sp in node.get('scoped') or []:
            if not isinstance(sp, dict):
                continue
            scope = sp.get('for') if isinstance(sp.get('for'), dict) else {}
            if 'variant' in scope and vname not in _names(scope['variant']):
                continue
            scoped_patches.append(sp)
            for f in _names(scope.get('fabric')):
                if isinstance(f, str):
                    fabrics.add(f)
            for n in _names(scope.get('nodes')):
                if _pos_int(n) and n > 1:
                    multi_nodes.add(int(n))

    targets = []
    sorted_fabrics = sorted(fabrics, key=lambda x: '' if x is None else str(x))
    for f in sorted_fabrics:
        if has_1x_size or any(
            _scope_matches(sp.get('for'), vname, 1, f)
            and isinstance(sp.get('size'), dict)
            and _pos_int(sp['size'].get('device_bytes'))
            for sp in scoped_patches
        ):
            targets.append((1, f))

    for n in sorted(multi_nodes):
        for f in sorted_fabrics:
            has_mn_size = any(
                isinstance(sp.get('for'), dict)
                and 'nodes' in sp['for']
                and _scope_matches(sp['for'], vname, n, f)
                and isinstance(sp.get('size'), dict)
                and _pos_int(sp['size'].get('device_bytes'))
                for sp in scoped_patches
            )
            if has_mn_size:
                targets.append((n, f))

    return targets


def _scope_matches(scope, variant_name, nodes_val, fabric_val):
    if not isinstance(scope, dict):
        return False
    if 'variant' in scope:
        if variant_name is None or variant_name not in _names(scope['variant']):
            return False
    if 'nodes' in scope:
        if nodes_val is None or not any(_pos_int(n) and int(n) == nodes_val for n in _names(scope['nodes'])):
            return False
    if 'fabric' in scope:
        if fabric_val is None or fabric_val not in _names(scope['fabric']):
            return False
    return True


def iter_overlay_paths(overlays_doc):
    """Yield (backend, arch_globs, chain, forbidden) for every node in overlays_doc.

    `chain` is the list of `(path_str, node_dict)` from the backend root down to the node.
    `forbidden` is the tuple of sibling arch globs at ancestor levels that outrank the chosen branch.
    """
    if not isinstance(overlays_doc, dict):
        return
    root_overlays = overlays_doc.get('overlays')
    if not isinstance(root_overlays, dict):
        return

    def walk(node, path, backend, arch_globs, chain, forbidden):
        if not isinstance(node, dict):
            return
        cur_chain = chain + [(path, node)]
        yield backend, arch_globs, cur_chain, forbidden
        children = node.get('overlays')
        if isinstance(children, dict):
            child_keys = list(children.keys())
            for k, child in children.items():
                higher = tuple(s for s in child_keys if s != k and _outranks_glob(s, k))
                yield from walk(
                    child, f'{path}.overlays.{k}', backend, arch_globs + (k,), cur_chain, forbidden + higher,
                )

    for backend, node in root_overlays.items():
        yield from walk(node, f'overlays.{backend}', backend, (), [], ())


def _iter_variant_component_combos(model_doc):
    """Yield (variant_or_None, [(component, rung_or_None), ...]) for every active variant combo."""
    if not isinstance(model_doc, dict):
        return
    raw_variants = model_doc.get('variants') if isinstance(model_doc.get('variants'), list) else []
    active_variants = [v for v in raw_variants if isinstance(v, dict) and v.get('status') != 'retired']
    raw_comps = model_doc.get('components')
    components = [c for c in raw_comps if isinstance(c, dict)] if isinstance(raw_comps, list) else []

    if not raw_variants:
        yield None, ()
        return
    for v in active_variants:
        vname = str(v.get('name', '?'))
        app_comps = []
        for c in components:
            for_v = (c.get('for') or {}).get('variant') if isinstance(c.get('for'), dict) else None
            if for_v is not None and vname not in _names(for_v):
                continue
            raw_ladder = c.get('ladder')
            rungs = [r for r in raw_ladder if isinstance(r, dict)] if isinstance(raw_ladder, list) else []
            choices = [(c, r) for r in rungs] or [(c, None)] if c.get('required') else [(c, None)] + [(c, r) for r in rungs]
            app_comps.append(choices)
        if not app_comps:
            yield v, ()
        else:
            for combo in itertools.product(*app_comps):
                yield v, combo


def iter_model_states(model_doc):
    """Yield (variant_or_None, label, state) in resolver order: base -> variant -> applicable component rungs."""
    if not isinstance(model_doc, dict):
        return
    base_state = apply_recipe_patch({}, model_doc.get('base'))
    for v, combo in _iter_variant_component_combos(model_doc):
        if v is None:
            yield None, 'base', base_state
            continue
        st = apply_recipe_patch(base_state, v)
        parts = [f'variants.{v.get("name", "?")}']
        for c, r in combo:
            if r is not None:
                st = apply_recipe_patch(st, r)
                parts.append(f'{c.get("name", "?")}.{r.get("name", "?")}')
        yield v, '+'.join(parts), st


def iter_overlay_states(model_doc, overlays_doc):
    """Yield (label, state) for every reachable terminal (variant+components, overlay path, scope) in resolver order."""
    model_states = list(iter_model_states(model_doc))
    base_gate = (model_doc.get('base') or {}).get('min_tesserax') if isinstance(model_doc, dict) and isinstance(model_doc.get('base'), dict) else None
    for backend, arch_globs, chain, forbidden in iter_overlay_paths(overlays_doc):
        last_path, last_node = chain[-1]
        chain_nodes = [pn for _, pn in chain]
        chain_gates = [pn.get('min_tesserax') for pn in chain_nodes]

        for v, base_label, base_st in model_states:
            if v is not None and not _variant_matches_node(v, backend, arch_globs, forbidden):
                continue
            req_arch = (v.get('requires') or {}).get('arch') if isinstance(v, dict) and isinstance(v.get('requires'), dict) else None
            var_gate = v.get('min_tesserax') if isinstance(v, dict) else None
            inherited_gate = _max_gate_ver(base_gate, var_gate, *chain_gates)
            if not _node_is_reachable_terminal(last_node, arch_globs, req_arch, forbidden, inherited_gate):
                continue
            vname = v.get('name') if isinstance(v, dict) else None
            targets = node_fabric_targets(v, chain_nodes)
            distinct_nodes = {n for n, _ in targets}
            for n_val, f_val in targets:
                st = base_st
                matched_scoped = []
                for p_path, pn in chain:
                    st = apply_recipe_patch(st, pn)
                    for si, sp in enumerate(pn.get('scoped') or []):
                        if not isinstance(sp, dict):
                            continue
                        if _scope_matches(sp.get('for'), vname, n_val, f_val):
                            st = apply_recipe_patch(st, sp)
                            if p_path == last_path:
                                matched_scoped.append(si)
                scope_desc = []
                if n_val != 1 or len(distinct_nodes) > 1:
                    scope_desc.append(f'nodes={n_val}')
                if f_val is not None:
                    scope_desc.append(f'fabric={f_val}')
                where = f'{last_path}.scoped[{matched_scoped[-1]}]' if matched_scoped else last_path
                suffix = f' ({base_label}' + (f', {", ".join(scope_desc)}' if scope_desc else '') + ')'
                yield f'{where}{suffix}', st


def check_model_doc(doc, validator, schema_version, evidence_dir=None, gatekeepers=None, engine=None):
    """Validate one model.json document against schema + cross-field + security rules."""
    problems = [
        f'{"/".join(str(p) for p in e.absolute_path) or "(root)"}: {e.message}'
        for e in sorted(validator.iter_errors(doc), key=lambda e: list(e.absolute_path))
    ]
    if not isinstance(doc, dict):
        return problems or ['(root): expected a JSON object']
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
        if v.get('status') == 'retired' and v.get('default') is True:
            problems.append(f'variants.{n}: retired variant cannot be default')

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

    # Security checks on base, variants, and component rungs
    _check_patch_security(doc.get('base'), 'base', engine, problems)
    for v in variants:
        _check_patch_security(v, f'variants.{v["name"]}', engine, problems)
    for c in components:
        cn = c['name']
        for r in c.get('ladder') or []:
            _check_patch_security(r, f'components.{cn}.ladder.{r["name"]}', engine, problems)

    # Rule 3: every non-retired variant has a size or an evidence file, never both,
    # and the same holds for a component rung that takes memory.
    ev_dir = Path(evidence_dir) if evidence_dir else None
    ev_files = (
        sorted(p.name for p in ev_dir.iterdir() if p.is_file() and p.name.endswith('.json'))
        if (ev_dir and ev_dir.is_dir())
        else []
    )
    all_ev_prefixes = (
        {v['name'] + '.' for v in variants}
        | {f'{c["name"]}.{r["name"]}.' for c in components for r in (c.get('ladder') or [])}
    )

    def _has_evidence(name):
        prefix = name + '.'
        longer = [p for p in all_ev_prefixes if len(p) > len(prefix) and p.startswith(prefix)]
        for fn in ev_files:
            if fn.startswith(prefix) and not any(fn.startswith(lp) for lp in longer):
                return True
        return False

    for v in variants:
        if v.get('status') == 'retired':
            continue
        has_size = 'size' in v
        has_ev = _has_evidence(v['name'])
        if has_size and has_ev:
            problems.append(f'variants.{v["name"]}: has both inline size and evidence file(s)')
        elif not has_size and not has_ev:
            problems.append(f'variants.{v["name"]}: non-retired variant needs size or evidence file')

    for c in components:
        cn = c['name']
        for r in c.get('ladder') or []:
            rn = r['name']
            has_size = 'size' in r
            has_ev = _has_evidence(f'{cn}.{rn}')
            if has_size and has_ev:
                problems.append(f'components.{cn}.ladder.{rn}: has both inline size and evidence file(s)')
            elif not has_size and not has_ev:
                problems.append(f'components.{cn}.ladder.{rn}: component rung needs size or evidence file')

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
    else:
        for v in variants:
            if v.get('min_kv') is not None:
                problems.append(f'variants.{v["name"]}.min_kv: model has no kv table')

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

    # Rule 7: target_context >= min_context, and neither exceeds native_max_model_len
    model_meta = doc.get('model') or {}
    min_ctx = model_meta.get('min_context', 131072)
    target_ctx = model_meta.get('target_context', 262144)
    if target_ctx < min_ctx:
        problems.append(f'model: target_context ({target_ctx}) is below min_context ({min_ctx})')
    native_max = model_meta.get('native_max_model_len')
    if native_max is not None:
        if (kv or 'min_context' in model_meta) and min_ctx > native_max:
            problems.append(f'model: min_context ({min_ctx}) exceeds native_max_model_len ({native_max})')
        if (kv or 'target_context' in model_meta) and target_ctx > native_max:
            problems.append(f'model: target_context ({target_ctx}) exceeds native_max_model_len ({native_max})')

    # Rule 9: context_exception.approved_by is a gatekeeper (when present and gatekeeper set is provided)
    exc = model_meta.get('context_exception')
    if exc and gatekeepers is not None and 'approved_by' in exc and exc['approved_by'] not in gatekeepers:
        problems.append(f'model.context_exception.approved_by: {exc["approved_by"]} is not a recipe gatekeeper')

    # Effective-recipe live rules (tessera live::check) across base -> variant -> applicable component rungs
    seen_live = set()
    for _, label, state in iter_model_states(doc):
        weights = state.get('weights') if isinstance(state.get('weights'), dict) else {}
        why = _live_problem(state.get('serve'), weights.get('extra'))
        if why:
            msg = f'{label}: {why}'
            if msg not in seen_live:
                seen_live.add(msg)
                problems.append(msg)

    return problems


def _check_pins_and_defaults(doc, model_doc):
    """Rules 11 to 13: `default_variant` and `tested` in an overlay document, against a schema-valid model.

    A pin's kv_dtype is checked with Rule 4, which knows the effective kv table of every reachable path.
    """
    problems = []
    meta = model_doc['model']
    native = meta.get('native_max_model_len')
    variants = {v['name']: v for v in model_doc['variants']}

    def check_variant(where, name, backend, arch_globs, forbidden):
        if name not in variants:
            problems.append(f'{where}: unknown variant {name!r}')
        elif variants[name].get('status') == 'retired':
            problems.append(f'{where}: retired variant {name!r}')
        elif not _variant_matches_node(variants[name], backend, arch_globs, forbidden):
            problems.append(f'{where}: variant {name!r} cannot run here')

    def check_pin(where, scope, pin):
        name = pin['variant']
        if 'variant' in scope and name not in _names(scope['variant']):
            problems.append(f'{where}.variant: {name!r} is not in for.variant')
        pinned = pin.get('components') or {}
        applicable = {
            c['name']: c for c in model_doc.get('components') or [] if 'for' not in c or name in _names(c['for']['variant'])
        }
        for cn in sorted(applicable.keys() - pinned.keys()):
            problems.append(f'{where}.components: missing component {cn!r}')
        for cn, rung in sorted(pinned.items()):
            if cn not in applicable:
                problems.append(f'{where}.components.{cn}: component does not apply to variant {name!r}')
            elif rung == 'none':
                if applicable[cn].get('required'):
                    problems.append(f'{where}.components.{cn}: required component cannot be "none"')
            elif rung not in [r['name'] for r in applicable[cn]['ladder']]:
                problems.append(f'{where}.components.{cn}: unknown rung {rung!r}')
        slots, pool, max_len = pin['slots'], pin['kv_cache_tokens'], pin['max_model_len']
        if slots > meta.get('max_slots', 16):
            problems.append(f'{where}.slots: {slots} exceeds model.max_slots')
        if max_len > min(native, pool):
            problems.append(f'{where}.max_model_len: {max_len} exceeds native_max_model_len or kv_cache_tokens')
        if pool > slots * native:
            problems.append(f'{where}.kv_cache_tokens: {pool} exceeds slots * native_max_model_len')
        # Slots share the KV pool, so a tested pin may give them less than min_context each when all are full.
        if max_len < min(meta.get('min_context', 131072), native):
            problems.append(f'{where}.max_model_len: {max_len} is below min_context')

    used = set()
    for backend, arch_globs, chain, forbidden in iter_overlay_paths(doc):
        path, node = chain[-1]
        if 'default_variant' in node:
            used.add('default_variant')
            check_variant(f'{path}.default_variant', node['default_variant'], backend, arch_globs, forbidden)
        for i, sp in enumerate(node.get('scoped') or []):
            if 'tested' not in sp:
                continue
            used.add('tested')
            where = f'{path}.scoped[{i}].tested'
            check_variant(f'{where}.variant', sp['tested']['variant'], backend, arch_globs, forbidden)
            if 'kv' in model_doc:
                check_pin(where, sp['for'], sp['tested'])
            else:
                problems.append(f'{where}: model has no kv table')
    if used and parse_semver(doc['schema']) < (2, 1, 0):
        problems.append(f'schema: {doc["schema"]} is below 2.1.0, required by {", ".join(sorted(used))}')
    return problems


def _walk_overlay_node(node, path, backend, arch_globs, path_nodes, forbidden, base_gate, variants, variant_names,
                       component_rungs, has_kv, base_kv, engine, problems):
    # Security checks on overlay node
    _check_patch_security(node, path, engine, problems)

    # Rule 8: no resolver-owned serve knobs when model has kv
    if has_kv:
        serve = node.get('serve') or {}
        for k in RESOLVER_SERVE_KEYS:
            if k in serve:
                problems.append(f'{path}.serve.{k}: resolver owns {k} when model has a kv table')

    # Rule 5, 8, and security checks on scoped patches
    scoped = node.get('scoped') or []
    for idx, sp in enumerate(scoped):
        sp_path = f'{path}.scoped[{idx}]'
        _check_patch_security(sp, sp_path, engine, problems)
        for vn in _names((sp.get('for') or {}).get('variant')):
            if variant_names and vn not in variant_names:
                problems.append(f'{sp_path}.for.variant: unknown variant {vn!r}')
        if has_kv:
            serve = sp.get('serve') or {}
            for k in RESOLVER_SERVE_KEYS:
                if k in serve:
                    problems.append(f'{sp_path}.serve.{k}: resolver owns {k} when model has a kv table')
        for comp_name, rung_map in (sp.get('components') or {}).items():
            if component_rungs is not None and comp_name not in component_rungs:
                problems.append(f'{sp_path}.components.{comp_name}: unknown component {comp_name!r}')
            if not isinstance(rung_map, dict):
                continue
            valid_rungs = component_rungs.get(comp_name) if component_rungs is not None else None
            for rung_name, rung_patch in rung_map.items():
                rp_path = f'{sp_path}.components.{comp_name}.{rung_name}'
                if valid_rungs is not None and rung_name not in valid_rungs:
                    problems.append(f'{rp_path}: unknown rung {rung_name!r}')
                if not isinstance(rung_patch, dict):
                    continue
                _check_patch_security(rung_patch, rp_path, engine, problems)
                if has_kv:
                    rserve = rung_patch.get('serve') or {}
                    for k in RESOLVER_SERVE_KEYS:
                        if k in rserve:
                            problems.append(f'{rp_path}.serve.{k}: resolver owns {k} when model has a kv table')

    # Rule 4 (accumulated effective kv across unscoped and scoped patches along cur_path_nodes,
    # validated at every reachable terminal state including inherited version gates)
    nkv = node.get('kv')
    cur_path_nodes = path_nodes + [(path, node)]
    chain_only = [pn for _, pn in cur_path_nodes]
    path_touches_kv = bool(nkv) or any(bool(sp.get('kv')) for sp in scoped) or any(
        bool(pn.get('kv')) or any(bool(sp.get('kv')) for sp in (pn.get('scoped') or []) if isinstance(sp, dict))
        for _, pn in path_nodes
    )
    pins = [
        (f'{p}.scoped[{i}].tested', sp['for'], sp['tested'])
        for p, pn in cur_path_nodes for i, sp in enumerate(pn.get('scoped') or []) if has_kv and 'tested' in sp
    ]
    if path_touches_kv or pins:
        chain_gates = [pn.get('min_tesserax') for pn in chain_only]
        applicable = [
            v for v in variants
            if v.get('status') != 'retired' and _variant_matches_node(v, backend, arch_globs, forbidden)
        ]
        # When the model declares variants, skip branches that no active variant can reach
        # (and never re-admit retired variants); fall back to [None] only when no model variants exist.
        cand_variants = applicable if variants else [None]
        seen_errs = set()

        def emit(msg):
            if msg not in seen_errs:
                seen_errs.add(msg)
                problems.append(msg)

        for v in cand_variants:
            vname = v['name'] if v is not None else None
            vmin_kv = v.get('min_kv') if v is not None else None
            req_arch = (v.get('requires') or {}).get('arch') if isinstance(v, dict) and isinstance(v.get('requires'), dict) else None
            var_gate = v.get('min_tesserax') if isinstance(v, dict) else None
            inherited_gate = _max_gate_ver(base_gate, var_gate, *chain_gates)
            if not _node_is_reachable_terminal(node, arch_globs, req_arch, forbidden, inherited_gate):
                continue
            for n_val, f_val in node_fabric_targets(v, chain_only):
                eff = _apply_kv_patch(base_kv, None)
                last_kv_where = None
                ladder_overridden = False
                for p_path, pn in cur_path_nodes:
                    pkv = pn.get('kv')
                    if pkv:
                        eff = _apply_kv_patch(eff, pkv)
                        last_kv_where = p_path
                        if 'ladder' in pkv:
                            ladder_overridden = True
                    for si, sp in enumerate(pn.get('scoped') or []):
                        if not _scope_matches(sp.get('for'), vname, n_val, f_val):
                            continue
                        skv = sp.get('kv')
                        if skv:
                            eff = _apply_kv_patch(eff, skv)
                            last_kv_where = f'{p_path}.scoped[{si}]'
                            if 'ladder' in skv:
                                ladder_overridden = True
                for where, scope, pin in pins:
                    if pin['variant'] != vname or not _scope_matches(scope, vname, n_val, f_val):
                        continue
                    allowed = eff['ladder']
                    if vmin_kv in allowed:
                        allowed = allowed[:allowed.index(vmin_kv) + 1]
                    if pin['kv_dtype'] not in allowed:
                        emit(f'{where}.kv_dtype: the resolver may not pick {pin["kv_dtype"]!r} for {vname!r} on {path} ({allowed})')
                if last_kv_where is None:
                    continue
                ov = set(eff['ladder']) & set(eff['opt_in'])
                if ov:
                    emit(f'{last_kv_where}.kv: dtypes in both ladder and opt_in: {sorted(ov)}')
                for dt in list(eff['ladder']) + list(eff['opt_in']):
                    if dt not in eff['bytes_per_token']:
                        emit(f'{last_kv_where}.kv.bytes_per_token: missing slope for {dt!r}')
                if ladder_overridden and vmin_kv is not None and vmin_kv not in eff['ladder']:
                    emit(
                        f'{last_kv_where}.kv: variant {vname!r} min_kv {vmin_kv!r} '
                        f'is not in effective kv.ladder {eff["ladder"]}'
                    )

    # Rule 2: sibling overlay keys must not overlap
    children = node.get('overlays') or {}
    keys = list(children.keys())
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if globs_overlap(a, b):
                problems.append(f'{path}.overlays: sibling keys {a!r} and {b!r} can match the same device_arch')
    for k, child in children.items():
        higher = tuple(s for s in keys if s != k and _outranks_glob(s, k))
        _walk_overlay_node(
            child, f'{path}.overlays.{k}', backend, arch_globs + (k,), cur_path_nodes,
            forbidden + higher, base_gate, variants, variant_names, component_rungs, has_kv, base_kv, engine, problems,
        )


def check_overlays_doc(doc, model_doc, validator, schema_version, engine=None):
    """Validate one overlays.json document against schema + cross-field + security rules against its model.json."""
    problems = [
        f'{"/".join(str(p) for p in e.absolute_path) or "(root)"}: {e.message}'
        for e in sorted(validator.iter_errors(doc), key=lambda e: list(e.absolute_path))
    ]
    if not isinstance(doc, dict):
        return problems or ['(root): expected a JSON object']
    if doc.get('kind') != 'overlays':
        problems.append(f'kind: expected "overlays", got {doc.get("kind")!r}')
    if problems:
        return problems

    # Rule 10
    problems += _check_schema_ver(doc, schema_version, 'overlays')

    mdoc = model_doc if isinstance(model_doc, dict) else {}
    mmeta = mdoc.get('model') if isinstance(mdoc.get('model'), dict) else {}
    model_id = mmeta.get('id')
    if model_id is not None and doc.get('model_id') != model_id:
        problems.append(f'model_id: {doc.get("model_id")!r} does not match model.json id {model_id!r}')

    raw_variants = mdoc.get('variants') if isinstance(mdoc.get('variants'), list) else []
    variants = [v for v in raw_variants if isinstance(v, dict) and isinstance(v.get('name'), str)]
    variant_names = {v['name'] for v in variants}
    component_rungs = None
    if isinstance(model_doc, dict):
        raw_comps = mdoc.get('components')
        component_rungs = {}
        if isinstance(raw_comps, list):
            for c in raw_comps:
                if isinstance(c, dict) and isinstance(c.get('name'), str):
                    raw_ladder = c.get('ladder')
                    component_rungs[c['name']] = {
                        r['name'] for r in (raw_ladder if isinstance(raw_ladder, list) else [])
                        if isinstance(r, dict) and isinstance(r.get('name'), str)
                    }
    raw_kv = mdoc.get('kv') if isinstance(mdoc.get('kv'), dict) else None
    has_kv = raw_kv is not None
    base_kv = {
        'ladder': [dt for dt in (raw_kv.get('ladder') or []) if isinstance(dt, str)] if has_kv and isinstance(raw_kv.get('ladder'), list) else [],
        'opt_in': [dt for dt in (raw_kv.get('opt_in') or []) if isinstance(dt, str)] if has_kv and isinstance(raw_kv.get('opt_in'), list) else [],
        'bytes_per_token': {k: v for k, v in (raw_kv.get('bytes_per_token') or {}).items() if isinstance(k, str)} if has_kv and isinstance(raw_kv.get('bytes_per_token'), dict) else {},
    }

    base_gate = (mdoc.get('base') or {}).get('min_tesserax') if isinstance(mdoc.get('base'), dict) else None
    for backend, node in (doc.get('overlays') or {}).items():
        _walk_overlay_node(
            node, f'overlays.{backend}', backend, (), [], (), base_gate,
            variants, variant_names, component_rungs, has_kv, base_kv, engine, problems,
        )

    if validator.is_valid(mdoc):
        problems += _check_pins_and_defaults(doc, mdoc)

    # Effective-recipe live rules (tessera live::check) across model -> overlay path + matching scoped patches
    if mdoc:
        seen_live = set()
        for label, state in iter_overlay_states(mdoc, doc):
            weights = state.get('weights') if isinstance(state.get('weights'), dict) else {}
            why = _live_problem(state.get('serve'), weights.get('extra'))
            if why:
                msg = f'{label}: {why}'
                if msg not in seen_live:
                    seen_live.add(msg)
                    problems.append(msg)

    return problems


_SHAPE_FIELDS = (
    ('lower.shape', ('lower', 'shape')),
    ('draft.lower.shape', ('draft', 'lower', 'shape')),
)


def _extract_shape_action(patch, keys):
    """Return ('set', [knob_keys]) if patch sets a shape list, ('clear', None) on null delete, else ('keep', None)."""
    if not isinstance(patch, dict):
        return 'keep', None
    cur = patch
    for k in keys[:-1]:
        if k not in cur:
            return 'keep', None
        nxt = cur[k]
        if nxt is None:
            return 'clear', None
        if not isinstance(nxt, dict):
            return 'keep', None
        cur = nxt
    leaf = keys[-1]
    if leaf not in cur:
        return 'keep', None
    val = cur[leaf]
    if val is None:
        return 'clear', None
    if isinstance(val, list):
        return 'set', [row[0] for row in val if isinstance(row, list) and row and isinstance(row[0], str)]
    return 'keep', None


def _step_shape(cur_shape, patch, where, field_label, keys, warnings=None, seen=None):
    """Advance inherited shape tracking across one mergePatch layer, optionally warning on dropped parent keys."""
    action, new_keys = _extract_shape_action(patch, keys)
    if action == 'keep':
        return cur_shape
    if action == 'clear':
        return None
    if cur_shape is not None and warnings is not None:
        prev_src, prev_keys = cur_shape
        new_set = set(new_keys)
        dropped = list(dict.fromkeys(k for k in prev_keys if k not in new_set))
        if dropped:
            dedup_key = (where, field_label, prev_src, tuple(dropped))
            if seen is None or dedup_key not in seen:
                if seen is not None:
                    seen.add(dedup_key)
                warnings.append(
                    f'{where}.{field_label}: replaces inherited {field_label} from {prev_src} and drops '
                    f'{len(dropped)} key(s) ({", ".join(dropped)}); arrays replace on merge, so restate rows to keep'
                )
    return (where, new_keys)


def _iter_model_shape_states(model_doc, field_label, keys, warnings=None, seen=None):
    """Yield (variant_or_None, shape_state) in resolver order (base -> variant -> applicable component rungs)."""
    if not isinstance(model_doc, dict):
        return
    base_shape = _step_shape(None, model_doc.get('base'), 'base', field_label, keys, warnings=warnings, seen=seen)
    for v, combo in _iter_variant_component_combos(model_doc):
        if v is None:
            yield None, base_shape
            continue
        sh = _step_shape(base_shape, v, f'variants.{v.get("name", "?")}', field_label, keys, warnings=warnings, seen=seen)
        for c, r in combo:
            if r is not None:
                sh = _step_shape(
                    sh, r, f'components.{c.get("name", "?")}.ladder.{r.get("name", "?")}',
                    field_label, keys, warnings=warnings, seen=seen,
                )
        yield v, sh


def _variant_dead_reason(variant, backend, arch_globs, forbidden):
    """Return why `variant` can never match on `(backend, arch_globs, forbidden)`, or None if reachable."""
    if variant.get('status') == 'retired':
        return 'retired'
    if not _variant_matches_node(variant, backend, arch_globs, forbidden):
        req = variant.get('requires') if isinstance(variant.get('requires'), dict) else {}
        parts = []
        if req.get('backend'):
            parts.append(f'backend={req["backend"]}')
        if req.get('arch'):
            parts.append(f'arch={req["arch"]}')
        return f'requires {", ".join(parts)}' if parts else 'incompatible requirements'
    return None


def check_model_warnings(doc):
    """Return non-blocking structural lint warnings for one model.json document."""
    if not isinstance(doc, dict):
        return []
    warnings = []
    model_meta = doc.get('model') if isinstance(doc.get('model'), dict) else {}
    workload = model_meta.get('workload')
    if workload in ('llm', 'live') and not doc.get('kv') and not model_meta.get('context_exception'):
        warnings.append(
            f'model: workload {workload!r} has no kv table and no model.context_exception '
            '(add a kv table or document why with model.context_exception)'
        )

    seen_shape = set()
    for field_label, keys in _SHAPE_FIELDS:
        for _ in _iter_model_shape_states(doc, field_label, keys, warnings=warnings, seen=seen_shape):
            pass

    return warnings


def check_overlay_warnings(doc, model_doc):
    """Return non-blocking structural lint warnings for one overlays.json document against its model.json."""
    if not isinstance(doc, dict):
        return []
    mdoc = model_doc if isinstance(model_doc, dict) else {}
    raw_variants = mdoc.get('variants') if isinstance(mdoc.get('variants'), list) else []
    variants = [v for v in raw_variants if isinstance(v, dict) and isinstance(v.get('name'), str)]
    variant_map = {v['name']: v for v in variants}

    warnings = []
    seen_shape = set()

    # Precompute model-level inherited shape states (without re-emitting model-level warnings).
    model_shapes = {
        field_label: list(_iter_model_shape_states(mdoc, field_label, keys))
        for field_label, keys in _SHAPE_FIELDS
    }

    all_paths = [
        (backend, arch_globs, chain, forbidden)
        for backend, arch_globs, chain, forbidden in iter_overlay_paths(doc)
        if not any(pn.get('status') == 'retired' for _, pn in chain)
    ]

    for backend, arch_globs, chain, forbidden in all_paths:
        path_str, node = chain[-1]
        chain_nodes = [pn for _, pn in chain]
        depth = len(chain)
        sub_paths = [
            p for p in all_paths
            if len(p[2]) >= depth and p[2][depth - 1][0] == path_str
        ]
        any_active_matches = (not variants) or any(
            v.get('status') != 'retired' and _variant_matches_node(v, backend, arch_globs, forbidden)
            for v in variants
        )

        # (a) Dead scoped patches (check variant, node count, and fabric reachability across descendants)
        for si, sp in enumerate(node.get('scoped') or []):
            if not isinstance(sp, dict):
                continue
            scope = sp.get('for') if isinstance(sp.get('for'), dict) else {}
            vnames = _names(scope.get('variant'))
            has_nf_scope = 'nodes' in scope or 'fabric' in scope

            def _nf_reachable(variant_obj):
                v_id = variant_obj['name'] if isinstance(variant_obj, dict) else None
                for sb, sag, schain, sforb in sub_paths:
                    if variant_obj is not None and not _variant_matches_node(variant_obj, sb, sag, sforb):
                        continue
                    targets = node_fabric_targets(variant_obj, [pn for _, pn in schain]) if variant_obj is not None else [(1, None)]
                    if any(_scope_matches(scope, v_id, n_val, f_val) for n_val, f_val in targets):
                        return True
                return False

            def _nf_label():
                parts = []
                if 'nodes' in scope:
                    parts.append(f'nodes={scope["nodes"]!r}')
                if 'fabric' in scope:
                    parts.append(f'fabric={scope["fabric"]!r}')
                return f'no matching size for {", ".join(parts)}'

            if vnames:
                known = [vn for vn in vnames if vn in variant_map]
                dead = []
                for vn in known:
                    v_obj = variant_map[vn]
                    why = _variant_dead_reason(v_obj, backend, arch_globs, forbidden)
                    if why is None and has_nf_scope and not _nf_reachable(v_obj):
                        why = _nf_label()
                    if why:
                        dead.append(f'{vn!r} ({why})')
                if dead:
                    if len(dead) == len(known):
                        warnings.append(
                            f'{path_str}.scoped[{si}]: dead scoped patch; '
                            f'variant(s) {", ".join(dead)} can never match on {path_str}'
                        )
                    else:
                        warnings.append(
                            f'{path_str}.scoped[{si}].for.variant: unreachable variant(s) '
                            f'{", ".join(dead)} can never match on {path_str}'
                        )
            elif not any_active_matches:
                warnings.append(
                    f'{path_str}.scoped[{si}]: dead scoped patch; no active variant can match on {path_str}'
                )
            elif has_nf_scope:
                cand_vs = [
                    v for v in variants
                    if v.get('status') != 'retired' and _variant_matches_node(v, backend, arch_globs, forbidden)
                ] if variants else [None]
                if not any(_nf_reachable(v) for v in cand_vs):
                    warnings.append(
                        f'{path_str}.scoped[{si}]: dead scoped patch; {_nf_label()} on {path_str}'
                    )

        # (b) lower.shape / draft.lower.shape parent-truncation footgun (reachable branches only)
        for field_label, keys in _SHAPE_FIELDS:
            matching_states = [
                (v, sh) for v, sh in model_shapes[field_label]
                if v is None or _variant_matches_node(v, backend, arch_globs, forbidden)
            ]
            if not matching_states:
                continue

            for v, init_shape in matching_states:
                vname = v.get('name') if isinstance(v, dict) else None
                targets = node_fabric_targets(v, chain_nodes) if v is not None else [(1, None)]
                for n_val, f_val in targets:
                    cur = init_shape
                    for p_path, pn in chain:
                        cur = _step_shape(cur, pn, p_path, field_label, keys, warnings=warnings, seen=seen_shape)
                        for si, sp in enumerate(pn.get('scoped') or []):
                            if not isinstance(sp, dict):
                                continue
                            if _scope_matches(sp.get('for'), vname, n_val, f_val):
                                cur = _step_shape(
                                    cur, sp, f'{p_path}.scoped[{si}]', field_label, keys,
                                    warnings=warnings, seen=seen_shape,
                                )

    return warnings


def collect_v2_warnings(models, overlays):
    """Collect deterministic non-blocking structural lint warnings across validated v2 models and overlays."""
    warnings = []
    for mid in sorted(models):
        mdoc = models[mid]
        warnings += [f'{mid}/model.json: {w}' for w in check_model_warnings(mdoc)]
        if mid in overlays:
            warnings += [f'{mid}/overlays.json: {w}' for w in check_overlay_warnings(overlays[mid], mdoc)]
    return warnings


def collect_v2(root=None, engine=None):
    """Discover, validate, and collect all v2 model.json and overlays.json files under root."""
    base = Path(root) if root else ROOT
    engine = engine or vocab.load()
    validator, schema_version = load_v2_validator(base / 'schema' / 'model.v2.json')
    models = {}
    overlays = {}
    problems = []

    for slug in model_dirs(base):
        mf = base / slug / 'model.json'
        try:
            mdoc = json.loads(mf.read_text())
        except ValueError as e:
            problems.append(f'{slug}/model.json: not JSON: {e}')
            mdoc = None
            bad = [f'not JSON: {e}']
        else:
            bad = check_model_doc(mdoc, validator, schema_version, evidence_dir=mf.parent / 'evidence', engine=engine)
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
            obad = check_overlays_doc(odoc, mdoc, validator, schema_version, engine=engine)
            problems += [f'{slug}/overlays.json: {b}' for b in obad]
            if not bad and not obad:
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


def main(argv=None, root=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--warnings', action='store_true', help='print non-blocking structural lint warnings')
    ap.add_argument('--strict', action='store_true', help='treat structural lint warnings as errors (exit non-zero)')
    ap.add_argument('--strict-models', nargs='*', default=None, help='treat warnings on these model ids as errors')
    vocab.add_arguments(ap)
    args = ap.parse_args(argv)
    engine = vocab.from_args(args, 'v2')
    schema_version, models, overlays, problems = collect_v2(root or ROOT, engine=engine)
    for p in problems:
        print(f'v2: {p}', file=sys.stderr)
    if problems:
        sys.exit(1)
    strict_set = set(args.strict_models or ())
    if args.warnings or args.strict or strict_set:
        warnings = collect_v2_warnings(models, overlays)
        for w in warnings:
            print(f'v2: warning: {w}', file=sys.stderr)
        blocking = warnings if args.strict else [w for w in warnings if w.split('/', 1)[0] in strict_set]
        if blocking:
            flag = '--strict' if args.strict else '--strict-models'
            print(f'v2: {len(blocking)} warning(s) treated as errors ({flag})', file=sys.stderr)
            sys.exit(1)
    print(f'v2: {len(models)} model(s), {len(overlays)} overlay(s) ok (schema {schema_version})')


if __name__ == '__main__':
    main()
