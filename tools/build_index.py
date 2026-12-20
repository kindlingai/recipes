#!/usr/bin/env python3
"""Validate recipes/models and write the generated index files and README table.

  python3 tools/build_index.py                  validate, then write index files and the README block
  python3 tools/build_index.py --check          validate; exit 1 when any generated output is out of date
  python3 tools/build_index.py --summary FILE   also append the rendered tables to FILE (a job summary)
  python3 tools/build_index.py --cli-json FILE | --tesserax BIN
                                                read workloads and backends from this cli.json or `BIN --cli-json`
                                                (default: the latest tessera release, see tools/vocab.py)

When v1 recipe folders (<model>/<hardware>/<count>x/<variant>/kindling.json) or hardware.json exist, validates both v1
and v2 documents and writes index.json, index.v2.json, overlays.v2.json, and the v1 README table. When v1 is retired
(no v1 folders and no hardware.json), validates all v2 <model>/model.json and <model>/overlays.json documents and
writes index.v2.json, overlays.v2.json, and the v2 README model table. Exit 1, with one line per problem, on any
validation error; nothing is written then.
"""
import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

try:
    import managed
except ImportError:
    managed = None
import v2
import vocab

ROOT = Path(__file__).resolve().parent.parent
REPO = 'kindlingai/recipes'
INDEX = ROOT / 'index.json'
README = ROOT / 'README.md'
START = '<!-- recipes:index:start -->'
END = '<!-- recipes:index:end -->'
SLUG = re.compile(r'^[a-z0-9][a-z0-9.-]*$')
COUNT = re.compile(r'^([1-9][0-9]*)x$')
NOT_RECIPES = {'tools', 'schema', 'cli'}


def load_validator(root=None):
    base = Path(root) if root else ROOT
    try:
        from jsonschema import Draft202012Validator
    except ImportError:
        sys.exit('build_index: needs jsonschema (pip install -r tools/requirements.txt)')
    schema = json.loads((base / 'schema' / 'kindling.v1.json').read_text())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def updated_at(rel, root=None):
    base = Path(root) if root else ROOT
    out = subprocess.run(['git', 'log', '-1', '--format=%cI', '--', rel], cwd=base, capture_output=True, text=True)
    return out.stdout.strip() or None


def default_config(k):
    configs = k.get('configs') or []
    for c in configs:
        if c.get('id') == k.get('default_config'):
            return c
    return configs[0] if configs else {}


def v1_recipe_files(root=None):
    base = Path(root) if root else ROOT
    out = []
    for f in sorted(base.glob('*/*/*/*/kindling.json')):
        rel = f.parent.relative_to(base).as_posix()
        if rel.split('/')[0] in NOT_RECIPES or rel.startswith('.'):
            continue
        out.append((rel, f))
    return out


def has_v1(root=None):
    base = Path(root) if root else ROOT
    return bool(v1_recipe_files(base)) or (base / 'hardware.json').is_file()


def check_recipe(rel, k, hardware, validator):
    """Problems with one recipe, as strings."""
    bad = [f'{"/".join(str(p) for p in e.absolute_path) or "(root)"}: {e.message}'
           for e in sorted(validator.iter_errors(k), key=lambda e: list(e.absolute_path))]
    if bad:
        return bad
    model, hw, count, variant = rel.split('/')
    for name, part in (('model', model), ('variant', variant)):
        if not SLUG.match(part):
            bad.append(f'{name} folder {part!r} is not lowercase letters, digits, dots and dashes')
    if '-' not in variant:
        bad.append(f'variant folder {variant!r} is not <quant>[-<tag>]-<engine>')
    if hw not in hardware:
        bad.append(f'hardware folder {hw!r} is not a key of hardware.json ({", ".join(sorted(hardware))})')
    m = COUNT.match(count)
    if not m:
        bad.append(f'count folder {count!r} is not <n>x')
    ids = [c['id'] for c in k['configs']]
    if 'default_config' in k and k['default_config'] not in ids:
        bad.append(f'default_config {k["default_config"]!r} names no config ({", ".join(ids)})')
    elif m and default_config(k)['nodes'] != int(m.group(1)):
        bad.append(f'the default config runs on {default_config(k)["nodes"]}, the folder says {count}')
    if len(set(ids)) != len(ids):
        bad.append('config ids repeat')
    if k['status'] != 'external':
        if variant.endswith('-gr8') and 'engine' not in k:
            bad.append('a gr8 recipe needs an engine pin')
    if managed is not None:
        bad += managed.arch_problems(k.get('tessera'))
    return bad


def entry(rel, k, hardware, root=None):
    model, hw, count, variant = rel.split('/')
    url = (f'https://github.com/{k["source"]["repo"]}' if k['status'] == 'external'
           else f'https://github.com/{REPO}/tree/main/{rel}')
    return {
        'id': k['id'],
        'path': rel,
        'url': url,
        'model': model,
        'hardware': hw,
        'hardware_name': hardware[hw]['name'],
        'count': int(count[:-1]),
        'variant': variant,
        'status': k['status'],
        'updated_at': updated_at(rel, root),
        'kindling': k,
    }


def collect(engine=None, root=None):
    base = Path(root) if root else ROOT
    engine = engine or vocab.load()
    if not has_v1(base):
        return {}, [], schema_backend_problems(engine, base)
    hw_path = base / 'hardware.json'
    v1_schema = base / 'schema' / 'kindling.v1.json'
    problems = []
    if not hw_path.is_file():
        problems.append('hardware.json is missing while v1 recipes exist')
    if not v1_schema.is_file():
        problems.append('schema/kindling.v1.json is missing while v1 recipes exist')
    if problems:
        return {}, [], problems + schema_backend_problems(engine, base)
    hardware = json.loads(hw_path.read_text())
    validator = load_validator(base)
    entries = []
    for rel, f in v1_recipe_files(base):
        try:
            k = json.loads(f.read_text())
        except ValueError as x:
            problems.append(f'{rel}/kindling.json: not JSON: {x}')
            continue
        bad = check_recipe(rel, k, hardware, validator)
        problems += [f'{rel}/kindling.json: {b}' for b in bad]
        if not bad:
            entries.append(entry(rel, k, hardware, base))
    seen = Counter(e['kindling'].get('id') for e in entries if e['kindling'].get('id'))
    problems += [f'id {v!r} is used by {n} recipes' for v, n in seen.items() if n > 1]
    problems += ties(entries)
    if managed is not None:
        problems += [f'managed.json: {m}' for m in managed.problems(base)]
    problems += [f'models.json: {m}: workload {w!r} is not a tesserax workload ({", ".join(sorted(engine.workloads))})'
                 for m, v in load_models(base).items()
                 if (w := v.get('workload')) is not None and w not in engine.workloads]
    problems += schema_backend_problems(engine, base)
    big = 1 << 31
    entries.sort(key=lambda e: ((e['kindling'].get('site') or {}).get('order', big), place(e)))
    return hardware, entries, problems


def schema_backend_problems(engine, root=None):
    """The schemas publish tessera's backend list as an enum; fail when it drifts from cli.json's."""
    base = Path(root) if root else ROOT
    checks = [('model.v2.json', ('$defs', 'backend', 'enum'))]
    if (base / 'schema' / 'kindling.v1.json').is_file():
        checks.insert(0, ('kindling.v1.json', ('properties', 'tessera', 'properties', 'backend', 'enum')))
    out = []
    for name, path in checks:
        node = json.loads((base / 'schema' / name).read_text())
        for p in path:
            node = node.get(p) if isinstance(node, dict) else None
        if not isinstance(node, list):
            out.append(f'schema/{name}: has no backend enum at {"/".join(path)}')
        elif set(node) != set(engine.backends):
            out.append(f'schema/{name}: backend enum ({", ".join(node)}) is not the tesserax backend list '
                       f'({", ".join(engine.backends)}) in {engine.source}')
    return out


def v2_workload_problems(engine, models_v2):
    return [f'{m}/model.json: model.workload {w!r} is not a tesserax workload ({", ".join(sorted(engine.workloads))})'
            for m, doc in models_v2.items() if (w := doc['model'].get('workload')) not in engine.workloads]


def ties(entries):
    """Recipes tesserax would refuse to choose between: same model, backend, count and bytes, overlapping archs."""
    groups = {}
    for e in entries:
        t = e['kindling'].get('tessera')
        if t and t.get('auto_select', True) and e['status'] != 'retired':
            groups.setdefault((e['model'], t['backend'], e['count'], t['bytes']), []).append((e['path'], t.get('arch')))
    return [f'{a[0]} and {b[0]} need the same {k[3]} bytes and can both match: set auto_select false on one'
            for k, g in groups.items() for i, a in enumerate(g) for b in g[i + 1:] if a[1] is None or b[1] is None or a[1] == b[1]]


def place(e):
    """Sort key: model, hardware, count (as a number), variant."""
    return e['model'], e['hardware'], e['count'], e['variant']


def fmt_int(n):
    return f'{n:,}' if isinstance(n, int) else '–'


def fmt_tps(n):
    return f'{n:,.1f}'.rstrip('0').rstrip('.') if isinstance(n, (int, float)) else '–'


def engine_label(e):
    eng = e['kindling'].get('engine')
    if not eng:
        return e['variant'].rsplit('-', 1)[1]
    name = eng['repo'].split('/')[-1]
    if eng['ref'] == 'main' and eng.get('commit'):
        return f'{name} main@{eng["commit"][:7]}'
    return f'{name} {eng["ref"]}'


def load_models(root=None):
    base = Path(root) if root else ROOT
    path = base / 'models.json'
    return json.loads(path.read_text()) if path.exists() else {}


def fmt_ctx_label(ctx):
    if ctx >= 1024 and ctx % 1024 == 0:
        return f'{ctx // 1024}K'
    return fmt_int(ctx)


def fmt_c1(e, c):
    decode = c.get('decode') or {}
    if 'code' in decode:
        return fmt_tps(decode['code'])
    if decode:
        key = next(iter(decode))
        return f'{fmt_tps(decode[key])} ({key})'
    conc = c.get('concurrency') or []
    c1 = next((x for x in conc if x.get('streams') == 1), None)
    if c1:
        val = fmt_tps(c1.get('per_stream_tps') or c1.get('aggregate_tps'))
        return f'{val} (embed)' if 'embedding' in e['model'] else val
    img_s = c.get('image_latency_p50_s')
    if isinstance(img_s, (int, float)) and not isinstance(img_s, bool):
        imgsz = c.get('image_size')
        if isinstance(imgsz, int) and not isinstance(imgsz, bool):
            return f'{fmt_tps(img_s)} s/img ({imgsz}px)'
        return f'{fmt_tps(img_s)} s/img'
    first = c.get('first_audio_p50_ms')
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        return f'{fmt_tps(first)} ms to first audio'
    dps = c.get('decisions_per_sec')
    lat = c.get('latency_p50_ms')
    if isinstance(dps, (int, float)) and not isinstance(dps, bool):
        if isinstance(lat, (int, float)) and not isinstance(lat, bool):
            return f'{fmt_tps(dps)} dec/s ({fmt_tps(lat)} ms)'
        return f'{fmt_tps(dps)} dec/s'
    fps = c.get('throughput_fps')
    if isinstance(fps, (int, float)) and not isinstance(fps, bool):
        if isinstance(lat, (int, float)) and not isinstance(lat, bool):
            return f'{fmt_tps(fps)} img/s ({fmt_tps(lat)} ms)'
        return f'{fmt_tps(fps)} img/s'
    if isinstance(lat, (int, float)) and not isinstance(lat, bool):
        return f'{fmt_tps(lat)} ms'
    return '–'


def fmt_c4(e, c):
    conc = c.get('concurrency') or []
    is_embed = 'embedding' in e['model']
    c4 = next((x for x in conc if x.get('streams') == 4), None)
    if c4:
        agg = fmt_tps(c4.get('aggregate_tps'))
        ps = c4.get('per_stream_tps')
        if ps is not None:
            return f'{agg} ({fmt_tps(ps)}/s)'
        return f'{agg} (embed)' if is_embed else agg
    multi = [x for x in conc if (x.get('streams') or 0) > 1]
    if multi:
        pick = min(multi, key=lambda x: abs(x['streams'] - 4))
        agg = fmt_tps(pick.get('aggregate_tps'))
        tag = f'C{pick["streams"]} embed' if is_embed else f'C{pick["streams"]}'
        return f'{agg} ({tag})'
    dconc = c.get('detect_concurrency') or []
    d4 = next((x for x in dconc if x.get('streams') == 4), None)
    if d4:
        agg = fmt_tps(d4.get('aggregate_fps'))
        p50 = d4.get('latency_p50_ms')
        if isinstance(p50, (int, float)) and not isinstance(p50, bool):
            return f'{agg} img/s ({fmt_tps(p50)} ms)'
        return f'{agg} img/s'
    dmulti = [x for x in dconc if (x.get('streams') or 0) > 1]
    if dmulti:
        pick = min(dmulti, key=lambda x: abs(x['streams'] - 4))
        agg = fmt_tps(pick.get('aggregate_fps'))
        return f'{agg} img/s (C{pick["streams"]})'
    decc = c.get('decide_concurrency') or []
    dec4 = next((x for x in decc if x.get('streams') == 4), None)
    if dec4:
        agg = fmt_tps(dec4.get('aggregate_dps'))
        p50 = dec4.get('latency_p50_ms')
        if isinstance(p50, (int, float)) and not isinstance(p50, bool):
            return f'{agg} dec/s ({fmt_tps(p50)} ms)'
        return f'{agg} dec/s'
    decmulti = [x for x in decc if (x.get('streams') or 0) > 1]
    if decmulti:
        pick = min(decmulti, key=lambda x: abs(x['streams'] - 4))
        agg = fmt_tps(pick.get('aggregate_dps'))
        return f'{agg} dec/s (C{pick["streams"]})'
    return '–'


def fmt_prefill(c):
    prefill = c.get('prefill') or []
    if not prefill:
        return '–'
    p8k = next((p for p in prefill if p['context'] == 8192), None)
    if p8k:
        return fmt_tps(p8k['tps'])
    first = min(prefill, key=lambda p: p['context'])
    return f'{fmt_tps(first["tps"])} ({fmt_ctx_label(first["context"])})'


def model_size(e, models):
    k = e['kindling']
    if k.get('model_size'):
        return str(k['model_size'])
    return (models.get(e['model']) or {}).get('params', '–')


def row(e, unit_names, models):
    k = e['kindling']
    c = default_config(k)
    hw = f'{e["count"]}× {unit_names[e["hardware"]]}'
    cells = [
        f'[**{k["title"]}**]({e["path"]})',
        model_size(e, models),
        hw,
        fmt_c1(e, c),
        fmt_c4(e, c),
        fmt_prefill(c),
        fmt_int(c.get('max_context')),
        engine_label(e),
        (k.get('variant') or '').replace('|', '\\|'),
        f'[`{e["id"]}`]({e["path"]})',
        e['status'],
    ]
    return '| ' + ' | '.join(cells) + ' |'


def render(hardware, entries, root=None):
    unit_names = {k: v['name'] for k, v in hardware.items()}
    models = load_models(root)
    shown = sorted((e for e in entries if e['status'] != 'retired'), key=place)
    model_count = len({e['model'] for e in shown})
    hw_count = len({e['hardware'] for e in shown})
    lines = [
        START,
        "<!-- Written by tools/build_index.py from each recipe's kindling.json and models.json. Edits here are overwritten. -->",
        '',
        f'{len(shown)} recipes across {model_count} models and {hw_count} hardware targets. '
        'Default config per recipe, all speeds in tok/s: **C1 Decode** is single-session decode (code workload), '
        '**C4 Decode** is 4-session aggregate decode (per-stream in parentheses when measured, or closest measured concurrency), '
        '**Prefill** is cold prefill at 8K (other prompt length noted), and **Max context** is the longest request (tokens).',
        '',
        '| Model | Size | Hardware | C1 Decode | C4 Decode | Prefill | Max context | Engine | Build | Recipe | Status |',
        '|---|---|---|---|---|---|---|---|---|---|---|',
    ]
    lines += [row(e, unit_names, models) for e in shown]
    lines += ['', END]
    return '\n'.join(lines)


def row_v2(mid, doc, overlay_doc):
    m = doc['model']
    active = [v for v in (doc.get('variants') or []) if v.get('status') != 'retired']
    if len(active) > 1:
        var_list = ', '.join(f'**`{v["name"]}`**' if v.get('default') else f'`{v["name"]}`' for v in active)
    else:
        var_list = ', '.join(f'`{v["name"]}`' for v in active) or '–'
    backends = sorted((overlay_doc or {}).get('overlays') or {})
    cells = [
        f'[**{m["title"]}**]({mid})',
        str(m['params']) if m.get('params') else '–',
        m.get('workload') or '–',
        var_list,
        ', '.join(backends) if backends else '–',
        fmt_int(m.get('native_max_model_len')),
    ]
    return '| ' + ' | '.join(cells) + ' |'


def render_v2(models_v2, overlays_v2):
    shown = []
    total_variants = 0
    all_backends = set()
    for mid in sorted(models_v2):
        doc = models_v2[mid]
        active = [v for v in (doc.get('variants') or []) if v.get('status') != 'retired']
        if not active:
            continue
        shown.append((mid, doc, overlays_v2.get(mid)))
        total_variants += len(active)
        all_backends.update(((overlays_v2.get(mid) or {}).get('overlays') or {}).keys())
    lines = [
        START,
        "<!-- Written by tools/build_index.py from each model's model.json and overlays.json. Edits here are overwritten. -->",
        '',
        f'{len(shown)} models ({total_variants} variants) across {len(all_backends)} backends. '
        'Each model is resolved per machine by `tesserax` from `index.v2.json` and `overlays.v2.json` '
        '(default variant in **bold** when a model offers more than one).',
        '',
        '| Model | Size | Workload | Variants | Backends | Max context |',
        '|---|---|---|---|---|---|',
    ]
    lines += [row_v2(mid, doc, ov) for mid, doc, ov in shown]
    lines += ['', END]
    return '\n'.join(lines)


def index_text(hardware, entries):
    doc = {'version': 1, 'repo': REPO, 'hardware': hardware, 'recipes': entries}
    return json.dumps(doc, indent=2, ensure_ascii=False) + '\n'


def readme_text(block, root=None):
    base = Path(root) if root else ROOT
    text = (base / 'README.md').read_text()
    a, b = text.find(START), text.find(END)
    if a < 0 or b < a:
        sys.exit(f'build_index: README.md has no {START} ... {END} block')
    return text[:a] + block + text[b + len(END):]


def build(root=None, engine=None, check=False, summary=None):
    """Validate and assemble index outputs under root. Returns (problems, stale, message)."""
    base = Path(root) if root else ROOT
    engine = engine or vocab.load()
    v1_mode = has_v1(base)
    hardware, entries, problems = collect(engine, base)
    schema_v2, models_v2, overlays_v2, problems_v2 = v2.collect_v2(base)
    problems += problems_v2 + v2_workload_problems(engine, models_v2)
    if problems:
        return problems, [], ''
    if v1_mode:
        block = render(hardware, entries, base)
        want = {
            base / 'index.json': index_text(hardware, entries),
            base / 'README.md': readme_text(block, base),
            base / 'index.v2.json': v2.index_v2_text(schema_v2, models_v2),
            base / 'overlays.v2.json': v2.overlays_v2_text(schema_v2, overlays_v2),
        }
        counts = f'{len(entries)} v1 recipes, {len(models_v2)} v2 models ok'
    else:
        block = render_v2(models_v2, overlays_v2)
        want = {
            base / 'README.md': readme_text(block, base),
            base / 'index.v2.json': v2.index_v2_text(schema_v2, models_v2),
            base / 'overlays.v2.json': v2.overlays_v2_text(schema_v2, overlays_v2),
        }
        counts = f'{len(models_v2)} v2 models ok'
    if summary:
        with open(summary, 'a') as f:
            f.write(block + '\n')
    stale = [p.name for p, t in want.items() if not p.exists() or p.read_text() != t]
    if not check:
        for p, t in want.items():
            if p.name in stale:
                p.write_text(t)
    msg = f'build_index: {counts}' + (f', wrote {", ".join(stale)}' if stale and not check else '')
    return [], stale, msg


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--check', action='store_true', help='write nothing; exit 1 when the outputs are out of date')
    ap.add_argument('--summary', metavar='FILE', help='append the rendered tables to FILE')
    vocab.add_arguments(ap)
    args = ap.parse_args()
    engine = vocab.from_args(args, 'build_index')

    problems, stale, msg = build(ROOT, engine=engine, check=args.check, summary=args.summary)
    for p in problems:
        print(f'build_index: {p}', file=sys.stderr)
    if problems:
        sys.exit(1)
    if args.check and stale:
        print(f'build_index: out of date: {", ".join(stale)} (run python3 tools/build_index.py)', file=sys.stderr)
        sys.exit(1)
    print(msg)


if __name__ == '__main__':
    main()
