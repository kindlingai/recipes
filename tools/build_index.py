#!/usr/bin/env python3
"""Validate every v2 model and write index.v2.json, overlays.v2.json, and the README model table.

  python3 tools/build_index.py                  validate, then write index.v2.json, overlays.v2.json, and README
  python3 tools/build_index.py --check          validate; exit 1 when any generated output is out of date
  python3 tools/build_index.py --summary FILE   also append the rendered table to FILE (a job summary)
  python3 tools/build_index.py --cli-json FILE | --tesserax BIN
                                                read workloads and backends from this cli.json or `BIN --cli-json`
                                                (default: the latest tessera release, see tools/vocab.py)

Each model is a folder <model>/ holding model.json and overlays.json (schema/model.v2.json). Exit 1, with one line per
problem, on any validation error; nothing is written then.
"""
import argparse
import json
import sys
from pathlib import Path

import v2
import vocab

ROOT = Path(__file__).resolve().parent.parent
START = '<!-- recipes:index:start -->'
END = '<!-- recipes:index:end -->'


def schema_backend_problems(engine, root=None):
    """The v2 schema publishes tessera's backend list as an enum; fail when it drifts from cli.json's."""
    base = Path(root) if root else ROOT
    name = 'model.v2.json'
    path = ('$defs', 'backend', 'enum')
    node = json.loads((base / 'schema' / name).read_text())
    for p in path:
        node = node.get(p) if isinstance(node, dict) else None
    if not isinstance(node, list):
        return [f'schema/{name}: has no backend enum at {"/".join(path)}']
    if set(node) != set(engine.backends):
        return [f'schema/{name}: backend enum ({", ".join(node)}) is not the tesserax backend list '
                f'({", ".join(engine.backends)}) in {engine.source}']
    return []


def v2_workload_problems(engine, models_v2):
    return [f'{m}/model.json: model.workload {w!r} is not a tesserax workload ({", ".join(sorted(engine.workloads))})'
            for m, doc in models_v2.items() if (w := doc['model'].get('workload')) not in engine.workloads]


def fmt_int(n):
    return f'{n:,}' if isinstance(n, int) else '–'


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
        if doc['model'].get('available') is False:
            continue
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


def readme_text(block, root=None):
    base = Path(root) if root else ROOT
    text = (base / 'README.md').read_text()
    a, b = text.find(START), text.find(END)
    if a < 0 or b < a:
        sys.exit(f'build_index: README.md has no {START} ... {END} block')
    return text[:a] + block + text[b + len(END):]


def build(root=None, engine=None, check=False, summary=None):
    """Validate and assemble v2 index outputs under root. Returns (problems, stale, message)."""
    base = Path(root) if root else ROOT
    engine = engine or vocab.load()
    schema_v2, models_v2, overlays_v2, problems = v2.collect_v2(base, engine=engine)
    problems += schema_backend_problems(engine, base) + v2_workload_problems(engine, models_v2)
    if problems:
        return problems, [], ''
    block = render_v2(models_v2, overlays_v2)
    want = {
        base / 'README.md': readme_text(block, base),
        base / 'index.v2.json': v2.index_v2_text(schema_v2, models_v2),
        base / 'overlays.v2.json': v2.overlays_v2_text(schema_v2, overlays_v2),
    }
    if summary:
        with open(summary, 'a') as f:
            f.write(block + '\n')
    stale = [p.name for p, t in want.items() if not p.exists() or p.read_text() != t]
    if not check:
        for p, t in want.items():
            if p.name in stale:
                p.write_text(t)
    msg = f'build_index: {len(models_v2)} v2 models ok' + (f', wrote {", ".join(stale)}' if stale and not check else '')
    return [], stale, msg


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--check', action='store_true', help='write nothing; exit 1 when the outputs are out of date')
    ap.add_argument('--summary', metavar='FILE', help='append the rendered table to FILE')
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
