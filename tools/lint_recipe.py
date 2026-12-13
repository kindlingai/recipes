#!/usr/bin/env python3
"""Lint recipes against the standard (template/, CONTRIBUTING.md "The recipe standard").

  python3 tools/lint_recipe.py [DIR ...] [--strict]

Without DIRs, every non-external, non-retired recipe. Any Dockerfile, any unsafe/unpinned recipe.toml entry (module,
script, names, weights.path, serve.trust_chat_template/tune/host, or unpinned HF refs), and any `--recipe <file>.toml`
CLI invocation in README.md/AGENTS.md/.env.example are always hard errors (`::error`, exit 1). Without --strict (the
mode CI runs until issue #2's conversions land), other findings print as `::warning` annotations and exit 0; --strict
prints `::error` annotations and exits 1.

Checks:
  required files   README.md, AGENTS.md, kindling.json, compose.yaml, .env.example, docs/card.png, .gitignore
                   (a folder listed in managed.json is generated: kindling.json and recipe.toml only; the Index
                   workflow draws its card after the merge)
  README           title line and card first; H2 order Results, Quickstart, What you need, Settings, Other sizes,
                   Help, Engine pin, License; extra H2 sections only between Settings and Other sizes; no
                   `--recipe <file>.toml` invocations (use a recipe directory such as `--recipe .`)
  recipe.toml      valid TOML, declarative-only (no module/script/names/weights.path or serve.trust_chat_template/
                   tune/host at top-level or under [profile.*]), and every HF ref pinned to a 40-char commit SHA
  compose          one service on the host network running a published engine image pinned by digest, the OpenAI API
                   on port 8100, no `build:` key; every ${VAR} it references is documented in .env.example
  no builds        no Dockerfile in the folder, no `build` object in kindling.json
  benchmarks       default config has standard decode keys (code, prose, structured; extra workloads in decode_extra),
                   cold prefill points (8K/32K/128K within max_context), concurrency points (1/2/4/8 within
                   max_concurrent), and Needle recall (when max_context >= 132072)
"""
import json
import re
import sys
import tomllib
from pathlib import Path

import managed

ROOT = Path(__file__).resolve().parent.parent

REQUIRED = ('README.md', 'AGENTS.md', 'kindling.json', 'compose.yaml', '.env.example', 'docs/card.png', '.gitignore')
REQUIRED_TESSERA = ('README.md', 'AGENTS.md', 'kindling.json', 'recipe.toml', '.env.example', 'docs/card.png', '.gitignore')
REQUIRED_MANAGED = ('kindling.json', 'recipe.toml')
H2_ORDER = ('Results', 'Quickstart', 'What you need', 'Settings', 'Other sizes', 'Help', 'Engine pin', 'License')
STD_DECODE = ('code', 'prose', 'structured')
STD_PREFILL = (8192, 32768, 131072)
STD_CONCURRENCY = (1, 2, 4, 8)
NEEDLE_MIN_CONTEXT = 131072 + 1000
DETECT_KEYS = ('image_size', 'latency_p50_ms', 'latency_p95_ms', 'inference_p50_ms', 'throughput_fps', 'detect_concurrency')
DIGEST = re.compile(r'@sha256:[0-9a-f]{40,}')
VAR = re.compile(r'\$(?!\$)\{([A-Za-z_][A-Za-z0-9_]*)(?::?[-=+?][^}]*)?\}')
RECIPE_FILE_ARG = re.compile(r'--recipe(?:=|\s+)\S+\.toml\b')
FORBIDDEN_RECIPE_KEYS = ('module', 'script', 'names')
FORBIDDEN_SERVE_KEYS = ('trust_chat_template', 'tune', 'host', 'script')
RECIPE_FILE_ARG_MSG = 'passes a .toml file to `--recipe` (`--recipe` expects a recipe directory such as `--recipe .`)'


def _is_pos_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0


def _is_pos_int(v):
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def _load_models():
    path = ROOT / 'models.json'
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _default_config(kindling):
    configs = kindling.get('configs') or []
    for c in configs:
        if isinstance(c, dict) and c.get('id') == kindling.get('default_config'):
            return c
    return configs[0] if configs and isinstance(configs[0], dict) else None


def _workload(rel, kindling, models):
    model = rel.split('/')[0]
    w = (models.get(model) or {}).get('workload')
    if w:
        return w
    cfg = _default_config(kindling) or {}
    if any(cfg.get(k) is not None for k in DETECT_KEYS):
        return 'detect'
    return 'llm'


def _check_detect_benchmarks(cfg, cid, add):
    if not _is_pos_int(cfg.get('image_size')):
        add('kindling.json', f'default config `{cid}` is missing positive integer `image_size` (e.g. 640)')
    if not _is_pos_num(cfg.get('latency_p50_ms')):
        add('kindling.json', f'default config `{cid}` is missing positive `latency_p50_ms`')
    if not _is_pos_num(cfg.get('throughput_fps')):
        add('kindling.json', f'default config `{cid}` is missing positive `throughput_fps`')
    for opt in ('latency_p95_ms', 'inference_p50_ms'):
        if opt in cfg and not _is_pos_num(cfg[opt]):
            add('kindling.json', f'default config `{cid}` `{opt}` must be a positive number')
    if 'detect_concurrency' in cfg:
        dc = cfg['detect_concurrency']
        if not isinstance(dc, list) or not dc:
            add('kindling.json', f'default config `{cid}` `detect_concurrency` must be a non-empty list')
        else:
            for item in dc:
                if not isinstance(item, dict) or not _is_pos_int(item.get('streams')) or not _is_pos_num(item.get('aggregate_fps')):
                    add('kindling.json', f'default config `{cid}` `detect_concurrency` entries need positive `streams` and `aggregate_fps`')
                    break
    qual = [q for q in (cfg.get('quality') or []) if isinstance(q, dict) and q.get('name') and q.get('value')]
    if not qual:
        add('kindling.json', f'default config `{cid}` quality has no accuracy or parity entry (e.g. COCO mAP / Ultralytics parity)')


def _check_benchmarks(rel, kindling, models, add):
    if kindling.get('status') in ('external', 'retired'):
        return
    cfg = _default_config(kindling)
    if not cfg:
        return
    cid = cfg.get('id', '(default)')
    if _workload(rel, kindling, models) == 'detect':
        _check_detect_benchmarks(cfg, cid, add)
        return

    decode = cfg.get('decode') if isinstance(cfg.get('decode'), dict) else {}
    missing_decode = [k for k in STD_DECODE if k not in decode]
    if missing_decode:
        add('kindling.json', f'default config `{cid}` decode is missing standard key(s): '
                             f'{", ".join(missing_decode)} (measure with gr8 bench/bench.py)')
    extra_decode = sorted(k for k in decode if k not in STD_DECODE)
    if extra_decode:
        add('kindling.json', f'default config `{cid}` decode has non-standard key(s): '
                             f'{", ".join(extra_decode)} (move extra workloads to decode_extra)')

    max_ctx = cfg.get('max_context') if isinstance(cfg.get('max_context'), int) else None
    expected_pf = [s for s in STD_PREFILL if not max_ctx or s + 1000 <= max_ctx]
    have_pf = {p.get('context') for p in (cfg.get('prefill') or []) if isinstance(p, dict)}
    missing_pf = [f'{s // 1024}K ({s})' for s in expected_pf if s not in have_pf]
    if missing_pf:
        add('kindling.json', f'default config `{cid}` prefill is missing standard cold point(s): '
                             f'{", ".join(missing_pf)}')

    max_conc = cfg.get('max_concurrent') if isinstance(cfg.get('max_concurrent'), int) else None
    expected_cc = [s for s in STD_CONCURRENCY if not max_conc or s <= max_conc]
    have_cc = {c.get('streams') for c in (cfg.get('concurrency') or []) if isinstance(c, dict)}
    missing_cc = [str(s) for s in expected_cc if s not in have_cc]
    if missing_cc:
        add('kindling.json', f'default config `{cid}` concurrency is missing standard stream count(s): '
                             f'{", ".join(missing_cc)}')

    if not max_ctx or max_ctx >= NEEDLE_MIN_CONTEXT:
        qual = cfg.get('quality') or []
        has_needle = any(isinstance(q, dict) and 'needle' in (q.get('name') or '').lower() for q in qual)
        if not has_needle:
            add('kindling.json', f'default config `{cid}` quality has no Needle recall entry '
                                 '(bench/bench.py default level runs 128K needle)')


def _check_recipe_table(table, prefix, add):
    if not isinstance(table, dict):
        return
    for key in FORBIDDEN_RECIPE_KEYS:
        if table.get(key) is not None:
            add('recipe.toml', f'sets `{prefix}{key}`; published recipes must stay declarative with no code or helper hooks')
    weights = table.get('weights')
    if isinstance(weights, dict):
        if weights.get('path') is not None:
            add('recipe.toml', f'sets `{prefix}weights.path`; published recipes must pin Hugging Face weights via `hf`')
        for where, ref in managed._hf_refs(weights, f'{prefix}weights.'):
            if not managed.HF_PIN.match(ref):
                add('recipe.toml', f'`{where}` ({ref!r}) is not pinned as `<owner>/<repo>@<40 hex commit>`')
    serve = table.get('serve')
    if isinstance(serve, dict):
        for key in FORBIDDEN_SERVE_KEYS:
            if key in serve:
                add('recipe.toml', f'sets `{prefix}serve.{key}`; leave `{key}` to explicit CLI flags')


def _check_recipe_toml(d, add):
    recipe = d / 'recipe.toml'
    if not recipe.is_file():
        return
    try:
        doc = tomllib.loads(recipe.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        add('recipe.toml', f'does not parse: {e}')
        return
    _check_recipe_table(doc, '', add)
    profiles = doc.get('profile')
    if isinstance(profiles, dict):
        for name, profile in profiles.items():
            _check_recipe_table(profile, f'profile.{name}.', add)


def is_hard_finding(file, msg):
    """Findings that fail CI even without --strict."""
    if Path(file).name.startswith('Dockerfile'):
        return True
    if file == 'recipe.toml' and not msg.startswith('missing ('):
        return True
    if msg == RECIPE_FILE_ARG_MSG:
        return True
    return False


def _managed():
    path = ROOT / 'managed.json'
    return managed.parse(path.read_text()) if path.exists() else {}


def findings_for(rel, models=None):
    """All findings for the recipe folder rel, as (file, message) pairs; empty when it meets the standard."""
    d = ROOT / rel
    out = []
    add = lambda f, m: out.append((f, m))
    if models is None:
        models = _load_models()

    kindling = {}
    if (d / 'kindling.json').is_file():
        try:
            kindling = json.loads((d / 'kindling.json').read_text())
        except (OSError, json.JSONDecodeError) as e:
            add('kindling.json', f'does not parse: {e}')

    required = REQUIRED_TESSERA if isinstance(kindling.get('tessera'), dict) else REQUIRED
    if rel in _managed():
        required = REQUIRED_MANAGED
    for name in required:
        f = d / name
        if not f.is_file() or (name == 'docs/card.png' and f.stat().st_size == 0):
            add(name, 'missing (the standard files are listed in template/)')

    if kindling.get('build') is not None:
        add('kindling.json', 'has a "build" object; the standard runs the published engine image, no local build')
    _check_benchmarks(rel, kindling, models, add)

    readme = (d / 'README.md')
    if readme.is_file():
        lines = readme.read_text().splitlines()
        while lines and not lines[0].strip():
            lines.pop(0)
        if not lines or not lines[0].startswith('# '):
            add('README.md', 'first line must be the `# <Model> <variant> on <count>× <hardware>` title')
        h2 = [l[3:].strip() for l in lines if l.startswith('## ')]
        card = readme.read_text().split('## ')[0]
        if 'docs/card.png' not in card:
            add('README.md', 'the card (![...](docs/card.png)) comes right after the title line, before Results')
        seen = 0
        s_idx = H2_ORDER.index('Settings')
        o_idx = H2_ORDER.index('Other sizes')
        for h in h2:
            if seen < len(H2_ORDER) and h == H2_ORDER[seen]:
                seen += 1
            elif not (s_idx < seen <= o_idx) and h not in H2_ORDER:
                add('README.md', f'unexpected H2 section `{h}`; recipe-specific sections go between Settings and '
                                 'Other sizes')
        if seen < len(H2_ORDER):
            add('README.md', 'missing or out-of-order H2 sections, expected order: ' + ', '.join(H2_ORDER))

    compose = (d / 'compose.yaml')
    if compose.is_file():
        text = compose.read_text()
        if not re.search(r'^\s*network_mode:\s*host\s*$', text, re.M):
            add('compose.yaml', 'must run with `network_mode: host` (the OpenAI API is a host port, 8100)')
        images = re.findall(r'^\s*image:\s*(.+?)\s*$', text, re.M)
        if not images:
            add('compose.yaml', 'no image: line; the engine runs as a published image, pinned by digest')
        for img in images:
            if not DIGEST.search(img):
                add('compose.yaml', f'image `{img}` is not pinned by digest (`...@sha256:<digest>`)')
            if re.search(r':latest($|@)', img):
                add('compose.yaml', f'image `{img}` uses the `latest` tag')
        if re.search(r'^\s*build\s*:', text, re.M):
            add('compose.yaml', 'has a `build:` key; the standard runs the published engine image, no local build')
        if '8100' not in text:
            add('compose.yaml', 'does not mention the OpenAI API port 8100 (say where it serves, even in a comment)')
        env = (d / '.env.example')
        if env.is_file():
            envtext = env.read_text()
            for var in sorted(set(VAR.findall(text))):
                if not re.search(r'\b' + re.escape(var) + r'\b', envtext):
                    add('.env.example', f'documents nothing about `{var}`, which compose.yaml references')

    _check_recipe_toml(d, add)
    for doc_name in ('README.md', 'AGENTS.md', '.env.example'):
        doc_path = d / doc_name
        if doc_path.is_file() and RECIPE_FILE_ARG.search(doc_path.read_text()):
            add(doc_name, RECIPE_FILE_ARG_MSG)

    for df in sorted(p for p in d.rglob('Dockerfile*') if p.is_file()):
        add(df.relative_to(d).as_posix(),
            'present; recipe images are retired — run a published engine image, no local build')

    return out


def recipes():
    out = {}
    for f in sorted(ROOT.glob('*/*/*/*/kindling.json')):
        rel = f.parent.relative_to(ROOT).as_posix()
        try:
            k = json.loads(f.read_text())
        except json.JSONDecodeError:
            k = {}
        if k.get('status') not in ('external', 'retired'):
            out[rel] = k
    return out


def main():
    args = [a for a in sys.argv[1:]]
    strict = '--strict' in args
    dirs = [a for a in args if not a.startswith('--')]
    for a in args:
        if a.startswith('--') and a != '--strict':
            raise SystemExit(f'lint_recipe: unknown option {a}')
    if not dirs:
        dirs = sorted(recipes())

    models = _load_models()
    total = 0
    hard_errors = 0
    for rel in dirs:
        kf = ROOT / rel / 'kindling.json'
        if not kf.is_file():
            raise SystemExit(f'lint_recipe: {rel} has no kindling.json')
        try:
            status = json.loads(kf.read_text()).get('status')
        except (OSError, json.JSONDecodeError):
            status = None
        if status in ('external', 'retired'):
            print(f'lint: {rel}: skipped ({status})')
            continue
        found = findings_for(rel, models=models)
        total += len(found)
        for f, msg in found:
            is_hard = is_hard_finding(f, msg)
            tag = 'error' if (strict or is_hard) else 'warning'
            print(f'::{tag} file={rel}/{f}::{msg}')
            if is_hard:
                hard_errors += 1
        state = 'ok' if not found else f'{len(found)} finding(s)'
        print(f'lint: {rel}: {state}')

    if not total:
        print(f'lint: {len(dirs)} recipe(s), all meet the standard')
    if hard_errors or (strict and total):
        sys.exit(1)


if __name__ == '__main__':
    main()
