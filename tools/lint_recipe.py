#!/usr/bin/env python3
"""Lint recipes against the standard (template/, CONTRIBUTING.md "The recipe standard").

  python3 tools/lint_recipe.py [DIR ...] [--strict] [--cli-json FILE | --tesserax BIN]
  python3 tools/lint_recipe.py --vectors DIR [--cli-json FILE | --tesserax BIN]

The [serve] keys and [weights.extra] companions a shared recipe may set come from tessera's cli.json (tools/vocab.py:
`BIN --cli-json`, a cli.json file, or the pinned tools/tessera-cli.json); this file keeps only the value rules for the
keys tessera value-checks (recipe.remote_checked). --vectors DIR runs the recipe.toml checks over the cli repo's shared
tests/recipe_vectors: every ok/*.toml must pass, and every bad/*.toml must fail unless managed.txt lists it as one only
managed readers (the cli, the portal) reject. It prints one line per vector.

Without DIRs, every non-external, non-retired recipe. Any Dockerfile, any unsafe/unpinned recipe.toml entry (module,
script, names, weights.path, disallowed [serve] flags, unpinned HF refs, or invalid peer-to-peer magnet URIs), any `--recipe <file>.toml`
CLI invocation in README.md/AGENTS.md/.env.example, and any mismatched 4-segment `cd` path in README.md are always
hard errors (`::error`, exit 1). Without --strict (the mode CI runs until issue #2's conversions land), other findings
print as `::warning` annotations and exit 0; --strict prints `::error` annotations and exits 1.

Checks:
  required files   README.md, AGENTS.md, kindling.json, compose.yaml, .env.example, docs/card.png, .gitignore
                   (a folder listed in managed.json is generated: kindling.json and recipe.toml only; the Index
                   workflow draws its card after the merge)
  README           title line and card first; H2 order Results, Quickstart, What you need, Settings, Other sizes,
                   Help, Engine pin, License; extra H2 sections only between Settings and Other sizes; no
                   `--recipe <file>.toml` invocations (use a recipe directory such as `--recipe .`)
  recipe.toml      valid TOML, declarative-only (no module/script/names/weights.path at top-level or under
                   [profile.*]), [serve] keys and [weights.extra]/extra_magnets companions that tessera's cli.json
                   allows, tessera's value rules for draft/vision_path/kv_store and the live knobs, tessera's live
                   companion rules (base and each profile), a default_profile that names a profile, every HF ref pinned
                   to a 40-char commit SHA, and every peer-to-peer magnet URI (`magnet`, `extra_magnets`) valid with a
                   pinned info-hash
  compose          one service on the host network running a published engine image pinned by digest, the OpenAI API
                   on port 8100, no `build:` key; every ${VAR} it references is documented in .env.example
  no builds        no Dockerfile in the folder, no `build` object in kindling.json
  benchmarks       default config has standard decode keys (code, prose, structured; extra workloads in decode_extra),
                   cold prefill points (8K/32K/128K within max_context), concurrency points (1/2/4/8 within
                   max_concurrent), and Needle recall (when max_context >= 132072)
"""
import argparse
import json
import math
import re
import sys
import tomllib
from pathlib import Path

import managed
import vocab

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
IMAGE_KEYS = ('image_steps', 'image_latency_p50_s', 'image_latency_p95_s', 'denoise_step_ms', 'text_encode_ms', 'denoise_ms', 'vae_decode_ms')
DECIDE_KEYS = ('decisions_per_sec', 'decide_concurrency')
LIVE_KEYS = ('first_audio_p50_ms', 'first_audio_p95_ms')
DIGEST = re.compile(r'@sha256:[0-9a-f]{40,}')
VAR = re.compile(r'\$(?!\$)\{([A-Za-z_][A-Za-z0-9_]*)(?::?[-=+?][^}]*)?\}')
RECIPE_FILE_ARG = re.compile(r'--recipe(?:=|[ \t]+)\S+\.toml\b')
RECIPE_FILE_NEGATION = re.compile(
    r'\b(?:do\s+not|don\'t|never|avoid|instead\s+of|rather\s+than)\b'
    r'|\bnot(?:\s+(?:to\s+)?(?:pass|use|run|invoke))?[\s`\'"]*(?:tesserax\s+)?$',
    re.I,
)
FENCE_OPEN = re.compile(r'^(`{3,}|~{3,})')
README_CD_PATH = re.compile(r'^\s*cd[ \t]+(?:recipes/)?([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/?(?:[ \t]|$)')
FORBIDDEN_RECIPE_KEYS = ('module', 'script', 'names')
LIVE_COMPONENT = re.compile(r'\A[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z')
U32_MAX = (1 << 32) - 1
VISION_PATH_VALUES = frozenset({'auto', 'off', 'none'})
RECIPE_FILE_ARG_MSG = (
    'passes a .toml file to `--recipe` (use a recipe directory such as `--recipe .` '
    'so it works on all tesserax versions)'
)
WRONG_CD_PREFIX = 'Quickstart `cd '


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
    if any(cfg.get(k) is not None for k in IMAGE_KEYS):
        return 'image'
    if any(cfg.get(k) is not None for k in DECIDE_KEYS):
        return 'decide'
    if any(cfg.get(k) is not None for k in LIVE_KEYS):
        return 'live'
    if any(cfg.get(k) is not None for k in DETECT_KEYS):
        return 'detect'
    return 'llm'


def _check_image_benchmarks(cfg, cid, add):
    if not _is_pos_int(cfg.get('image_size')):
        add('kindling.json', f'default config `{cid}` is missing positive integer `image_size` (e.g. 1024)')
    if not _is_pos_num(cfg.get('image_latency_p50_s')) and not _is_pos_num(cfg.get('latency_p50_ms')):
        add('kindling.json', f'default config `{cid}` is missing positive `image_latency_p50_s` (or `latency_p50_ms`)')
    if 'image_steps' in cfg and not _is_pos_int(cfg['image_steps']):
        add('kindling.json', f'default config `{cid}` `image_steps` must be a positive integer')
    for opt in ('image_latency_p50_s', 'image_latency_p95_s', 'denoise_step_ms', 'text_encode_ms', 'denoise_ms',
                'vae_decode_ms', 'latency_p50_ms', 'latency_p95_ms'):
        if opt in cfg and not _is_pos_num(cfg[opt]):
            add('kindling.json', f'default config `{cid}` `{opt}` must be a positive number')
    qual = [q for q in (cfg.get('quality') or []) if isinstance(q, dict) and q.get('name') and q.get('value')]
    if not qual:
        add('kindling.json', f'default config `{cid}` quality has no accuracy or parity entry (e.g. BF16 cosine / PSNR parity)')


def _check_live_benchmarks(cfg, cid, add):
    if not _is_pos_num(cfg.get('first_audio_p50_ms')):
        add('kindling.json', f'default config `{cid}` is missing positive `first_audio_p50_ms` (voice to first reply audio)')
    if 'first_audio_p95_ms' in cfg and not _is_pos_num(cfg['first_audio_p95_ms']):
        add('kindling.json', f'default config `{cid}` `first_audio_p95_ms` must be a positive number')
    qual = [q for q in (cfg.get('quality') or []) if isinstance(q, dict) and q.get('name') and q.get('value')]
    if not qual:
        add('kindling.json', f'default config `{cid}` quality has no accuracy or parity entry (e.g. transcript match vs standalone ASR)')


def _check_decide_benchmarks(cfg, cid, add):
    if not _is_pos_num(cfg.get('decisions_per_sec')) and not _is_pos_num(cfg.get('latency_p50_ms')):
        add('kindling.json', f'default config `{cid}` is missing positive `decisions_per_sec` (or `latency_p50_ms`)')
    for opt in ('decisions_per_sec', 'latency_p50_ms', 'latency_p95_ms'):
        if opt in cfg and not _is_pos_num(cfg[opt]):
            add('kindling.json', f'default config `{cid}` `{opt}` must be a positive number')
    if 'decide_concurrency' in cfg:
        dc = cfg['decide_concurrency']
        if not isinstance(dc, list) or not dc:
            add('kindling.json', f'default config `{cid}` `decide_concurrency` must be a non-empty list')
        else:
            for item in dc:
                if not isinstance(item, dict) or not _is_pos_int(item.get('streams')) or not _is_pos_num(item.get('aggregate_dps')):
                    add('kindling.json', f'default config `{cid}` `decide_concurrency` entries need positive `streams` and `aggregate_dps`')
                    break
    qual = [q for q in (cfg.get('quality') or []) if isinstance(q, dict) and q.get('name') and q.get('value')]
    if not qual:
        add('kindling.json', f'default config `{cid}` quality has no accuracy or parity entry (e.g. BF16 argmax / KL parity)')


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
    workload = _workload(rel, kindling, models)
    if workload == 'detect':
        _check_detect_benchmarks(cfg, cid, add)
        return
    if workload == 'image':
        _check_image_benchmarks(cfg, cid, add)
        return
    if workload == 'decide':
        _check_decide_benchmarks(cfg, cid, add)
        return
    if workload == 'live':
        _check_live_benchmarks(cfg, cid, add)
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


# Value rules for the [serve] keys tessera value-checks in a shared recipe (cli.json recipe.remote_checked), as in
# tessera frontend/recipe/src/lib.rs safe_serve_entry and live.rs knob. Which keys exist comes from cli.json; a
# value-checked key with no rule here is a finding until one is added (test_recipe_vectors.py checks the coverage).

def _kv_bytes(s):
    """tessera kv parse_bytes: a positive N with a M, G or T suffix."""
    s = s.strip()
    num, unit = s[:-1], s[-1:]
    if unit not in ('M', 'G', 'T') or not num or num != num.strip() or '_' in num:
        return False
    try:
        n = float(num)
    except ValueError:
        return False
    return math.isfinite(n) and n > 0


def _kv_ram_tier(entry):
    """tessera kv parse_tier + build_store + resolve_cache, true only for a valid RAM tier."""
    parts = entry.split(',')
    if parts[0].strip() not in ('ram:', 'mem:'):
        return False  # ssd: and remote: tiers are not RAM; anything else does not parse
    sized = False
    for kv in parts[1:]:
        kv = kv.strip()
        if not kv:
            continue
        k, eq, v = kv.partition('=')
        k, v = k.strip(), v.strip()
        if not eq:
            return False
        if k == 'size':
            if not _kv_bytes(v):
                return False
            sized = True
        elif k == 'keep':
            if v not in ('system', 'sessions', 'all'):
                return False
        elif k == 'name':
            if not v:
                return False
        elif k in ('persist', 'spare_ram_cache'):
            if v in ('on', 'true'):
                return False  # persist is for ssd:, and a ram: store cannot attach a spare_ram cache
            if v not in ('off', 'false'):
                return False
        elif k == 'spare_ram_floor':
            if not _kv_bytes(v):
                return False
        else:
            return False  # cache=, group=, cap=, weight= cannot apply to a ram: store; others are unknown
    return sized


def _kv_cache(entry):
    """tessera kv parse_cache: cache:NAME,kind=spare_ram[,floor=N]."""
    parts = entry.split(',')
    if not parts[0].strip()[len('cache:'):].strip():
        return False
    kind = None
    for kv in parts[1:]:
        k, eq, v = kv.partition('=')
        if not eq:
            return False
        k, v = k.strip(), v.strip()
        if k == 'kind':
            kind = v
        elif k != 'floor' or not _kv_bytes(v):
            return False
    return kind == 'spare_ram'


def _kv_store_item(raw):
    """tessera safe_kv_store for one string: not @FILE, and KvConfig::parse gives only RAM tiers."""
    if not isinstance(raw, str) or raw.lstrip().startswith('@'):
        return False
    disabled = tiers = False
    for entry in raw.strip().split(';'):
        entry = entry.strip()
        if not entry:
            continue
        if entry in ('none', 'off'):
            disabled = True
        elif entry.startswith('cache:'):
            if not _kv_cache(entry):
                return False
        elif _kv_ram_tier(entry):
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
    return lambda v: isinstance(v, int) and not isinstance(v, bool) and lo <= v <= U32_MAX


_component = (lambda v: isinstance(v, str) and bool(LIVE_COMPONENT.match(v)),
              'invalid manifest name {val!r}; must be a single path component')
_positive = (_int_in(1), f'{{val!r}}; must be a positive integer (1..={U32_MAX})')
CHECKED_SERVE = {
    'draft': (lambda v: v is False or v == 'auto',
              'non-keyword value {val!r}; use `"auto"` (the bundled drafter) or `false` '
              '(pin a drafter repo under `[weights].extra`)'),
    'vision_path': (lambda v: v is False or (isinstance(v, str) and v in VISION_PATH_VALUES),
                    'non-keyword value {val!r}; use `"auto"`, `"off"`, `"none"` or `false` '
                    '(pin extra repos under `[weights].extra`)'),
    'kv_store': (_kv_store_ok, '{val!r}; published recipes only allow `false`, `off`, `none`, or `ram:`/`mem:` tiers'),
    'asr_manifest': _component,
    'tts_manifest': _component,
    'asr_batch': _positive,
    'tts_slots': _positive,
    'tts_context': _positive,
    'live_tts_ahead_ms': (_int_in(0), f'{{val!r}}; must be a non-negative integer (0..={U32_MAX})'),
    'asr_priority': (lambda v: isinstance(v, bool), '{val!r}; must be a boolean'),
}

_VOCAB = None


def engine_vocab():
    """The engine vocabulary lint checks against (set by main(); the pinned cli.json otherwise)."""
    global _VOCAB
    if _VOCAB is None:
        _VOCAB = vocab.load()
    return _VOCAB


def set_engine_vocab(v):
    global _VOCAB
    _VOCAB = v


def _update_fence(fence, stripped):
    if fence is None:
        m = FENCE_OPEN.match(stripped)
        if m:
            tok = m.group(1)
            # CommonMark: backtick info strings cannot contain backticks.
            if tok[0] == '`' and '`' in stripped[len(tok):]:
                return None, False
            return (tok[0], len(tok)), True
        return None, False
    ch, n = fence
    if stripped.startswith(ch * n) and stripped.rstrip().strip(ch) == '':
        return None, True
    return fence, False


def _has_recipe_file_arg(text, doc_name):
    fence = None
    is_md = doc_name.endswith('.md')
    for line in text.splitlines():
        if is_md:
            fence, toggled = _update_fence(fence, line.lstrip())
            if toggled:
                continue
        for m in RECIPE_FILE_ARG.finditer(line):
            if not is_md or fence is not None:
                return True
            clause = re.split(r'[.!?;](?:\s|$)', line[:m.start()])[-1]
            if not RECIPE_FILE_NEGATION.search(clause):
                return True
    return False


def _check_readme_cd(rel, text, add):
    fence = None
    for line in text.splitlines():
        fence, toggled = _update_fence(fence, line.lstrip())
        if toggled:
            continue
        if fence is None:
            continue
        m = README_CD_PATH.match(line)
        if m and m.group(1) != rel:
            add('README.md', f'{WRONG_CD_PREFIX}{m.group(1)}` does not match this recipe folder `{rel}`')


def _check_weights_table(weights, prefix, add):
    if not isinstance(weights, dict):
        add('recipe.toml', f'`{prefix}weights` must be a TOML table')
        return
    if weights.get('path') is not None:
        add('recipe.toml', f'sets `{prefix}weights.path`; published recipes must pin weights via `hf` or peer-to-peer `magnet`')
    if 'hf' in weights:
        ref = weights['hf']
        if not isinstance(ref, str) or not managed.HF_PIN.match(ref):
            add('recipe.toml', f'`{prefix}weights.hf` ({ref!r}) is not pinned as `<owner>/<repo>@<40 hex commit>`')
    companions = engine_vocab().serve_extra

    def companion(table, k):
        if k.replace('-', '_') not in companions:
            add('recipe.toml', f'`{prefix}weights.{table}.{k}` is not a companion tesserax accepts in a shared recipe '
                               f'({", ".join(sorted(companions))})')

    if 'extra' in weights:
        extra = weights['extra']
        if not isinstance(extra, dict):
            add('recipe.toml', f'`{prefix}weights.extra` must be a table mapping component names to pinned Hugging Face repos')
        else:
            for k, ref in sorted(extra.items()):
                companion('extra', k)
                if not isinstance(ref, str) or not managed.HF_PIN.match(ref):
                    add('recipe.toml', f'`{prefix}weights.extra.{k}` ({ref!r}) is not pinned as `<owner>/<repo>@<40 hex commit>`')
    if 'magnet' in weights:
        mag = weights['magnet']
        if not isinstance(mag, str) or not managed.MAGNET_URI.match(mag):
            add('recipe.toml', f'`{prefix}weights.magnet` ({mag!r}) is not a valid peer-to-peer magnet URI')
    if 'revision' in weights:
        rev = weights['revision']
        if not isinstance(rev, str) or not managed.REVISION_PIN.match(rev):
            add('recipe.toml', f'`{prefix}weights.revision` ({rev!r}) must be a non-empty revision pin matching `^[A-Za-z0-9._/-]+$`')
    if 'extra_magnets' in weights:
        extra_mags = weights['extra_magnets']
        if not isinstance(extra_mags, dict):
            add('recipe.toml', f'`{prefix}weights.extra_magnets` must be a table mapping component names to peer-to-peer magnet URIs')
        else:
            for k, mag in sorted(extra_mags.items()):
                if not managed.EXTRA_KEY.match(k):
                    add('recipe.toml', f'`{prefix}weights.extra_magnets.{k}` has invalid key name {k!r}')
                else:
                    companion('extra_magnets', k)
                if not isinstance(mag, str) or not managed.MAGNET_URI.match(mag):
                    add('recipe.toml', f'`{prefix}weights.extra_magnets.{k}` ({mag!r}) is not a valid peer-to-peer magnet URI')


def _check_recipe_table(table, prefix, add):
    if not isinstance(table, dict):
        return
    for key in FORBIDDEN_RECIPE_KEYS:
        if table.get(key) is not None:
            add('recipe.toml', f'sets `{prefix}{key}`; published recipes must stay declarative with no code or helper hooks')
    if 'weights' in table:
        _check_weights_table(table['weights'], prefix, add)
    serve = table.get('serve')
    if isinstance(serve, dict):
        v = engine_vocab()
        for key, val in serve.items():
            norm = key.replace('-', '_')
            if norm in v.serve_checked:
                rule = CHECKED_SERVE.get(norm)
                if rule is None:
                    add('recipe.toml', f'sets `{prefix}serve.{key}`, whose value tesserax checks, and lint_recipe.py has no '
                                       'rule for it yet (add one to CHECKED_SERVE)')
                elif not rule[0](val):
                    add('recipe.toml', f'sets `{prefix}serve.{key}` to ' + rule[1].format(val=val))
            elif norm not in v.serve_allow:
                add('recipe.toml', f'sets disallowed `{prefix}serve.{key}`; leave host/path/network/code flags to explicit CLI flags')


def recipe_toml_findings(text):
    """The recipe.toml findings for one recipe.toml text, as messages; empty when it is safe to publish."""
    out = []
    _check_recipe_text(text, lambda _f, m: out.append(m))
    return out


def _check_recipe_toml(d, add):
    recipe = d / 'recipe.toml'
    if not recipe.is_file():
        return
    try:
        text = recipe.read_text()
    except OSError as e:
        add('recipe.toml', f'does not parse: {e}')
        return
    _check_recipe_text(text, add)


def _check_recipe_text(text, add):
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        add('recipe.toml', f'does not parse: {e}')
        return
    _check_recipe_table(doc, '', add)
    profiles = doc.get('profile')
    if isinstance(profiles, dict):
        for name, profile in profiles.items():
            _check_recipe_table(profile, f'profile.{name}.', add)
    base_weights = doc.get('weights') if isinstance(doc.get('weights'), dict) else {}
    has_base_source = 'hf' in base_weights or 'magnet' in base_weights
    if not has_base_source and base_weights.get('path') is None:
        profile_dicts = [p for p in profiles.values() if isinstance(p, dict)] if isinstance(profiles, dict) else []
        all_profiles_have_source = bool(profile_dicts) and all(
            isinstance(p.get('weights'), dict) and ('hf' in p['weights'] or 'magnet' in p['weights'])
            for p in profile_dicts
        )
        if not all_profiles_have_source:
            add('recipe.toml', 'missing weight source: specify `weights.hf` and/or peer-to-peer `weights.magnet`')
    profile_dicts = {n: p for n, p in profiles.items() if isinstance(p, dict)} if isinstance(profiles, dict) else {}
    default = doc.get('default_profile')
    if default is not None and default not in profile_dicts:
        add('recipe.toml', f'`default_profile` {default!r} names no [profile.*] table '
                           f'({", ".join(sorted(profile_dicts)) or "there are none"})')
    for label, serve, extra in _flat_recipes(doc, profile_dicts):
        why = _live_problem(serve, extra)
        if why:
            add('recipe.toml', f'{label}: {why}')


# Cross-field rules for live companions, as in tessera frontend/recipe/src/live.rs check(), run on the base recipe and
# on each profile applied onto it.
LIVE_ASR_KNOBS = ('asr_manifest', 'asr_batch', 'asr_priority')
LIVE_TTS_KNOBS = ('tts_manifest', 'tts_slots', 'tts_context', 'live_tts_ahead_ms')
LIVE_SPEECH_KNOBS = ('voc_strides', 'codec_path')
LIVE_PIN_PART = re.compile(r'\A[A-Za-z0-9._-]*[A-Za-z0-9_-][A-Za-z0-9._-]*\Z')


def _live_pin(spec):
    """tessera live::pin: owner/name@<40 hex>, with no path steps."""
    if not isinstance(spec, str) or '@' not in spec:
        return False
    repo, commit = spec.split('@', 1)
    owner, slash, name = repo.partition('/')
    return (bool(slash) and len(commit) == 40 and all(c in '0123456789abcdefABCDEF' for c in commit)
            and bool(LIVE_PIN_PART.match(owner)) and bool(LIVE_PIN_PART.match(name)))


def _flat_recipes(doc, profiles):
    """(label, serve, weights.extra) for the base recipe and each profile applied onto it (tessera profile::apply)."""
    def table(t, key):
        v = t.get(key) if isinstance(t, dict) else None
        return v if isinstance(v, dict) else {}

    base_serve, base_extra = table(doc, 'serve'), table(table(doc, 'weights'), 'extra')
    yield 'recipe', base_serve, base_extra
    for name, prof in profiles.items():
        serve = dict(base_serve)
        unset = prof.get('unset')
        for key in unset if isinstance(unset, list) else []:
            if isinstance(key, str):
                serve.pop(key, None)
                serve.pop(key.replace('-', '_'), None)
        serve.update(table(prof, 'serve'))
        yield f'profile.{name}', serve, {**base_extra, **table(table(prof, 'weights'), 'extra')}


def _live_problem(serve, extra):
    """Why tesserax refuses this flat recipe's live settings, or None."""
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
        return 'a live recipe needs a `[weights.extra]` asr companion'
    for k, spec in extra.items():
        if k.replace('-', '_') in ('asr', 'tts', 'vad') and not _live_pin(spec):
            return f'live companion `weights.extra.{k}` is not `owner/name@<40 hex commit>`'
    if 'tts' not in extra_keys and (has(LIVE_TTS_KNOBS) or has(LIVE_SPEECH_KNOBS) or extra_keys & set(LIVE_SPEECH_KNOBS)):
        return 'live speech options (tts_* knobs, voc_strides, codec_path) need a `[weights.extra]` tts companion'
    return None


def is_hard_finding(file, msg):
    """Findings that fail CI even without --strict."""
    if Path(file).name.startswith('Dockerfile'):
        return True
    if file == 'recipe.toml' and not msg.startswith('missing ('):
        return True
    if msg == RECIPE_FILE_ARG_MSG:
        return True
    if file == 'README.md' and msg.startswith(WRONG_CD_PREFIX):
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
    if readme.is_file():
        _check_readme_cd(rel, readme.read_text(), add)
    for doc_name in ('README.md', 'AGENTS.md', '.env.example'):
        doc_path = d / doc_name
        if doc_path.is_file() and _has_recipe_file_arg(doc_path.read_text(), doc_name):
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


def _managed_only(base):
    """bad/ vectors only managed readers (the cli, the portal) reject, from managed.txt; None when it is absent."""
    path = base / 'managed.txt'
    if not path.is_file():
        return None
    names = (line.split('#', 1)[0].strip() for line in path.read_text().splitlines())
    return {n.removeprefix('bad/') for n in names if n}


def vector_results(vectors_dir):
    """(name, want, findings) per vector under a recipe_vectors folder. want is 'ok' (lint must accept), 'bad' (lint
    must reject), or 'managed' (a bad vector only managed readers reject, listed in managed.txt, or every bad vector
    when an older cli tag has no managed.txt)."""
    base = Path(vectors_dir)
    managed_only = _managed_only(base)
    out = []
    for kind in ('ok', 'bad'):
        for f in sorted((base / kind).glob('*.toml')):
            want = kind if kind == 'ok' or (managed_only is not None and f.name not in managed_only) else 'managed'
            out.append((f'{kind}/{f.name}', want, recipe_toml_findings(f.read_text(errors='replace'))))
    return out


def lint_vectors(vectors_dir):
    """Print one line per vector; exit 1 when lint disagrees with a vector, or there are none."""
    results = vector_results(vectors_dir)
    if not results:
        sys.exit(f'lint_recipe: no ok/*.toml or bad/*.toml under {vectors_dir}')
    listed = _managed_only(Path(vectors_dir)) is not None
    if not listed:
        print(f'::notice::{vectors_dir} has no managed.txt (a cli tag before it existed): checking ok/ vectors only')
    wrong = 0
    for name, want, found in results:
        if want == 'ok' and found:
            wrong += 1
            print(f'::error file={name}::lint rejects a vector the engine accepts: {found[0]}')
        elif want == 'bad' and not found:
            wrong += 1
            print(f'::error file={name}::lint accepts a vector the engine rejects (or list it in managed.txt if only '
                  'managed readers reject it)')
        else:
            state = 'rejected' if found else 'accepted'
            print(f'vectors: {name}: {state}' + (' (managed readers only)' if want == 'managed' and listed else ''))
    print(f'vectors: {len(results)} vector(s), {wrong} wrong')
    if wrong:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dirs', nargs='*', metavar='DIR', help='recipe folders (default: every non-external, non-retired recipe)')
    ap.add_argument('--strict', action='store_true', help='every finding is an error')
    ap.add_argument('--vectors', metavar='DIR', help="lint the cli repo's tests/recipe_vectors instead of recipes")
    vocab.add_arguments(ap)
    args = ap.parse_args()
    set_engine_vocab(vocab.from_args(args, 'lint_recipe'))
    if args.vectors:
        lint_vectors(args.vectors)
        return
    strict = args.strict
    dirs = args.dirs or sorted(recipes())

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
