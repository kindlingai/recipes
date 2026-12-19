#!/usr/bin/env python3
"""The engine's vocabulary (workloads, backends, recipe serve keys and companion weights), read from tessera's cli.json.

  python3 tools/vocab.py                          print the vocabulary the tools read
  python3 tools/vocab.py --tesserax BIN --check   exit 1 when tools/tessera-cli.json differs from `BIN --cli-json`
  python3 tools/vocab.py --tesserax BIN --write   refresh tools/tessera-cli.json from `BIN --cli-json`

Tessera owns these lists (`tesserax --cli-json`, committed in tessera as frontend/cli/cli.json and attached to every
release). The tools here keep no copy of their own: they ask a tesserax binary when given one (--tesserax BIN or
$TESSERAX), read a cli.json when given one (--cli-json FILE or $TESSERAX_CLI_JSON), and otherwise read
tools/tessera-cli.json, the release asset at the tag .github/actions/tesserax pins. CI runs --check against that pinned
binary, so the copy cannot go stale.
"""
import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PINNED = ROOT / 'tools' / 'tessera-cli.json'
MIN_SCHEMA = 1


class VocabError(Exception):
    pass


@dataclass(frozen=True)
class Vocab:
    source: str
    workloads: frozenset
    backends: tuple
    serve_allow: frozenset
    serve_checked: frozenset
    serve_extra: frozenset

    @property
    def serve_keys(self):
        """Every [serve] key a shared recipe may set: unconditionally allowed, or allowed with a checked value."""
        return self.serve_allow | self.serve_checked


def _str_list(doc, *path):
    node = doc
    for p in path:
        node = node.get(p) if isinstance(node, dict) else None
    if not isinstance(node, list) or not all(isinstance(x, str) for x in node):
        raise VocabError(f'{".".join(path)} is not a list of strings')
    return node


def parse(doc, source):
    """A Vocab from a parsed cli.json document."""
    if not isinstance(doc, dict):
        raise VocabError(f'{source}: not a JSON object')
    schema = doc.get('schema')
    if not isinstance(schema, int) or isinstance(schema, bool) or schema < MIN_SCHEMA:
        raise VocabError(f'{source}: cli.json schema {schema!r} predates schema {MIN_SCHEMA} '
                         '(routes, backends and recipe arrived in tesserax 0.8.10)')
    routes = doc.get('routes')
    if not isinstance(routes, list) or not all(isinstance(r, dict) for r in routes):
        raise VocabError(f'{source}: routes is not a list of objects')
    workloads = frozenset(r['workload'] for r in routes if isinstance(r.get('workload'), str) and r['workload'])
    if not workloads:
        raise VocabError(f'{source}: no route declares a workload')
    try:
        return Vocab(
            source=source,
            workloads=workloads,
            backends=tuple(_str_list(doc, 'backends')),
            serve_allow=frozenset(_str_list(doc, 'recipe', 'remote_allow')),
            serve_checked=frozenset(_str_list(doc, 'recipe', 'remote_checked')),
            serve_extra=frozenset(_str_list(doc, 'recipe', 'remote_extra')),
        )
    except VocabError as e:
        raise VocabError(f'{source}: {e}') from None


def cli_json_from_binary(tesserax):
    """The text `tesserax --cli-json` prints."""
    try:
        proc = subprocess.run([str(tesserax), '--cli-json'], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise VocabError(f'{tesserax} --cli-json: {e}') from None
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()
        raise VocabError(f'{tesserax} --cli-json: exit {proc.returncode}' + (f': {detail[-1]}' if detail else ''))
    return proc.stdout


def _decode(text, source):
    try:
        return json.loads(text)
    except ValueError as e:
        raise VocabError(f'{source}: not JSON: {e}') from None


def load(cli_json=None, tesserax=None):
    """The vocabulary from a tesserax binary, else a cli.json file, else the environment, else the pinned copy."""
    tesserax = tesserax or (None if cli_json else os.environ.get('TESSERAX'))
    cli_json = cli_json or (None if tesserax else os.environ.get('TESSERAX_CLI_JSON'))
    if tesserax:
        source = f'{tesserax} --cli-json'
        return parse(_decode(cli_json_from_binary(tesserax), source), source)
    path = Path(cli_json) if cli_json else PINNED
    try:
        text = path.read_text()
    except OSError as e:
        raise VocabError(f'{path}: {e}') from None
    return parse(_decode(text, str(path)), str(path))


def add_arguments(ap):
    """--cli-json and --tesserax, shared by build_index.py and lint_recipe.py."""
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--cli-json', metavar='FILE',
                   help=f'read the engine vocabulary from this cli.json (default: $TESSERAX_CLI_JSON, then '
                        f'{PINNED.relative_to(ROOT)})')
    g.add_argument('--tesserax', metavar='BIN', help='read the engine vocabulary from `BIN --cli-json` (default: $TESSERAX)')


def from_args(args, prog):
    try:
        return load(cli_json=args.cli_json, tesserax=args.tesserax)
    except VocabError as e:
        sys.exit(f'{prog}: {e}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    add_arguments(ap)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help=f'exit 1 when {PINNED.name} differs from --tesserax')
    mode.add_argument('--write', action='store_true', help=f'write {PINNED.name} from --tesserax')
    args = ap.parse_args()
    if args.check or args.write:
        bin_ = args.tesserax or os.environ.get('TESSERAX')
        if not bin_:
            sys.exit('vocab: --check and --write need --tesserax BIN (or $TESSERAX)')
        try:
            text = cli_json_from_binary(bin_)
            parse(_decode(text, f'{bin_} --cli-json'), f'{bin_} --cli-json')
        except VocabError as e:
            sys.exit(f'vocab: {e}')
        have = PINNED.read_text() if PINNED.exists() else None
        if args.write:
            if have != text:
                PINNED.write_text(text)
            print(f'vocab: {PINNED.relative_to(ROOT)} ' + ('unchanged' if have == text else 'written'))
            return
        if have is None or _decode(have, str(PINNED)) != _decode(text, bin_):
            sys.exit(f'vocab: {PINNED.relative_to(ROOT)} is stale against {bin_} --cli-json '
                     f'(run python3 tools/vocab.py --tesserax {bin_} --write)')
        print(f'vocab: {PINNED.relative_to(ROOT)} matches {bin_} --cli-json')
        return
    v = from_args(args, 'vocab')
    print(f'source:        {v.source}')
    print(f'workloads:     {", ".join(sorted(v.workloads))}')
    print(f'backends:      {", ".join(v.backends)}')
    print(f'serve allow:   {len(v.serve_allow)} keys')
    print(f'serve checked: {", ".join(sorted(v.serve_checked))}')
    print(f'weights.extra: {", ".join(sorted(v.serve_extra))}')


if __name__ == '__main__':
    main()
