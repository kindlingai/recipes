#!/usr/bin/env python3
"""The engine's vocabulary (workloads, backends, recipe serve keys and companion weights), read from tessera's cli.json.

  python3 tools/vocab.py   print the vocabulary the tools read

Tessera owns these lists (`tesserax --cli-json`, also attached to every release as cli.json). This repo keeps no copy:
the tools ask a tesserax binary when given one (--tesserax BIN or $TESSERAX), read a cli.json when given one
(--cli-json FILE or $TESSERAX_CLI_JSON), and otherwise download the latest release's cli.json.
"""
import argparse
import functools
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RELEASED = 'https://github.com/kindlingai/tessera/releases/latest/download/cli.json'
MIN_SCHEMA = 1
TRANSIENT_HTTP = frozenset({408, 429, 500, 502, 503, 504})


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


def _fetch_released_cli_json(retries=4, timeout=60, opener=None, sleep=time.sleep):
    """Fetch the latest tessera release's cli.json with exponential backoff on transient failures."""
    open_url = opener or urllib.request.urlopen
    last_err = None
    for attempt in range(max(1, retries)):
        try:
            with open_url(RELEASED, timeout=timeout) as r:
                return r.read().decode()
        except urllib.error.HTTPError as e:
            code = e.code
            last_err = str(e)
            e.close()
            if code not in TRANSIENT_HTTP or attempt + 1 == retries:
                break
        except (OSError, ValueError) as e:
            last_err = e
            if attempt + 1 == retries:
                break
        sleep(min(2.0 ** attempt, 10.0))
    raise VocabError(f'{RELEASED}: {last_err} (or pass --tesserax BIN / --cli-json FILE)') from None


@functools.lru_cache(maxsize=None)
def released_cli_json():
    """The text of the latest tessera release's cli.json."""
    return _fetch_released_cli_json()


def load(cli_json=None, tesserax=None):
    """The vocabulary from a tesserax binary, else a cli.json file, else the environment, else the latest release."""
    tesserax = tesserax or (None if cli_json else os.environ.get('TESSERAX'))
    cli_json = cli_json or (None if tesserax else os.environ.get('TESSERAX_CLI_JSON'))
    if tesserax:
        source = f'{tesserax} --cli-json'
        return parse(_decode(cli_json_from_binary(tesserax), source), source)
    if not cli_json:
        return parse(_decode(released_cli_json(), RELEASED), RELEASED)
    path = Path(cli_json)
    try:
        text = path.read_text()
    except OSError as e:
        raise VocabError(f'{path}: {e}') from None
    return parse(_decode(text, str(path)), str(path))


def add_arguments(ap):
    """--cli-json and --tesserax, shared by build_index.py and lint_recipe.py."""
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--cli-json', metavar='FILE',
                   help='read the engine vocabulary from this cli.json (default: $TESSERAX_CLI_JSON, then the '
                        'latest tessera release)')
    g.add_argument('--tesserax', metavar='BIN', help='read the engine vocabulary from `BIN --cli-json` (default: $TESSERAX)')


def from_args(args, prog):
    try:
        return load(cli_json=args.cli_json, tesserax=args.tesserax)
    except VocabError as e:
        sys.exit(f'{prog}: {e}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    add_arguments(ap)
    args = ap.parse_args()
    v = from_args(args, 'vocab')
    print(f'source:        {v.source}')
    print(f'workloads:     {", ".join(sorted(v.workloads))}')
    print(f'backends:      {", ".join(v.backends)}')
    print(f'serve allow:   {len(v.serve_allow)} keys')
    print(f'serve checked: {", ".join(sorted(v.serve_checked))}')
    print(f'weights.extra: {", ".join(sorted(v.serve_extra))}')


if __name__ == '__main__':
    main()
