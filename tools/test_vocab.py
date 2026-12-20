"""python3 -m unittest discover -s tools: the engine vocabulary read from tessera's cli.json (tools/vocab.py)."""
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_index as bi  # noqa: E402
import vocab  # noqa: E402

TOOLS = Path(__file__).resolve().parent


class VocabTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.text = vocab.released_cli_json()
        self.doc = json.loads(self.text)

    def tearDown(self):
        self.tmp.cleanup()

    def fake_tesserax(self, text, code=0):
        """A tesserax stand-in whose --cli-json prints text."""
        out = self.dir / 'cli.out'
        out.write_text(text)
        exe = self.dir / 'tesserax'
        exe.write_text(f'#!/bin/sh\n[ \"$1\" = --cli-json ] || exit 9\ncat \"{out}\"\nexit {code}\n')
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
        return exe

    def test_latest_release_is_a_schema_1_cli_json(self):
        v = vocab.load()
        self.assertGreaterEqual(self.doc['schema'], 1)
        routes = {r['workload'] for r in self.doc['routes'] if r['workload']}
        self.assertEqual(v.workloads, routes)
        self.assertEqual(v.backends, tuple(self.doc['backends']))
        self.assertEqual(v.serve_keys, set(self.doc['recipe']['remote_allow']) | set(self.doc['recipe']['remote_checked']))
        self.assertEqual(v.serve_extra, set(self.doc['recipe']['remote_extra']))

    def test_rejects_cli_json_before_schema_1(self):
        for change in ({'schema': None}, {'schema': 0}, {'routes': None}, {'backends': 'cuda'},
                       {'recipe': {'remote_allow': []}}, {'routes': [{'workload': None}]}):
            with self.subTest(change=change):
                doc = {**self.doc, **change}
                if doc.get('schema') is None:
                    del doc['schema']
                with self.assertRaises(vocab.VocabError):
                    vocab.parse(doc, 'test')

    def test_reads_a_binary_a_file_and_the_environment(self):
        pinned = vocab.load()
        exe = self.fake_tesserax(self.text)
        self.assertEqual(vocab.load(tesserax=exe).workloads, pinned.workloads)
        doc = {**self.doc, 'backends': ['cuda']}
        f = self.dir / 'cli.json'
        f.write_text(json.dumps(doc))
        self.assertEqual(vocab.load(cli_json=f).backends, ('cuda',))
        with mock.patch.dict(os.environ, {'TESSERAX_CLI_JSON': str(f)}):
            self.assertEqual(vocab.load().backends, ('cuda',))
            self.assertEqual(vocab.load(tesserax=exe).backends, pinned.backends)
        with mock.patch.dict(os.environ, {'TESSERAX': str(exe)}):
            self.assertEqual(vocab.load(cli_json=f).backends, ('cuda',))
        with self.assertRaises(vocab.VocabError):
            vocab.load(tesserax=self.fake_tesserax('{}', code=3))
        with self.assertRaises(vocab.VocabError):
            vocab.load(tesserax=self.dir / 'missing')

    def test_schema_backend_enums_match_cli_json(self):
        v = vocab.load()
        self.assertEqual(bi.schema_backend_problems(v), [])
        drifted = vocab.parse({**self.doc, 'backends': self.doc['backends'] + ['newgpu']}, 'test')
        expected = sum((bi.ROOT / 'schema' / n).is_file() for n in ('kindling.v1.json', 'model.v2.json'))
        self.assertEqual(len(bi.schema_backend_problems(drifted)), expected)

    def test_v2_model_workload_must_be_an_engine_workload(self):
        v = vocab.load()
        known = sorted(v.workloads)[0]
        models = {'a': {'model': {'workload': known}}, 'b': {'model': {'workload': 'not-a-workload'}}}
        problems = bi.v2_workload_problems(v, models)
        self.assertEqual(len(problems), 1)
        self.assertIn('b/model.json', problems[0])


if __name__ == '__main__':
    unittest.main()
