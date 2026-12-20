"""python3 -m unittest discover -s tools: the engine vocabulary read from tessera's cli.json (tools/vocab.py)."""
import io
import json
import os
import stat
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_index as bi  # noqa: E402
import vocab  # noqa: E402

SAMPLE_CLI_JSON = {
    'schema': 1,
    'routes': [
        {'workload': 'llm'},
        {'workload': 'embed'},
        {'workload': 'detect'},
        {'workload': 'image'},
        {'workload': 'live'},
        {'workload': 'decide'},
        {'workload': 'speech'},
        {'workload': 'transcribe'},
        {'workload': 'diarize'},
        {'workload': 'video'},
    ],
    'backends': ['metal', 'cuda', 'rocm', 'intel', 'host'],
    'recipe': {
        'remote_allow': [
            'allow_weight_streaming',
            'attic',
            'bounded_kv',
            'classes',
            'default_reasoning_effort',
            'dtype',
            'guided',
            'head_dtype',
            'image_size',
            'kv_cache_tokens',
            'kv_dtype',
            'kv_keep',
            'manifest',
            'max_batch_rows',
            'max_model_len',
            'moe',
            'mtp',
            'no_host_embed',
            'read_threads',
            'reads',
            'reuse_prefix',
            'sampling_defaults',
            'served_model_name',
            'shape',
            'slots',
            'spec_adaptive',
            'spec_len',
            'sum_wire',
            'sums',
            'task',
            'voc_strides',
            'weight_dtype',
        ],
        'remote_checked': [
            'asr_batch',
            'asr_manifest',
            'asr_priority',
            'draft',
            'kv_store',
            'live_tts_ahead_ms',
            'tts_context',
            'tts_manifest',
            'tts_slots',
            'vision_path',
        ],
        'remote_extra': [
            'asr',
            'clip',
            'codec_path',
            'dense_overlay',
            'diarizer',
            'draft',
            'tts',
            'vad',
            'vision_path',
        ],
    },
}


def sample_engine():
    return vocab.parse(SAMPLE_CLI_JSON, 'fixture')


class VocabTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.doc = SAMPLE_CLI_JSON
        self.text = json.dumps(self.doc)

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

    def test_parses_schema_1_cli_json(self):
        with mock.patch.object(vocab, 'released_cli_json', return_value=self.text):
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop('TESSERAX', None)
                os.environ.pop('TESSERAX_CLI_JSON', None)
                v = vocab.load()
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
        pinned = sample_engine()
        exe = self.fake_tesserax(self.text)
        self.assertEqual(vocab.load(tesserax=exe).workloads, pinned.workloads)
        doc = {**self.doc, 'backends': ['cuda']}
        f = self.dir / 'cli.json'
        f.write_text(json.dumps(doc))
        self.assertEqual(vocab.load(cli_json=f).backends, ('cuda',))
        clean_env = {k: v for k, v in os.environ.items() if k not in ('TESSERAX', 'TESSERAX_CLI_JSON')}
        with mock.patch.dict(os.environ, {**clean_env, 'TESSERAX_CLI_JSON': str(f)}, clear=True):
            self.assertEqual(vocab.load().backends, ('cuda',))
            self.assertEqual(vocab.load(tesserax=exe).backends, pinned.backends)
        with mock.patch.dict(os.environ, {**clean_env, 'TESSERAX': str(exe)}, clear=True):
            self.assertEqual(vocab.load(cli_json=f).backends, ('cuda',))
        with self.assertRaises(vocab.VocabError):
            vocab.load(tesserax=self.fake_tesserax('{}', code=3))
        with self.assertRaises(vocab.VocabError):
            vocab.load(tesserax=self.dir / 'missing')

    def test_released_cli_json_retries_transient_and_fails_fast_on_404(self):
        calls = []
        sleeps = []

        class FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def flaky_opener(url, timeout=60):
            calls.append(url)
            if len(calls) < 3:
                raise urllib.error.HTTPError(url, 503, 'Unavailable', {}, None)
            return FakeResp(self.text.encode())

        got = vocab._fetch_released_cli_json(retries=4, opener=flaky_opener, sleep=sleeps.append)
        self.assertEqual(got, self.text)
        self.assertEqual(len(calls), 3)
        self.assertEqual(sleeps, [1.0, 2.0])

        calls.clear()
        sleeps.clear()

        def not_found(url, timeout=60):
            calls.append(url)
            raise urllib.error.HTTPError(url, 404, 'Not Found', {}, None)

        with self.assertRaises(vocab.VocabError):
            vocab._fetch_released_cli_json(retries=4, opener=not_found, sleep=sleeps.append)
        self.assertEqual(len(calls), 1)
        self.assertEqual(sleeps, [])

    def test_schema_backend_enums_match_cli_json(self):
        v = sample_engine()
        self.assertEqual(bi.schema_backend_problems(v), [])
        drifted = vocab.parse({**self.doc, 'backends': self.doc['backends'] + ['newgpu']}, 'test')
        self.assertEqual(len(bi.schema_backend_problems(drifted)), 1)

    def test_v2_model_workload_must_be_an_engine_workload(self):
        v = sample_engine()
        known = sorted(v.workloads)[0]
        models = {'a': {'model': {'workload': known}}, 'b': {'model': {'workload': 'not-a-workload'}}}
        problems = bi.v2_workload_problems(v, models)
        self.assertEqual(len(problems), 1)
        self.assertIn('b/model.json', problems[0])


if __name__ == '__main__':
    unittest.main()
