#!/usr/bin/env python3
"""Unit tests for schema v2 validation and the cross-field lint rules."""
import contextlib
import copy
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_vocab  # noqa: E402
import v2  # noqa: E402

PIN_A = 'kindlingai/Test-Model@' + 'a' * 40
PIN_B = 'kindlingai/Test-Model@' + 'b' * 40
PIN_D = 'kindlingai/Test-Draft@' + 'd' * 40
MAGNET_V2 = 'magnet:?xt=urn:btmh:1220' + 'a' * 64
MAGNET_V1_HEX = 'magnet:?xt=urn:btih:' + 'b' * 40
MAGNET_V1_B32 = 'magnet:?xt=urn:btih:' + 'A' * 32
MAGNET_HYBRID = f'magnet:?xt=urn:btih:{"c" * 40}&xt=urn:btmh:1220{"d" * 64}&dn=test-model&tr=https%3A%2F%2Ftracker.example.com%2Fannounce'
MAGNET_DRAFT = 'magnet:?xt=urn:btmh:1220' + 'e' * 64


def valid_model():
    return {
        'schema': '2.0.0',
        'kind': 'model',
        'model': {
            'id': 'test-model',
            'title': 'Test Model',
            'owner': 3,
            'workload': 'llm',
            'default_model_name': 'test-model',
            'native_max_model_len': 1048576,
            'min_context': 131072,
            'target_context': 262144,
            'max_slots': 16,
        },
        'base': {
            'serve': {
                'task': 'generate',
                'served_model_name': 'test-model',
                'reuse_prefix': True,
            },
        },
        'kv': {
            'ladder': ['bf16', 'fp8'],
            'bytes_per_token': {'bf16': 24344, 'fp8': 12172},
        },
        'components': [
            {
                'name': 'ple',
                'for': {'variant': ['k4']},
                'required': True,
                'ladder': [
                    {'name': 'bf16', 'weights': {'hf': PIN_A}, 'size': {'host_bytes': 40960000000}},
                    {'name': 'nf4_row', 'weights': {'hf': PIN_B}, 'size': {'host_bytes': 10560000000}},
                ],
            },
            {
                'name': 'speculate',
                'ladder': [
                    {'name': 'dflash2', 'weights': {'extra': {'draft': PIN_D}}, 'size': {'device_bytes': 600000000}},
                ],
            },
        ],
        'variants': [
            {
                'name': 'bf16',
                'label': 'Official BF16',
                'weights': {'hf': PIN_A},
                'size': {'device_bytes': 70000000000},
            },
            {
                'name': 'k4',
                'label': 'EXLR8 k4',
                'default': True,
                'min_kv': 'fp8',
                'serve': {'manifest': 'k4'},
                'size': {'device_bytes': 20000000000},
            },
        ],
    }


def valid_overlays():
    return {
        'schema': '2.0.0',
        'kind': 'overlays',
        'model_id': 'test-model',
        'overlays': {
            'cuda': {
                'overlays': {
                    'sm_12*': {
                        'min_tesserax': '>=0.7.4',
                        'lower': {'compute': 'bf16'},
                        'kv': {'opt_in': ['nvfp4'], 'bytes_per_token': {'nvfp4': 6086}},
                        'overlays': {
                            'sm_120': {'serve': {'weight_dtype': 'mxfp8'}},
                            'sm_121': {
                                'scoped': [
                                    {'for': {'variant': 'k4', 'nodes': 2}, 'size': {'device_bytes': 12000000000}},
                                ],
                            },
                        },
                    },
                    'sm_8*': {'lower': {'compute': 'bf16'}},
                },
            },
        },
    }


class V2ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validator, cls.schema_ver = v2.load_v2_validator()
        cls.engine = test_vocab.sample_engine()

    def test_valid_docs_pass(self):
        m = valid_model()
        o = valid_overlays()
        self.assertEqual(v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine), [])
        self.assertEqual(v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine), [])

    def test_rule1_duplicate_names(self):
        m = valid_model()
        m['variants'].append(copy.deepcopy(m['variants'][0]))
        bad = v2.check_model_doc(m, self.validator, self.schema_ver)
        self.assertTrue(any('duplicate variant' in p for p in bad), bad)

        m = valid_model()
        m['components'][0]['ladder'].append(copy.deepcopy(m['components'][0]['ladder'][0]))
        bad = v2.check_model_doc(m, self.validator, self.schema_ver)
        self.assertTrue(any('duplicate rung' in p for p in bad), bad)

    def test_rule2_overlapping_siblings(self):
        self.assertTrue(v2.globs_overlap('sm_12*', 'sm_121'))
        self.assertTrue(v2.globs_overlap('sm_1*', 'sm_*1'))
        self.assertFalse(v2.globs_overlap('sm_12*', 'sm_8*'))
        self.assertFalse(v2.globs_overlap('sm_120', 'sm_121'))

        m = valid_model()
        o = valid_overlays()
        o['overlays']['cuda']['overlays']['sm_121'] = {'note': 'should be nested inside sm_12*'}
        bad = v2.check_overlays_doc(o, m, self.validator, self.schema_ver)
        self.assertTrue(any('can match the same device_arch' in p for p in bad), bad)

    def test_size_is_optional(self):
        m = valid_model()
        for entry in m['variants'] + [r for c in m['components'] for r in c['ladder']]:
            del entry['size']
        o = valid_overlays()
        o['overlays']['cuda']['overlays']['sm_12*']['overlays']['sm_121']['scoped'] = [
            {'for': {'variant': 'k4', 'nodes': 2, 'fabric': 'ring'}, 'serve': {'weight_dtype': 'mxfp8'}},
        ]
        self.assertEqual(v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine), [])
        self.assertEqual(v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine), [])
        self.assertEqual(v2.check_overlay_warnings(o, m), [])

    def test_rule4_kv_rules(self):
        m = valid_model()
        m['kv']['opt_in'] = ['fp8']
        bad = v2.check_model_doc(m, self.validator, self.schema_ver)
        self.assertTrue(any('both ladder and opt_in' in p for p in bad), bad)

        m = valid_model()
        m['variants'][1]['min_kv'] = 'int4'
        bad = v2.check_model_doc(m, self.validator, self.schema_ver)
        self.assertTrue(any('not in kv.ladder' in p for p in bad), bad)

    def test_rule5_unknown_variant_in_for(self):
        m = valid_model()
        o = valid_overlays()
        o['overlays']['cuda']['overlays']['sm_8*']['scoped'] = [
            {'for': {'variant': 'nope'}, 'serve': {'head_dtype': 'int4_g32'}},
        ]
        bad = v2.check_overlays_doc(o, m, self.validator, self.schema_ver)
        self.assertTrue(any('unknown variant' in p for p in bad), bad)

    def test_rule6_missing_weights_pin(self):
        m = valid_model()
        del m['variants'][0]['weights']
        bad = v2.check_model_doc(m, self.validator, self.schema_ver)
        self.assertTrue(any('no weights.hf or weights.magnet pin' in p for p in bad), bad)

    def test_p2p_magnet_alone_and_with_revision(self):
        for magnet in (MAGNET_V2, MAGNET_V1_HEX, MAGNET_V1_B32, MAGNET_HYBRID):
            with self.subTest(magnet=magnet):
                m = valid_model()
                m['variants'][0]['weights'] = {'magnet': magnet}
                self.assertEqual(v2.check_model_doc(m, self.validator, self.schema_ver), [])

        # Peer-to-peer-only with optional revision on base and on required component rungs.
        m = valid_model()
        m['base']['weights'] = {'magnet': MAGNET_V2, 'revision': '2026-12-18/rev1'}
        del m['variants'][0]['weights']
        m['components'][0]['ladder'][0]['weights'] = {'magnet': MAGNET_V2, 'revision': 'ple-bf16-v1'}
        m['components'][0]['ladder'][1]['weights'] = {'magnet': MAGNET_V1_HEX, 'revision': 'ple-nf4-v1'}
        self.assertEqual(v2.check_model_doc(m, self.validator, self.schema_ver), [])

        # Required component providing peer-to-peer magnet on every rung satisfies Rule 6 without base.weights.
        m = valid_model()
        m['variants'][0]['weights'] = {'magnet': MAGNET_V2}
        m['components'][0]['ladder'][0]['weights'] = {'magnet': MAGNET_V2}
        m['components'][0]['ladder'][1]['weights'] = {'magnet': MAGNET_HYBRID}
        self.assertEqual(v2.check_model_doc(m, self.validator, self.schema_ver), [])

    def test_p2p_dual_source_and_extra_magnets(self):
        m = valid_model()
        m['variants'][0]['weights'] = {
            'hf': PIN_A,
            'magnet': MAGNET_HYBRID,
            'extra': {'draft': PIN_D},
            'extra_magnets': {'draft': MAGNET_DRAFT},
        }
        m['components'][1]['ladder'][0]['weights'] = {
            'extra': {'draft': PIN_D},
            'extra_magnets': {'draft': MAGNET_DRAFT},
        }
        self.assertEqual(v2.check_model_doc(m, self.validator, self.schema_ver), [])

        o = valid_overlays()
        o['overlays']['cuda']['overlays']['sm_8*']['weights'] = {
            'magnet': MAGNET_V2,
            'extra_magnets': {'draft': MAGNET_DRAFT},
        }
        self.assertEqual(v2.check_overlays_doc(o, m, self.validator, self.schema_ver), [])

    def test_p2p_rejects_invalid_magnets_path_and_revision_only(self):
        invalid_magnets = (
            'https://example.com/weights.safetensors',
            'magnet:?dn=missing-xt',
            'magnet:xt=urn:btih:' + 'a' * 40,
            'magnet:?xt=urn:btih:1234',
            'magnet:?xt=urn:btih:' + 'a' * 39,
            'magnet:?xt=urn:btih:' + 'a' * 41,
            'magnet:?xt=urn:btmh:1220' + 'a' * 63,
            'magnet:?xt=urn:btmh:1220' + 'a' * 65,
            'magnet:?xt=urn:btmh:1219' + 'a' * 64,
            'magnet:?xt=urn:btih:' + '0' * 32,
            'magnet:?xt=urn:btih:' + 'a' * 40 + ' trailing',
            'magnet:?fooxt=urn:btih:' + 'a' * 40,
        )
        for bad_mag in invalid_magnets:
            with self.subTest(bad_mag=bad_mag):
                m = valid_model()
                m['variants'][0]['weights'] = {'magnet': bad_mag}
                self.assertTrue(v2.check_model_doc(m, self.validator, self.schema_ver))

        # Invalid extra_magnets value and key name.
        m = valid_model()
        m['variants'][0]['weights'] = {'hf': PIN_A, 'extra_magnets': {'draft': 'not-a-magnet'}}
        self.assertTrue(v2.check_model_doc(m, self.validator, self.schema_ver))

        m = valid_model()
        m['variants'][0]['weights'] = {'hf': PIN_A, 'extra_magnets': {'BadKey': MAGNET_DRAFT}}
        self.assertTrue(v2.check_model_doc(m, self.validator, self.schema_ver))

        # weights.path remains disallowed.
        m = valid_model()
        m['variants'][0]['weights'] = {'magnet': MAGNET_V2, 'path': '/tmp/local'}
        self.assertTrue(v2.check_model_doc(m, self.validator, self.schema_ver))

        # revision alone without hf or magnet fails Rule 6.
        m = valid_model()
        m['variants'][0]['weights'] = {'revision': 'v1'}
        bad = v2.check_model_doc(m, self.validator, self.schema_ver)
        self.assertTrue(any('no weights.hf or weights.magnet pin' in p for p in bad), bad)

        # Invalid revision pattern fails schema.
        m = valid_model()
        m['variants'][0]['weights'] = {'magnet': MAGNET_V2, 'revision': 'bad revision!'}
        self.assertTrue(v2.check_model_doc(m, self.validator, self.schema_ver))

    def test_rule7_target_below_min(self):
        m = valid_model()
        m['model']['min_context'] = 262144
        m['model']['target_context'] = 131072
        bad = v2.check_model_doc(m, self.validator, self.schema_ver)
        self.assertTrue(any('below min_context' in p for p in bad), bad)

    def tuned(self, scope=None, meta=None, kv=None, variant='k4', **serve):
        """Problems with a test model whose sm_121 entry states KV settings."""
        m = valid_model()
        m['model'].update(meta or {})
        o = valid_overlays()
        entry = {'for': {'variant': variant, **(scope or {})}, 'serve': serve}
        if kv:
            entry['kv'] = kv
        o['overlays']['cuda']['overlays']['sm_12*']['overlays']['sm_121']['scoped'].append(entry)
        self.assertEqual(v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine), [])
        return v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine)

    def test_rule8_accepts_published_kv(self):
        signed = {'context_exception': {'reason': 'Small machines'}}
        short = {'native_max_model_len': 40960, 'min_context': 32768, 'target_context': 32768, **signed}
        cases = [
            ('plan example', {}, dict(slots=16, kv_cache_tokens=4194304, max_model_len=1048576, kv_dtype='int4')),
            ('uneven share', {}, dict(slots=8, kv_cache_tokens=3670016, max_model_len=1048576, kv_dtype='fp8')),
            ('six on 786432', {}, dict(slots=6, kv_cache_tokens=786432, max_model_len=786432, kv_dtype='fp8')),
            ('shared pool 48K avg', {}, dict(slots=16, kv_cache_tokens=786432, max_model_len=786432, kv_dtype='fp8')),
            ('shared pool 64K avg', {}, dict(slots=8, kv_cache_tokens=524288, max_model_len=524288, kv_dtype='fp8')),
            ('64K pool step', {}, dict(slots=4, kv_cache_tokens=196608, max_model_len=196608, kv_dtype='fp8')),
            ('32K pool step', {}, dict(slots=4, kv_cache_tokens=163840, max_model_len=163840, kv_dtype='fp8')),
            ('64K, signed', signed, dict(slots=1, kv_cache_tokens=65536, max_model_len=65536, kv_dtype='fp8')),
            ('small shared pool, two slots, signed', signed, dict(slots=2, kv_cache_tokens=65536, max_model_len=65536, kv_dtype='fp8')),
            ('exact maximum', short, dict(slots=4, kv_cache_tokens=163840, max_model_len=40960, kv_dtype='fp8')),
        ]
        for name, meta, serve in cases:
            with self.subTest(name):
                self.assertEqual(self.tuned({'nodes': 1, 'memory_gb': 128}, meta, {'max_slots': 16}, **serve), [])

    def test_rule8_rejects_unpublishable_kv(self):
        good = dict(slots=16, kv_cache_tokens=4194304, max_model_len=1048576, kv_dtype='fp8')
        cases = [
            ('off step', {}, None, dict(kv_cache_tokens=4253696), 'not a multiple of 32768'),
            ('small shared pool, unsigned', {}, None, dict(slots=2, kv_cache_tokens=65536, max_model_len=65536), 'context_exception'),
            ('64K, unsigned', {}, None, dict(slots=1, kv_cache_tokens=65536, max_model_len=65536), 'context_exception'),
            ('short max_model_len, unsigned', {}, None, dict(max_model_len=65536), 'context_exception'),
            ('over the model', {}, None, dict(max_model_len=1179648), 'exceeds native_max_model_len'),
            ('over the pool', {}, None, dict(slots=1, kv_cache_tokens=131072, max_model_len=262144), 'exceeds native_max_model_len'),
            ('max_slots', {}, {'max_slots': 8}, {}, 'kv.max_slots 8 is below slots 16'),
            ('partial', {}, None, dict(kv_dtype=None), 'without kv_dtype'),
            ('dtype', {}, None, dict(kv_dtype='fp4'), 'fp4'),
            ('string', {}, None, dict(slots='8'), 'is not of type'),
        ]
        for name, meta, kv, change, needle in cases:
            with self.subTest(name):
                bad = self.tuned({'nodes': 1}, meta, kv, **{**good, **change})
                self.assertTrue(any(needle in p for p in bad), bad)
                self.assertEqual(len(bad), len(set(bad)), bad)

    def test_rule8_covers_model_json_and_component_patches(self):
        m = valid_model()
        m['base']['serve'].update(slots=16, kv_cache_tokens=786432, max_model_len=65536, kv_dtype='fp8')
        bad = v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('context_exception' in p for p in bad), bad)
        m = valid_model()
        m['kv']['max_slots'] = 8
        self.assertTrue(v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine))

        o = valid_overlays()
        o['overlays']['cuda']['scoped'] = [
            {'for': {'variant': 'k4'}, 'components': {'ple': {'bf16': {'serve': {'kv_cache_tokens': 5}}}}},
        ]
        bad = v2.check_overlays_doc(o, valid_model(), self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any("entry's own serve" in p for p in bad), bad)

    def test_memory_gb_largest_match_wins(self):
        kv = dict(slots=8, max_model_len=1048576, kv_dtype='fp8')
        o = valid_overlays()
        chip = o['overlays']['cuda']['overlays']['sm_12*']['overlays']['sm_121']
        # Listed largest first: list order must not decide.
        chip['scoped'] = [
            {'for': {'variant': 'k4', 'memory_gb': 256}, 'serve': {'kv_cache_tokens': 4194304}},
            {'for': {'variant': 'k4', 'memory_gb': 128}, 'serve': {'kv_cache_tokens': 2097152}},
            {'for': {'variant': 'k4'}, 'serve': {'kv_cache_tokens': 1048576, **kv}},
        ]
        m = valid_model()
        self.assertEqual(v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine), [])
        pools = {
            label.rsplit('memory_gb=', 1)[1][:-1] if 'memory_gb=' in label else '0': st['serve']['kv_cache_tokens']
            for label, st in v2.iter_overlay_states(m, o) if 'sm_121' in label and 'variants.k4' in label
        }
        self.assertEqual(pools, {'0': 1048576, '128': 2097152, '256': 4194304})

        # A bad value that only the largest machine gets is still found.
        chip['scoped'][0]['serve']['kv_cache_tokens'] = 4253696
        bad = v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine)
        self.assertEqual(len(bad), 1, bad)
        self.assertIn('memory_gb=256', bad[0])

    def test_memory_gb_entry_holds_only_kv_choices(self):
        allowed = {
            'note': 'why', 'default_variant': 'k4', 'rungs': {'speculate': 'dflash2'}, 'kv': {'max_slots': 4},
            'serve': {'slots': 4, 'kv_cache_tokens': 524288, 'max_model_len': 524288, 'kv_dtype': 'fp8'},
        }
        refused = {
            'size': {'device_bytes': 1}, 'weights': {'hf': PIN_A}, 'lower': {'compute': 'bf16'}, 'draft': {},
            'config': {}, 'components': {'ple': {'bf16': {'size': {'host_bytes': 1}}}},
            'serve': {'weight_dtype': 'mxfp8'}, 'kv': {'ladder': ['fp8']},
        }

        def check(entry, memory_gb=96):
            o = valid_overlays()
            o['overlays']['cuda']['scoped'] = [{'for': {'memory_gb': memory_gb}, **entry}]
            return v2.check_overlays_doc(o, valid_model(), self.validator, self.schema_ver, engine=self.engine)

        self.assertEqual(check(allowed), [])
        self.assertTrue(check(allowed, memory_gb=100))
        for key, value in refused.items():
            with self.subTest(key):
                self.assertTrue(check({key: value}))

    def test_rule9_context_exception_gatekeeper(self):
        m = valid_model()
        m['model']['min_context'] = 32768
        m['model']['context_exception'] = {'approved_by': 99, 'reason': 'Short-context model'}
        bad = v2.check_model_doc(m, self.validator, self.schema_ver, gatekeepers={3, 7})
        self.assertTrue(any('not a recipe gatekeeper' in p for p in bad), bad)
        self.assertEqual(v2.check_model_doc(m, self.validator, self.schema_ver, gatekeepers={3, 99}), [])

    def test_rule10_schema_version_ceiling(self):
        m = valid_model()
        m['schema'] = '2.2.0'
        bad = v2.check_model_doc(m, self.validator, self.schema_ver)
        self.assertTrue(any('higher than schema_version' in p for p in bad), bad)

    def test_schema_rejects_under_128k_without_exception(self):
        m = valid_model()
        m['model']['min_context'] = 65536
        bad = v2.check_model_doc(m, self.validator, self.schema_ver)
        self.assertTrue(len(bad) > 0)

    def test_schema_optional_owner_and_approved_by(self):
        m = valid_model()
        del m['model']['owner']
        m['model']['min_context'] = 32768
        m['model']['context_exception'] = {'reason': 'Public export without staff ID', 'approved_on': '2026-12-20'}
        self.assertEqual(
            v2.check_model_doc(m, self.validator, self.schema_ver, gatekeepers={3, 7}, engine=self.engine),
            [],
        )

    def test_non_dict_documents_return_schema_errors_cleanly(self):
        for bad_doc in (None, [], 'not-an-object', 42):
            with self.subTest(bad_doc=bad_doc):
                m_errs = v2.check_model_doc(bad_doc, self.validator, self.schema_ver, engine=self.engine)
                self.assertTrue(m_errs)
                o_errs = v2.check_overlays_doc(bad_doc, valid_model(), self.validator, self.schema_ver, engine=self.engine)
                self.assertTrue(o_errs)

    def test_live_rules_effective_model_and_overlays(self):
        pin_asr = 'kindlingai/Test-ASR@' + '1' * 40
        pin_tts = 'kindlingai/Test-TTS@' + '2' * 40

        def live_model():
            return {
                'schema': '2.0.0',
                'kind': 'model',
                'model': {
                    'id': 'test-live',
                    'title': 'Test Live',
                    'workload': 'live',
                    'default_model_name': 'test-live',
                },
                'base': {
                    'serve': {
                        'task': 'live',
                        'asr_batch': 2,
                        'asr_manifest': 'k4',
                        'tts_slots': 2,
                        'tts_manifest': 'bit300',
                    },
                    'weights': {
                        'hf': PIN_A,
                        'extra': {'asr': pin_asr, 'tts': pin_tts},
                    },
                },
                'variants': [
                    {'name': 'k4', 'size': {'device_bytes': 1000000}},
                ],
            }

        # Valid live model passes
        lm = live_model()
        self.assertEqual(v2.check_model_doc(lm, self.validator, self.schema_ver, engine=self.engine), [])

        # Live model missing ASR companion fails
        lm_no_asr = live_model()
        del lm_no_asr['base']['weights']['extra']['asr']
        bad = v2.check_model_doc(lm_no_asr, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('needs a `weights.extra.asr` companion' in p for p in bad), bad)

        # Live model with TTS knobs missing TTS companion fails
        lm_no_tts = live_model()
        del lm_no_tts['base']['weights']['extra']['tts']
        bad = v2.check_model_doc(lm_no_tts, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('need a `weights.extra.tts` companion' in p for p in bad), bad)

        # Generate model with live-only knob (asr_batch) fails
        gm = valid_model()
        gm['base']['serve']['asr_batch'] = 2
        bad = v2.check_model_doc(gm, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('without `serve.task = "live"`' in p for p in bad), bad)

        # Overlay adding asr_batch to a generate model fails
        gm_ok = valid_model()
        ov = valid_overlays()
        ov['overlays']['cuda']['overlays']['sm_8*']['serve'] = {'asr_batch': 2}
        bad = v2.check_overlays_doc(ov, gm_ok, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('without `serve.task = "live"`' in p for p in bad), bad)

        # Overlay clearing tts knobs with null when model has no tts passes; adding tts_slots without tts fails
        lm_asr_only = live_model()
        del lm_asr_only['base']['weights']['extra']['tts']
        del lm_asr_only['base']['serve']['tts_slots']
        del lm_asr_only['base']['serve']['tts_manifest']
        self.assertEqual(v2.check_model_doc(lm_asr_only, self.validator, self.schema_ver, engine=self.engine), [])
        live_ov = {
            'schema': '2.0.0',
            'kind': 'overlays',
            'model_id': 'test-live',
            'overlays': {'cuda': {'serve': {'tts_slots': 2}}},
        }
        bad = v2.check_overlays_doc(live_ov, lm_asr_only, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('need a `weights.extra.tts` companion' in p for p in bad), bad)

        # Component rung deleting an inherited live knob with null when switching task to generate passes
        lm_clear = live_model()
        del lm_clear['base']['weights']['extra']['tts']
        del lm_clear['base']['serve']['tts_slots']
        del lm_clear['base']['serve']['tts_manifest']
        lm_clear['base']['serve']['task'] = 'generate'
        lm_clear['variants'][0]['serve'] = {'asr_batch': None, 'asr_manifest': None}
        del lm_clear['base']['weights']['extra']['asr']
        self.assertEqual(v2.check_model_doc(lm_clear, self.validator, self.schema_ver, engine=self.engine), [])

    def test_schema_tightened_regexes_and_path_traversal(self):
        # Non-ASCII digits rejected in tesserax_gate and approved_on
        m = valid_model()
        m['base']['min_tesserax'] = '>=0.8.\u0664'
        self.assertTrue(v2.check_model_doc(m, self.validator, self.schema_ver))

        m = valid_model()
        m['model']['min_context'] = 32768
        m['model']['context_exception'] = {'reason': 'test', 'approved_on': '2026-12-\u0662\u0660'}
        self.assertTrue(v2.check_model_doc(m, self.validator, self.schema_ver))

        # Leading / and .. rejected in weights.revision and weights.file
        for bad_val in ('/abs/rev', '../escape', 'a/../b', 'foo..bar'):
            with self.subTest(revision=bad_val):
                m = valid_model()
                m['variants'][0]['weights'] = {'magnet': MAGNET_V2, 'revision': bad_val}
                self.assertTrue(v2.check_model_doc(m, self.validator, self.schema_ver))
            with self.subTest(file=bad_val):
                m = valid_model()
                m['variants'][0]['weights'] = {'hf': PIN_A, 'file': bad_val}
                self.assertTrue(v2.check_model_doc(m, self.validator, self.schema_ver))

        # Valid relative file path accepted
        m = valid_model()
        m['variants'][0]['weights'] = {'hf': PIN_A, 'file': 'weights/model.safetensors'}
        self.assertEqual(v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine), [])

    def test_security_lint_serve_and_extra_allowlists(self):
        # Disallowed serve key in base, variant, component rung, overlay node, and scoped patch
        m = valid_model()
        m['base']['serve']['host'] = '0.0.0.0'
        bad = v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('base.serve.host' in p and 'disallowed' in p for p in bad), bad)

        m = valid_model()
        m['variants'][0]['serve'] = {'api_key': None}
        bad = v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('variants.bf16.serve.api_key' in p and 'disallowed' in p for p in bad), bad)

        m = valid_model()
        m['components'][1]['ladder'][0]['serve'] = {'port': 9999}
        bad = v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('components.speculate.ladder.dflash2.serve.port' in p for p in bad), bad)

        m = valid_model()
        o = valid_overlays()
        o['overlays']['cuda']['serve'] = {'script': '/tmp/evil.js'}
        o['overlays']['cuda']['overlays']['sm_12*']['overlays']['sm_121']['scoped'].append(
            {'for': {'variant': 'k4'}, 'serve': {'cors_origin': '*'}}
        )
        bad = v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('overlays.cuda.serve.script' in p for p in bad), bad)
        self.assertTrue(any('scoped[1].serve.cors_origin' in p for p in bad), bad)

        # Checked serve knobs: invalid rejected, valid & null accepted
        m = valid_model()
        m['variants'][0]['serve'] = {
            'draft': '/etc/passwd',
            'vision_path': '/tmp/vis',
            'kv_store': 'ssd:/tmp/kv,size=10G',
            'loop_guard': '@/etc/passwd',
            'asr_manifest': '../bad',
            'asr_batch': 0,
            'live_tts_ahead_ms': -1,
            'asr_priority': 'yes',
        }
        bad = v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine)
        for key in ('draft', 'vision_path', 'kv_store', 'loop_guard', 'asr_manifest', 'asr_batch', 'live_tts_ahead_ms', 'asr_priority'):
            self.assertTrue(any(f'serve.{key}:' in p for p in bad), (key, bad))

        for bad_lg in (
            '  @/etc/passwd',
            '\u3000@rules.txt',
            '\xa0@rules.txt',
            ['phrase-close,min=24,copies=3,max=2,window=2048', ' @rules.txt'],
            ['phrase-close,min=24,copies=3,max=2,window=2048', '\t@rules.txt'],
        ):
            m = valid_model()
            m['variants'][0]['serve'] = {'loop_guard': bad_lg}
            bad = v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine)
            self.assertTrue(any('serve.loop_guard:' in p for p in bad), (bad_lg, bad))

        for ok_lg in (
            'phrase-close,min=24,copies=3,max=2,window=2048',
            ['phrase-close,min=24,copies=3,max=2,window=2048'],
            [],
            False,
            True,
            123,
            '',
            '   ',
            '\x1c@not-rust-ws.txt',
            ['phrase-close,min=24,copies=3,max=2,window=2048', 123],
            ['phrase-close,min=24,copies=3,max=2,window=2048', ''],
            None,
        ):
            m = valid_model()
            m['variants'][0]['serve'] = {'loop_guard': ok_lg}
            self.assertEqual(v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine), [], ok_lg)

        m = valid_model()
        m['variants'][0]['serve'] = {
            'draft': 'auto',
            'vision_path': 'off',
            'kv_store': 'ram:,size=16G,keep=sessions',
            'loop_guard': 'phrase-close,min=24,copies=3,max=2,window=2048',
            'guided': None,
        }
        m['variants'][1]['serve'] = {'manifest': 'k4', 'draft': None, 'kv_store': None, 'loop_guard': None}
        self.assertEqual(v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine), [])

        # Disallowed weights.extra / weights.extra_magnets companion
        m = valid_model()
        m['variants'][0]['weights'] = {'hf': PIN_A, 'extra': {'bogus_comp': PIN_D}}
        bad = v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('weights.extra.bogus_comp' in p for p in bad), bad)

        o = valid_overlays()
        o['overlays']['cuda']['weights'] = {'extra_magnets': {'bogus_mag': MAGNET_DRAFT}}
        bad = v2.check_overlays_doc(o, valid_model(), self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('weights.extra_magnets.bogus_mag' in p for p in bad), bad)

    def test_rule4_min_kv_on_no_kv_model_and_overlay_scoped_accumulation(self):
        # min_kv rejected when model has no kv table
        m = valid_model()
        del m['kv']
        bad = v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('model has no kv table' in p for p in bad), bad)

        # Overlay node overriding kv.ladder drops variant.min_kv
        m = valid_model()
        o = valid_overlays()
        o['overlays']['cuda']['overlays']['sm_8*']['kv'] = {'ladder': ['bf16']}
        bad = v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any("min_kv 'fp8'" in p and 'not in effective kv.ladder' in p for p in bad), bad)

        # Scoped patch overriding kv.ladder drops variant.min_kv
        m = valid_model()
        o = valid_overlays()
        o['overlays']['cuda']['overlays']['sm_8*']['scoped'] = [
            {
                'for': {'variant': 'k4', 'nodes': 2},
                'kv': {'ladder': ['bf16']},
                'size': {'device_bytes': 10_000_000_000, 'disk_bytes': 20_000_000_000},
            },
        ]
        bad = v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('scoped[0].kv' in p and "min_kv 'fp8'" in p for p in bad), bad)

        # Sequential scoped patches accumulate in list order: scoped[0] adds opt_in nvfp4,
        # scoped[1] adds nvfp4 to ladder without clearing opt_in -> overlap!
        m = valid_model()
        o = valid_overlays()
        o['overlays']['cuda']['overlays']['sm_8*']['scoped'] = [
            {'for': {'nodes': 2}, 'kv': {'opt_in': ['nvfp4'], 'bytes_per_token': {'nvfp4': 6000}}},
            {
                'for': {'variant': 'k4', 'nodes': 2},
                'kv': {'ladder': ['bf16', 'fp8', 'nvfp4']},
                'size': {'device_bytes': 10_000_000_000, 'disk_bytes': 20_000_000_000},
            },
        ]
        bad = v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('scoped[1].kv' in p and 'both ladder and opt_in' in p for p in bad), bad)

        # Inherited ancestor scoped kv conflicts with child unscoped kv:
        # ancestor sm_12* scoped adds nvfp4 to opt_in, child sm_120 unscoped adds nvfp4 to ladder -> overlap!
        m = valid_model()
        o = valid_overlays()
        del o['overlays']['cuda']['overlays']['sm_12*']['kv']
        o['overlays']['cuda']['overlays']['sm_12*']['scoped'] = [
            {'for': {'variant': 'k4'}, 'kv': {'opt_in': ['nvfp4'], 'bytes_per_token': {'nvfp4': 6086}}},
        ]
        o['overlays']['cuda']['overlays']['sm_12*']['overlays']['sm_120']['kv'] = {
            'ladder': ['bf16', 'fp8', 'nvfp4'],
            'bytes_per_token': {'nvfp4': 6086},
        }
        bad = v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('sm_120.kv' in p and 'both ladder and opt_in' in p for p in bad), bad)

    def test_rule7_contexts_within_native_max_model_len(self):
        m = valid_model()
        m['model']['native_max_model_len'] = 131072
        m['model']['min_context'] = 131072
        m['model']['target_context'] = 262144
        bad = v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('target_context (262144) exceeds native_max_model_len (131072)' in p for p in bad), bad)

        m = valid_model()
        m['model']['native_max_model_len'] = 131072
        m['model']['min_context'] = 262144
        m['model']['target_context'] = 262144
        bad = v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('min_context (262144) exceeds native_max_model_len (131072)' in p for p in bad), bad)

    def test_retired_variant_cannot_be_default(self):
        m = valid_model()
        m['variants'][1]['status'] = 'retired'
        bad = v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('retired variant cannot be default' in p for p in bad), bad)

    def test_collect_v2_still_checks_overlays_when_model_has_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'schema').mkdir()
            shutil.copy2(v2.SCHEMA_PATH, root / 'schema' / 'model.v2.json')
            mdir = root / 'test-model'
            mdir.mkdir()
            m = valid_model()
            del m['variants'][0]['weights']  # model.json error
            o = valid_overlays()
            o['overlays']['cuda']['serve'] = {'host': '127.0.0.1'}  # overlays.json error
            (mdir / 'model.json').write_text(json.dumps(m))
            (mdir / 'overlays.json').write_text(json.dumps(o))
            _, _, _, problems = v2.collect_v2(root, engine=self.engine)
            self.assertTrue(any('test-model/model.json:' in p for p in problems), problems)
            self.assertTrue(any('test-model/overlays.json:' in p and 'serve.host' in p for p in problems), problems)

    def test_unreachable_parent_overlay_state_not_validated_for_live_rules(self):
        # Variant requires exact sm_121; parent cuda sets tts_slots without tts, ungated child sm_121 deletes it.
        # Only the reachable terminal state (sm_121) is validated -> passes!
        m = valid_model()
        m['model']['workload'] = 'live'
        m['base']['serve'] = {'task': 'live'}
        m['base']['weights'] = {'extra': {'asr': PIN_A}}
        m['variants'] = [{
            'name': 'k4', 'label': 'K4', 'default': True, 'status': 'stable',
            'requires': {'backend': 'cuda', 'arch': 'sm_121'},
            'weights': {'hf': PIN_A},
            'size': {'device_bytes': 1000, 'disk_bytes': 1000},
        }]
        o = {
            'schema': '2.0.0', 'kind': 'overlays', 'model_id': 'test-model',
            'overlays': {
                'cuda': {
                    'serve': {'tts_slots': 2},
                    'overlays': {
                        'sm_121': {'serve': {'tts_slots': None}},
                    },
                },
            },
        }
        self.assertEqual(v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine), [])

        # If child sm_121 is version-gated, parent cuda IS reachable on older tesserax -> rejected!
        o_gated = copy.deepcopy(o)
        o_gated['overlays']['cuda']['overlays']['sm_121']['min_tesserax'] = '>=0.9.0'
        bad = v2.check_overlays_doc(o_gated, m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('weights.extra.tts' in p for p in bad), bad)

        # If parent (or variant/base) already requires >=0.9.0 and child also requires >=0.9.0,
        # the child gate cannot be skipped -> parent cuda is NOT terminal -> passes!
        o_same_gate = copy.deepcopy(o_gated)
        o_same_gate['overlays']['cuda']['min_tesserax'] = '>=0.9.0'
        self.assertEqual(v2.check_overlays_doc(o_same_gate, m, self.validator, self.schema_ver, engine=self.engine), [])

    def test_unsized_multinode_combinations_are_validated(self):
        # `size` is optional, so (nodes=2, fabric=None) can be served although only the ring entry has a size.
        m = valid_model()
        m['model']['workload'] = 'live'
        m['base']['serve'] = {'task': 'live'}
        m['base']['weights'] = {'extra': {'asr': PIN_A}}
        m['variants'] = [{
            'name': 'k4', 'label': 'K4', 'default': True, 'status': 'stable',
            'weights': {'hf': PIN_A},
            'size': {'device_bytes': 1000, 'disk_bytes': 1000},
        }]
        o = {
            'schema': '2.0.0', 'kind': 'overlays', 'model_id': 'test-model',
            'overlays': {
                'cuda': {
                    'scoped': [
                        {'for': {'nodes': 2}, 'serve': {'tts_slots': 2}},
                        {
                            'for': {'nodes': 2, 'fabric': 'ring'},
                            'weights': {'extra': {'tts': PIN_A}},
                            'size': {'device_bytes': 600, 'disk_bytes': 1000},
                        },
                    ],
                },
            },
        }
        bad = v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(bad)
        self.assertTrue(all('nodes=2)' in p for p in bad), bad)
        # Engines up to 0.8.19 still offer only the sized combinations.
        self.assertEqual(v2.node_fabric_targets(m['variants'][0], [o['overlays']['cuda']]), [(1, None), (1, 'ring'), (2, 'ring')])

    def test_rule4_kv_validation_skips_unreachable_intermediate_parent(self):
        # Variant requires sm_121; parent cuda removes fp8 on 2-node ring, mandatory sm_121 child restores fp8.
        m = valid_model()
        m['variants'] = [{
            'name': 'k4', 'label': 'K4', 'default': True, 'status': 'stable',
            'min_kv': 'fp8',
            'requires': {'backend': 'cuda', 'arch': 'sm_121'},
            'weights': {'hf': PIN_A},
            'size': {'device_bytes': 10_000_000_000, 'disk_bytes': 20_000_000_000},
        }]
        o = {
            'schema': '2.0.0', 'kind': 'overlays', 'model_id': 'test-model',
            'overlays': {
                'cuda': {
                    'scoped': [
                        {
                            'for': {'variant': 'k4', 'nodes': 2, 'fabric': 'ring'},
                            'kv': {'ladder': ['bf16']},
                            'size': {'device_bytes': 6_000_000_000, 'disk_bytes': 20_000_000_000},
                        },
                    ],
                    'overlays': {
                        'sm_121': {
                            'scoped': [
                                {'for': {'variant': 'k4', 'nodes': 2, 'fabric': 'ring'}, 'kv': {'ladder': ['fp8']}},
                            ],
                        },
                    },
                },
            },
        }
        self.assertEqual(v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine), [])

    def test_rule4_skips_unreachable_sibling_and_retired_variant(self):
        # Single active variant requires sm_121; parent cuda adds fp8 to opt_in (clashing with ladder),
        # mandatory sm_121 child clears opt_in. Adding an unreachable sm_120 sibling or a retired
        # variant explicitly scoped on sm_120 must NOT cause a false rejection.
        m = valid_model()
        m['variants'] = [
            {
                'name': 'k4', 'label': 'K4', 'default': True, 'status': 'stable',
                'min_kv': 'fp8',
                'requires': {'backend': 'cuda', 'arch': 'sm_121'},
                'weights': {'hf': PIN_A},
                'size': {'device_bytes': 10_000_000_000, 'disk_bytes': 20_000_000_000},
            },
            {
                'name': 'old', 'label': 'Old', 'status': 'retired',
                'min_kv': 'fp8',
                'weights': {'hf': PIN_A},
                'size': {'device_bytes': 10_000_000_000, 'disk_bytes': 20_000_000_000},
            },
        ]
        o = {
            'schema': '2.0.0', 'kind': 'overlays', 'model_id': 'test-model',
            'overlays': {
                'cuda': {
                    'kv': {'opt_in': ['fp8']},
                    'overlays': {
                        'sm_121': {'kv': {'opt_in': []}},
                        'sm_120': {
                            'scoped': [{'for': {'variant': 'old'}, 'kv': {'ladder': ['bf16']}}],
                        },
                    },
                },
            },
        }
        self.assertEqual(v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine), [])

    def test_collect_v2_handles_malformed_model_fields_without_crashing_overlays(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'schema').mkdir()
            shutil.copy2(v2.SCHEMA_PATH, root / 'schema' / 'model.v2.json')
            mdir = root / 'test-model'
            mdir.mkdir()
            m = valid_model()
            m['components'] = 42
            m['variants'][0]['size'] = {'device_bytes': 'not-an-int', 'disk_bytes': 0}
            o = valid_overlays()
            o['overlays']['cuda']['serve'] = {'host': '127.0.0.1'}
            (mdir / 'model.json').write_text(json.dumps(m))
            (mdir / 'overlays.json').write_text(json.dumps(o))
            _, _, _, problems = v2.collect_v2(root, engine=self.engine)
            self.assertTrue(any('test-model/model.json:' in p for p in problems), problems)
            self.assertTrue(any('test-model/overlays.json:' in p and 'serve.host' in p for p in problems), problems)

    def test_float_integer_device_bytes_does_not_skip_multinode_validation(self):
        # JSON Schema accepts 1e10 (float with integer value) as integer; overlay_targets must validate it.
        m = valid_model()
        o = {
            'schema': '2.0.0', 'kind': 'overlays', 'model_id': 'test-model',
            'overlays': {
                'cuda': {
                    'scoped': [
                        {
                            'for': {'variant': 'k4', 'nodes': 2},
                            'kv': {'ladder': ['bf16']},
                            'size': {'device_bytes': 1e10, 'disk_bytes': 2e10},
                        },
                    ],
                },
            },
        }
        probs = v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('min_kv' in p for p in probs), probs)
        # Booleans and non-integer floats remain rejected by _pos_int
        self.assertFalse(v2._pos_int(True))
        self.assertFalse(v2._pos_int(1.5))
        self.assertFalse(v2._pos_int(float('inf')))
        self.assertTrue(v2._pos_int(1e10))

    def test_malformed_kv_entries_do_not_crash_overlay_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'schema').mkdir()
            shutil.copy2(v2.SCHEMA_PATH, root / 'schema' / 'model.v2.json')
            mdir = root / 'test-model'
            mdir.mkdir()
            m = valid_model()
            m['kv']['ladder'] = [{}]
            o = valid_overlays()
            o['overlays']['cuda']['kv'] = {'opt_in': ['bf16']}
            o['overlays']['cuda']['serve'] = {'host': '127.0.0.1'}
            (mdir / 'model.json').write_text(json.dumps(m))
            (mdir / 'overlays.json').write_text(json.dumps(o))
            _, _, _, problems = v2.collect_v2(root, engine=self.engine)
            self.assertTrue(any('test-model/model.json:' in p for p in problems), problems)
            self.assertTrue(any('test-model/overlays.json:' in p and 'serve.host' in p for p in problems), problems)

    def test_retiring_last_variant_skips_effective_live_validation(self):
        # A live model whose sole variant supplies the ASR companion must remain valid when that variant is retired.
        m = valid_model()
        m['model']['workload'] = 'live'
        m['base']['serve'] = {'task': 'live'}
        m['variants'] = [{
            'name': 'k4', 'label': 'K4', 'status': 'stable', 'default': True,
            'weights': {'hf': PIN_A, 'extra': {'asr': PIN_B}},
            'size': {'device_bytes': 10_000_000_000, 'disk_bytes': 20_000_000_000},
        }]
        self.assertEqual(v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine), [])
        m['variants'][0] = {
            'name': 'k4', 'label': 'K4', 'status': 'retired',
            'weights': {'hf': PIN_A, 'extra': {'asr': PIN_B}},
            'size': {'device_bytes': 10_000_000_000, 'disk_bytes': 20_000_000_000},
        }
        self.assertEqual(v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine), [])

    def test_warning_dead_scoped_patches(self):
        m = valid_model()
        m['variants'] = [
            {
                'name': 'k4', 'label': 'K4', 'default': True, 'status': 'stable',
                'requires': {'backend': 'cuda', 'arch': 'sm_121'},
                'weights': {'hf': PIN_A},
                'size': {'device_bytes': 20_000_000_000},
            },
            {
                'name': 'metal-only', 'label': 'Metal', 'status': 'stable',
                'requires': {'backend': 'metal'},
                'weights': {'hf': PIN_A},
                'size': {'device_bytes': 20_000_000_000},
            },
            {
                'name': 'old', 'label': 'Old', 'status': 'retired',
                'weights': {'hf': PIN_A},
                'size': {'device_bytes': 20_000_000_000},
            },
            {
                'name': 'any-cuda', 'label': 'Any CUDA', 'status': 'stable',
                'requires': {'backend': 'cuda'},
                'weights': {'hf': PIN_A},
                'size': {'device_bytes': 20_000_000_000},
            },
        ]
        o = {
            'schema': '2.0.0', 'kind': 'overlays', 'model_id': 'test-model',
            'overlays': {
                'cuda': {
                    'scoped': [
                        {'for': {'variant': 'metal-only'}, 'serve': {'weight_dtype': 'mxfp8'}},
                        {'for': {'variant': 'old'}, 'serve': {'weight_dtype': 'mxfp8'}},
                    ],
                    'overlays': {
                        'sm_120': {
                            'scoped': [
                                {'for': {'variant': 'k4'}, 'serve': {'weight_dtype': 'mxfp8'}},
                                {'for': {'variant': ['any-cuda', 'k4']}, 'serve': {'reuse_prefix': True}},
                            ],
                        },
                        'sm_121': {
                            'scoped': [
                                {'for': {'variant': 'k4'}, 'serve': {'weight_dtype': 'mxfp8'}},
                            ],
                        },
                    },
                },
                'rocm': {
                    'scoped': [
                        {'for': {'nodes': 2}, 'size': {'device_bytes': 12_000_000_000}},
                    ],
                },
                'intel': {
                    'status': 'retired',
                    'scoped': [
                        {'for': {'variant': 'k4'}, 'serve': {'weight_dtype': 'mxfp8'}},
                    ],
                },
            },
        }
        # Schema + hard rules still pass
        self.assertEqual(v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine), [])
        warns = v2.check_overlay_warnings(o, m)
        self.assertTrue(any('overlays.cuda.scoped[0]' in w and 'metal-only' in w for w in warns), warns)
        self.assertTrue(any('overlays.cuda.scoped[1]' in w and 'old' in w and 'retired' in w for w in warns), warns)
        self.assertTrue(any('overlays.cuda.overlays.sm_120.scoped[0]' in w and 'k4' in w for w in warns), warns)
        self.assertTrue(any('overlays.cuda.overlays.sm_120.scoped[1].for.variant' in w and 'k4' in w for w in warns), warns)
        self.assertTrue(any('overlays.rocm.scoped[0]' in w and 'no active variant' in w for w in warns), warns)
        # Reachable sm_121 patch and retired intel overlay branch must NOT warn
        self.assertFalse(any(w.startswith('overlays.cuda.overlays.sm_121') for w in warns), warns)
        self.assertFalse(any(w.startswith('overlays.intel') for w in warns), warns)

    def test_no_warning_for_unsized_nodes_or_unreachable_shape(self):
        # Patches for node counts without a size are live, and a shape override under an unreachable Metal branch
        # of a CUDA-only model does not false-positive.
        m = valid_model()
        m['base']['lower'] = {'shape': [['k:a', 1], ['k:b', 2]]}
        m['variants'] = [{
            'name': 'k4', 'label': 'K4', 'default': True, 'status': 'stable',
            'requires': {'backend': 'cuda', 'arch': 'sm_121'},
            'weights': {'hf': PIN_A},
            'size': {'device_bytes': 20_000_000_000},
        }]
        o = {
            'schema': '2.0.0', 'kind': 'overlays', 'model_id': 'test-model',
            'overlays': {
                'cuda': {
                    'scoped': [
                        {'for': {'variant': 'k4', 'nodes': 2, 'fabric': 'ring'}, 'size': {'device_bytes': 12_000_000_000}},
                        {'for': {'variant': 'k4', 'nodes': 2, 'fabric': 'mesh'}, 'serve': {'reuse_prefix': True}},
                        {'for': {'variant': 'k4', 'nodes': 4, 'fabric': 'mesh'}, 'serve': {'reuse_prefix': False}},
                    ],
                    'overlays': {
                        'sm_121': {
                            'scoped': [
                                {'for': {'variant': 'k4', 'nodes': 4, 'fabric': 'mesh'}, 'size': {'device_bytes': 8_000_000_000}},
                            ],
                        },
                    },
                },
                'metal': {
                    'lower': {'shape': [['k:a', 9]]},
                },
            },
        }
        self.assertEqual(v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine), [])
        warns = v2.check_overlay_warnings(o, m)
        self.assertEqual(warns, [])

    def test_warning_lower_shape_parent_truncation(self):
        # 1. Base -> overlay node drops a key; child restating all keys is clean
        m = valid_model()
        m['base']['lower'] = {'shape': [['k:a', 1], ['k:b', 2]]}
        o = {
            'schema': '2.0.0', 'kind': 'overlays', 'model_id': 'test-model',
            'overlays': {
                'cuda': {
                    'lower': {'compute': 'bf16'},  # preserves base lower.shape
                    'overlays': {
                        'sm_120': {
                            'lower': {'shape': [['k:a', 10]]},  # drops k:b from base!
                        },
                        'sm_121': {
                            'lower': {'shape': [['k:a', 1], ['k:b', 3], ['k:c', 4]]},  # restates k:a and k:b -> ok
                        },
                    },
                },
            },
        }
        warns = v2.check_overlay_warnings(o, m)
        self.assertEqual(len(warns), 1, warns)
        self.assertIn('overlays.cuda.overlays.sm_120.lower.shape', warns[0])
        self.assertIn('k:b', warns[0])
        self.assertIn('from base', warns[0])

        # 2. Parent overlay -> child overlay + scoped patch + draft.lower.shape truncation
        m2 = valid_model()
        o2 = {
            'schema': '2.0.0', 'kind': 'overlays', 'model_id': 'test-model',
            'overlays': {
                'cuda': {
                    'lower': {'shape': [['k:a', 1], ['k:b', 2]]},
                    'draft': {'lower': {'shape': [['d:x', 1], ['d:y', 2]]}},
                    'overlays': {
                        'sm_121': {
                            'lower': {'shape': [['k:a', 1], ['k:b', 2]]},  # restates both -> ok
                            'draft': {'lower': {'shape': [['d:x', 4]]}},  # drops d:y!
                            'scoped': [
                                {'for': {'variant': 'k4'}, 'lower': {'shape': [['k:c', 9]]}},  # drops k:a, k:b!
                            ],
                        },
                    },
                },
            },
        }
        warns2 = v2.check_overlay_warnings(o2, m2)
        self.assertTrue(any('sm_121.draft.lower.shape' in w and 'd:y' in w for w in warns2), warns2)
        self.assertTrue(any('sm_121.scoped[0].lower.shape' in w and 'k:a' in w and 'k:b' in w for w in warns2), warns2)
        self.assertEqual(len(warns2), 2, warns2)

        # 3. Explicit null clears inherited shape without warning
        m3 = valid_model()
        m3['base']['lower'] = {'shape': [['k:a', 1], ['k:b', 2]]}
        o3 = {
            'schema': '2.0.0', 'kind': 'overlays', 'model_id': 'test-model',
            'overlays': {
                'cuda': {
                    'lower': {'shape': None},
                    'overlays': {
                        'sm_121': {'lower': {'shape': [['k:c', 3]]}},
                    },
                },
            },
        }
        self.assertEqual(v2.check_overlay_warnings(o3, m3), [])

        # 4. Model-level variant / component rung truncation caught by check_model_warnings
        m4 = valid_model()
        m4['base']['lower'] = {'shape': [['k:a', 1], ['k:b', 2]]}
        m4['variants'][0]['lower'] = {'shape': [['k:a', 5]]}  # drops k:b
        m4['components'][0]['ladder'][0]['lower'] = {'shape': [['k:c', 7]]}  # drops k:a, k:b from base for k4
        mwarns = v2.check_model_warnings(m4)
        self.assertTrue(any('variants.bf16.lower.shape' in w and 'k:b' in w for w in mwarns), mwarns)
        self.assertTrue(any('components.ple.ladder.bf16.lower.shape' in w and 'k:a' in w for w in mwarns), mwarns)

    def test_warning_missing_kv_without_context_exception(self):
        # llm without kv and without context_exception -> warning
        m = valid_model()
        del m['kv']
        del m['variants'][1]['min_kv']
        m['base']['serve'] = {'task': 'generate'}
        warns = v2.check_model_warnings(m)
        self.assertEqual(len(warns), 1, warns)
        self.assertIn("workload 'llm'", warns[0])
        self.assertIn('context_exception', warns[0])

        # Adding context_exception silences the warning
        m_exc = copy.deepcopy(m)
        m_exc['model']['context_exception'] = {'reason': 'Fixed-window parser'}
        self.assertEqual(v2.check_model_warnings(m_exc), [])

        # live without kv and without context_exception -> warning
        m_live = copy.deepcopy(m)
        m_live['model']['workload'] = 'live'
        warns_live = v2.check_model_warnings(m_live)
        self.assertEqual(len(warns_live), 1, warns_live)
        self.assertIn("workload 'live'", warns_live[0])

        # Non-llm/live workload without kv -> no warning
        m_embed = copy.deepcopy(m)
        m_embed['model']['workload'] = 'embed'
        self.assertEqual(v2.check_model_warnings(m_embed), [])

        # llm with kv -> no warning
        self.assertEqual(v2.check_model_warnings(valid_model()), [])

    def test_cli_warnings_and_strict_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'schema').mkdir()
            shutil.copy2(v2.SCHEMA_PATH, root / 'schema' / 'model.v2.json')
            cli_json = root / 'cli.json'
            cli_json.write_text(json.dumps(test_vocab.SAMPLE_CLI_JSON))

            mdir = root / 'test-model'
            mdir.mkdir()
            m = valid_model()
            del m['kv']
            del m['variants'][1]['min_kv']
            o = valid_overlays()
            del o['overlays']['cuda']['overlays']['sm_12*']['kv']
            (mdir / 'model.json').write_text(json.dumps(m))
            (mdir / 'overlays.json').write_text(json.dumps(o))

            # Default mode exits 0 and prints no warnings
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                v2.main(['--cli-json', str(cli_json)], root=root)
            self.assertIn('1 model(s), 1 overlay(s) ok', out.getvalue())
            self.assertEqual(err.getvalue(), '')

            # --warnings prints warnings to stderr and still exits 0
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                v2.main(['--warnings', '--cli-json', str(cli_json)], root=root)
            self.assertIn('1 model(s), 1 overlay(s) ok', out.getvalue())
            self.assertIn('v2: warning: test-model/model.json:', err.getvalue())

            # --strict prints warnings to stderr and exits 1
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                with self.assertRaises(SystemExit) as cm:
                    v2.main(['--strict', '--cli-json', str(cli_json)], root=root)
            self.assertEqual(cm.exception.code, 1)
            self.assertIn('v2: warning: test-model/model.json:', err.getvalue())
            self.assertIn('--strict', err.getvalue())

            # --strict-models fails only when a listed model has warnings
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                v2.main(['--strict-models', 'other-model', '--cli-json', str(cli_json)], root=root)
            self.assertIn('v2: warning: test-model/model.json:', err.getvalue())
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                with self.assertRaises(SystemExit) as cm:
                    v2.main(['--strict-models', 'test-model', '--cli-json', str(cli_json)], root=root)
            self.assertEqual(cm.exception.code, 1)
            self.assertIn('--strict-models', err.getvalue())

            # Clean model passes --strict with exit 0
            (mdir / 'model.json').write_text(json.dumps(valid_model()))
            (mdir / 'overlays.json').write_text(json.dumps(valid_overlays()))
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                v2.main(['--strict', '--cli-json', str(cli_json)], root=root)
            self.assertIn('1 model(s), 1 overlay(s) ok', out.getvalue())
            self.assertEqual(err.getvalue(), '')

    def test_scoped_patch_components_allowed_and_checked(self):
        m = valid_model()
        m['components'] = [{
            'name': 'spec',
            'ladder': [{'name': 'draft', 'serve': {'mtp': 2}, 'size': {'device_bytes': 1_000_000_000}}],
        }]
        o = valid_overlays()
        o['overlays']['cuda']['scoped'] = [{
            'for': {'variant': 'k4', 'nodes': 2},
            'components': {
                'spec': {'draft': {'size': {'device_bytes': 500_000_000}}},
            },
        }]
        self.assertEqual(v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine), [])

        bad_sec = copy.deepcopy(o)
        bad_sec['overlays']['cuda']['scoped'][0]['components']['spec']['draft']['serve'] = {'port': 9999}
        probs = v2.check_overlays_doc(bad_sec, m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('disallowed serve key' in p for p in probs), probs)

        bad_comp = copy.deepcopy(o)
        bad_comp['overlays']['cuda']['scoped'][0]['components'] = {
            'removed_comp': {'bf16': {'size': {'host_bytes': 1_000_000}}},
        }
        probs = v2.check_overlays_doc(bad_comp, m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any("unknown component 'removed_comp'" in p for p in probs), probs)

        bad_rung = copy.deepcopy(o)
        bad_rung['overlays']['cuda']['scoped'][0]['components'] = {
            'spec': {'removed_rung': {'size': {'device_bytes': 500_000_000}}},
        }
        probs = v2.check_overlays_doc(bad_rung, m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any("unknown rung 'removed_rung'" in p for p in probs), probs)

    def test_model_capabilities_allowed_and_validated(self):
        m = valid_model()
        m['model']['capabilities'] = ['vision', 'ocr']
        self.assertEqual(v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine), [])

        bad = copy.deepcopy(m)
        bad['model']['capabilities'] = ['vision', 'vision']
        self.assertTrue(v2.check_model_doc(bad, self.validator, self.schema_ver, engine=self.engine))

        bad_val = copy.deepcopy(m)
        bad_val['model']['capabilities'] = ['telepathy']
        self.assertTrue(v2.check_model_doc(bad_val, self.validator, self.schema_ver, engine=self.engine))

    def test_default_variant_and_rungs(self):
        m = valid_model()
        m['variants'] += [
            {'name': 'metal-only', 'requires': {'backend': 'metal'}, 'weights': {'hf': PIN_A}},
            {'name': 'sm120-only', 'requires': {'backend': 'cuda', 'arch': 'sm_120'}, 'weights': {'hf': PIN_A}},
            {'name': 'old', 'status': 'retired', 'weights': {'hf': PIN_A}},
        ]
        m['components'][1]['ladder'].append({'name': 'mtp3', 'serve': {'mtp': 3}})
        self.assertEqual(v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine), [])

        def check(entry, node=None):
            o = valid_overlays()
            chip = o['overlays']['cuda']['overlays']['sm_12*']['overlays']['sm_121']
            chip.update(node or {})
            if entry:
                chip['scoped'].append(entry)
            return v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine)

        self.assertEqual(check({'for': {'nodes': 6}, 'default_variant': 'bf16'}, {'default_variant': 'k4'}), [])
        self.assertEqual(check({'for': {'memory_gb': 128}, 'default_variant': 'bf16', 'rungs': {'speculate': 'mtp3'}}), [])
        self.assertEqual(check({'for': {'variant': 'k4'}, 'rungs': {'speculate': 'mtp3', 'ple': 'nf4_row'}}), [])

        for name, needle in (('nope', 'unknown variant'), ('old', 'retired variant'),
                             ('metal-only', 'cannot run here'), ('sm120-only', 'cannot run here')):
            with self.subTest(name):
                self.assertTrue(any(needle in p for p in check(None, {'default_variant': name})))
                self.assertTrue(any(needle in p for p in check({'for': {'nodes': 6}, 'default_variant': name})))
        self.assertTrue(check({'for': {'variant': 'k4', 'nodes': 6}, 'default_variant': 'k4'}))
        self.assertTrue(check({'for': {'nodes': 1}, 'tested': {'variant': 'k4'}}))

        for scope, rungs, needle in (
            ({'nodes': 1}, {'nope': 'x'}, "unknown component 'nope'"),
            ({'nodes': 1}, {'speculate': 'none'}, "unknown rung 'none'"),
            ({'variant': 'bf16'}, {'ple': 'bf16'}, "does not apply to variant 'bf16'"),
        ):
            with self.subTest(rungs):
                bad = check({'for': scope, 'rungs': rungs})
                self.assertTrue(any(needle in p for p in bad), bad)

    def test_example_repo_is_valid(self):
        found = sorted((v2.ROOT / 'examples').glob('*/*/model.json'))
        self.assertTrue(found)
        for mf in found:
            with self.subTest(mf.parent.name):
                m, o = (json.loads((mf.parent / name).read_text()) for name in ('model.json', 'overlays.json'))
                self.assertEqual(m['model']['id'], mf.parent.name)
                self.assertEqual(v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine), [])
                self.assertEqual(v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine), [])


if __name__ == '__main__':
    unittest.main()
