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

    def test_rule3_missing_size(self):
        m = valid_model()
        del m['variants'][0]['size']
        bad = v2.check_model_doc(m, self.validator, self.schema_ver)
        self.assertTrue(any('needs size or evidence' in p for p in bad), bad)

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

    def test_rule8_overlay_cannot_pin_resolver_knobs(self):
        m = valid_model()
        o = valid_overlays()
        o['overlays']['cuda']['overlays']['sm_8*']['serve'] = {'max_model_len': 131072}
        bad = v2.check_overlays_doc(o, m, self.validator, self.schema_ver)
        self.assertTrue(any('resolver owns max_model_len' in p for p in bad), bad)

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

    def test_schema_rejects_knobs_in_model_with_kv(self):
        m = valid_model()
        m['base']['serve']['kv_dtype'] = 'fp8'
        bad = v2.check_model_doc(m, self.validator, self.schema_ver)
        self.assertTrue(len(bad) > 0)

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
            'asr_manifest': '../bad',
            'asr_batch': 0,
            'live_tts_ahead_ms': -1,
            'asr_priority': 'yes',
        }
        bad = v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine)
        for key in ('draft', 'vision_path', 'kv_store', 'asr_manifest', 'asr_batch', 'live_tts_ahead_ms', 'asr_priority'):
            self.assertTrue(any(f'serve.{key}:' in p for p in bad), (key, bad))

        m = valid_model()
        m['variants'][0]['serve'] = {
            'draft': 'auto',
            'vision_path': 'off',
            'kv_store': 'ram:,size=16G,keep=sessions',
            'guided': None,
        }
        m['variants'][1]['serve'] = {'manifest': 'k4', 'draft': None, 'kv_store': None}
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

    def test_rule3_exact_prefix_and_component_rung_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            ev = Path(tmp) / 'evidence'
            ev.mkdir()
            # Variant k4.v2 has evidence file; variant k4 has inline size -> must NOT collide with k4.v2!
            m = valid_model()
            m['variants'].append({
                'name': 'k4.v2',
                'label': 'EXLR8 k4.v2',
                'weights': {'hf': PIN_A},
            })
            (ev / 'k4.v2.cuda.json').write_text('{}\n')
            self.assertEqual(v2.check_model_doc(m, self.validator, self.schema_ver, evidence_dir=ev, engine=self.engine), [])

            # Component rung ple.bf16 has neither size nor evidence -> rejected!
            m_missing = copy.deepcopy(m)
            del m_missing['components'][0]['ladder'][0]['size']
            bad = v2.check_model_doc(m_missing, self.validator, self.schema_ver, evidence_dir=ev, engine=self.engine)
            self.assertTrue(any('components.ple.ladder.bf16' in p and 'needs size or evidence' in p for p in bad), bad)

            # Adding evidence file for ple.bf16 satisfies Rule 3 when inline size is omitted
            (ev / 'ple.bf16.cuda.json').write_text('{}\n')
            self.assertEqual(v2.check_model_doc(m_missing, self.validator, self.schema_ver, evidence_dir=ev, engine=self.engine), [])

            # Component rung ple.bf16 has BOTH inline size and evidence file -> rejected!
            bad = v2.check_model_doc(m, self.validator, self.schema_ver, evidence_dir=ev, engine=self.engine)
            self.assertTrue(any('components.ple.ladder.bf16' in p and 'both inline size and evidence' in p for p in bad), bad)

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
            del m['variants'][0]['size']  # model.json error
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

    def test_iter_overlay_states_skips_impossible_multinode_fabric_combinations(self):
        # A 2-node patch without fabric + a ring-scoped patch providing the ONLY 2-node size:
        # (nodes=2, fabric=None) has no multi-node size (resolver rejects with missing_multinode_size),
        # so only (1, None) and (2, 'ring') are validated!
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
        self.assertEqual(v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine), [])

    def test_rule4_kv_validation_skips_impossible_multinode_fabric_combinations(self):
        # A 2-node patch removes fp8 (variant min_kv = fp8), then the ring-scoped patch providing
        # the ONLY 2-node size restores fp8. (2, None) is impossible -> passes!
        m = valid_model()
        o = {
            'schema': '2.0.0', 'kind': 'overlays', 'model_id': 'test-model',
            'overlays': {
                'cuda': {
                    'scoped': [
                        {'for': {'variant': 'k4', 'nodes': 2}, 'kv': {'ladder': ['bf16']}},
                        {
                            'for': {'variant': 'k4', 'nodes': 2, 'fabric': 'ring'},
                            'kv': {'ladder': ['fp8']},
                            'size': {'device_bytes': 10_000_000_000, 'disk_bytes': 20_000_000_000},
                        },
                    ],
                },
            },
        }
        self.assertEqual(v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine), [])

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
        # JSON Schema accepts 1e10 (float with integer value) as integer; node_fabric_targets must validate it.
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

    def test_warning_dead_scoped_nodes_and_fabric_and_unreachable_shape(self):
        # A 2-node mesh patch with only a 2-node ring size is dead; a 2-node mesh patch whose
        # size is supplied by a matching descendant (sm_121) is NOT dead; and a shape override
        # under an unreachable Metal branch of a CUDA-only model does NOT false-positive.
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
        self.assertTrue(any('overlays.cuda.scoped[1]' in w and 'mesh' in w for w in warns), warns)
        self.assertFalse(any('overlays.cuda.scoped[2]' in w for w in warns), warns)
        self.assertFalse(any('overlays.metal' in w for w in warns), warns)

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

        bad = copy.deepcopy(o)
        bad['overlays']['cuda']['scoped'][0]['components']['spec']['draft']['serve'] = {'slots': 4}
        probs = v2.check_overlays_doc(bad, m, self.validator, self.schema_ver, engine=self.engine)
        self.assertTrue(any('resolver owns slots' in p for p in probs), probs)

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

    def test_schema_2_1_default_variant_and_tested_valid(self):
        m = valid_model()
        m['variants'].append({
            'name': 'k4-cuda',
            'label': 'CUDA-only k4',
            'requires': {'backend': 'cuda', 'arch': 'sm_12*'},
            'weights': {'hf': PIN_A},
            'size': {'device_bytes': 18_000_000_000},
        })
        m['components'][1]['for'] = {'variant': ['k4', 'bf16']}
        o = {
            'schema': '2.1.0',
            'kind': 'overlays',
            'model_id': 'test-model',
            'overlays': {
                'cuda': {
                    'default_variant': 'bf16',
                    'overlays': {
                        'sm_12*': {
                            'default_variant': 'k4-cuda',
                            'kv': {'opt_in': ['nvfp4'], 'bytes_per_token': {'nvfp4': 6086}},
                            'overlays': {
                                'sm_121': {
                                    'scoped': [
                                        {
                                            'for': {'variant': 'k4', 'nodes': 2},
                                            'size': {'device_bytes': 12_000_000_000},
                                        },
                                        {
                                            'for': {'variant': 'k4', 'nodes': 2},
                                            'tested': {
                                                'variant': 'k4',
                                                'ram_step': 128,
                                                'min_room_bytes': 113_000_000_000,
                                                'kv_dtype': 'fp8',
                                                'slots': 8,
                                                'kv_cache_tokens': 5_152_768,
                                                'max_model_len': 1_048_576,
                                                'components': {'ple': 'bf16', 'speculate': 'dflash2'},
                                            },
                                        },
                                        {
                                            'for': {'nodes': 1},
                                            'tested': {
                                                'variant': 'bf16',
                                                'ram_step': 96,
                                                'min_room_bytes': 90_000_000_000,
                                                'kv_dtype': 'bf16',
                                                'slots': 2,
                                                'kv_cache_tokens': 262_144,
                                                'max_model_len': 262_144,
                                                'components': {'speculate': 'none'},
                                            },
                                        },
                                        {
                                            'for': {'variant': 'k4-cuda', 'nodes': 1},
                                            'tested': {
                                                'variant': 'k4-cuda',
                                                'ram_step': 32,
                                                'min_room_bytes': 28_000_000_000,
                                                'kv_dtype': 'fp8',
                                                'slots': 1,
                                                'kv_cache_tokens': 131_072,
                                                'max_model_len': 131_072,
                                            },
                                        },
                                    ],
                                },
                            },
                        },
                    },
                },
            },
        }
        self.assertEqual(v2.check_model_doc(m, self.validator, self.schema_ver, engine=self.engine), [])
        self.assertEqual(v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine), [])
        self.assertEqual(v2.check_overlay_warnings(o, m), [])

    def test_schema_2_1_default_variant_and_tested_rules(self):
        def base_pair():
            m = valid_model()
            m['kv'] = {
                'ladder': ['bf16', 'fp8', 'int4'],
                'bytes_per_token': {'bf16': 24344, 'fp8': 12172, 'int4': 6086},
            }
            m['variants'].extend([
                {
                    'name': 'metal-only',
                    'label': 'Metal only',
                    'requires': {'backend': 'metal'},
                    'weights': {'hf': PIN_A},
                    'size': {'device_bytes': 20_000_000_000},
                },
                {
                    'name': 'sm120-only',
                    'label': 'SM120 only',
                    'requires': {'backend': 'cuda', 'arch': 'sm_120'},
                    'weights': {'hf': PIN_A},
                    'size': {'device_bytes': 20_000_000_000},
                },
                {
                    'name': 'old',
                    'label': 'Retired',
                    'status': 'retired',
                    'weights': {'hf': PIN_A},
                    'size': {'device_bytes': 20_000_000_000},
                },
            ])
            o = {
                'schema': '2.1.0',
                'kind': 'overlays',
                'model_id': 'test-model',
                'overlays': {
                    'cuda': {
                        'default_variant': 'k4',
                        'overlays': {
                            'sm_12*': {
                                'kv': {'opt_in': ['nvfp4'], 'bytes_per_token': {'nvfp4': 6086}},
                                'overlays': {
                                    'sm_121': {
                                        'scoped': [
                                            {
                                                'for': {'variant': 'k4', 'nodes': 2},
                                                'size': {'device_bytes': 12_000_000_000},
                                            },
                                            {
                                                'for': {'variant': 'k4', 'nodes': 2},
                                                'tested': {
                                                    'variant': 'k4',
                                                    'ram_step': 128,
                                                    'min_room_bytes': 113_000_000_000,
                                                    'kv_dtype': 'fp8',
                                                    'slots': 8,
                                                    'kv_cache_tokens': 5_152_768,
                                                    'max_model_len': 1_048_576,
                                                    'components': {'ple': 'bf16', 'speculate': 'dflash2'},
                                                },
                                            },
                                        ],
                                    },
                                },
                            },
                        },
                    },
                },
            }
            return m, o

        def pin_entry(o):
            return o['overlays']['cuda']['overlays']['sm_12*']['overlays']['sm_121']['scoped'][1]

        def set_schema_2_0_default_only(m, o):
            o['schema'] = '2.0.0'
            o['overlays']['cuda']['overlays']['sm_12*']['overlays']['sm_121']['scoped'].pop()

        def set_schema_2_0_tested_only(m, o):
            o['schema'] = '2.0.0'
            del o['overlays']['cuda']['default_variant']

        def set_dv(name):
            def _mut(m, o):
                o['overlays']['cuda']['overlays']['sm_12*']['overlays']['sm_121']['default_variant'] = name
            return _mut

        def remove_kv(m, o):
            del m['kv']
            del m['variants'][1]['min_kv']
            del o['overlays']['cuda']['overlays']['sm_12*']['kv']

        def mut_pin(fn):
            def _mut(m, o):
                fn(m, o, pin_entry(o))
            return _mut

        def narrower_ladder(m, o):
            del m['variants'][1]['min_kv']
            family = o['overlays']['cuda']['overlays']['sm_12*']
            family['scoped'] = family['overlays']['sm_121'].pop('scoped')
            family['overlays']['sm_121']['kv'] = {'ladder': ['bf16'], 'opt_in': ['fp8']}

        cases = [
            # Schema-enforced rules
            ('tested_missing_for_nodes', mut_pin(lambda m, o, e: e['for'].pop('nodes')), 'nodes'),
            ('tested_for_nodes_array', mut_pin(lambda m, o, e: e['for'].__setitem__('nodes', [2, 4])), 'integer'),
            ('tested_bad_ram_step', mut_pin(lambda m, o, e: e['tested'].__setitem__('ram_step', 100)), 'ram_step'),
            ('tested_kv_tokens_not_mult_64', mut_pin(lambda m, o, e: e['tested'].__setitem__('kv_cache_tokens', 5_152_769)), 'multiple of 64'),
            ('tested_kv_tokens_zero', mut_pin(lambda m, o, e: e['tested'].__setitem__('kv_cache_tokens', 0)), 'kv_cache_tokens'),
            ('tested_extra_property', mut_pin(lambda m, o, e: e['tested'].__setitem__('extra', 1)), 'Additional properties'),
            ('tested_missing_required', mut_pin(lambda m, o, e: e['tested'].pop('min_room_bytes')), 'min_room_bytes'),
            ('tested_zero_min_room_bytes', mut_pin(lambda m, o, e: e['tested'].__setitem__('min_room_bytes', 0)), 'min_room_bytes'),
            # Version gating (Rule 11)
            ('schema_2_0_with_default_variant', set_schema_2_0_default_only, 'below 2.1.0'),
            ('schema_2_0_with_tested', set_schema_2_0_tested_only, 'below 2.1.0'),
            # default_variant (Rule 12)
            ('default_variant_unknown', set_dv('nope'), 'unknown variant'),
            ('default_variant_retired', set_dv('old'), 'retired variant'),
            ('default_variant_wrong_backend', set_dv('metal-only'), 'cannot run here'),
            ('default_variant_wrong_chip', set_dv('sm120-only'), 'cannot run here'),
            # tested (Rule 13)
            ('tested_model_no_kv', remove_kv, 'no kv table'),
            ('tested_variant_unknown', mut_pin(lambda m, o, e: (e['for'].pop('variant'), e['tested'].__setitem__('variant', 'nope'))), 'unknown variant'),
            ('tested_variant_retired', mut_pin(lambda m, o, e: (e['for'].__setitem__('variant', 'old'), e['tested'].__setitem__('variant', 'old'))), 'retired variant'),
            ('tested_variant_wrong_node', mut_pin(lambda m, o, e: (e['for'].__setitem__('variant', 'sm120-only'), e['tested'].__setitem__('variant', 'sm120-only'))), 'cannot run here'),
            ('tested_variant_not_in_for_variant', mut_pin(lambda m, o, e: e['for'].__setitem__('variant', 'bf16')), 'not in for.variant'),
            ('tested_components_omitted', mut_pin(lambda m, o, e: e['tested'].pop('components')), 'missing component'),
            ('tested_components_missing_one', mut_pin(lambda m, o, e: e['tested']['components'].pop('speculate')), "missing component 'speculate'"),
            ('tested_components_unknown_comp', mut_pin(lambda m, o, e: e['tested']['components'].__setitem__('bogus', 'r1')), 'components.bogus: component does not apply'),
            ('tested_components_inapplicable_comp', mut_pin(lambda m, o, e: (e['for'].__setitem__('variant', 'bf16'), e['tested'].__setitem__('variant', 'bf16'))), "does not apply to variant 'bf16'"),
            ('tested_components_unknown_rung', mut_pin(lambda m, o, e: e['tested']['components'].__setitem__('speculate', 'nope')), "unknown rung 'nope'"),
            ('tested_components_required_none', mut_pin(lambda m, o, e: e['tested']['components'].__setitem__('ple', 'none')), 'cannot be "none"'),
            ('tested_kv_dtype_not_in_ladder', mut_pin(lambda m, o, e: e['tested'].__setitem__('kv_dtype', 'f32')), "may not pick 'f32'"),
            ('tested_kv_dtype_past_min_kv', mut_pin(lambda m, o, e: e['tested'].__setitem__('kv_dtype', 'int4')), "may not pick 'int4'"),
            ('tested_kv_dtype_opt_in', mut_pin(lambda m, o, e: e['tested'].__setitem__('kv_dtype', 'nvfp4')), "may not pick 'nvfp4'"),
            ('tested_kv_dtype_dropped_by_narrower_chip', narrower_ladder, "may not pick 'fp8' for 'k4' on overlays.cuda.overlays.sm_12*.overlays.sm_121 (['bf16'])"),
            ('tested_slots_exceeds_max_slots', mut_pin(lambda m, o, e: e['tested'].__setitem__('slots', 17)), 'exceeds model.max_slots'),
            ('tested_max_model_len_exceeds_native', mut_pin(lambda m, o, e: e['tested'].__setitem__('max_model_len', 1_048_577)), 'exceeds native_max_model_len'),
            ('tested_max_model_len_exceeds_kv_tokens', mut_pin(lambda m, o, e: (e['tested'].__setitem__('slots', 1), e['tested'].__setitem__('kv_cache_tokens', 262_144), e['tested'].__setitem__('max_model_len', 524_288))), 'or kv_cache_tokens'),
            ('tested_kv_tokens_exceeds_slots_times_native', mut_pin(lambda m, o, e: (e['tested'].__setitem__('slots', 2), e['tested'].__setitem__('kv_cache_tokens', 2_097_216))), 'slots * native_max_model_len'),
            ('tested_max_model_len_below_min_context', mut_pin(lambda m, o, e: e['tested'].__setitem__('max_model_len', 65_536)), '65536 is below min_context'),
        ]

        # Sanity-check that the unmodified base pair passes
        m0, o0 = base_pair()
        self.assertEqual(v2.check_model_doc(m0, self.validator, self.schema_ver, engine=self.engine), [])
        self.assertEqual(v2.check_overlays_doc(o0, m0, self.validator, self.schema_ver, engine=self.engine), [])

        # Slots share the KV pool, so a tested pin may give each less than min_context.
        pin_entry(o0)['tested'].update(slots=4, kv_cache_tokens=262_144, max_model_len=262_144)
        self.assertEqual(v2.check_overlays_doc(o0, m0, self.validator, self.schema_ver, engine=self.engine), [])

        for name, mutate, needle in cases:
            with self.subTest(case=name):
                m, o = base_pair()
                mutate(m, o)
                bad = v2.check_overlays_doc(o, m, self.validator, self.schema_ver, engine=self.engine)
                self.assertTrue(any(needle in p for p in bad), (name, needle, bad))


if __name__ == '__main__':
    unittest.main()
