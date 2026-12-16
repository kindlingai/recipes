#!/usr/bin/env python3
"""Unit tests for schema v2 validation and the 10 cross-field lint rules."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2  # noqa: E402

PIN_A = 'kindlingai/Test-Model@' + 'a' * 40
PIN_B = 'kindlingai/Test-Model@' + 'b' * 40
PIN_D = 'kindlingai/Test-Draft@' + 'd' * 40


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

    def test_valid_docs_pass(self):
        m = valid_model()
        o = valid_overlays()
        self.assertEqual(v2.check_model_doc(m, self.validator, self.schema_ver), [])
        self.assertEqual(v2.check_overlays_doc(o, m, self.validator, self.schema_ver), [])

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
        self.assertTrue(any('no weights.hf pin' in p for p in bad), bad)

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
        m['schema'] = '2.1.0'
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


if __name__ == '__main__':
    unittest.main()
