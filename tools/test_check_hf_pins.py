#!/usr/bin/env python3
"""Offline unit tests for tools/check_hf_pins.py and tools/check_tesserax.py."""
import io
import json
import stat
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_pins as chp  # noqa: E402
import check_tesserax as ct  # noqa: E402
import test_v2  # noqa: E402


class CheckHfPinsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write_model(self, slug, mdoc, odoc=None):
        d = self.root / slug
        d.mkdir(parents=True, exist_ok=True)
        (d / 'model.json').write_text(json.dumps(mdoc, indent=2) + '\n')
        if odoc is not None:
            (d / 'overlays.json').write_text(json.dumps(odoc, indent=2) + '\n')

    def test_collects_variants_components_and_overlays_and_verifies_gated(self):
        m = test_v2.valid_model()
        o = test_v2.valid_overlays()
        pin_ov = 'kindlingai/Test-Overlay@' + 'c' * 40
        o['overlays']['cuda']['overlays']['sm_8*']['scoped'] = [
            {'for': {'variant': 'k4'}, 'weights': {'hf': pin_ov}},
        ]
        self.write_model('test-model', m, o)

        siblings = {
            'model.safetensors',
            'manifests/exlr8-manifest-k4.json',
        }
        seen = []

        def fake_fetch(repo, sha):
            seen.append((repo, sha))
            return siblings, False

        errors, n_refs = chp.check_dirs(['test-model'], root=self.root, fetcher=fake_fetch)
        self.assertEqual(errors, [])
        self.assertEqual(n_refs, 4)
        self.assertIn(('kindlingai/Test-Overlay', 'c' * 40), seen)

        # Ungated model pointing to gated HF repo fails
        errors, _ = chp.check_dirs(['test-model'], root=self.root, fetcher=lambda r, s: (siblings, 'auto'))
        self.assertTrue(any('model.gated is false' in e for _, e in errors), errors)

        # Gated model pointing to gated HF repo passes; ungated HF repo fails
        m['model']['gated'] = True
        self.write_model('test-model', m, o)
        errors, _ = chp.check_dirs(['test-model'], root=self.root, fetcher=lambda r, s: (siblings, 'auto'))
        self.assertEqual(errors, [])
        errors, _ = chp.check_dirs(['test-model'], root=self.root, fetcher=lambda r, s: (siblings, False))
        self.assertTrue(any('model.gated is true' in e for _, e in errors), errors)

    def test_warns_when_a_chat_model_has_no_sampling_defaults(self):
        siblings = {'model.safetensors', 'manifests/exlr8-manifest-k4.json'}

        def warned(m, extra=()):
            self.write_model('test-model', m)
            warnings = []
            errors, _ = chp.check_dirs(
                ['test-model'], root=self.root, fetcher=lambda r, s: (siblings | set(extra), False), warnings=warnings,
            )
            self.assertEqual(errors, [])
            return warnings

        m = test_v2.valid_model()
        self.assertEqual(len(warned(m)), 2)  # one per weights repo: PIN_A and PIN_B
        self.assertEqual(warned(m, ['generation_config.json']), [])
        m['base']['config'] = {'generation_config.json': {'temperature': 0.8}}
        self.assertEqual(warned(m), [])
        del m['base']['config']
        m['model']['workload'] = 'embed'
        self.assertEqual(warned(m), [])

    def test_manifest_and_weight_file_checks(self):
        m = test_v2.valid_model()
        m['variants'][0]['weights']['file'] = 'missing.pt'
        self.write_model('test-model', m)

        errors, _ = chp.check_dirs(
            ['test-model'],
            root=self.root,
            fetcher=lambda r, s: ({'weights.safetensors'}, False),
        )
        self.assertTrue(any('weights.file `missing.pt` not found' in e for _, e in errors), errors)
        self.assertTrue(any('manifest `k4` not found' in e for _, e in errors), errors)

    def test_component_backed_scoped_manifest_override_and_null_deletion(self):
        # Variant k4 has no weights.hf of its own; required component ple provides PIN_A and PIN_B.
        # An overlay scoped patch overrides serve.manifest to k4_alt without touching weights.hf.
        m = test_v2.valid_model()
        o = test_v2.valid_overlays()
        o['overlays']['cuda']['overlays']['sm_8*']['scoped'] = [
            {'for': {'variant': 'k4'}, 'serve': {'manifest': 'k4_alt'}},
        ]
        self.write_model('test-model', m, o)

        # Missing k4_alt manifest on PIN_A / PIN_B must fail!
        siblings_only_k4 = {'model.safetensors', 'manifests/exlr8-manifest-k4.json'}
        errors, _ = chp.check_dirs(['test-model'], root=self.root, fetcher=lambda r, s: (siblings_only_k4, False))
        self.assertTrue(any('manifest `k4_alt` not found' in e for _, e in errors), errors)

        # Providing k4_alt manifest passes
        siblings_both = siblings_only_k4 | {'manifests/exlr8-manifest-k4_alt.json'}
        errors, _ = chp.check_dirs(['test-model'], root=self.root, fetcher=lambda r, s: (siblings_both, False))
        self.assertEqual(errors, [])

        # Clearing manifest via null in overlay scoped patch should NOT require k4 on that overlay repo
        pin_ov = 'kindlingai/Test-NoManifest@' + '9' * 40
        o['overlays']['cuda']['overlays']['sm_8*']['scoped'] = [
            {'for': {'variant': 'k4'}, 'weights': {'hf': pin_ov}, 'serve': {'manifest': None}},
        ]
        self.write_model('test-model', m, o)

        def fetch_per_repo(repo, sha):
            if repo == 'kindlingai/Test-NoManifest':
                return {'model.safetensors'}, False
            return siblings_only_k4, False

        errors, _ = chp.check_dirs(['test-model'], root=self.root, fetcher=fetch_per_repo)
        self.assertEqual(errors, [])

    def test_live_asr_tts_and_diarizer_companion_manifests(self):
        pin_asr = 'kindlingai/Test-ASR@' + '1' * 40
        pin_tts = 'kindlingai/Test-TTS@' + '2' * 40
        pin_diar = 'kindlingai/Test-Diar@' + '3' * 40
        m = {
            'schema': '2.0.0',
            'kind': 'model',
            'model': {
                'id': 'live-test',
                'title': 'Live Test',
                'workload': 'live',
                'default_model_name': 'live-test',
                'gated': False,
            },
            'base': {
                'serve': {
                    'task': 'live',
                    'manifest': 'k4',
                    'asr_manifest': 'k4',
                    'tts_manifest': 'bit300',
                    'diarizer_manifest': 'diar_k4',
                },
                'weights': {
                    'hf': test_v2.PIN_A,
                    'extra': {'asr': pin_asr, 'tts': pin_tts, 'diarizer': pin_diar},
                },
            },
            'variants': [{'name': 'k4', 'size': {'device_bytes': 1000000}}],
        }
        self.write_model('live-test', m)

        # Missing companion manifests fail on each companion repo
        errors, _ = chp.check_dirs(
            ['live-test'],
            root=self.root,
            fetcher=lambda r, s: ({'model.safetensors', 'manifests/exlr8-manifest-k4.json'}, False)
            if r == 'kindlingai/Test-Model'
            else ({'model.safetensors'}, False),
        )
        self.assertTrue(any('Test-ASR' in e and 'manifest `k4` not found' in e for _, e in errors), errors)
        self.assertTrue(any('Test-TTS' in e and 'manifest `bit300` not found' in e for _, e in errors), errors)
        self.assertTrue(any('Test-Diar' in e and 'manifest `diar_k4` not found' in e for _, e in errors), errors)

        # Present companion manifests pass
        sib_by_repo = {
            'kindlingai/Test-Model': {'model.safetensors', 'manifests/exlr8-manifest-k4.json'},
            'kindlingai/Test-ASR': {'model.safetensors', 'manifests/exlr8-manifest-k4.json'},
            'kindlingai/Test-TTS': {'model.safetensors', 'manifests/exlr8-manifest-bit300.json'},
            'kindlingai/Test-Diar': {'model.safetensors', 'manifests/exlr8-manifest-diar_k4.json'},
        }
        errors, n_refs = chp.check_dirs(['live-test'], root=self.root, fetcher=lambda r, s: (sib_by_repo[r], False))
        self.assertEqual(errors, [])
        self.assertEqual(n_refs, 4)

    def test_fetch_repo_retries_transient_and_fails_on_private_or_404(self):
        calls = []
        sleeps = []

        class FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        payload = json.dumps({'private': False, 'gated': 'auto', 'siblings': [{'rfilename': 'a.safetensors'}]}).encode()

        def flaky(req, timeout=20):
            calls.append(req.full_url)
            if len(calls) < 2:
                raise urllib.error.HTTPError(req.full_url, 503, 'Unavailable', {}, None)
            return FakeResp(payload)

        sibs, gated = chp.fetch_repo('org/repo', 'a' * 40, retries=3, opener=flaky, sleep=sleeps.append)
        self.assertEqual(sibs, {'a.safetensors'})
        self.assertEqual(gated, 'auto')
        self.assertEqual(sleeps, [1.0])

        priv = json.dumps({'private': True, 'siblings': []}).encode()
        with self.assertRaises(RuntimeError) as ctx:
            chp.fetch_repo('org/repo', 'a' * 40, retries=3, opener=lambda r, timeout=20: FakeResp(priv), sleep=sleeps.append)
        self.assertIn('private repository', str(ctx.exception))


class CheckTesseraxTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def fake_bin(self, script_body):
        exe = self.root / 'tesserax'
        exe.write_text('#!/usr/bin/env python3\n' + script_body)
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
        return exe

    def test_check_dir_enumerates_targets_and_enforces_strict_variant(self):
        d = self.root / 'test-model'
        d.mkdir()
        (d / 'model.json').write_text(json.dumps(test_v2.valid_model()))
        (d / 'overlays.json').write_text(json.dumps(test_v2.valid_overlays()))
        log_file = self.root / 'calls.jsonl'

        ok_bin = self.fake_bin(f'''
import json, sys
args = sys.argv[1:]
with open({str(log_file)!r}, "a") as f:
    f.write(json.dumps(args) + "\\n")
v = args[args.index("--variant") + 1] if "--variant" in args else "k4"
print(json.dumps({{"name": "test-model", "chosen": {{"variant": v}}, "weights": {{"hf": {test_v2.PIN_A!r}}}, "notes": []}}))
''')
        self.assertEqual(ct.check_dir(ok_bin, 'test-model', root=self.root), [])

        calls = [json.loads(line) for line in log_file.read_text().splitlines()]
        # Must cover leaf arches matching sm_120, sm_121 (1x & 2x for k4), and sm_8*
        seen_arches = {c[c.index('--arch') + 1] for c in calls if '--arch' in c}
        self.assertIn('sm_120', seen_arches)
        self.assertIn('sm_121', seen_arches)
        self.assertTrue(any(ct.v2.glob_match('sm_8*', a) for a in seen_arches), seen_arches)
        self.assertTrue(
            any('--variant' in c and c[c.index('--variant') + 1] == 'k4' and '--gpus' in c and c[c.index('--gpus') + 1] == '2' for c in calls),
            calls,
        )

        # Wrong model name fails
        bad_name = self.fake_bin(f'import json; print(json.dumps({{"name": "wrong-id", "chosen": {{"variant": "k4"}}, "weights": {{"hf": {test_v2.PIN_A!r}}}}}))\n')
        errs = ct.check_dir(bad_name, 'test-model', root=self.root)
        self.assertTrue(any('expected' in e for e in errs), errs)

        # Wrong chosen variant fails even when weights is non-null
        wrong_var = self.fake_bin(f'import json; print(json.dumps({{"name": "test-model", "chosen": {{"variant": "other"}}, "weights": {{"hf": {test_v2.PIN_A!r}}}}}))\n')
        errs = ct.check_dir(wrong_var, 'test-model', root=self.root)
        self.assertTrue(any('did not resolve variant' in e for e in errs), errs)

        # Empty resolution without upgrade_tesserax fails
        nofit = self.fake_bin('import json; print(json.dumps({"name": "test-model", "chosen": None, "weights": None, "notes": [{"kind": "too_big"}]}))\n')
        errs = ct.check_dir(nofit, 'test-model', root=self.root)
        self.assertTrue(any('did not resolve variant' in e for e in errs), errs)

        # upgrade_tesserax note for a DIFFERENT variant must NOT excuse the requested variant!
        other_upgrade = self.fake_bin(
            'import json; print(json.dumps({"name": "test-model", "chosen": None, "weights": None, '
            '"notes": [{"kind": "upgrade_tesserax", "variant": "unrelated"}]}))\n'
        )
        errs = ct.check_dir(other_upgrade, 'test-model', root=self.root)
        self.assertTrue(any('did not resolve variant' in e for e in errs), errs)

        # upgrade_tesserax note specifically for the requested variant passes
        matching_upgrade = self.fake_bin('''
import json, sys
args = sys.argv[1:]
v = args[args.index("--variant") + 1] if "--variant" in args else "k4"
print(json.dumps({"name": "test-model", "chosen": None, "weights": None, "notes": [{"kind": "upgrade_tesserax", "variant": v}]}))
''')
        self.assertEqual(ct.check_dir(matching_upgrade, 'test-model', root=self.root), [])

        # So does missing_size: `size` is optional, and engines up to 0.8.19 do not offer a variant without one
        unsized = self.fake_bin(matching_upgrade.read_text().split('\n', 1)[1].replace('upgrade_tesserax', 'missing_size'))
        self.assertEqual(ct.check_dir(unsized, 'test-model', root=self.root), [])

    def test_check_dir_empty_overlays_uses_default_backend(self):
        d = self.root / 'no-ov'
        d.mkdir()
        m = test_v2.valid_model()
        m['model']['id'] = 'no-ov'
        (d / 'model.json').write_text(json.dumps(m))
        (d / 'overlays.json').write_text(json.dumps({'schema': '2.0.0', 'kind': 'overlays', 'model_id': 'no-ov', 'overlays': {}}))
        log_file = self.root / 'no_ov_calls.jsonl'
        ok_bin = self.fake_bin(f'''
import json, sys
args = sys.argv[1:]
with open({str(log_file)!r}, "a") as f:
    f.write(json.dumps(args) + "\\n")
v = args[args.index("--variant") + 1] if "--variant" in args else "k4"
print(json.dumps({{"name": "no-ov", "chosen": {{"variant": v}}, "weights": {{"hf": {test_v2.PIN_A!r}}}, "notes": []}}))
''')
        self.assertEqual(ct.check_dir(ok_bin, 'no-ov', root=self.root), [])
        calls = [json.loads(line) for line in log_file.read_text().splitlines()]
        recipe_calls = [c for c in calls if c != ['--version']]
        self.assertTrue(recipe_calls)
        self.assertTrue(all('--backend' in c and c[c.index('--backend') + 1] == ct.DEFAULT_BACKEND for c in recipe_calls), recipe_calls)

    def test_glob_intersection_witness_hits_overlapping_overlay_and_req_arch(self):
        # requires.arch = "sm_1*1" with overlay "sm_12*" must select "sm_121" (matching both).
        arch = ct._pick_concrete_arch(('sm_12*',), 'sm_1*1')
        self.assertEqual(arch, 'sm_121')
        self.assertTrue(ct.v2.glob_match('sm_12*', arch))
        self.assertTrue(ct.v2.glob_match('sm_1*1', arch))

        # Sibling shadowing avoidance: for sm_12* with more-specific sibling sm_121, witness avoids sm_121.
        arch2 = ct._pick_concrete_arch(('sm_12*',), None, forbidden=('sm_121',))
        self.assertIsNotNone(arch2)
        self.assertTrue(ct.v2.glob_match('sm_12*', arch2))
        self.assertFalse(ct.v2.glob_match('sm_121', arch2))

        # Unreachable parent overlay state (variant requires exact sm_121 and ungated child sm_121 overrides manifest)
        # must NOT require parent manifest in check_hf_pins.
        d = self.root / 'reach-model'
        d.mkdir()
        m = test_v2.valid_model()
        m['model']['id'] = 'reach-model'
        m['variants'] = [{
            'name': 'k4', 'label': 'K4', 'default': True, 'status': 'stable',
            'requires': {'backend': 'cuda', 'arch': 'sm_121'},
            'weights': {'hf': test_v2.PIN_A},
            'size': {'device_bytes': 1000, 'disk_bytes': 1000},
        }]
        ov = {
            'schema': '2.0.0', 'kind': 'overlays', 'model_id': 'reach-model',
            'overlays': {
                'cuda': {
                    'serve': {'manifest': 'unreachable_parent'},
                    'overlays': {'sm_121': {'serve': {'manifest': 'k4'}}},
                }
            },
        }
        (d / 'model.json').write_text(json.dumps(m))
        (d / 'overlays.json').write_text(json.dumps(ov))
        checks, parse_errs = chp.collect_checks('reach-model', root=self.root)
        self.assertEqual(parse_errs, [])
        manifests = {c[4] for c in checks}
        self.assertIn('k4', manifests)
        self.assertNotIn('unreachable_parent', manifests)

    def test_version_gated_multinode_overlay_filtered_for_older_tesserax(self):
        m = test_v2.valid_model()
        ov = {
            'schema': '2.0.0', 'kind': 'overlays', 'model_id': 'test-model',
            'overlays': {
                'cuda': {
                    'overlays': {
                        'sm_121': {
                            'min_tesserax': '>=0.9.0',
                            'scoped': [
                                {
                                    'for': {'variant': 'k4', 'nodes': 2, 'fabric': 'ring'},
                                    'size': {'device_bytes': 10_000_000_000, 'disk_bytes': 20_000_000_000},
                                },
                            ],
                        },
                    },
                },
            },
        }
        paths = ct._overlay_paths(ov)
        k4 = m['variants'][1]
        # On 0.8.14, sm_121 (>=0.9.0) is skipped -> (2, 'ring') must NOT be enumerated.
        t_old = ct._variant_targets(k4, paths, bin_version=(0, 8, 14))
        self.assertNotIn(('cuda', 'sm_121', 2, 'ring'), t_old)
        # On 0.9.0, sm_121 applies -> (2, 'ring') IS enumerated.
        t_new = ct._variant_targets(k4, paths, bin_version=(0, 9, 0))
        self.assertIn(('cuda', 'sm_121', 2, 'ring'), t_new)

    def test_reachable_terminal_parent_multinode_targets_are_enumerated(self):
        # Variant requires sm_121; parent cuda provides 2-node ring size; only child is sm_120.
        # Parent cuda is terminal for sm_121 -> ('cuda', 'sm_121', 2, 'ring') must be enumerated!
        v = {
            'name': 'k4', 'label': 'K4', 'default': True, 'status': 'stable',
            'requires': {'backend': 'cuda', 'arch': 'sm_121'},
            'size': {'device_bytes': 10_000_000_000, 'disk_bytes': 20_000_000_000},
        }
        ov = {
            'schema': '2.0.0', 'kind': 'overlays', 'model_id': 'test-model',
            'overlays': {
                'cuda': {
                    'scoped': [
                        {
                            'for': {'variant': 'k4', 'nodes': 2, 'fabric': 'ring'},
                            'size': {'device_bytes': 6_000_000_000, 'disk_bytes': 20_000_000_000},
                        },
                    ],
                    'overlays': {
                        'sm_120': {'note': 'only sm_120 child'},
                    },
                },
            },
        }
        paths = ct._overlay_paths(ov)
        targets = ct._variant_targets(v, paths, bin_version=(0, 8, 14))
        self.assertIn(('cuda', 'sm_121', 2, 'ring'), targets)


if __name__ == '__main__':
    unittest.main()
