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

    def fake_bin(self, payload, code=0):
        out = self.root / 'out.json'
        out.write_text(json.dumps(payload))
        exe = self.root / 'tesserax'
        exe.write_text(f'#!/bin/sh\ncat "{out}"\nexit {code}\n')
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
        return exe

    def test_check_dir_validates_base_file_and_active_variants(self):
        d = self.root / 'test-model'
        d.mkdir()
        (d / 'model.json').write_text(json.dumps(test_v2.valid_model()))
        (d / 'overlays.json').write_text(json.dumps(test_v2.valid_overlays()))

        ok_bin = self.fake_bin({'name': 'test-model', 'weights': {'hf': test_v2.PIN_A}})
        self.assertEqual(ct.check_dir(ok_bin, 'test-model', root=self.root), [])

        bad_bin = self.fake_bin({'name': 'wrong-id', 'weights': {'hf': test_v2.PIN_A}})
        errs = ct.check_dir(bad_bin, 'test-model', root=self.root)
        self.assertTrue(any('expected' in e for e in errs), errs)

        nofit_bin = self.fake_bin({'name': 'test-model', 'weights': None, 'notes': [{'kind': 'too_big'}]})
        errs = ct.check_dir(nofit_bin, 'test-model', root=self.root)
        self.assertTrue(any('resolved no recipe' in e for e in errs), errs)

        upgrade_bin = self.fake_bin({'name': 'test-model', 'weights': None, 'notes': [{'kind': 'upgrade_tesserax'}]})
        self.assertEqual(ct.check_dir(upgrade_bin, 'test-model', root=self.root), [])


if __name__ == '__main__':
    unittest.main()
