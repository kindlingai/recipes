"""python3 -m unittest discover -s tools: unit tests for tools/check_hf_pins.py."""
import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_pins as chf  # noqa: E402

REL = 'demo/rtx-pro-6000/1x/exlr8-tessera'
SHA = 'a' * 40
SHA2 = 'b' * 40
MAGNET_V2 = 'magnet:?xt=urn:btmh:1220' + 'a' * 64
MAGNET_V1 = 'magnet:?xt=urn:btih:' + 'b' * 40
MAGNET_DRAFT = 'magnet:?xt=urn:btmh:1220' + 'c' * 64


class _FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class CheckHfPinsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rel, text):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def test_collects_base_extras_and_profile_overrides(self):
        self.write(
            f'{REL}/recipe.toml',
            f'name = "demo"\n[weights]\nhf = "org/m@{SHA}"\nextra = {{ draft = "org/d@{SHA}" }}\n'
            '[serve]\nmanifest = "bit248"\n'
            '[profile.fast.serve]\nmanifest = "bit201"\n'
            '[profile.plain]\nunset = ["manifest"]\n'
            f'[profile.alt.weights]\nhf = "org/m2@{SHA2}"\n',
        )
        checks, errs = chf.collect_checks(REL, root=self.root)
        self.assertEqual(errs, [])
        got = {(w, r, s, m) for w, r, s, m, _ in checks}
        self.assertIn(('weights.hf', 'org/m', SHA, 'bit248'), got)
        self.assertIn(('weights.extra.draft', 'org/d', SHA, None), got)
        self.assertIn(('profile.fast.weights.hf', 'org/m', SHA, 'bit201'), got)
        self.assertIn(('profile.plain.weights.hf', 'org/m', SHA, None), got)
        self.assertIn(('profile.alt.weights.hf', 'org/m2', SHA2, 'bit248'), got)

    def test_verify_siblings_matches_tessera_manifest_rules(self):
        base = {'config.json', 'dense/exlr8-dense-000.safetensors'}
        # .safetensors manifest OK
        self.assertEqual(
            chf.verify_siblings('weights.hf', 'org/m', SHA, base | {'manifests/exlr8-manifest-bit248.safetensors'}, manifest='bit248'),
            [],
        )
        # .json manifest OK
        self.assertEqual(
            chf.verify_siblings('weights.hf', 'org/m', SHA, base | {'manifests/exlr8-manifest-bit248.json'}, manifest='bit248'),
            [],
        )
        # Missing manifest fails
        errs = chf.verify_siblings('weights.hf', 'org/m', SHA, base, manifest='bit248')
        self.assertTrue(any('not found' in e for e in errs))
        # Ambiguous both .json and .safetensors fails
        both = base | {'manifests/exlr8-manifest-bit248.json', 'manifests/exlr8-manifest-bit248.safetensors'}
        errs = chf.verify_siblings('weights.hf', 'org/m', SHA, both, manifest='bit248')
        self.assertTrue(any('ambiguous' in e for e in errs))
        # Missing weights.file fails
        errs = chf.verify_siblings('weights.hf', 'org/m', SHA, base, file_name='yolo26n.pt')
        self.assertTrue(any('weights.file' in e for e in errs))

    def test_fetch_siblings_retries_429_and_hard_fails_401_404(self):
        attempts = []

        def flaky(req, timeout=20):
            attempts.append(req.headers.get('Authorization'))
            if len(attempts) == 1:
                raise urllib.error.HTTPError(req.full_url, 429, 'Too Many Requests', {}, None)
            return _FakeResp(json.dumps({'siblings': [{'rfilename': 'model.safetensors'}]}).encode())

        sibs = chf.fetch_siblings('org/m', SHA, retries=3, opener=flaky, sleep=lambda _: None)
        self.assertEqual(sibs, {'model.safetensors'})
        self.assertEqual(attempts, [None, None])  # never sends Authorization

        for code, needle in ((401, 'private or gated'), (403, 'private or gated'), (404, 'not found')):
            calls = [0]

            def fail(req, timeout=20, c=code):
                calls[0] += 1
                raise urllib.error.HTTPError(req.full_url, c, 'err', {}, None)

            with self.assertRaises(RuntimeError) as ctx:
                chf.fetch_siblings('org/m', SHA, retries=4, opener=fail, sleep=lambda _: None)
            self.assertIn(needle, str(ctx.exception))
            self.assertEqual(calls[0], 1)  # no retries on 401/403/404

    def test_fetch_siblings_hard_fails_gated_and_private_200_responses(self):
        for payload, needle in (
            ({'gated': 'auto', 'siblings': [{'rfilename': 'model.safetensors'}]}, 'gated repository'),
            ({'gated': 'manual', 'siblings': [{'rfilename': 'model.safetensors'}]}, 'gated repository'),
            ({'gated': True, 'siblings': [{'rfilename': 'model.safetensors'}]}, 'gated repository'),
            ({'private': True, 'siblings': [{'rfilename': 'model.safetensors'}]}, 'private repository'),
        ):
            with self.subTest(payload=payload):
                calls = [0]

                def ok_gated(req, timeout=20, body=payload):
                    calls[0] += 1
                    return _FakeResp(json.dumps(body).encode())

                with self.assertRaises(RuntimeError) as ctx:
                    chf.fetch_siblings('org/m', SHA, retries=4, opener=ok_gated, sleep=lambda _: None)
                self.assertIn(needle, str(ctx.exception))
                self.assertEqual(calls[0], 1)  # no retries on gated/private 200

        # Public non-gated payload (gated: False, private: False) succeeds.
        def ok_public(req, timeout=20):
            return _FakeResp(json.dumps({
                'gated': False,
                'private': False,
                'siblings': [{'rfilename': 'model.safetensors'}],
            }).encode())

        self.assertEqual(
            chf.fetch_siblings('org/m', SHA, retries=2, opener=ok_public, sleep=lambda _: None),
            {'model.safetensors'},
        )

    def test_p2p_only_recipe_skips_hf_api_and_validates_magnets(self):
        self.write(
            f'{REL}/recipe.toml',
            f'name = "demo"\n[weights]\nmagnet = "{MAGNET_V2}"\nrevision = "2026-12-18"\n'
            f'extra_magnets = {{ draft = "{MAGNET_DRAFT}" }}\n'
            f'[profile.alt.weights]\nmagnet = "{MAGNET_V1}"\n',
        )
        called = []

        def fail_if_called(repo, sha):
            called.append((repo, sha))
            raise AssertionError('HF API should not be called for peer-to-peer-only recipes')

        errs, n_refs = chf.check_dirs([REL], root=self.root, fetcher=fail_if_called)
        self.assertEqual(errs, [])
        self.assertEqual(n_refs, 0)
        self.assertEqual(called, [])

    def test_dual_source_checks_hf_and_validates_magnet(self):
        self.write(
            f'{REL}/recipe.toml',
            f'name = "demo"\n[weights]\nhf = "org/m@{SHA}"\nmagnet = "{MAGNET_V2}"\n'
            f'extra_magnets = {{ draft = "{MAGNET_DRAFT}" }}\n',
        )
        called = []

        def fake_fetch(repo, sha):
            called.append((repo, sha))
            return {'model.safetensors'}

        errs, n_refs = chf.check_dirs([REL], root=self.root, fetcher=fake_fetch)
        self.assertEqual(errs, [])
        self.assertEqual(n_refs, 1)
        self.assertEqual(called, [('org/m', SHA)])

    def test_invalid_magnet_reports_error_without_hf_call(self):
        self.write(
            f'{REL}/recipe.toml',
            'name = "demo"\n[weights]\nmagnet = "https://example.com/bad"\n'
            '[profile.alt.weights]\nextra_magnets = { draft = "magnet:?dn=missing-xt" }\n',
        )

        def fail_if_called(repo, sha):
            raise AssertionError('HF API should not be called when there are no HF refs')

        errs, n_refs = chf.check_dirs([REL], root=self.root, fetcher=fail_if_called)
        self.assertEqual(n_refs, 0)
        self.assertTrue(any('weights.magnet' in m for _, m in errs), errs)
        self.assertTrue(any('profile.alt.weights.extra_magnets.draft' in m for _, m in errs), errs)


if __name__ == '__main__':
    unittest.main()
