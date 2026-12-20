"""python3 -m unittest discover -s tools: unit tests for tools/check_tesserax.py."""
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_tesserax as ct  # noqa: E402

REL = 'demo/rtx-pro-6000/1x/exlr8-tessera'
SHA = 'a' * 40


class CheckTesseraxTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.stub = self.root / 'fake-tesserax'
        self.log = self.root / 'calls.jsonl'
        self.stub.write_text(
            '#!/usr/bin/env python3\n'
            'import json, os, sys\n'
            f'log = {str(self.log)!r}\n'
            'with open(log, "a") as fh:\n'
            '    fh.write(json.dumps({"argv": sys.argv[1:], "hf": os.environ.get("HF_TOKEN"), "backend": os.environ.get("TESSERA_BACKEND")}) + "\\n")\n'
            'if "--profile" in sys.argv and "broken" in sys.argv:\n'
            '    sys.stderr.write("error: unknown field\\n")\n'
            '    sys.exit(1)\n'
            'print(json.dumps({"name": "demo"}))\n'
        )
        self.stub.chmod(self.stub.stat().st_mode | stat.S_IXUSR)

    def tearDown(self):
        self.tmp.cleanup()

    def write_recipe(self, text):
        p = self.root / REL / 'recipe.toml'
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def test_validates_base_file_and_every_profile_without_hf_token(self):
        self.write_recipe(
            f'name = "demo"\n[weights]\nhf = "org/m@{SHA}"\n'
            '[profile.fast.serve]\nslots = 2\n'
            '[profile.vision.serve]\nslots = 4\n'
        )
        old_hf = os.environ.get('HF_TOKEN')
        old_backend = os.environ.get('TESSERA_BACKEND')
        os.environ['HF_TOKEN'] = 'secret-token'
        os.environ['TESSERA_BACKEND'] = 'cuda'
        try:
            env = ct._clean_env(self.root / 'empty-home')
        finally:
            if old_hf is None:
                os.environ.pop('HF_TOKEN', None)
            else:
                os.environ['HF_TOKEN'] = old_hf
            if old_backend is None:
                os.environ.pop('TESSERA_BACKEND', None)
            else:
                os.environ['TESSERA_BACKEND'] = old_backend
        errs = ct.check_dir(self.stub, REL, root=self.root, env=env)
        self.assertEqual(errs, [])
        calls = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual(len(calls), 4)  # base dir, recipe.toml file, profile fast, profile vision
        self.assertTrue(all(c['hf'] is None for c in calls))
        self.assertTrue(all(c['backend'] == 'cpu' for c in calls))
        self.assertTrue(any(c['argv'][1].endswith('recipe.toml') for c in calls))

    def test_surfaces_profile_failure(self):
        self.write_recipe(f'name = "demo"\n[weights]\nhf = "org/m@{SHA}"\n[profile.broken.serve]\nslots = 1\n')
        errs = ct.check_dir(self.stub, REL, root=self.root, env=ct._clean_env(self.root / 'empty-home'))
        self.assertEqual(len(errs), 1)
        self.assertIn('profile:broken', errs[0])


if __name__ == '__main__':
    unittest.main()
