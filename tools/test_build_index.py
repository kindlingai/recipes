#!/usr/bin/env python3
"""Unit tests for tools/build_index.py and tools/changed_recipes.py (v2-only)."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_index as bi  # noqa: E402
import changed_recipes as cr  # noqa: E402
import test_v2  # noqa: E402
import test_vocab  # noqa: E402


class BuildIndexV2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / 'schema').mkdir()
        shutil.copy2(bi.ROOT / 'schema' / 'model.v2.json', self.root / 'schema' / 'model.v2.json')
        (self.root / 'README.md').write_text(
            '# Recipes\n\n'
            '<!-- recipes:index:start -->\n'
            'old\n'
            '<!-- recipes:index:end -->\n'
        )
        model_dir = self.root / 'test-model'
        model_dir.mkdir()
        (model_dir / 'model.json').write_text(json.dumps(test_v2.valid_model(), indent=2) + '\n')
        (model_dir / 'overlays.json').write_text(json.dumps(test_v2.valid_overlays(), indent=2) + '\n')
        self.engine = test_vocab.sample_engine()

    def tearDown(self):
        self.tmp.cleanup()

    def test_v2_builds_index_overlays_and_readme(self):
        problems, stale, _ = bi.build(self.root, engine=self.engine, check=True)
        self.assertEqual(problems, [])
        self.assertEqual(set(stale), {'README.md', 'index.v2.json', 'overlays.v2.json'})
        self.assertFalse((self.root / 'index.json').exists())

        summary = self.root / 'summary.md'
        problems, stale, msg = bi.build(self.root, engine=self.engine, check=False, summary=summary)
        self.assertEqual(problems, [])
        self.assertEqual(set(stale), {'README.md', 'index.v2.json', 'overlays.v2.json'})
        self.assertIn('1 v2 models ok', msg)
        self.assertFalse((self.root / 'index.json').exists())
        self.assertTrue((self.root / 'index.v2.json').is_file())
        self.assertTrue((self.root / 'overlays.v2.json').is_file())

        idx = json.loads((self.root / 'index.v2.json').read_text())
        self.assertEqual(list(idx['models']), ['test-model'])
        ov = json.loads((self.root / 'overlays.v2.json').read_text())
        self.assertEqual(list(ov['overlays']), ['test-model'])

        readme = (self.root / 'README.md').read_text()
        self.assertIn('| Model | Size | Workload | Variants | Backends | Max context |', readme)
        self.assertIn('[**Test Model**](test-model)', readme)
        self.assertIn('**`k4`**', readme)
        self.assertIn('`bf16`', readme)
        self.assertIn('cuda', readme)
        self.assertIn('1,048,576', readme)
        self.assertIn('[**Test Model**](test-model)', summary.read_text())

        problems, stale, _ = bi.build(self.root, engine=self.engine, check=True)
        self.assertEqual(problems, [])
        self.assertEqual(stale, [])

    def test_available_false_hidden_from_readme_but_kept_in_index(self):
        hidden = test_v2.valid_model()
        hidden['model']['id'] = 'hidden-model'
        hidden['model']['title'] = 'Hidden Model'
        hidden['model']['available'] = False
        hdir = self.root / 'hidden-model'
        hdir.mkdir()
        (hdir / 'model.json').write_text(json.dumps(hidden, indent=2) + '\n')

        problems, _, _ = bi.build(self.root, engine=self.engine, check=False)
        self.assertEqual(problems, [])
        idx = json.loads((self.root / 'index.v2.json').read_text())
        self.assertIn('hidden-model', idx['models'])
        readme = (self.root / 'README.md').read_text()
        self.assertIn('Test Model', readme)
        self.assertNotIn('Hidden Model', readme)
        self.assertNotIn('hidden-model', readme)

    def test_rejects_invalid_workload(self):
        m = test_v2.valid_model()
        m['model']['workload'] = 'not-a-real-workload'
        (self.root / 'test-model' / 'model.json').write_text(json.dumps(m, indent=2) + '\n')
        problems, _, _ = bi.build(self.root, engine=self.engine, check=True)
        self.assertTrue(any('model.workload' in p for p in problems), problems)

    def test_changed_recipes_selects_v2_models_and_ignores_template(self):
        (self.root / 'template').mkdir()
        (self.root / 'template' / 'model.json').write_text('{}\n')
        subprocess.run(['git', 'init', '-q', '-b', 'main'], cwd=self.root, check=True)
        subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', 'add', '-A'], cwd=self.root, check=True)
        subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '-m', 'init'],
                       cwd=self.root, check=True)
        self.assertEqual(cr.select(self.root, all_models_flag=True), ['test-model'])
        self.assertEqual(cr.select(self.root, model_id='test-model'), ['test-model'])
        self.assertEqual(cr.select(self.root, base_rev='HEAD'), [])


if __name__ == '__main__':
    unittest.main()
