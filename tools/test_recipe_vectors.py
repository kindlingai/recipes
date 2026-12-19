"""python3 -m unittest discover -s tools: lint_recipe.py against the cli repo's shared tests/recipe_vectors.

The cli repo owns the one copy of recipe_vectors (ok/ the engine accepts, bad/ it rejects, and managed.txt naming the
bad/ vectors only managed readers reject). CI checks out the pinned cli tag and sets RECIPE_VECTORS to its
tests/recipe_vectors; without it the shared-vector test skips and only the split logic below runs.
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lint_recipe as lr  # noqa: E402

PIN = 'kindlingai/test@0123456789abcdef0123456789abcdef01234567'


class SharedRecipeVectorTests(unittest.TestCase):
    def test_lint_agrees_with_the_shared_vectors(self):
        vectors = os.environ.get('RECIPE_VECTORS')
        if not vectors:
            self.skipTest('RECIPE_VECTORS is not set (CI sets it to the pinned cli tag\'s tests/recipe_vectors)')
        results = lr.vector_results(vectors)
        self.assertTrue(any(want == 'ok' for _, want, _ in results), f'no ok/ vectors under {vectors}')
        for name, want, found in results:
            with self.subTest(vector=name):
                if want == 'ok':
                    self.assertEqual(found, [], f'lint rejects {name}, which the engine accepts')
                elif want == 'bad':
                    self.assertTrue(found, f'lint accepts {name}, which the engine rejects')


class VectorSplitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        for rel, serve in (('ok/draft-false.toml', 'draft = false'), ('bad/draft-true.toml', 'draft = true'),
                           ('bad/moe-invalid.toml', 'moe = "nope"')):
            p = self.dir / rel
            p.parent.mkdir(exist_ok=True)
            p.write_text(f'name = "v"\n[weights]\nhf = "{PIN}"\n[serve]\n{serve}\n')

    def tearDown(self):
        self.tmp.cleanup()

    def wants(self):
        return {name: (want, bool(found)) for name, want, found in lr.vector_results(self.dir)}

    def test_managed_txt_names_the_bad_vectors_lint_leaves_to_managed_readers(self):
        (self.dir / 'managed.txt').write_text('# cli and portal only\nmoe-invalid.toml  # cli type check\n')
        self.assertEqual(self.wants(), {
            'ok/draft-false.toml': ('ok', False),
            'bad/draft-true.toml': ('bad', True),
            'bad/moe-invalid.toml': ('managed', False),
        })

    def test_without_managed_txt_only_ok_vectors_are_binding(self):
        self.assertEqual({n: w for n, (w, _) in self.wants().items()},
                         {'ok/draft-false.toml': 'ok', 'bad/draft-true.toml': 'managed', 'bad/moe-invalid.toml': 'managed'})

    def test_an_unlisted_bad_vector_lint_accepts_fails_the_run(self):
        (self.dir / 'managed.txt').write_text('')
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()) as out:
            lr.lint_vectors(self.dir)
        self.assertIn('bad/moe-invalid.toml', out.getvalue())


if __name__ == '__main__':
    unittest.main()
