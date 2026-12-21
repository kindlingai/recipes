"""python3 -m unittest discover -s tools: the release PR guard against a throwaway git repo."""
import json
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guard_managed as g  # noqa: E402

NEW = 'b' * 64
BOT = dict(author=g.BOT, head_repo='o/r', base_repo='o/r')


def sample_model():
    return {
        'schema': '2.0.0',
        'kind': 'model',
        'model': {'id': 'demo', 'title': 'Demo', 'workload': 'llm', 'default_model_name': 'demo'},
        'components': [
            {'name': 'ple', 'ladder': [{'name': 'bf16'}, {'name': 'nf4_row'}]},
        ],
        'variants': [
            {'name': 'bf16', 'status': 'stable'},
            {'name': 'k4', 'status': 'stable'},
        ],
    }


def sample_overlays():
    return {
        'schema': '2.0.0',
        'kind': 'overlays',
        'model_id': 'demo',
        'overlays': {},
    }


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.sh('init', '-q', '-b', 'main')
        self.write('demo/model.json', json.dumps(sample_model(), indent=2) + '\n')
        self.write('demo/overlays.json', json.dumps(sample_overlays(), indent=2) + '\n')
        self.write('index.v2.json', '{}\n')
        self.write('overlays.v2.json', '{}\n')
        self.write('README.md', 'hi\n')
        self.commit('base')
        self.sh('branch', 'base')
        self.sh('checkout', '-q', '-b', 'pr')

    def tearDown(self):
        self.tmp.cleanup()

    def sh(self, *args):
        subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *args], cwd=self.root, check=True,
                       capture_output=True)

    def write(self, rel, text):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def commit(self, msg='pr'):
        self.sh('add', '-A')
        self.sh('commit', '-q', '-m', msg)

    def run_guard(self, **ctx):
        self.commit()
        return g.guard(g.Repo(self.root), 'base', 'HEAD', **ctx)

    def release(self, **kw):
        return self.run_guard(head_ref=f'mirror/{NEW}', **{**BOT, **kw})

    def assertBad(self, problems, text):
        self.assertTrue(any(text in p for p in problems), problems)

    def test_release_writes_v2_model_documents_and_retires_variants(self):
        doc = sample_model()
        doc['variants'][1]['status'] = 'retired'
        doc['variants'].append({'name': 'k3', 'status': 'experimental'})
        doc['components'][0]['ladder'].append({'name': 'int4'})
        self.write('demo/model.json', json.dumps(doc, indent=2) + '\n')
        self.write('demo2/model.json', '{}\n')
        self.write('demo2/overlays.json', '{}\n')
        self.assertEqual(self.release(), [])

    def test_release_compat_blocks_deleting_variants_or_changing_id(self):
        doc = sample_model()
        doc['model']['id'] = 'demo-renamed'
        doc['variants'] = [{'name': 'bf16', 'status': 'stable'}, {'name': 'k4-renamed', 'status': 'stable'}]
        self.write('demo/model.json', json.dumps(doc, indent=2) + '\n')
        ov = sample_overlays()
        ov['model_id'] = 'demo-renamed'
        self.write('demo/overlays.json', json.dumps(ov, indent=2) + '\n')
        bad = self.release()
        self.assertBad(bad, "demo/model.json: model.id changed from 'demo' to 'demo-renamed'")
        self.assertBad(bad, "demo/model.json: variant 'k4' was removed or renamed")
        self.assertBad(bad, "demo/overlays.json: model_id changed from 'demo' to 'demo-renamed'")

    def test_release_allows_removing_obsolete_components_and_rungs(self):
        # Removing an obsolete rung from an existing component is allowed.
        doc = sample_model()
        doc['components'][0]['ladder'] = [{'name': 'bf16'}]
        self.write('demo/model.json', json.dumps(doc, indent=2) + '\n')
        self.assertEqual(self.release(), [])

        # Removing an obsolete component entirely is allowed.
        doc = sample_model()
        doc.pop('components')
        self.write('demo/model.json', json.dumps(doc, indent=2) + '\n')
        self.assertEqual(self.release(), [])

    def test_release_cannot_touch_unlisted_paths_or_index_files(self):
        for path in ('README.md', 'index.v2.json', 'overlays.v2.json', 'demo/vectors.json',
                     'demo/x/model.json', 'tools/model.json', 'schema/overlays.json',
                     '.github/workflows/index.yml', 'tools/guard_managed.py'):
            self.write(path, 'x' + path)
        bad = self.release()
        for path in ('README.md', 'index.v2.json', 'overlays.v2.json', 'demo/vectors.json',
                     'demo/x/model.json', 'tools/model.json', 'schema/overlays.json',
                     '.github/workflows/index.yml', 'tools/guard_managed.py'):
            self.assertBad(bad, f'{path}: not a path a release changes')

    def test_release_cannot_delete_v2_documents(self):
        (self.root / 'demo/model.json').unlink()
        self.assertBad(self.release(), 'never deletes')

    def test_release_rejects_executable_mode(self):
        p = self.root / 'demo/model.json'
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
        self.assertBad(self.release(), 'mode 100755 is not a regular file')

    def test_human_prs_pass_for_non_model_files(self):
        self.write('README.md', 'updated\n')
        self.write('tools/helper.py', 'pass\n')
        self.assertEqual(self.run_guard(author='human'), [])

    def test_human_cannot_modify_generated_readme_table_but_may_edit_prose(self):
        readme = (
            '# Header\n\n'
            '<!-- recipes:index:start -->\n'
            '| Model |\n'
            '<!-- recipes:index:end -->\n\n'
            'Footer\n'
        )
        self.write('README.md', readme)
        self.commit('base-readme')
        self.sh('branch', '-f', 'base')
        # Editing prose outside markers is allowed.
        self.write('README.md', readme.replace('Footer', 'Updated footer'))
        self.assertEqual(self.run_guard(author='human'), [])
        # Editing inside generated table markers is rejected.
        self.write('README.md', readme.replace('| Model |', '| Tampered |'))
        bad = self.run_guard(author='human')
        self.assertBad(bad, 'README.md: the generated model table')

    def test_non_release_cannot_modify_generated_index_files(self):
        self.write('index.v2.json', '{"tampered": true}\n')
        self.write('overlays.v2.json', '{"tampered": true}\n')
        bad = self.run_guard(author='human')
        self.assertBad(bad, 'index.v2.json: generated by the Index workflow')
        self.assertBad(bad, 'overlays.v2.json: generated by the Index workflow')

    def test_non_release_cannot_add_or_modify_v2_documents(self):
        self.write('demo/model.json', '{"human": true}\n')
        self.write('demo2/overlays.json', '{}\n')
        self.commit()
        for ctx in (
            {'author': 'human'},
            {**BOT, 'head_ref': 'mirror/' + 'g' * 64},
            {**BOT, 'head_ref': f'mirror/{NEW}\n'},
            {**BOT, 'head_ref': f'mirror/{NEW}', 'head_repo': 'fork/r'},
            {**BOT, 'head_ref': f'mirror/{NEW}', 'author': 'someone'},
        ):
            bad = g.guard(g.Repo(self.root), 'base', 'HEAD', **ctx)
            self.assertBad(bad, 'demo/model.json: schema v2 model documents are generated')
            self.assertBad(bad, 'demo2/overlays.json: schema v2 model documents are generated')

    def test_v2_doc_regex_rejects_trailing_newline(self):
        self.assertFalse(g.is_v2_doc('demo/model.json\n'))
        self.assertIsNone(g.BRANCH.match(f'mirror/{NEW}\n'))

    def test_human_cannot_delete_or_rename_v2_documents(self):
        self.sh('mv', 'demo/model.json', 'demo/model-old.json')
        (self.root / 'demo/overlays.json').unlink()
        bad = self.run_guard(author='human')
        self.assertBad(bad, 'demo/model.json: schema v2 model documents are generated')
        self.assertBad(bad, 'demo/overlays.json: schema v2 model documents are generated')

    def test_human_cannot_rename_file_into_v2_document(self):
        (self.root / 'demo2').mkdir()
        self.sh('mv', 'README.md', 'demo2/model.json')
        bad = self.run_guard(author='human')
        self.assertBad(bad, 'demo2/model.json: schema v2 model documents are generated')


if __name__ == '__main__':
    unittest.main()
