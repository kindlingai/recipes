"""python3 -m unittest discover -s tools: the guard against a throwaway git repo, and the arch pin rule."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guard_managed as g  # noqa: E402
import managed  # noqa: E402

REL = 'demo/rtx-5090/1x/exlr8-tessera'
OTHER = 'demo/dgx-spark/1x/exlr8-tessera'
OLD, NEW = 'a' * 64, 'b' * 64
HF = 'kindlingai/Demo@' + '1' * 40
BOT = dict(author=g.BOT, head_repo='o/r', base_repo='o/r')


def kindling(**tessera):
    t = {'backend': 'cuda', 'bytes': 100, 'tesserax': '>=0.7.4', 'arch': 'sm_120', **tessera}
    return json.dumps({'version': 1, 'id': 'demo-1', 'status': 'stable', 'title': 'Demo', 'tessera': t,
                       'configs': [{'id': 'a', 'nodes': 1}, {'id': 'b', 'nodes': 1}]}, indent=1) + '\n'


def toml(extra='[profile.full]\nabout = "x"\n[profile.small]\nabout = "y"\n'):
    return f'name = "demo"\ndefault_profile = "small"\n[weights]\nhf = "{HF}"\n{extra}'


def managed_json(**paths):
    return json.dumps({'version': 1, 'paths': paths}) + '\n'


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.sh('init', '-q', '-b', 'main')
        self.write('managed.json', managed_json(**{REL: OLD}))
        self.write(f'{REL}/kindling.json', kindling())
        self.write(f'{REL}/recipe.toml', toml())
        self.write('models.json', '{"demo": {"params": "1B"}, "other": {}}\n')
        self.write('hardware.json', '{"rtx-5090": {"name": "RTX 5090"}, "dgx-spark": {"name": "Spark"}}\n')
        self.write(f'{OTHER}/kindling.json', kindling())
        self.write(f'{OTHER}/recipe.toml', toml())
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

    # humans and unmanaged folders
    def test_unmanaged_edit_by_human_passes(self):
        self.write(f'{OTHER}/recipe.toml', toml('[profile.x]\nabout = "z"\n'))
        self.write('hardware.json', '{"rtx-5090": {"name": "RTX 5090"}, "dgx-spark": {"name": "Spark"}, "new": {}}\n')
        self.assertEqual(self.run_guard(author='human'), [])

    def test_human_cannot_edit_a_managed_folder(self):
        self.write(f'{REL}/recipe.toml', toml() + '# hand edit\n')
        self.assertBad(self.run_guard(author='human'), f'{REL} is generated')

    def test_human_cannot_delete_or_add_files_in_a_managed_folder(self):
        (self.root / REL / 'recipe.toml').unlink()
        self.write(f'{REL}/extra.txt', 'x')
        self.assertBad(self.run_guard(author='human'), 'is generated')

    def test_human_cannot_change_managed_json_or_used_registry_entries(self):
        self.write('managed.json', managed_json(**{REL: OLD, OTHER: OLD}))
        self.write('models.json', '{"demo": {"params": "2B"}, "other": {}}\n')
        bad = self.run_guard(author='human')
        self.assertBad(bad, 'managed.json is changed only by a release')
        self.assertBad(bad, "models.json: 'demo' belongs to a managed recipe")

    def test_look_alike_release_is_not_a_release(self):
        self.write(f'{REL}/recipe.toml', toml() + '# x\n')
        self.commit()
        for ctx in ({**BOT, 'head_ref': 'mirror/' + 'g' * 64}, {**BOT, 'head_ref': f'mirror/{NEW}', 'head_repo': 'fork/r'},
                    {**BOT, 'head_ref': f'mirror/{NEW}', 'author': 'someone'}):
            self.assertBad(g.guard(g.Repo(self.root), 'base', 'HEAD', **ctx), 'is generated')

    # releases
    def test_release_updates_a_managed_folder(self):
        self.write('managed.json', managed_json(**{REL: NEW}))
        self.write(f'{REL}/recipe.toml', toml('[profile.full]\nabout = "x"\n[profile.small]\nabout = "z"\n'))
        self.write(f'{REL}/kindling.json', kindling(bytes=200))
        self.write(f'{REL}/docs/bench.png', 'png')
        self.assertEqual(self.release(), [])

    def test_owner_only_release_changes_managed_json_alone(self):
        self.write('managed.json', managed_json(**{REL: NEW}))
        self.assertEqual(self.release(), [])

    def test_release_adds_a_folder_and_registry_keys(self):
        new = 'fresh/rtx-5090/1x/exlr8-tessera'
        self.write('managed.json', managed_json(**{REL: OLD, new: NEW}))
        self.write(f'{new}/kindling.json', kindling())
        self.write(f'{new}/recipe.toml', toml())
        self.write('models.json', '{"demo": {"params": "1B"}, "other": {}, "fresh": {}}\n')
        self.assertEqual(self.release(), [])

    def test_release_cannot_touch_unlisted_paths_or_index_files(self):
        self.write('managed.json', managed_json(**{REL: NEW}))
        for path in ('README.md', 'index.json', f'{REL}/README.md', f'{REL}/docs/card.png', f'{OTHER}/recipe.toml',
                     '.github/workflows/index.yml', 'tools/guard_managed.py'):
            self.write(path, 'x' + path)
        bad = self.release()
        for path in ('README.md', 'index.json', f'{REL}/README.md', f'{REL}/docs/card.png', f'{OTHER}/recipe.toml',
                     '.github/workflows/index.yml', 'tools/guard_managed.py'):
            self.assertBad(bad, f'{path}: ')

    def test_release_writes_v2_model_documents(self):
        self.write('demo2/model.json', '{}\n')
        self.write('demo2/overlays.json', '{}\n')
        self.assertEqual(self.release(), [])

    def test_release_cannot_write_other_model_files(self):
        self.write('demo2/vectors.json', '{}\n')
        self.write('demo2/x/model.json', '{}\n')
        bad = self.release()
        self.assertBad(bad, 'demo2/vectors.json: not a path a release changes')
        self.assertBad(bad, 'demo2/x/model.json: not a path a release changes')

    def test_release_cannot_delete_or_remove_a_key(self):
        self.write('managed.json', managed_json())
        (self.root / REL / 'recipe.toml').unlink()
        bad = self.release()
        self.assertBad(bad, 'never deletes')
        self.assertBad(bad, 'was removed')

    def test_release_cannot_change_a_folder_it_does_not_own(self):
        self.write(f'{REL}/recipe.toml', toml() + '# x\n')  # managed.json still says OLD
        self.assertBad(self.release(), 'does not assign it to release')

    def test_release_cannot_adopt_external_or_compose_recipes(self):
        ext = 'ext/dgx-spark/1x/q4-tessera'
        self.write(f'{ext}/kindling.json', json.dumps({'status': 'external', 'tessera': {'backend': 'cuda'}}))
        self.sh('add', '-A'), self.sh('commit', '-q', '-m', 'ext'), self.sh('branch', '-f', 'base')
        self.write('managed.json', managed_json(**{REL: OLD, ext: NEW}))
        self.write(f'{ext}/kindling.json', kindling())
        self.write(f'{ext}/recipe.toml', toml())
        self.assertBad(self.release(), 'stays unmanaged')

    def test_release_keeps_ids_configs_profiles_and_selectors(self):
        self.write('managed.json', managed_json(**{REL: NEW}))
        self.write(f'{REL}/recipe.toml', toml('[profile.full]\nabout = "x"\n'))
        k = json.loads(kindling(arch='sm_90', auto_select=False))
        k['id'] = 'renamed'
        k['configs'] = [{'id': 'a', 'nodes': 1}]
        self.write(f'{REL}/kindling.json', json.dumps(k))
        bad = self.release()
        for text in ('ids are permanent', "configs ['b'] were dropped", "profiles ['small'] were dropped",
                     'tessera.arch', 'tessera.auto_select'):
            self.assertBad(bad, text)

    def test_release_requires_pinned_weights_and_the_arch_gate(self):
        self.write('managed.json', managed_json(**{REL: NEW}))
        self.write(f'{REL}/recipe.toml', toml().replace(HF, 'kindlingai/Demo@main'))
        self.assertBad(self.release(), '40 hex commit')

    def test_retire_instead_of_delete(self):
        self.write('managed.json', managed_json(**{REL: NEW}))
        k = json.loads(kindling())
        k['status'] = 'retired'
        self.write(f'{REL}/kindling.json', json.dumps(k))
        self.assertEqual(self.release(), [])

    def test_release_cannot_alter_existing_registry_entries(self):
        self.write('managed.json', managed_json(**{REL: NEW}))
        self.write('hardware.json', '{"rtx-5090": {"name": "Other"}, "dgx-spark": {"name": "Spark"}}\n')
        self.assertBad(self.release(), 'belongs to a managed recipe')

    def test_release_cannot_delete_managed_json(self):
        (self.root / 'managed.json').unlink()
        self.assertBad(self.release(), 'managed.json is deleted')

    def test_release_cannot_write_non_model_v2_doc(self):
        self.write('tools/model.json', '{}\n')
        self.write('schema/overlays.json', '{}\n')
        bad = self.release()
        self.assertBad(bad, 'tools/model.json: not a path a release changes')
        self.assertBad(bad, 'schema/overlays.json: not a path a release changes')

    def test_human_can_retire_v1_artifacts(self):
        self.write('index.json', '{}\n')
        self.sh('add', '-A')
        self.sh('commit', '-q', '-m', 'add index')
        self.sh('branch', '-f', 'base')
        for p in ('managed.json', 'models.json', 'hardware.json', 'index.json',
                  f'{REL}/kindling.json', f'{REL}/recipe.toml',
                  f'{OTHER}/kindling.json', f'{OTHER}/recipe.toml'):
            (self.root / p).unlink()
        self.assertEqual(self.run_guard(author='human'), [])

    def test_human_cannot_delete_managed_json_while_managed_folders_remain(self):
        (self.root / 'managed.json').unlink()
        bad = self.run_guard(author='human')
        self.assertBad(bad, 'managed.json cannot be deleted while managed v1 folders still exist')

    def test_human_cannot_delete_registries_while_managed_folders_remain(self):
        (self.root / 'models.json').unlink()
        (self.root / 'hardware.json').unlink()
        bad = self.run_guard(author='human')
        self.assertBad(bad, 'models.json cannot be deleted while managed v1 folders still exist')
        self.assertBad(bad, 'hardware.json cannot be deleted while managed v1 folders still exist')

    def test_human_cannot_delete_models_json_when_remaining_managed_model_lacks_registry_key(self):
        unlisted = 'unlisted-model/rtx-5090/1x/q4-tessera'
        self.write(f'{unlisted}/kindling.json', kindling())
        self.write(f'{unlisted}/recipe.toml', toml())
        self.write('managed.json', managed_json(**{REL: OLD, unlisted: OLD}))
        self.sh('add', '-A')
        self.sh('commit', '-q', '-m', 'add managed model absent from models.json')
        self.sh('branch', '-f', 'base')

        (self.root / REL / 'kindling.json').unlink()
        (self.root / REL / 'recipe.toml').unlink()
        (self.root / 'models.json').unlink()
        bad = self.run_guard(author='human')
        self.assertBad(bad, 'models.json cannot be deleted while managed v1 folders still exist')

    def test_human_cannot_partially_delete_or_edit_managed_folder_even_when_removing_managed_json(self):
        (self.root / 'managed.json').unlink()
        (self.root / REL / 'recipe.toml').unlink()
        bad = self.run_guard(author='human')
        self.assertBad(bad, f'{REL} is generated')
        self.assertBad(bad, 'managed.json cannot be deleted while managed v1 folders still exist')

    def test_non_release_cannot_touch_v2_docs_while_managed_json_exists(self):
        self.write('demo/model.json', '{}\n')
        self.write('demo/overlays.json', '{}\n')
        self.sh('add', '-A')
        self.sh('commit', '-q', '-m', 'add v2 docs')
        self.sh('branch', '-f', 'base')

        # Human add / modify / delete
        self.write('demo2/model.json', '{}\n')
        self.write('demo/model.json', '{"edit": 1}\n')
        (self.root / 'demo/overlays.json').unlink()
        bad = self.run_guard(author='human')
        self.assertBad(bad, 'demo2/model.json: schema v2 model documents are generated')
        self.assertBad(bad, 'demo/model.json: schema v2 model documents are generated')
        self.assertBad(bad, 'demo/overlays.json: schema v2 model documents are generated')

    def test_v2_only_repo_without_managed_json(self):
        for p in ('managed.json', 'models.json', 'hardware.json',
                  f'{REL}/kindling.json', f'{REL}/recipe.toml',
                  f'{OTHER}/kindling.json', f'{OTHER}/recipe.toml'):
            (self.root / p).unlink()
        self.write('demo/model.json', '{}\n')
        self.write('demo/overlays.json', '{}\n')
        self.sh('add', '-A')
        self.sh('commit', '-q', '-m', 'v2-only base')
        self.sh('branch', '-f', 'base')

        # Release PR writes v2 model documents without managed.json
        self.write('demo/model.json', '{"updated": true}\n')
        self.write('demo2/model.json', '{}\n')
        self.write('demo2/overlays.json', '{}\n')
        self.assertEqual(self.release(), [])

        # Release PR cannot write managed.json, registries, README, or non-model docs in v2-only mode
        self.sh('reset', '--hard', 'base')
        for path in ('managed.json', 'models.json', 'hardware.json', 'README.md',
                     'index.v2.json', 'overlays.v2.json', 'tools/model.json', f'{REL}/recipe.toml'):
            self.write(path, '{}\n')
        bad = self.release()
        for path in ('managed.json', 'models.json', 'hardware.json', 'README.md',
                     'index.v2.json', 'overlays.v2.json', 'tools/model.json', f'{REL}/recipe.toml'):
            self.assertBad(bad, f'{path}: not a path a release changes')

        # Release PR cannot delete v2 docs
        self.sh('reset', '--hard', 'base')
        (self.root / 'demo/model.json').unlink()
        self.assertBad(self.release(), 'never deletes')

        # Non-release PRs (human, fork, look-alike branch) cannot add, modify, delete, or rename v2 docs
        self.sh('reset', '--hard', 'base')
        self.write('demo/model.json', '{"human": true}\n')
        self.write('demo2/overlays.json', '{}\n')
        self.commit()
        for ctx in (
            {'author': 'human'},
            {**BOT, 'head_ref': 'mirror/' + 'g' * 64},
            {**BOT, 'head_ref': f'mirror/{NEW}', 'head_repo': 'fork/r'},
            {**BOT, 'head_ref': f'mirror/{NEW}', 'author': 'someone'},
        ):
            bad = g.guard(g.Repo(self.root), 'base', 'HEAD', **ctx)
            self.assertBad(bad, 'demo/model.json: schema v2 model documents are generated')
            self.assertBad(bad, 'demo2/overlays.json: schema v2 model documents are generated')

        # Human rename and delete of v2 docs are rejected
        self.sh('reset', '--hard', 'base')
        self.sh('mv', 'demo/model.json', 'demo/model-renamed.json')
        (self.root / 'demo/overlays.json').unlink()
        bad = self.run_guard(author='human')
        self.assertBad(bad, 'demo/model.json: schema v2 model documents are generated')
        self.assertBad(bad, 'demo/overlays.json: schema v2 model documents are generated')

        # Maintainer PR can edit tooling and docs without touching v2 model documents
        self.sh('reset', '--hard', 'base')
        self.write('README.md', 'updated\n')
        self.assertEqual(self.run_guard(author='human'), [])


class OnDisk(unittest.TestCase):
    def test_problems_reads_the_tree(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertEqual(managed.problems(root), [])
            (root / 'managed.json').write_text(managed_json(**{REL: OLD}))
            self.assertTrue(any('kindling.json is missing' in p for p in managed.problems(root)))
            (root / REL).mkdir(parents=True)
            (root / REL / 'kindling.json').write_text(kindling())
            (root / REL / 'recipe.toml').write_text(toml())
            self.assertEqual(managed.problems(root), [])
            (root / REL / 'kindling.json').write_text(json.dumps({'status': 'external'}))
            self.assertTrue(any('stays unmanaged' in p for p in managed.problems(root)))


class Pins(unittest.TestCase):
    def test_arch_needs_the_release_that_reads_it(self):
        self.assertEqual(managed.arch_problems({'arch': 'sm_120', 'tesserax': '>=0.7.4'}), [])
        self.assertEqual(managed.arch_problems({'arch': 'sm_120', 'tesserax': '>=0.8.0'}), [])
        self.assertEqual(managed.arch_problems({'tesserax': '>=0.6.6'}), [])
        self.assertTrue(managed.arch_problems({'arch': 'sm_120', 'tesserax': '>=0.7.3'}))
        self.assertTrue(managed.arch_problems({'arch': 'sm_120', 'tesserax': '>=0.7'}))

    def test_managed_json_shape(self):
        self.assertEqual(managed.parse(managed_json(**{REL: OLD})), {REL: OLD})
        for text in ('[]', '{"version": 2, "paths": {}}', '{"version": 1, "paths": {}, "x": 1}',
                     managed_json(**{REL: 'A' * 64}), managed_json(**{'tools/a/1x/b-c': OLD}),
                     managed_json(**{'a/b/c': OLD})):
            with self.assertRaises(managed.ManagedError):
                managed.parse(text)


if __name__ == '__main__':
    unittest.main()
