"""python3 -m unittest discover -s tools: recipe.toml declarative/pin checks and --recipe directory lint."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lint_recipe as lr  # noqa: E402

REL = 'demo/rtx-pro-6000/1x/exlr8-tessera'
SHA = 'a' * 40
HF = f'kindlingai/demo@{SHA}'
DRAFT = f'kindlingai/demo-draft@{SHA}'


def _base_readme(extra=''):
    return (
        '# Demo on 1× RTX PRO 6000\n\n'
        '![Recipe Card](docs/card.png)\n\n'
        '## Results\nok\n\n'
        '## Quickstart\n```bash\n'
        'tesserax --recipe . serve --host 0.0.0.0 --port 8100\n'
        f'{extra}```\n\n'
        '## What you need\nok\n\n'
        '## Settings\nok\n\n'
        '## Other sizes\nok\n\n'
        '## Help\nok\n\n'
        '## Engine pin\nok\n\n'
        '## License\nok\n'
    )


def _base_kindling():
    return json.dumps({
        'version': 1,
        'id': 'demo-exlr8-tessera-1x-rtx-pro-6000',
        'status': 'stable',
        'title': 'Demo',
        'tessera': {'backend': 'cuda', 'bytes': 100, 'tesserax': '>=0.7.4'},
        'default_config': 'default',
        'configs': [{
            'id': 'default',
            'nodes': 1,
            'max_context': 131072,
            'max_concurrent': 8,
            'decode': {'code': 100, 'prose': 80, 'structured': 110},
            'prefill': [{'context': 8192, 'tps': 1000}, {'context': 32768, 'tps': 900}],
            'concurrency': [{'streams': s, 'aggregate_tps': 100 * s} for s in (1, 2, 4, 8)],
        }],
    })


def _base_toml(top='', serve='', tail=''):
    return (
        'name = "demo"\n'
        f'{top}\n'
        '[weights]\n'
        f'hf = "{HF}"\n'
        f'extra = {{ draft = "{DRAFT}" }}\n\n'
        '[serve]\n'
        'task = "generate"\n'
        f'{serve}'
        f'{tail}'
    )


class LintRecipeSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.old_root = lr.ROOT
        lr.ROOT = self.root
        self.write('models.json', '{"demo": {"params": "1B"}}\n')
        self.write(f'{REL}/kindling.json', _base_kindling())
        self.write(f'{REL}/README.md', _base_readme())
        self.write(f'{REL}/AGENTS.md', '# Notes\nUse `tesserax --recipe . serve`.\n')
        self.write(f'{REL}/.env.example', '# pins\n')
        self.write(f'{REL}/.gitignore', '.env\n')
        self.write(f'{REL}/docs/card.png', 'png')
        self.write(f'{REL}/recipe.toml', _base_toml())

    def tearDown(self):
        lr.ROOT = self.old_root
        self.tmp.cleanup()

    def write(self, rel, text):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def hard_findings(self):
        return [(f, m) for f, m in lr.findings_for(REL) if lr.is_hard_finding(f, m)]

    def test_clean_declarative_recipe_passes(self):
        self.assertEqual(lr.findings_for(REL), [])

    def test_rejects_forbidden_top_level_and_profile_keys(self):
        for kwargs in (
            {'top': 'module = "hook.wasm"\n'},
            {'top': 'script = "run.js"\n'},
            {'top': 'names = "names.toml"\n'},
            {'tail': '\n[profile.alt]\nscript = "run.js"\n'},
            {'tail': '\n[profile.alt.weights]\npath = "./local"\n'},
        ):
            with self.subTest(**kwargs):
                self.write(f'{REL}/recipe.toml', _base_toml(**kwargs))
                hard = self.hard_findings()
                self.assertTrue(hard, f'expected hard error for {kwargs!r}')
                self.assertEqual(hard[0][0], 'recipe.toml')

    def test_rejects_weights_path_and_unpinned_hf(self):
        self.write(f'{REL}/recipe.toml', 'name = "demo"\n[weights]\npath = "./weights"\n')
        self.assertTrue(any('weights.path' in m for _, m in self.hard_findings()))

        self.write(f'{REL}/recipe.toml', 'name = "demo"\n[weights]\nhf = "kindlingai/demo"\n')
        self.assertTrue(any('40 hex commit' in m for _, m in self.hard_findings()))

        self.write(f'{REL}/recipe.toml',
                   f'name = "demo"\n[weights]\nhf = "{HF}"\nextra = {{ draft = "incoai/draft@main" }}\n')
        self.assertTrue(any('weights.extra.draft' in m for _, m in self.hard_findings()))

    def test_rejects_unsafe_serve_keys(self):
        for key, val in (
            ('trust_chat_template', 'true'),
            ('trust-chat-template', 'true'),
            ('tune', 'true'),
            ('host', '"0.0.0.0"'),
            ('script', '"run.js"'),
            ('port_file', '"/tmp/p"'),
            ('port-file', '"/tmp/p"'),
            ('overlay', '"local:x"'),
            ('lora', '"local:x"'),
            ('kernel_cache', '"/tmp/k"'),
            ('api_key_file', '"/etc/key"'),
            ('vision_path', '"/etc/v"'),
            ('draft', '"/etc/d"'),
            ('kv_store', '"@/etc/passwd"'),
            ('kv_store', '"ssd:/tmp,size=1G"'),
            ('kv_store', '"remote:1.2.3.4:9,size=1G"'),
        ):
            with self.subTest(key=key, val=val):
                self.write(f'{REL}/recipe.toml', _base_toml(serve=f'{key} = {val}\n'))
                self.assertTrue(any(f'serve.{key}' in m for _, m in self.hard_findings()))

            with self.subTest(profile_key=key, val=val):
                self.write(f'{REL}/recipe.toml', _base_toml(tail=f'\n[profile.alt.serve]\n{key} = {val}\n'))
                self.assertTrue(any(f'profile.alt.serve.{key}' in m for _, m in self.hard_findings()))

    def test_allows_safe_mode_and_ram_kv_store_serve_keys(self):
        self.write(
            f'{REL}/recipe.toml',
            _base_toml(
                serve='slots = 4\ndraft = "auto"\nvision_path = "off"\nkv_store = "off"\n',
                tail='\n[profile.alt.serve]\nkv_store = "ram:,size=4G"\nvision_path = "auto"\n',
            ),
        )
        self.assertEqual(self.hard_findings(), [])

    def test_rejects_recipe_toml_file_argument_in_docs(self):
        defaults = {
            'README.md': _base_readme(),
            'AGENTS.md': '# Notes\nUse `tesserax --recipe . serve`.\n',
            '.env.example': '# pins\n',
        }
        for doc, bad in (
            ('README.md', _base_readme('tesserax --recipe recipe.toml serve\n')),
            ('AGENTS.md', 'Run `tesserax --recipe ./recipe.toml serve`.\n'),
            ('.env.example', '# tesserax --recipe=recipe.toml\n'),
        ):
            with self.subTest(doc=doc):
                for name, text in defaults.items():
                    self.write(f'{REL}/{name}', text)
                self.write(f'{REL}/{doc}', bad)
                hard = self.hard_findings()
                self.assertIn((doc, lr.RECIPE_FILE_ARG_MSG), hard)

        # Negated prose outside code fences must not false-positive.
        self.write(f'{REL}/README.md', _base_readme() + '\nDo not pass `--recipe recipe.toml`; use `--recipe .`.\n')
        self.write(f'{REL}/AGENTS.md', 'Never run `--recipe recipe.toml` (use `--recipe .`, not `--recipe recipe.toml`).\n')
        self.write(f'{REL}/.env.example', '# pins\n')
        self.assertEqual(self.hard_findings(), [])

        # Unrelated "not" earlier in the line must NOT suppress a real --recipe *.toml instruction.
        self.write(f'{REL}/AGENTS.md', 'Docker is not required; run `tesserax --recipe recipe.toml serve`.\n')
        self.assertIn(('AGENTS.md', lr.RECIPE_FILE_ARG_MSG), self.hard_findings())

        # Tilde fences are treated as code fences too.
        self.write(f'{REL}/AGENTS.md', '~~~bash\n# do not skip this\ntesserax --recipe recipe.toml serve\n~~~\n')
        self.assertIn(('AGENTS.md', lr.RECIPE_FILE_ARG_MSG), self.hard_findings())

    def test_rejects_mismatched_readme_cd_path(self):
        self.write(f'{REL}/README.md', _base_readme(f'cd {REL}\n'))
        self.assertEqual(self.hard_findings(), [])

        self.write(f'{REL}/README.md', _base_readme('cd other-model/rtx-pro-6000/1x/exlr8-tessera\n'))
        hard = self.hard_findings()
        self.assertTrue(any(f == 'README.md' and 'does not match' in m for f, m in hard))

        # Tilde fences also catch mismatched cd paths.
        tilde_readme = _base_readme().replace('```bash\n', '~~~bash\n').replace('```\n', '~~~\n')
        tilde_readme = tilde_readme.replace('tesserax --recipe .', 'cd other/rtx-pro-6000/1x/exlr8-tessera\ntesserax --recipe .')
        self.write(f'{REL}/README.md', tilde_readme)
        hard = self.hard_findings()
        self.assertTrue(any(f == 'README.md' and 'does not match' in m for f, m in hard))


if __name__ == '__main__':
    unittest.main()
