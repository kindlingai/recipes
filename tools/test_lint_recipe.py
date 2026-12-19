"""python3 -m unittest discover -s tools: recipe.toml declarative/pin checks and --recipe directory lint."""
import dataclasses
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lint_recipe as lr  # noqa: E402
import vocab  # noqa: E402

REL = 'demo/rtx-pro-6000/1x/exlr8-tessera'
SHA = 'a' * 40
HF = f'kindlingai/demo@{SHA}'
DRAFT = f'kindlingai/demo-draft@{SHA}'
MAGNET_V2 = 'magnet:?xt=urn:btmh:1220' + 'a' * 64
MAGNET_V1_HEX = 'magnet:?xt=urn:btih:' + 'b' * 40
MAGNET_V1_B32 = 'magnet:?xt=urn:btih:' + 'A' * 32
MAGNET_HYBRID = f'magnet:?xt=urn:btih:{"c" * 40}&xt=urn:btmh:1220{"d" * 64}&dn=demo'
MAGNET_DRAFT = 'magnet:?xt=urn:btmh:1220' + 'e' * 64
ASR = f'kindlingai/demo-asr@{SHA}'
TTS = f'kindlingai/demo-tts@{SHA}'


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


def _live_toml(serve='', tts=True):
    extra = f'asr = "{ASR}", tts = "{TTS}"' if tts else f'asr = "{ASR}"'
    return (
        'name = "demo-live"\n'
        '[weights]\n'
        f'hf = "{HF}"\n'
        f'extra = {{ {extra} }}\n\n'
        '[serve]\n'
        'task = "live"\n'
        f'{serve}'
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
        lr.set_engine_vocab(None)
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

    def test_allows_p2p_magnet_dual_and_p2p_only_with_revision(self):
        # Peer-to-peer magnet alone (v2, v1 hex, v1 base32, hybrid).
        for mag in (MAGNET_V2, MAGNET_V1_HEX, MAGNET_V1_B32, MAGNET_HYBRID):
            with self.subTest(mag=mag):
                self.write(f'{REL}/recipe.toml', f'name = "demo"\n[weights]\nmagnet = "{mag}"\n[serve]\ntask = "generate"\n')
                self.assertEqual(self.hard_findings(), [])

        # Peer-to-peer-only magnet + revision + extra_magnets.
        self.write(
            f'{REL}/recipe.toml',
            f'name = "demo"\n[weights]\nmagnet = "{MAGNET_V2}"\nrevision = "2026-12-18/rev1"\n'
            f'extra_magnets = {{ draft = "{MAGNET_DRAFT}" }}\n[serve]\ntask = "generate"\n',
        )
        self.assertEqual(self.hard_findings(), [])

        # Dual Hugging Face + peer-to-peer magnet (base + profile override).
        self.write(
            f'{REL}/recipe.toml',
            f'name = "demo"\n[weights]\nhf = "{HF}"\nmagnet = "{MAGNET_HYBRID}"\n'
            f'extra = {{ draft = "{DRAFT}" }}\nextra_magnets = {{ draft = "{MAGNET_DRAFT}" }}\n'
            '[serve]\ntask = "generate"\n'
            f'[profile.alt.weights]\nmagnet = "{MAGNET_V1_HEX}"\nrevision = "alt-v1"\n'
            f'extra_magnets = {{ draft = "{MAGNET_V2}" }}\n',
        )
        self.assertEqual(self.hard_findings(), [])

    def test_rejects_invalid_p2p_magnets_and_missing_weight_source(self):
        for bad_mag in (
            'https://example.com/weights',
            'magnet:?dn=no-xt',
            'magnet:?xt=urn:btih:short',
            'magnet:?xt=urn:btih:' + 'a' * 39,
            'magnet:?xt=urn:btih:' + 'a' * 41,
            'magnet:?xt=urn:btmh:1220' + 'a' * 63,
            'magnet:?xt=urn:btmh:1220' + 'a' * 65,
        ):
            with self.subTest(bad_mag=bad_mag):
                self.write(f'{REL}/recipe.toml', f'name = "demo"\n[weights]\nmagnet = "{bad_mag}"\n')
                self.assertTrue(any('weights.magnet' in m for _, m in self.hard_findings()))

        # Invalid extra_magnets in base and profile.
        self.write(
            f'{REL}/recipe.toml',
            f'name = "demo"\n[weights]\nhf = "{HF}"\nextra_magnets = {{ draft = "magnet:?dn=bad" }}\n',
        )
        self.assertTrue(any('weights.extra_magnets.draft' in m for _, m in self.hard_findings()))

        self.write(
            f'{REL}/recipe.toml',
            f'name = "demo"\n[weights]\nhf = "{HF}"\n[profile.alt.weights]\nmagnet = "not-a-magnet"\n',
        )
        self.assertTrue(any('profile.alt.weights.magnet' in m for _, m in self.hard_findings()))

        # Invalid revision and missing weight source.
        self.write(
            f'{REL}/recipe.toml',
            f'name = "demo"\n[weights]\nmagnet = "{MAGNET_V2}"\nrevision = "bad rev!"\n',
        )
        self.assertTrue(any('weights.revision' in m for _, m in self.hard_findings()))

        self.write(f'{REL}/recipe.toml', 'name = "demo"\n[weights]\nrevision = "v1"\n')
        self.assertTrue(any('missing weight source' in m for _, m in self.hard_findings()))

    def test_kindling_v1_schema_weights_magnet(self):
        import build_index as bi  # noqa: E402

        validator = bi.load_validator()
        doc = json.loads(_base_kindling())
        doc['weights_magnet'] = MAGNET_HYBRID
        self.assertEqual(list(validator.iter_errors(doc)), [])

        doc['weights_magnet'] = 'https://example.com/not-a-magnet'
        self.assertTrue(list(validator.iter_errors(doc)))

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

    def test_allows_080_bounded_kv_and_live_serve_keys(self):
        self.write(
            f'{REL}/recipe.toml',
            _live_toml(
                serve=(
                    'bounded_kv = "merge"\n'
                    'bounded_kv_bias_scale = 1.0\n'
                    'bounded_kv_prefix = 256\n'
                    'asr_manifest = "k4"\n'
                    'asr_batch = 2\n'
                    'asr_priority = true\n'
                    'tts_manifest = "bit300"\n'
                    'tts_slots = 1\n'
                    'tts_context = 4096\n'
                    'live_tts_ahead_ms = 0\n'
                ),
            ),
        )
        self.assertEqual(self.hard_findings(), [])

    def test_rejects_invalid_080_live_serve_values(self):
        for key, val in (
            ('asr_manifest', '"../etc"'),
            ('asr_manifest', '"k4\\n"'),
            ('tts_manifest', '"a/b"'),
            ('tts_manifest', '"bit300\\n"'),
            ('asr_batch', '0'),
            ('asr_batch', 'true'),
            ('tts_slots', '0'),
            ('tts_context', '-1'),
            ('live_tts_ahead_ms', '-5'),
            ('live_tts_ahead_ms', 'false'),
            ('asr_priority', '"yes"'),
        ):
            with self.subTest(key=key, val=val):
                self.write(f'{REL}/recipe.toml', _live_toml(serve=f'{key} = {val}\n'))
                self.assertTrue(any(f'serve.{key}' in m for _, m in self.hard_findings()))

    def test_live_toml_fixture_is_clean(self):
        self.write(f'{REL}/recipe.toml', _live_toml())
        self.assertEqual(self.hard_findings(), [])

    def serve_findings(self, serve):
        self.write(f'{REL}/recipe.toml', _base_toml(serve=serve))
        return [m for _, m in self.hard_findings()]

    def test_settled_value_rules_follow_tessera(self):
        # Decision #4: tessera (frontend/recipe/src/lib.rs safe_serve_entry) is right.
        for serve in (
            'draft = false\n', 'draft = "auto"\n',
            'vision_path = false\n', 'vision_path = "auto"\n', 'vision_path = "off"\n', 'vision_path = "none"\n',
            'kv_store = false\n', 'kv_store = "off"\n', 'kv_store = "none"\n', 'kv_store = []\n',
            'kv_store = "ram:,size=4G,keep=system"\n',
            'kv_store = ["ram:,size=4G,name=hot", "mem:,size=8G,name=warm"]\n',
            'kv_store = "cache:c,kind=spare_ram,floor=1G; ram:,size=1.5G,persist=off,spare_ram_floor=2G"\n',
        ):
            with self.subTest(ok=serve):
                self.assertEqual(self.serve_findings(serve), [])
        for serve in (
            'draft = true\n', 'draft = "false"\n', 'draft = "off"\n', 'draft = "none"\n', 'draft = "a/b"\n',
            'vision_path = true\n', 'vision_path = "/etc/v"\n',
            'kv_store = true\n', 'kv_store = 1\n', 'kv_store = ["ram:,size=4G", 3]\n', 'kv_store = " @/etc/f"\n',
            'kv_store = "ram:"\n', 'kv_store = "ram:,size=0G"\n', 'kv_store = "ram:,size=4X"\n',
            'kv_store = "ram:,size=4G,cache=c"\n', 'kv_store = "ram:,size=4G,spare_ram_cache=on"\n',
            'kv_store = "ram:,size=4G,group=g"\n', 'kv_store = "ram:,size=4G,persist=on"\n',
            'kv_store = "off;ram:,size=4G"\n', 'kv_store = "cache:c,kind=other"\n',
            'kv_store = ["ram:,size=4G", "remote:10.0.0.2:7000,size=1G"]\n',
        ):
            with self.subTest(bad=serve):
                found = self.serve_findings(serve)
                self.assertTrue(any('serve.' + serve.split(' ')[0] in m for m in found), found)

    def test_allows_tessera_only_serve_keys(self):
        self.assertEqual(self.serve_findings(
            'diarizer_manifest = "sortformer"\ndraft_shape = "4"\ndraft_head_dtype = "bf16"\nexplain_lowering = true\n'
            'max_connections = 64\nparts = 2\npriority = 1\nreject_unknown_fields = true\nstage_weights = true\n'
            'swap_quantum = 8\n'), [])

    def test_weights_extra_keys_come_from_cli_json(self):
        for extra in (f'script = "{HF}"', f'vision_path = "{HF}", dense_overlay = "{HF}"'):
            self.write(f'{REL}/recipe.toml', f'name = "demo"\n[weights]\nhf = "{HF}"\nextra = {{ {extra} }}\n')
            found = [m for _, m in self.hard_findings()]
            self.assertEqual(bool(found), extra.startswith('script'), found)
        self.write(f'{REL}/recipe.toml',
                   f'name = "demo"\n[weights]\nhf = "{HF}"\nextra_magnets = {{ bogus = "{MAGNET_DRAFT}" }}\n')
        self.assertTrue(any('weights.extra_magnets.bogus' in m for _, m in self.hard_findings()))

    def test_live_cross_field_rules(self):
        for toml, why in (
            (_base_toml(serve='asr_priority = true\n'), 'without `serve.task = "live"`'),
            (_base_toml().replace(f'draft = "{DRAFT}"', f'asr = "{ASR}"'), 'without `serve.task = "live"`'),
            (_base_toml().replace('task = "generate"', 'task = "live"'), 'needs a `[weights.extra]` asr'),
            (_live_toml(serve='tts_slots = 2\n', tts=False), 'need a `[weights.extra]` tts'),
            (_live_toml(tts=False).replace(f'asr = "{ASR}"', 'asr = "kindlingai/asr@main"'), 'asr'),
            (_live_toml() + '\n[profile.text]\nunset = ["task"]\n', 'profile.text: sets live options'),
            (_live_toml(serve='tts-slots = 1\ntts_slots = 1\n'), 'repeats'),
        ):
            with self.subTest(why=why):
                self.write(f'{REL}/recipe.toml', toml)
                found = [m for _, m in self.hard_findings()]
                self.assertTrue(any(why in m for m in found), found)

    def test_default_profile_must_name_a_profile(self):
        self.write(f'{REL}/recipe.toml', _base_toml(top='default_profile = "fast"\n'))
        self.assertTrue(any('default_profile' in m for _, m in self.hard_findings()))
        self.write(f'{REL}/recipe.toml', _base_toml(top='default_profile = "fast"\n', tail='\n[profile.fast]\n'))
        self.assertEqual(self.hard_findings(), [])

    def test_serve_keys_come_from_cli_json(self):
        pinned = vocab.load()
        lr.set_engine_vocab(dataclasses.replace(
            pinned,
            serve_allow=(pinned.serve_allow - {'slots'}) | {'new_flag'},
            serve_checked=pinned.serve_checked | {'new_checked'},
        ))
        found = self.serve_findings('slots = 4\nnew_flag = 1\nnew_checked = 1\n')
        self.assertTrue(any('disallowed `serve.slots`' in m for m in found), found)
        self.assertTrue(any('serve.new_checked' in m and 'CHECKED_SERVE' in m for m in found), found)
        self.assertFalse(any('new_flag' in m for m in found), found)

    def test_value_rules_cover_exactly_the_checked_keys(self):
        self.assertEqual(set(lr.CHECKED_SERVE), set(vocab.load().serve_checked))

    def test_live_workload_lint_headline_and_card(self):
        import build_index as bi  # noqa: E402
        import card as card_mod  # noqa: E402

        self.write('models.json', json.dumps({'qwen4-35b-a3b-live': {'params': '35B-A3B', 'workload': 'live'}}))
        rel = 'qwen4-35b-a3b-live/dgx-spark/1x/exlr8-tessera'
        k = {
            'version': 1,
            'id': 'qwen4-35b-a3b-live-exlr8-tessera-1x-spark',
            'status': 'experimental',
            'title': 'Qwen4 35B-A3B Live Voice',
            'tessera': {'backend': 'cuda', 'bytes': 40_771_321_856, 'tesserax': '>=0.8.0', 'arch': 'sm_121'},
            'default_config': 'default',
            'configs': [{
                'id': 'default',
                'nodes': 1,
                'max_context': 32768,
                'max_concurrent': 2,
                'first_audio_p50_ms': 411.0,
                'first_audio_p95_ms': 734.0,
                'quality': [{'name': 'Transcript parity', 'value': '24/24 clips match standalone ASR'}],
            }],
        }
        self.write(f'{rel}/kindling.json', json.dumps(k))
        self.write(f'{rel}/README.md', _base_readme(f'cd {rel}\n'))
        self.write(f'{rel}/AGENTS.md', '# Notes\nUse `tesserax --recipe . serve`.\n')
        self.write(f'{rel}/.env.example', '# pins\n')
        self.write(f'{rel}/.gitignore', '.env\n')
        self.write(f'{rel}/docs/card.png', 'png')
        self.write(f'{rel}/recipe.toml', _live_toml(serve='asr_manifest = "k4"\nasr_priority = true\n', tts=False))
        self.assertEqual(lr.findings_for(rel), [])
        self.assertEqual(bi.fmt_c1({'model': 'qwen4-35b-a3b-live'}, k['configs'][0]), '411 ms to first audio')
        rows = card_mod.card_rows(k, k['configs'][0], hardware_label='DGX Spark (GB10)')
        self.assertTrue(any(r[0] == 'section' and 'Voice to first audio' in r[1] for r in rows))

        del k['configs'][0]['first_audio_p50_ms']
        self.write(f'{rel}/kindling.json', json.dumps(k))
        self.assertTrue(any('first_audio_p50_ms' in str(f) for f in lr.findings_for(rel)))

    def test_image_and_decide_workload_lint_and_card_rendering(self):
        import build_index as bi  # noqa: E402
        import card as card_mod  # noqa: E402

        self.write(
            'models.json',
            json.dumps({
                'qwen-image-2.1': {'params': '7B+8B', 'workload': 'image'},
                'clef-2': {'params': '56.8B-A3.1B', 'workload': 'decide'},
            }),
        )

        img_rel = 'qwen-image-2.1/rtx-4090/1x/exlr8-tessera'
        img_k = {
            'version': 1,
            'id': 'qwen-image-2.1-exlr8-tessera-1x-rtx-4090',
            'status': 'stable',
            'title': 'Qwen-Image 2.1',
            'tessera': {'backend': 'cuda', 'bytes': 12_000_000_000, 'tesserax': '>=0.8.0', 'arch': 'sm_89'},
            'default_config': 'default',
            'configs': [{
                'id': 'default',
                'nodes': 1,
                'image_size': 1024,
                'image_steps': 40,
                'image_latency_p50_s': 6.4,
                'image_latency_p95_s': 6.7,
                'text_encode_ms': 120.0,
                'denoise_ms': 5900.0,
                'denoise_step_ms': 147.5,
                'vae_decode_ms': 380.0,
                'quality': [{'name': 'BF16 parity', 'value': 'cos 0.9994 / PSNR 38.2 dB'}],
            }],
        }
        self.write(f'{img_rel}/kindling.json', json.dumps(img_k))
        self.write(f'{img_rel}/README.md', _base_readme(f'cd {img_rel}\n'))
        self.write(f'{img_rel}/AGENTS.md', '# Notes\nUse `tesserax --recipe . serve`.\n')
        self.write(f'{img_rel}/.env.example', '# pins\n')
        self.write(f'{img_rel}/.gitignore', '.env\n')
        self.write(f'{img_rel}/docs/card.png', 'png')
        self.write(f'{img_rel}/recipe.toml', _base_toml(serve='image_size = 1024\n').replace('task = "generate"', 'task = "image"'))
        self.assertEqual(lr.findings_for(img_rel), [])
        self.assertIn('6.4 s/img (1024px)', bi.fmt_c1({'model': 'qwen-image-2.1'}, img_k['configs'][0]))
        rows = card_mod.card_rows(img_k, img_k['configs'][0], hardware_label='RTX 4090 (24 GB)')
        self.assertTrue(any(r[0] == 'section' and 'Image generation' in r[1] for r in rows))
        self.assertTrue(any(r[0] == 'section' and 'Pipeline stages' in r[1] for r in rows))

        dec_rel = 'clef-2/mac-m2-max/1x/exlr8-tessera'
        dec_k = {
            'version': 1,
            'id': 'clef-2-exlr8-tessera-1x-mac-m2-max',
            'status': 'stable',
            'title': 'Clef-2',
            'tessera': {'backend': 'metal', 'bytes': 22_000_000_000, 'tesserax': '>=0.8.0'},
            'default_config': 'default',
            'configs': [{
                'id': 'default',
                'nodes': 1,
                'max_context': 16384,
                'max_concurrent': 4,
                'decisions_per_sec': 12.5,
                'latency_p50_ms': 80.0,
                'latency_p95_ms': 92.0,
                'decide_concurrency': [
                    {'streams': 1, 'aggregate_dps': 12.5, 'latency_p50_ms': 80.0},
                    {'streams': 4, 'aggregate_dps': 36.2, 'latency_p50_ms': 110.5},
                ],
                'quality': [{'name': 'BF16 parity', 'value': '99.8% argmax match'}],
            }],
        }
        self.write(f'{dec_rel}/kindling.json', json.dumps(dec_k))
        self.write(f'{dec_rel}/README.md', _base_readme(f'cd {dec_rel}\n'))
        self.write(f'{dec_rel}/AGENTS.md', '# Notes\nUse `tesserax --recipe . serve`.\n')
        self.write(f'{dec_rel}/.env.example', '# pins\n')
        self.write(f'{dec_rel}/.gitignore', '.env\n')
        self.write(f'{dec_rel}/docs/card.png', 'png')
        self.write(f'{dec_rel}/recipe.toml', _base_toml(serve='manifest = "k4"\n').replace('task = "generate"', 'task = "decide"'))
        self.assertEqual(lr.findings_for(dec_rel), [])
        self.assertIn('12.5 dec/s (80 ms)', bi.fmt_c1({'model': 'clef-2'}, dec_k['configs'][0]))
        self.assertIn('36.2 dec/s (110.5 ms)', bi.fmt_c4({'model': 'clef-2'}, dec_k['configs'][0]))
        rows = card_mod.card_rows(dec_k, dec_k['configs'][0], hardware_label='Apple M2 Max (32 GB)')
        self.assertTrue(any(r[0] == 'section' and 'Decisions · dec/s' in r[1] for r in rows))
        self.assertTrue(any(r[0] == 'section' and 'Latency · ms, one request' in r[1] for r in rows))


if __name__ == '__main__':
    unittest.main()
