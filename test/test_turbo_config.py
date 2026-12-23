"""utils/turbo/config.py: the [turbo] table, what it does to the rest of a config, and the examples and the document."""

import re
from pathlib import Path

import pytest
import toml

from test.test_turbo_rollout import Toy
from utils import common
from utils.turbo import config as turbo

REPO = Path(__file__).resolve().parent.parent


def applied(table=None, model=None, **keys):
    config = {'model': {'type': 'flux', **(model or {})}, 'turbo': dict(table or {}), **keys}
    turbo.apply_turbo_config_defaults(config)
    return config


def test_an_empty_table_is_dmd_with_the_models_own_settings(capsys):
    table = applied()['turbo']
    assert (table['method'], table['steps'], table['sampler'], table['cfg'], table['shift']) == ('dmd', 4, 'euler', None, None)
    assert table['teacher_on'] == 'gpu' and 'cfg_baking' not in table and 'states' not in table
    assert 'ignored' not in capsys.readouterr().out
    settings = turbo.turbo_settings(Toy(), table, False)
    assert (settings['steps'], settings['cfg'], settings['shift'], settings['negative_prompt']) == (4, 1.0, None, '')
    assert turbo.cfg_scale(table, Toy(), False) == 3.0 and turbo.cfg_scale({'cfg': 5}, Toy(), False) == 5.0


@pytest.mark.parametrize('config, on', [
    ({'model': {'type': 'flux'}, 'turbo': {}}, True), ({'model': {'type': 'flux'}}, False),
    ({'model': {'type': 'iris'}, 'turbo': {'stage1_steps': 3}}, False), ({'model': {'type': 'iris'}, 'turbo': {'method': 'dmd'}}, True)])
def test_a_table_of_the_iris_trainers_is_left_to_them(config, on):
    assert turbo.is_on(config) == on
    before = repr(config)
    turbo.apply_turbo_config_defaults(config)
    assert (repr(config) == before) != on


@pytest.mark.parametrize('table, words', [
    ({'method': 'gan'}, 'method must be one of'), ({'steps': 0}, 'steps must be a whole number'), ({'steps': True}, 'steps'),
    ({'steps': 4.0}, 'steps'), ({'shift': 0}, 'shift must be a number above 0'), ({'seed': -1}, 'seed'), ({'guidance': 'x'}, 'guidance'),
    ({'sigmas': 0.5}, 'list of numbers'), ({'sigmas': [0.5, 0.9]}, 'must fall'), ({'sigmas': [1.2, 0.5]}, 'must fall'),
    ({'sigmas': []}, 'must fall'), ({'sigmas': [1.0, 0.5, 0.5]}, 'must fall'), ({'sigmas': [0]}, 'must fall'), ({'sampler': 'heun'}, 'sampler'),
    ({'cfg': -1}, 'cfg'), ({'cfg': float('nan')}, 'cfg'), ({'fake_updates': 0}, 'fake_updates'), ({'fake_warmup': -1}, 'fake_warmup'),
    ({'fake_lr_ratio': 0}, 'fake_lr_ratio'), ({'schedule': 'full'}, 'schedule'), ({'normalize': 'none'}, 'normalize'),
    ({'noise_shift': 0}, 'noise_shift'), ({'teacher_on': 'disk'}, 'teacher_on'),
    ({'method': 'pfm', 'cfg_baking': 0.5}, 'cfg_baking'), ({'method': 'pfm', 'edit_cfg_baking': 0}, 'edit_cfg_baking'),
    ({'method': 'pfm', 'caption_dropout': 1.5}, 'caption_dropout'), ({'method': 'pfm', 'lpips_weight': 0, 'dino_weight': 0}, 'both 0'),
    ({'method': 'pfm', 'sigma_weight': 'v'}, 'sigma_weight'), ({'method': 'pfm', 'lpips_crop': 8}, 'lpips_crop'),
    ({'method': 'pfm', 'dino_size': 3}, 'dino_size'), ({'method': 'pfm', 'decode_crop': -1}, 'decode_crop'),
    ({'method': 'pfm', 'decode_checkpoint': 1}, 'true or false'),
    ({'method': 'pfm', 'lpips_model': ''}, 'lpips_model must be a path'), ({'method': 'pfm', 'dino_model': 3}, 'dino_model must be a path'), ({'method': 'pfm', 'decode_frames': 0}, 'decode_frames'),
    ({'method': 'piflow', 'policy': 'dx'}, 'policy'), ({'method': 'piflow', 'states': 0}, 'states'),
    ({'method': 'piflow', 'policy': 'gmflow', 'policy_temperature': 2}, 'policy_temperature'), ({'method': 'piflow', 'repulsion': 1}, 'repulsion'), ({'method': 'piflow', 'policy': 'gmflow', 'components': 1}, 'components'),
    ({'method': 'piflow', 'policy': 'gmflow', 'policy_dropout': 1}, 'policy_dropout'),
    ({'method': 'piflow', 'policy': 'gmflow', 'final_step_scale': 0}, 'final_step_scale'),
    ({'method': 'piflow', 'policy': 'gmflow', 'policy_substeps': 0}, 'policy_substeps'), ('dmd', 'must be a table')])
def test_a_wrong_value_is_refused_by_its_name(table, words):
    config = {'model': {'type': 'flux'}, 'turbo': table}
    with pytest.raises(ValueError, match=words):
        turbo.apply_turbo_config_defaults(config)


@pytest.mark.parametrize('table, words, then', [
    ({'method': 'pfm', 'fake_updates': 3, 'cfg': 2}, "cfg, fake_updates ignored: method = 'pfm'", {}),
    ({'colour': 1}, 'unknown keys, which are ignored: colour', {}),
    ({'sigmas': [1, 0.5, 0], 'steps': 9, 'shift': 3.0}, 'steps, shift ignored', {'sigmas': [1.0, 0.5], 'steps': 2, 'shift': None}),
    ({'method': 'piflow', 'sampler': 'lcm'}, 'sampler ignored', {'sampler': 'euler'}),
    ({'method': 'piflow', 'components': 4, 'policy_temperature': 0.5}, 'components, policy_temperature ignored', {'policy': 'stock'}),
    ({'method': 'piflow', 'policy': 'gmflow', 'sampler': 'euler'}, 'sampler ignored', {'sampler': 'euler'}),
    ({'method': 'pfm', 'decode_crops': 3}, 'decode_crops ignored', {'decode_crops': 1}),
    ({'method': 'piflow', 'steps': 1}, 'trained as asked', {'steps': 1})])
def test_a_key_that_does_not_apply_is_named_and_ignored(table, words, then, capsys):
    found = applied(table)['turbo']
    assert words in capsys.readouterr().out
    assert {key: found[key] for key in then} == then
    # What was ignored leaves the default, or no key at all.
    assert found.get('fake_updates', 5) == 5 and 'colour' not in found


def test_the_sampler_is_that_of_the_method():
    assert applied({'method': 'pfm'})['turbo']['sampler'] == 'lcm' and applied({'sampler': 'lcm'})['turbo']['sampler'] == 'lcm'


def test_a_step_with_nan_is_skipped_unless_told_otherwise():
    assert applied()['skip_nonfinite_steps'] is True and applied(skip_nonfinite_steps=False)['skip_nonfinite_steps'] is False
    # DeepSpeed does it, and the key would only be warned about.
    assert 'skip_nonfinite_steps' not in applied(zero={'stage': 2})


def test_other_trainings_and_the_ordinary_loss_are_put_aside(capsys):
    config = applied({}, model={'min_t': 0.1, 'stream_loss': {}, 'shift': 3}, rl={'method': 'rdm'}, reward={'x': 1},
                     adapter={'type': 'lora', 'dropout': 0.1}, huber_delta=0.1, optimizer={'type': 'adamw', 'gradient_release': True})
    out = capsys.readouterr().out
    for words in ('[rl] ignored', '[reward] ignored', '[model.stream_loss] ignored', '[adapter] dropout ignored', 'gradient_release ignored',
                  'min_t', 'huber_delta'):
        assert words in out, words
    assert 'rl' not in config and config['adapter']['dropout'] == 0 and not config['optimizer']['gradient_release']
    # Comparing with a picture works with it.
    assert applied({'method': 'pfm'}, adapter={'type': 'lora', 'dropout': 0.1})['adapter']['dropout'] == 0.1


class TestTeacher:
    def test_it_is_the_model_the_run_starts_from(self):
        for keys, frozen in (({'adapter': {}}, False), ({}, True)):
            assert turbo.has_frozen_teacher(applied({}, **keys)) == frozen
        assert not turbo.has_frozen_teacher(applied({'teacher_on': 'cpu'})) and not turbo.has_frozen_teacher(applied({'method': 'pfm'}))
        assert not turbo.has_frozen_teacher({'model': {'type': 'flux'}})

    def test_another_one_is_named_by_teacher(self, tmp_path, capsys):
        config = applied({'teacher_on': 'cpu'}, adapter={}, blocks_to_swap=4,
                         teacher={'path': '/models/a.safetensors', 'loss_weight': 0.3})
        out = capsys.readouterr().out
        assert '[teacher] loss_weight ignored' in out and "teacher_on = 'cpu' ignored" in out and 'blocks_to_swap ignored' in out
        assert 'teacher' not in config and config['turbo']['teacher_path'] == '/models/a.safetensors' and config['blocks_to_swap'] == 0
        assert turbo.has_frozen_teacher(config)
        folder = tmp_path / 'lora'
        folder.mkdir()
        (folder / 'adapter_model.safetensors').write_bytes(b'')
        merged = applied({}, adapter={}, teacher={'merge_adapters': [{'path': str(folder), 'weight': 0.5}]})
        assert len(merged['turbo']['teacher_adapters']) == 1 and turbo.has_frozen_teacher(merged)

    def test_blocks_can_be_swapped_without(self, capsys):
        assert applied({}, adapter={}, blocks_to_swap=4)['blocks_to_swap'] == 4
        assert 'ignored' not in capsys.readouterr().out
        # train.py swaps blocks beside an adapter only.
        assert applied({'teacher_on': 'cpu'}, blocks_to_swap=4)['blocks_to_swap'] == 0
        assert 'can only be swapped beside an [adapter]' in capsys.readouterr().out
        # The advice is for a teacher which is a copy of the trained model.
        for table, other, advised in (({}, {}, True), ({'method': 'pfm'}, {}, False), ({}, {'teacher': {'path': 'x'}}, False)):
            common._warned.clear()
            applied(table, blocks_to_swap=4, **other)
            said = capsys.readouterr().out
            assert 'can only be swapped' in said and ("teacher_on = 'cpu' saves" in said) == advised

    def test_settings_without_an_effect_are_named(self, capsys):
        assert applied({'teacher_on': 'cpu'}, adapter={})['turbo']['teacher_on'] == 'gpu'
        assert 'teacher_on ignored' in capsys.readouterr().out
        for optimizer in ({'type': 'Automagic'}, {'type': 'genericoptim', 'automagic': True}):
            common._warned.clear()
            applied({'fake_lr_ratio': 2.0}, optimizer=optimizer)
            assert 'fake_lr_ratio ignored' in capsys.readouterr().out
        applied({'fake_lr_ratio': 2.0}, optimizer={'type': 'adamw'})
        applied({}, optimizer={'type': 'automagic'})
        assert 'ignored' not in capsys.readouterr().out
        table = applied({'method': 'piflow', 'policy': 'gmflow', 'sigmas': [1.0, 0.5], 'final_step_scale': 0.3})['turbo']
        assert 'final_step_scale ignored' in capsys.readouterr().out and table['final_step_scale'] == 0.5
        assert applied({'method': 'piflow', 'components': 4})['turbo']['components'] == 8

    def test_pfm_has_none(self, capsys):
        config = applied({'method': 'pfm'}, teacher={'path': 'x'})
        assert '[teacher] ignored' in capsys.readouterr().out and not turbo.has_frozen_teacher(config)

    @pytest.mark.parametrize('teacher', ['x', {'path': ''}, {'path': 3}, {'merge_adapters': [{'path': '/not/there'}]}])
    def test_a_wrong_one_is_refused(self, teacher):
        with pytest.raises((ValueError, FileNotFoundError)):
            applied({}, teacher=teacher)


class TestPreviews:
    def test_they_are_drawn_as_the_model_is_trained(self, capsys):
        table = applied({'steps': 4, 'shift': 2.0})['turbo']
        found = turbo.preview_settings(Toy(), table, False, {'cfg': 7.0, 'steps': 30, 'seed': 5, 'width': 512})
        assert (found['cfg'], found['steps'], found['shift'], found['seed'], found['width']) == (1.0, 4, 2.0, 5, 512)
        assert '[preview] cfg, steps ignored' in capsys.readouterr().out
        common._warned.clear()
        turbo.preview_settings(Toy(), table, False, {'cfg': 1.0, 'steps': 4})
        assert 'ignored' not in capsys.readouterr().out

    def test_a_model_of_pfm_takes_any_number_of_steps(self):
        table = applied({'method': 'pfm', 'sigmas': [1.0, 0.5]})['turbo']
        assert turbo.preview_settings(Toy(), table, False, {})['sigmas'] == [1.0, 0.5]
        found = turbo.preview_settings(Toy(), table, False, {'steps': 8})
        assert found['steps'] == 8 and found['sigmas'] is None and found['sampler'] == 'lcm'


def test_a_mixture_needs_an_output_layer_that_can_be_replaced(capsys):
    table = applied({'method': 'piflow', 'policy': 'gmflow'})['turbo']
    assert turbo.uses_mixture(Toy(), table) and turbo.turbo_settings(Toy(), table, False)['mixture']

    class Fixed(Toy):
        turbo_head = None
    assert not turbo.uses_mixture(Fixed(), table) and "policy = 'gmflow' ignored" in capsys.readouterr().out
    assert 'mixture' not in turbo.turbo_settings(Fixed(), table, False)


def test_a_key_the_model_has_no_use_for(capsys):
    class NoShift(Toy):
        preview_unused = ('shift', 'guidance')
    settings = turbo.turbo_settings(NoShift(), applied({'shift': 3.0})['turbo'], False)
    assert '[turbo] shift ignored: toy' in capsys.readouterr().out and not {'shift', 'guidance'} & set(settings)


EXAMPLES = sorted({*(REPO / 'examples/turbo').glob('turbo_*.toml'), *(REPO / 'examples/moss_image').glob('*_turbo_*.toml')}
                  - {REPO / 'examples/moss_image/moss_image_turbo_dataset.toml'})


@pytest.mark.parametrize('path', EXAMPLES, ids=lambda path: path.stem)
def test_the_examples_are_valid_and_nothing_in_them_is_ignored(path, capsys):
    text = path.read_text()
    # The commented settings too: what a reader uncomments has to be valid.
    inside = text[text.index('[turbo]'):text.index('[teacher]') if '[teacher]' in text else text.index('[preview]')]
    for version in (text, text.replace(inside, re.sub(r'^#(\w+ = )', r'\1', inside, flags=re.M))):
        common._warned.clear()
        config = toml.loads(version)
        assert (REPO / config['dataset']).is_file()
        turbo.apply_turbo_config_defaults(config)
        assert 'ignored' not in capsys.readouterr().out
        gpus = 8 if '8xb200' in path.stem or 'moss' in path.stem else 1
        images = config['micro_batch_size_per_gpu'] * config['gradient_accumulation_steps'] * gpus
        assert images >= turbo.FEW_IMAGES[config['turbo']['method']]
        # A config that names itself names itself rightly.
        assert f'--config {path.relative_to(REPO)}' in text


def test_the_table_in_the_main_example_is_valid(capsys):
    text = (REPO / 'examples/main_example.toml').read_text()
    lines = text[text.index('#[turbo]\n'):].splitlines()
    table = toml.loads('\n'.join(re.sub(r'^#(?! )', '', line) for line in lines))['turbo']
    assert set(table) >= {'method', 'steps', 'lpips_model', 'dino_model'}
    for method in turbo.METHODS:
        # The keys of the other methods are there to be chosen from.
        applied({key: value for key, value in table.items() if key != 'method' and key in {**turbo.DEFAULTS, **turbo.METHOD_DEFAULTS[method]}}
                | {'method': method})
    assert 'ignored' not in capsys.readouterr().out


def test_the_document_names_every_setting():
    text = (REPO / 'docs/turbo.md').read_text()
    keys = {*turbo.DEFAULTS, *(key for keys in turbo.METHOD_DEFAULTS.values() for key in keys)}
    assert not [key for key in sorted(keys) if f'`{key}`' not in text]
    for link in re.findall(r'\]\(\.\./(examples/[^)]+)\)', text):
        assert (REPO / link).is_file(), link
    anchors = {re.sub(r'[^\w\- ]', '', line.lstrip('# ').lower()).replace(' ', '-') for line in text.splitlines() if line.startswith('#')}
    assert not [name for name in re.findall(r'\]\(#([^)]+)\)', text) if name not in anchors]
