"""tools/turbo_smoke_test.py: what it takes for right and wrong. test_turbo_run.py runs train.py as it does."""

import json
import sys
import types

import pytest

from test import test_rl_smoke_tool
from tools import turbo_smoke_test as smoke
from utils.turbo.config import apply_turbo_config_defaults, uses_mixture

runner = test_rl_smoke_tool.TestSmoke.runner


def lines(count=40, start=1.0, end=0.5, key='loss', **values):
    return [{'step': i + 1, 'loss': 1.0, 'grad_norm': 0.1, key: start + (end - start) * i / max(count - 1, 1), **values}
            for i in range(count)]


def log(found):
    return '\n'.join(f'step {line["step"]}: loss={line["loss"]}  ' + '  '.join(
        f'{key}={value}' for key, value in line.items() if key not in ('step', 'loss')) for line in found)


def test_numbers_that_are_right_and_wrong():
    problems = smoke.problems_of
    assert problems('pfm', lines()) == [] and 'does not fall' in problems('pfm', lines(end=0.99))[0]
    for method in ('piflow', 'gmflow'):
        assert problems(method, lines(key='teacher_gap')) == []
        assert 'teacher_gap does not fall' in problems(method, lines(end=2.0, key='teacher_gap'))[0]
        # A few steps of a real model show no trend.
        assert problems(method, lines(3, end=2.0, key='teacher_gap')) == []
    good = lines(6, key='x0_std', fake_loss=0.3)
    assert problems('dmd', good) == []
    assert 'leave their range' in problems('dmd', lines(6, end=4.0, key='x0_std', fake_loss=0.3))[0]
    assert 'no fake_loss' in problems('dmd', lines(6, key='x0_std'))[0]
    for method in smoke.METHODS:
        assert 'no step' in problems(method, [])[0]
        assert 'step 2: loss is nan' in problems(method, [*lines(1), {'step': 2, 'loss': float('nan'), 'grad_norm': 1.0}])[0]
        assert 'grad_norm is 0' in problems(method, lines(3, grad_norm=0.0))[0]


def test_the_checks_of_the_tiny_model(tmp_path, monkeypatch):
    monkeypatch.setattr(smoke, 'write_networks', lambda folder: None)

    def answers(name, flags):
        found = lines(6, key='x0_std', fake_loss=0.3) if name.startswith(('dmd', 'stages')) else lines(key='loss')
        if name == 'resume':
            found = [{**line, 'step': line['step'] + 2 * ('--resume_from_checkpoint' in flags)} for line in lines(2)]
        return name != 'pfm_lora', log(found)
    fake = runner(tmp_path, answers, methods=['dmd', 'pfm'], train=['full', 'lora'], num_gpus=1)
    smoke.tiny_checks(fake, tmp_path)
    results = dict(fake.results)
    assert list(results) == ['dmd_full', 'dmd_lora', 'pfm_full', 'pfm_lora', 'resume']
    assert [name for name, problems in results.items() if problems] == ['pfm_lora']
    # Any even number of GPUs is cut into two stages as well.
    for gpus in (2, 3, 8):
        fake = runner(tmp_path, answers, methods=['dmd'], train=['lora'], num_gpus=gpus)
        smoke.tiny_checks(fake, tmp_path)
        assert ('pipeline_stages' in dict(fake.results)) == (gpus % 2 == 0)


@pytest.mark.parametrize('own', smoke.METHODS)
def test_a_config_of_one_method_is_valid_for_every_other(tmp_path, own, capsys):
    config = {'model': {'type': 'flux'}, 'save_every_n_steps': 100, 'keep_last_n_models': 2, 'preview': {'x': 1}, 'adapter': {'type': 'lora'},
              'turbo': smoke.tiny_options(own, 1, tmp_path, {'steps': 6, 'shift': 2.5})['turbo']}
    before = json.dumps(config)
    args = types.SimpleNamespace(steps=3)
    for method in smoke.METHODS:
        short = smoke.shortened(config, method, args, 1, tmp_path)
        assert not {'preview', 'keep_last_n_models'} & set(short) and short['save_every_n_steps'] > 1e6
        apply_turbo_config_defaults(short)
        table = short['turbo']
        assert (table['steps'], table['shift']) == (6, 2.5) and table['method'] == smoke.table_of(method)['method']
        assert uses_mixture(types.SimpleNamespace(turbo_head=('a',)), table) == (method == 'gmflow')
        # Its own keys stay, those of another are not carried over.
        assert (table.get('components') == 4) == (method == own == 'gmflow')
        assert table.get('fake_warmup') == (1 if method == 'dmd' else None)
        assert 'ignored' not in capsys.readouterr().out
    assert json.dumps(config) == before


def test_a_config_without_the_table_is_enough(tmp_path):
    short = smoke.shortened({'model': {'type': 'flux'}, 'rl': {}}, 'piflow', types.SimpleNamespace(steps=3), 1, tmp_path)
    assert short['turbo'] == {'method': 'piflow'} and 'rl' not in short


def test_a_config_is_run_until_its_steps_are_done(tmp_path):
    path = tmp_path / 'mine.toml'
    path.write_text("[model]\ntype = 'flux'\n")
    seen = []

    class Fake(smoke_runner()):
        def run(self, name, script, *arguments, until=None):
            seen.append((name, until, arguments))
            return True, log(lines(3, key='x0_std', fake_loss=0.3, step_time=2.0))
    fake = Fake(types.SimpleNamespace(logs=tmp_path, config=path, num_gpus=1, methods=['dmd'], steps=3), [])
    smoke.config_checks(fake, tmp_path)
    assert fake.results == [('dmd', [])] and seen[0][1] == 3 and seen[0][2][-1] == tmp_path / 'dmd.toml'


def smoke_runner():
    from tools.rl_smoke_test import Runner
    return Runner


@pytest.mark.parametrize('arguments, words', [(['--config', 'x.toml', '--cpu'], '--config needs GPUs'), (['--methods', 'gan'], 'invalid choice')])
def test_a_command_line_that_makes_no_sense(monkeypatch, capsys, arguments, words):
    monkeypatch.setattr(sys, 'argv', ['turbo_smoke_test.py', *arguments])
    with pytest.raises(SystemExit) as stop:
        smoke.main()
    assert words in str(stop.value.code) + capsys.readouterr().err
