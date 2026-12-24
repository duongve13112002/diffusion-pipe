"""tools/rl_smoke_test.py: what it takes for right and wrong. test_rl_run.py runs train.py as it does."""

import json
import os
import signal
import subprocess
import sys
import time
import types

import pytest
import torch

from test.test_rl_config import CUSTOM, applied
from tools import rl_smoke_test as smoke
from utils.rl import config as rl_config


class TestSmokeScript:
    def line(self, **values):
        return {'step': 1, 'loss': 0.5, 'grad_norm': 0.1, 'drift': 0.0, 'unscored': 0.0, **values}

    def test_first_steps_that_are_right_and_wrong(self):
        problems = smoke.first_step_problems
        assert problems('rdm', [self.line()]) == []
        assert 'no step' in problems('rdm', [])[0]
        assert 'drift = 0.5' in problems('art', [self.line(drift=0.5)])[0]
        assert 'grad_norm' in problems('nft', [self.line(grad_norm=0.0)])[0]
        assert 'step 1: loss is nan' in problems('nft', [self.line(loss=float('nan'))])[0]
        assert 'no image got a score' in problems('rdm', [self.line(unscored=1.0)])[0]
        assert problems('spin', [self.line(loss=0.6931)]) == [] and problems('spin', [self.line()])
        assert problems('grpo', [self.line()]) == [] and problems('grpo', [self.line(drift=0.03)])
        assert problems('rdm', [self.line(drift=0.03)], 0.05) == [] and problems('rdm', [{**self.line(), 'drift': float('nan')}])

    def test_a_config_of_ones_own_is_cut_down_without_changing_what_it_trains(self, tmp_path):
        args = type('Args', (), {'full_rollout': False, 'mock_reward': False, 'steps': 3})
        config = {'model': {'type': 'moss_image'}, 'save_every_n_steps': 100, 'keep_last_n_models': 2, 'preview': {'x': 1},
                  'adapter': {'type': 'lora'}, 'rl': {'method': 'rdm', 'eta': 2.0, 'cfg': 1.0, 'vlm': [{'model': 'judge'}],
                                                      'rewards': ['candor', 'vlm']}}
        before = json.dumps(config)
        same = smoke.shortened(config, 'rdm', args, 4, tmp_path)
        other = smoke.shortened(config, 'nft', args, 4, tmp_path)
        assert json.dumps(config) == before
        assert same['rl']['eta'] == 2.0 and 'eta' not in other['rl'] and same['rl']['prompts_per_rollout'] == 8
        assert same['adapter'] == config['adapter'] and same['rl']['rewards'] == ['candor', 'vlm']
        assert not {'preview', 'keep_last_n_models'} & set(same) and same['save_every_n_steps'] > 1e6
        args.mock_reward = args.full_rollout = True
        mocked = smoke.shortened(config, 'rdm', args, 4, tmp_path)
        assert mocked['rl']['rewards'] == ['custom'] and 'prompts_per_rollout' not in mocked['rl']
        assert 'rewards' not in smoke.shortened(config, 'spin', args, 4, tmp_path)['rl']

    def test_the_mock_rewards_are_opposites(self):
        images = [torch.full((4, 4, 3), value, dtype=torch.uint8).numpy() for value in (0, 255, 51)]
        assert smoke.bright(images, [], []) == [0, 1, 0.2] and smoke.dark(images, [], []) == [1, 0, 0.8]


class TestSmoke:
    @staticmethod
    def log(scores=(0.5,), losses=None, first=1, **values):
        values = {'grad_norm': 0.1, 'drift': 0.0, 'ratio_change': 0.0, **values}
        rest = '  '.join(f'{key}={value}' for key, value in values.items())
        losses = losses or [0.5] * len(scores)
        return '\n'.join(f'step {n}: loss={loss}  mock_mean={score}  {rest}' for n, (score, loss) in
                         enumerate(zip(scores, losses), first))

    @staticmethod
    def runner(tmp_path, answers, **args):
        class Fake(smoke.Runner):
            asked = []

            def run(self, name, script, *arguments, until=None):
                self.asked.append((name, arguments))
                return answers(name, arguments)
        return Fake(types.SimpleNamespace(logs=tmp_path, **args), [])

    @pytest.mark.parametrize('ends, good', [((0.6, 0.6), True), ((0.5, 0.505), False), ((0.4, 0.4), False)])
    def test_a_method_has_to_part_the_two_runs_in_the_right_direction(self, tmp_path, ends, good, capsys):
        ends = dict(zip(('bright', 'dark'), ends))
        runner = self.runner(tmp_path, lambda name, _: (True, self.log([0.5] * 8 + [ends[name.split('_')[-1]]] * 2)))
        smoke.check_learning(runner, tmp_path, 'rdm', 'full')
        [(name, problems)] = runner.results
        assert name == 'rdm_full' and bool(problems) != good
        assert ('does not learn' in capsys.readouterr().out) != good

    def test_a_run_that_breaks_is_a_failure(self, tmp_path):
        runner = self.runner(tmp_path, lambda name, _: ('dark' not in name, self.log([0.9] * 9)))
        smoke.check_learning(runner, tmp_path, 'nft', 'lora')
        assert runner.results == [('nft_lora_dark', ['the run did not finish'])]

    @pytest.mark.parametrize('last, good', [(0.6, True), (0.69, False)])
    def test_the_loss_of_spin_has_to_fall(self, tmp_path, last, good):
        runner = self.runner(tmp_path, lambda *_: (True, self.log([0] * 8, [0.6931] * 3 + [last] * 5)))
        smoke.check_spin(runner, tmp_path, 'full')
        assert bool(runner.results[0][1]) != good

    def test_a_resumed_run_has_to_go_on_where_it_stopped(self, tmp_path):
        def resumes_at(first):
            return self.runner(tmp_path, lambda _, flags: (True, self.log([0.5] * 2, first=first)))
        for first, good in ((5, True), (1, False)):
            runner = resumes_at(first)
            smoke.check_resume(runner, tmp_path, 'rdm')
            assert bool(runner.results[0][1]) != good
        assert runner.asked[-1][1][-1] == '--resume_from_checkpoint'

    def test_nft_too_starts_at_the_predictions_of_its_rollout(self):
        [line] = smoke.step_lines(self.log(drift=0.5))
        assert smoke.first_step_problems('nft', [line])

    @pytest.mark.parametrize('rewards', [['candor', 'adversarial'], 'adversarial', None])
    def test_the_adversarial_head_does_not_warm_up_for_longer_than_the_test(self, tmp_path, rewards):
        table = {'method': 'rdm', **({'rewards': rewards} if rewards else {})}
        args = types.SimpleNamespace(full_rollout=False, mock_reward=False, steps=3)
        short = smoke.shortened({'model': {'type': 'flux'}, 'rl': table}, 'rdm', args, 1, tmp_path)
        rl_config.apply_rl_config_defaults(short)
        assert [settings['warmup_steps'] for kind, _, settings in short['rl']['reward_tables'] if kind == 'adversarial'] == [1]

    def test_a_config_of_one_method_is_valid_for_every_other(self, tmp_path):
        for own in smoke.METHODS:
            written = applied({'method': own, **({} if own == 'spin' else CUSTOM)})['rl']
            for name in ('rewards', 'reward_tables'):
                written.pop(name)
            for method in smoke.METHODS:
                for full in (False, True):
                    args = types.SimpleNamespace(full_rollout=full, mock_reward=True, steps=3)
                    short = smoke.shortened({'model': {'type': 'flux'}, 'rl': written}, method, args, 2, tmp_path)
                    rl_config.apply_rl_config_defaults(short)
                    assert short['rl']['method'] == method


class TestRunnerProcess:
    def run(self, tmp_path, code, timeout=1.0, **keys):
        script = tmp_path / 'script.py'
        script.write_text(f'import os, sys, time\nopen({str(tmp_path / "pid")!r}, "w").write(str(os.getpid()))\n' + code)
        runner = smoke.Runner(types.SimpleNamespace(logs=tmp_path, num_gpus=1, timeout=timeout), [])
        result = *runner.run('x', script, **keys), runner.unfinished('x')
        with pytest.raises(ProcessLookupError):
            os.kill(int((tmp_path / 'pid').read_text()), 0)
        return result

    def test_a_run_is_stopped_after_its_steps_or_its_time_and_a_failure_is_seen(self, tmp_path):
        endless = 'for n in range(1, 1000):\n    print(f"step {n}: loss=0.5", flush=True)\n    time.sleep(0.1)\n'
        fine, text, _ = self.run(tmp_path, endless, until=3)
        assert fine and 3 <= len(smoke.step_lines(text)) < 100
        fine, _, reason = self.run(tmp_path, 'time.sleep(1000)\n', timeout=0.1)
        assert not fine and reason == 'stopped after 0.1 minutes (--timeout)'
        fine, _, reason = self.run(tmp_path, 'sys.exit(3)\n')
        assert not fine and reason == 'the run did not finish'
        fine, _, reason = self.run(tmp_path, 'os.kill(os.getpid(), 9)\n')
        assert not fine and 'signal 9' in reason and 'RAM' in reason
        assert self.run(tmp_path, 'print("done")\n')[0]

    def test_a_run_tells_how_far_it_is(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(smoke.Runner, 'TELL_EVERY', 0)
        code = 'time.sleep(1.5)\nprint("step 7: loss=0.5", flush=True)\ntime.sleep(1.5)\n'
        assert self.run(tmp_path, code)[0]
        first, *others = capsys.readouterr().out.splitlines()
        assert 'started' in first and str(tmp_path / 'x.log') in first
        assert 'imports its Python packages' in others[0] and others[-1].endswith('s: step 7')
        monkeypatch.undo()
        self.run(tmp_path, 'time.sleep(1.5)\n')
        assert len(capsys.readouterr().out.splitlines()) == 1

    def test_ctrl_c_and_sigterm_stop_every_run(self, tmp_path):
        """The runs are in process groups of their own, and two of them go at a time."""
        script = tmp_path / 'main.py'
        script.write_text(f"""
import signal, sys, time
from pathlib import Path
# A test run started with & by a script ignores Ctrl-C, and so would everything it starts.
signal.signal(signal.SIGINT, signal.default_int_handler)
sys.path.insert(0, {str(smoke.REPO)!r})
from tools import rl_smoke_test as smoke
sleeper = Path({str(tmp_path)!r}) / 'sleeper.py'
sleeper.write_text('import os, sys, time; open(sys.argv[1] + ".pid", "w").write(str(os.getpid())); time.sleep(200)')
smoke.tiny_run = lambda runner, folder, name, *_: runner.run(name, sleeper, Path({str(tmp_path)!r}) / name)
sys.argv = ['rl_smoke_test.py', '--cpu', '--methods', 'rdm', '--train', 'full', '--logs', {str(tmp_path / 'logs')!r}]
smoke.main()
""")
        for sign in (signal.SIGINT, signal.SIGTERM):
            process = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            try:
                files = [tmp_path / f'rdm_full_{aim}.pid' for aim in ('bright', 'dark')]
                deadline = time.monotonic() + 60
                while not all(file.exists() and file.read_text() for file in files):
                    assert process.poll() is None and time.monotonic() < deadline
                    time.sleep(0.1)
                process.send_signal(sign)
                assert process.wait(60) != 0
            finally:
                process.kill()
            for file in files:
                with pytest.raises(ProcessLookupError):
                    os.kill(int(file.read_text()), 0)
                file.unlink()


def test_how_far_a_run_is_by_its_log():
    phases = '[startup] model setup: 0.3 s (4 s since launch)\n[startup] optimizer: 0.0 s (12 s since launch)\n'
    report = '[startup] time to the first step, rank 0 and the slowest rank per phase:\n[startup]   optimizer: 0.0 s\n'
    assert 'imports' in smoke.progress_of('a warning')
    assert smoke.progress_of(phases + report) == 'starting; done: optimizer'
    assert smoke.progress_of(phases + 'step 1: loss=0.5\nstep 2: loss=0.4\n') == 'step 2'


def test_the_errors_of_a_log_are_told_apart_from_what_mentions_one():
    text = """[rank1]: Traceback (most recent call last):
[rank1]: ValueError: no such file
[rank0]: ValueError: no such file
0: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate
an Error in a caption
  raise ValueError('x')"""
    assert smoke.error_lines(text) == ['ValueError: no such file',
                                       'torch.OutOfMemoryError: CUDA out of memory. Tried to allocate']


class TestShortened:
    def shortened(self, table, method, full=False):
        args = types.SimpleNamespace(full_rollout=full, mock_reward=False, steps=3)
        return smoke.shortened({'model': {'type': 'flux'}, 'rl': table}, method, args, 2, 'out')['rl']

    def test_as_many_images_go_through_the_model_at_once_as_in_the_real_run(self):
        assert self.shortened({'rollout_batch_size': 16}, 'rdm')['images_per_prompt'] == 16
        assert self.shortened({'rollout_batch_size': 2}, 'rdm')['images_per_prompt'] == 4
        assert 'images_per_prompt' not in self.shortened({'rollout_batch_size': 16}, 'spin')

    def test_the_size_of_a_spin_rollout_is_not_that_of_the_others(self):
        sizes = {'prompts_per_rollout': 64, 'images_per_prompt': 1}
        assert not sizes.keys() & self.shortened({'method': 'spin', **sizes}, 'rdm', full=True).keys()
        assert sizes.items() <= self.shortened({'method': 'spin', **sizes}, 'spin', full=True).items()
        assert sizes.items() <= self.shortened({'method': 'rdm', **sizes}, 'art', full=True).items()

    def test_only_a_run_with_an_adversarial_head_gets_its_table(self):
        for table, method, expected in (({}, 'rdm', True), ({}, 'spin', False), ({'rewards': ['candor']}, 'rdm', False),
                                        ({'real_images': False}, 'rdm', False)):
            assert ('adversarial' in self.shortened(table, method)) == expected


def test_spin_is_skipped_for_a_dataset_of_prompts(tmp_path, capsys):
    config = tmp_path / 'config.toml'
    config.write_text('[model]\ntype = "flux"\n[rl]\nreal_images = false\n')
    runner = smoke.Runner(types.SimpleNamespace(config=config, num_gpus=1, methods=['spin']), [])
    smoke.config_checks(runner, tmp_path)
    assert not runner.results and 'skipped' in capsys.readouterr().out
