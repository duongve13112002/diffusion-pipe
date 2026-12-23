"""Whole [rl] runs of train.py with a tiny MOSS-Image on the CPU (train_tiny_moss.py): rollouts, rewards, updates, saves."""

import json
import math
import re
import signal
import time

import pytest
import safetensors.torch
import torch

from test.test_train_end_to_end import launch, start, steps
from tools import rl_smoke_test as smoke

LORA = {'adapter': {'type': 'lora', 'rank': 4, 'dtype': 'float32'}}


def options(method, rollouts=2, reward=None, rl=None, **keys):
    made = smoke.tiny_options(method, rollouts, reward or smoke.mock('bright'), **keys)
    made['rl'].update({'prompts_per_rollout': 4, 'images_per_prompt': 4, 'steps': 3, 'rollout_batch_size': 4, **(rl or {})})
    if method == 'spin':
        made['rl'].pop('images_per_prompt')
    return made


def saved_run(folder):
    [run] = (folder / 'out').iterdir()
    return run


def weights(folder, name):
    [file] = (saved_run(folder) / name).glob('*.safetensors')
    return safetensors.torch.load_file(file)


def test_a_lora_on_two_replicas_with_ema_resumes_and_starts_at_its_own_images(tmp_path):
    keys = {**LORA, 'ema_decay': 0.5, 'checkpoint_every_n_steps': 2, 'save_every_n_steps': 2, 'model': {'cache_latents': False}}
    texts = launch(tmp_path / 'run', options('rdm', 1, **keys), ranks=2)
    first = steps(texts[0])
    assert not smoke.first_step_problems('rdm', first)
    assert [line['step'] for line in first] == [1, 2] and first[1]['drift'] > 0
    assert {name.name for name in saved_run(tmp_path / 'run').iterdir()} >= {'step2', 'global_step2'}
    before = weights(tmp_path / 'run', 'step2')
    assert any(value.abs().sum() > 0 for key, value in before.items() if 'lora_B' in key)
    assert (saved_run(tmp_path / 'run') / 'step2/ema').is_dir()

    texts = launch(tmp_path / 'run', options('rdm', 2, **keys), '--resume_from_checkpoint', ranks=2)
    second = steps(texts[0])
    assert [line['step'] for line in second] == [3, 4] and [line['rollout'] for line in second] == [1, 1]
    # The new images come from the resumed weights, which the first update then meets unchanged.
    assert not smoke.first_step_problems('rdm', second)


@pytest.mark.parametrize('method', ['grpo', 'nft'])
def test_two_pipeline_stages_make_the_steps_of_one(tmp_path, method):
    runs = [steps(launch(tmp_path / f'run{stages}', options(method, 2, pipeline_stages=stages), ranks=stages)[0])
            for stages in (1, 2)]
    assert [line['step'] for line in runs[0]] == [1, 2]
    assert not smoke.first_step_problems(method, runs[0])
    for one, two in zip(*runs, strict=True):
        for key in ('loss', 'grad_norm', 'mock_mean', 'drift'):
            assert one[key] == pytest.approx(two[key], rel=2e-2, abs=2e-4), key


def test_zero_3_shards_and_trains_as_plain_replicas_do(tmp_path):
    runs = []
    for name, keys in (('plain', {}), ('zero', {'zero': {'stage': 3}})):
        [text, _] = launch(tmp_path / name, options('rdm', 1, rl={'features': 'model'} if keys else {}, **keys), ranks=2)
        runs.append(steps(text))
        assert ("features = 'model' ignored" in text) == bool(keys)
    for one, other in zip(*runs, strict=True):
        assert one['mock_mean'] == pytest.approx(other['mock_mean'], abs=2e-4)
        assert one['loss'] == pytest.approx(other['loss'], rel=2e-2)


def test_nft_goes_on_from_a_checkpoint_as_if_nothing_had_happened(tmp_path):
    keys = {'checkpoint_every_n_steps': 1, 'model': {'cache_latents': False}}
    whole = steps(launch(tmp_path / 'whole', options('nft', 3, **keys))[0])
    launch(tmp_path / 'run', options('nft', 2, **keys))
    [last] = steps(launch(tmp_path / 'run', options('nft', 3, **keys), '--resume_from_checkpoint')[0])
    for key in ('step', 'rollout', 'loss', 'grad_norm', 'mock_mean', 'drift'):
        assert last[key] == pytest.approx(whole[2][key], rel=1e-3, abs=1e-6), key


def test_a_sigterm_in_the_middle_of_a_rollout_saves_and_gives_the_rollout_up(tmp_path):
    # So many images that the second rollout is not over when the signal comes.
    keys = {'rl': {'prompts_per_rollout': 16, 'images_per_prompt': 8, 'updates_per_rollout': 1, 'steps': 6}}
    [(process, log)] = start(tmp_path / 'run', options('art', 50, **keys))
    try:
        deadline = time.time() + 300
        while not steps(log.read_text()):
            assert process.poll() is None and time.time() < deadline, log.read_text()[-5000:]
            time.sleep(0.05)
        time.sleep(1)
        process.send_signal(signal.SIGTERM)
        sent = time.time()
        process.wait(timeout=60)
    finally:
        process.kill()
    text = log.read_text()
    [saved] = map(int, re.findall(r'SIGTERM: the training checkpoint of step (\d+) is saved', text))
    trained = steps(text)
    # It did not make the rest of the images first.
    assert time.time() - sent < trained[0]['rollout_seconds']
    assert trained[-1]['step'] == saved
    [text] = launch(tmp_path / 'run', {**options('art', 50, **keys), 'max_steps': saved + 1}, '--resume_from_checkpoint')
    [line] = steps(text)
    assert (line['step'], line['rollout']) == (saved + 1, saved)


def test_a_judge_and_what_the_model_knows_itself_score_a_mixed_dataset_together(tmp_path):
    from test.test_rl_vlm import FakeServer
    smoke.write_backbone(tmp_path / 'backbone')
    servers = [FakeServer(), FakeServer()]
    reward = {
        'rewards': ['candor', 'adversarial', 'vlm'], 'candor': {'probes': 2, 'levels': [0.6]},
        'adversarial': {'backbone': str(tmp_path / 'backbone'), 'size': 56, 'warmup_steps': 2, 'head_steps': 1},
        'vlm': [{'name': 'first', 'model': 'judge', 'endpoints': [server.url for server in servers]},
                {'name': 'second', 'model': 'judge', 'endpoints': [servers[0].url], 'applies_to': 'reference'}]}
    try:
        [text] = launch(tmp_path / 'run', options('rdm', 2, reward, rl={'save_samples_every': 1}))
    finally:
        [server.stop() for server in servers]
    lines = steps(text)
    assert len(lines) == 4 and all(math.isfinite(line[key]) for line in lines
                                   for key in ('candor_raw', 'adversarial_mean', 'first_mean', 'second_mean'))
    assert all(server.requests for server in servers)
    # The prompts of the edit folder came with their pictures.
    assert max(len(request['pictures']) for request in servers[0].requests) == 3
    assert list(saved_run(tmp_path / 'run').rglob('*.jpg')) or list(saved_run(tmp_path / 'run').rglob('*.png'))


def test_spin_takes_the_datasets_pictures_and_says_what_it_ignores(tmp_path):
    [text] = launch(tmp_path / 'run', options('spin', 3, rl={'rewards': ['candor']}, gradient_accumulation_steps=7, **LORA))
    lines = steps(text)
    assert not smoke.first_step_problems('spin', lines) and lines[0]['loss'] == pytest.approx(math.log(2), abs=1e-3)
    assert '[rl] rewards ignored' in text and 'gradient_accumulation_steps ignored' in text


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
        assert problems('grpo', [self.line(ratio_change=0.0)]) == [] and problems('grpo', [self.line()])

    def test_a_config_of_ones_own_is_cut_down_without_changing_what_it_trains(self, tmp_path):
        args = type('Args', (), {'full_rollout': False, 'mock_reward': False, 'steps': 3})
        config = {'model': {'type': 'moss_image'}, 'save_every_n_steps': 100, 'keep_last_n_models': 2, 'sample': {'x': 1},
                  'adapter': {'type': 'lora'}, 'rl': {'method': 'rdm', 'eta': 2.0, 'cfg': 1.0, 'vlm': [{'model': 'judge'}],
                                                      'rewards': ['candor', 'vlm']}}
        before = json.dumps(config)
        same = smoke.shortened(config, 'rdm', args, 4, tmp_path)
        other = smoke.shortened(config, 'nft', args, 4, tmp_path)
        assert json.dumps(config) == before
        assert same['rl']['eta'] == 2.0 and 'eta' not in other['rl'] and same['rl']['prompts_per_rollout'] == 8
        assert same['adapter'] == config['adapter'] and same['rl']['rewards'] == ['candor', 'vlm']
        assert not {'sample', 'keep_last_n_models'} & set(same) and same['save_every_n_steps'] > 1e6
        args.mock_reward = args.full_rollout = True
        mocked = smoke.shortened(config, 'rdm', args, 4, tmp_path)
        assert mocked['rl']['rewards'] == ['custom'] and 'prompts_per_rollout' not in mocked['rl']
        assert 'rewards' not in smoke.shortened(config, 'spin', args, 4, tmp_path)['rl']

    def test_the_mock_rewards_are_opposites(self):
        images = [torch.full((4, 4, 3), value, dtype=torch.uint8).numpy() for value in (0, 255, 51)]
        assert smoke.bright(images, [], []) == [0, 1, 0.2] and smoke.dark(images, [], []) == [1, 0, 0.8]
