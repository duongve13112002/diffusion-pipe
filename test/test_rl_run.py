"""Whole [rl] runs of train.py with a tiny MOSS-Image on the CPU (train_tiny_moss.py): rollouts, rewards, updates, saves."""

import math
import re
import shutil
import signal
import time

import pytest
import safetensors.torch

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
    keys = {**LORA, 'ema_decay': 0.5, 'save_every_n_steps': 2, 'model': {'cache_latents': False}}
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


@pytest.mark.parametrize('method', ['grpo', 'nft'])
def test_blocks_without_a_checkpoint_make_the_same_steps(tmp_path, method):
    runs = []
    for part in ({}, {'activation_checkpointing_fraction': 0.5}):
        [text] = launch(tmp_path / 'run', options(method, 2, **part))
        runs.append(steps(text))
        shutil.rmtree(tmp_path / 'run/out')
        assert ('recomputes 2 of its 4 checkpointable layers' in text) == bool(part)
    for one, other in zip(*runs, strict=True):
        for key in ('loss', 'grad_norm', 'mock_mean', 'drift'):
            assert one[key] == pytest.approx(other[key], rel=1e-3, abs=1e-6), key


def test_nft_goes_on_from_a_checkpoint_as_if_nothing_had_happened(tmp_path):
    keys = {'model': {'cache_latents': False}}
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


def test_the_penalty_and_the_models_features_go_through_a_whole_run(tmp_path):
    [text] = launch(tmp_path / 'run', options('rdm', 2, rl={'kl_beta': 0.1, 'features': 'model', 'features_layer': 1}))
    lines = steps(text)
    assert "features = 'model' ignored" not in text and all(line['distance_model'] > 0 for line in lines)
    assert lines[0]['reference'] == pytest.approx(0, abs=1e-3)
    # The second rollout starts at its own images, not at the launch weights.
    assert lines[2]['drift'] == pytest.approx(0, abs=1e-3) and lines[2]['reference'] > 0.005


def test_a_run_stopped_between_the_updates_of_a_rollout_makes_that_rollout_again(tmp_path):
    """Its dataset is smaller than a rollout too: every one takes several epochs."""
    keys = {'rl': {'prompts_per_rollout': 16, 'images_per_prompt': 2}, 'save_every_n_epochs': 1, 'keep_last_n_models': 5}
    [text] = launch(tmp_path / 'run', {**options('rdm', 2, **keys), 'max_steps': 1})
    assert [line['step'] for line in steps(text)] == [1]
    [text] = launch(tmp_path / 'run', {**options('rdm', 2, **keys), 'max_steps': 3}, '--resume_from_checkpoint')
    lines = steps(text)
    # Step 1 had half of the first rollout. It is made again, for both of its updates.
    assert [line['step'] for line in lines] == [2, 3] and lines[0]['rollout'] == lines[1]['rollout']
    assert not smoke.first_step_problems('rdm', lines)
    names = {entry.name for entry in saved_run(tmp_path / 'run').iterdir()}
    # Named by the last epoch of the step that ended it.
    [epoch] = [int(name[5:]) for name in names if re.fullmatch(r'epoch\d+', name)]
    assert epoch > 1 and 'step3' in names


def test_two_stages_of_two_replicas_train_as_one_process(tmp_path):
    """Each replica's label goes from its own first stage to its own last."""
    [one] = [steps(launch(tmp_path / 'one', options('art', 1))[0])]
    four = steps(launch(tmp_path / 'four', options('art', 1, pipeline_stages=2), ranks=4)[0])
    for a, b in zip(one, four, strict=True):
        for key in ('loss', 'mock_mean', 'drift'):
            assert a[key] == pytest.approx(b[key], rel=2e-2, abs=2e-4), key
