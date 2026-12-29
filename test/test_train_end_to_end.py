"""train.py from its command line to its last save, in processes of its own: a tiny MOSS-Image on the CPU, a dataset with
and without reference images, evaluation, saves and a resume. The other tests call the pieces; here train.py joins them."""

import base64
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SCRIPT = Path(__file__).with_name('train_tiny_moss.py')
TEACHER = {'loss_weight': 0.5, 'references': True}


def start(root, options, *flags, ranks=1, nodes=1):
    """[(process, its log)] of a run. `nodes`: as if the ranks were on so many machines."""
    with socket.socket() as free:
        free.bind(('127.0.0.1', 0))
        port = free.getsockname()[1]
    env = {**os.environ, 'MASTER_ADDR': '127.0.0.1', 'MASTER_PORT': str(port), 'WORLD_SIZE': str(ranks),
           'LOCAL_WORLD_SIZE': str(ranks // nodes), 'TINY_LAUNCH': str(port), 'OMP_NUM_THREADS': '1'}
    logs = [root.with_name(f'{root.name}_{port}_{rank}.log') for rank in range(ranks)]
    processes = []
    for rank, log in enumerate(logs):
        with open(log, 'w') as out:
            processes.append(subprocess.Popen(
                [sys.executable, str(SCRIPT), str(root), json.dumps(options), *flags],
                env={**env, 'RANK': str(rank), 'LOCAL_RANK': str(rank % (ranks // nodes)),
                     'TINY_NODE': f'node{rank // (ranks // nodes)}' if nodes > 1 else ''}, stdout=out, stderr=subprocess.STDOUT))
    return list(zip(processes, logs))


def launch(root, options, *flags, ranks=1, nodes=1):
    processes, logs = zip(*start(root, options, *flags, ranks=ranks, nodes=nodes))
    try:
        for process in processes:
            process.wait(timeout=400)
    finally:
        for process in processes:
            process.kill()
    texts = [log.read_text() for log in logs]
    for process, text in zip(processes, texts):
        assert process.returncode == 0 and 'TRAINED TO THE END' in text, text[-5000:]
    return texts


def steps(text):
    """[{name: value}] of the step lines rank 0 prints."""
    lines = re.findall(r'^step (\d+): (loss=.*)$', text, re.M)
    return [{'step': int(n), **{k: float(v) for k, v in re.findall(r'(\S+?)=(\S+)', line)}} for n, line in lines]


def test_a_mixed_run_with_a_teacher_and_a_broken_picture_trains_and_resumes(tmp_path):
    options = {'teacher': TEACHER, 'model': {'cache_latents': False}, 'truncate': ['plain/1.png']}
    [text] = launch(tmp_path / 'run', options)
    first = steps(text)
    assert [s['step'] for s in first] == list(range(1, 9))
    assert re.search(r'WARNING: \S*plain/1\.png: OSError: image file is truncated.*another sample takes its place', text)
    # The teacher term is on every step, those with references included, and each kind has its average.
    assert all('distill_loss' in s for s in first)
    assert {'loss_avg_reference', 'loss_avg_no_reference'} <= set(first[-1])
    # Four steps of each kind: the common average is the mean of the two.
    assert first[-1]['loss_avg'] == pytest.approx(
        (first[-1]['loss_avg_reference'] + first[-1]['loss_avg_no_reference']) / 2, rel=2e-3)

    [text] = launch(tmp_path / 'run', {**options, 'epochs': 2, 'truncate': []}, '--resume_from_checkpoint')
    second = steps(text)
    assert [s['step'] for s in second] == list(range(9, 17))
    # The averages went on from the checkpoint: one step of one kind cannot have moved the other's.
    before, after = first[-1], second[0]
    assert sum(before[k] == after[k] for k in ('loss_avg_reference', 'loss_avg_no_reference')) == 1
    [run] = (tmp_path / 'run/out').iterdir()
    assert {'epoch1', 'epoch2'} <= {p.name for p in run.iterdir()}


def test_the_thread_keys_reach_the_run(tmp_path):
    [(process, log)] = start(tmp_path / 'run', {'cache_read_threads': 0})
    try:
        process.wait(timeout=400)
    finally:
        process.kill()
    assert process.returncode != 0 and 'cache_read_threads must be a whole number of at least 1' in log.read_text()


def test_a_pipeline_stage_that_waits_for_the_batch_does_not_look_busy(tmp_path):
    options = {'teacher': {'loss_weight': 0.5}, 'model': {'cache_latents': False, 'cache_text_embeddings': False}, 'data': 'plain',
               'pipeline_stages': 3, 'eval_before_first_step': False, 'slow_vae': 2, 'log_step_timing': 4}
    texts = launch(tmp_path / 'run', options, ranks=3)
    first, middle, last = [json.loads(re.search(r'TIME OF THIS RANK (.*)', text)[1]) for text in texts]
    # Every step encodes the picture of its own batch, two seconds long. The first stage alone runs the VAE: the last one waits for
    # its latents and the middle one for the teacher to begin.
    assert first['vae'] > 1900
    for waiting in (middle, last):
        assert waiting['other_gpus'] > 1900
        assert all(ms < 500 for name, ms in waiting.items() if name not in ('other_gpus', 'host_wait')), waiting
    # The teacher encodes the captions, in the first stage; every stage runs its part of the teacher and of the student.
    assert first['text_encoder'] > 0 and middle['text_encoder'] == 0
    assert all(stage[name] > 0 for stage in (first, middle, last) for name in ('teacher', 'forward', 'backward', 'optimizer'))
    assert re.search(r'^step 4 time, .*vae [2-9].*teacher \S+ \(all 3 stages \S+\)', texts[0], re.M)


@pytest.mark.parametrize('generic', [False, True], ids=['moss', 'other models'])
@pytest.mark.parametrize('stages', [1, 2])
def test_the_log_shows_the_loss_toward_the_teacher_and_the_parts_of_the_step(tmp_path, generic, stages):
    options = {'teacher': {'loss_weight': 0.5}, 'generic_teacher': generic, 'data': 'plain', 'pipeline_stages': stages,
               'steps_per_print': 2, 'logging_steps': 2}
    text = launch(tmp_path / 'run', options, ranks=2)[0]
    lines = steps(text)
    assert [line['step'] for line in lines] == [2, 4][:len(lines)] and lines
    for line in lines:
        assert line['distill_lambda'] == 0.5
        assert line['distill_loss'] == pytest.approx(0.5 * line['teacher_loss'], rel=2e-3)
        assert line['loss'] == pytest.approx(line['flow_loss'] + line['distill_loss'], rel=2e-3)
        assert line['teacher_loss'] > 0
        parts = ['batch_time', 'train_time'] + ['teacher_time'] * (stages > 1)
        assert ('teacher_time' in line) == (stages > 1)
        assert 0.5 * line['step_time'] < sum(line[part] for part in parts) <= 1.001 * line['step_time']
    # One speed, that of the whole step; DeepSpeed's line for the learning rates stays.
    assert 'iter time' not in text and len(re.findall(r'step=\d+, skipped=0, lr=\[', text)) == len(lines)


@pytest.mark.parametrize('stage', [2, 3])
def test_a_step_that_deepspeed_leaves_out_is_not_in_the_averages(tmp_path, stage):
    text = launch(tmp_path / 'run', {'zero': {'stage': stage}, 'poisoned_step': 1}, ranks=2)[0]
    assert re.search(r'^step 2: skipped by DeepSpeed, the gradient is not finite \(loss nan\); 1 in a row, 1 in all', text, re.M)
    lines = steps(text)
    assert len(lines) > 2 and all(line['loss_avg'] == line['loss_avg'] for line in lines)


def test_a_run_whose_launcher_gets_sigterm_saves_a_checkpoint_and_resumes(tmp_path):
    """The real launcher: it sends SIGTERM to the DataLoader workers and to one training process after the other."""
    world = base64.urlsafe_b64encode(json.dumps({'localhost': [0, 1]}).encode()).decode()
    options = {'data': 'plain', 'model': {'cache_latents': False}, 'epochs': 500, 'save_every_n_epochs': 1000,
               'checkpoint_every_n_epochs': 1000, 'eval_before_first_step': False, 'eval_every_n_epochs': 1000}
    with socket.socket() as free:
        free.bind(('127.0.0.1', 0))
        port = free.getsockname()[1]
    log = tmp_path / 'launcher.log'
    with open(log, 'w') as out:
        launcher = subprocess.Popen(
            [sys.executable, '-m', 'deepspeed.launcher.launch', f'--world_info={world}', '--master_addr=127.0.0.1',
             f'--master_port={port}', '--no_local_rank', str(SCRIPT), str(tmp_path / 'run'), json.dumps(options)],
            env={**os.environ, 'TINY_LAUNCH': str(port), 'OMP_NUM_THREADS': '1'}, stdout=out, stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + 200
        while 'step 3: loss' not in log.read_text():
            assert launcher.poll() is None and time.time() < deadline, log.read_text()[-5000:]
            time.sleep(0.1)
        launcher.send_signal(signal.SIGTERM)
        launcher.wait(timeout=60)
    finally:
        launcher.kill()
    text = log.read_text()
    assert launcher.returncode != 0 and 'DataLoader worker' not in text
    [saved] = re.findall(r'SIGTERM: the training checkpoint of step (\d+) is saved', text)
    [run] = (tmp_path / 'run/out').iterdir()
    assert (run / 'latest').read_text() == f'global_step{saved}'
    # Nothing was trained after the save.
    assert steps(text)[-1]['step'] == int(saved)

    texts = launch(tmp_path / 'run', {**options, 'max_steps': int(saved) + 2}, '--resume_from_checkpoint', ranks=2)
    assert [s['step'] for s in steps(texts[0])] == [int(saved) + 1, int(saved) + 2]


def test_a_finished_run_without_its_model_saves_it_on_the_resume(tmp_path):
    options = {'data': 'plain', 'max_steps': 3, 'ema_decay': 0.5, 'eval_datasets': [], 'eval_before_first_step': False,
               'save_every_n_steps': 1, 'checkpoint_every_n_epochs': 100, 'save_every_n_epochs': 100, 'keep_last_n_checkpoints': 2}
    launch(tmp_path / 'run', options)
    [run] = (tmp_path / 'run/out').iterdir()

    def kept():
        return sorted(p.name for p in run.iterdir() if p.name.startswith(('step', 'global')))
    assert kept() == ['global_step3', 'step2', 'step3']
    saved = {p.name: p.read_bytes() for p in (run / 'step3/ema').iterdir()}
    # As a kill between the last checkpoint and the model leaves it.
    shutil.rmtree(run / 'step3')
    [text] = launch(tmp_path / 'run', options, '--resume_from_checkpoint')
    assert 'nothing left to train' in text and steps(text) == [] and kept() == ['global_step3', 'step2', 'step3']
    assert {p.name: p.read_bytes() for p in (run / 'step3/ema').iterdir()} == saved
    [text] = launch(tmp_path / 'run', options, '--resume_from_checkpoint')
    assert 'Saving model' not in text


def test_two_pipeline_stages_train_past_a_broken_reference_and_a_broken_picture(tmp_path):
    texts = launch(tmp_path / 'run', {'teacher': TEACHER, 'model': {'cache_latents': False}, 'pipeline_stages': 2,
                                      'truncate': ['ref1/1.png', 'plain/2.png']}, ranks=2)
    for file in ('ref1/1.png', 'plain/2.png'):
        assert f'{file}: OSError: image file is truncated' in texts[0]
    # The last stage takes the latents, the text and the masks of the first, and reads no picture itself. Its evaluation
    # is of the same samples too.
    assert 'cannot be decoded' not in texts[1]
    assert len(steps(texts[0])) == 8 and all('distill_loss' in s for s in steps(texts[0]))


def test_a_run_with_one_kind_of_batch_has_the_common_average_alone(tmp_path):
    [text] = launch(tmp_path / 'run', {'data': 'plain', 'eval_datasets': [], 'adapter': {
        'type': 'lora', 'rank': 2, 'dtype': 'float32'}})
    assert len(steps(text)) == 4
    assert 'loss_avg=' in text and 'loss_avg_no_reference' not in text


PREVIEWS = {'every_n_steps': 3, 'every_n_epochs': 1, 'before_first_step': True, 'weights': 'both', 'steps': 3, 'sample': [
    {'prompt': 'a cat'},
    {'prompt': 'a red house', 'reference_images': ['{data}/ref1/1.png', '{data}/ref2/2.png'], 'width': 128, 'height': 64,
     'seed': 5, 'cfg': 1.0},
    {'prompt': 'a dog', 'steps': 2, 'negative_prompt': 'blurry'}]}
# The tiny model has three layers; two batches a step with two replicas or one.
PREVIEW_RUN = {'data': 'plain', 'ema_decay': 0.5, 'max_steps': 4, 'gradient_accumulation_steps': 1,
               'model': {'cache_latents': False, 'sample_uncond_skip_layers': [1]}}


def previews(root):
    """{step: {file name: pixels}}"""
    [run] = (root / 'out').iterdir()
    return {int(folder.name[4:]): {p.stem: np.asarray(Image.open(p)).astype(int) for p in folder.iterdir()}
            for folder in (run / 'previews').iterdir() if folder.is_dir()}


@pytest.fixture(scope='module')
def previewed(tmp_path_factory):
    root = tmp_path_factory.mktemp('previews') / 'run'
    [text] = launch(root, {**PREVIEW_RUN, 'preview': PREVIEWS})
    assert 'WARNING: the preview' not in text, text
    return text, previews(root)


def test_previews_are_made_when_asked_and_leave_the_training_as_it_was(previewed):
    text, made = previewed
    # train_tiny_moss.py compares the weights and the random state around each.
    assert [text.count(f'UNCHANGED BY {name}') for name in ('prepare', 'start', 'make')] == [1, 1, 3]
    assert [s['step'] for s in steps(text)] == [1, 2, 3, 4]
    # Before the first step, every third step, and at the end of the epoch, which is the last step.
    assert sorted(made) == [0, 3, 4]
    names = {f'{i:02d}_{kind}' for i in range(3) for kind in ('model', 'ema')}
    assert all(set(images) == names for images in made.values())
    assert made[0]['00_model'].shape == (64, 64, 3) and made[0]['01_model'].shape == (64, 128, 3)
    # The average starts as the weights and then lags behind them.
    for name in ('00', '01', '02'):
        assert (made[0][f'{name}_model'] == made[0][f'{name}_ema']).all()
        assert (made[4][f'{name}_model'] != made[4][f'{name}_ema']).any()
        assert (made[4][f'{name}_model'] != made[0][f'{name}_model']).any()


@pytest.mark.parametrize('setup', [{'pipeline_stages': 2}, {}, {'zero': {'stage': 3}}], ids=['stages', 'replicas', 'zero3'])
def test_previews_on_two_ranks_are_the_ones_of_one(previewed, setup, tmp_path):
    texts = launch(tmp_path / 'run', {**PREVIEW_RUN, **setup, 'preview': PREVIEWS}, ranks=2)
    assert not any('WARNING: the preview' in text for text in texts), texts
    assert all(text.count('UNCHANGED BY make') == (3 if 'pipeline_stages' in setup else 2) for text in texts)
    made, alone = previews(tmp_path / 'run'), previewed[1]
    # Two replicas get through the epoch in half the steps.
    assert sorted(made) == ([0, 3, 4] if 'pipeline_stages' in setup else [0, 2])
    for step in (0, 3, 4) if 'pipeline_stages' in setup else (0,):
        for name, image in alone[step].items():
            assert abs(made[step][name] - image).max() <= 1, (step, name)
    last = made[max(made)]
    assert all((last[f'{i:02d}_model'] != last[f'{i:02d}_ema']).any() for i in range(3))


@pytest.mark.parametrize('zero', [{}, {'zero': {'stage': 3}}], ids=['replicas', 'zero3'])
def test_previews_without_an_evaluation_that_loads_the_vae_on_every_rank(zero, tmp_path):
    # Without skip layers the forwards of a step are all alike, and DeepSpeed keeps the small parameters gathered.
    texts = launch(tmp_path / 'run', {**PREVIEW_RUN, **zero, 'model': {'cache_latents': False, 'sample_uncond_skip_layers': []},
                                      'eval_datasets': [], 'eval_before_first_step': False, 'preview': PREVIEWS}, ranks=2)
    assert not any('WARNING: the preview' in text for text in texts), texts
    assert all(text.count('UNCHANGED BY make') == 2 for text in texts) and sorted(previews(tmp_path / 'run')) == [0, 2]


def test_a_lora_with_cached_latents_and_references_gets_previews(tmp_path):
    [text] = launch(tmp_path / 'run', {**PREVIEW_RUN, 'data': 'mixed', 'max_steps': 3,
                                       'model': {**PREVIEW_RUN['model'], 'cache_latents': True},
                                       'preview': {**PREVIEWS, 'every_n_epochs': 0, 'weights': 'ema'},
                                       'adapter': {'type': 'lora', 'rank': 2, 'dtype': 'float32'}})
    assert 'WARNING: the preview' not in text and text.count('UNCHANGED BY make') == 2
    made = previews(tmp_path / 'run')
    assert sorted(made) == [0, 3] and set(made[3]) == {'00', '01', '02'}


@pytest.mark.parametrize('stages', [1, 2], ids=['replicas', 'stages'])
def test_sigterm_to_one_rank_during_a_preview_saves_the_step_before_it(stages, tmp_path):
    # Minutes of sampling, were it not for the signal.
    options = {**PREVIEW_RUN, 'pipeline_stages': stages, 'epochs': 9, 'max_steps': 9, 'checkpoint_every_n_epochs': 100,
               'save_every_n_epochs': 100, 'preview': {'every_n_steps': 1, 'prompts': ['a cat', 'a dog'], 'steps': 100000}}
    runs = start(tmp_path / 'run', options, ranks=2)
    try:
        deadline = time.time() + 200
        while 'step 1: loss' not in runs[0][1].read_text():
            assert all(process.poll() is None for process, _ in runs) and time.time() < deadline, runs[0][1].read_text()[-5000:]
            time.sleep(0.1)
        time.sleep(2)
        runs[1][0].send_signal(signal.SIGTERM)
        assert [process.wait(timeout=60) for process, _ in runs] == [143, 143]
    finally:
        for process, _ in runs:
            process.kill()
    text = runs[0][1].read_text()
    assert 'Previews of step 1: stopped for SIGTERM' in text and [s['step'] for s in steps(text)] == [1]
    [run] = (tmp_path / 'run/out').iterdir()
    assert (run / 'latest').read_text() == 'global_step1' and not (run / 'previews/step1').exists()


def test_swapped_blocks_make_the_same_steps(tmp_path):
    """Also when a part of them runs without a checkpoint beside reentrant ones."""
    runs, keys = [], {'eval_before_first_step': False, 'adapter': {'type': 'lora', 'rank': 4, 'dtype': 'float32'}}
    part = {'blocks_to_swap': 1, 'activation_checkpointing_fraction': 0.5, 'reentrant_activation_checkpointing': True}
    for swapped in ({}, {'blocks_to_swap': 1}, part):
        # The same folder: the order of the pictures goes by their paths.
        [text] = launch(tmp_path / 'run', {**keys, **swapped})
        runs.append(steps(text))
        shutil.rmtree(tmp_path / 'run/out')
        assert ('SWAPPED' in text) == bool(swapped)
        assert ('stage 0 recomputes 2 of its 4 checkpointable layers' in text) == (swapped is part)
    assert len(runs[0]) > 2
    for run in runs[1:]:
        assert [line['loss'] for line in runs[0]] == pytest.approx([line['loss'] for line in run], rel=1e-3)


def test_blocks_without_a_checkpoint_beside_a_teachers_pipeline_make_the_same_steps(tmp_path):
    keys = {'teacher': {'loss_weight': 0.5}, 'data': 'plain', 'pipeline_stages': 2, 'eval_before_first_step': False}
    runs = []
    for part in ({}, {'activation_checkpointing_fraction': 0.5}):
        texts = launch(tmp_path / 'run', {**keys, **part}, ranks=2)
        runs.append(steps(texts[0]))
        shutil.rmtree(tmp_path / 'run/out')
        # Of the four blocks the first stage has one, whose half is rounded up.
        assert 'recomputes' not in texts[0]
        assert ('stage 1 recomputes 2 of its 3 checkpointable layers' in texts[1]) == bool(part)
    # In the first step the student is still the teacher.
    assert len(runs[0]) > 2 and all(line['teacher_loss'] > 0 for line in runs[0][1:])
    for key in ('loss', 'teacher_loss', 'grad_norm'):
        assert [line[key] for line in runs[0]] == pytest.approx([line[key] for line in runs[1]], rel=1e-3), key


def test_weights_stepped_between_the_micro_batches_of_a_pipeline_train_to_the_end(tmp_path):
    """[optimizer] gradient_release on a full fine-tune: AdamW steps the first layer too, which nothing checkpoints."""
    options = {'data': 'plain', 'pipeline_stages': 2, 'gradient_accumulation_steps': 2, 'activation_checkpointing_fraction': 0.5,
               'optimizer': {'type': 'adamw', 'lr': 1e-3, 'gradient_release': True}, 'eval_before_first_step': False}
    texts = launch(tmp_path / 'run', options, ranks=2)
    assert 'activation_checkpointing_fraction is ignored with [optimizer] gradient_release' in texts[0]
    lines = steps(texts[0])
    assert lines and all(line['loss'] == line['loss'] for line in lines)


def test_a_lora_with_references_trains_wherever_the_stages_are_cut(tmp_path):
    """The stage's last output that nothing trains is in passes its checkpointed blocks untouched: marking it as in need of a
    gradient must not change what the blocks find when they run again."""
    launch(tmp_path / 'run', {'data': 'edit', 'adapter': {'type': 'lora', 'rank': 4, 'dtype': 'float32'}, 'pipeline_stages': 2,
                              'partition_method': 'manual', 'partition_split': [3]}, ranks=2)
