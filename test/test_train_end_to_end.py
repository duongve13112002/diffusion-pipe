"""train.py from its command line to its last save, in processes of its own: a tiny MOSS-Image on the CPU, a dataset with
and without reference images, evaluation, saves and a resume. The other tests call the pieces; here train.py joins them."""

import base64
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name('train_tiny_moss.py')
TEACHER = {'loss_weight': 0.5, 'references': True}


def launch(root, options, *flags, ranks=1):
    with socket.socket() as free:
        free.bind(('127.0.0.1', 0))
        port = free.getsockname()[1]
    env = {**os.environ, 'MASTER_ADDR': '127.0.0.1', 'MASTER_PORT': str(port), 'WORLD_SIZE': str(ranks),
           'LOCAL_WORLD_SIZE': str(ranks), 'TINY_LAUNCH': str(port), 'OMP_NUM_THREADS': '1'}
    logs = [root.with_name(f'{root.name}_{port}_{rank}.log') for rank in range(ranks)]
    processes = []
    for rank, log in enumerate(logs):
        with open(log, 'w') as out:
            processes.append(subprocess.Popen(
                [sys.executable, str(SCRIPT), str(root), json.dumps(options), *flags],
                env={**env, 'RANK': str(rank), 'LOCAL_RANK': str(rank)}, stdout=out, stderr=subprocess.STDOUT))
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
