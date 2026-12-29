"""Whole runs of train.py as on two machines with two GPUs each (train_tiny_moss.py): the data-parallel copies stay the same,
and a process that fails or is killed ends all others. Nothing here ends them but utils/rank_watch.py: there is no launcher."""

import re
import signal
import time

import pytest

from test.test_train_end_to_end import launch, start, steps

LORA = {'adapter': {'type': 'lora', 'rank': 4, 'dtype': 'float32'}}
RUN = {'data': 'plain', 'epochs': 2, 'eval_before_first_step': False}


@pytest.mark.parametrize('keys', [
    {'optimizer': {'type': 'Kron', 'lr': 1e-3, 'memory_save_mode': 'all_diag'}, 'draws_apart': True},
    {'pipeline_stages': 2, 'optimizer': {'type': 'automagic', 'lr': 1e-3}, 'ema_decay': 0.5},
], ids=['random numbers in the optimizer', 'stages and learning rates of every stage'])
def test_the_copies_on_both_machines_stay_the_same(tmp_path, keys):
    if keys['optimizer']['type'] == 'Kron':
        pytest.importorskip('pytorch_optimizer')
    # The runner compares the weights at the end.
    texts = launch(tmp_path / 'run', {**RUN, **keys}, ranks=4, nodes=2)
    assert all('REPLICAS ALIKE' in text for text in texts)
    assert sum(text.count('Global batch size') for text in texts) == 1
    assert steps(texts[0])
    if 'pipeline_stages' in keys:
        # Rank 0 logs the learning rates of the other stage as well.
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        event_file, = (tmp_path / 'run').rglob('events.out.tfevents*')
        logged = EventAccumulator(str(event_file)).Reload().Histograms('train/automagic_lrs')
        parameters = [int(re.search(r'REPLICAS ALIKE in (\d+)', text).group(1)) for text in texts[:2]]
        assert logged and all(event.histogram_value.num == sum(parameters) for event in logged)


def ended(runs, seconds):
    end = time.monotonic() + seconds
    try:
        for process, _ in runs:
            process.wait(max(0.1, end - time.monotonic()))
    finally:
        for process, _ in runs:
            process.kill()
    return [log.read_text() for _, log in runs]


@pytest.mark.parametrize('keys', [{}, {'pipeline_stages': 2}, {'zero': {'stage': 3}, **LORA}], ids=['replicas', 'stages', 'zero'])
def test_a_gpu_that_runs_out_of_memory_ends_the_run_on_both_machines(tmp_path, keys):
    runs = start(tmp_path / 'run', {**RUN, **keys, 'fails_at': [1, 2]}, ranks=4, nodes=2)
    texts = ended(runs, 200)
    assert all(process.returncode for process, _ in runs)
    for rank in (0, 1, 3):
        assert 'global rank 2 on node1: RuntimeError: this GPU ran out of memory' in texts[rank] \
            or 'Connection closed by peer' in texts[rank] or 'Connection reset' in texts[rank], texts[rank][-3000:]
    assert any('the run has failed: global rank 2 on node1: RuntimeError' in text for text in texts)


def test_a_process_that_is_killed_ends_the_run_on_both_machines(tmp_path):
    runs = start(tmp_path / 'run', {**RUN, 'epochs': 200, 'eval_every_n_epochs': 200, 'save_every_n_epochs': 200,
                                    'checkpoint_every_n_epochs': 200}, ranks=4, nodes=2)
    end = time.monotonic() + 200
    while not steps(runs[0][1].read_text()):
        assert time.monotonic() < end and all(process.poll() is None for process, _ in runs)
        time.sleep(0.5)
    runs[3][0].send_signal(signal.SIGKILL)
    texts = ended(runs, 60)
    assert all(process.returncode for process, _ in runs)
    # gloo notices as well, which NCCL would not, and a process may end with its error before it is told.
    for text in texts[:3]:
        assert any(reason in text for reason in ('the run has failed: ', 'Connection closed by peer', 'Connection reset')), text[-3000:]
    assert not any('TRAINED TO THE END' in text for text in texts)
