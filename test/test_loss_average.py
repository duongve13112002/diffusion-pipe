"""train/loss_avg and train/epoch_loss (utils/step_stats.py LossAverage), and their state in the
training checkpoint."""

import types

import pytest
import torch
from deepspeed.runtime.checkpoint_engine.torch_checkpoint_engine import TorchCheckpointEngine

from utils import saver as saver_util
from utils.step_stats import LossAverage


def test_the_average_covers_the_last_window_of_steps():
    average = LossAverage(3)
    average.add(4.0)
    assert average.average() == 4.0
    for loss in (2.0, 6.0, 1.0):
        average.add(loss)
    assert average.average() == pytest.approx(3.0)      # 2, 6 and 1: the 4 has left the window


def test_the_epoch_average_covers_the_epoch_and_starts_again():
    average = LossAverage(2)
    for loss in (1.0, 2.0, 6.0):
        average.add(loss)
    assert average.end_epoch() == pytest.approx(3.0)
    average.add(5.0)
    assert average.end_epoch() == 5.0
    assert average.average() == pytest.approx(5.5)      # the window runs on across epochs


def test_a_resumed_run_goes_on_with_the_same_averages():
    average = LossAverage(3)
    for loss in (1.0, 2.0, 3.0, 4.0):
        average.add(loss)
    resumed = LossAverage(3)
    resumed.load_state_dict(average.state_dict())
    for run in (average, resumed):
        run.add(8.0)
    assert resumed.average() == average.average() == pytest.approx(5.0)
    assert resumed.end_epoch() == average.end_epoch() == pytest.approx(3.6)


def test_each_kind_of_batch_has_its_own_average_which_a_resume_keeps():
    average = LossAverage(2)
    average.add(7.0)
    assert average.averages_by_kind() == {}
    for loss, kind in ((1.0, 'reference'), (10.0, 'no_reference'), (2.0, 'reference'), (4.0, 'reference')):
        average.add(loss, kind)
    expected = {'train/loss_avg_no_reference': 10.0, 'train/loss_avg_reference': 3.0}
    assert average.averages_by_kind() == expected and average.average() == 3.0
    resumed = LossAverage(2)
    resumed.load_state_dict(average.state_dict())
    assert resumed.averages_by_kind() == expected
    resumed.add(6.0, 'reference')
    assert resumed.averages_by_kind()['train/loss_avg_reference'] == 5.0
    old = {key: value for key, value in average.state_dict().items() if key != 'by_kind'}
    resumed.load_state_dict(old)        # a checkpoint from before
    assert resumed.averages_by_kind() == {}


def test_a_smaller_window_keeps_the_newest_losses():
    average = LossAverage(4)
    for loss in (1.0, 2.0, 3.0, 4.0):
        average.add(loss)
    resumed = LossAverage(2)
    resumed.load_state_dict(average.state_dict())
    assert resumed.average() == pytest.approx(3.5)
    resumed.add(10.0)
    assert resumed.average() == pytest.approx(7.0)


class _Engine:
    grid = types.SimpleNamespace(get_data_parallel_rank=lambda: 0, get_pipe_parallel_rank=lambda: 0)
    global_steps = 7

    def __init__(self):
        self.checkpoint_engine = TorchCheckpointEngine()

    def save_checkpoint(self, save_dir, tag=None, client_state=None, **kwargs):
        self.checkpoint_engine.makedirs(f'{save_dir}/{tag}', exist_ok=True)
        self.client_state = client_state


@pytest.mark.parametrize('kept', [True, False], ids=['loss_average', 'none'])
def test_the_checkpoint_carries_the_averages(tmp_path, monkeypatch, kept):
    monkeypatch.setattr(saver_util, 'is_main_process', lambda: True)
    config_file = tmp_path / 'train.toml'
    config_file.write_text('')
    average = LossAverage(2)
    for loss in (1.0, 3.0, 5.0):
        average.add(loss)
    engine = _Engine()
    saver = saver_util.Saver(types.SimpleNamespace(config=str(config_file)), {}, False, tmp_path / 'run', None,
                             types.SimpleNamespace(state_dict=lambda: {}), engine, torch.nn.Linear(1, 1),
                             loss_average=average if kept else None)
    saver.save_checkpoint(7, 56)
    assert engine.client_state['step'] == 7
    if not kept:
        assert 'loss_average' not in engine.client_state
        return
    resumed = LossAverage(2)
    resumed.load_state_dict(engine.client_state['loss_average'])
    assert resumed.average() == pytest.approx(4.0)
    assert resumed.end_epoch() == pytest.approx(3.0)


def test_step_timing_reports_the_whole_steps_speed():
    from utils.step_stats import step_timing
    assert step_timing(45.6, 64) == {'train/step_time': 45.6, 'train/samples_per_sec': pytest.approx(64 / 45.6)}
    assert step_timing(0, 64)['train/samples_per_sec'] > 0
    assert list(step_timing(10, 4, {'train_time': 7, 'batch_time': 3})) == [
        'train/step_time', 'train/batch_time', 'train/train_time', 'train/samples_per_sec']


def test_train_py_times_the_step_from_before_the_teacher_to_after_the_student():
    from pathlib import Path
    source = (Path(__file__).resolve().parent.parent / 'train.py').read_text().split("if __name__ == '__main__':", 1)[1]
    assert source.index('step_started = time.monotonic()') < source.index('teacher_pipeline.attach(')
    assert source.index('model_engine.train_batch(iterator)') < source.index('step_seconds = time.monotonic() - step_started')
    assert 'step_timing(step_seconds, global_batch_size, times)' in source
