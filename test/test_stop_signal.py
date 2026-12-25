"""SIGTERM: one process is told, every rank saves and quits, once, with the exit code of a process ended by it."""

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
import types
from pathlib import Path

import pytest
import torch.multiprocessing as mp

from utils import saver as saver_util
from utils import stop_signal

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def installed():
    stop_signal.install()
    yield
    stop_signal.uninstall()
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL


def test_nothing_is_asked_of_a_process_that_did_not_install_it():
    assert stop_signal.requested() is False


def test_the_signal_is_seen_after_the_step(installed, capfd):
    assert stop_signal.requested() is False
    os.kill(os.getpid(), signal.SIGTERM)
    os.kill(os.getpid(), signal.SIGTERM)
    assert stop_signal.requested() is True
    assert capfd.readouterr().err.count('SIGTERM: rank 0 finishes this step') == 1
    stop_signal.install()
    assert stop_signal.requested() is False


def test_a_forked_process_still_ends_at_once(installed):
    ready, started = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.write(started, b'.')     # Python drops a signal that comes before the child has run anything
        time.sleep(30)
        os._exit(1)
    os.read(ready, 1)
    os.kill(pid, signal.SIGTERM)
    _, status = os.waitpid(pid, 0)
    assert os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGTERM


def make_saver(calls, **config):
    s = saver_util.Saver.__new__(saver_util.Saver)
    s.config, s.save_root, s.checkpointed_step = config, Path('/nowhere'), None
    s.train_dataloader = types.SimpleNamespace(epoch=1)
    s.before_quit = [lambda: calls.append('flushed')]

    def save_checkpoint(step, examples):
        calls.append(f'checkpoint {step}')
        s.checkpointed_step = step
    s.save_checkpoint = save_checkpoint
    s.save_model = lambda name: calls.append(name)
    return s


def _rank(rank, init_file, out_dir):
    import deepspeed
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{init_file}',
                               rank=rank, world_size=2, verbose=False)
    calls = []
    s = make_saver(calls)
    stop_signal.install()
    s.process_step(4, 0)
    if rank == 1:
        os.kill(os.getpid(), signal.SIGTERM)    # only the second node is taken back
    code = None
    try:
        s.process_step(5, 0)
    except SystemExit as stop:
        code = stop.code
    with open(f'{out_dir}/{rank}.json', 'w') as f:
        json.dump([calls, code], f)


def test_every_rank_saves_when_any_of_them_is_told(tmp_path):
    mp.spawn(_rank, args=(str(tmp_path / 'init'), str(tmp_path)), nprocs=2)
    for rank in range(2):
        assert json.loads((tmp_path / f'{rank}.json').read_text()) == [['checkpoint 5', 'flushed'], 143]


def test_a_checkpoint_just_written_is_not_written_again(installed, monkeypatch):
    alone(monkeypatch)
    calls = []
    s = make_saver(calls)
    s.save_checkpoint(7, 0)
    os.kill(os.getpid(), signal.SIGTERM)
    with pytest.raises(SystemExit) as stop:
        s.process_step(7, 0)
    assert stop.value.code == 143 and calls == ['checkpoint 7', 'flushed']


def alone(monkeypatch, signal_file=(False, None)):
    monkeypatch.setattr(saver_util, 'manual_save_signal', lambda root: signal_file)
    monkeypatch.setattr(saver_util, 'is_main_process', lambda: True)
    monkeypatch.setattr(saver_util, 'prune_all_checkpoint_kinds', lambda *args: None)
    monkeypatch.setattr(saver_util.torch.distributed, 'barrier', lambda: None)


def test_the_checkpoint_goes_before_a_model_that_is_due(installed, monkeypatch):
    alone(monkeypatch)
    calls = []
    s = make_saver(calls)
    s.config['save_every_n_steps'] = 7
    s.process_step(7, 0)
    os.kill(os.getpid(), signal.SIGTERM)
    with pytest.raises(SystemExit):
        s.process_step(14, 0)
    assert calls == ['step7', 'checkpoint 14', 'step14', 'flushed']


def test_at_the_end_of_an_epoch_the_checkpoint_goes_first_and_once(installed, monkeypatch):
    alone(monkeypatch)
    calls = []
    s = make_saver(calls, epochs=3, save_every_n_epochs=1, checkpoint_every_n_epochs=1)
    s.train_dataloader = types.SimpleNamespace(epoch=2)
    assert s.process_epoch(1, 10, 0) == (2, True, True) and calls == ['epoch1', 'checkpoint 10']
    calls.clear()
    os.kill(os.getpid(), signal.SIGTERM)
    s.train_dataloader.epoch = 3
    assert s.process_epoch(2, 20, 0) == (3, True, True) and calls == ['checkpoint 20', 'epoch2']
    with pytest.raises(SystemExit):
        s.process_step(20, 0)
    assert calls == ['checkpoint 20', 'epoch2', 'flushed']
    calls.clear()
    # The end of the last epoch is the end of the run: its model goes first, train.py does the rest.
    s.train_dataloader.epoch = 4
    assert s.process_epoch(3, 30, 0) == (None, True, True) and calls == ['epoch3', 'checkpoint 30']


def test_a_step_that_ends_several_epochs_does_what_is_due_after_any_of_them(monkeypatch):
    alone(monkeypatch)
    calls = []
    s = make_saver(calls, epochs=10, save_every_n_epochs=2, checkpoint_every_n_epochs=5)
    s.train_dataloader.epoch = 4
    assert s.process_epoch(1, 10, 0) == (4, False, True) and calls == ['epoch2']
    calls.clear()
    s.train_dataloader.epoch = 8
    assert s.process_epoch(4, 20, 0) == (8, True, True) and calls == ['epoch6', 'checkpoint 20']
    calls.clear()
    s.train_dataloader.epoch = 9
    del s.config['save_every_n_epochs']
    assert s.process_epoch(8, 30, 0) == (9, False, False) and not calls
    s.train_dataloader.epoch = 12
    assert s.process_epoch(9, 40, 0) == (None, True, False) and calls == ['checkpoint 40']


def test_a_resumed_run_stopped_before_its_first_step_does_not_write_its_checkpoint_again(installed, monkeypatch):
    alone(monkeypatch)
    calls = []
    s = make_saver(calls)
    s.checkpointed_step = 7
    os.kill(os.getpid(), signal.SIGTERM)
    with pytest.raises(SystemExit) as stopped:
        s.quit_if_terminated(7, 0)
    assert stopped.value.code == stop_signal.EXIT_CODE and calls == ['flushed']


@pytest.mark.parametrize('asked', ['SIGTERM', 'save_quit', 'the clock'])
def test_the_last_step_of_max_steps_is_left_to_the_end_of_the_run(asked, installed, monkeypatch):
    """A checkpoint without the final model would be resumed as a finished run, and the model never saved."""
    alone(monkeypatch, (asked == 'save_quit', 0 if asked == 'save_quit' else None))
    if asked == 'the clock':
        monkeypatch.setattr(saver_util, 'need_to_checkpoint', lambda *args: True)
    calls = []
    s = make_saver(calls, max_steps=10, save_every_n_steps=5)
    if asked == 'SIGTERM':
        os.kill(os.getpid(), signal.SIGTERM)
    assert s.process_step(10, 0) == (False, True) and calls == ['step10']
    del s.config['save_every_n_steps']
    assert s.process_step(10, 0) == (False, False)


def test_whether_the_final_model_is_there(tmp_path, monkeypatch):
    alone(monkeypatch)
    s = make_saver([])
    s.save_root, s.ema = tmp_path, None
    assert s.is_missing('step3')
    (tmp_path / 'step3').mkdir()
    assert not s.is_missing('step3')
    s.ema = object()
    assert s.is_missing('step3')
    (tmp_path / 'step3/ema').mkdir()
    assert not s.is_missing('step3')


def test_a_signal_during_previews_saves_the_step_they_belong_to(installed, monkeypatch, capsys):
    alone(monkeypatch)
    calls = []
    s = make_saver(calls)
    s.quit_if_terminated(7, 0)
    assert calls == []
    os.kill(os.getpid(), signal.SIGTERM)
    with pytest.raises(SystemExit) as stop:
        s.quit_if_terminated(7, 0)
    assert stop.value.code == 143 and calls == ['checkpoint 7', 'flushed']
    # process_step had written it.
    with pytest.raises(SystemExit):
        s.quit_if_terminated(7, 0)
    assert calls == ['checkpoint 7', 'flushed', 'flushed']
    capsys.readouterr()
    # The previews before the first step.
    with pytest.raises(SystemExit) as stop:
        s.quit_if_terminated(0, 0)
    assert stop.value.code == 143 and calls[-2:] == ['flushed', 'flushed'] and 'nothing to save' in capsys.readouterr().out


@pytest.mark.parametrize('code', [0, 143])
def test_the_signal_files_quit_with_their_code(monkeypatch, code):
    alone(monkeypatch, (True, code))
    calls = []
    with pytest.raises(SystemExit) as stop:
        make_saver(calls).process_step(3, 0)
    assert stop.value.code == code and calls == ['checkpoint 3', 'flushed']


def test_a_dataloader_worker_that_is_told_first_still_delivers():
    """In a process of its own: a worker that died would break this one's DataLoader."""
    code = textwrap.dedent('''
        import os, signal, sys, time
        import torch
        from utils import stop_signal

        class Data(torch.utils.data.Dataset):
            def __len__(self):
                return 8
            def __getitem__(self, i):
                time.sleep(0.3)
                return i

        stop_signal.WORKER_GRACE_SECONDS = 4
        loader = iter(torch.utils.data.DataLoader(Data(), batch_size=None, num_workers=1, prefetch_factor=2,
                                                  worker_init_fn=stop_signal.let_worker_finish))
        next(loader)
        [worker] = loader._workers
        worker.terminate()
        print([int(next(loader)) for _ in range(6)])
        worker.join(20)
        print('left with', worker.exitcode)

        stop_signal.WORKER_GRACE_SECONDS = 60
        loader = iter(torch.utils.data.DataLoader(Data(), batch_size=None, num_workers=1, persistent_workers=True,
                                                  worker_init_fn=stop_signal.let_worker_finish))
        next(loader)
        loader._workers[0].terminate()
        sys.exit('leaving with the loader alive')
    ''')
    started = time.time()
    result = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True, timeout=120)
    # The worker's 60 seconds do not hold up the exit.
    assert time.time() - started < 50 and 'leaving with the loader alive' in result.stderr
    assert '[1, 2, 3, 4, 5, 6]' in result.stdout and 'left with 0' in result.stdout, result.stdout + result.stderr


def test_a_run_that_ends_by_itself_does_not_wait_for_its_workers():
    """At max_steps the loader is still there, and multiprocessing's SIGTERM at the exit is the first its worker gets."""
    code = textwrap.dedent('''
        import torch
        from utils import stop_signal

        class Data(torch.utils.data.Dataset):
            def __len__(self):
                return 8
            def __getitem__(self, i):
                return i

        loader = iter(torch.utils.data.DataLoader(Data(), batch_size=None, num_workers=2, persistent_workers=True,
                                                  worker_init_fn=stop_signal.let_worker_finish))
        next(loader)
        print('done')
    ''')
    result = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True, timeout=45)
    assert result.returncode == 0 and result.stdout == 'done\n', result.stderr


def test_the_turbo_lora_loop_saves_and_leaves(installed, monkeypatch):
    from tools import iris_turbo_lora as lora
    trainer = lora.TurboLoRATrainer.__new__(lora.TurboLoRATrainer) if hasattr(lora, 'TurboLoRATrainer') else None
    if trainer is None:
        [cls] = [c for c in vars(lora).values() if isinstance(c, type) and hasattr(c, 'cycle') and hasattr(c, 'train')]
        trainer = cls.__new__(cls)
    saved = []
    trainer.cfg = types.SimpleNamespace(max_steps=10, log_every=100, save_every=100, sample_every=0, log_step_timing=0,
                                        activation_checkpointing='none')
    trainer.world, trainer.rank, trainer.device, trainer.step = 1, 0, 'cpu', 0
    trainer.prompts = types.SimpleNamespace(cursor=0)

    def cycle():
        trainer.step += 1
        if trainer.step == 3:
            os.kill(os.getpid(), signal.SIGTERM)
        return {'loss': 0.0}
    trainer.cycle = cycle
    trainer.save = lambda: saved.append(trainer.step)
    with pytest.raises(SystemExit) as stop:
        trainer.train()
    assert stop.value.code == 143 and saved == [3]


def test_the_shared_memory_helper_outlives_the_signal_the_launcher_sends_it():
    code = textwrap.dedent('''
        import os, signal, sys, time
        import torch, torch.multiprocessing
        torch.multiprocessing.set_sharing_strategy('file_system')
        from utils import stop_signal

        def helpers():
            found = []
            for pid in filter(str.isdigit, os.listdir('/proc')):
                try:
                    with open(f'/proc/{pid}/environ', 'rb') as f:
                        mine = f'STOP_SIGNAL_TEST={os.environ["STOP_SIGNAL_TEST"]}'.encode() in f.read().split(bytes(1))
                    with open(f'/proc/{pid}/comm') as f:
                        if mine and f.read().startswith('torch_shm'):
                            found.append(int(pid))
                except OSError:
                    pass
            return found

        stop_signal.install()
        started = helpers()
        for pid in started:
            os.kill(pid, signal.SIGTERM)
        time.sleep(0.5)
        print('helpers', len(started), helpers() == started, flush=True)
        shared = torch.zeros(4).share_memory_()
        del shared
        print('still here', signal.getsignal(signal.SIGTERM) is stop_signal._on_sigterm)
    ''')
    result = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True, timeout=120,
                            env={**os.environ, 'STOP_SIGNAL_TEST': str(os.getpid())})
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[-1] == 'still here True'
    assert lines[-2].startswith('helpers ') and lines[-2].endswith(' True') and lines[-2] != 'helpers 0 True'
