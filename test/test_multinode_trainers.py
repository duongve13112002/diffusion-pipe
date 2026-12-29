"""What the trainers beside the plain one do together on several GPUs and machines: [rl]'s rewards, the refiner distillation and
Iris Turbo."""

import os
import random
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import toml
import torch

ROOT = Path(__file__).resolve().parents[1]

PROGRAM = """
import os, sys, time, types
from datetime import timedelta
sys.path.insert(0, 'test')
import conftest
import torch, torch.distributed as dist
rank = int(os.environ['RANK'])
dist.init_process_group('gloo', timeout=timedelta(seconds={timeout}))
{body}
"""


def on_two_ranks(body, timeout=60):
    with socket.socket() as s:
        s.bind(('localhost', 0))
        port = s.getsockname()[1]
    processes = [subprocess.Popen([sys.executable, '-c', PROGRAM.format(body=body, timeout=timeout)], cwd=ROOT, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  env={**os.environ, 'RANK': str(r), 'WORLD_SIZE': '2', 'LOCAL_RANK': str(r),
                                       'MASTER_ADDR': 'localhost', 'MASTER_PORT': str(port), 'OMP_NUM_THREADS': '1'})
                 for r in range(2)]
    return [p.communicate(timeout=400)[0] for p in processes]


def test_a_wait_may_be_longer_than_a_collectives():
    outputs = on_two_ranks("""
from utils.common import all_ok, wait_for_everyone
for turn in range(2):
    dist.barrier()
    if rank == turn:
        time.sleep(6)
    began = time.monotonic()
    wait_for_everyone()
    waited = time.monotonic() - began
    assert (waited > 4) == (rank != turn), waited
    all_ok(None)
print('RESULT fine')
""", timeout=3)
    assert all('RESULT fine' in out for out in outputs), outputs


RUN = """
from utils.rl.rewards.adversarial import Adversarial
from utils.rl.run import RLRun
group = dist.new_group([0, 1])
reward = Adversarial({**Adversarial.defaults, 'applies_to': 'all'}, 'adversarial')
grid = types.SimpleNamespace(get_data_parallel_group=lambda: group)
run = types.SimpleNamespace(_keep_vae=lambda v: None, engine=types.SimpleNamespace(grid=grid, device=torch.device('cpu')),
                            replica=rank, replicas=2, table={'seed': 5}, first=True, rewards=[reward], method='grpo',
                            _describe=lambda: None)
"""


def test_a_reward_that_does_not_load_on_one_machine_stops_both_with_the_reason():
    outputs = on_two_ranks(RUN + """
def load():
    if rank == 1:
        raise RuntimeError('the backbone is not in the cache of this node')
    reward.width = 8
reward._load_backbone = load
try:
    RLRun.start(run, None, '.')
except RuntimeError as error:
    print('RESULT', error)
""", timeout=15)
    assert all('RESULT rank 1: RuntimeError: the backbone is not in the cache of this node' in out for out in outputs), outputs


def test_the_head_starts_the_same_on_every_replica():
    outputs = on_two_ranks(RUN + """
reward._load_backbone = lambda: setattr(reward, 'width', 8)
RLRun.start(run, None, '.')
print('RESULT', [round(float(p.sum()), 6) for p in reward.head.parameters()])
""")
    first, second = (next(line for line in out.splitlines() if line.startswith('RESULT')) for out in outputs)
    assert first == second and '0.0,' not in first


def test_the_refiner_refuses_to_resume_from_different_steps_and_logs_the_mean():
    outputs = on_two_ranks("""
from tools import distill_refiner as refiner
found = refiner.mean_over_ranks({'loss': 1.0 + rank, **({'term b': 3.0} if rank else {})}, 2)
assert found == {'loss': 1.5, 'term b': 3.0}, found
refiner.refuse_different_steps('x', 4, 2)
try:
    refiner.refuse_different_steps('context_refiner_step9.safetensors', 9 * rank, 2)
except RuntimeError as error:
    print('RESULT', error)
""")
    for out in outputs:
        assert 'RESULT The ranks resume context_refiner_step9.safetensors from different steps (rank 0' in out, out
        assert 'no training state' in out and ': 9)' in out


def test_only_the_rank_that_wrote_them_goes_on_with_the_rollouts_numbers(tmp_path):
    from tools import distill_refiner as refiner
    weight = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.SGD([weight], lr=0.1)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    path = tmp_path / 'context_refiner.safetensors'
    torch.save({'step': 7, 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'world_size': 2,
                'rollout_generator': torch.Generator().manual_seed(1).get_state(),
                'rollout_rng': random.Random(1).getstate(), 'python_rng': random.getstate()}, refiner.training_state_path(path, None))
    draws = {}
    for own in (True, False):
        generator, rng = torch.Generator().manual_seed(2), random.Random(2)
        assert refiner.load_training_state(path, optimizer, scheduler, False, own_python_rng=own, rollout_generator=generator,
                                           rollout_rng=rng) == 7
        draws[own] = float(torch.rand(1, generator=generator)), rng.random()
    expected = {own: (float(torch.rand(1, generator=torch.Generator().manual_seed(seed))), random.Random(seed).random())
                for own, seed in ((True, 1), (False, 2))}
    assert draws == expected


@pytest.fixture
def distill():
    from tools import iris_turbo_distill
    return iris_turbo_distill


def test_a_volume_that_fails_leaves_the_checkpoints_of_full_turbo_alone(distill, tmp_path, monkeypatch):
    for step in (100, 200):
        torch.save({'distill_format_version': 1}, tmp_path / f'step_{step:08d}.pth')

    def fail(*args, **kwargs):
        raise OSError(5, 'Input/output error')

    with monkeypatch.context() as patch:
        patch.setattr(torch, 'load', fail)
        with pytest.raises(distill.PreflightError, match='the volume, not the file'):
            distill.newest_checkpoint(tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == ['step_00000100.pth', 'step_00000200.pth']
    assert distill.newest_checkpoint(tmp_path).name == 'step_00000200.pth'


def test_full_turbo_does_not_start_over_beside_unreadable_checkpoints(distill, tmp_path):
    assert distill.newest_checkpoint(tmp_path) is None
    (tmp_path / 'step_00000100.pth').write_bytes(b'cut')
    for _ in range(2):
        # The next start finds the file set aside already.
        with pytest.raises(distill.PreflightError, match='would lose the run'):
            distill.newest_checkpoint(tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == ['step_00000100.pth.torn']


def test_the_empty_prompt_is_kept_with_the_run_and_written_by_rank_0_alone(distill, tmp_path, monkeypatch):
    from iris3b.text.qwen3_vl import Qwen3VLTextEncoder
    monkeypatch.setattr(Qwen3VLTextEncoder, '_null_cache_path', lambda self: Path('output/pretrained_models/null_embed_x.pth'))
    distill.share_null_cache(tmp_path / 'cache')
    encoder, file = object.__new__(Qwen3VLTextEncoder), tmp_path / 'cache/null_embed_x.pth'
    monkeypatch.setenv('RANK', '3')
    assert encoder._null_cache_path() is None
    monkeypatch.setenv('RANK', '0')
    assert encoder._null_cache_path() == file
    file.parent.mkdir()
    file.write_bytes(b'')
    monkeypatch.setenv('RANK', '3')
    assert encoder._null_cache_path() == file


def refine(folder, *arguments, stop=False, **keys):
    """What each of four ranks on two machines says in a whole run of the refiner distillation, and how it ended."""
    (folder / 'captions.txt').write_text('\n'.join(f'a picture of {thing}' for thing in 'abcdefghijklmnopqrstuvwxyz'))
    student = {'llm_path': '', **keys.pop('student', {})}
    config = {'distill': {'captions': str(folder / 'captions.txt'), 'output_dir': str(folder / 'out'), 'steps': 4, 'batch_size': 2,
                          'gradient_accumulation_steps': 2, 'lr': 1e-2, 'warmup_steps': 1, 'max_text_length': 32, 'dtype': 'float32',
                          'precision': 'fp32', 'device': 'cpu', 'save_every': 2, 'log_every': 1, **keys},
              'teacher': {'llm_path': '', 'transformer_path': ''}, 'student': student,
              'probe': {'num_blocks': 2, 'num_queries': 8}, 'rollout': {'loss_weight': 0.5, 'steps': 2, 'loss_points': 1, 'resolution': 64}}
    (folder / 'config.toml').write_text(toml.dumps(config))
    with socket.socket() as s:
        s.bind(('localhost', 0))
        port = s.getsockname()[1]
    logs = [folder / f'rank{r}.log' for r in range(4)]
    processes = []
    for r, log in enumerate(logs):
        with open(log, 'w') as out:
            processes.append(subprocess.Popen(
                [sys.executable, str(ROOT / 'test/train_tiny_refiner.py'), str(folder / 'config.toml'), *arguments], cwd=ROOT,
                stdout=out, stderr=subprocess.STDOUT,
                env={**os.environ, 'RANK': str(r), 'WORLD_SIZE': '4', 'LOCAL_RANK': str(r % 2), 'TINY_NODE': f'node{r // 2}',
                     'MASTER_ADDR': 'localhost', 'MASTER_PORT': str(port), 'OMP_NUM_THREADS': '1'}))
    try:
        if stop:
            end = time.monotonic() + 100
            while 'probe=' not in logs[0].read_text():
                assert time.monotonic() < end and all(p.poll() is None for p in processes), logs[0].read_text()[-3000:]
                time.sleep(0.1)
            processes[3].send_signal(signal.SIGTERM)
        codes = [p.wait(120) for p in processes]
    finally:
        for p in processes:
            p.kill()
    return codes, [log.read_text() for log in logs]


def said(texts, word):
    return [re.search(rf'^{word} (.*)$', text, re.M).group(1).split() for text in texts]


@pytest.mark.parametrize('strategy', ['ddp', 'zero2'])
def test_the_refiner_trains_and_resumes_on_two_machines(tmp_path, strategy):
    if strategy == 'zero2':
        pytest.importorskip('deepspeed')
    codes, texts = refine(tmp_path, distributed_strategy=strategy, steps=2)
    assert codes == [0] * 4, texts[0][-3000:]
    assert len({weights for weights, in said(texts, 'WEIGHTS')}) == 1
    first = said(texts, 'NOISE')
    # Every rank walks trajectories of its own, before and after a resume.
    assert len({noise for noises in first for noise in noises}) == 4 * 2 * 2
    codes, texts = refine(tmp_path, distributed_strategy=strategy, student={'resume_from': 'latest'})
    assert codes == [0] * 4, texts[0][-3000:]
    assert 'at step 2' in texts[0] and len({weights for weights, in said(texts, 'WEIGHTS')}) == 1
    assert len({noise for noises in first + said(texts, 'NOISE') for noise in noises}) == 4 * 4 * 2


def test_the_refiner_stops_when_one_machine_lacks_the_training_state(tmp_path):
    codes, texts = refine(tmp_path, steps=2)
    assert codes == [0] * 4, texts[0][-3000:]
    codes, texts = refine(tmp_path, 'context_refiner', student={'resume_from': 'latest'})
    assert all(codes)
    assert all('from different steps (rank 0 on node0: 2, rank 1 on node0: 2, rank 2 on node1: no training state' in text for text in texts)


def test_sigterm_to_one_rank_of_the_refiner_saves_on_all(tmp_path):
    codes, texts = refine(tmp_path, steps=4000, save_every=4000, stop=True)
    assert codes == [143] * 4, [text[-2000:] for text in texts]
    step = int(re.search(r'SIGTERM: step (\d+) is saved', texts[0]).group(1))
    codes, texts = refine(tmp_path, steps=step + 1, student={'resume_from': 'latest'})
    assert codes == [0] * 4 and f'at step {step}' in texts[0], texts[0][-3000:]
