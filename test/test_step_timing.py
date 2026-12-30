"""utils/step_timing.py: the time of a step per phase, on the real engines. The clock is one the test moves by hand, so a phase
has exactly the milliseconds its code was given."""

import json
import os
import threading
import types

import pytest
import torch
import torch.multiprocessing as mp

from utils import step_timing
from utils.step_timing import host_wait, phase, suspended

WIDTH = 8


class Clock:
    """In place of the module `time`."""

    def __init__(self):
        self.seconds = 0.0

    def perf_counter(self):
        return self.seconds

    def spend(self, ms):
        self.seconds += ms / 1e3


CLOCK = Clock()


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    CLOCK.seconds = 0.0
    monkeypatch.setattr(step_timing, 'time', CLOCK)
    monkeypatch.setattr(step_timing, 'is_main_process', lambda: True)
    yield
    step_timing.start(0)


def begin(every=1, engine=None):
    step_timing.start(every, (), getattr(engine, 'stage_id', 0), getattr(engine, 'num_stages', 1))
    for _ in range(step_timing.WARMUP_STEPS):
        step_timing.step_done()


def report(step=1):
    step_timing.step_done()
    return {name.removeprefix('time/'): round(ms, 3) for name, ms in step_timing.report(step).items()}


class TextInLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(WIDTH, WIDTH)

    def forward(self, inputs):
        x, marker = inputs
        with phase('text_encoder'):
            CLOCK.spend(5)
        return self.linear(x), marker


class Slow(torch.nn.Linear):
    def forward(self, inputs):
        CLOCK.spend(7)
        x, marker = inputs
        return super().forward(x), marker


class Optimizer(torch.optim.AdamW):
    def step(self, *args, **kwargs):
        CLOCK.spend(11)
        return super().step(*args, **kwargs)


def loss_fn(output, target):
    CLOCK.spend(1)
    return torch.nn.functional.mse_loss(output[0].float(), target)


CASES = {'stages': dict(stages=2), 'zero2': dict(stages=1, zero=2), 'zero3': dict(stages=1, zero=3),
         'one stage': dict(stages=1), 'checkpointing': dict(stages=1, checkpoint=True),
         'reentrant checkpointing': dict(stages=1, checkpoint=True, reentrant=True), 'unsloth': dict(stages=1, checkpoint='unsloth')}


def checkpoint_func(case):
    from functools import partial
    if case.get('checkpoint') == 'unsloth':
        from utils.unsloth_utils import unsloth_checkpoint
        # It moves its input to 'cuda' for the second forward.
        to = torch.Tensor.to
        torch.Tensor.to = lambda x, device=None, *args, **kwargs: to(x, 'cpu' if device == 'cuda' else device, *args, **kwargs)
        return unsloth_checkpoint
    return partial(torch.utils.checkpoint.checkpoint, use_reentrant=case.get('reentrant', False))


def train(case, every=1, rounds=2):
    """({phase: ms}, weights) of a step at 2 micro batches, after an eval and a teacher's run."""
    import deepspeed
    from utils.patches import apply_patches
    from utils.pipeline import ManualPipelineModule
    from utils.zero_engine import DEFAULTS, create_engine
    apply_patches()
    torch.manual_seed(0)
    checkpoint = {} if not case.get('checkpoint') else {
        'activation_checkpoint_interval': 1, 'checkpointable_layers': ['TextInLayer', 'Slow'],
        'activation_checkpoint_func': checkpoint_func(case)}
    pipe = ManualPipelineModule(layers=[TextInLayer(), Slow(WIDTH, WIDTH), Slow(WIDTH, WIDTH), Slow(WIDTH, WIDTH)],
                                num_stages=case['stages'], loss_fn=loss_fn, partition_method='uniform', dynamic_shape=True,
                                **checkpoint)
    for name, p in pipe.named_parameters():
        p.original_name = name
    params = list(pipe.parameters())
    config = {'train_micro_batch_size_per_gpu': 2, 'gradient_accumulation_steps': 2, 'steps_per_print': 10**9,
              'zero_allow_untested_optimizer': True}
    if case.get('zero'):
        stage = case['zero']
        config['zero_optimization'] = {'stage': stage}
        engine = create_engine(None, pipe, config, lambda ps: Optimizer(list(ps), lr=0.01), params, {**DEFAULTS, 'stage': stage})
    else:
        engine, *_ = deepspeed.initialize(model=pipe, model_parameters=params, optimizer=Optimizer(params, lr=0.01), config=config)
        engine._support_torch_style_backward = True

    def batches():
        g = torch.Generator().manual_seed(1)
        items = [((torch.randn(2, WIDTH, generator=g).requires_grad_(True), torch.zeros(1, dtype=torch.long)), torch.randn(2, WIDTH, generator=g)) for _ in range(2)]
        return iter(items) if engine.is_first_stage() or engine.is_last_stage() else None

    begin(every, engine)
    for number in range(rounds):
        with suspended():
            engine.eval_batch(batches())
        engine.reset_activation_shape()
        engine.total_loss = None
        with phase('teacher'):
            engine.eval_batch(batches(), compute_loss=False, reduce_output=None, bcast_loss=False)
        engine.reset_activation_shape()
        engine.total_loss = None
        with phase('data'):
            CLOCK.spend(3)
        engine.train_batch(batches()).item()
        CLOCK.spend(2)
        found = report(number + 1)
    return found, [p.detach().float().tolist() for p in pipe.parameters()]


def worker(rank, world, names, init_file, folder):
    os.environ['LOCAL_RANK'] = str(rank)
    import deepspeed
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{init_file}', rank=rank, world_size=world,
                               verbose=False)
    step_timing.time = CLOCK
    # Rank 0 alone gives a report; here each rank gives its own.
    step_timing.is_main_process = lambda: True
    results = {}
    for name in names:
        results[name], weights = train(CASES[name])
        if name == 'one stage':
            results['weights'], results['weights without'] = weights, train(CASES[name], every=0)[1]
    with open(f'{folder}/{world}-{rank}.json', 'w') as f:
        json.dump(results, f)


@pytest.fixture(scope='module')
def engines(tmp_path_factory):
    folder = tmp_path_factory.mktemp('engines')
    alone = [name for name, case in CASES.items() if case['stages'] == 1 and not case.get('zero')]
    mp.spawn(worker, args=(1, alone, str(folder / 'one'), str(folder)), nprocs=1)
    mp.spawn(worker, args=(2, ['zero2', 'zero3', 'stages'], str(folder / 'two'), str(folder)), nprocs=2)
    return {name: json.loads((folder / f'{name}.json').read_text()) for name in ('1-0', '2-0', '2-1')}


# Two micro batches: 2 x 5 for the text encoder, once in the teacher and once in the student, 2 x (3 x 7 + 1) for the layers and the loss.
STEP = {'data': 3, 'text_encoder': 20, 'forward': 44, 'optimizer': 11, 'rest': 2, 'host_wait': 0}


@pytest.mark.parametrize('ranks, name', [(['1-0'], 'one stage'), (['2-0', '2-1'], 'zero2'), (['2-0', '2-1'], 'zero3')])
def test_each_phase_has_its_own_time_and_they_add_up(engines, ranks, name):
    """The teacher's forwards are `teacher`, without the captions it encodes, and an eval is in none of them."""
    for rank in ranks:
        waited = {} if rank == '1-0' else {'data_slowest_gpu': STEP['data']}
        assert engines[rank][name] == STEP | {'teacher': 42} | waited


@pytest.mark.parametrize('name', ['checkpointing', 'reentrant checkpointing', 'unsloth'])
def test_the_recomputed_forward_is_part_of_the_backward(engines, name):
    found = engines['1-0'][name]
    assert found.pop('teacher') == 42
    # The text encoder runs again, and is seen to; the last layer is recomputed as well as the two before it.
    assert found == STEP | {'text_encoder': 30, 'backward': 42}


def test_each_pipeline_stage_has_the_phases_it_runs(engines):
    first, last = engines['2-0']['stages'], engines['2-1']['stages']
    assert (first['text_encoder'], first['forward'], first['optimizer']) == (20, 14, 11)
    assert (last['text_encoder'], last['forward'], last['optimizer']) == (0, 30, 11)
    assert first['forward_all_stages'] == last['forward_all_stages'] == 44
    assert first['teacher'] + last['teacher'] == first['teacher_all_stages'] == 42
    # Each stage steps its own weights, at the same time.
    assert 'optimizer_all_stages' not in first


def test_recording_changes_no_weight(engines):
    assert engines['1-0']['weights'] == engines['1-0']['weights without']


def several_ranks(monkeypatch, *others):
    """A report of this rank 0 and of others: (ms per phase, stage, host, what its dataloader read)."""
    names = (*step_timing.PHASES, 'host_wait')
    monkeypatch.setattr(step_timing, '_of_every_rank', lambda mine: [
        mine, *(([ms.get(name, 0) for name in names], *rest) for ms, *rest in others)])
    monkeypatch.setattr(step_timing.socket, 'gethostname', lambda: 'node1')


NOTHING_READ = [0, 0.0, 0, 1]


def test_the_slowest_gpu_of_a_stage_stands_behind_the_phase_that_makes_it_slow(monkeypatch, capsys):
    """Two stages of two GPUs: this one is on the first stage, and its partner there loads its batches more slowly."""
    later = ({'forward': 30, 'other_gpus': 80, 'reduce': 60}, 1, 'node1', NOTHING_READ)
    several_ranks(monkeypatch, later, ({'data': 90, 'forward': 10, 'reduce': 1, 'other_gpus': 5}, 0, 'node2', [4, 0.36, 8e6, 1]), later)
    begin(1, types.SimpleNamespace(stage_id=0, num_stages=2))
    for name, ms in {'data': 3, 'forward': 11, 'reduce': 40, 'other_gpus': 20}.items():
        with phase(name):
            CLOCK.spend(ms)
    capsys.readouterr()
    found = report()
    assert found['forward_all_stages'] == 11 + 30
    assert found['data'] == 3 and found['data_slowest_gpu'] == 90 and found['read_one_batch'] == 90
    line, reading = capsys.readouterr().out.splitlines()
    assert 'data 3.0 (slowest GPU 90: rank 2 on node2, stage 1 of 2)' in line and 'forward 11 (all 2 stages 41)' in line
    assert line.count('slowest GPU') == 1
    assert 'Rank 2 on node2, stage 1 of 2 reads one batch in 0.1 s (2 MB, 22 MB/s), 1 at a time (dataloader_workers)' in reading


def test_the_reader_named_is_the_one_whose_workers_keep_up_the_least(monkeypatch, capsys):
    several_ranks(monkeypatch, ({'data': 5}, 0, 'node1', [2, 6.0, 0, 1]), ({}, 0, 'node1', NOTHING_READ))
    begin()
    step_timing.batch_read(8.0, 1e9, 4)
    with suspended():
        step_timing.batch_read(1000.0, 0, 4)
    with phase('forward'):
        CLOCK.spend(100)
    assert report()['read_one_batch'] == 3000
    # Four batches of 8 s at once are faster than one of 3 s. No byte of it came from a cache.
    assert '  The GPUs wait for data. Rank 1 reads one batch in 3.0 s, 1 at a time' in capsys.readouterr().out
    # The next report counts from here.
    with phase('forward'):
        CLOCK.spend(101)
    report(2)
    assert 'wait for data' not in capsys.readouterr().out


def test_a_checkpoint_is_no_part_of_the_step():
    from utils.saver import Saver
    begin()

    def is_decoupled():
        CLOCK.spend(500)
        return True
    saver = types.SimpleNamespace(model_engine=types.SimpleNamespace(checkpoint_engine=types.SimpleNamespace(is_decoupled=is_decoupled)))
    with pytest.raises(ValueError, match='decoupled'):
        Saver.save_checkpoint(saver, 1, 0)
    assert report() == {'host_wait': 0}


def test_a_rollout_shows_the_batches_it_loads_and_holds_the_engine():
    begin()
    with phase('make'):
        CLOCK.spend(1)
        with phase('data'):
            CLOCK.spend(2)
        with phase('text_encoder'):
            CLOCK.spend(4)
        with phase('backward'), phase('inputs'):
            CLOCK.spend(8)
    with phase('teacher'), phase('text_encoder'):
        CLOCK.spend(16)
    with phase('backward'):
        CLOCK.spend(32)
    assert report() == {'make': 9, 'data': 2, 'text_encoder': 20, 'backward': 32, 'host_wait': 0}


def test_the_wait_for_another_gpu_is_no_work_whatever_it_is_part_of(monkeypatch):
    from utils import patches
    from utils.common import all_ok
    from utils.text_encoding import TextEncodingOnTheFly
    from utils.vae_on_the_fly import VaeOnTheFly

    def wait(*args, **kwargs):
        CLOCK.spend(5)
    for name in ('recv_object_list', 'send_object_list', 'all_gather_object'):
        monkeypatch.setattr(torch.distributed, name, wait)
    monkeypatch.setattr(torch.distributed, 'get_world_size', lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: True)
    monkeypatch.setattr(step_timing, '_of_every_rank', lambda mine: [mine])
    monkeypatch.setattr(patches, 'dist', types.SimpleNamespace(
        get_world_size=lambda group: 1, all_reduce=wait, ReduceOp=torch.distributed.ReduceOp))
    monkeypatch.setattr(patches.groups, '_get_data_parallel_group', lambda: None)
    weight = torch.nn.Parameter(torch.ones(2))
    weight.grad = torch.ones(2)
    weight.ds_pipe_replicated = False
    from utils import pipeline_optim
    monkeypatch.setattr(pipeline_optim, 'dist', types.SimpleNamespace(all_reduce=wait, ReduceOp=torch.distributed.ReduceOp))
    works = [('vae', lambda: VaeOnTheFly._receive(relay('vae'))), ('vae', lambda: VaeOnTheFly._send(relay('vae'), None)),
             ('text_encoder', lambda: TextEncodingOnTheFly._receive(relay('text'))),
             ('teacher', lambda: all_ok(None)), ('make', lambda: all_ok(None)),
             ('optimizer', lambda: pipeline_optim._all_reduce_prodigy_sums(torch.zeros(2), None)),
             ('optimizer', lambda: patches.grad_norm([weight], mpu=types.SimpleNamespace(
                 get_model_parallel_group=lambda: None, get_model_parallel_rank=lambda: 0)))]
    for i, (name, work) in enumerate(works):
        begin()
        with phase(name):
            CLOCK.spend(1)
            work()
        assert report() == {name: 1, 'other_gpus': 10 if i == len(works) - 1 else 5, 'host_wait': 0}


def relay(kind):
    return types.SimpleNamespace(relay=(kind, 1), _object_device=lambda: None)


def test_an_error_leaves_no_phase_open():
    begin()
    with pytest.raises(ZeroDivisionError):
        with phase('make'), phase('data'):
            1 / 0
    CLOCK.spend(3)
    assert report() == {'rest': 3, 'host_wait': 0}


def test_an_eval_records_nothing_however_long_it_is():
    begin()
    timeline = step_timing._timeline
    counts = []
    for batches in (1, 100):
        with phase('forward'):
            with suspended(), suspended():
                for _ in range(batches):
                    with phase('forward'), phase('text_encoder'):
                        CLOCK.spend(10)
            CLOCK.spend(1)
        counts.append(len(timeline.marks) + len(timeline.free))
        assert report() == {'forward': 1, 'host_wait': 0}
    assert counts[1] == counts[0]


class GpuEvent:
    """An event of a GPU that is behind the CPU: done once the test says so."""
    done = 0.0

    def record(self, stream):
        self.time = CLOCK.seconds

    def query(self):
        return self.time <= GpuEvent.done

    def elapsed_time(self, end):
        assert self.query() and end.query(), 'read before the GPU got there'
        return (end.time - self.time) * 1e3


def test_events_the_gpu_has_not_reached_wait_for_the_next_read(monkeypatch):
    monkeypatch.setattr(step_timing, 'HostEvent', GpuEvent)
    begin(every=2)
    with phase('forward'):
        CLOCK.spend(10)
    GpuEvent.done = CLOCK.seconds
    with phase('ema'):
        CLOCK.spend(20)
    assert report(1) == {}
    GpuEvent.done = CLOCK.seconds
    assert report(2) == {'forward': 5, 'ema': 10, 'host_wait': 0}


def test_what_the_cpu_waits_for_is_counted_wherever_it_waits():
    from utils.step_guard import NonFiniteGuard
    begin()

    class Norm(torch.Tensor):
        def __bool__(self):
            CLOCK.spend(50)
            return True
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch, 'isfinite', lambda norm: types.SimpleNamespace(all=lambda: torch.ones(()).as_subclass(Norm)))
        assert NonFiniteGuard.is_finite(None)
    with host_wait():
        CLOCK.spend(2)
    with suspended(), host_wait():  # a read in a save is no part of the step
        CLOCK.spend(7)
    assert report()['host_wait'] == 52


def test_the_note_on_the_second_forward_is_for_runs_that_have_one():
    def notes(**config):
        return [note for note in step_timing.reading_notes(config) if 'second forward' in note]
    assert notes(activation_checkpointing=True) and notes(activation_checkpointing=True, activation_checkpointing_fraction=0.5)
    assert notes(activation_checkpointing=True, activation_checkpointing_fraction=0) == notes() == []


def test_the_reports_come_soon_and_then_every_so_many_steps(capsys):
    step_timing.start(20, ['a note'])
    reported = {}
    for step in range(5, 45):
        with phase('forward'):
            CLOCK.spend(1000 if step < 7 else 1)
        step_timing.step_done()
        if found := step_timing.report(step):
            reported[step] = found['time/forward']
    # The first two steps, slow for reasons of their own, are in no report.
    assert reported == {14: pytest.approx(1), 20: pytest.approx(1), 40: pytest.approx(1)}
    out = capsys.readouterr().out
    assert out.count('a note') == 1 and 'step 20 time, ms per step over the last 6: forward 1.0  | sum 1.0' in out


def test_a_thread_beside_the_step_records_nothing():
    begin()

    def load():
        with phase('data'):
            CLOCK.spend(5)
    with phase('forward'):
        thread = threading.Thread(target=load)
        thread.start()
        thread.join()
    assert report() == {'forward': 5, 'host_wait': 0}


def test_the_thread_a_backward_runs_in_records():
    """On a GPU the recomputed layers run in a thread of autograd's."""
    def recompute(grad):
        with phase('text_encoder'):
            CLOCK.spend(5)
    x = torch.ones(1, requires_grad=True)
    x.register_hook(recompute)
    begin()
    with phase('backward'):
        thread = threading.Thread(target=(x * 2).sum().backward)
        thread.start()
        thread.join()
    assert report() == {'text_encoder': 5, 'host_wait': 0}


def test_a_compiled_layer_stays_one_graph():
    begin()
    marks = len(step_timing._timeline.marks)

    def layer(x):
        with phase('text_encoder'):
            y = x * 2
        return y + 1
    compiled = torch.compile(layer, backend='eager', fullgraph=True)
    assert torch.equal(compiled(torch.ones(2)), torch.full((2,), 3.0))
    assert len(step_timing._timeline.marks) == marks
    layer(torch.ones(2))
    assert len(step_timing._timeline.marks) == marks + 2


def test_off_records_nothing():
    step_timing.start(0)
    with phase('forward'), host_wait(), suspended():
        pass
    step_timing.step_done()
    assert step_timing.report(100) == {} and step_timing._timeline is None


@pytest.mark.parametrize('value', [True, -1, 1.5, '10'])
def test_a_wrong_setting_names_the_key(value):
    with pytest.raises(ValueError, match='log_step_timing must be a whole number'):
        step_timing.check_setting({'log_step_timing': value})
    config = {}
    step_timing.check_setting(config)
    assert config == {'log_step_timing': 100}


def test_the_loader_gives_each_of_its_parts_a_phase():
    from utils import dataset as dataset_util

    class Data(torch.utils.data.Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, i):
            CLOCK.spend(1)
            return {'x': torch.zeros(1, 1)}

    def encoder(ms):
        def encode(batch, evaluating=None):
            CLOCK.spend(ms)
            return batch
        return encode

    class Teacher:
        def finished(self):
            return False

        def run(self, features):
            CLOCK.spend(16)
            return [features[0]]

    class Model:
        def prepare_inputs(self, batch, timestep_quantile=None):
            CLOCK.spend(8)
            return (batch['x'],), (batch['x'], batch['x'])

    engine = types.SimpleNamespace(is_pipe_parallel=False)
    loader = dataset_util.PipelineDataLoader(Data(), engine, 1, Model(), num_dataloader_workers=0, text_encoding=encoder(2),
                                             vae_encoding=encoder(4), teacher=Teacher())
    begin()
    next(iter(loader))
    found = report()
    assert found.pop('read_one_batch') >= 0
    assert found == {'data': 1, 'text_encoder': 2, 'vae': 4, 'inputs': 8, 'teacher': 16, 'host_wait': 0}


def test_the_rows_of_a_rollout_are_read_and_encoded_in_phases_of_their_own():
    from utils import row_loader
    from utils.text_encoding import CONTROL_FILE_KEY

    class Data(torch.utils.data.Dataset):
        def set_for_rl(self, name):
            pass

        def batch_size_bucket(self, i):
            return 1.0, 64, 64, 1

        def batch_kind(self, i):
            return 'no_reference'

        def __len__(self):
            return 2

        def __getitem__(self, i):
            CLOCK.spend(1)
            return {'caption': ['a'], CONTROL_FILE_KEY: [None], row_loader.FILES_KEY: [[]], row_loader.NAME_KEY: ['a.png']}

    def encoder(ms):
        def encode(batch, evaluating=None):
            CLOCK.spend(ms)
            return batch
        return encode

    engine = types.SimpleNamespace(is_pipe_parallel=False)
    loader = row_loader.RowLoader(Data(), engine, types.SimpleNamespace(rl_row=lambda row: row), num_dataloader_workers=0,
                                  text_encoding=encoder(2), vae_encoding=encoder(4))
    begin()
    with phase('make'):
        CLOCK.spend(16)
        next(iter(loader))
    found = report()
    assert found.pop('read_one_batch') >= 0
    # The caption, and the empty one.
    assert found == {'make': 16, 'data': 1, 'text_encoder': 2 + 2, 'vae': 4, 'host_wait': 0}
