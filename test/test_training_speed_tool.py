"""tools/check_training_speed.py: that it runs, and what it takes for right, wrong and slower."""

import contextlib
import gc
import itertools
import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import time
import types
import warnings
import weakref
from functools import partial
from pathlib import Path

import pytest
import torch
from torch import nn

from tools import check_training_speed as speed
from tools import training_speed_models as models

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device('cpu')
GIB = speed.GIB


class Lines:
    """A report without files."""

    def __init__(self):
        self.lines, self.failures, self.slower, self.unclear, self.advice = [], [], [], [], []
        self.entries, self.saved, self.pinning = [], [], []
        self.held = 0

    def line(self, text=''):
        self.lines.append(text)

    def record(self, entry, ok=None):
        self.entries.append(entry)
        if ok is False:
            self.failures.append(entry['failed'])

    fail = speed.SpeedReport.fail


def test_every_model_type_of_train_py_has_an_entry():
    kinds = re.findall(r"model_type == '([^']+)'", (ROOT / 'train.py').read_text())
    assert len(set(kinds)) >= 30

    def plain(name):
        return re.sub('[^a-z0-9]', '', name.lower())
    assert not [kind for kind in kinds if not any(plain(name).startswith(plain(kind)) for name in models.MODELS)]
    assert {name.split()[1] for name in models.MODELS if name.startswith('wan')} >= {'t2v', 'i2v', 'flf2v', '2.2'}


class TestSlower:
    def test_only_when_no_run_is_as_fast_as_the_control(self):
        assert speed.is_slower([1.1, 1.2, 1.15], [1.0, 1.02, 0.9])
        assert not speed.is_slower([1.1, 1.0, 1.15], [1.0, 1.02, 0.9])      # one run was as fast
        assert not speed.is_slower([1.01, 1.02, 1.01], [1.0, 1.0, 1.0])     # less than 3%
        assert not speed.is_slower([0.5, 0.6], [1.0, 1.1])
        # 0.2 ms of a step are nothing, 0.6 ms are listed.
        assert not speed.is_slower([0.0066, 0.0067], [0.0064, 0.0065]) and not speed.not_clear([0.0012], [0.001])
        assert speed.is_slower([0.0071, 0.0072], [0.0064, 0.0065]) and speed.not_clear([0.0017], [0.001])

    def test_chance_is_that_of_every_order_of_the_runs(self):
        draw = random.Random(0)
        for few, many in ((1, 1), (2, 3), (3, 6), (4, 4), (5, 2)):
            for _ in range(5):
                values = [draw.randrange(1000) / 1000 for _ in range(few + many)]
                values = [v + i * 1e-6 for i, v in enumerate(values)]     # no two alike

                def above(way):
                    rest = [v for i, v in enumerate(values) if i not in way]
                    return sum(values[i] > v for i in way for v in rest)
                orders = [above(way) for way in itertools.combinations(range(few + many), few)]
                expected = sum(n >= above(range(few)) for n in orders) / len(orders)
                assert speed.chance(values[:few], values[few:]) == pytest.approx(expected)
        # Two runs alike count half: 1.5 above of 2 is as rare as 2 above.
        assert speed.chance([1.0], [1.0, 0.5]) == speed.chance([2.0], [1.0, 0.5]) == pytest.approx(1 / 3)
        assert speed.chance([1.0, 1.0], [1.0, 1.0]) == pytest.approx(4 / 6)

    def test_slower_on_a_noisy_volume(self):
        draw = random.Random(0)

        def listed(factor, noise, runs=300):
            slower = unclear = 0
            for _ in range(runs):
                way = [factor * max(draw.gauss(1, noise), 0.2) for _ in range(8)]
                control = [max(draw.gauss(1, noise), 0.2) for _ in range(16)]
                now = speed.is_slower(way, control, 0.01)
                slower, unclear = slower + now, unclear + (not now and speed.not_clear(way, control))
            return slower / runs, unclear / runs
        assert listed(1, 0.25)[0] < 0.03 and listed(1, 0.05)[0] < 0.03
        assert listed(2, 0.25)[0] > 0.97 and listed(1.1, 0.05)[0] > 0.9
        assert sum(listed(1.5, 0.25)) > 0.97

    def test_what_varies_too_much_to_say_is_listed_as_such(self):
        times = {'control': itertools.cycle([0.001, 0.012, 0.004]), 'new': itertools.cycle([0.012, 0.001, 0.009])}
        report = Lines()
        speed.versus(report, 'sleep', {k: lambda t=t: time.sleep(next(t)) for k, t in times.items()}, 3, CPU, [('new', 'control')])
        assert report.slower == [] and len(report.unclear) == 1 and 'runs of' in report.unclear[0]

    def test_reads_that_vary_too_much_to_say_are_listed_as_such(self, monkeypatch):
        # 5 of the 8 runs of the threads are above all of the control: by chance about 1 time in 6.
        times = {'one by one': [1, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.07], 'one by one, again': [1, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.07],
                 '16 threads': [1.3, 0.8, 1.3, 1.3, 0.8, 1.3, 0.8, 1.3]}
        clock = [0.0]

        def read(name, batch):
            clock[0] += times[name].pop(0)
        chance = speed.chance(times['16 threads'], times['one by one'] * 2)
        monkeypatch.setattr(speed.time, 'perf_counter', lambda: clock[0])
        report = Lines()
        speed.read_in_turns(report, 'rows', {name: partial(read, name) for name in times}, list(range(100)), 4, 8, '16 threads')
        assert 0.01 < chance < 0.5
        assert report.slower == [] and len(report.unclear) == 1 and report.unclear[0].startswith('rows: "16 threads (the default)" 1300.00 ms')

    def test_a_slow_way_is_listed_and_a_fast_one_not(self):
        report = Lines()
        ways = {'control': lambda: time.sleep(0.01), 'new': lambda: time.sleep(0.02), 'fast': lambda: time.sleep(0.004)}
        ms, too_big = speed.versus(report, 'sleep', ways, 2, CPU, [('new', 'control'), ('fast', 'control')])
        assert too_big == [] and ms['fast'] < ms['control'] < ms['new']
        assert len(report.slower) == 1 and report.slower[0].startswith('sleep: "new"')
        assert report.lines == [f'    SLOWER {report.slower[0]}']      # said at once too

    def test_slower_only_the_first_time_is_not_listed(self):
        report, runs = Lines(), []

        def new():
            runs.append(1)
            time.sleep(0.02 if len(runs) <= 3 else 0.004)
        speed.versus(report, 'sleep', {'control': lambda: time.sleep(0.01), 'new': new}, 2, CPU, [('new', 'control')])
        assert report.slower == [] and len(runs) > 3

    def test_a_control_that_ran_twice_counts_with_both(self):
        for again, listed in ((0.03, 0), (0.01, 1)):
            report = Lines()
            ways = {'cpu': lambda: time.sleep(0.01), 'cpu, again': lambda: time.sleep(again), 'gpu': lambda: time.sleep(0.02)}
            speed.versus(report, 'sleep', ways, 2, CPU, [('gpu', 'cpu')])
            assert len(report.slower) == listed

    def test_what_does_not_fit_is_left_out_and_the_rest_goes_on(self):
        def full():
            raise torch.OutOfMemoryError('full')
        found, too_big = speed.timed({'full': full, 'fits': lambda: None}, 3, CPU)
        assert too_big == ['full'] and list(found) == ['fits'] and len(found['fits']) == 3

    def test_reading_in_threads_that_is_slower_than_one_by_one(self):
        fast, slow = lambda batch: time.sleep(0.002), lambda batch: time.sleep(0.01)
        for default, listed in ((slow, 1), (fast, 0)):
            report = Lines()
            speed.read_in_turns(report, 'rows', {'one by one': fast if listed else slow, 'one by one, again': fast if listed else slow,
                                '16 threads': default}, list(range(100)), 4, 3, '16 threads')
            assert len(report.slower) == listed


def test_a_gradient_that_differs_is_seen():
    def off(found, reference):
        return max(speed.gradient_errors(found, reference).values())
    reference = {'a': torch.tensor([3.0, 4.0]), 'b': torch.tensor([1.0]), 'zero': torch.zeros(2)}
    assert off(dict(reference), reference) == 0
    assert off({**reference, 'b': torch.tensor([1.1])}, reference) == pytest.approx(0.1, abs=1e-6)
    without = {k: v for k, v in reference.items() if k != 'b'}
    assert off(without, reference) == 1 and off(reference, without) > 1
    assert off({k: v for k, v in reference.items() if k != 'zero'}, reference) == 0
    assert off({**reference, 'a': torch.tensor([float('nan'), 0])}, reference) == float('inf')


def test_inputs_that_differ_are_seen():
    x, ids = torch.tensor([3.0, 4.0]), torch.tensor([1, 2])
    reference = ((x, None, ids, torch.tensor([])), (x,))
    assert speed.inputs_apart(reference, reference) == 0
    assert speed.inputs_apart(((x, None, ids, torch.tensor([])), (x * 1.1,)), reference) == pytest.approx(0.1, abs=1e-6)
    for other in ((x, x, ids), (None, None, ids), (x.double(), None, ids), (x[:1], None, ids), (x, None, ids + 1), (x / 0, None, ids)):
        assert speed.inputs_apart(((*other, torch.tensor([])), (x,)), reference) == float('inf')


class Quick:
    quick = True


def test_memory_and_time_of_a_batch(monkeypatch):
    """A pipeline that needs 40000 bytes for a moment and gives 4000."""
    class Pipe:
        def prepare_inputs(self, batch):
            time.sleep(0.005)
            room = torch.zeros(10000)
            return (batch['latents'] + room[0],), (None,)
    raw = {'latents': torch.randn(1000), 'caption': ['a cat']}
    monkeypatch.setattr(models, 'build_batch', lambda name, rows, real: (Pipe(), raw, 'its size'))
    monkeypatch.setattr(speed, 'pinned', lambda value, device: time.sleep(0.003) or value)
    report = Lines()
    speed.check_inputs(report, 'x', Quick, CPU)
    entry = report.entries[0]
    assert (entry['raw bytes'], entry['input bytes'], entry['extra bytes']) == (4000, 4000, 40000)
    assert entry['ms']['on the GPU'] >= 5 > entry['ms']['copy'] and entry['pinning new memory ms'] >= 3
    assert entry['apart'] == 0 and report.failures == report.slower == []


def test_pinned_memory_that_is_made_anew_is_told_from_the_kept(monkeypatch):
    kept = set()

    def pinned(batch, device):
        size = sum(t.nbytes for t in (batch['latents'], *batch['prompt_embeds']))
        time.sleep(0 if size in kept else 0.01)
        kept.add(size)
        return batch
    monkeypatch.setattr(speed, 'pinned', pinned)
    monkeypatch.setattr(speed, 'give_back_pinned_memory', lambda device: kept.clear())
    report = Lines()
    speed.check_pinning(report, Quick, CPU)
    one, many = report.entries[0], report.entries[1]
    assert len(report.pinning) == 4 and 'one size' in one['pinning'] and 'many sizes' in many['pinning']
    assert len(one['copy ms']) == len(one['copy of pinned ms']) == 20 and len(one['later ms']) == 18
    assert min(one['first ms'] + many['first ms']) >= 10 > max(one['later ms'])
    assert sum(ms >= 10 for ms in many['later ms']) >= 10


def test_live_bytes_counts_what_autograd_keeps():
    w = nn.Parameter(torch.randn(100, 100))
    x = torch.randn(100, 100)
    with speed.LiveBytes() as count:
        h = (x @ w).tanh()              # tanh keeps its result, the product is gone
        assert (count.live, count.peak) == (40000, 80000)
        y = h.exp()
        del h
        assert count.live == 80000
        y.sum().backward()
        del y
        assert count.live == 40000      # the gradient
        w.grad = None
        assert count.live == 0 and count.peak >= 120000


def test_layers_add_up_as_they_run():
    recompute, plain = speed.Cost(1, 5, 9, 2.0), speed.Cost(4, 6, 3, 1.5)
    costs = {0: {True: speed.Cost(0, 1, 1, 0.5), False: speed.Cost(0, 1, 1, 0.5)}, 1: {True: recompute, False: plain}}
    flags = [False, True]
    order = [0, 1, 1, 1, 1]
    # Forward: 3 blocks held and the peak of the fourth; backward: all 4 held and what the last one needs.
    assert speed.add_up(order, costs, flags, 0) == (6.5, max(12 + 6, 16 + 3))
    assert speed.add_up(order, costs, flags, 1) == (8.5, 4 + 9)
    # Two recomputed, two plain. The peak is where the plain ones run, the first of the backward.
    assert speed.add_up(order, costs, flags, 0.5) == (7.5, max(1 + 1 + 4 + 6, 10 + 3, 2 + 9))
    assert [speed.recomputed(f, 5) for f in (1, 0.81, 0.8, 0.5, 0.01, 0)] == [5, 5, 4, 3, 1, 0]


def test_the_fraction_that_fits():
    at = lambda fraction: (0, (1 - fraction) * 10 * speed.GIB)
    assert speed.lowest_fraction(at, 5 * speed.GIB, 17.5 * speed.GIB) == 0
    assert speed.lowest_fraction(at, 5 * speed.GIB, 12.5 * speed.GIB) == 0.5
    assert speed.lowest_fraction(at, 5 * speed.GIB, 6 * speed.GIB) is None


def test_arguments(tmp_path, capsys):
    args = speed.parse_args(['--cpu', '--models', 'moss', 'Wan T2V'])
    assert args.parts == ['gradients', 'real', 'text', 'step', 'inputs']
    assert args.models == ['moss_image', 'wan t2v 1.3B', 'wan t2v 14B'] and args.encoders == ['Qwen3.5-9B (MOSS-Image)']
    new = tmp_path / 'new'
    assert speed.parse_args(['--cpu', '--data-dir', str(new)]).parts[-1] == 'data'
    for wrong, message in ((['--data-dir', str(tmp_path)], 'exists: name a new folder'), (['--only', 'data'], 'needs --data-dir'),
                           (['--data-dir', str(tmp_path / 'typo' / 'new')], 'there is no folder'),
                           (['--models', 'nothing'], 'nothing has the name nothing'), (['--models', 'moss', 'wann'], 'nothing has the name wann.')):
        with pytest.raises(SystemExit):
            speed.parse_args(['--cpu', *wrong])
        assert message in capsys.readouterr().err


def test_a_disk_without_room_is_refused_before_anything_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    usage, free = shutil.disk_usage(tmp_path), []
    monkeypatch.setattr(shutil, 'disk_usage', lambda path: free.append(path) or usage._replace(free=5 * speed.GIB))
    with pytest.raises(SystemExit):
        speed.parse_args(['--data-dir', str(tmp_path / 'new')])
    assert '5.0 GiB are free there, 6 GiB are needed' in capsys.readouterr().err and free == [str(tmp_path)]
    monkeypatch.setattr(shutil, 'disk_usage', lambda path: usage._replace(free=7 * speed.GIB))
    with monkeypatch.context() as patched, pytest.raises(SystemExit):
        patched.setattr(os, 'access', lambda path, mode: False)
        speed.parse_args(['--data-dir', str(tmp_path / 'new')])
    assert 'cannot be written to' in capsys.readouterr().err
    assert speed.parse_args(['--data-dir', str(tmp_path / 'new')]).data_dir


@pytest.mark.parametrize('error', [OSError(28, 'No space left on device'), KeyboardInterrupt()])
def test_the_data_part_deletes_what_it_wrote_whatever_happens(tmp_path, monkeypatch, error):
    def full(report, args, folder, *rest):
        (folder / 'shard').write_bytes(b'x' * 100)
        raise error
    monkeypatch.setattr(speed, 'cached_rows', full)
    monkeypatch.setattr(speed, 'pictures', full)
    monkeypatch.setattr(Lines, 'section', Lines.line, raising=False)
    report, stops = Lines(), isinstance(error, KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt) if stops else contextlib.nullcontext():
        speed.data(report, types.SimpleNamespace(data_dir=str(tmp_path / 'new')), CPU)
    assert list(tmp_path.iterdir()) == [] and 'is deleted again' in report.lines[-1]
    assert len(report.failures) == (0 if stops else 3)


@pytest.fixture
def without_the_setup(monkeypatch):
    from utils import attention
    monkeypatch.setattr(speed, 'environment', lambda report: report.section('1. Environment'))
    monkeypatch.setattr(models, 'as_in_training', lambda device: None)
    monkeypatch.setattr(speed, 'one_rank', lambda folder, device: None)
    for name in ('settle_sdpa_priority', 'configure', 'install'):
        monkeypatch.setattr(attention, name, lambda *args: None)


def test_ctrl_c_still_ends_with_the_result(tmp_path, monkeypatch, without_the_setup):
    def gradients(report, args, device):
        report.section('2. Gradients')
        report.record({'measured': 1})
        report.slower.append('something slow')
        report.unclear.append('something noisy')
        raise KeyboardInterrupt
    monkeypatch.setattr(speed, 'gradients', gradients)
    monkeypatch.setattr(speed, 'real_size', lambda *args: pytest.fail('went on'))
    monkeypatch.setattr(sys, 'argv', ['x', '--cpu', '--out-dir', str(tmp_path)])

    def exit_at_once(code):     # what CUDA and NCCL do at the end of a process can take minutes
        raise RuntimeError(f'left with {code}')
    monkeypatch.setattr(os, '_exit', exit_at_once)
    filters, level = warnings.filters[:], logging.getLogger().level
    try:
        with pytest.raises(RuntimeError, match='left with 130'):
            speed.main()
    finally:
        warnings.filters[:] = filters
        logging.getLogger().setLevel(level)
    lines, found = next(tmp_path.glob('*.txt')).read_text(), json.loads(next(tmp_path.glob('*.json')).read_text())
    assert 'stopped by Ctrl-C in part gradients' in lines and 'SLOWER than its control: 1\n  something slow' in lines
    assert 'NOT CLEAR, slower in the median but the runs vary: 1\n  something noisy' in lines and found['unclear'] == ['something noisy']
    assert found['sections']['2. Gradients'] == [{'measured': 1}] and found['slower'] == ['something slow']


def test_the_model_that_runs_whole_is_the_largest_with_room_on_this_gpu(monkeypatch):
    G, real, built = speed.GIB, torch.device('cuda'), []
    found = [{'model': name, 'weights': weights * G, 'whole': {1.0: (100, 3 * G)}, 'repeated': repeated}
             for name, weights, repeated in (('small', 5, True), ('unet', 20, False), ('large', 30, True), ('middle', 15, True))]
    monkeypatch.setattr(models, 'build_net', lambda name, **settings: built.append((name, settings['whole'])))
    monkeypatch.setattr(speed, 'add_lora', lambda net: None)
    monkeypatch.setattr(speed, 'chain', lambda *args: {1.0: (110, 3 * G)})
    for free, expected in ((80, 'large'), (34, 'middle'), (19, 'small'), (9, None)):
        monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (free * G, 80 * G))
        report = Lines()
        speed.whole_model(report, found, Quick, real)
        assert (built.pop() if built else None) == (expected and (expected, True))
        assert ('no model has room here' in report.lines[0]) is (expected is None)


def test_memory_left_behind_and_a_missing_package_are_told(monkeypatch):
    held = [0]
    monkeypatch.setattr(speed, 'gpu_memory', lambda: (3 * GIB, 40 * GIB, held[0]))
    report = Lines()

    def leaks():
        held[0] += 2 * GIB

    def too_big():
        raise torch.OutOfMemoryError('full')

    def not_installed():
        import no_such_package.inside  # noqa: F401
    speed.guarded(report, 'the part', lambda: speed.guarded(report, 'leaking', leaks))
    assert [f for f in report.failures] == ['leaking: 2.0 GiB of GPU memory are still held after it']      # once, not of the part too
    speed.guarded(report, 'next', too_big)
    assert '3.0 of 40.0 GiB are free without it, earlier checks hold 2.0' in report.lines[-1] and len(report.failures) == 1
    speed.guarded(report, 'other', not_installed)
    assert 'other: the package no_such_package is not installed' in report.failures[1]


def test_inputs_that_do_not_fit_are_said_to_be_so(monkeypatch):
    class Pipe:
        def prepare_inputs(self, batch):
            return (batch['latents'],), (None,)
    monkeypatch.setattr(models, 'build_batch', lambda name, rows, real: (Pipe(), {'latents': torch.randn(10)}, 'its size'))
    timed = speed.timed
    monkeypatch.setattr(speed, 'timed', lambda ways, *rest: timed({k: v for k, v in ways.items() if k != 'on the GPU'}, *rest)[:1] + (['on the GPU'],))
    report = Lines()
    speed.guarded(report, 'x', lambda: speed.check_inputs(report, 'x', Quick, CPU))
    assert report.failures == [] and 'out of memory' in report.lines[-1]


def test_captions_that_do_not_fit_leave_the_rest_of_an_encoder_measured(monkeypatch):
    from utils import kept_text

    def full(*args, **kwargs):
        raise torch.OutOfMemoryError('full')
    monkeypatch.setattr(kept_text, 'encode', full)
    name = next(name for name in models.ENCODERS if models.build_encoder(name).kept)
    report = Lines()
    speed.check_encoder_without_gradients(report, name, Quick, CPU)
    assert report.failures == [] and any('kept rows' in line and 'out of memory' in line for line in report.lines)
    assert '16 captions' in report.entries[-1] and 'kept' not in report.entries[-1]


# What follows runs in a process of its own: the tool sets up ComfyUI, the attention and torch as a training run does, for good.

def failures_of(check):
    report = Lines()
    speed.guarded(report, 'x', lambda: check(report))
    return report


def sabotage():
    """{what was broken: (failures, slower)}"""
    from unittest import mock

    from deepspeed.pipe import PipelineModule

    from models import base
    from utils import batch_device
    from utils.pipeline import ManualPipelineModule
    found = {}

    def note(name, check):
        report = failures_of(check)
        found[name] = report.failures, report.slower

    def gradients(report):
        speed.check_gradients(report, 'moss_image', CPU)
    note('nothing', gradients)
    kinds = speed.checkpoint_kinds

    def wrong(run, *x):
        out = kinds()['reentrant'](run, *x)
        return tuple(t if not t.requires_grad else t * 1.03 - 0.03 * t.detach() for t in out)
    with mock.patch.object(speed, 'checkpoint_kinds', lambda: {**kinds(), 'reentrant': wrong}):
        note('a gradient 3% too large', gradients)
    with mock.patch.object(ManualPipelineModule, '_precompute_checkpointable_values', PipelineModule._precompute_checkpointable_values):
        note('the fraction ignored', gradients)

    encoder = 'UMT5-XXL (Wan)'
    note('encoder', lambda report: speed.check_encoder_without_gradients(report, encoder, Quick, CPU))
    longest = base.longest_real
    with mock.patch.object(base, 'longest_real', lambda mask, extra=0: longest(mask, extra) - 16):
        note('a caption cut too short', lambda report: speed.check_rows(report, encoder, False, CPU))
    with mock.patch.object(base, 'longest_real', lambda mask, extra=0: (time.sleep(0.2), longest(mask, extra))[1]):
        note('a slow cut', lambda report: speed.check_encoder_without_gradients(report, encoder, Quick, CPU))

    def inputs(report):
        speed.check_inputs(report, 'moss_image', Quick, CPU)
    note('inputs', inputs)
    to_device = batch_device.to_device

    def raw(value, device, change):
        # The GPU's way copies the batch, a dict; the CPU's way the inputs, a tuple.
        return change(to_device(value, device)) if isinstance(value, dict) else to_device(value, device)
    with mock.patch.object(batch_device, 'to_device', partial(raw, change=lambda batch: {**batch, 'latents': batch['latents'] * 1.1})):
        note('a batch changed on its way', inputs)
    with mock.patch.object(batch_device, 'to_device', partial(raw, change=lambda batch: time.sleep(0.02) or batch)):
        note('a slow way to the GPU', inputs)

    class Slow(nn.Module):
        def __init__(self, layer, plain):
            super().__init__()
            self.layer, self.plain = layer, plain

        def forward(self, x):
            time.sleep(0.4 if self.plain and torch.is_grad_enabled() else 0)
            return self.layer(x)
    make = speed.pipeline_module

    def slow_module(net, kind, fraction):
        module = make(net, kind, fraction)
        return Slow(module, fraction < 1)
    net = models.build_net('moss_image')
    speed.add_lora(net)
    with mock.patch.object(speed, 'pipeline_module', slow_module):
        note('slow without checkpoints', lambda report: speed.chain(report, 'moss', net, CPU, 2))
    return found


def predicted_and_measured(name):
    """The peak bytes added up from three blocks of each kind, and those of the tiny model with all of its blocks."""
    three = models.build_net(name)
    speed.add_lora(three)
    costs, flags = speed.layer_costs(three, CPU, 1), speed.checkpointable(three)
    order = speed.sequence(three, True)
    whole = models.build_net(name, whole=True)
    speed.add_lora(whole)
    found = {'layers': [len(order), len(whole.layers)], 'parameters': [three.parameter_count(), whole.parameter_count()]}
    for f in speed.FRACTIONS:
        module = speed.pipeline_module(whole, 'true', f)
        speed.forward_backward(module, whole.inputs)
        with speed.Memory(CPU) as memory:
            speed.forward_backward(module, whole.inputs)
            found[f'{f:g}'] = [speed.add_up(order, costs, flags, f)[1], memory.peak()]
    return found


def blocks_of_a_whole_one(name):
    net = models.build_net(name, whole=True)
    speed.add_lora(net)
    speed.forward_backward(speed.pipeline_module(net, 'true', 0.5), net.inputs)
    return [[len(built), full] for built, full in net.blocks]


def alive():
    gc.collect()
    return sum(o.nbytes for o in gc.get_objects() if isinstance(o, torch.Tensor))


def left_by_a_model(name):
    """How many weights of the model are still in memory after a step, when nothing uses it any more."""
    def run():
        net = models.build_net(name)
        speed.forward_backward(speed.pipeline_module(net, 'true', 1.0), net.inputs)
        return [weakref.ref(p) for p in net.parameters().values()]
    weights = run()
    gc.collect()
    assert weights
    return sum(ref() is not None for ref in weights)


def left_by_each_step(name):
    """How many more bytes are alive after the third and the fourth step of the model than after the one before."""
    net = models.build_net(name)
    module, found = speed.pipeline_module(net, 'true', 1.0), []
    for _ in range(4):
        speed.forward_backward(module, net.inputs)
        for p in net.parameters().values():
            p.grad = None
        found.append(alive())
    return [found[2] - found[1], found[3] - found[2]]


def made_elsewhere(name):
    """The parameters that are not on the device the model was asked for on."""
    model = models.MODELS[name][0](models.Build(device='meta'), [])[1] if name in models.MODELS else models.build_encoder(name, device='meta').module
    return [n for n, p in model.named_parameters() if p.device.type != 'meta']


def billions(name):
    return models.build_net(name, real=True, device='meta').parameter_count() / 1e9


def encoder_reads_its_context(name):
    """How far the last token's row moves when the first token is another one."""
    encoder = models.build_encoder(name)
    ids, mask = speed.caption_batch(encoder, [12, 12], 12, CPU)
    ids[1] = ids[0]
    ids[1, 0] += 1
    with torch.no_grad():
        a, b = encoder.encode(ids, mask)[..., -1, :].flatten(1).float()
    return float((a - b).norm() / a.norm())


def experts_without_gradient():
    net = models.build_net('hidream')
    params = net.parameters()
    for p in params.values():
        p.requires_grad_(True)
    return [name for name in params.keys() - speed.gradients_of(net, 'true', 1.0)[0].keys() if 'LlamaLayer' not in name]


KNOWN = ['flux', 'qwen_image', 'wan t2v 14B', 'sdxl', 'hidream', 'cosmos_predict2 2B', 'z_image', 'chroma']


def child(folder):
    folder = Path(folder)
    args = speed.parse_args(['--cpu', '--quick', '--out-dir', str(folder), '--models', 'moss', 'anima_refiner', 'iris', '--data-dir', str(folder / 'data')])
    report = speed.run(args)
    results = {'txt': report.txt_path, 'json': report.json_path, 'failures': len(report.failures), 'sabotage': sabotage(),
               'memory': {name: predicted_and_measured(name) for name in ('moss_image', 'flux')}, 'billions': {name: billions(name) for name in KNOWN},
               'left': {name: left_by_each_step(name) for name in models.MODELS}, 'elsewhere': {name: made_elsewhere(name) for name in [*models.MODELS, *models.ENCODERS]},
               'left by a model': {name: left_by_a_model(name) for name in models.MODELS},
               'whole': {name: blocks_of_a_whole_one(name) for name in models.MODELS}, 'experts': experts_without_gradient(), 'context': {name: encoder_reads_its_context(name) for name in models.ENCODERS}}
    (folder / 'results.json').write_text(json.dumps(results))


@pytest.fixture(scope='module')
def results(tmp_path_factory):
    folder = tmp_path_factory.mktemp('speed')
    command = f'from test.test_training_speed_tool import child; child({str(folder)!r})'
    done = subprocess.run([sys.executable, '-c', command], cwd=ROOT, env={**os.environ, 'OMP_NUM_THREADS': '1'}, capture_output=True, text=True,
                          timeout=500)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return json.loads((folder / 'results.json').read_text())


def test_the_whole_script_runs_without_a_gpu(results):
    text = Path(results['txt']).read_text()
    assert results['failures'] == 0 and 'Failures: none' in text
    sections = json.loads(Path(results['json']).read_text())['sections']
    assert [title[0] for title in sections] == ['1', '2', '3', '4', '5', '6', '7', 'R'] and all(entries for title, entries in sections.items() if title[0] not in '1R')
    real = {entry['model']: entry for title, entries in sections.items() if title[0] == '3' for entry in entries if 'whole' in entry}
    assert set(real) == {'moss_image', 'anima_refiner', 'iris'}
    for entry in real.values():
        assert entry['whole']['0.0'][1] > entry['whole']['0.5'][1] > entry['whole']['1.0'][1] > 0     # less recomputed, more kept
        assert entry['ms per 0.1'] > 0
    prepared = [entry for title, entries in sections.items() if title[0] == '6' for entry in entries if 'apart' in entry]
    assert [entry['model'] for entry in prepared] == ['anima_refiner', 'moss_image', 'iris']
    assert all(entry['apart'] == 0 and entry['raw bytes'] and entry['input bytes'] for entry in prepared)
    assert "prepare_inputs_on = 'gpu' instead of" in text and 'dataloader_pin_memory = true, per batch' in text
    assert 'is deleted again' in text and not (Path(results['txt']).parent / 'data').exists() and 'delta rule' in text and 'copied from host memory' in text


def test_what_is_broken_is_reported(results):
    found = results['sabotage']
    assert found['nothing'] == [[], []] and found['encoder'][0] == []
    wrong = found['a gradient 3% too large'][0]
    assert len(wrong) == 2 and all('activation_checkpointing reentrant' in failure for failure in wrong)
    assert [f for f in found['the fraction ignored'][0] if 'fraction 0.5 recomputed 4 of 4 layers, not 2' in f]
    assert any('the rows of cut captions differ' in failure for failure in found['a caption cut too short'][0])
    assert any('"cut"' in entry for entry in found['a slow cut'][1]) and not any('"cut"' in entry for entry in found['encoder'][1])
    assert len(found['slow without checkpoints'][1]) == 2
    assert found['inputs'] == [[], []]
    assert ['with the same noise' in failure for failure in found['a batch changed on its way'][0]] == [True]
    assert any('"on the GPU"' in entry for entry in found['a slow way to the GPU'][1]) and found['a slow way to the GPU'][0] == []


def test_hidreams_experts_are_trained(results):
    # HiDream's own code runs them without autograd in eval mode.
    assert results['experts'] == []


def test_blocks_add_up_to_the_whole_model(results):
    for name, found in results['memory'].items():
        for what in ('layers', 'parameters'):
            assert found[what][0] == found[what][1], name
        for fraction in ('1', '0.5', '0'):
            predicted, measured = found[fraction]
            assert predicted == pytest.approx(measured, rel=0.05), (name, fraction)
        assert found['0'][1] > 3 * found['1'][1]        # so 5% tells the fractions apart


def test_a_training_step_of_no_model_leaves_memory_behind(results):
    assert results['left'] == {name: [0, 0] for name in models.MODELS}


def test_a_model_that_is_not_used_any_more_is_gone(results):
    assert results['left by a model'] == {name: 0 for name in models.MODELS}


def test_every_model_is_made_on_the_device_it_was_asked_for_on(results):
    assert results['elsewhere'] == {name: [] for name in [*models.MODELS, *models.ENCODERS]}


def test_every_model_can_run_with_all_of_its_blocks(results):
    assert set(results['whole']) == set(models.MODELS)
    for name, blocks in results['whole'].items():
        assert all(built == full for built, full in blocks) and (blocks or name == 'sdxl'), name


def test_real_sizes_are_the_released_ones(results):
    for name, count in results['billions'].items():
        assert count == pytest.approx(models.MODELS[name][2], rel=0.03), name


def test_the_random_encoders_read_their_context(results):
    assert len(results['context']) == len(models.ENCODERS)
    assert not {name: moved for name, moved in results['context'].items() if not moved > 1e-4}


def test_prints_of_another_script_go_into_the_report():
    report = Lines()
    with contextlib.redirect_stdout(speed.Tee(report)):
        print('one')
        print('two', end='')
        print(' three')
    assert [line.strip() for line in report.lines] == ['one', 'two three']
