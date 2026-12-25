"""tools/check_training_speed.py: that it runs, and what it takes for right, wrong and slower."""

import contextlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
from torch import nn

from tools import check_training_speed as speed
from tools import training_speed_models as models

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device('cpu')


class Lines:
    """A report without files."""

    def __init__(self):
        self.lines, self.failures, self.slower, self.advice, self.entries = [], [], [], [], []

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

    def test_a_slow_way_is_listed_and_a_fast_one_not(self):
        report = Lines()
        ways = {'control': lambda: time.sleep(0.01), 'new': lambda: time.sleep(0.02), 'fast': lambda: time.sleep(0.004)}
        ms, too_big = speed.versus(report, 'sleep', ways, 2, CPU, [('new', 'control'), ('fast', 'control')])
        assert too_big == [] and ms['fast'] < ms['control'] < ms['new']
        assert len(report.slower) == 1 and report.slower[0].startswith('sleep: "new"')

    def test_slower_only_the_first_time_is_not_listed(self):
        report, runs = Lines(), []

        def new():
            runs.append(1)
            time.sleep(0.02 if len(runs) <= 3 else 0.004)
        speed.versus(report, 'sleep', {'control': lambda: time.sleep(0.01), 'new': new}, 2, CPU, [('new', 'control')])
        assert report.slower == [] and len(runs) > 3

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
    reference = {'a': torch.tensor([3.0, 4.0]), 'b': torch.tensor([1.0]), 'zero': torch.zeros(2)}
    assert speed.gradient_error(dict(reference), reference) == 0
    assert speed.gradient_error({**reference, 'b': torch.tensor([1.1])}, reference) == pytest.approx(0.1, abs=1e-6)
    without = {k: v for k, v in reference.items() if k != 'b'}
    assert speed.gradient_error(without, reference) == 1 and speed.gradient_error(reference, without) > 1
    assert speed.gradient_error({k: v for k, v in reference.items() if k != 'zero'}, reference) == 0
    assert speed.gradient_error({**reference, 'a': torch.tensor([float('nan'), 0])}, reference) == float('inf')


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
    assert args.parts == ['gradients', 'real', 'text', 'step']
    assert args.models == ['moss_image', 'wan t2v 1.3B', 'wan t2v 14B'] and args.encoders == ['Qwen3.5-9B (MOSS-Image)']
    new = tmp_path / 'new'
    assert speed.parse_args(['--cpu', '--data-dir', str(new)]).parts[-1] == 'data'
    for wrong, message in ((['--data-dir', str(tmp_path)], 'exists: name a new folder'), (['--only', 'data'], 'needs --data-dir'),
                           (['--models', 'nothing'], 'nothing has that name')):
        with pytest.raises(SystemExit):
            speed.parse_args(['--cpu', *wrong])
        assert message in capsys.readouterr().err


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

    class Args:
        quick = True
    encoder = 'UMT5-XXL (Wan)'
    note('encoder', lambda report: speed.check_encoder_without_gradients(report, encoder, Args, CPU))
    longest = base.longest_real
    with mock.patch.object(base, 'longest_real', lambda mask, extra=0: longest(mask, extra) - 16):
        note('a caption cut too short', lambda report: speed.check_rows(report, encoder, False, CPU))
    with mock.patch.object(base, 'longest_real', lambda mask, extra=0: (time.sleep(0.2), longest(mask, extra))[1]):
        note('a slow cut', lambda report: speed.check_encoder_without_gradients(report, encoder, Args, CPU))

    class Slow(nn.Module):
        def __init__(self, layer, plain):
            super().__init__()
            self.layer, self.plain = layer, plain

        def forward(self, x):
            time.sleep(0.05 if self.plain and torch.is_grad_enabled() else 0)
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


KNOWN = ['flux', 'qwen_image', 'wan t2v 14B', 'sdxl', 'hidream', 'cosmos_predict2 2B', 'z_image', 'chroma']


def child(folder):
    folder = Path(folder)
    args = speed.parse_args(['--cpu', '--quick', '--out-dir', str(folder), '--models', 'moss', 'anima_refiner', 'iris', '--data-dir', str(folder / 'data')])
    report = speed.run(args)
    results = {'txt': report.txt_path, 'json': report.json_path, 'failures': len(report.failures), 'sabotage': sabotage(),
               'memory': {name: predicted_and_measured(name) for name in ('moss_image', 'flux')}, 'billions': {name: billions(name) for name in KNOWN},
               'context': {name: encoder_reads_its_context(name) for name in models.ENCODERS}}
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
    assert [title[0] for title in sections] == ['1', '2', '3', '4', '5', '6', 'R'] and all(entries for title, entries in sections.items() if title[0] not in '1R')
    real = {entry['model']: entry for title, entries in sections.items() if title[0] == '3' for entry in entries if 'whole' in entry}
    assert set(real) == {'moss_image', 'anima_refiner', 'iris'}
    for entry in real.values():
        assert entry['whole']['0.0'][1] > entry['whole']['0.5'][1] > entry['whole']['1.0'][1] > 0     # less recomputed, more kept
        assert entry['ms per 0.1'] > 0
    assert 'can be deleted' in text and 'the docs' in text and 'delta rule' in text and 'copied from host memory' in text


def test_what_is_broken_is_reported(results):
    found = results['sabotage']
    assert found['nothing'] == [[], []] and found['encoder'][0] == []
    wrong = found['a gradient 3% too large'][0]
    assert len(wrong) == 2 and all('activation_checkpointing reentrant' in failure for failure in wrong)
    assert [f for f in found['the fraction ignored'][0] if 'fraction 0.5 recomputed 4 of 4 layers, not 2' in f]
    assert any('the rows of cut captions differ' in failure for failure in found['a caption cut too short'][0])
    assert any('"cut"' in entry for entry in found['a slow cut'][1]) and not any('"cut"' in entry for entry in found['encoder'][1])
    assert len(found['slow without checkpoints'][1]) == 2


def test_blocks_add_up_to_the_whole_model(results):
    for name, found in results['memory'].items():
        for what in ('layers', 'parameters'):
            assert found[what][0] == found[what][1], name
        for fraction in ('1', '0.5', '0'):
            predicted, measured = found[fraction]
            assert predicted == pytest.approx(measured, rel=0.05), (name, fraction)
        assert found['0'][1] > 3 * found['1'][1]        # so 5% tells the fractions apart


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
