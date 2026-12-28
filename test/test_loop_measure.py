"""The tool that finds the blocks to loop: utils/loop/search.py, utils/loop/measure.py and tools/loop_measure.py."""
import itertools
import json
import os
import random
import re
import shutil
import subprocess
import time
import types
import warnings

import pytest
import safetensors.torch
import toml
import torch

from test.test_loop_convert import NETS, model_type
from test.test_train_end_to_end import PREVIEWS, launch, start
from tools import loop_measure as tool
from tools import training_speed_models as M
from utils.loop import convert as C
from utils.loop import measure
from utils.loop.config import parse
from utils.loop.plan import LoopPlan, Segment, stack_executions
from utils.loop.search import Choice, combine, loop_table, table_of, toml_of

warnings.filterwarnings('ignore')


def executions_of(table, counts, kind):
    """What a run makes of the table, through its text."""
    config = toml.loads(toml_of(table, ['a note']))
    settings = parse({'model': {'type': kind}, **config})
    return {name: [(e.block, e.source) for e in stack_executions(
        n, settings.keep.get(name), [(i, s) for i, s in enumerate(settings.segments) if s.stack == name])] for name, n in counts.items()}


def test_the_table_makes_the_segments():
    counts = {'layers': 9}
    chosen = [Choice('layers', 5, 1, 3, 8), Choice('layers', 1, 2, 2, 0)]
    table = loop_table(chosen, counts)
    assert table == {'keep': '0-2, 5, 8', 'segments': [{'blocks': [1, 2], 'times': 2, 'rank': 0}, {'blocks': 3, 'times': 3, 'rank': 8}]}
    assert executions_of(table, counts, 'moss_image') == {
        'layers': [(0, 0), (1, 1), (2, 2), (1, 3), (2, 4), (5, 5), (5, 6), (5, 7), (8, 8)]}
    counts = {'double': 3, 'single': 4}
    table = loop_table([Choice('single', 2, 1, 2, 4)], counts)
    assert table == {'keep': {'single': '0-2'}, 'segments': [{'blocks': 2, 'times': 2, 'rank': 4, 'stack': 'single'}]}
    assert executions_of(table, counts, 'flux') == {'double': [(0, 0), (1, 1), (2, 2)], 'single': [(0, 0), (1, 1), (2, 2), (2, 3)]}


def test_the_combination_is_the_best_there_is():
    """Against every set of segments that do not overlap."""
    draw = random.Random(0)
    for _ in range(20):
        counts = {'a': 5, 'b': 3}
        choices = [Choice(s, first, 1, times, rank, draw.random(), (times - 1) * 0.1 - rank * 0.03)
                   for s, n in counts.items() for first in range(n) for times in (2, 3) for rank in (0, 1) if first + times <= n]
        possible = [some for size in range(1, 5) for some in itertools.combinations(choices, size)
                    if all(x.stack != y.stack or x.first + x.length <= y.first or y.first + y.length <= x.first
                           for x, y in itertools.combinations(some, 2))]
        found = combine(choices, counts, [0.1, 0.25, 0.4, 0.9])
        for target in (0.1, 0.25, 0.4):
            saving = [some for some in possible if sum(c.saved for c in some) >= target - 1e-9]
            assert sum(c.saved for c in found[target]) >= target
            assert sum(c.error for c in found[target]) == pytest.approx(min(sum(c.error for c in some) for some in saving))
        assert 0.9 not in found
    # One that holds more than it replaces is no way to save.
    assert combine([Choice('a', 0, 1, 2, 9, 0.0, -0.1)], {'a': 4}, [0.1]) == {}
    # A block without a segment costs nothing.
    short, long = Choice('a', 0, 1, 2, 0, 0.1000, 0.3), Choice('a', 0, 1, 6, 0, 0.1005, 0.3)
    assert combine([long, short], {'a': 6}, [0.3]) == {0.3: [short]}


@pytest.fixture
def one_process(monkeypatch):
    monkeypatch.setattr(measure, 'dist', types.SimpleNamespace(get_rank=lambda: 0, get_world_size=lambda: 1))
    monkeypatch.setattr(measure, 'is_main_process', lambda: True)


@pytest.mark.parametrize('one_at_a_time', [False, True])
@pytest.mark.parametrize('name', NETS)
def test_every_model_is_measured(name, one_at_a_time, one_process):
    """The error of each segment, which starts at the segment's own layer, is that of the whole looped model; the original is left as it was."""
    M.as_in_training('cpu')
    net, kind = M.build_net(name), model_type(name)
    pipe = net.pipe
    pipe.get_loss_fn = lambda: lambda output, label: sum(t.float().square().mean() for t in pipe.teacher_targets_of(output))
    probes = [(net.inputs, (torch.zeros(1),))]
    options = {**measure.OPTIONS, 'levels': [0.5], 'samples': 1, 'lengths': [2], 'ranks': [0, 2], 'limit': float('inf')}
    before = [(p, p.detach().clone()) for root in C.roots_of(pipe, kind) for p in root.parameters()]
    measuring = measure.Measuring({'model': {'type': kind}}, pipe, options, probes, torch.device('cpu'))
    if one_at_a_time:
        # Every layer is on the GPU for its own part only.
        measuring.layer_by_layer = True
    original = measuring.compare(measuring.original_layers)
    assert original['error'] == 0 and original['spread'] is None
    results = {}
    measuring.search({}, lambda choice, result: results.__setitem__(choice, result))
    done = {c: r for c, r in results.items() if r['error'] is not None}
    assert done and any(r['error'] > 0 for r in done.values())
    assert all('built differently' in r['why'] for r in results.values() if r['error'] is None)
    for choice, result in done.items():
        whole = measuring.whole(loop_table([choice], measuring.counts))
        assert whole['error'] == pytest.approx(result['error'], rel=1e-3, abs=1e-6), choice
        assert 1 - whole['size'] == pytest.approx(result['saved'])
    assert measuring.compare(measuring.layers())['error'] == 0
    assert all(torch.equal(p, value) for p, value in before)


def measured(folder, options, ranks=1, **config):
    """(results.json, what rank 0 printed). A folder has its own order of the samples, so what is compared comes from one folder."""
    folder.mkdir(exist_ok=True)
    (folder / 'options.json').write_text(json.dumps({'out': str(folder / 'result'), **options}))
    runs = start(folder / 'run', config, '--loop_measure', str(folder / 'options.json'), ranks=ranks)
    for process, log in runs:
        assert process.wait(timeout=300) == 0, log.read_text()[-4000:]
    name = 'results.json' if options.get('search', True) else 'compared.json'
    return json.loads((folder / 'result' / name).read_text()), runs[0][1].read_text()


QUICK = {'samples': 2, 'final_samples': 3, 'levels': [0.3, 0.7], 'savings': [0.05, 0.1], 'limit': 10, 'ranks': [0, 4]}


def test_nothing_of_a_search_is_lost_to_a_wrong_table_or_a_second_call(tmp_path):
    good, bad = tmp_path / 'good.toml', tmp_path / 'bad.toml'
    good.write_text("keep = '0, 2'\nsegments = [{blocks = 0, times = 2, rank = 4}]\n")
    bad.write_text("[loop]\nsegments = [{blocks = 7, times = 2}]\n")
    # A looped model of another original.
    plan = LoopPlan('moss_image', {'layers': 9}, {'layers': stack_executions(9, None, [(0, Segment(0, 0, 2))])})
    safetensors.torch.save_file({'a': torch.zeros(1)}, tmp_path / 'other.safetensors', metadata={'loop': plan.to_json()})
    for n, (given, name) in enumerate(((dict(tables=[str(good), str(bad)]), 'bad.toml'), (dict(files=[str(tmp_path / 'other.safetensors')]), 'other.safetensors'))):
        (tmp_path / 'options.json').write_text(json.dumps({'out': str(tmp_path / 'result'), **QUICK, **given}))
        [(process, log)] = start(tmp_path / f'run{n}', {'data': 'plain'}, '--loop_measure', str(tmp_path / 'options.json'))
        assert process.wait(timeout=300) and name in log.read_text() and 'segments from' not in log.read_text()
    # Without an eval dataset the samples are those of the training, and the previews of the config are not made.
    one, text = measured(tmp_path, QUICK, ranks=2, data='plain', eval_datasets=[], preview=PREVIEWS)
    assert 'preview' in text.split('not used while blocks are measured')[0].splitlines()[-1]
    files = {f.name: f.read_text() for f in (tmp_path / 'result').iterdir() if f.name != 'options.json'}
    assert 'plan_01.toml' in files and one['options']['rows']
    two, _ = measured(tmp_path, {**QUICK, 'search': False, 'tables': [str(good), str(good)]}, ranks=2, data='plain', eval_datasets=[])
    assert len(two['tables']) == 1 and two['tables'][0]['error'] > 0
    assert files == {k: (tmp_path / 'result' / k).read_text() for k in files} and (tmp_path / 'result/compared.txt').is_file()


def test_two_gpus_measure_what_one_does_and_a_stopped_search_goes_on(tmp_path):
    ignored = {'adapter': {'type': 'lora', 'rank': 4, 'dtype': 'float32'}, 'teacher': {'loss_weight': 0.5}, 'pipeline_stages': 2}
    one, text = measured(tmp_path / 'x', QUICK, **ignored)
    shutil.rmtree(tmp_path / 'x/result')
    assert 'adapter, teacher: not used while blocks are measured' in text
    assert one['original']['again'] == 0 and len(one['segments']) == 6 and one['plans']
    two, _ = measured(tmp_path / 'x', QUICK, ranks=2)

    assert [(m['key'], m['saved']) for m in one['segments']] == [(m['key'], m['saved']) for m in two['segments']]
    assert [m['error'] for m in one['segments']] == pytest.approx([m['error'] for m in two['segments']], rel=1e-3)
    assert [p['table'] for p in one['plans']] == [p['table'] for p in two['plans']]
    for value in ('error', 'without_loops', 'size', 'loss'):
        assert [p[value] for p in one['plans']] == pytest.approx([p[value] for p in two['plans']], rel=1e-3)
    # Stopped in the middle of a line, and started again on one GPU: what is there is not measured again.
    # Which GPU measured which depends on how fast each was.
    file, other = (tmp_path / f'x/result/segments_{i}.jsonl' for i in range(2))
    lines = [*file.read_text().splitlines(), *other.read_text().splitlines()[1:]]
    other.unlink()
    second = json.loads(lines[2])
    second['error'] = 0.125
    file.write_text('\n'.join([*lines[:2], json.dumps(second), lines[3][:20]]))
    again, text = measured(tmp_path / 'x', QUICK)
    assert 'segments were measured by an earlier start' in text
    assert {m['key']: m['error'] for m in again['segments']}[second['key']] == 0.125
    assert {m['key'] for m in again['segments']} == {m['key'] for m in one['segments']}


def test_the_trials(tmp_path, monkeypatch):
    """What --trial_steps trains and measures again, with a train.py that only writes what it was asked for."""
    config = tmp_path / 'train.toml'
    config.write_text(toml.dumps({'output_dir': '/runs', 'epochs': 3, 'save_every_n_epochs': 1, 'checkpoint_every_n_minutes': 9, 'dataset': 'd.toml',
                                  'model': {'type': 'moss_image'}, 'adapter': {'rank': 3}, 'preview': {'every_n_steps': 5}, 'optimizer': {'type': 'adamw', 'lr': 1e-5},
                                  'loop': {'train': 'looped', 'keep': '0'}}))
    plans = [{'size': size, 'error': error, 'table': {'keep': f'0-{i}', 'segments': [{'blocks': 0, 'times': 2, 'rank': 0}]}}
             for i, (size, error) in enumerate([(0.9, 0.01), (0.8, 0.02), (0.85, 0.5), (0.7, 0.03), (0.6, 0.1), (0.5, 0.2)])]
    started = []

    def run(command, env):
        arguments = command[command.index('--deepspeed') + 1:]
        given = dict(zip(arguments[::2], arguments[1::2]))
        started.append(given)
        if '--loop_measure' in given:
            options = measure.read_options(given['--loop_measure'])
            with open(os.path.join(options['out'], 'results.json' if options['search'] else 'compared.json'), 'w') as f:
                json.dump({'plans': plans if options['search'] else []}, f)
        else:
            folder = toml.load(given['--config'])['output_dir']
            for name in ('step7', 'global_step7'):
                os.makedirs(f'{folder}/2026/{name}')
            open(f'{folder}/2026/step7/model.safetensors', 'w').close()
        return types.SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess, 'run', run)
    arguments = ['--config', str(config), '--out', str(tmp_path / 'out'), '--num_gpus', '2', '--trial_steps', '7']
    tool.main(arguments)
    assert len(started) == 5
    trained = [toml.load(s['--config']) for s in started[1:4]]
    # The plans no other beats, evenly over their sizes; the one of 85% is beaten by a smaller one.
    assert [t['loop']['keep'] for t in trained] == ['0-5', '0-3', '0-0']
    for t in trained:
        assert t['loop']['train'] == 'looped' and t['max_steps'] == t['save_every_n_steps'] == 7 and not {'adapter', 'preview'} & set(t)
        assert not {'save_every_n_epochs', 'checkpoint_every_n_minutes'} & set(t) and t['optimizer'] == {'type': 'adamw', 'lr': 1e-5}
    last = measure.read_options(started[-1]['--loop_measure'])
    assert not last['search'] and len(last['files']) == len(last['tables']) == 3 and all(os.path.isfile(f) for f in last['files'])
    assert table_of(last['tables'][1]) == plans[3]['table']
    assert not list(tmp_path.glob('out/trials/*/run/*/global_step*'))
    # Trials that finished are not trained again.
    tool.main(arguments)
    assert len(started) == 7
    # A table of one's own, without the header.
    (tmp_path / 'mine.toml').write_text(toml.dumps({**plans[0]['table'], 'rank': 3, 'train': 'all'}))
    started.clear()
    of_the_search = {f: f.read_text() for f in tmp_path.glob('out/trials/**/*') if f.is_file()}
    tool.main(['--config', str(config), '--out', str(tmp_path / 'out'), '--num_gpus', '2', '--trial_steps', '7', '--no-search',
               '--tables', str(tmp_path / 'mine.toml')])
    assert toml.load(started[1]['--config'])['loop'] == {'train': 'looped', **plans[0]['table'], 'rank': 3}
    # In a folder of its own: training those of the search took hours.
    assert of_the_search and of_the_search == {f: f.read_text() for f in tmp_path.glob('out/trials/**/*') if f.is_file()}
    assert (tmp_path / 'out/compared_trials/1/config.toml').is_file()


def test_the_trial_of_a_plan_with_nothing_of_its_own(capsys, tmp_path):
    def trained(kind, rank, **table):
        made = tool.trial_config({'model': {'type': kind}, 'loop': {'train': 'lora'}}, {'segments': [{'blocks': 0, 'times': 2, 'rank': rank}], **table}, 7, tmp_path)
        return made['loop'].get('train')
    assert trained('wan', 0) is None and "train = 'lora' is ignored in the trial" in capsys.readouterr().out
    assert trained('wan', 4) == trained('moss_image', 0) == 'lora' and trained('moss_image', 0, pass_embedding=False) is None


def test_the_gpus_that_are_visible(monkeypatch, capsys):
    """DeepSpeed's launcher deletes CUDA_VISIBLE_DEVICES when it is given --num_gpus, and starts on the GPUs from 0 on."""
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    command, environment = tool.train_py(['--config', 'x'], 2)
    assert '--num_gpus=2' in command and 'CUDA_VISIBLE_DEVICES' not in environment
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '3, 5,6')
    command, environment = tool.train_py(['--config', 'x'], 2)
    assert not any('num_gpus' in c for c in command) and environment['CUDA_VISIBLE_DEVICES'] == '3,5'
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-1234')
    with pytest.raises(SystemExit):
        tool.main(['--config', 'x', '--out', 'y', '--num_gpus', '1'])
    assert 'takes numbers only' in capsys.readouterr().err


@pytest.mark.parametrize('arguments', [['--levels', '0,1'], ['--savings', '2'], ['--lengths', '1'], ['--samples', '0'], ['--no-search'],
                                       ['--ranks', 'a']])
def test_what_the_tool_refuses(arguments, tmp_path, capsys):
    with pytest.raises(SystemExit):
        tool.main(['--config', 'x', '--out', str(tmp_path), '--num_gpus', '1', *arguments])
    assert 'error:' in capsys.readouterr().err


def test_files_that_are_not_there_stop_the_tool_before_it_starts(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: pytest.fail('started'))
    (tmp_path / 'train.toml').write_text('')
    (tmp_path / 'empty.toml').write_text("[loop]\ntrain = 'all'\n")
    for arguments, message in ((['--looped', 'no.safetensors'], 'no such file: no.safetensors'), (['--tables', 'no.toml'], 'no such file: no.toml'),
                               (['--tables', str(tmp_path / 'empty.toml')], 'has no .loop. table with segments')):
        with pytest.raises(SystemExit):
            tool.main(['--config', str(tmp_path / 'train.toml'), '--out', str(tmp_path / 'out'), '--num_gpus', '1', *arguments])
        assert re.search(message, capsys.readouterr().err)
    assert not (tmp_path / 'out').exists()


class Text(types.SimpleNamespace):
    """A dataset whose samples draw something, as a training dataset does."""
    def __init__(self, count):
        self.parts = [types.SimpleNamespace(caption_dropout_rate=0.5), types.SimpleNamespace()]
        super().__init__(count=count, buckets=[types.SimpleNamespace(datasets=self.parts)], post_init=lambda *a: None)

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        assert self.parts[0].caption_dropout_rate == 0
        return {'x': torch.tensor([[float(i)]]), 'drawn': torch.tensor([[random.random()]])}


def test_every_start_draws_the_same_probes(monkeypatch):
    monkeypatch.setattr(measure, 'split_batch', lambda batch, parts: [batch])
    model = types.SimpleNamespace(prepare_inputs=lambda row, timestep_quantile: (
        (row['x'], row['drawn'], torch.randn(1, 2) * timestep_quantile), (torch.zeros(1),)))
    found = []
    for start in (1, 2):
        random.seed(start)
        torch.manual_seed(start)
        found.append(measure.make_probes(model, Text(100), 4, [0.25, 0.75], None, None, 'cpu'))
    (first, rows), (second, same) = found
    assert rows == same == [0, 50, 25, 75, 100] and len(first) == 8
    for (a, _), (b, _) in zip(first, second):
        assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert torch.equal(first[0][0][2] * 3, first[1][0][2]) and not torch.equal(first[0][0][1], first[2][0][1])


def test_what_an_earlier_search_has_to_agree_in(tmp_path):
    (tmp_path / 'data.toml').write_text('resolutions = [512]')
    config = {'model': {'type': 'wan'}, 'dataset': str(tmp_path / 'data.toml'), 'eval_datasets': [{'name': 'a', 'config': str(tmp_path / 'data.toml')}]}
    options = {**measure.OPTIONS, 'rows': [0, 5, 10]}
    first = measure.fingerprint(config, options, {'blocks': 3})
    assert first == measure.fingerprint(config, {**options, 'ranks': [3], 'savings': [0.1]}, {'blocks': 3})
    assert first != measure.fingerprint(config, {**options, 'rows': [0, 4, 8]}, {'blocks': 3})
    (tmp_path / 'data.toml').write_text('resolutions = [1024]')
    assert first != measure.fingerprint(config, options, {'blocks': 3})


class Doubles:
    """A model whose chain gives two predictions, the second of them only for even samples."""
    def __init__(self):
        self.diffusion_model = torch.nn.Linear(2, 2)
        self.layers = [self.diffusion_model, lambda x: (x, x[:, :0] if x.sum() < 0 else 3 * x)]

    def to_layers(self):
        return self.layers

    def get_loss_fn(self):
        return lambda output, label: output[0].mean()

    def teacher_targets_of(self, output):
        return output


def of_doubles(probes, monkeypatch):
    monkeypatch.setattr(measure, 'canonical', lambda kind: kind)
    monkeypatch.setattr(measure, 'stacks_of', lambda kind: ())
    monkeypatch.setattr(measure, 'block_counts', lambda model, kind: {})
    monkeypatch.setattr(measure, 'roots_of', lambda model, kind: [model.diffusion_model])
    torch.nn.init.eye_((model := Doubles()).diffusion_model.weight)
    torch.nn.init.zeros_(model.diffusion_model.bias)
    options = {**measure.OPTIONS, 'levels': [0.5]}
    return measure.Measuring({'model': {'type': 'x'}}, model, options, [(x, None) for x in probes], torch.device('cpu'))


def test_the_error_is_of_everything_the_model_predicts(one_process, monkeypatch, capsys):
    nothing = torch.zeros(1, 2)
    measuring = of_doubles([torch.ones(1, 2), nothing, -torch.ones(1, 2)], monkeypatch)
    result = measuring.compare(measuring.original_layers)
    assert result['error'] == 0 and result['samples'] == 2 and '1 of 3 samples are left out' in capsys.readouterr().out
    # |(1, 1) - (1, 1)|^2 and |(6, 6) - (3, 3)|^2 of |(1, 1)|^2 + |(3, 3)|^2
    assert measuring.error((torch.ones(1, 2), torch.full((1, 2), 6.0)), 0) == pytest.approx(18 / 20)
    with pytest.raises(ValueError, match='predicts nothing for the samples'):
        of_doubles([nothing], monkeypatch).refer()


def test_a_plan_that_does_not_fit_beside_the_original(one_process, monkeypatch, capsys):
    """It is measured with a layer at a time on the GPU, and the next one with all of them again."""
    measuring = of_doubles([torch.ones(1, 2)], monkeypatch)
    seen = []

    def job():
        seen.append(measuring.layer_by_layer)
        if not measuring.layer_by_layer:
            raise torch.OutOfMemoryError('CUDA out of memory')
        return 'measured'
    assert measuring.with_room(job) == measuring.with_room(job) == 'measured'
    assert seen == [False, True] * 2 and not measuring.layer_by_layer and capsys.readouterr().out.count('Out of memory') == 2
    measuring.layer_by_layer = True
    with pytest.raises(torch.OutOfMemoryError):
        measuring.with_room(lambda: (_ for _ in ()).throw(torch.OutOfMemoryError('x')))


def test_the_original_alone_does_not_fit(one_process, monkeypatch, capsys):
    """In the middle of the probes: they all count once, and everything after it goes a layer at a time too."""
    measuring = of_doubles([torch.ones(1, 2), 2 * torch.ones(1, 2)], monkeypatch)
    first, calls = measuring.original_layers[0], []

    def forward(x):
        calls.append(measuring.layer_by_layer)
        if len(calls) == 2:
            raise torch.OutOfMemoryError('CUDA out of memory')
        return type(first).forward(first, x)
    first.forward = forward
    assert measuring.with_room(lambda: measuring.compare(measuring.original_layers), from_now_on=True)['samples'] == 2
    assert len(measuring.references) == len(measuring.probes) == 2 and measuring.layer_by_layer
    assert calls == [False] * 2 + [True] * 4 and 'everything is measured with a layer at a time' in capsys.readouterr().out


def test_what_the_search_keeps_and_says(one_process, monkeypatch, capsys):
    """The hidden states wait in RAM, a step to the next block that does not fit is made a layer at a time, and the time that is left is
    that of the segments still to be measured, not of those an earlier start did."""
    M.as_in_training('cpu')
    pipe = (net := M.build_net('moss_image')).pipe
    options = {**measure.OPTIONS, 'levels': [0.5], 'samples': 1, 'lengths': [2], 'ranks': [0], 'limit': float('inf')}
    measuring = measure.Measuring({'model': {'type': 'moss_image'}}, pipe, options, [(net.inputs, (torch.zeros(1),))], torch.device('cpu'))
    measuring.refer()
    clock, done, went, run = [0.0], {}, [], measuring.run
    monkeypatch.setattr(measure, 'time', types.SimpleNamespace(monotonic=lambda: clock[0]))
    placed = []
    monkeypatch.setattr(measure, 'moved', lambda t, device, moved=measure.moved: placed.append(str(device)) or moved(t, device))

    def busy(layers, state):
        went.append(measuring.layer_by_layer)
        if len(went) == 1:
            raise torch.OutOfMemoryError('CUDA out of memory')
        return run(layers, state)
    monkeypatch.setattr(measuring, 'run', busy)
    measuring.device = torch.device('cpu:0')
    count = measuring.counts['layers']
    assert count >= 3

    def write(choice, result):
        clock[0] += 600
        done[choice.key] = result
    measuring.search({}, write)
    assert went[:2] == [False, True] and not measuring.layer_by_layer and placed[0] == 'cpu' and {'cpu', 'cpu:0'} == set(placed)
    out = capsys.readouterr().out
    assert f'1 of {count} starts after 10.0 minutes, at most {10 * (count - 2)} more' in out        # none begins at the last block
    # The first start was measured before.
    earlier, clock[0] = dict([next(iter(done.items()))]), 0.0
    measuring.search(earlier, write)
    lines = [line for line in capsys.readouterr().out.splitlines() if 'segments from' in line]
    assert lines[0].endswith('after 0.0 minutes') and lines[1].endswith(f'after 10.0 minutes, at most {10 * (count - 3)} more')
    # One that had measured a part of the first block's segments: the short rest is not what a whole block takes.
    measuring.options['ranks'], clock[0] = [0, 1], 0.0
    earlier = {key: result for key, result in done.items() if key == next(iter(done))}
    measuring.search(earlier, write)
    lines = [line for line in capsys.readouterr().out.splitlines() if 'segments from' in line]
    assert lines[0].endswith(f'after 10.0 minutes, at most {20 * (count - 2)} more')
    clock[0] = 0.0
    measuring.search({}, write)
    assert f'1 of {count} starts after 20.0 minutes, at most {20 * (count - 2)} more' in capsys.readouterr().out
    # What is left are the others: of rank 0 all were measured. Those that cannot be made take no time.
    made, clock[0] = measuring.looped, 0.0
    measuring.search({key: result for key, result in done.items() if key.endswith(':r0')}, write)
    assert f'1 of {count} starts after 10.0 minutes, at most {10 * (count - 2)} more' in capsys.readouterr().out

    def of_one_rank(plan, matrices=None):
        if any(e.rank for executions in plan.stacks.values() for e in executions):
            raise ValueError('no such model')
        return made(plan, matrices)
    monkeypatch.setattr(measuring, 'looped', of_one_rank)
    clock[0] = 0.0
    measuring.search({}, lambda choice, result: result['error'] is None or write(choice, result))
    assert f'1 of {count} starts after 10.0 minutes, at most {20 * (count - 2)} more' in capsys.readouterr().out
    monkeypatch.setattr(measuring, 'looped', made)
    # The starts are shared out.
    begun = []
    monkeypatch.setattr(measure, '_in_turn', lambda count, turn: [n for n in range(count) if n % 2])
    measuring.search({}, lambda choice, result: begun.append(choice.first))
    assert set(begun) == {n for n in range(count - 1) if n % 2}


@pytest.mark.parametrize('change', [{'pixel': {'enabled': False}}, {'dual_depth': 0}, {'pixel': {'enabled': False}, 'dual_depth': 0}],
                         ids=['no pixels', 'no double', 'one kind'])
def test_a_model_without_one_of_its_kinds_of_blocks(change, one_process, monkeypatch):
    M.as_in_training('cpu')
    import models.iris  # noqa: F401 (puts iris3b on the path)
    import iris3b.config as iris_config
    original = iris_config.inference_config

    def changed(raw):
        for key, value in change.items():
            raw['model'][key] = {**raw['model'].get(key, {}), **value} if isinstance(value, dict) else value
        return original(raw)
    monkeypatch.setattr(iris_config, 'inference_config', changed)
    pipe = (net := M.build_net('iris')).pipe
    with torch.no_grad():       # its last layer starts at zero
        for p in pipe.transformer.parameters():
            p.add_(0.01 * torch.randn_like(p))
    options = {**measure.OPTIONS, 'levels': [0.5], 'samples': 1, 'lengths': [2], 'limit': float('inf')}
    measuring = measure.Measuring({'model': {'type': 'iris'}}, pipe, options, [(net.inputs, (torch.zeros(1),))], torch.device('cpu'))
    assert len(measuring.counts) == 3 - len(change)
    found = {}
    measuring.search({}, lambda choice, result: found.__setitem__(choice, result))
    assert {c.stack for c, r in found.items() if r['error'] is not None and r['error'] > 0} == set(measuring.counts)


def failing_worker(rank, init_file, out_dir):
    import torch.distributed as dist
    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=2)
    done = []

    def job(n):
        if rank == 1:
            raise RuntimeError('boom')
        while not measure._store().add(measure._FAILED, 0):
            time.sleep(0.01)
        done.append(n)
    # A rank that fails before it asks for its first piece of work meets the others all the same.
    turn = measure._turn()
    error = None
    try:
        if rank == 1:
            raise OSError('no space left')
        for n in measure._in_turn(50, turn):
            job(n)
    except Exception as e:
        error = measure._failed(e)
    try:
        measure._meet(error)
    except Exception as e:
        with open(f'{out_dir}/{rank}.json', 'w') as f:
            json.dump([str(e), len(done)], f)


def test_a_rank_that_fails_stops_the_others(tmp_path):
    torch.multiprocessing.spawn(failing_worker, args=(str(tmp_path / 'init'), str(tmp_path)), nprocs=2)
    found = [json.loads((tmp_path / f'{r}.json').read_text()) for r in range(2)]
    assert all('no space left' in text for text, _ in found) and found[0][1] <= 1


def test_the_weights_are_loaded_plain(capsys):
    config = {'model': {'type': 'wan', 'dtype': 'bfloat16', 'transformer_dtype': 'float8'}, 'adapter': {'type': 'lora'}}
    measure.prepare_config(config)
    assert config == {'model': {'type': 'wan', 'dtype': 'bfloat16'}, 'pipeline_stages': 1} and 'model.transformer_dtype' in capsys.readouterr().out


def test_a_model_that_cannot_loop_says_so():
    with pytest.raises(SystemExit, match='sdxl cannot be looped'):
        measure.prepare_config({'model': {'type': 'sdxl'}})


def test_trained_files_and_tables_are_compared_with_the_original(tmp_path):
    """A file is loaded over the original's weights; what is measured after it must not notice."""
    table = {'keep': [0, 2], 'segments': [{'blocks': 0, 'times': 2, 'rank': 4}]}
    launch(tmp_path / 'run', {'loop': table, 'data': 'plain', 'optimizer': {'type': 'adamw', 'lr': 3e-3}, 'save_dtype': 'float32'})
    [run] = (tmp_path / 'run/out').iterdir()
    [file] = (run / 'epoch1').glob('*.safetensors')
    launch(tmp_path / 'still', {'loop': table, 'data': 'plain', 'optimizer': {'type': 'adamw', 'lr': 0.0}, 'save_dtype': 'float32'})
    [run] = (tmp_path / 'still/out').iterdir()
    [untrained] = (run / 'epoch1').glob('*.safetensors')
    (tmp_path / 'loop.toml').write_text(toml.dumps({'loop': {**table, 'train': 'looped'}}))
    results, text = measured(tmp_path, {**QUICK, 'search': False, 'tables': [str(tmp_path / 'loop.toml')],
                                        'files': [str(file), str(untrained), str(file)]}, data='plain')
    [before], (trained, same, again) = results['tables'], results['files']
    assert not results['plans'] and not results['segments'] and before['size'] < 1
    # A model saved without a step of training is the one the table makes.
    assert same['error'] == pytest.approx(before['error'], rel=1e-3) and same['size'] == before['size']
    assert trained['error'] == again['error'] != same['error']
    assert '[loop] tables:' in text and 'Looped models:' in text and str(file) in text
