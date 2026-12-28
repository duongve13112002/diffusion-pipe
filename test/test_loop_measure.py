"""The tool that finds the blocks to loop: utils/loop/search.py, utils/loop/measure.py and tools/loop_measure.py."""
import itertools
import json
import os
import random
import shutil
import subprocess
import types
import warnings

import pytest
import toml
import torch

from test.test_loop_convert import NETS, model_type
from test.test_train_end_to_end import launch, start
from tools import loop_measure as tool
from tools import training_speed_models as M
from utils.loop import convert as C
from utils.loop import measure
from utils.loop.config import parse
from utils.loop.plan import stack_executions
from utils.loop.search import Choice, combine, loop_table, toml_of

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


@pytest.fixture
def one_process(monkeypatch):
    monkeypatch.setattr(measure, 'dist', types.SimpleNamespace(get_rank=lambda: 0, get_world_size=lambda: 1))
    monkeypatch.setattr(measure, 'is_main_process', lambda: True)


@pytest.mark.parametrize('name', NETS)
def test_every_model_is_measured(name, one_process):
    """The error of each segment, which starts at the segment's own layer, is that of the whole looped model; the original is left as it was."""
    M.as_in_training('cpu')
    net, kind = M.build_net(name), model_type(name)
    pipe = net.pipe
    pipe.get_loss_fn = lambda: lambda output, label: measure.output_of(output).float().square().mean()
    probes = [(net.inputs, (torch.zeros(1),))]
    options = {**measure.OPTIONS, 'levels': [0.5], 'samples': 1, 'lengths': [2], 'ranks': [0, 2], 'limit': float('inf')}
    before = [(p, p.detach().clone()) for root in C.roots_of(pipe, kind) for p in root.parameters()]
    measuring = measure.Measuring({'model': {'type': kind}}, pipe, options, probes, torch.device('cpu'))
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
    return json.loads((folder / 'result/results.json').read_text()), runs[0][1].read_text()


QUICK = {'samples': 2, 'final_samples': 3, 'levels': [0.3, 0.7], 'savings': [0.05, 0.1], 'limit': 10, 'ranks': [0, 4]}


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
    file = tmp_path / 'x/result/segments_0.jsonl'
    lines = file.read_text().splitlines()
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
                                  'model': {'type': 'moss_image'}, 'adapter': {'rank': 3}, 'optimizer': {'type': 'adamw', 'lr': 1e-5},
                                  'loop': {'train': 'looped', 'keep': '0'}}))
    plans = [{'size': size, 'error': error, 'table': {'keep': f'0-{i}', 'segments': [{'blocks': 0, 'times': 2, 'rank': 0}]}}
             for i, (size, error) in enumerate([(0.9, 0.01), (0.8, 0.02), (0.85, 0.5), (0.7, 0.03), (0.6, 0.1), (0.5, 0.2)])]
    started = []

    def run(command):
        arguments = command[command.index('--deepspeed') + 1:]
        given = dict(zip(arguments[::2], arguments[1::2]))
        started.append(given)
        if '--loop_measure' in given:
            options = measure.read_options(given['--loop_measure'])
            with open(os.path.join(options['out'], 'results.json'), 'w') as f:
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
        assert t['loop']['train'] == 'looped' and t['max_steps'] == t['save_every_n_steps'] == 7 and 'adapter' not in t
        assert not {'save_every_n_epochs', 'checkpoint_every_n_minutes'} & set(t) and t['optimizer'] == {'type': 'adamw', 'lr': 1e-5}
    last = measure.read_options(started[-1]['--loop_measure'])
    assert not last['search'] and len(last['files']) == len(last['tables']) == 3 and all(os.path.isfile(f) for f in last['files'])
    assert measure._table_of(last['tables'][1]) == plans[3]['table']
    assert not list(tmp_path.glob('out/trials/*/run/*/global_step*'))
    # Trials that finished are not trained again.
    tool.main(arguments)
    assert len(started) == 7


@pytest.mark.parametrize('arguments', [['--levels', '0,1'], ['--savings', '2'], ['--lengths', '1'], ['--samples', '0'], ['--no-search'],
                                       ['--ranks', 'a']])
def test_what_the_tool_refuses(arguments, tmp_path, capsys):
    with pytest.raises(SystemExit):
        tool.main(['--config', 'x', '--out', str(tmp_path), '--num_gpus', '1', *arguments])
    assert 'error:' in capsys.readouterr().err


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
