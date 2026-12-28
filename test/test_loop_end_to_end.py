"""Whole [loop] runs of train.py with a tiny MOSS-Image on the CPU (train_tiny_moss.py): the run that makes the looped model, its
resume, and the runs that go on from its file with what the repo has."""

import json

import pytest
import safetensors
import safetensors.torch
import torch

from test.test_rl_run import options as rl_options
from test.test_train_end_to_end import PREVIEW_RUN, PREVIEWS, launch, previews, steps

LOOP = {'segments': [{'blocks': 0, 'times': 2, 'rank': 4}, {'blocks': 2, 'times': 2, 'rank': 0}]}
LORA = {'adapter': {'type': 'lora', 'rank': 4, 'dtype': 'float32'}}
TEACHER = {'teacher': {'loss_weight': 0.5, 'references': True}}
STAGES = {'pipeline_stages': 2}


def saved(folder, name='epoch1'):
    [run] = (folder / 'out').iterdir()
    [file] = (run / name).glob('*.safetensors')
    return file


@pytest.fixture(scope='module')
def looped(tmp_path_factory):
    """(the folder of a run that made a looped model, what it wrote)"""
    folder = tmp_path_factory.mktemp('loop') / 'run'
    return folder, launch(folder, {'loop': LOOP})[0]


def test_the_run_distils_and_saves_the_plan_with_the_model(looped):
    folder, text = looped
    lines = steps(text)
    assert [line['step'] for line in lines] == list(range(1, 9))
    # With and without reference images: the original is the teacher of both.
    assert all(line['loop_feature_loss'] > 0 and 'distill_loss' in line for line in lines)
    with safetensors.safe_open(saved(folder), framework='pt') as f:
        plan, names = json.loads(f.metadata()['loop']), set(f.keys())
    assert [(e['source'], e['rank']) for e in plan['stacks']['layers']['executions']] == [(0, 4), (0, 4), (1, 0), (2, 0), (2, 0)]
    # Block 0's matrices once, its norms and LoRAs for both passes; block 2 once.
    assert 'layers.0.mlp.0.weight' in names or any(n.startswith('layers.0.') and n.endswith('.weight') for n in names)
    shared = {n.removeprefix('layers.1.').replace('loop_down', 'weight') for n in names if n.startswith('layers.1.') and n.endswith('loop_down')}
    assert shared and not any(f'layers.1.{n}' in names for n in shared) and all(f'layers.0.{n}' in names for n in shared)
    assert {n for n in names if n.startswith('layers.4.')} == {'layers.4.loop_embedding.loop_pass'}


def test_a_resumed_run_goes_on_and_another_plan_is_refused(looped):
    folder, text = looped
    second = steps(launch(folder, {'loop': LOOP, 'epochs': 2}, '--resume_from_checkpoint')[0])
    assert [line['step'] for line in second] == list(range(9, 17))
    assert second[0]['loss'] < steps(text)[0]['loss']
    with pytest.raises(AssertionError, match='is of another looped model than this config makes'):
        launch(folder, {'loop': {'segments': [{'blocks': 1, 'times': 2, 'rank': 4}]}, 'epochs': 3}, '--resume_from_checkpoint')
    with pytest.raises(AssertionError, match='is of a run with .loop., and this config is without it'):
        launch(folder, {'epochs': 3}, '--resume_from_checkpoint')


def test_stages_and_zero_make_the_steps_of_replicas(tmp_path):
    """Two replicas, the same with ZeRO-3, and one replica over two stages draw different noise; the first two do not."""
    runs = {name: steps(launch(tmp_path / name, {'loop': LOOP, 'data': 'plain', **keys}, ranks=2)[0])
            for name, keys in (('replicas', {}), ('zero2', {'zero': {'stage': 2}}), ('zero3', {'zero': {'stage': 3}}), ('stages', STAGES))}
    for name in ('zero2', 'zero3'):
        for one, other in zip(runs['replicas'], runs[name], strict=True):
            assert one['loss'] == pytest.approx(other['loss'], rel=2e-2), name
    assert len(runs['stages']) == 4 and all(line['loop_feature_loss'] > 0 for line in runs['stages'])


AFTER = {
    'a full run without a teacher': ({'data': 'plain'}, 1),
    'a teacher that leaves references out': ({'teacher': {'loss_weight': 0.5}}, 1),
    'a lora with a teacher on two stages': ({**LORA, **TEACHER, **STAGES}, 2),
    'a lora in fp8': ({**LORA, 'fp8_training': {}, 'data': 'plain'}, 1),
    'prodigy on two stages': ({**STAGES, 'data': 'plain', 'optimizer': {'type': 'Prodigy', 'lr': 1.0}}, 2),
    'rewards': ({**rl_options('nft', 1)}, 1),
}


@pytest.mark.parametrize('kind', AFTER)
def test_a_looped_model_trains_on(looped, tmp_path, kind):
    options, ranks = AFTER[kind]
    [text, *_] = launch(tmp_path / 'run', {**options, 'loop': {'path': str(saved(looped[0]))}}, ranks=ranks)
    assert steps(text) and 'layers: 3 blocks in the original, 3 kept, 5 executions: (0) x2 rank 4, 1, (2) x2' in text


def test_a_run_from_the_file_starts_with_its_weights_and_previews_it(looped, tmp_path):
    file = saved(looped[0])
    options = {**PREVIEW_RUN, 'preview': PREVIEWS, 'loop': {'path': str(file)}, 'save_dtype': 'float32', 'optimizer': {'type': 'adamw', 'lr': 0.0}}
    [text] = launch(tmp_path / 'run', options)
    before, after = safetensors.torch.load_file(file), safetensors.torch.load_file(saved(tmp_path / 'run'))
    assert before.keys() == after.keys()
    assert all(torch.equal(before[k].float(), after[k].float()) for k in before)
    assert sorted(previews(tmp_path / 'run')) and 'TRAINED TO THE END' in text
