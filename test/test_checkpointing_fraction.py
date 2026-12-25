"""activation_checkpointing_fraction: the last layers of each pipeline stage run without a checkpoint (utils/pipeline.py)."""

import os
from functools import partial

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.checkpoint import checkpoint

from utils.pipeline import ManualPipelineModule, apply_checkpointing_fraction_defaults
from utils.unsloth_utils import unsloth_checkpoint

KINDS = {'non-reentrant': partial(checkpoint, use_reentrant=False), 'reentrant': partial(checkpoint, use_reentrant=True),
         'unsloth': unsloth_checkpoint}


def config(value=None, **options):
    settings = {'pipeline_stages': 1, 'activation_checkpointing': True, **options}
    if value is not None:
        settings['activation_checkpointing_fraction'] = value
    apply_checkpointing_fraction_defaults(settings)
    return settings['activation_checkpointing_fraction']


def test_every_layer_is_checkpointed_without_the_key(capsys):
    assert config() == 1 and config(0.5, pipeline_stages=2) == 0.5 and config(0) == 0 and config(1) == 1
    assert capsys.readouterr().out == ''


@pytest.mark.parametrize('value', [-0.1, 1.5, True, '0.5', float('nan'), [0.5], {'a': 1}])
def test_a_wrong_value_is_refused_by_name(value):
    with pytest.raises(ValueError, match='activation_checkpointing_fraction must be a number from 0'):
        config(value)


def test_what_the_key_does_not_apply_to_is_named(capsys):
    config(activation_checkpointing=False)
    assert capsys.readouterr().out == ''
    config(0.5, activation_checkpointing=False)
    assert 'activation_checkpointing_fraction is ignored: activation_checkpointing is off' in capsys.readouterr().out
    released = dict(pipeline_stages=2, gradient_accumulation_steps=4, optimizer={'gradient_release': True})
    assert config(1.0, **released) == 1
    assert config(0.5, **{**released, 'gradient_accumulation_steps': 1}) == config(0.5, **{**released, 'pipeline_stages': 1}) == 0.5
    assert capsys.readouterr().out == ''
    assert config(0.5, **released) == 1
    assert 'activation_checkpointing_fraction is ignored with [optimizer] gradient_release' in capsys.readouterr().out
    for fraction in ({}, {'activation_checkpointing_fraction': 0.5}):
        made = {'activation_checkpointing': False, **fraction, **released}
        apply_checkpointing_fraction_defaults(made)
        assert made['activation_checkpointing'] is True and made['activation_checkpointing_fraction'] == 1
    assert 'activation_checkpointing = false is ignored with [optimizer] gradient_release' in capsys.readouterr().out


def test_train_py_checks_the_key_after_zero_and_hands_it_to_the_module():
    from pathlib import Path
    source = (Path(__file__).resolve().parent.parent / 'train.py').read_text()
    assert source.index('zero_engine.apply_zero_config_defaults(config)') < source.index('    apply_checkpointing_fraction_defaults(config)')
    assert "'checkpoint_fraction': config['activation_checkpointing_fraction']," in source


@pytest.fixture(scope='module')
def one_rank(tmp_path_factory):
    import deepspeed
    import deepspeed.comm
    os.environ['LOCAL_RANK'] = '0'
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{tmp_path_factory.mktemp("group")}/init', rank=0,
                               world_size=1, verbose=False)
    with pytest.MonkeyPatch.context() as patch:
        # The several groups every module makes, each with threads of its own, are all this one rank.
        patch.setattr(deepspeed.comm, 'new_group', lambda *args, **kwargs: dist.group.WORLD)
        yield
    dist.destroy_process_group()
    # DeepSpeed would still ask the group that is gone, in every later test of this process.
    deepspeed.comm.comm.cdb = None


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.runs = 0

    def forward(self, x):
        self.runs += 1
        return x + torch.tanh(self.lin(x))


class Other(Block):
    pass


def module_of(layers, fraction, kind='non-reentrant', interval=1):
    pipe = ManualPipelineModule(layers=layers, num_stages=1, activation_checkpoint_interval=interval, activation_checkpoint_func=KINDS[kind],
                                checkpointable_layers=['Block'], **({} if fraction is None else {'checkpoint_fraction': fraction}),
                                mark_first_stage_inputs=kind != 'non-reentrant')
    pipe._precompute_checkpointable_values()
    return pipe


@pytest.mark.parametrize('fraction, kept', [(None, 5), (1, 5), (0.81, 5), (0.8, 4), (0.5, 3), (0.2, 1), (0.01, 1), (0, 0)])
def test_the_first_blocks_stay_checkpointed(one_rank, capsys, fraction, kept):
    layers = [Other(), Block(), Block(), Other(), Block(), Block(), Block(), Other()]
    pipe = module_of(layers, fraction)
    blocks = [1, 2, 4, 5, 6]
    assert [i for i, flag in enumerate(pipe.is_checkpointable_results) if flag] == blocks[:kept]
    out = capsys.readouterr().out
    if kept == 5:
        assert 'Activation checkpointing' not in out
    else:
        assert f'stage 0 recomputes {kept} of its 5 checkpointable layers; the last {5 - kept} (from layer {blocks[kept]})' in out
    # DeepSpeed asks again (set_checkpoint_interval): neither another cut nor another line.
    pipe._precompute_checkpointable_values()
    assert sum(pipe.is_checkpointable_results) == kept and 'Activation' not in capsys.readouterr().out
    pipe.set_checkpoint_interval(0)
    pipe.set_checkpoint_interval(1)
    assert sum(pipe.is_checkpointable_results) == kept


def test_a_rounding_error_checkpoints_no_layer_more(one_rank):
    assert 0.28 * 25 > 7
    assert sum(module_of([Block() for _ in range(25)], 0.28).is_checkpointable_results) == 7


def test_a_stage_without_a_checkpointable_layer(one_rank, capsys):
    assert not any(module_of([Other(), Other()], 0.5).is_checkpointable_results)
    assert 'Activation checkpointing' not in capsys.readouterr().out


@pytest.mark.parametrize('kind', KINDS)
def test_a_block_without_a_checkpoint_runs_once_and_trains_the_same(one_rank, kind):
    torch.manual_seed(0)
    layers = [Block() for _ in range(4)]
    grads = {}
    for fraction in (1, 0.5, 0):
        for layer in layers:
            layer.runs = 0
        pipe = module_of(layers, fraction, kind)
        pipe.zero_grad()
        pipe(torch.arange(12.0).view(3, 4) / 10).square().sum().backward()
        grads[fraction] = [p.grad.clone() for p in pipe.parameters()]
        assert [layer.runs for layer in layers] == {1: [2, 2, 2, 2], 0.5: [2, 2, 1, 1], 0: [1, 1, 1, 1]}[fraction]
    for fraction in (0.5, 0):
        assert all(torch.equal(a, b) and a.any() for a, b in zip(grads[fraction], grads[1], strict=True))
