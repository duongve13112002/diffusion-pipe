"""Beers' layers through DeepSpeed's PipelineEngine (two stages, gloo, CPU): every kind of batch (text to image, edit,
image understanding, plain text) trains a step, for a full fine-tune and for an adapter run (whose embeddings and patch
embedding are frozen), with and without activation checkpointing. What a stage boundary demands (a gradient for every
floating tensor, backward on every output of a stage) is what the single-process tests cannot see."""

import json
import os
import random
from functools import partial

import pytest
import torch
import torch.multiprocessing as mp

from test import beers_fixtures as fx

MODES = ['full', 'adapter', 'adapter_ckpt', 'adapter_ckpt_reentrant', 'full_ckpt']


def _worker(rank, world, init_file, out_dir, mode):
    import test.conftest  # noqa: F401  the CPU shims
    import deepspeed
    os.environ['LOCAL_RANK'] = str(rank)
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{init_file}', rank=rank,
                               world_size=world, verbose=False)
    from utils.dataset import split_batch
    from utils.patches import apply_patches
    from utils.pipeline import ManualPipelineModule
    apply_patches()
    monkeypatch = pytest.MonkeyPatch()
    import models.base
    from models import beers
    for module in (beers, models.base):
        monkeypatch.setattr(module, 'is_main_process', lambda *a, **k: rank == 0)
    pipe = fx.make_pipeline(os.path.join(out_dir, 'ckpt'), monkeypatch, text_loss=True)
    pipe.config['pipeline_stages'] = world
    if mode.startswith('adapter'):
        pipe.config['adapter'] = {'type': 'lora', 'rank': 4, 'alpha': 4, 'dropout': 0.0, 'dtype': torch.float32}
        pipe.configure_adapter(dict(pipe.config['adapter']))
    layers = pipe.to_layers()
    options = {}
    if 'ckpt' in mode:
        reentrant = 'reentrant' in mode
        options = dict(activation_checkpoint_interval=1, checkpointable_layers=pipe.checkpointable_layers,
                       activation_checkpoint_func=partial(torch.utils.checkpoint.checkpoint, use_reentrant=reentrant),
                       mark_first_stage_inputs=reentrant)
    module = ManualPipelineModule(layers=layers, num_stages=world, partition_method='uniform',
                                  loss_fn=pipe.get_loss_fn(), dynamic_shape=True, **options)
    params = [p for p in module.parameters() if p.requires_grad]
    engine, *_ = deepspeed.initialize(
        model=module, model_parameters=params, optimizer=torch.optim.SGD(params, lr=1e-3),
        config={'train_micro_batch_size_per_gpu': 2, 'gradient_accumulation_steps': 1, 'gradient_clipping': 0.0,
                'steps_per_print': 10 ** 9})
    engine._support_torch_style_backward = True

    g = torch.Generator().manual_seed(1)

    def image(*shape):
        return torch.randint(0, 255, shape, dtype=torch.uint8, generator=g)

    fragments = [('image', None, False), ('text', 'q', False), ('text', 'a', True)]
    pictures, refs = image(2, 3, 64, 96), image(2, 3, 32, 64)
    kinds = {
        't2i': {'latents': pictures, 'caption': ['one', 'two words'], 'mask': None},
        'edit': {'latents': pictures, 'caption': ['edit it', 'again'], 'mask': None,
                 'control_latents': [refs[0], refs[1]]},
        'conversation': {'caption': ['', ''], 'mask': None, 'conversation': [
            {'fragments': fragments, 'images': [image(3, 64, 64)], 'sizes': [(64, 64)]}] * 2},
        'text': {'caption': ['', ''], 'mask': None, 'conversation': [{'text': 'hello world text'}] * 2},
    }
    done = []
    for name, batch in kinds.items():
        random.seed(5)
        torch.manual_seed(5)
        features, label = pipe.prepare_inputs(batch)
        *targets, mask = label
        engine.train_batch(iter(split_batch((features, (*targets, mask)), 1)))
        done.append(name)
    with open(f'{out_dir}/{rank}.json', 'w') as f:
        json.dump(done, f)


@pytest.mark.parametrize('mode', MODES)
def test_every_kind_of_batch_trains_through_two_pipeline_stages(tmp_path, mode):
    fx.write_checkpoint(tmp_path / 'ckpt')
    mp.spawn(_worker, args=(2, str(tmp_path / 'init'), str(tmp_path), mode), nprocs=2)
    for rank in range(2):
        assert json.loads((tmp_path / f'{rank}.json').read_text()) == ['t2i', 'edit', 'conversation', 'text']
