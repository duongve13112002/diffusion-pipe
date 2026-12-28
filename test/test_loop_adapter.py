"""Adapters on a looped model ([loop] path): their files name the blocks as the looped model's file does, and the ComfyUI node puts
them where the training had them."""

import json
import re

import pytest
import safetensors.torch
import torch

from test.test_comfy_equivalence import pytorch_attention
from test.test_loop_convert import (
    NETS,
    model_type,
    run,
    training_attention,
)
from test.test_loop_files import disturb, mixed_plan
from test.test_loop_node import (
    CPU,
    OF_COMFYUI,
    file_of,
    in_small,
    unrolled,
    with_blocks,
)
from tools import training_speed_models as M
from tools.comfyui_looped import loader, lora
from utils.loop import convert as C

# alpha = rank, as train.py sets it: the files do not say it.
LORA = {'type': 'lora', 'rank': 2, 'alpha': 2, 'dropout': 0.0, 'dtype': torch.float32}
LOKR = {'type': 'lokr', 'rank': 2, 'alpha': 2, 'rank_dropout': 0.0, 'decompose_factor': -1, 'dtype': torch.float32}


@pytest.fixture(autouse=True)
def one_process(monkeypatch):
    monkeypatch.setattr('models.base.is_main_process', lambda: True)


def looped(name, adapter):
    net, kind = M.build_net(name), model_type(name)
    pipe = net.pipe
    plan = mixed_plan(pipe, kind)
    C.convert(pipe, plan)
    disturb(pipe, kind)
    pipe.file = file_of(pipe, plan)
    pipe.config = {**getattr(pipe, 'config', {}), 'adapter': adapter}
    if adapter is None:
        return net, pipe, plan, kind
    pipe.configure_adapter(adapter)
    C.number_by_original(pipe, plan)
    return net, pipe, plan, kind


def trained(pipe, kind):
    """{name in the file: the adapter's Parameter}, as utils/saver.py names them."""
    return {p.original_name.replace('.default', ''): p for root in {id(getattr(pipe, s.root)): getattr(pipe, s.root) for s in C.stacks_of(kind)}.values()
            for p in root.parameters() if p.requires_grad and ('lora' in p.original_name or 'lokr' in p.original_name)}


@pytest.mark.parametrize('name', NETS)
def test_an_adapter_is_named_by_the_passes_and_loads_again(name, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    net, pipe, _, kind = looped(name, dict(LORA))
    weights = trained(pipe, kind)
    assert weights and not [n for n in weights if '.base' in n or 'loop_' in n]
    for p in weights.values():
        torch.nn.init.normal_(p, std=0.05)
    with torch.no_grad():
        reference = run(net, pipe.to_layers())
    saved = {n: p.detach().clone() for n, p in weights.items()}
    for p in weights.values():
        torch.nn.init.zeros_(p)
    if name in ('flux', 'sd3', 'auraflow'):      # save_adapter is a method of the diffusers pipeline
        safetensors.torch.save_file({f'transformer.{n}': t for n, t in saved.items()}, tmp_path / 'adapter_model.safetensors')
    else:
        pipe.save_adapter(tmp_path, saved)
    if name == 'flux':      # loading makes the adapter too
        net, pipe, *_ = looped(name, None)
        pipe.config['adapter'] = {**LORA, 'init_from_existing': str(tmp_path)}
    pipe.load_adapter_weights(str(tmp_path))
    with torch.no_grad():
        assert torch.equal(run(net, pipe.to_layers()), reference)


def test_what_adapter_config_says(tmp_path):
    exclude = r'layers\.\d+\.proj\.[kv]'
    _, pipe, _, kind = looped('moss_image', {**LORA, 'exclude_modules': exclude})
    every = looped('moss_image', dict(LORA))[1]
    pipe.peft_config.save_pretrained(tmp_path)
    config = json.loads((tmp_path / 'adapter_config.json').read_text())
    names, more = trained(pipe, kind), trained(every, kind)
    assert set(names) == {n for n in more if not re.fullmatch(exclude, n[:n.index('.lora_')])} and len(names) < len(more)
    assert config['exclude_modules'] == exclude and set(config['target_modules']) == {n[:n.index('.lora_')] for n in names}


def test_the_rates_of_moss_go_by_the_original_block():
    _, pipe, plan, kind = looped('moss_image', dict(LORA))
    positions = [e.position for e in plan.stacks['layers']]
    for name, p in trained(pipe, kind).items():
        _, number, rest = p.original_name.split('.', 2)
        assert p.loop_name == f'layers.{positions[int(number)]}.{rest}', name


# The pipeline adds the embedding of a pass outside of the block (see test_loop_node.py).
@pytest.mark.parametrize('adapter', [LORA, LOKR], ids=['lora', 'lokr'])
@pytest.mark.parametrize('name', OF_COMFYUI)
def test_the_node_puts_it_where_the_training_had_it(name, adapter, tmp_path):
    original = with_blocks(M.build_net(name).pipe.diffusion_model, mixed_plan(M.build_net(name).pipe, model_type(name)))
    net, pipe, plan, kind = looped(name, dict(adapter))
    weights = trained(pipe, kind)
    for p in weights.values():
        torch.nn.init.normal_(p, std=0.05)
    with torch.no_grad():
        reference = run(net, pipe.to_layers())
    # As the saver and save_adapter do.
    pipe.save_adapter(tmp_path, {n: p.detach().clone().contiguous() for n, p in weights.items()})
    tensors, places = pipe.file
    patcher = loader.build(in_small(original, plan, dict), dict, unrolled(tensors, plan, places), plan, places, False, CPU, CPU)
    if kind == 'moss_image':
        for block in patcher.model.diffusion_model.layers:
            block._forward_pre_hooks.clear()
    patched, placed = lora.add_lora(patcher, safetensors.torch.load_file(tmp_path / 'adapter_model.safetensors'), 1.0)
    modules = {n[:n.index('.lo')] for n in weights}
    assert placed == len(modules)
    patched.patch_model(device_to=CPU)
    patched.inject_model()
    pipe.diffusion_model = pipe.transformer = patched.model.diffusion_model
    with torch.no_grad():
        out = run(net, pipe.to_layers())
    assert (out - reference).norm() <= (2e-2 if any(p.dtype == torch.bfloat16 for p in patched.model.parameters()) else 1e-4) * reference.norm()
