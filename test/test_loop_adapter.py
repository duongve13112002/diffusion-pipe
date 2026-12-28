"""Adapters on a looped model ([loop] path): their files name the blocks as the looped model's file does, and the ComfyUI node puts
them where the training had them."""

import dataclasses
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
from utils.adapter_merge import parse_merge_adapters
from utils.dora import saved_key, saved_value
from utils.loop import convert as C
from utils.loop import files
from utils.loop.plan import LoopPlan
from utils.oplora import OPLoRAProjector

# alpha = rank, as train.py sets it: the files do not say it.
LORA = {'type': 'lora', 'rank': 2, 'alpha': 2, 'dropout': 0.0, 'dtype': torch.float32}
DORA = {**LORA, 'use_dora': True}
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


@pytest.mark.parametrize('name, adapter', [*((n, LORA) for n in NETS), ('z_image', DORA), ('cosmos', DORA)],
                         ids=[*NETS, 'z_image-dora', 'cosmos-dora'])
def test_an_adapter_is_named_by_the_passes_and_loads_again(name, adapter, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    net, pipe, plan, kind = looped(name, dict(adapter))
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
        pipe.save_adapter(tmp_path, {saved_key(n): saved_value(n, t) for n, t in saved.items()})
    files.write_plan(tmp_path, plan)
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
@pytest.mark.parametrize('adapter, expanded', [(LORA, False), (LOKR, False), (LORA, True), (DORA, True)], ids=['lora', 'lokr', 'lora-expanded', 'dora-expanded'])
@pytest.mark.parametrize('name', OF_COMFYUI)
def test_the_node_puts_it_where_the_training_had_it(name, adapter, expanded, tmp_path):
    original = with_blocks(M.build_net(name).pipe.diffusion_model, mixed_plan(M.build_net(name).pipe, model_type(name)))
    net, pipe, plan, kind = looped(name, dict(adapter))
    weights = trained(pipe, kind)
    for p in weights.values():
        torch.nn.init.normal_(p, std=0.05)
    with torch.no_grad():
        reference = run(net, pipe.to_layers())
    if adapter.get('use_dora'):
        # README.md: ComfyUI measures the norm of a row without the LoRA on it, PEFT with it.
        with torch.no_grad():
            for m in pipe.lora_model.modules():
                if hasattr(m, 'lora_A') and len(m.lora_A):
                    whole = m.get_base_layer().weight.float()
                    m.lora_magnitude_vector['default'].weight.mul_(whole.norm(dim=1) / (whole + m.get_delta_weight('default').float()).norm(dim=1))
    # As the saver and save_adapter do.
    pipe.save_adapter(tmp_path, {saved_key(n): saved_value(n, p.detach().clone().contiguous()) for n, p in weights.items()})
    tensors, places = pipe.file
    patcher = loader.build(in_small(original, plan, dict), dict, unrolled(tensors, plan, places), plan, places, expanded, CPU, CPU)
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


def adapter_tensors(pipe, kind):
    return {(s.name, i, n.replace('.base.', '.')): p for s in C.stacks_of(kind) for i, block in enumerate(s.get(pipe))
            for n, p in block.named_parameters() if p.requires_grad and 'lora_' in n}


@pytest.mark.parametrize('name', NETS)
def test_an_adapter_of_the_original_goes_to_the_passes_of_its_blocks(name, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    net, kind = M.build_net(name), model_type(name)
    net.pipe.config = {**getattr(net.pipe, 'config', {}), 'adapter': dict(LORA)}
    net.pipe.configure_adapter(dict(LORA))
    original = adapter_tensors(net.pipe, kind)
    for p in original.values():
        torch.nn.init.normal_(p, std=0.05)
    saved = {n: p.detach().clone() for n, p in trained(net.pipe, kind).items()}
    if name in ('flux', 'sd3', 'auraflow'):
        safetensors.torch.save_file({f'transformer.{n}': t for n, t in saved.items()}, tmp_path / 'adapter_model.safetensors')
    else:
        net.pipe.save_adapter(tmp_path, saved)
    _, pipe, plan, _ = looped(name, None if name == 'flux' else dict(LORA))
    if name == 'flux':
        pipe.config['adapter'] = {**LORA, 'init_from_existing': str(tmp_path)}
    pipe.load_adapter_weights(str(tmp_path))
    got = adapter_tensors(pipe, kind)
    assert got and 'taken for an adapter of the original' in capsys.readouterr().out
    for (stack, i, rest), p in got.items():
        assert torch.equal(p, original[stack, plan.stacks[stack][i].position, rest].to(p.dtype)), (stack, i, rest)


def test_an_adapter_knows_the_model_it_is_of(tmp_path):
    _, pipe, plan, kind = looped('z_image', dict(LORA))
    weights = trained(pipe, kind)
    of_the_original = {n: p.detach().clone() for n, p in weights.items()
                       if (found := re.match(r'layers\.(\d+)', n)) is None or int(found[1]) < plan.counts['layers']}
    few = dataclasses.replace(plan.stacks['layers'][0], block=0, source=0, until=0, turns=2)
    shorter = LoopPlan('z_image', plan.counts, {'layers': [few, dataclasses.replace(few, turn=1)]}, True)
    net = M.build_net('z_image')
    C.convert(net.pipe, shorter)
    net.pipe.configure_adapter(dict(LORA))
    # The blocks that are gone take their part along; a name of nowhere is a mistake.
    net.pipe.load_adapter_state_dict_into(net.pipe.diffusion_model, of_the_original, tmp_path / 'a.safetensors')
    with pytest.raises(RuntimeError, match='1 weights that nothing in the looped model takes'):
        net.pipe.load_adapter_state_dict_into(net.pipe.diffusion_model, {**of_the_original, 'other.lora_A.weight': torch.zeros(1)}, tmp_path / 'a.safetensors')
    files.write_plan(tmp_path, plan)
    with pytest.raises(ValueError, match='of another looped model; the two differ in the blocks'):
        net.pipe.load_adapter_state_dict_into(net.pipe.diffusion_model, of_the_original, tmp_path / 'a.safetensors')
    ordinary = M.build_net('z_image').pipe
    ordinary.configure_adapter(dict(LORA))
    with pytest.raises(ValueError, match='of a looped model .* Name that model in'):
        ordinary.load_adapter_state_dict_into(ordinary.diffusion_model, of_the_original, tmp_path / 'a.safetensors')
    (tmp_path / 'a.safetensors').touch()
    for path in (tmp_path, tmp_path / 'a.safetensors'):
        with pytest.raises(ValueError, match='would land in the wrong ones'):
            parse_merge_adapters([str(path)], must_exist=True)


def test_oplora_protects_the_matrix_a_pass_computes_with():
    _, pipe, *_ = looped('z_image', dict(LORA))
    projector = OPLoRAProjector.build(pipe.diffusion_model, 2, full_svd=True)
    seen = 0
    for entry in projector._entries:
        layer = pipe.diffusion_model.get_submodule(entry.name.removesuffix('.default'))
        parent = pipe.diffusion_model.get_submodule(entry.name.removesuffix('.default').rpartition('.')[0])
        whole = layer.base_layer.weight.float()
        if hasattr(parent, 'loop_up'):
            whole = whole + parent.loop_up.float() @ parent.loop_down.float()
            seen += 1
        u, _, vh = torch.linalg.svd(whole)
        assert (entry.u_k.T @ u[:, :2]).norm() == pytest.approx(2 ** 0.5, abs=1e-3)
        assert (entry.v_k.T @ vh[:2].T).norm() == pytest.approx(2 ** 0.5, abs=1e-3)
    assert seen


def test_frozen_matrices_can_stay_in_float8(tmp_path):
    net, pipe, plan, kind = looped('z_image', None)
    files.save(pipe, plan, tmp_path, {p.original_name: p.detach().clone() for p in pipe.diffusion_model.parameters()})
    small = M.build_net('z_image').pipe
    for block in small.diffusion_model.layers:
        for p in block.parameters():
            if p.ndim == 2:
                p.data = p.data.to(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match='needs plain weights'):
        C.convert(small, plan, start=False)
    C.convert(small, plan, start=False, trained=False)
    files.load(small, plan, tmp_path)
    types = {n.rpartition('.')[2]: p.dtype for n, p in small.diffusion_model.layers.named_parameters() if p.ndim == 2 or 'loop_' in n}
    assert types == {'weight': torch.float8_e4m3fn, 'loop_down': torch.bfloat16, 'loop_up': torch.bfloat16, 'loop_pass': types['loop_pass']}
    assert types['loop_pass'] is not torch.float8_e4m3fn
    for (name, p), q in zip(small.diffusion_model.layers.named_parameters(), pipe.diffusion_model.layers.parameters(), strict=True):
        assert torch.equal(p, q.to(p.dtype)), name
