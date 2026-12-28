"""The ComfyUI nodes of tools/comfyui_looped: a looped model in ComfyUI's own networks computes what the training's does, with every
shared matrix in memory once."""

import copy
import dataclasses
import importlib
import json
import re
import sys
import types
import warnings

import comfy.ldm.modules.attention
import comfy.lora
import comfy.model_base
import comfy.model_detection
import comfy.model_patcher
import comfy.sample
import comfy.samplers
import comfy.sd
import comfy.utils
import pytest
import safetensors.torch
import torch
from torch import nn

from test import test_turbo_node as small
from test.test_comfy_equivalence import pytorch_attention, randomize  # noqa: F401
from test.test_loop_convert import (  # noqa: F401
    NETS,
    model_type,
    parameters,
    run,
    training_attention,
)
from test.test_loop_files import disturb, mixed_plan
from tools import training_speed_models as M
from tools.comfyui_looped import loader, looped, lora
from utils import minimax_h3_weights as h3_weights
from utils.loop import convert as C
from utils.loop import files as F
from utils.loop import stacks as S
from utils.loop.plan import LoopPlan, Segment, stack_executions

warnings.filterwarnings('ignore')
CPU = torch.device('cpu')
# Networks ComfyUI has not.
OURS = ('iris', 'beers')


def file_of(pipe, plan):
    """What utils/loop/files.py writes, without a file."""
    tensors = {p.original_name: p.detach().clone() for p in parameters(pipe, plan.model_type)}
    tensors.update({name: b.detach().clone() for name, b in F.buffers_of(pipe, plan).items() if name not in tensors})
    return tensors, F.places_of(pipe, plan)


def unrolled(tensors, plan, places):
    return looped.unroll(tensors, plan, {name: place['path'] for name, place in places.items()})


def bytes_of(module):
    return sum(p.nbytes for p in module.parameters())


@pytest.mark.parametrize('name', [n for n in M.MODELS if n != 'sdxl' and n not in OURS])
def test_every_model_is_recognised_at_its_real_size(name, monkeypatch):
    """Without weights: ComfyUI finds the model in the names and shapes of a looped file, builds as many blocks as run, and holds as many
    numbers as the file."""
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    pipe, kind = M.build_net(name, real=True, device='meta', whole=True).pipe, model_type(name)
    plan = mixed_plan(pipe, kind, rank=16)
    C.convert(pipe, plan, start=False)
    tensors, places = file_of(pipe, plan)
    metadata = None
    if kind == 'ltx2':
        names = ('cross_attention_adaln', 'apply_gated_attention', 'caption_proj_before_connector', 'caption_projection_first_linear')
        metadata = {'config': json.dumps({'transformer': {
            'num_layers': plan.counts['blocks'],    # of the original, as the released files have it
            **dict.fromkeys(names, True), 'caption_channels': 3840 * 49, 'connector_attention_head_dim': 128, 'connector_num_attention_heads': 32,
            'audio_connector_attention_head_dim': 64, 'audio_connector_num_attention_heads': 32, 'connector_num_layers': 8,
            'connector_apply_gated_attention': True}})}
    elif name == 'minimax_h3_image':
        final = pipe.diffusion_model.final_layer
        metadata = h3_weights.transformer_metadata(final.pdd_steps, pipe.diffusion_model.pdd_sigmas)
    weights = unrolled(tensors, plan, places)

    def built():
        config, rename = loader.detect(weights.weights, plan, metadata)
        config.set_inference_dtype(torch.bfloat16, None, device=CPU)
        with torch.device('meta'):
            return loader.build(config, rename, weights, plan, places, load_device=CPU, offload_device=CPU).model.diffusion_model
    network = built()
    assert len(network.loop_shared) and network.loop_plan is plan
    in_file = sum(t.numel() for t in tensors.values())
    held = {id(t): t.numel() for t in (*network.parameters(), *network.buffers())}
    # ComfyUI has not the context refiner of the Anima refiner. Small: a bias for a pass without a LoRA next to one with, the q, k and v of a Flux in one.
    refiner = sum(t.numel() for k, t in tensors.items() if name == 'anima_refiner' and k.startswith('context_refiner.'))
    assert sum(held.values()) == pytest.approx(in_file - refiner, rel=2e-3)
    if kind == 'ltx2':
        monkeypatch.delitem(loader.COUNTS, 'ltx2')
        with pytest.raises(ValueError, match='builds another ltx2'):    # fewer than the file has
            built()
        metadata['config'] = metadata['config'].replace(f'"num_layers": {plan.counts["blocks"]}', '"num_layers": 60')
        with pytest.raises(ValueError, match='blocks more than the file has'):
            built()


# {model type: ComfyUI's class for the model}, by which it knows the names in a LoRA's file.
CLASSES = {'flux': 'Flux', 'lumina_2': 'Lumina2', 'wan': 'WAN21', 'qwen_image': 'QwenImage', 'sd3': 'SD3', 'auraflow': 'AuraFlow',
           'hunyuan_video': 'HunyuanVideo', 'hunyuan_image': 'HunyuanImage21', 'hidream': 'HiDream', 'chroma': 'Chroma', 'ltx_video': 'LTXV',
           'cosmos_predict2': 'CosmosPredict2', 'cosmos': 'CosmosVideo', 'omnigen2': 'Omnigen2'}


def in_small(network, plan, build, settings=None):
    """ComfyUI's network of a test instead of the one its detection would make."""
    class Model(getattr(comfy.model_base, CLASSES.get(plan.model_type, 'BaseModel'))):
        def __init__(self):
            nn.Module.__init__(self)
            self.diffusion_model, self.model_config = network, types.SimpleNamespace(unet_config=settings or {})
            self.current_patcher, self.device, self.manual_cast_dtype = None, CPU, None

        def load_model_weights(self, weights, prefix, assign):
            found = self.diffusion_model.load_state_dict(weights, strict=False, assign=assign)
            assert not found.unexpected_keys and not [k for k in found.missing_keys if 'pos_embed' not in k], found
    config = types.SimpleNamespace(process_unet_state_dict=build, get_model=lambda weights, prefix: Model())
    return config


def with_blocks(network, plan):
    """The network of a pipeline with ComfyUI's own classes, with as many blocks as the plan runs."""
    network = copy.deepcopy(network)
    pipe = types.SimpleNamespace(diffusion_model=network)
    for s in S.stacks_of(plan.model_type):
        blocks = s.get(pipe)
        s.put(pipe, [copy.deepcopy(blocks[0]) for _ in plan.stacks[s.name]])
    return network


OF_COMFYUI = [n for n in NETS if n not in OURS and all(s.root == 'diffusion_model' for s in S.stacks_of(model_type(n)))]


@pytest.mark.parametrize('expanded', [False, True])
@pytest.mark.parametrize('name', OF_COMFYUI)
def test_the_networks_the_pipelines_take_from_comfyui(name, expanded):
    """The node's network in the pipeline's place gives what the pipeline's looped model gives."""
    net, kind = M.build_net(name), model_type(name)
    pipe = net.pipe
    plan, original = mixed_plan(pipe, kind), pipe.diffusion_model
    # Before the conversion: without its hooks.
    network = with_blocks(original, plan)
    C.convert(pipe, plan)
    disturb(pipe, kind)
    with torch.no_grad():
        reference = run(net, pipe.to_layers())
    tensors, places = file_of(pipe, plan)
    recorded = hasattr(network, 'diffusion_graphs')
    if recorded and not expanded:
        network.diffusion_graphs = True     # as --fast diffusion_graphs has it
    config = in_small(network, plan, dict)
    built = loader.build(config, dict, unrolled(tensors, plan, places), plan, places, expanded, CPU, CPU).model.diffusion_model
    assert not recorded or built.diffusion_graphs is False
    if kind == 'moss_image':
        # Its pipeline adds the embedding itself, outside of the block; ComfyUI calls the block with the same argument.
        for block in built.layers:
            block._forward_pre_hooks.clear()
    pipe.diffusion_model = pipe.transformer = built
    with torch.no_grad():
        out = run(net, pipe.to_layers())
    assert (out - reference).norm() <= (2e-2 if any(p.dtype == torch.bfloat16 for p in built.parameters()) else 1e-5) * reference.norm()
    assert expanded == (len(getattr(built, 'loop_shared', ())) == 0)
    if not expanded:
        assert bytes_of(built) <= 1.02 * sum(t.nbytes for t in tensors.values())


def cosmos():
    from comfy.ldm.cosmos.model import GeneralDIT
    return GeneralDIT(max_img_h=16, max_img_w=16, max_frames=4, in_channels=16, out_channels=16, patch_spatial=2, patch_temporal=1,
                      block_config='FA-CA-MLP', model_channels=64, num_blocks=1, num_heads=2, crossattn_emb_channels=small.WIDTH,
                      pos_emb_cls='rope3d', block_x_format='THWBD', use_adaln_lora=True, adaln_lora_dim=16, extra_per_block_abs_pos_emb=True,
                      extra_per_block_abs_pos_emb_type='learnable', **small.OPS)


def flux():
    from comfy.ldm.flux.model import Flux
    # ComfyUI cuts the matrices of the single blocks for an MLP four times as wide.
    return Flux(in_channels=16, out_channels=16, patch_size=2, guidance_embed=True, txt_ids_dims=[], **{**small.FLUX_LIKE, 'mlp_ratio': 4.0}, **small.OPS)


# {model type: (the network, what its forward takes)} for the models whose pipeline has a network of its own.
OTHERS = {name: (make, shape, conditions) for name, (make, _, _, shape, conditions) in small.NETWORKS.items() if not name.startswith('sdxl')}
OTHERS['cosmos'] = (cosmos, small.CLIP, {})
LISTS = {
    'flux': {'double': 'double_blocks', 'single': 'single_blocks'}, 'chroma': {'double': 'double_blocks', 'single': 'single_blocks'},
    'sd3': {'blocks': 'joint_blocks'}, 'auraflow': {'double': 'double_layers', 'single': 'single_layers'},
    'hidream': {'double': 'double_stream_blocks', 'single': 'single_stream_blocks'},
    'lumina_2': {'layers': 'layers'}, 'omnigen2': {'layers': 'layers'}, 'qwen_image': {'blocks': 'transformer_blocks'},
    'hunyuan_image': {'double': 'double_blocks', 'single': 'single_blocks'},
    'hunyuan_video': {'double': 'double_blocks', 'single': 'single_blocks'},
    'ltx_video': {'blocks': 'transformer_blocks'}, 'wan': {'blocks': 'blocks'}, 'cosmos_predict2': {'blocks': 'blocks'},
    'cosmos': {'blocks': 'blocks'}}
BLOCKS = 4


class Case:
    """A small network of ComfyUI with BLOCKS blocks in each list, and its weights by the names the pipeline's file has."""

    def __init__(self, name, make=None):
        torch.manual_seed(0)
        usual, self.shape, self.conditions = OTHERS[name]
        make = make or (flux if name == 'flux' else usual)
        self.kind, self.lists = name, LISTS[name]
        self.stacks = {s.name: s for s in S.stacks_of(name)}
        self.make, self.one = make, make()
        self.original = randomize(self.sized(dict.fromkeys(self.lists, BLOCKS)))
        self.context = torch.randn(1, 7, small.WIDTH)
        if name == 'hidream':
            # A text layer for every block, each another.
            self.conditions = {**self.conditions, 'encoder_hidden_states_llama3': torch.randn(1, 2 * BLOCKS, 7, small.WIDTH)}

    def sized(self, counts):
        network = copy.deepcopy(self.one)
        for stack, path in self.lists.items():
            blocks = getattr(network, path)
            first = next(iter(blocks.values())) if isinstance(blocks, nn.ModuleDict) else blocks[0]
            new = [copy.deepcopy(first) for _ in range(counts[stack])]
            if self.kind == 'sd3':      # its last block is another
                new[-1] = copy.deepcopy(blocks[-1])
            setattr(network, path, nn.ModuleDict({f'block{i}': b for i, b in enumerate(new)}) if isinstance(blocks, nn.ModuleDict) else nn.ModuleList(new))
        total = sum(counts.values())
        if self.kind == 'chroma':
            network.params = dataclasses.replace(network.params, depth=counts['double'], depth_single_blocks=counts['single'])
        if self.kind == 'hidream':
            projections = network.caption_projection
            network.caption_projection = nn.ModuleList([copy.deepcopy(projections[0]) for _ in range(total + 1)])
            network.llama_layers = list(range(total)) if total == 2 * BLOCKS else [*range(2 * BLOCKS)]
        return network

    def renaming(self, counts):
        """{name in the pipeline's file: (name in ComfyUI, where in it)} for the diffusers names, None for the others."""
        n = {'flux': lambda: comfy.utils.flux_to_diffusers({'depth': counts['double'], 'depth_single_blocks': counts['single'], 'hidden_size': 64}),
             'auraflow': lambda: comfy.utils.auraflow_to_diffusers({'n_double_layers': counts['double'], 'n_layers': sum(counts.values())}),
             # As a checkpoint is made, where the depth is the number of blocks.
             'sd3': lambda: {**comfy.utils.mmdit_to_diffusers({'depth': 2, 'num_blocks': counts['blocks']}), **{
                 f'transformer_blocks.{i}.norm1_context.linear.{end}': (
                     f'joint_blocks.{i}.context_block.adaLN_modulation.1.{end}', None, *[comfy.utils.swap_scale_shift] * (i == counts['blocks'] - 1))
                 for i in range(counts['blocks']) for end in ('weight', 'bias')}}}
        return n[self.kind]() if self.kind in n else None

    def in_file(self, weights, counts):
        found = self.renaming(counts)
        if found is None:
            return dict(weights)
        out, seen = {}, set()
        for name, target in found.items():
            target = (target,) if isinstance(target, str) else target
            place = target[0], None if len(target) == 1 or target[1] is None else target[1][1]
            # The first of the names that ComfyUI takes for it, and either a matrix or its parts.
            taken = {at is None for owner, at in seen if owner == target[0]}
            if target[0] in weights and place not in seen and taken <= {place[1] is None}:
                value = weights[target[0]]
                value = value if place[1] is None else value.narrow(*target[1])
                out[name] = target[2](value) if len(target) > 2 else value      # scale and shift swapped, which is its own inverse
                seen.add(place)
        seen = {name for name, _ in seen}
        out.update({k: v for k, v in weights.items() if k not in seen})
        return out

    def to_comfy(self, counts):
        """ComfyUI's own renaming, which joins the q, k and v of these models."""
        if self.renaming(counts) is None:
            return dict
        rename = loader.renamed_sd3 if self.kind == 'sd3' else comfy.model_detection.convert_diffusers_mmdit
        return lambda tensors: rename(dict(tensors))

    def settings(self, counts):
        if self.kind == 'sd3':      # the depth is the width of the model, and that of the original's blocks
            return {'depth': BLOCKS, 'num_blocks': counts['blocks']}
        if self.kind == 'auraflow':
            return {'n_double_layers': counts['double'], 'n_layers': sum(counts.values())}
        if self.kind == 'flux':
            return {'depth': counts['double'], 'depth_single_blocks': counts['single'], 'hidden_size': 64}
        return {'n_layers': counts['layers'], 'dim': 96} if self.kind == 'lumina_2' else {}

    def paths(self):
        return {name: s.path.split('.', 1)[1] for name, s in self.stacks.items()}

    def looped_file(self, plan, exact):
        """The tensors a looped model's file has. exact: LoRAs of full rank that give every pass the matrix of its source."""
        counts = dict.fromkeys(self.lists, BLOCKS)
        weights = self.in_file(self.original.state_dict(), counts)
        out = dict(weights)
        for stack, executions in plan.stacks.items():
            path = self.paths()[stack]
            word = 'block' if self.kind == 'cosmos' else ''
            blocks = {}
            for key in [k for k in out if k.startswith(f'{path}.{word}')]:
                number, _, rest = key.removeprefix(f'{path}.{word}').partition('.')
                blocks.setdefault(int(number), {})[rest] = out.pop(key)
            linears = {k for k, v in blocks[0].items() if k.endswith('.weight') and v.ndim == 2 and not k.endswith('gate.weight')}
            written = set()
            for i, e in enumerate(executions):
                at = f'{path}.{word}{i}'
                for key, value in blocks[e.source if e.rank or not e.shared else e.block].items():
                    if not e.shared:
                        out[f'{at}.{key}'] = value
                    elif e.rank and key in linears:
                        base = blocks[e.block][key]
                        if (e.block, key) not in written:
                            written.add((e.block, key))
                            out[f'{at}.{key}'] = base
                        name = key.removesuffix('.weight')
                        out[f'{at}.{name}.loop_down'] = torch.eye(value.shape[1]) if exact else torch.randn(e.rank, value.shape[1]) * 0.05
                        out[f'{at}.{name}.loop_up'] = value - base if exact else torch.randn(value.shape[0], e.rank) * 0.05
                    elif e.rank or key.endswith('modulation') or key == 'scale_shift_table':
                        out[f'{at}.{key}'] = value
                    elif (e.block, key, 'plain') not in written and (key not in linears or (e.block, key) not in written):
                        written.update({(e.block, key, 'plain'), (e.block, key)})
                        out[f'{at}.{key}'] = value
        return {k: v.clone() for k, v in out.items()}

    def build(self, tensors, plan, expanded=False):
        counts = {name: len(executions) for name, executions in plan.stacks.items()}
        network = self.sized(counts)
        places = {name: {'path': path, 'condition': list(self.stacks[name].condition)} for name, path in self.paths().items()}
        # ComfyUI swaps the scale and the shift of a tensor in its place.
        tensors = {k: v.clone() for k, v in tensors.items()}
        return loader.build(in_small(network, plan, dict, self.settings(counts)), self.to_comfy(counts), unrolled(tensors, plan, places), plan, places, expanded, CPU, CPU)

    @torch.no_grad()
    def run(self, network):
        torch.manual_seed(3)
        return network(torch.randn(self.shape), torch.tensor([0.5]), context=self.context, **self.conditions)

    def plan(self, *segments, keep=None, pass_embedding=False):
        return LoopPlan(self.kind, dict.fromkeys(self.lists, BLOCKS), {
            name: stack_executions(BLOCKS, keep, list(enumerate(segments))) for name in self.lists}, pass_embedding)


@pytest.mark.parametrize('name', OTHERS)
def test_a_loop_of_full_rank_is_the_original(name):
    """Every pass with the matrix of its source is the original again, wherever a block reads something by its number, and however
    ComfyUI joins the matrices of the file."""
    case = Case(name)
    reference = case.run(case.original)
    last = BLOCKS - 1
    plan = case.plan(Segment(1, 1, last - 1, 8), keep=[0, 1, last])
    assert [e.source for e in next(iter(plan.stacks.values()))] == list(range(BLOCKS))
    patcher = case.build(case.looped_file(plan, exact=True), plan)
    out = case.run(patcher.model.diffusion_model)
    assert (out - reference).norm() <= 1e-4 * reference.norm()
    # The passes are not all alike, or there is nothing to see.
    plain = case.plan(Segment(1, 1, last - 1, 0), keep=[0, 1, last])
    other = case.run(case.build(case.looped_file(plain, exact=True), plain).model.diffusion_model)
    assert (other - reference).norm() > 1e-3 * reference.norm()


def test_a_chroma_block_takes_the_modulation_of_its_place_in_the_original():
    case, last = Case('chroma'), BLOCKS - 1
    plan = case.plan(keep=[0, last])
    out = case.run(case.build(case.looped_file(plan, exact=True), plan).model.diffusion_model)

    class Gone(nn.Module):
        def forward(self, img, txt=None, **kwargs):
            return img if txt is None else (img, txt)
    reference = copy.deepcopy(case.original)
    for blocks in (reference.double_blocks, reference.single_blocks):
        for i in range(1, last):
            blocks[i] = Gone()
    reference = case.run(reference)
    assert (out - reference).norm() <= 1e-4 * reference.norm()


@pytest.mark.parametrize('name', OTHERS)
def test_shared_in_memory_and_expanded_give_the_same(name):
    """With passes of both kinds on one block; and a block without LoRAs runs again as it is."""
    case = Case(name)
    plan = case.plan(Segment(0, 1, 2, 4), Segment(1, 2, 2, 0))
    tensors = case.looped_file(plan, exact=False)
    apart, full = case.build(tensors, plan), case.build(tensors, plan, expanded=True)
    a, b = (case.run(p.model.diffusion_model) for p in (apart, full))
    assert (a - b).norm() <= 1e-4 * b.norm()
    assert not any(isinstance(m, loader.LoopLinear) for m in full.model.modules())
    assert bytes_of(apart.model) < 0.95 * bytes_of(full.model) and apart.model_size() == sum(t.nbytes for t in apart.model.state_dict().values())


def lora_of(names, sizes, rank=2, scale=0.3):
    out = {}
    for name in names:
        rows, columns = sizes[name]
        out[f'{name}.lora_A.weight'] = torch.randn(rank, columns) * scale
        out[f'{name}.lora_B.weight'] = torch.randn(rows, rank) * scale
        out[f'{name}.alpha'] = torch.tensor(float(rank) / 2)
    return out


def sampled(patcher, case):
    """The network's output with the patcher's patches and injections in place, and gone afterwards."""
    patcher = patcher.clone()
    patcher.patch_model(device_to=CPU)
    patcher.inject_model()
    try:
        return case.run(patcher.model.diffusion_model)
    finally:
        patcher.eject_model()
        patcher.unpatch_model(device_to=CPU)


# Linears of a block that passes share, and one that is alone.
OF_LAYERS = {'lumina_2': ('layers', ['attention.out', 'feed_forward.w1']), 'wan': ('blocks', ['self_attn.q', 'ffn.0']),
             'qwen_image': ('transformer_blocks', ['attn.to_out.0', 'img_mlp.net.2'])}


def linear_sizes(network, path, linears):
    blocks = network.get_submodule(path)
    return {f'diffusion_model.{path}.{i}.{linear}': tuple(blocks[i].get_submodule(linear).weight.shape)
            for i in range(len(blocks)) for linear in linears}


@pytest.mark.parametrize('kind', ['loha', 'lokr'])
def test_a_loha_and_a_lokr(kind):
    """Beside the matrix what ComfyUI adds to it where every pass has one of its own; with a magnitude (DoRA) not beside a shared one."""
    case = Case('wan')
    plan = case.plan(Segment(0, 1, 2, 4), Segment(1, 2, 2, 0))
    tensors = case.looped_file(plan, exact=False)
    apart, full = case.build(tensors, plan), case.build(tensors, plan, expanded=True)
    file, magnitude = {}, {}
    for name, (rows, columns) in linear_sizes(full.model.diffusion_model, *OF_LAYERS['wan']).items():
        parts = {'loha': {'hada_w1_a': (rows, 2), 'hada_w1_b': (2, columns), 'hada_w2_a': (rows, 2), 'hada_w2_b': (2, columns)},
                 'lokr': {'lokr_w1': (4, 4), 'lokr_w2_a': (rows // 4, 2), 'lokr_w2_b': (2, columns // 4)}}[kind]
        file.update({f'{name}.{part}': 0.3 * torch.randn(size) for part, size in parts.items()}, **{f'{name}.alpha': torch.tensor(1.0)})
        magnitude[f'{name}.dora_scale'] = torch.ones(rows, 1)
    out, expected = (sampled(lora.add_lora(p, dict(file), 0.8)[0], case) for p in (apart, full))
    assert (out - expected).norm() <= 1e-5 * expected.norm() and (out - sampled(apart, case)).norm() > 1e-3 * expected.norm()
    with pytest.raises(ValueError, match='a DoRA rescales'):
        lora.add_lora(apart, {**file, **magnitude}, 0.8)


@pytest.mark.parametrize('expanded', [False, True])
@pytest.mark.parametrize('name', OF_LAYERS)
def test_a_lora_of_the_looped_model(name, expanded):
    """Each pass has a part of its own. The same LoRA added to every pass's own matrices says what is right."""
    case, (path, linears) = Case(name), OF_LAYERS[name]
    plan = case.plan(Segment(0, 1, 2, 4), Segment(1, 2, 2, 0))
    tensors = case.looped_file(plan, exact=False)
    patcher, reference = case.build(tensors, plan, expanded), case.build(tensors, plan, expanded=True).model.diffusion_model
    plain = case.run(reference)
    sizes = linear_sizes(reference, path, linears)
    first, second = lora_of(sizes, sizes), lora_of(sizes, sizes)
    one, placed = lora.add_lora(patcher, dict(first), 0.7)
    assert placed == len(sizes)
    both, _ = lora.add_lora(one, dict(second), 1.5)

    def add(tensors, strength):
        for weight in sizes:
            linear = reference.get_submodule(weight.removeprefix('diffusion_model.'))
            linear.weight.data += strength * 0.5 * tensors[f'{weight}.lora_B.weight'] @ tensors[f'{weight}.lora_A.weight']
    add(first, 0.7)
    with_one = case.run(reference)
    add(second, 1.5)
    with_both = case.run(reference)
    assert (with_one - plain).norm() > 1e-2 * plain.norm() and (with_both - with_one).norm() > 1e-2 * plain.norm()
    # In turns: what one patcher adds is gone for the next.
    for patched, expected in ((both, with_both), (one, with_one), (patcher, plain), (both, with_both)):
        assert (sampled(patched, case) - expected).norm() <= 1e-4 * expected.norm()


@pytest.mark.parametrize('expanded', [False, True])
@pytest.mark.parametrize('name', OF_LAYERS)
def test_a_lora_of_the_original_model(name, expanded):
    """On the looped model that is the original again, a LoRA of the original does what it does there: each pass takes the part of its
    source. A block that runs twice in the plan's order has it both times."""
    case, (path, linears) = Case(name), OF_LAYERS[name]
    sizes = linear_sizes(case.original, path, linears)
    tensors = lora_of(sizes, sizes)
    network = copy.deepcopy(case.original)
    for weight in sizes:
        network.get_submodule(weight.removeprefix('diffusion_model.')).weight.data += 0.5 * tensors[f'{weight}.lora_B.weight'] @ tensors[f'{weight}.lora_A.weight']
    expected = case.run(network)
    plan = case.plan(Segment(1, 1, BLOCKS - 2, 8), keep=[0, 1, BLOCKS - 1])
    patched, placed = lora.add_lora(case.build(case.looped_file(plan, exact=True), plan, expanded), tensors, 1.0, of_the_original=True)
    assert placed == len(sizes) and (expected - case.run(case.original)).norm() > 1e-2 * expected.norm()
    assert (sampled(patched, case) - expected).norm() <= 1e-4 * expected.norm()


@pytest.mark.parametrize('expanded', [False, True])
@pytest.mark.parametrize('segment, keep', [(Segment(1, 1, 2, 2), [0, 1, 3]), (Segment(1, 1, 4, 2), None), (Segment(1, 1, 1, 2), [0, 1, 3])],
                         ids=['as many runs', 'more', 'fewer'])
def test_the_scale_and_shift_of_sd3s_last_block(segment, keep, expanded):
    """diffusers has them the other way round there, and a looped model's last block is another than ComfyUI counts to."""
    case = Case('sd3')
    plan = case.plan(segment, keep=keep)
    tensors = case.looped_file(plan, exact=False)
    network = case.build(tensors, plan, expanded=True).model.diffusion_model
    linears = [block.context_block.adaLN_modulation[1] for block in network.joint_blocks]
    sizes = {f'transformer.transformer_blocks.{i}.norm1_context.linear': tuple(m.weight.shape) for i, m in enumerate(linears)}
    file = lora_of(sizes, sizes)
    patched, placed = lora.add_lora(case.build(tensors, plan, expanded), dict(file), 1.0)
    assert placed == len(plan.stacks['blocks']) == len(linears)
    for linear, name in zip(linears, sizes):
        change = 0.5 * file[f'{name}.lora_B.weight'] @ file[f'{name}.lora_A.weight']
        linear.weight.data += comfy.utils.swap_scale_shift(change) if linear is linears[-1] else change
    expected = case.run(network)
    assert (sampled(patched, case) - expected).norm() <= 1e-4 * expected.norm()


@pytest.mark.parametrize('longer', [False, True])
@pytest.mark.parametrize('name', OTHERS)
def test_a_lora_of_the_original_is_known_by_all_its_names(name, longer):
    """Every name ComfyUI has for a block of the original reaches every pass that stands for it, and no other."""
    case = Case(name)
    plan = case.plan(Segment(0, 1, 2, 4)) if longer else case.plan(Segment(1, 1, BLOCKS - 2, 8), keep=[0, 1, BLOCKS - 1])
    counts = dict.fromkeys(case.lists, BLOCKS)
    original = in_small(case.original, plan, dict, case.settings(counts)).get_model(None, '')

    def plain(target):
        return (target, None) if isinstance(target, str) else (target[0], target[1] and tuple(target[1]), *target[2:])
    expected = set()
    for known, target in comfy.lora.model_lora_keys_unet(original, {}).items():
        weight, *how = plain(target)
        found = next(((stack, path, *m.groups()) for stack, path in case.lists.items()
                      if (m := re.match(rf'diffusion_model\.{path}\.(block)?(\d+)\.(.*)', weight))), None)
        if found is None:
            expected.add((known, weight, *how))
            continue
        stack, path, word, number, rest = found
        expected.update((known, f'diffusion_model.{path}.{word or ""}{i}.{rest}', *how)
                        for i, e in enumerate(plan.stacks[stack]) if e.position == int(number))
    model = case.build(case.looped_file(plan, exact=False), plan).model
    maps = lora.key_maps(model, lora.looped_linears(model.diffusion_model), of_the_original=True)
    assert {(known, *plain(target)) for names in maps for known, target in names.items() if 'loop_' not in str(target)} == expected


@pytest.mark.parametrize('name', [n for n in OTHERS if any(s.condition for s in S.stacks_of(n))])
def test_pass_embeddings_in_the_networks_of_comfyui(name):
    """For the models whose pipeline computes with another network."""
    case = Case(name)
    plan = case.plan(Segment(0, 1, 2, 4), Segment(1, 2, 2, 0), pass_embedding=True)
    tensors, added = case.looped_file(plan, exact=False), []
    word = 'block' if name == 'cosmos' else ''
    for stack, executions in plan.stacks.items():
        if case.stacks[stack].condition:
            added += [f'{case.paths()[stack]}.{word}{i}.loop_embedding.loop_pass' for i, e in enumerate(executions) if e.shared and not e.rank]
    assert added
    out = {}
    for scale in (0.0, 0.5):
        for expanded in (False, True):
            torch.manual_seed(5)
            embeddings = {k: torch.randn({'sd3': 128, 'lumina_2': 96, 'omnigen2': 96}.get(name, 64)) * scale for k in added}
            out[scale, expanded] = case.run(case.build({**tensors, **embeddings}, plan, expanded).model.diffusion_model)
    assert (out[0.5, False] - out[0.5, True]).norm() <= 1e-4 * out[0.5, True].norm()
    assert (out[0.5, True] - out[0.0, True]).norm() > 1e-4 * out[0.0, True].norm()


@pytest.mark.parametrize('of_the_original', [False, True])
def test_a_lora_for_a_part_of_a_joined_matrix(of_the_original):
    """The q, k, v and MLP of a single block of a Flux are one matrix in ComfyUI and four in the file and in its LoRAs."""
    case = Case('flux')
    plan = case.plan(Segment(1, 1, BLOCKS - 2, 8), keep=[0, 1, BLOCKS - 1])
    patcher, network = case.build(case.looped_file(plan, exact=True), plan), copy.deepcopy(case.original)
    first = {'to_q': 0, 'to_k': 64, 'to_v': 128}
    names = [f'transformer.single_transformer_blocks.{i}.attn.{x}' for i in range(BLOCKS) for x in ('to_q', 'to_v')]
    names += [f'transformer.transformer_blocks.{i}.attn.to_k' for i in range(BLOCKS)]
    tensors = lora_of(names, dict.fromkeys(names, (64, 64)), scale=1.0)
    for name in names:
        _, stack, i, _, x = name.split('.')
        blocks = network.single_blocks if stack.startswith('single') else network.double_blocks
        linear = blocks[int(i)].linear1 if stack.startswith('single') else blocks[int(i)].img_attn.qkv
        linear.weight.data[first[x]:first[x] + 64] += 0.5 * tensors[f'{name}.lora_B.weight'] @ tensors[f'{name}.lora_A.weight']
    expected = case.run(network)
    assert (expected - case.run(case.original)).norm() > 1e-2 * expected.norm()
    patched, placed = lora.add_lora(patcher, tensors, 1.0, of_the_original)
    assert placed == len(names)
    assert (sampled(patched, case) - expected).norm() <= 1e-4 * expected.norm()


def wan():
    from comfy.ldm.wan.model import WanModel
    # Of the sizes ComfyUI finds in the weights.
    return WanModel(model_type='t2v', dim=128, ffn_dim=64, num_layers=1, num_heads=1, **small.OPS)


def wan_file(folder, case, plan, metadata=True):
    path = folder / 'model.safetensors'
    tensors = {k: v.contiguous() for k, v in case.looped_file(plan, exact=False).items()}
    places = {'blocks': {'path': 'blocks', 'condition': list(case.stacks['blocks'].condition)}}
    safetensors.torch.save_file(tensors, path, metadata={looped.PLAN: plan.to_json(), looped.BLOCKS: json.dumps(places)} if metadata else {'format': 'pt'})
    return path, tensors


@pytest.fixture
def nodes(monkeypatch, tmp_path):
    """The nodes as ComfyUI has them, with a folder of files."""
    monkeypatch.setitem(sys.modules, 'folder_paths', types.SimpleNamespace(
        get_filename_list=lambda kind: [p.name for p in tmp_path.iterdir()], get_full_path_or_raise=lambda kind, name: str(tmp_path / name)))
    module = importlib.import_module('tools.comfyui_looped.nodes')
    monkeypatch.setattr(module, 'folder_paths', sys.modules['folder_paths'])
    for name in ('get_torch_device', 'unet_offload_device'):
        monkeypatch.setattr(loader.comfy.model_management, name, lambda: CPU)
    return importlib.import_module('tools.comfyui_looped').NODE_CLASS_MAPPINGS


@pytest.fixture
def looped_wan(tmp_path):
    case = Case('wan', wan)
    case.context = torch.randn(1, 7, 4096)
    plan = case.plan(Segment(0, 1, 2, 4), Segment(1, 2, 2, 0))
    return case, plan, *wan_file(tmp_path, case, plan)


@pytest.mark.parametrize('expanded', [False, True])
def test_a_flux_from_its_file(nodes, tmp_path, monkeypatch, expanded):
    """ComfyUI swaps the scale and the shift of the last layer as it renames the weights: once, whatever was tried on them before."""
    def wide():
        from comfy.ldm.flux.model import Flux
        return Flux(in_channels=16, out_channels=16, patch_size=2, guidance_embed=True, txt_ids_dims=[], vec_in_dim=16, context_in_dim=24, hidden_size=128,
                    mlp_ratio=4.0, num_heads=1, depth=1, depth_single_blocks=1, axes_dim=[16, 56, 56], theta=10000, qkv_bias=True, **small.OPS)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 'cpu')
    case = Case('flux', wide)
    case.renaming = lambda counts: comfy.utils.flux_to_diffusers({'depth': counts['double'], 'depth_single_blocks': counts['single'], 'hidden_size': 128})
    plan = case.plan(Segment(0, 1, 2, 4))
    places = {name: {'path': path, 'condition': list(case.stacks[name].condition)} for name, path in case.paths().items()}
    tensors = {k: v.contiguous() for k, v in case.looped_file(plan, exact=False).items()}
    safetensors.torch.save_file(tensors, tmp_path / 'flux.safetensors', metadata={looped.PLAN: plan.to_json(), looped.BLOCKS: json.dumps(places)})
    ordinary = looped.expand(tensors, plan, case.paths())
    reference = comfy.sd.load_diffusion_model_state_dict({k: v.clone() for k, v in ordinary.items()}, model_options={'dtype': torch.float32})
    reference = case.run(reference.model.diffusion_model)
    out = case.run(loader.load(str(tmp_path / 'flux.safetensors'), {'dtype': torch.float32}, expanded).model.diffusion_model)
    assert (out - reference).norm() <= 1e-4 * reference.norm()


def sample(patcher, case):
    latent = torch.zeros(case.shape)
    noise = torch.randn(case.shape, generator=torch.Generator().manual_seed(0))
    positive = [[case.context, {}]]
    return comfy.sample.sample(patcher, noise, 2, 2.0, 'euler', 'simple', positive, [[case.context * 0.5, {}]], latent, seed=0, disable_pbar=True)


def test_from_the_file_to_a_sample(nodes, looped_wan, tmp_path):
    """The nodes on a file, with ComfyUI's own detection, memory management and sampler."""
    case, plan, _, tensors = looped_wan
    load = nodes['LoadLoopedModel']().load
    models = {memory: load('model.safetensors', memory)[0] for memory in ('looped', 'expanded')}
    samples = {memory: sample(m, case) for memory, m in models.items()}
    assert samples['expanded'].std() > 0 and torch.allclose(samples['looped'], samples['expanded'], rtol=1e-3, atol=1e-3)
    # The memory manager is told the size that is there.
    size = models['looped'].model_size()
    assert size == pytest.approx(sum(t.nbytes for t in tensors.values()), rel=0.02) and size < 0.9 * models['expanded'].model_size()
    sizes = {f'diffusion_model.blocks.{i}.ffn.0': (64, 128) for i in range(len(plan.stacks['blocks']))}
    safetensors.torch.save_file(lora_of(sizes, sizes, scale=0.5), tmp_path / 'lora.safetensors')
    add = nodes['LoadLoopedLora']().load
    patched = {memory: sample(add(m, 'lora.safetensors', 1.0)[0], case) for memory, m in models.items()}
    assert torch.allclose(patched['looped'], patched['expanded'], rtol=1e-3, atol=1e-3)
    assert not torch.allclose(patched['looped'], samples['looped'], rtol=1e-2, atol=1e-2)
    # Without the LoRA again, and with a strength of nothing.
    assert torch.equal(sample(models['looped'], case), samples['looped'])
    assert add(models['looped'], 'lora.safetensors', 0.0)[0] is models['looped']
    small_weights = load('model.safetensors', 'looped', 'fp8_e4m3fn')[0]
    assert small_weights.model.diffusion_model.loop_shared[0].weight.dtype == torch.float8_e4m3fn
    assert torch.nn.functional.cosine_similarity(sample(small_weights, case).flatten(), samples['looped'].flatten(), 0) > 0.95


def test_a_lora_goes_along_to_a_network_of_its_own(looped_wan, tmp_path, monkeypatch):
    """ComfyUI loads the model once more for torch.compile and for a second GPU, and hands only the injections on."""
    for name in ('get_torch_device', 'unet_offload_device'):
        monkeypatch.setattr(loader.comfy.model_management, name, lambda: CPU)
    case, plan, path, _ = looped_wan
    sizes = {f'diffusion_model.blocks.{i}.ffn.0': (64, 128) for i in range(len(plan.stacks['blocks']))}
    model = loader.load(str(path))
    plain = sample(model, case)
    first, _ = lora.add_lora(model, lora_of(sizes, sizes, scale=0.5), 1.0)
    expected = sample(first, case)
    assert not torch.allclose(plain, expected, rtol=1e-2, atol=1e-2)
    for other in (first.clone(force_deepcopy=True), first.deepclone_multigpu()):
        assert other.model is not first.model
        assert torch.allclose(sample(other, case), expected, rtol=1e-4, atol=1e-4)
        # Both loaded at a time, as with a GPU for each.
        first.patch_model(device_to=CPU)
        first.inject_model()
        other.patch_model(device_to=CPU)
        other.inject_model()
        for patcher in (first, other):
            assert {len(m.adapters) for m in lora.looped_linears(patcher.model.diffusion_model).values()} == {0, 1}
        ours, theirs = (next(m for m in lora.looped_linears(p.model.diffusion_model).values() if m.adapters) for p in (first, other))
        assert ours.adapters[0][0] is not theirs.adapters[0][0]
        for patcher in (other, first):
            patcher.eject_model()
            patcher.unpatch_model(device_to=CPU)
            assert not any(m.adapters for m in lora.looped_linears(patcher.model.diffusion_model).values())
    assert torch.equal(sample(model, case), plain)


def test_a_model_that_is_loaded_in_part(looped_wan, monkeypatch):
    """With too little memory ComfyUI leaves matrices on the CPU, a shared one among them."""
    for name in ('get_torch_device', 'unet_offload_device'):
        monkeypatch.setattr(loader.comfy.model_management, name, lambda: CPU)
    case, plan, path, _ = looped_wan
    sizes = {f'diffusion_model.blocks.{i}.ffn.0': (64, 128) for i in range(len(plan.stacks['blocks']))}
    patcher, _ = lora.add_lora(loader.load(str(path)), lora_of(sizes, sizes, scale=0.5), 1.0)
    expected = sampled(patcher, case)
    for part in (0.1, 0.5):
        loaded = patcher.clone()
        loaded.patch_model(device_to=CPU, lowvram_model_memory=int(patcher.model_size() * part))
        loaded.inject_model()
        out = [case.run(loaded.model.diffusion_model)]
        loaded.partially_unload(CPU, int(patcher.model_size() * 0.2))
        out.append(case.run(loaded.model.diffusion_model))
        loaded.detach()
        assert all(torch.allclose(o, expected, rtol=1e-4, atol=1e-4) for o in out)


def test_a_lora_next_to_compiled_blocks(looped_wan, monkeypatch):
    """torch.compile on single blocks changes their names in the network every copy of the patcher has."""
    for name in ('get_torch_device', 'unet_offload_device'):
        monkeypatch.setattr(loader.comfy.model_management, name, lambda: CPU)
    case, plan, path, _ = looped_wan
    sizes = {f'diffusion_model.blocks.{i}.ffn.0': (64, 128) for i in range(len(plan.stacks['blocks']))}
    model, tensors = loader.load(str(path)), lora_of(sizes, sizes, scale=0.5)
    expected = sample(lora.add_lora(model, dict(tensors), 1.0)[0], case)
    compiled = model.clone()
    for i in range(len(plan.stacks['blocks'])):
        compiled.add_object_patch(f'diffusion_model.blocks.{i}', torch.compile(model.model.diffusion_model.blocks[i], backend='eager'))
    sample(compiled, case)
    assert '_orig_mod' in ' '.join(model.model.state_dict())
    patched, placed = lora.add_lora(model, dict(tensors), 1.0)
    assert placed == len(sizes) and torch.allclose(sample(patched, case), expected, rtol=1e-4, atol=1e-4)
    # The whole network, where the wrapper's name comes first.
    whole = types.SimpleNamespace(named_modules=lambda: nn.ModuleDict({'_orig_mod': model.model.diffusion_model}).named_modules())
    assert lora.looped_linears(whole).keys() == lora.looped_linears(model.model.diffusion_model).keys() != set()


def test_the_lora_node_says_what_found_no_place(nodes, looped_wan, tmp_path, caplog):
    case, plan, *_ = looped_wan
    model, add = nodes['LoadLoopedModel']().load('model.safetensors')[0], nodes['LoadLoopedLora']().load
    good = {f'diffusion_model.blocks.{i}.ffn.0': (64, 128) for i in range(len(plan.stacks['blocks']))}
    more = {**good, 'diffusion_model.blocks.77.ffn.0': (64, 128), 'text_model.x': (4, 4)}
    safetensors.torch.save_file(lora_of(good, good), tmp_path / 'good.safetensors')
    safetensors.torch.save_file(lora_of(more, more), tmp_path / 'more.safetensors')
    add(model, 'good.safetensors', 1.0)
    assert 'have no place' not in caplog.text
    add(model, 'more.safetensors', 1.0)
    assert f'6 of the {3 * len(more)} tensors in the file have no place' in caplog.text and 'blocks.77.ffn.0' in caplog.text


def test_what_the_nodes_refuse(nodes, looped_wan, tmp_path):
    case, plan, _, tensors = looped_wan
    model = nodes['LoadLoopedModel']().load('model.safetensors')[0]
    add = nodes['LoadLoopedLora']().load
    names = {'diffusion_model.blocks.1.ffn.0': (64, 128)}
    dora = lora_of(names, names)
    dora['diffusion_model.blocks.1.ffn.0.dora_scale'] = torch.ones(64, 1)
    safetensors.torch.save_file(dora, tmp_path / 'dora.safetensors')
    with pytest.raises(ValueError, match="DoRA.*memory = 'expanded'"):
        add(model, 'dora.safetensors', 1.0)
    add(nodes['LoadLoopedModel']().load('model.safetensors', 'expanded')[0], 'dora.safetensors', 1.0)
    shared = 'diffusion_model.blocks.1.ffn.0'
    for file in ({f'{shared}.oft_blocks': torch.randn(16, 4, 4)}, {f'{shared}.diff': torch.randn(64, 128)}, {f'{shared}.diff_b': torch.randn(64)},
                 {f'{shared}.{x}.weight': torch.randn(*size) for x, size in (('a1', (128, 2)), ('a2', (2, 128)), ('b1', (2, 128)), ('b2', (64, 2)))}):
        safetensors.torch.save_file(file, tmp_path / 'another.safetensors')
        with pytest.raises(ValueError, match="passes share.*memory = 'expanded'"):
            add(model, 'another.safetensors', 1.0)
    other = {'diffusion_model.layers.1.w1': (4, 4)}
    safetensors.torch.save_file(lora_of(other, other), tmp_path / 'other.safetensors')
    with pytest.raises(ValueError, match='no weight of this LoRA'):
        add(model, 'other.safetensors', 1.0)
    del model.model.diffusion_model.loop_plan
    with pytest.raises(ValueError, match='use Load LoRA'):
        add(model, 'other.safetensors', 1.0)
    # A LoRA that no Linear takes is not dropped in silence.
    bad = unrolled(tensors, plan, {'blocks': {'path': 'blocks'}})
    bad.loras['blocks.0.norm3'] = bad.loras['blocks.0.ffn.0']
    config, rename = loader.detect(bad.weights, plan)
    config.set_inference_dtype(torch.float32, None, device=CPU)
    with pytest.raises(ValueError, match='takes the LoRA of 1 matrices'):
        loader.build(config, rename, bad, plan, {'blocks': {'path': 'blocks', 'condition': []}}, load_device=CPU, offload_device=CPU)
    wan_file(tmp_path, case, plan, metadata=False)
    with pytest.raises(ValueError, match='is not a looped model'):
        nodes['LoadLoopedModel']().load('model.safetensors')


def test_the_node_of_the_few_step_models_takes_a_looped_one(nodes, looped_wan, tmp_path, monkeypatch):
    """[turbo] policy = 'gmflow' on a looped model: its output layer has a node of its own, tools/comfyui_turbo_gmflow."""
    from models.wan.wan import WanPipeline
    new_head, settings_of = small.new_head, small.settings_of
    from tools.comfyui_turbo_gmflow import nodes as few_steps
    monkeypatch.setattr(few_steps, 'folder_paths', sys.modules['folder_paths'])
    case, *_ = looped_wan
    models = {memory: nodes['LoadLoopedModel']().load('model.safetensors', memory)[0] for memory in ('looped', 'expanded')}
    settings = settings_of(WanPipeline, 3, 2, [0.9, 0.4], 3.0)
    network = case.original
    head = new_head(network, settings, 0.3)
    safetensors.torch.save_file({k: v.detach().contiguous() for k, v in head.tensors().items()}, tmp_path / 'turbo_head.safetensors',
                                metadata={'turbo': json.dumps(settings)})
    positive, noise = [[case.context, {}]], torch.randn(case.shape)
    out = {}
    for memory, model in models.items():
        patched, sampler, sigmas = few_steps.TurboGMFlow().load(model, 'turbo_head.safetensors', 0, 0.0, -1.0)
        out[memory] = comfy.sample.sample_custom(patched, noise, 1.0, sampler, sigmas, positive, positive, torch.zeros_like(noise), disable_pbar=True, seed=0)
    assert out['expanded'].isfinite().all() and out['expanded'].std() > 0
    assert torch.allclose(out['looped'], out['expanded'], rtol=1e-3, atol=1e-3)
