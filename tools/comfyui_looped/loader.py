"""Loads a looped model into ComfyUI: ComfyUI's own network for the model, in which the passes of a block share one Linear."""

import copy
import json
import logging
import types

import comfy.memory_management
import comfy.model_detection
import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.storage
import comfy.utils
import torch
from torch import nn

from . import looped

# ComfyUI counts the blocks in the file, except for these: {model type: {stack: the setting with their number}}.
COUNTS = {'ernie_image': {'layers': 'num_layers'}, 'omnigen2': {'layers': 'num_layers'}, 'sd3': {'blocks': 'num_blocks'},
          'hidream': {'double': 'num_layers', 'single': 'num_single_layers'},
          # From the original's 'config' in the metadata, which goes before the count.
          'ltx_video': {'blocks': 'num_layers'}, 'ltx2': {'blocks': 'num_layers'},
          **dict.fromkeys(('cosmos', 'cosmos_predict2', 'anima', 'anima_refiner'), {'blocks': 'num_blocks'})}
ROW = 2 ** 32


class LoopLinear(nn.Module):
    """One pass's use of a Linear that other passes use too, plus the pass's own LoRA."""
    # ComfyUI computes a Linear from its weight without calling it where its input may be overwritten (comfy.ops.linear_input_act).
    comfy_force_forward = True

    def __init__(self, shared, down=None, up=None):
        super().__init__()
        self._shared = [shared]     # in a list: the network has it once, in loop_shared
        self.loop_down, self.loop_up = down, up
        self.adapters = []          # what LoadLoopedLora adds: (adapter, first output, how many outputs)

    # What code outside asks a Linear for.
    @property
    def weight(self):
        return self._shared[0].weight

    @property
    def bias(self):
        return (self._shared[0] if self.loop_up is None or self.loop_up.bias is None else self.loop_up).bias

    @property
    def in_features(self):
        return self._shared[0].in_features

    @property
    def out_features(self):
        return self._shared[0].out_features

    def forward(self, x):
        return self._through(len(self.adapters), x)

    def _through(self, count, x):
        """The pass with the first `count` of the added LoRAs."""
        if count == 0:
            out = self._shared[0](x)
            return out if self.loop_up is None else out + self.loop_up(self.loop_down(x))
        adapter, first, size = self.adapters[count - 1]
        if size == self.out_features:
            return adapter.bypass_forward(lambda y: self._through(count - 1, y), x)
        out = self._through(count - 1, x)
        part = adapter.h(x, out[..., first:first + size]).to(out.dtype)
        return out + nn.functional.pad(part, (first, out.shape[-1] - first - size))


class PassEmbedding(nn.Module):
    """What one pass of a block without LoRAs adds to the condition the block receives."""

    def __init__(self, value):
        super().__init__()
        self.loop_pass = nn.Parameter(value, requires_grad=False)

    def forward(self, condition):
        embedding = self.loop_pass
        # The first tensor of a condition says where it is computed; a dataclass or a tuple holds several.
        first = condition
        while not torch.is_tensor(first):
            first = next(iter(vars(first).values() if hasattr(first, '__dict__') else first))
        used, value = looped.add_pass(condition, comfy.model_management.cast_to_device(embedding, first.device, embedding.dtype), 0)
        if used != embedding.numel():
            raise RuntimeError(f'the condition of the block takes {used} numbers of a pass embedding of {embedding.numel()}: this '
                               'version of ComfyUI computes the model in another way than the training did')
        return value


class InOrder(nn.ModuleList):
    """A list that keeps the names and the order of its modules, and hands out number order[i] as number i."""
    order = None

    def __getitem__(self, i):
        return super().__getitem__(i if self.order is None else self.order[i])


def read(path):
    state_dict, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    metadata = metadata or {}
    if looped.PLAN not in metadata or looped.BLOCKS not in metadata:
        raise ValueError(f'{path} is not a looped model of diffusion-pipe ([loop]): its metadata has no plan. An ordinary model loads '
                         'with Load Diffusion Model; a tool that converted this file may have dropped the metadata.')
    return state_dict, metadata, looped.LoopPlan.from_json(metadata[looped.PLAN]), json.loads(metadata[looped.BLOCKS])


def renamed_sd3(state_dict):
    """convert_diffusers_mmdit takes the block whose text modulation has scale and shift the other way round, the last, to be the one the
    width of the model says. A looped model has another number of blocks."""
    out, tensors = {}, dict(state_dict)
    width = tensors['pos_embed.proj.weight'].shape[0] // 64
    last = comfy.model_detection.count_blocks(tensors, 'transformer_blocks.{}.') - 1
    for block in {width - 1, last}:
        for end in ('weight', 'bias'):
            value = tensors.pop(f'transformer_blocks.{block}.norm1_context.linear.{end}', None)
            if value is not None:
                out[f'joint_blocks.{block}.context_block.adaLN_modulation.1.{end}'] = comfy.utils.swap_scale_shift(value) if block == last else value
    return {**comfy.model_detection.convert_diffusers_mmdit(tensors), **out}


def detect(state_dict, plan, metadata=None):
    """(ComfyUI's configuration for these weights, the function that gives them the names of its network)."""
    config, renamed = comfy.model_detection.model_config_from_unet(state_dict, '', metadata=metadata), dict
    if config is None:
        renamed = renamed_sd3 if plan.model_type == 'sd3' else comfy.model_detection.convert_diffusers_mmdit
        # Without the values: ComfyUI swaps the scale and the shift of the last layer in the tensor it is given, and `build` renames them.
        converted = renamed({name: torch.empty(value.shape, dtype=value.dtype, device='meta') for name, value in state_dict.items()})
        config = comfy.model_detection.model_config_from_unet(converted, '', metadata=metadata) if converted is not None else None
    if config is None:
        raise ValueError(f'this version of ComfyUI does not know the weights of a {plan.model_type}')
    for stack, key in COUNTS.get(plan.model_type, {}).items():
        config.unet_config[key] = len(plan.stacks[stack])
    return config, renamed


def rows_of(weights, names):
    """Tensors that say where every row of a weight came from, to be renamed, cut and joined as the weights are."""
    out = {}
    for name, value in weights.items():
        if name in names:
            rows = torch.arange(value.shape[0], device='cpu') + names[name] * ROW
            out[name] = rows if value.ndim == 1 else rows.view(-1, *(1,) * (value.ndim - 1))
        else:
            out[name] = torch.empty(value.shape, dtype=value.dtype, device='meta')
    return out


def traced(unrolled, rename):
    """{name in ComfyUI's network: (number of the weight, row) for each of its rows}, and the names the numbers stand for."""
    names = {name: i for i, name in enumerate(unrolled.holders)}
    found = {}
    for name, rows in rename(rows_of(unrolled.weights, names)).items():
        if rows.device.type != 'meta':
            rows = rows.reshape(rows.shape[0], -1)[:, 0]
            found[name] = rows // ROW, rows % ROW
    return found, list(names)


def tie(network, weights, unrolled, trace, names):
    """Puts a LoopLinear in place of every Linear whose matrix several passes share, in the network and in `weights`."""
    holder = {name: i for i, name in enumerate(dict.fromkeys(unrolled.holders.values()))}
    held = torch.tensor([holder[unrolled.holders[name]] for name in names], device='cpu')

    def signature(name):
        number, row = trace[name]
        return (held[number] * ROW + row).numpy().tobytes()
    groups = {}
    for name in trace:
        if name.endswith('.weight') and isinstance(network.get_submodule(name.removesuffix('.weight')), nn.Linear):
            groups.setdefault(signature(name), []).append(name.removesuffix('.weight'))
    shared, placed = nn.ModuleList(), set()
    for members in groups.values():
        loras = {names[i].removesuffix('.weight') for m in members for i in trace[f'{m}.weight'][0].unique().tolist()} & set(unrolled.loras)
        if len(members) == 1 and not loras:
            continue
        placed |= loras
        first = network.get_submodule(members[0])
        kind = type(first)
        where = {'device': weights[f'{members[0]}.weight'].device, 'dtype': dtype_of(first)}
        biases = [f'{m}.bias' for m in members if f'{m}.bias' in weights]
        own_bias = len({signature(b) for b in biases}) > 1
        linear = first if not own_bias else kind(first.in_features, first.out_features, bias=False, **where)
        at = f'loop_shared.{len(shared)}'
        shared.append(linear)
        weights[f'{at}.weight'] = weights[f'{members[0]}.weight']
        if biases and not own_bias:
            weights[f'{at}.bias'] = weights[biases[0]]
        for name in members:
            del weights[f'{name}.weight']
            bias = weights.pop(f'{name}.bias', None)
            factors = joined_factors(unrolled, *trace[f'{name}.weight'], names)
            if factors is None and own_bias:
                # A pass without a LoRA next to passes with one: its bias still needs a place.
                factors = bias.new_zeros(1, first.in_features), bias.new_zeros(first.out_features, 1)
            down = up = None
            if factors is not None:
                weights[f'{name}.loop_down.weight'], weights[f'{name}.loop_up.weight'] = factors
                rank = factors[0].shape[0]
                down = kind(first.in_features, rank, bias=False, **where)
                up = kind(rank, first.out_features, bias=own_bias, **where)
                if own_bias:
                    weights[f'{name}.loop_up.bias'] = bias
            parent, _, last = name.rpartition('.')
            network.get_submodule(parent)._modules[last] = LoopLinear(linear, down, up)
    if missing := sorted(set(unrolled.loras) - placed):
        raise ValueError(f'no Linear of ComfyUI\'s network takes the LoRA of {len(missing)} matrices of the file ({", ".join(missing[:3])}...)')
    network.loop_shared = shared


def dtype_of(linear):
    # A Linear that waits for its weight (ComfyUI's dynamic memory) knows the type it was made for.
    return linear.weight.dtype if linear.weight is not None else linear.weight_comfy_model_dtype


def joined_factors(unrolled, number, row, names):
    """The LoRA of a Linear made of several of the file's (ComfyUI has q, k and v of a Flux in one): their factors one below the other
    and side by side."""
    downs, ups = [], []
    for i in number.unique().tolist():
        lora = unrolled.loras.get(names[i].removesuffix('.weight'))
        if lora is not None:
            down, up = lora
            here = number == i
            part = up.new_zeros(len(number), up.shape[1])
            part[here] = up[row[here]]
            downs.append(down)
            ups.append(part)
    if not downs:
        return None
    return (downs[0], ups[0]) if len(downs) == 1 else (torch.cat(downs), torch.cat(ups, dim=1))


def blocks_of(trace, names, unrolled):
    """{name of a block in ComfyUI's network: its name in the file}."""
    found = {}
    owners = {name: next(b for b in (name[:i] for i, c in enumerate(name) if c == '.') if b in unrolled.executions) for name in names}
    for name, (number, _) in trace.items():
        parts = name.split('.')
        i = next(i for i, part in enumerate(parts) if part.removeprefix('block').isdigit())
        found['.'.join(parts[:i + 1])] = owners[names[int(number[0])]]
    return found


def take_places(network, plan):
    """For the networks that hand a block something by its number: that of its place in the original."""
    if hasattr(network, 'distilled_guidance_layer'):    # Chroma: a row of the modulation
        original = copy.copy(network.params)
        original.depth, original.depth_single_blocks = plan.counts['double'], plan.counts['single']
        own, holder = type(network).get_modulations, types.SimpleNamespace(params=original)

        def get_modulations(tensor, block_type, *, idx=0):
            if block_type != 'final':
                idx = plan.stacks['single' if block_type == 'single' else 'double'][idx].position
            return own(holder, tensor, block_type, idx=idx)
        network.get_modulations = get_modulations
    if hasattr(network, 'llama_layers'):                # HiDream: a layer of the text encoder and its projection
        double = plan.counts['double']
        last = double + plan.counts['single'] - 1
        order = [e.position for e in plan.stacks['double']] + [double + e.position for e in plan.stacks['single']]
        # The network takes the last text layer for all blocks too, and the T5's projection stands behind the others.
        order.append(last)
        projections = InOrder(network.caption_projection)
        while len(projections) <= last + 1:
            projections.append(copy.deepcopy(projections[0]))
        del projections[last + 2:]
        projections.order = [*order, last + 1]
        network.caption_projection = projections
        network.llama_layers = [network.llama_layers[i] for i in order]


def build(config, rename, unrolled, plan, places, expanded=False, load_device=None, offload_device=None, disable_dynamic=False):
    """The ModelPatcher of a looped model, from ComfyUI's configuration with its data types set."""
    def in_comfy(tensors):
        return config.process_unet_state_dict(rename(tensors))
    trace, names = traced(unrolled, in_comfy)
    weights = in_comfy({name: unrolled.merged(name) for name in unrolled.weights} if expanded else dict(unrolled.weights))
    model = config.get_model(weights, '')
    patcher_class = comfy.model_patcher.ModelPatcher if disable_dynamic else comfy.model_patcher.CoreModelPatcher
    patcher = patcher_class(model, load_device=load_device, offload_device=offload_device,
                            fast_disk=comfy.storage.state_dict_fast_disk(weights))
    network = model.diffusion_model
    blocks = blocks_of(trace, names, unrolled)
    take_places(network, plan)
    # A Linear that waits for its weight is not in the network's own list yet.
    expected = set(weights) if comfy.memory_management.aimdo_enabled else set(network.state_dict())
    if wrong := sorted(name for name in expected.symmetric_difference(weights) if name in trace or name.startswith(tuple(f'{b}.' for b in blocks))):
        raise ValueError(f'this version of ComfyUI builds another {plan.model_type} than the file is: they differ in {len(wrong)} weights of '
                         f'the blocks ({", ".join(wrong[:3])}...)')
    lists = {block.rpartition('.')[0] for block in blocks}
    if more := sorted(f'{path}.{name}' for path in lists for name, _ in network.get_submodule(path).named_children() if f'{path}.{name}' not in blocks):
        raise ValueError(f'this version of ComfyUI builds a {plan.model_type} with {len(more)} blocks more than the file has ({", ".join(more[:3])}...)')
    if not expanded:
        if hasattr(network, 'diffusion_graphs'):
            # A recorded block (--fast diffusion_graphs) is played again while the block's own memory is where it was, and the shared
            # matrices are not in the block.
            network.diffusion_graphs = False
        tie(network, weights, unrolled, trace, names)
    for block, name in blocks.items():
        if name in unrolled.embeddings:
            module = network.get_submodule(block)
            conditions = next(p['condition'] for p in places.values() if name.startswith(f'{p["path"]}.'))
            module.loop_embedding = PassEmbedding(unrolled.embeddings[name])
            module.register_forward_pre_hook(looped.AddsPass(conditions), with_kwargs=True)
            weights[f'{block}.loop_embedding.loop_pass'] = unrolled.embeddings[name]
    network.loop_plan = plan
    network.loop_positions = {block: unrolled.executions[name].position for block, name in blocks.items()}
    if not comfy.model_management.is_device_cpu(offload_device):
        model.to(offload_device)
    model.load_model_weights(weights, '', assign=patcher.is_dynamic())
    return patcher


def load(path, model_options=None, expanded=False, disable_dynamic=False):
    """comfy.sd.load_diffusion_model for a looped model."""
    options, management = model_options or {}, comfy.model_management
    state_dict, metadata, plan, places = read(path)
    unrolled = looped.unroll(state_dict, plan, {name: place['path'] for name, place in places.items()})
    config, rename = detect(unrolled.weights, plan, metadata)
    load_device, offload_device = management.get_torch_device(), management.unet_offload_device()
    counted = unrolled.weights if expanded else state_dict
    dtype = options.get('dtype') or management.unet_dtype(
        model_params=comfy.utils.calculate_parameters(counted), supported_dtypes=list(config.supported_inference_dtypes),
        weight_dtype=comfy.utils.weight_dtype(counted))
    config.set_inference_dtype(dtype, management.unet_manual_cast(dtype, load_device, config.supported_inference_dtypes), device=load_device)
    if options.get('fp8_optimizations'):
        config.optimizations['fp8'] = True
    patcher = build(config, rename, unrolled, plan, places, expanded, load_device, offload_device, disable_dynamic)
    patcher.cached_patcher_init = (load, (path, model_options, expanded))
    logging.info('looped model: %s', '; '.join(plan.describe()))
    return patcher
