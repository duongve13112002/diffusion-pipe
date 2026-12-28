"""Puts a LoRA on a looped model: the passes of a block share a matrix and each has a LoRA of its own on it."""

import copy
import logging
import re
import weakref

import comfy.lora
import comfy.lora_convert
import comfy.model_management
import comfy.patcher_extension
import comfy.utils
import comfy.weight_adapter
import torch

from .loader import LoopLinear

INJECTION = 'looped_lora'
EXPANDED = "Load the looped model with memory = 'expanded', which gives every pass its own matrices."
# What can be computed beside a matrix instead of being added to it. ComfyUI's others turn the matrix or fail outside of it.
BESIDE = ('lora', 'loha', 'lokr')
COMPILED = '_orig_mod'


def looped_linears(network):
    return {f'diffusion_model.{".".join(p for p in name.split(".") if p != COMPILED)}.weight': m for name, m in network.named_modules() if isinstance(m, LoopLinear)}


def with_every_matrix(model, linears):
    """The model as comfy.lora asks it for its names: with a matrix for every pass."""
    names = {k: v for k, v in model.state_dict().items() if not k.startswith('diffusion_model.loop_shared.')}
    names.update({name: linear.weight for name, linear in linears.items()})
    names.update({f'{name.removesuffix(".weight")}.bias': linear.bias for name, linear in linears.items() if linear.bias is not None})
    seen = copy.copy(model)
    seen.state_dict = lambda: names
    return seen


def key_maps(model, linears, of_the_original):
    """[{name in a LoRA's file: the weight it is for}]. A LoRA of the original numbers the blocks as the original does; passes that
    stand for the same block take the same tensors, each through a map of its own."""
    names = swapped_in_the_last(comfy.lora.model_lora_keys_unet(with_every_matrix(model, linears), {}), model.diffusion_model.loop_plan)
    if not of_the_original:
        return [names]
    positions = model.diffusion_model.loop_positions
    maps, used = [], {}
    for name, target in names.items():
        weight = target if isinstance(target, str) else target[0]
        block = next((b for b in positions if weight.startswith(f'diffusion_model.{b}.')), None)
        if block is None:
            turn = 0
        else:
            # The first number of a name is the block's: layers.3.x, lora_unet_layers_3_x, blocks.block3.x.
            name = re.sub(r'(?<![^._])(block)?\d+(?![^._])', lambda m, at=positions[block]: f'{m[1] or ""}{at}', name, count=1)
            turn = used.get(name, 0)
            used[name] = turn + 1
        while len(maps) <= turn:
            maps.append({})
        maps[turn][name] = target
    return maps


def swapped_in_the_last(names, plan):
    """The text modulation of SD3's last block has scale and shift the other way round in diffusers' names. ComfyUI takes the last to be the
    one the width of the model says, and a looped model runs another number of blocks."""
    if plan.model_type != 'sd3':
        return names
    out, last = dict(names), len(plan.stacks['blocks']) - 1
    for name in names:
        if found := re.search(r'transformer_blocks[._](\d+)[._]norm1_context[._]linear$', name):
            weight = f'diffusion_model.joint_blocks.{found[1]}.context_block.adaLN_modulation.1.weight'
            out[name] = (weight, None, comfy.utils.swap_scale_shift) if int(found[1]) == last else weight
    return out


def left_over(tensors, maps, adapters):
    """The names in a LoRA's file that no weight of the model took."""
    used = set().union(*(a.loaded_keys for a in adapters))
    named = {name for names in maps for name in names}
    return sorted(k for k in tensors if k not in used and k.rpartition('.')[0] not in named and not k.endswith('.config'))


def add_lora(patcher, tensors, strength, of_the_original=False):
    """A copy of the ModelPatcher with the LoRA on it, and how many of its weights found a place."""
    model = patcher.model
    if any(COMPILED in name for name, _ in model.named_modules()):
        # Another copy of this patcher is loaded, with blocks torch.compile has wrapped: under names neither the LoRA nor ComfyUI knows.
        comfy.model_management.unload_all_models()
    linears = looped_linears(model.diffusion_model)
    tensors = comfy.lora_convert.convert_lora(tensors)
    plain, passes, adapters = {}, [], []
    maps = key_maps(model, linears, of_the_original)
    for names in maps:
        for target, adapter in comfy.lora.load_lora(tensors, names, log_missing=False).items():
            weight, place = (target, None) if isinstance(target, str) else (target[0], target[1])
            while not isinstance(weight, str):      # the bias of a part of a matrix
                weight = weight[0]
            beside = isinstance(adapter, comfy.weight_adapter.WeightAdapterBase)
            if beside:
                adapters.append(adapter)
            if weight.endswith('.bias') and f'{weight.removesuffix(".bias")}.weight' in linears:
                raise ValueError(f'{weight}: this file changes the bias of a matrix that several passes share. {EXPANDED}')
            if weight not in linears:
                plain[target] = adapter
                continue
            if not beside or adapter.name not in BESIDE or (not isinstance(target, str) and len(target) > 2):
                raise ValueError(f'{weight}: this file changes a matrix that several passes share in a way that is not a LoRA. {EXPANDED}')
            if is_dora(adapter):
                raise ValueError(f'{weight}: a DoRA rescales the matrix it is on, and here several passes share it. {EXPANDED}')
            if place is not None and place[0] != 0:
                raise ValueError(f'{weight}: this LoRA is for a part of the inputs of a shared matrix. {EXPANDED}')
            linear = linears[weight]
            adapter.multiplier, adapter.is_conv, adapter.conv_dim, adapter.kw_dict = strength, False, 0, {}
            passes.append((weight, adapter, *((0, linear.out_features) if place is None else place[1:])))
    patcher = patcher.clone()
    placed = set(patcher.add_patches(plain, strength))
    for target in plain:
        if target not in placed:
            logging.warning('looped LoRA: %s is not in the model', target)
    if lost := left_over(tensors, maps, adapters):
        logging.warning('looped LoRA: %d of the %d tensors in the file have no place in this model (%s%s)%s', len(lost), len(tensors),
                        ', '.join(lost[:3]), ', ...' if len(lost) > 3 else '',
                        ': those of the blocks it does not run, or names ComfyUI does not know' if of_the_original else
                        ". Was the LoRA trained on this looped model? One of the original needs trained_on = 'the original model'")
    if passes:
        # The adapters of every LoRA node before this one stay: each has an injection of its own.
        patcher.set_injections(INJECTION, [*(patcher.get_injections(INJECTION) or []), injection_of(passes)])
    return patcher, len(placed) + len(passes)


def is_dora(adapter):
    index = {'lora': 4, 'loha': 7, 'lokr': 8}[adapter.name]
    return len(adapter.weights) > index and adapter.weights[index] is not None


def injection_of(passes):
    """Puts the adapters on the network of the patcher it is called with. ComfyUI hands it on to patchers with a network of their own: one
    for torch.compile, one for each GPU."""
    placed = weakref.WeakKeyDictionary()

    def inject(patcher):
        network = patcher.model.diffusion_model
        linears = looped_linears(network)
        for weight, adapter, first, count in passes:
            linear, entry = linears[weight], (copy.copy(adapter), first, count)
            move(entry[0], patcher.load_device, linear)
            linear.adapters.append(entry)
            placed.setdefault(network, []).append((weakref.ref(linear), entry))

    def eject(patcher):
        for reference, entry in placed.pop(patcher.model.diffusion_model, ()):
            linear = reference()
            linear.adapters[:] = [e for e in linear.adapters if e is not entry]
    return comfy.patcher_extension.PatcherInjection(inject=inject, eject=eject)


def move(adapter, device, linear):
    dtype = linear.weight.dtype if linear.weight is not None else None
    if dtype not in (torch.float32, torch.bfloat16, torch.float16):
        dtype = None
    adapter.weights = type(adapter.weights)(w.to(device=device, dtype=dtype) if torch.is_tensor(w) else w for w in adapter.weights)
