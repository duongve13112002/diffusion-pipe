"""Puts a LoRA on a looped model: the passes of a block share a matrix and each has a LoRA of its own on it."""

import copy
import logging
import re

import comfy.lora
import comfy.lora_convert
import comfy.model_management
import comfy.patcher_extension
import comfy.weight_adapter
import torch

from .loader import LoopLinear

INJECTION = 'looped_lora'


def looped_linears(network):
    return {f'diffusion_model.{name}.weight': m for name, m in network.named_modules() if isinstance(m, LoopLinear)}


def with_every_matrix(model, linears):
    """The model as comfy.lora asks it for its names: with a matrix for every pass."""
    names = {k: v for k, v in model.state_dict().items() if not k.startswith('diffusion_model.loop_shared.')}
    names.update({name: linear.weight for name, linear in linears.items()})
    seen = copy.copy(model)
    seen.state_dict = lambda: names
    return seen


def key_maps(model, linears, of_the_original):
    """[{name in a LoRA's file: the weight it is for}]. A LoRA of the original numbers the blocks as the original does; passes that
    stand for the same block take the same tensors, each through a map of its own."""
    names = comfy.lora.model_lora_keys_unet(with_every_matrix(model, linears), {})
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


def add_lora(patcher, tensors, strength, of_the_original=False):
    """A copy of the ModelPatcher with the LoRA on it, and how many of its weights found a place."""
    model = patcher.model
    linears = looped_linears(model.diffusion_model)
    tensors = comfy.lora_convert.convert_lora(tensors)
    plain, passes = {}, []
    for names in key_maps(model, linears, of_the_original):
        for target, adapter in comfy.lora.load_lora(tensors, names, log_missing=False).items():
            weight, place = (target, None) if isinstance(target, str) else (target[0], target[1])
            if weight not in linears:
                plain[target] = adapter
                continue
            if not isinstance(adapter, comfy.weight_adapter.WeightAdapterBase) or (not isinstance(target, str) and len(target) > 2):
                raise ValueError(f'{weight}: this file changes a matrix that several passes share in a way that is not a LoRA. Load the '
                                 "looped model with memory = 'expanded', which gives every pass its own matrices.")
            if is_dora(adapter):
                raise ValueError(f'{weight}: a DoRA rescales the matrix it is on, and here several passes share it. Load the looped model '
                                 "with memory = 'expanded', which gives every pass its own matrices.")
            if place is not None and place[0] != 0:
                raise ValueError(f"{weight}: this LoRA is for a part of the inputs of a shared matrix. Load the looped model with memory = 'expanded'.")
            linear = linears[weight]
            adapter.multiplier, adapter.is_conv, adapter.conv_dim, adapter.kw_dict = strength, False, 0, {}
            passes.append((linear, adapter, *((0, linear.out_features) if place is None else place[1:])))
    patcher = patcher.clone()
    placed = set(patcher.add_patches(plain, strength))
    for target in plain:
        if target not in placed:
            logging.warning('looped LoRA: %s is not in the model', target)
    if passes:
        # The adapters of every LoRA node before this one stay: each has an injection of its own.
        patcher.set_injections(INJECTION, [*(patcher.get_injections(INJECTION) or []), injection_of(passes)])
    return patcher, len(placed) + len(passes)


def is_dora(adapter):
    index = {'lora': 4, 'loha': 7, 'lokr': 8, 'glora': 5, 'oft': 3, 'boft': 3}.get(adapter.name)
    return index is not None and len(adapter.weights) > index and adapter.weights[index] is not None


def injection_of(passes):
    entries = [(linear, (adapter, first, count)) for linear, adapter, first, count in passes]

    def inject(patcher):
        for linear, entry in entries:
            move(entry[0], patcher.load_device, linear)
            linear.adapters.append(entry)

    def eject(patcher):
        for linear, entry in entries:
            linear.adapters[:] = [e for e in linear.adapters if e is not entry]
            move(entry[0], patcher.offload_device, linear)
    return comfy.patcher_extension.PatcherInjection(inject=inject, eject=eject)


def move(adapter, device, linear):
    dtype = linear.weight.dtype if linear.weight is not None else None
    if dtype not in (torch.float32, torch.bfloat16, torch.float16):
        dtype = None
    adapter.weights = type(adapter.weights)(w.to(device=device, dtype=dtype) if torch.is_tensor(w) else w for w in adapter.weights)
