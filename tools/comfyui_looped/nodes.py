"""Load Looped Diffusion Model, and a LoRA loader for it."""

import comfy.utils
import folder_paths
import torch

from . import loader, lora

DTYPES = {'default': {}, 'fp8_e4m3fn': {'dtype': torch.float8_e4m3fn}, 'fp8_e5m2': {'dtype': torch.float8_e5m2},
          'fp8_e4m3fn_fast': {'dtype': torch.float8_e4m3fn, 'fp8_optimizations': True}}


class LoadLoopedModel:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'model_name': (folder_paths.get_filename_list('diffusion_models'), {
                'tooltip': 'The model.safetensors a [loop] run of diffusion-pipe saved, in models/diffusion_models.'}),
            'memory': (['looped', 'expanded'], {
                'tooltip': 'looped: the passes of a block share one matrix in memory, as in the file. expanded: every pass gets matrices of its '
                           'own, with its LoRA added: the memory of an ordinary model of as many blocks, a little faster, and every LoRA node works.'}),
            'weight_dtype': (list(DTYPES), {'advanced': True}),
        }}

    RETURN_TYPES = ('MODEL',)
    FUNCTION = 'load'
    CATEGORY = 'model/loaders'
    DESCRIPTION = 'Loads a model whose blocks run several times ([loop] of diffusion-pipe). Everything after it is as for the original model.'

    def load(self, model_name, memory='looped', weight_dtype='default'):
        path = folder_paths.get_full_path_or_raise('diffusion_models', model_name)
        return (loader.load(path, dict(DTYPES[weight_dtype]), expanded=memory == 'expanded'),)


class LoadLoopedLora:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'model': ('MODEL', {'tooltip': 'From Load Looped Diffusion Model.'}),
            'lora_name': (folder_paths.get_filename_list('loras'),),
            'strength': ('FLOAT', {'default': 1.0, 'min': -100.0, 'max': 100.0, 'step': 0.01}),
            'trained_on': (['the looped model', 'the original model'], {
                'tooltip': 'What the numbers of the blocks in the file mean. A LoRA of the original model goes on each pass from the block the '
                           'pass stands for; how well it still works depends on how close the looped model is to the original.'}),
        }}

    RETURN_TYPES = ('MODEL',)
    FUNCTION = 'load'
    CATEGORY = 'model/loaders'
    DESCRIPTION = 'Puts a LoRA on a looped model, each pass of a block with its own part of it.'

    def load(self, model, lora_name, strength, trained_on='the looped model'):
        if not hasattr(model.model.diffusion_model, 'loop_plan'):
            raise ValueError('This model is not from Load Looped Diffusion Model: use Load LoRA for it.')
        if strength == 0:
            return (model,)
        path = folder_paths.get_full_path_or_raise('loras', lora_name)
        patched, placed = lora.add_lora(model, comfy.utils.load_torch_file(path, safe_load=True), strength, trained_on == 'the original model')
        if not placed:
            raise ValueError(f'{lora_name}: no weight of this LoRA is of the model. Was it trained on {trained_on}?')
        return (patched,)


NODE_CLASS_MAPPINGS = {'LoadLoopedModel': LoadLoopedModel, 'LoadLoopedLora': LoadLoopedLora}
NODE_DISPLAY_NAME_MAPPINGS = {'LoadLoopedModel': 'Load Looped Diffusion Model', 'LoadLoopedLora': 'Load LoRA (Looped Model)'}
