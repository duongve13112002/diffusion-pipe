"""The metadata of a full fine-tune's file: ComfyUI builds LTX 2.3 from the 'config' in it, and another network without."""

import json

import safetensors.torch
import torch

from models.base import ComfyPipeline
from models.ltx2 import LTX2Pipeline

CONFIG = json.dumps({'transformer': {'cross_attention_adaln': True}})


def saved(cls, folder, checkpoint, metadata=None):
    if metadata is not None:
        safetensors.torch.save_file({'a.weight': torch.zeros(1)}, checkpoint, metadata=metadata)
    pipe = cls.__new__(cls)
    pipe.model_config = {'diffusion_model': str(checkpoint)}
    folder.mkdir(exist_ok=True)
    pipe.save_model(folder, {'a.weight': torch.ones(1)})
    with safetensors.safe_open(folder / 'model.safetensors', framework='pt') as f:
        assert f.get_tensor('a.weight') == 1
        return f.metadata()


def test_a_full_fine_tune_keeps_the_config_of_its_checkpoint(tmp_path):
    for cls in (ComfyPipeline, LTX2Pipeline):
        assert saved(cls, tmp_path / 'out', tmp_path / 'model.safetensors', {'config': CONFIG, 'title': 'of the original'}) == {'format': 'pt', 'config': CONFIG}
        assert saved(cls, tmp_path / 'out', tmp_path / 'model.safetensors', {'title': 'x'}) == {'format': 'pt'}
        assert saved(cls, tmp_path / 'out', tmp_path / 'model.gguf') == {'format': 'pt'}
