"""The metadata of a full fine-tune's file: ComfyUI builds LTX 2.3 from the 'config' in it, and another network without."""

import json

import pytest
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
    pipe.read_checkpoint_metadata()     # as it loads the model
    # A save does not need the checkpoint, which another job may have cleaned up since.
    checkpoint.unlink(missing_ok=True)
    pipe.save_model(folder, {'a.weight': torch.ones(1)})
    with safetensors.safe_open(folder / 'model.safetensors', framework='pt') as f:
        assert f.get_tensor('a.weight') == 1
        return f.metadata()


def test_a_full_fine_tune_keeps_the_config_of_its_checkpoint(tmp_path):
    for cls in (ComfyPipeline, LTX2Pipeline):
        assert saved(cls, tmp_path / 'out', tmp_path / 'model.safetensors', {'config': CONFIG, 'title': 'of the original'}) == {'format': 'pt', 'config': CONFIG}
        assert saved(cls, tmp_path / 'out', tmp_path / 'model.safetensors', {'title': 'x'}) == {'format': 'pt'}
        assert saved(cls, tmp_path / 'out', tmp_path / 'model.gguf') == {'format': 'pt'}


@pytest.mark.parametrize('cls', [c for c in ComfyPipeline.__subclasses__() if 'load_diffusion_model' not in vars(c)], ids=lambda c: c.__name__)
def test_every_model_reads_it_when_it_loads(cls, tmp_path, monkeypatch):
    safetensors.torch.save_file({'a.weight': torch.zeros(1)}, tmp_path / 'model.safetensors', metadata={'config': CONFIG})
    pipe = cls.__new__(cls)
    pipe.model_config = {'diffusion_model': str(tmp_path / 'model.safetensors'), 'dtype': torch.float32}

    class Loaded(Exception):
        pass

    def load(self, options):
        raise Loaded
    monkeypatch.setattr(cls, 'load_model_patcher', load)
    with pytest.raises(Loaded):
        pipe.load_diffusion_model()
    assert pipe.exported({}) == ({}, {'format': 'pt', 'config': CONFIG})
