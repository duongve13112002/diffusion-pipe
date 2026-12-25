"""ComfyUI's loader around the encoders of on-the-fly encoding: called before every caption and image, it waits for the GPU and
empties PyTorch's cache. In resident_models() it is left out when it has nothing to do and there is memory to spare."""

import types

import comfy.model_management as mm
import comfy.model_patcher
import pytest
import torch

from utils.comfy_loader import resident_models
from utils.text_encoding import CONTROL_FILE_KEY, IS_VIDEO_KEY, TextEncodingOnTheFly
from utils.vae_on_the_fly import PIXELS_KEY, VaeOnTheFly

GB = 1 << 30
GPU = torch.device('cuda', 0)


@pytest.fixture
def card(monkeypatch):
    """A model ComfyUI has loaded on a card of which .outside GB are free and .cached GB more are in PyTorch's cache."""
    card = types.SimpleNamespace(outside=8, cached=6, emptied=0, loads=0)
    model = torch.nn.Linear(4, 4)
    card.patcher = comfy.model_patcher.ModelPatcher(model, load_device=torch.device('cpu'), offload_device=torch.device('cpu'))
    monkeypatch.setattr(mm, 'current_loaded_models', [])
    mm.load_models_gpu([card.patcher], force_full_load=True)
    # From here on that CPU is the card.
    card.patcher.load_device = GPU
    model.device = GPU
    mm.current_loaded_models[0].device = GPU

    def free(device=None, torch_free_too=False):
        total = (card.outside + card.cached) * GB
        return (total, card.cached * GB) if torch_free_too else total

    def empty(force=False):
        card.emptied += 1

    monkeypatch.setattr(mm, 'get_free_memory', free)
    monkeypatch.setattr(mm, 'soft_empty_cache', empty)
    monkeypatch.setattr(mm, 'vram_state', mm.VRAMState.NORMAL_VRAM)
    load = mm.load_models_gpu

    def counted(*args, **kwargs):
        card.loads += 1
        load(*args, **kwargs)
    monkeypatch.setattr(mm, 'load_models_gpu', counted)
    return card


class Model:
    """What the two encoders of a batch need of a ComfyUI model: functions that go through its loader."""
    config = {'model': {}}

    def __init__(self, card, need=1 * GB):
        self.card, self.need = card, need

    def loaded(self):
        mm.load_models_gpu([self.card.patcher], memory_required=self.need)

    def get_vae(self):
        return None

    def get_loader_vae_fn(self, vae):
        def fn(tensor):
            self.loaded()
            return {'latents': tensor}
        return fn

    def get_text_encoders(self):
        return [types.SimpleNamespace(load_model_if_needed=lambda: None)]

    def get_call_text_encoder_fn(self, text_encoder):
        def fn(captions, is_video):
            self.loaded()
            return {'emb': torch.zeros(len(captions), 2)}
        return fn


def encode(card, **options):
    model = Model(card, **options)
    VaeOnTheFly(model)({PIXELS_KEY: torch.zeros(3, 3, 4, 4, dtype=torch.uint8), 'caption': ['a'] * 3})
    TextEncodingOnTheFly(model)({'caption': ['a', 'b', 'c'], IS_VIDEO_KEY: [False] * 3, CONTROL_FILE_KEY: [None] * 3})


CALLS = 3 + 1 + 1  # images, the captions together and the empty caption


def test_a_loaded_encoder_is_left_alone(card):
    encode(card)
    assert card.loads == card.emptied == 0
    Model(card).loaded()
    assert card.loads == card.emptied == 1, "ComfyUI's loader is back outside, and empties the cache"


@pytest.mark.parametrize('outside, need', [(1, 1), (4, 4)], ids=['little free', 'a big image'])
def test_a_card_short_of_memory_keeps_the_loader(card, outside, need):
    """The encode may not fit in the pieces of the cache."""
    card.outside, card.cached = outside, 12
    encode(card, need=need * GB)
    assert card.loads == card.emptied == CALLS


@pytest.mark.parametrize('change', [
    lambda patcher: ('model.model_lowvram', True), lambda patcher: ('model.device', torch.device('cpu')),
    lambda patcher: ('patches_uuid', 'new patches'), lambda patcher: ('is_dynamic', lambda: True),
    lambda patcher: ('model_patches_models', lambda: [patcher]), lambda patcher: ('load_device', torch.device('cpu'))])
def test_a_model_with_something_to_load_goes_through_the_loader(card, monkeypatch, change):
    calls = []
    monkeypatch.setattr(mm, 'load_models_gpu', lambda models, **options: calls.append(options))

    def ask(**options):
        with resident_models():
            mm.load_models_gpu([card.patcher], memory_required=5, force_full_load=True, **options)
    ask()
    assert calls == []
    ask(force_patch_weights=True)
    assert len(calls) == 1
    name, value = change(card.patcher)
    owner = card.patcher.model if name.startswith('model.') else card.patcher
    monkeypatch.setattr(owner, name.removeprefix('model.'), value)
    ask()
    assert calls[1:] == [{'memory_required': 5, 'force_full_load': True}]


def test_a_model_comfyui_unloaded_goes_through_the_loader(card, monkeypatch):
    calls = []
    monkeypatch.setattr(mm, 'load_models_gpu', lambda models, **options: calls.append(models))
    mm.current_loaded_models.clear()
    with resident_models():
        mm.load_models_gpu([card.patcher])
    assert calls == [[card.patcher]]


def test_the_loader_comes_back_after_an_error(card):
    load = mm.load_models_gpu
    with pytest.raises(ZeroDivisionError):
        with resident_models():
            assert mm.load_models_gpu is not load
            1 / 0
    assert mm.load_models_gpu is load
