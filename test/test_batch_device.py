"""utils/batch_device.py and what follows from it: the config keys, the copies of a batch, encoders that leave their results on
the GPU (fake_gpu.py), and the padding of captions read in one transfer."""
import contextlib
import sys
import types

import pytest
import torch

from models import base
from test.fake_gpu import DEVICE, FakeGPU, OnGPU, held
from utils import batch_device, vae_on_the_fly
from utils.batch_device import comfy_results_on, input_device, pins_memory, spare_memory, tensor_bytes, to_device
from utils.text_encoding import CONTROL_FILE_KEY, IS_VIDEO_KEY, TextEncodingOnTheFly
from utils.vae_on_the_fly import CONTROL_KEY, PIXELS_KEY, VaeOnTheFly, pixels_from_uint8


def config(**keys):
    return {'model': {'type': 'flux', 'dtype': 'bfloat16'}, 'optimizer': {'type': 'adamw', 'lr': 1e-4},
            'save_every_n_epochs': 1, **keys}


def test_the_keys_have_defaults_and_refuse_other_values(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['train.py'])
    import train
    made = config()
    train.set_config_defaults(made)
    assert made['prepare_inputs_on'] == 'gpu' and made['dataloader_pin_memory'] is False
    for key, value, allowed in (('prepare_inputs_on', 'cuda', "'gpu' or 'cpu'"), ('prepare_inputs_on', True, "'gpu' or 'cpu'"),
                                ('dataloader_pin_memory', 'yes', 'true or false'), ('dataloader_pin_memory', 1, 'true or false')):
        with pytest.raises(ValueError, match=f'{key} must be {allowed}'):
            train.set_config_defaults(config(**{key: value}))


def test_the_batches_stay_on_the_cpu_without_a_gpu_or_when_asked(monkeypatch):
    engine = types.SimpleNamespace(device='cuda:1')
    assert input_device(engine, {}) is None
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    assert input_device(engine, {}) == input_device(engine, {'prepare_inputs_on': 'gpu'}) == torch.device('cuda:1')
    assert input_device(engine, {'prepare_inputs_on': 'cpu'}) is None
    assert input_device(types.SimpleNamespace(device=torch.device('cpu')), {}) is None
    assert input_device(types.SimpleNamespace(), {}) is None


@pytest.mark.parametrize('keys, device, workers, pinned, why', [
    ({}, DEVICE, 1, False, ''),
    ({'dataloader_pin_memory': True}, DEVICE, 1, True, ''),
    ({'dataloader_pin_memory': True}, DEVICE, 0, False, 'dataloader_workers is 0'),
    ({'dataloader_pin_memory': True, 'prepare_inputs_on': 'cpu'}, None, 1, False, "prepare_inputs_on = 'cpu'"),
    ({'dataloader_pin_memory': True, 'prepare_inputs_on': 'gpu'}, None, 1, False, 'no GPU')])
def test_pinning_that_cannot_help_is_ignored_with_a_warning(keys, device, workers, pinned, why, capsys):
    assert pins_memory(keys, device, workers) is pinned
    said = capsys.readouterr().out
    assert why in said and bool(said) is bool(why) and ('dataloader_pin_memory is ignored' in said) is bool(why)


def test_previews_and_rollouts_prepare_their_inputs_where_the_layers_are(monkeypatch):
    from utils import preview
    monkeypatch.setattr(preview, 'input_device', lambda engine, config: (engine.device, config))
    run = preview.StageForwards()
    run.model = types.SimpleNamespace(config={'prepare_inputs_on': 'gpu'})
    grid = types.SimpleNamespace(get_data_parallel_rank=lambda: 0, get_data_parallel_world_size=lambda: 1)
    run._attach(types.SimpleNamespace(device=DEVICE, grid=grid, num_stages=1), torch.nn.Linear(1, 1))
    assert run.model.layer_inputs_device == (DEVICE, run.model.config)


def test_waiting_inputs_use_only_memory_no_step_has_needed(monkeypatch):
    peak, spare = [0], [1000]
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda device: peak[0])
    monkeypatch.setattr(batch_device, 'spare_memory', lambda device: spare[0])
    waiting = batch_device.WaitingInputs(DEVICE)
    batch = lambda size: [torch.zeros(size // 4, dtype=torch.uint8) for _ in range(4)]
    assert waiting.place('a') is None
    waiting.settle('a', batch(400), None)
    peak[0], spare[0] = 5000, 200
    assert waiting.place('a') is None and waiting.needed == 5000
    peak[0], spare[0] = 4000, 1000
    waiting = batch_device.WaitingInputs(DEVICE)
    waiting.trained['a'] = 400
    assert waiting.place('a') == DEVICE
    waiting.settle('a', batch(400), DEVICE)
    # The next peak holds the 300 bytes that waited: the step itself needed 100 more than before, and they are still free to take.
    peak[0], spare[0] = 4400, 600
    waiting.place('a')
    assert waiting.needed == 4100 and waiting.room == 900


def test_conversations_wait_where_the_largest_one_so_far_fits(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda device: 0)
    monkeypatch.setattr(batch_device, 'spare_memory', lambda device: 500)
    waiting = batch_device.WaitingInputs(DEVICE)
    for size, there in [(600, None), (100, None), (100, None)]:
        assert waiting.place(None) == there
        waiting.settle(None, [torch.zeros(size, dtype=torch.uint8)], there)


def test_a_batch_is_moved_whole_and_in_its_own_dtypes():
    batch = {'latents': torch.randn(2, 3), 'mask': None, 'caption': ['a', 'b'], 'count': 3, 'path': (None, 'x.png'),
             'pixels': torch.zeros(2, dtype=torch.uint8), 'rows': [torch.randn(2).to(torch.float16), None, [torch.ones(1)]]}
    with FakeGPU() as gpu:
        moved = to_device(batch, DEVICE)
        assert to_device(moved, DEVICE)['latents'] is moved['latents']
    assert gpu.bytes_there == 6 * 4 + 2 + 2 * 2 + 4 == tensor_bytes(list(batch.values()))
    assert {k: v for k, v in moved.items() if k in ('mask', 'caption', 'count', 'path')} == \
        {'mask': None, 'caption': ['a', 'b'], 'count': 3, 'path': (None, 'x.png')}
    tensors = [moved['latents'], moved['pixels'], moved['rows'][0], moved['rows'][2][0]]
    assert all(isinstance(t, OnGPU) for t in tensors) and moved['rows'][1] is None
    assert [t.dtype for t in tensors] == [torch.float32, torch.uint8, torch.float16, torch.float32]
    assert torch.equal(held(moved['latents']), batch['latents'])


def test_the_spare_memory_is_what_the_fullest_moment_left(monkeypatch):
    # A card of 100 with 10 of another program, 60 held by the allocator of which 50 were in use at the most.
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (100 - 10 - 60, 100))
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda device: 60)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda device: 50)
    assert spare_memory(DEVICE) == 100 - 10 - 50


def test_the_padding_of_captions_is_read_in_one_transfer():
    def last(mask):
        kept = [i for i in range(mask.shape[-1]) if mask[..., i].any()]
        return kept[-1] + 1 if kept else 0
    generator = torch.Generator().manual_seed(0)
    masks = [(torch.rand(n, generator=generator) < p).to(dtype) for n, p, dtype in
             ((9, .3, torch.long), (4, 1, torch.bool), (6, 0, torch.float32), (0, 1, torch.long), (12, .1, torch.float16),
              (1, 1, torch.long))]
    assert base.last_real_rows(masks) == [last(m) for m in masks] and 0 < base.last_real_rows(masks)[0] < 9
    wide = torch.rand(3, 2, 9, generator=generator) < 0.05
    assert base.last_real(wide) == last(wide) > 0
    embeds = [torch.randn(len(m), 3) for m in masks]
    with FakeGPU() as gpu:
        got, padded = base.pad_text_rows(to_device(embeds, DEVICE), to_device(masks, DEVICE))
    assert gpu.waits == 1 and gpu.copies_back == 0
    expected, expected_mask = base.pad_text_rows(embeds, masks)
    assert torch.equal(held(got), expected) and torch.equal(held(padded), expected_mask)


class TextModel:
    """Its encoder runs under inference_mode, as ComfyUI's do, and leaves its result where it computed it."""
    config = model_config = {'cache_text_embeddings': False}

    def get_text_encoders(self):
        return [torch.nn.Linear(2, 2)]

    def get_call_text_encoder_fn(self, text_encoder):
        @torch.inference_mode()
        def fn(captions, is_video):
            out = torch.stack([torch.full((3, 4), float(len(caption))) for caption in captions]).to(DEVICE)
            return {'embeds': out, 'lengths': [row[:len(caption)] for row, caption in zip(out, captions)]}
        return fn


def test_text_encoded_for_the_gpu_stays_there_as_rows_of_its_own():
    def encoded(**kwargs):
        encoding = TextEncodingOnTheFly(TextModel())
        encoding.loaded = True
        batch = {'caption': ['a', 'bb'], IS_VIDEO_KEY: [False] * 2, CONTROL_FILE_KEY: [None] * 2}
        with FakeGPU() as gpu:
            batch = encoding(batch, **kwargs)
        return batch['embeds'], batch['lengths'], gpu
    cpu, _, gpu = encoded()
    assert not isinstance(cpu, OnGPU) and gpu.copies_back > 0
    kept, rows, gpu = encoded(device=DEVICE)
    assert isinstance(kept, OnGPU) and gpu.copies_back == 0 and torch.equal(held(kept), cpu)
    # An evaluation keeps its rows for the other quantiles, on the CPU.
    assert not isinstance(encoded(evaluating=True, device=DEVICE)[0], OnGPU)
    weight = torch.nn.Parameter(torch.ones(4))
    assert [tuple(row.shape) for row in rows] == [(1, 4), (2, 4)]
    for row in (kept, *rows):
        assert not held(row).is_inference() and held(row).untyped_storage().nbytes() == held(row).numel() * 4
        (held(row) * weight).sum().backward()
    with torch.inference_mode():
        view = torch.ones(2, 4)
    with pytest.raises(RuntimeError, match='Inference tensors'):
        (view[0] * weight).sum().backward()


class PixelModel:
    config = model_config = {'cache_latents': False}

    def __init__(self):
        self.seen = []

    def get_loader_vae_fn(self, vae):
        return self.get_call_vae_fn(vae)

    def get_vae(self):
        return torch.nn.Linear(2, 2)

    def get_call_vae_fn(self, vae):
        def fn(tensor, control=None):
            self.seen.append(tensor)
            out = tensor.to(DEVICE).mean(1, keepdim=True)
            return {'latents': out if control is None else out + control.to(DEVICE).mean(1, keepdim=True)}
        return fn


@pytest.mark.parametrize('controls, spare, there', [(False, 5 * 48, True), (False, 5 * 48 - 1, False), (True, 5 * 96, True),
                                                    (True, 5 * 96 - 1, False)])
def test_pixels_become_floats_on_the_gpu_in_memory_nothing_has_needed(monkeypatch, controls, spare, there):
    monkeypatch.setattr(vae_on_the_fly, 'spare_memory', lambda device: spare)
    model = PixelModel()
    encoder = VaeOnTheFly(model, caching_batch_size=1)
    encoder.loaded = True

    def encoded(**kwargs):
        model.seen.clear()
        generator = torch.Generator().manual_seed(1)
        pixels = [torch.randint(0, 256, (1, 3, 4, 4), dtype=torch.uint8, generator=generator) for _ in range(2)]
        batch = {PIXELS_KEY: pixels[0], 'mask': None, **({CONTROL_KEY: pixels[1]} if controls else {})}
        with FakeGPU() as gpu:
            return encoder(batch, **kwargs)['latents'], gpu
    cpu, _ = encoded()
    assert not isinstance(cpu, OnGPU) and not isinstance(model.seen[0], OnGPU)
    for call in range(3):
        latents, gpu = encoded(device=DEVICE)
        assert isinstance(latents, OnGPU) and gpu.copies_back == 0 and torch.equal(held(latents), cpu)
        # The first time nobody knows yet what the VAE needs for pixels of this size.
        assert isinstance(model.seen[0], OnGPU) is (there and call > 0)
        converted_there = there and call > 0
        # As uint8, and the 255 they are divided by; or as float32.
        assert gpu.bytes_there == (48 + 4 if converted_there else 4 * 48) * (1 + controls)


def test_the_last_stage_is_sent_rows_of_the_cpu(monkeypatch):
    sent = []
    text, pixels = TextEncodingOnTheFly(TextModel()), VaeOnTheFly(PixelModel())
    monkeypatch.setattr(vae_on_the_fly, 'spare_memory', lambda device: 0)
    for encoder in (text, pixels):
        encoder.loaded, encoder.relay = True, ('send', 1)
        monkeypatch.setattr(encoder, '_send', sent.append)
    text.uncond_relayed = True
    with FakeGPU():
        kept = text({'caption': ['a', 'bb'], IS_VIDEO_KEY: [False] * 2, CONTROL_FILE_KEY: [None] * 2}, device=DEVICE)['embeds']
        latents = pixels({PIXELS_KEY: torch.ones(1, 3, 4, 4, dtype=torch.uint8), 'mask': None}, device=DEVICE)['latents']
    assert isinstance(kept, OnGPU) and isinstance(latents, OnGPU)
    rows, encoded = sent
    assert not any(isinstance(t, OnGPU) for t in (rows['embeds'], *rows['lengths'], encoded['latents']))
    # Of the embeddings the last stage needs the sizes alone.
    assert rows['embeds'].shape == kept.shape and rows['embeds'].isnan().all()
    assert torch.equal(encoded['latents'], held(latents))


def writes_into_its_input(x):
    x[0].mul_(3)
    return x


def with_the_teacher(x):
    from utils.model_teacher import ModelTeacher
    ModelTeacher(None, layers=[writes_into_its_input], select=lambda out: out, device=torch.device('cpu')).run(x)


def in_a_preview(x):
    from utils.preview import StageForwards
    run = StageForwards()
    run.model = types.SimpleNamespace(preview_branch=lambda *command: contextlib.nullcontext())
    run.stages, run.zero_engine, run.pipeline_model = 1, False, writes_into_its_input
    run.engine = types.SimpleNamespace(device=torch.device('cpu'))
    run._forward(x, 'cond', 0)


def with_the_teacher_of_turbo(x):
    from utils.turbo.run import TurboRun
    run = TurboRun.__new__(TurboRun)
    run.model = types.SimpleNamespace(turbo_teacher_branch=lambda *command: contextlib.nullcontext())
    run.stages, run._on_teacher, run.teacher = 1, True, types.SimpleNamespace(layers=[writes_into_its_input])
    run.engine = types.SimpleNamespace(device=torch.device('cpu'))
    run._forward(x, 'cond', 0)


def for_the_features_of_rl(x):
    from utils.rl.features import ModelFeatures
    features = ModelFeatures.__new__(ModelFeatures)
    features.model = types.SimpleNamespace(rl_branch=lambda *command: contextlib.nullcontext())
    features.device, features.layers = torch.device('cpu'), [writes_into_its_input]
    features._through(x, 1)


@pytest.mark.parametrize('forward', [with_the_teacher, in_a_preview, with_the_teacher_of_turbo, for_the_features_of_rl])
def test_a_layer_that_writes_into_its_input_does_not_change_the_batch(forward):
    """Inputs that are on the GPU already are not copied there any more on the way to the layers."""
    x = (torch.ones(2, 3), torch.ones(2))
    forward(x)
    assert torch.equal(x[0], torch.ones(2, 3))
    writes_into_its_input(x)
    assert torch.equal(x[0], torch.full((2, 3), 3.0))


def test_a_uint8_is_the_same_float_on_both_devices():
    every = torch.arange(256, dtype=torch.uint8)
    with FakeGPU():
        got = pixels_from_uint8(every, DEVICE)
        listed = pixels_from_uint8([every, every], DEVICE)
    assert torch.equal(held(got), pixels_from_uint8(every)) and torch.equal(held(listed)[1], held(got))
    # What CUDA does with a division by a number.
    assert not torch.equal(every.float() * torch.tensor(1 / 255), held(got))


def comfy_text_encoder():
    """ComfyUI's encode_token_weights, as models/base.py replaces it, around an encoder that runs on the GPU."""
    import comfy.sd1_clip

    class Encoder(comfy.sd1_clip.ClipTokenWeightEncoder):
        def encode(self, tokens):
            return torch.tensor([[[float(t)] * 4 for t in row] for row in tokens]).to(DEVICE), None, {}
    return Encoder()


def comfy_vae(monkeypatch):
    """ComfyUI's VAE around a network that runs on the GPU."""
    import comfy.model_management
    import comfy.sd
    monkeypatch.setattr(comfy.model_management, 'load_models_gpu', lambda *args, **kwargs: None)
    monkeypatch.setattr(comfy.model_management, 'cuda_device_context', lambda device: contextlib.nullcontext())
    vae = comfy.sd.VAE.__new__(comfy.sd.VAE)
    vae.__dict__.update(
        first_stage_model=types.SimpleNamespace(encode=lambda x: x * 2 + 1),
        patcher=types.SimpleNamespace(get_free_memory=lambda d: 1),
        latent_dim=2, not_video=False, device=DEVICE, vae_dtype=torch.float32, output_device=torch.device('cpu'),
        disable_offload=False, process_input=lambda image: image, memory_used_encode=lambda shape, dtype: 1,
        vae_output_dtype=lambda: torch.float32,
        throw_exception_if_invalid=lambda: None, format_encoded=None, vae_encode_crop_pixels=lambda pixels: pixels)
    return vae


def test_what_comfyui_computed_on_the_gpu_does_not_cross_to_the_cpu_and_back(monkeypatch):
    import comfy.model_management
    encoder, vae = comfy_text_encoder(), comfy_vae(monkeypatch)
    tokens, image = [[(1, 1.0), (2, 1.0)], [(3, 1.0), (4, 1.0)]], torch.rand(2, 4, 4, 3)
    wrapped = base.ModelWrapper(lambda: [vae, None])
    wrapped.load_model_if_needed()
    before = comfy.model_management.intermediate_device
    results = {}
    for device, copies in ((None, 3), (DEVICE, 0)):
        # Text once, and each of the two images by itself: the VAE is told of memory for one.
        for handle in (vae, wrapped):
            with FakeGPU() as gpu, comfy_results_on(device, handle):
                made = encoder.encode_token_weights(tokens)[0], vae.encode(image)
            assert gpu.copies_back == copies and all(isinstance(t, OnGPU) is (device is not None) for t in made)
            results.setdefault(device, made)
    for a, b in zip(results[None], results[DEVICE]):
        assert torch.equal(a, held(b))
    with pytest.raises(ZeroDivisionError), comfy_results_on(DEVICE, vae):
        1 / 0
    assert comfy.model_management.intermediate_device is before and vae.output_device == torch.device('cpu')


def test_the_encoding_of_a_batch_asks_comfyui_for_its_results_on_the_gpu(monkeypatch):
    asked = []

    @contextlib.contextmanager
    def record(device, vae=None):
        asked.append((device, vae))
        yield
    monkeypatch.setattr('utils.text_encoding.comfy_results_on', record)
    monkeypatch.setattr('utils.vae_on_the_fly.comfy_results_on', record)
    monkeypatch.setattr(vae_on_the_fly, 'spare_memory', lambda device: 0)
    text, pixels = TextEncodingOnTheFly(TextModel()), VaeOnTheFly(PixelModel())
    text.loaded = pixels.loaded = True
    with FakeGPU():
        text({'caption': ['a'], IS_VIDEO_KEY: [False], CONTROL_FILE_KEY: [None]}, device=DEVICE)
        pixels({PIXELS_KEY: torch.zeros(1, 3, 4, 4, dtype=torch.uint8), 'mask': None}, device=DEVICE)
    assert asked == [(DEVICE, None), (DEVICE, pixels.vae)]
    assert batch_device.KEY == 'prepare_inputs_on'
