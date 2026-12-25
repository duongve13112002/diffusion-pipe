"""prepare_inputs of every model with its batch on the GPU (fake_gpu.py) against the same on the CPU: no operation over two
devices, nothing copied back, the same values; and the random numbers an evaluation and a preview get there."""
import contextlib
import copy
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from test.fake_gpu import DEVICE, FakeGPU, OnGPU, TwoDevices, held
from test.test_preview_models import FLOW, OTHERS, cosmos, hunyuan_video, importable  # noqa: F401
from utils import preview
from utils.batch_device import HostNoise, to_device
from utils.dataset import split_batch

REPO = str(Path(__file__).parent.parent)


@pytest.fixture(autouse=True)
def keep_the_test_package():
    """models/chroma.py puts a folder with a test.py in front: a process that a later test starts would take it for this
    package."""
    yield
    sys.path.insert(0, REPO)


TEXTS = [torch.randn(5, 12), torch.randn(3, 12)]
MASKS = [torch.ones(5, dtype=torch.long), torch.tensor([1, 1, 0])]
H3 = ('minimax_h3', 'ideogram46', 'minimax_h3_image', 'p_h3_image')
WITH_REFERENCES = ('ideogram46', 'moss', 'minimax_h3_image', 'p_h3_image')


def of_two(batch):
    """The batch of the preview tests with two samples of random values."""
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            value = value.expand(2, *value.shape[1:]).clone() if value.shape[0] == 1 else value
            out[key] = torch.randn_like(value) if value.is_floating_point() and 'mask' not in key else value
        elif torch.is_tensor(value[0]):
            out[key] = MASKS if 'mask' in key else TEXTS
        else:
            out[key] = value * 2
    return out


def as_in_training(name, pipe):
    """The preview tests replace some of a pipeline's functions by ones that make CPU tensors whatever they are given."""
    if name in ('flux', 'flux_control', 'chroma'):
        def ids(bs, h, w, device, dtype):
            out = torch.zeros(h, w, 3)
            out[..., 1] += torch.arange(h)[:, None]
            out[..., 2] += torch.arange(w)[None]
            return out.reshape(h * w, 3).to(device=device, dtype=dtype)
        pipe._prepare_latent_image_ids = ids
    if name in (*H3, 'moss'):
        del pipe.get_conds
    if name.startswith('flux2'):
        import comfy.latent_formats
        pipe.latent_format = comfy.latent_formats.Flux2()
    if name == 'moss':
        pipe.clean_end_schedule = None
    if name == 'p_h3_image':
        pipe.model_config['timestep_sample_method'] = 'uniform'
    if name == 'ltx_video':
        def packed(latents):
            return latents.flatten(2).transpose(1, 2)

        def prepare_conditioning(conditioning_items, init_latents, **kwargs):
            tokens = packed(init_latents)
            return tokens, torch.zeros(len(tokens), 3, tokens.shape[1], device=init_latents.device), None, 0
        pipe.prepare_conditioning = prepare_conditioning
        pipe.patchifier = SimpleNamespace(patchify=lambda latents: (packed(latents), None))
    if name == 'hidream':
        def tokenizer(caption, **kwargs):
            return SimpleNamespace(input_ids=torch.zeros(len(caption), 4, dtype=torch.long),
                                   attention_mask=torch.ones(len(caption), 4))
        tokenizer.model_max_length = 128
        pipe.diffusers_pipeline.tokenizer_4 = tokenizer
    if name.startswith('sdxl'):
        pipe._get_input_ids = lambda caption, tokenizer: torch.zeros(len(caption), 7, dtype=torch.long)


def cases(build, monkeypatch):
    """(what, pipeline, batch) of a model: with and without a mask, and what else its batches can hold."""
    pipe, shape, batch = build(monkeypatch) if build in (hunyuan_video, cosmos) else build()
    name, shape = build.__name__, (2, *shape[1:])
    as_in_training(name, pipe)
    batch = {'latents': torch.randn(shape), 'caption': ['a cat', 'two dogs'], 'mask': None, **of_two(batch)}
    if name in H3:
        batch.update(text_embeds_0=TEXTS, attention_mask_0=MASKS)
    if name in ('minimax_h3_image', 'p_h3_image'):
        batch['token_tags_0'] = [torch.ones(5, dtype=torch.long), torch.tensor([1, 0, 1])]
    scale = 16 if name in ('ideogram46', 'moss') else 8
    mask = (torch.rand(2, shape[-2] * scale, shape[-1] * scale) > 0.3).to(torch.float16)
    variants = ('i2v', 'flf2v', 'i2v_v2', 't2v') if name == 'wan' else (None,)
    for variant in variants:
        if variant is not None:
            pipe = copy.copy(pipe)
            pipe.model_type = variant
        yield f'{variant or name}', pipe, batch
        yield f'{variant or name} masked', pipe, {**batch, 'mask': mask}
    if name.startswith('flux2'):
        yield 'control', pipe, {**batch, 'control_latents': torch.randn(shape)}
    if name == 'minimax_h3':
        yield 'audio', pipe, {**batch, 'audio_latents': [torch.randn(1, 32, 2, 9), None]}
        guided = copy.copy(pipe)
        guided.cfg, guided.uncond_dict = 3.0, {'text_embeds_0': TEXTS[0], 'attention_mask_0': MASKS[0]}
        yield 'cfg', guided, batch
    if name in WITH_REFERENCES:
        if name == 'ideogram46':
            batch = {**batch, 'latents': torch.randn(2, 128, 6, 8),
                     'control_latents': [torch.randn(128, 6, 8), torch.randn(128, 4, 4)],
                     'control_latents_2': [None, torch.randn(128, 4, 6)],
                     'text_embeds_0': [torch.randn(9, 12), torch.randn(7, 12)],
                     'attention_mask_0': [torch.ones(9, dtype=torch.long), torch.ones(7, dtype=torch.long)]}
        else:
            pipe.vae_latent_keys = ('latents', 'control_latents', 'control_latents_2')
            batch = {**batch, 'control_latents': [torch.randn(shape[1:]), torch.randn(shape[1:])],
                     'control_latents_2': [None, torch.randn(*shape[1:-2], 4, 6)]}
        yield 'references', pipe, batch


def inputs_of(pipe, batch, quantile, seed=5):
    """What the engine gets for the batch in two micro batches, flat."""
    torch.manual_seed(seed)
    random.seed(seed)
    made = pipe.prepare_inputs(dict(batch), timestep_quantile=quantile)
    return [t for features, label in split_batch(made, 2) for t in (*pipe.trim_micro_batch(features), *label)]


def assert_same(got, expected):
    assert len(got) == len(expected)
    for a, b in zip(got, expected):
        assert (a is None) == (b is None)
        if a is not None:
            a, b = held(a), held(b)
            assert a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)


def check(pipe, batch):
    for quantile in (None, 0.3):
        with FakeGPU():
            expected = inputs_of(pipe, batch, quantile)
        with FakeGPU(shared_generator=True) as gpu:
            on_gpu = to_device(batch, DEVICE)
            assert_same(inputs_of(pipe, on_gpu, quantile), expected)
        assert gpu.bytes_there > 0 and gpu.copies_back == 0
        if quantile is not None:
            with FakeGPU() as gpu, HostNoise():
                assert_same(inputs_of(pipe, to_device(batch, DEVICE), quantile), expected)
            assert gpu.draws == 0


every_model = pytest.mark.parametrize('build', FLOW + OTHERS, ids=lambda f: f.__name__)


@every_model
def test_a_batch_on_the_gpu_gives_the_inputs_it_gives_on_the_cpu(build, monkeypatch, importable):  # noqa: F811
    for what, pipe, batch in cases(build, monkeypatch):
        try:
            check(pipe, batch)
        except Exception as error:
            raise AssertionError(what) from error


@every_model
def test_a_forward_of_a_preview_gets_the_same_inputs_on_the_gpu(build, monkeypatch, importable):  # noqa: F811
    for what, pipe, batch in cases(build, monkeypatch):
        if batch['mask'] is not None:
            continue
        if 'audio_latents' in batch and torch.is_tensor(batch['audio_latents'][0]):
            batch['audio_latents'] = batch['audio_latents'][:1] * 2
        denoiser = preview.Denoiser(pipe, {'cond': batch})
        x = torch.randn(denoiser.like.shape)
        with preview.sampling_noise_levels(pipe), torch.no_grad():
            pipe.layer_inputs_device = None
            with FakeGPU():
                expected = denoiser.features(x, 0.4, 'cond')
            pipe.layer_inputs_device = DEVICE
            with FakeGPU() as gpu:
                got = denoiser.features(x, 0.4, 'cond')
        assert_same(got, expected)
        assert gpu.copies_back == gpu.draws == 0 and gpu.bytes_there > 0, what


@every_model
def test_the_last_stage_makes_the_same_label_without_the_embeddings(build, monkeypatch, importable):  # noqa: F811
    from utils.text_encoding import label_rows
    left_out = 0
    for what, pipe, batch in cases(build, monkeypatch):
        media = {key: value for key, value in batch.items() if 'latents' in key or key == 'mask'}
        for quantile in (None, 0.3):
            made = []
            for given in (batch, {**label_rows(batch), **media}):
                torch.manual_seed(5)
                random.seed(5)
                features, label = pipe.prepare_inputs(dict(given), timestep_quantile=quantile)
                made.append((features, label, torch.rand(3)))
            (features, label, drawn), (bare, same, as_many) = made
            assert_same(same, label)
            assert torch.equal(drawn, as_many), what
            assert [None if t is None else t.shape for t in bare] == [None if t is None else t.shape for t in features], what
            left_out += sum(t is not None and bool(t.is_floating_point() and t.isnan().any()) for t in bare)
    # SDXL encodes its captions in the first layer.
    assert left_out or build.__name__.startswith('sdxl')


class Toy:
    """A prepare_inputs with one mistake or another."""

    def __init__(self, noise):
        self.noise = noise

    def prepare_inputs(self, inputs, timestep_quantile=None):
        latents = inputs['latents']
        return (latents + self.noise(latents),), (latents, None)

    def trim_micro_batch(self, features):
        return features


def test_the_check_refuses_what_a_gpu_refuses_and_sees_a_copy_back():
    batch = {'latents': torch.randn(2, 3, 4), 'mask': None}
    check(Toy(torch.randn_like), batch)
    with pytest.raises(TwoDevices):
        check(Toy(lambda x: torch.randn(x.shape)), batch)
    with pytest.raises(AssertionError):
        check(Toy(lambda x: torch.randn_like(x.cpu()).to(x.device)), batch)


def test_without_host_noise_the_gpu_draws_other_numbers():
    batch = {'latents': torch.randn(2, 3, 4), 'mask': None}
    pipe = Toy(torch.randn_like)
    expected = inputs_of(pipe, batch, 0.3)
    for inside, same in ((contextlib.nullcontext(), False), (HostNoise(), True)):
        with FakeGPU() as gpu, inside:
            got = inputs_of(pipe, to_device(batch, DEVICE), 0.3)
        assert torch.equal(held(got[0]), expected[0]) is same and (gpu.draws > 0) is not same


@pytest.mark.parametrize('draw', [
    lambda x, **k: torch.randn_like(x), lambda x, **k: torch.rand_like(x),
    lambda x, **k: torch.randn_like(x, dtype=torch.float64), lambda x, **k: torch.randn_like(input=x),
    lambda x, **k: torch.randn(x.shape, **k), lambda x, **k: torch.randn(3, 2, **k),
    lambda x, **k: torch.rand(4, dtype=torch.float64, **k), lambda x, **k: torch.randint(0, 100, (7,), **k),
    lambda x, **k: torch.randn_like(torch.zeros(4), **k)])
def test_host_noise_gives_the_cpus_numbers_in_every_form(draw):
    # Its rows lie across memory, as LTX-Video's packed latents do: randn_like fills memory in order.
    x = torch.zeros(3, 4, 5).permute(0, 2, 1)
    torch.manual_seed(3)
    expected = draw(x)
    assert not torch.equal(expected, draw(x))
    with FakeGPU() as gpu, HostNoise():
        torch.manual_seed(3)
        got = draw(x.to(DEVICE), device=DEVICE)
    assert isinstance(got, OnGPU) and got.dtype == expected.dtype and torch.equal(held(got), expected) and gpu.draws == 0


def test_host_noise_leaves_a_given_generator_and_the_cpu_alone():
    with HostNoise():
        torch.manual_seed(3)
        a = torch.randn(4), torch.randn_like(torch.zeros(2, 3))
        b = torch.randn(4, generator=torch.Generator().manual_seed(8))
    torch.manual_seed(3)
    assert torch.equal(a[0], torch.randn(4)) and torch.equal(a[1], torch.randn(2, 3))
    assert torch.equal(b, torch.randn(4, generator=torch.Generator().manual_seed(8)))
    with FakeGPU() as gpu, HostNoise():
        torch.randn(4, generator=torch.Generator(), device=DEVICE)
    assert gpu.draws == 1


def pixels(*shape):
    return (torch.rand(*shape) * 255).to(torch.uint8)


def test_iris_and_its_mask(tmp_path):
    from test import test_iris
    test_iris.write_checkpoint(tmp_path)
    pipe = test_iris.make_pipeline(tmp_path, cache_text_embeddings=True)
    text, _ = test_iris.random_text(2, [3, 7])
    batch = {'latents': pixels(2, 3, 32, 48), 'prompt_embeds': [text[0, :3], text[1, :7]], 'caption': ['a', 'b'], 'mask': None}
    check(pipe, batch)
    check(pipe, {**batch, 'mask': (torch.rand(2, 32, 48) > 0.3).to(torch.float16)})
    with FakeGPU():
        features, _ = pipe.prepare_inputs(to_device(batch, DEVICE))
    # The padded text and its mask.
    assert all(isinstance(t, OnGPU) for t in features[2:4])


def test_beers_images_masks_edits_and_conversations(tmp_path, monkeypatch):
    from test import beers_fixtures
    beers_fixtures.write_checkpoint(tmp_path)
    pipe = beers_fixtures.make_pipeline(tmp_path, monkeypatch)
    batch = {'latents': pixels(2, 3, 64, 96), 'caption': ['a cat', 'a longer dog caption'], 'mask': None}
    check(pipe, batch)
    masked = {**batch, 'mask': (torch.rand(2, 64, 96) > 0.3).to(torch.float16)}
    references = {'control_latents': [pixels(3, 64, 64), pixels(3, 64, 96)]}
    for case in (masked, {**batch, **references}, {**masked, **references}):
        check(pipe, case)
    fragments = [('image', None, False), ('text', 'what', False), ('text', 'a cat', True)]
    row = {'fragments': fragments, 'images': [pixels(3, 64, 64)], 'sizes': [(64, 64)]}
    check(pipe, {'conversation': [row] * 2, 'mask': None})


@pytest.mark.parametrize('stages', [1, 2])
def test_the_blended_teacher_of_anima(stages):
    from test.test_anima_teacher_pipeline import _batch, _pipe
    pipe, *_ = _pipe(stages)
    # The teacher stays on the CPU, there being no other place; what is on the GPU is the blend around it.
    pipe._ensure_teacher_device = lambda: None

    def made(batch):
        torch.manual_seed(7)
        features, label = pipe.prepare_inputs(batch)
        return *features, *label
    with FakeGPU():
        expected = made(_batch())
    with FakeGPU(shared_generator=True):
        got = made(to_device(_batch(), DEVICE))
    for a, b in zip(got, expected, strict=True):
        assert torch.equal(held(a), b)


def ltx(monkeypatch, frames=3, **config):
    from test.test_preview_models import ltx_video
    pipe, shape, batch = ltx_video()
    as_in_training('ltx_video', pipe)
    pipe.model_config.clear()
    pipe.model_config.update(config)
    return pipe, {'latents': torch.randn(2, 16, frames, 6, 8), **of_two(batch)}


def test_the_mask_of_ltx_video_lies_over_every_frame(monkeypatch):
    pipe, batch = ltx(monkeypatch)
    mask = torch.zeros(2, 12, 16)
    mask[0, :4, 2:6] = 1
    mask[1, 6:, :] = 1
    _, (target, made) = pipe.prepare_inputs({**batch, 'mask': mask})
    assert made.shape == target.shape == (2, 3 * 6 * 8, 16)
    small = torch.zeros(2, 6, 8)
    small[0, :2, 1:3] = 1
    small[1, 3:, :] = 1
    assert torch.equal(made.view(2, 3, 6, 8, 16), small[:, None, :, :, None].expand(2, 3, 6, 8, 16))


def test_the_first_frame_of_ltx_video_leaves_the_mask_and_the_others_keep_it(monkeypatch):
    pipe, batch = ltx(monkeypatch, first_frame_conditioning_p=1.0)
    mask = torch.ones(2, 6, 8)
    mask[1, 0] = 0
    _, (_, made) = pipe.prepare_inputs({**batch, 'mask': mask})
    made = made.view(2, 3, 6, 8, 16)
    assert not made[:, 0].any() and torch.equal(made[:, 1:], mask[:, None, :, :, None].expand(2, 2, 6, 8, 16))
    assert mask[0].all()
    assert pipe.draws_the_mask and not ltx(monkeypatch)[0].draws_the_mask


def test_a_row_of_minimax_h3_without_audio_is_silence(monkeypatch, importable):  # noqa: F811
    """What it is given is noised and trained on, or masked: never what memory held before."""
    from test.test_preview_models import minimax_h3
    empty = torch.empty
    monkeypatch.setattr(torch, 'empty', lambda *size, **k: empty(*size, **k).fill_(float('nan')))
    _, pipe, batch = next(case for case in cases(minimax_h3, monkeypatch) if case[0] == 'audio')
    assert batch['audio_latents'][1] is None
    made = inputs_of(pipe, batch, None)
    assert all(torch.isfinite(t).all() for t in made if t is not None and t.is_floating_point())


def test_the_rotary_table_of_hunyuan_video_is_computed_once_per_size_and_crosses_once(importable):  # noqa: F811
    from models import hunyuan_video as module
    transformer = torch.nn.Module()
    vars(transformer).update(patch_size=[1, 2, 2], hidden_size=48, heads_num=3, rope_dim_list=[4, 6, 6])
    small, again, large = (module.get_rotary_pos_embed(transformer, 5, 64, width) for width in (96, 96, 128))
    assert small is again and small[0].shape == (2 * 4 * 6, 16) and large[0].shape == (2 * 4 * 8, 16)
    module._rotary_tables.cache_clear()
    fresh = module.get_rotary_pos_embed(transformer, 5, 64, 96)
    assert fresh is not small and all(torch.equal(a, b) for a, b in zip(small, fresh))
    pipe = module.HunyuanVideoPipeline.__new__(module.HunyuanVideoPipeline)
    pipe.config = {'model': {}}
    pipe.model_config, pipe.transformer = {}, transformer
    batch = {'latents': torch.randn(3, 4, 2, 8, 12), 'prompt_embeds_1': torch.randn(3, 5, 12),
             'prompt_attention_mask_1': torch.ones(3, 5), 'prompt_embeds_2': torch.randn(3, 12), 'mask': None}
    with FakeGPU() as gpu:
        batch = to_device(batch, DEVICE)
        before = gpu.bytes_there
        cos = pipe.prepare_inputs(batch)[0][5]
    table = small[0].numel() * 4
    assert cos.shape == (3, 48, 16) and torch.equal(held(cos)[2], small[0]) and 2 * table <= gpu.bytes_there - before < 3 * table
