"""MOSS-Image with reference images around the layers: the text encoder with its vision tower against ComfyUI's Text
Encode MOSS-Image Edit node, the dataset (cached and on the fly), the noisy batch, the teacher, the previews."""

import json
import math
import types
import zlib

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp
from PIL import Image

import comfy.model_management
import comfy.sd
import comfy.supported_models_base
from comfy.text_encoders import moss_image as comfy_moss
from comfy.text_encoders import qwen35
from comfy_extras import nodes_moss_image

import utils.dataset as dataset_util
from models import moss_image as mi
from models.base import vision_tokens
from test.packed_workers import packed_if_asked
from test.test_distillation import cfg, distilling_pipeline
from test.test_moss_image import (SAMPLE_CASES, TINY_TEXT, bare_pipeline, diffusers_dir, forward_inputs, make_pipeline,
                                  reference_loop, sampling_pipeline, tiny_reference)
from test.test_moss_image import single_process  # noqa: F401  (autouse here too)
from test.test_moss_reference import comfy_forward, latents_of
from test.test_vae_on_the_fly import local_workers, run_caching  # noqa: F401
from utils import fp8_training, model_teacher
from utils.stream_loss import StreamMetrics
from utils.text_encoding import TextEncodingOnTheFly, encodes_text_in_loader
from utils.vae_on_the_fly import VaeOnTheFly, encodes_vae_in_loader

TINY_VISION = dict(hidden_size=32, num_heads=2, intermediate_size=48, depth=2)


def tiny_qwen():
    overrides = {k: v for k, v in TINY_TEXT.items() if k != 'linear_conv_kernel_dim'}
    return dict(overrides, lm_head=False, vision=TINY_VISION)


@pytest.fixture(scope='module')
def encoders():
    """(ours loaded by load_text_encoder, ComfyUI's own MOSS-Image text encoder), one tiny Qwen3.5 with random weights."""
    patch = pytest.MonkeyPatch()
    patch.setitem(qwen35.QWEN35_MODELS, 'qwen35_9b', tiny_qwen())
    try:
        target = comfy.supported_models_base.ClipTarget(comfy_moss.MOSSImageTokenizer, comfy_moss.te(torch.float32))
        theirs = comfy.sd.CLIP(target, state_dict=[], disable_dynamic=True)
        torch.manual_seed(0)
        model = theirs.cond_stage_model.qwen35_9b.transformer
        with torch.no_grad():
            for name, p in model.named_parameters():
                p.copy_((1.0 if p.ndim == 1 and 'norm' in name else 0.0) + 0.05 * torch.randn_like(p))
        state = {k: v.clone() for k, v in model.state_dict().items()}
        patch.setattr(mi, 'read_component', lambda path, name: (dict(state), None))
        patch.setattr(mi, 'text_encoder_state', mi.qwen35_comfy_layout)
        yield mi.load_text_encoder('tiny', vision=True), theirs, state
    finally:
        patch.undo()


def write_image(path, size, seed=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.random.default_rng(seed).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    return str(path)


def text_pipeline(clip, **model_config):
    pipe = bare_pipeline(model_config)
    pipe.text_dim = 64
    pipe.text_encoders = [clip]
    return pipe


@pytest.mark.parametrize('caption', ['make the sky red', '  two spaces before, one after ', '', 'says <|image_pad|> itself'])
@pytest.mark.parametrize('sizes', [[], [(900, 500)], [(40, 70), (384, 384), (1000, 333)]], ids=['none', 'one', 'three'])
def test_the_text_encoder_sees_the_pictures_as_comfyuis_node_shows_them(encoders, tmp_path, sizes, caption):
    if 'image_pad' in caption and not sizes:
        pytest.skip('a caption that spells the token needs a picture to be told apart from')
    ours, theirs, _ = encoders
    paths = [write_image(tmp_path / f'{i}.png', size, i) for i, size in enumerate(sizes)]
    pipe = text_pipeline(ours)
    got = pipe.encode_prompt(ours, caption, [mi.load_vision_picture(path) for path in paths])
    if sizes:
        # The small one is given to the node already enlarged, as the docs say to (next test).
        images = {f'image_{i}': mi.to_pixels(Image.open(path))[None] if math.prod(size) >= mi.VISION_PIXELS
                  else mi.load_vision_picture(path) for i, (path, size) in enumerate(zip(paths, sizes))}
        expected = nodes_moss_image.TextEncodeMOSSImageEdit.execute(theirs, caption, 'ai-toolkit', images)[0][0][0]
    else:
        expected = theirs.encode_from_tokens(theirs.tokenize(caption))
    torch.testing.assert_close(got.float(), expected[0].float(), rtol=1e-5, atol=1e-5)
    # The count the cut works with is the embedding's length.
    assert ours.tokenizer.last_untruncated_length == got.shape[0]


@pytest.mark.parametrize('size', [(256, 192), (60, 200)])
def test_a_small_picture_looks_as_it_does_scaled_to_the_image_first(tmp_path, size):
    """The docs have ComfyUI users scale every reference to the area of the image to make; the node shrinks that."""
    x, y = np.meshgrid(np.linspace(0, 6, size[0]), np.linspace(0, 6, size[1]))
    image = Image.fromarray(np.stack([127 + 120 * np.sin(x), 127 + 120 * np.cos(y), 40 * x], -1).astype(np.uint8))
    image.save(tmp_path / 'small.png')
    scaled = mi.scale_to_area(image, 1024 * 1024)
    scaled.save(tmp_path / 'scaled.png')
    small, expected = (mi.load_vision_picture(tmp_path / name) for name in ('small.png', 'scaled.png'))
    assert abs(small.shape[1] - expected.shape[1]) <= 6 and abs(small.shape[2] - expected.shape[2]) <= 6
    assert abs(small.shape[1] * small.shape[2] / mi.VISION_PIXELS - 1) < 0.01
    small = torch.nn.functional.interpolate(small.movedim(-1, 1), expected.shape[1:3], mode='bilinear').movedim(1, -1)
    assert (small - expected).abs().mean() < 0.01 and 0 <= small.min() and small.max() <= 1


def test_the_cut_takes_the_caption_and_never_a_picture(encoders):
    ours, _, _ = encoders
    pictures = [torch.rand(1, 384, 384, 3) for _ in range(3)]
    pipe = text_pipeline(ours)
    tokens = pipe.tokenize('word ' * 6000, ours.tokenizer, pictures)['qwen35_9b'][0]
    images = [t[0]['data'] for t in tokens if isinstance(t[0], dict)]
    assert [id(i) for i in images] == [id(p) for p in pictures]
    assert len(tokens) - 3 + sum(map(vision_tokens, pictures)) == mi.MAX_TEXT_TOKENS
    assert ours.tokenizer.last_untruncated_length > mi.MAX_TEXT_TOKENS


def test_the_largest_number_of_pictures_leaves_room_for_a_caption():
    # The most vision tokens a picture of VISION_PIXELS can have, whatever its shape.
    most = max(vision_tokens(torch.empty(1, max(1, round(384 * r)), max(1, round(384 / r)), 3))
               for r in np.linspace(0.2, 5, 400))
    assert mi.REFERENCE_IMAGE_LIMIT * (most + 6) < mi.MAX_TEXT_TOKENS - 200


def test_a_text_encoder_file_without_its_vision_tower_is_named(encoders, monkeypatch):
    _, _, state = encoders
    monkeypatch.setitem(qwen35.QWEN35_MODELS, 'qwen35_9b', tiny_qwen())
    monkeypatch.setattr(mi, 'text_encoder_state', mi.qwen35_comfy_layout)
    text_only = {k: v for k, v in state.items() if not k.startswith('visual.')}
    monkeypatch.setattr(mi, 'read_component', lambda path, name: (dict(text_only), None))
    with pytest.raises(ValueError, match='some/te.safetensors is a Qwen3.5-9B without its vision tower'):
        mi.load_text_encoder('some/te.safetensors', vision=True)
    broken = {k: v for k, v in state.items() if k != 'visual.pos_embed.weight'}
    monkeypatch.setattr(mi, 'read_component', lambda path, name: (dict(broken), None))
    with pytest.raises(ValueError, match='1 weights of the vision tower are missing, e.g. visual.pos_embed.weight'):
        mi.load_text_encoder('some/te.safetensors', vision=True)
    # Without references neither file is refused, and no tower is built.
    clip = mi.load_text_encoder('some/te.safetensors')
    assert clip.cond_stage_model.qwen35_9b.transformer.visual is None


def test_fp8_leaves_the_vision_tower_in_its_dtype(encoders):
    ours, _, _ = encoders
    names = fp8_training._layer_stack_linears(ours.cond_stage_model)
    assert names and not any('visual' in name for name in names)
    ours.cond_stage_model.qwen35_9b.transformer.visual.fp8_keep_dtype = False
    try:
        assert any('visual' in name for name in fp8_training._layer_stack_linears(ours.cond_stage_model))
    finally:
        ours.cond_stage_model.qwen35_9b.transformer.visual.fp8_keep_dtype = True


# The dataset: a text-to-image directory next to one with references, an image of which lacks its second picture.

@pytest.fixture
def on_cpu(monkeypatch):
    to = torch.Tensor.to
    monkeypatch.setattr(torch.Tensor, 'to', lambda self, *args, **kwargs: to(
        self, *['cpu' if isinstance(a, str) and a.startswith('cuda') else a for a in args], **kwargs))


def make_data(root, count=2):
    for i in range(count):
        for name, size in (('plain', (64, 64)), ('edit', (64, 64)), ('ref1', (200, 100)), ('ref2', (50, 90))):
            if name == 'ref2' and i == 1:
                continue
            write_image(root / name / f'{i}.png', size, seed=zlib.crc32(f'{name}{i}'.encode()) % 1000)
        for name in ('plain', 'edit'):
            (root / name / f'{i}.txt').write_text(f'{name} number {i}')


def mixed_config(root, **edit):
    return {'resolutions': [64], 'enable_ar_bucket': False, 'directory': [
        {'path': str(root / 'plain'), 'num_repeats': 1, 'size_buckets': [[64, 64, 1]], 'caption_dropout_rate': 0.0},
        {'path': str(root / 'edit'), 'num_repeats': 1, 'size_buckets': [[64, 64, 1]], 'caption_dropout_rate': 0.0,
         'control_path': str(root / 'ref1'), 'control_path_2': str(root / 'ref2'), 'allow_missing_controls': True, **edit}]}


def run_pipeline(clip, config, monkeypatch, **model_config):
    pipe = text_pipeline(clip, vae_dtype='float32', **model_config)
    pipe.config = {'model': pipe.model_config}
    pipe.cache_text_embeddings = model_config.get('cache_text_embeddings', True)
    pipe.vae = types.SimpleNamespace(load_model_if_needed=lambda: None)
    clip.load_model_if_needed = lambda: None
    pipe.text_encoder_path = 'tiny'
    # 16 x 16 pixels -> 128 channels, a stand-in for the VAE that keeps where each pixel was.
    pipe.vae_encode = lambda pixels, vae: torch.nn.functional.avg_pool2d(pixels, 16).repeat(1, 43, 1, 1)[:, :128]
    pipe.noise_sampler = mi.NoiseLevelSampler('logit_normal', 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    monkeypatch.setattr(type(pipe), 'vae_cache_key', lambda self: 'tiny')
    monkeypatch.setattr(type(pipe), 'text_encoder_cache_key', lambda self, i: 'tiny')
    pipe.prepare_for_datasets([config])
    return pipe


def run_batches(pipe, config):
    ds = dataset_util.Dataset(config, pipe)
    text = TextEncodingOnTheFly(pipe) if encodes_text_in_loader(pipe) else None
    vae = VaeOnTheFly(pipe, 1) if encodes_vae_in_loader(pipe) else None
    manager = run_caching(pipe, ds, config)
    for i in range(1, len(manager.text_encoders) + 1):
        ds.cache_text_embeddings(None, i)
    ds.post_init(0, 1, {None: 2}, 1, {None: 2})
    result = []
    for k in range(len(ds)):
        batch = ds[k]
        for step in (vae, text):
            batch = batch if step is None else step(batch)
        result.append(batch)
    return ds, result


def by_kind(result):
    plain, = [b for b in result if 'control_latents' not in b]
    edit, = [b for b in result if 'control_latents' in b]
    return plain, edit


def rows_by_name(batch, key):
    return {spec[1].rsplit('/', 1)[-1]: batch[key][i] for i, spec in enumerate(batch['image_spec'])}


@pytest.mark.parametrize('cache_text', [True, False], ids=['caching', 'on the fly'])
def test_prompts_with_and_without_pictures_go_through_the_encoder_together(encoders, tmp_path, monkeypatch, cache_text):
    ours, _, _ = encoders
    files = [write_image(tmp_path / f'{i}.png', size, i) for i, size in enumerate([(300, 200), (90, 160), (128, 128)])]
    pipe = text_pipeline(ours)
    pipe.cache_text_embeddings, pipe.drops_reference_captions = cache_text, True
    captions = ['make the sky red', 'a caption without a picture, longer than the others are', 'put the first into the second']
    paths = [files[0], None, files[1:]]
    alone = [pipe.encode_prompt(ours, caption, [mi.load_vision_picture(path) for path in names])
             for caption, names in zip(captions, [files[:1], [], files[1:]])]
    calls = []
    encode = ours.cond_stage_model.encode_token_weights
    monkeypatch.setattr(ours.cond_stage_model, 'encode_token_weights',
                        lambda tokens: calls.append(len(tokens['qwen35_9b'])) or encode(tokens))
    result = pipe.get_call_text_encoder_fn(ours)(captions, [False] * 3, paths)
    # Caching keeps what a dropped caption leaves too: its pictures.
    assert calls == ([3, 3] if cache_text else [3]) and ('empty_prompt_embeds' in result) is cache_text
    if cache_text:
        empty = pipe.encode_prompt(ours, '', [mi.load_vision_picture(path) for path in files[1:]])
        got = result['empty_prompt_embeds'][2]
        assert got.shape == empty.shape and (got - empty).float().norm() < 1e-5 * empty.float().norm()
    for got, expected in zip(result['prompt_embeds'], alone, strict=True):
        assert got.shape == expected.shape and (got - expected).float().norm() < 1e-5 * expected.float().norm()
        # A row of its own, not a view of the whole batch.
        assert got.untyped_storage().nbytes() == got.nbytes


@pytest.mark.parametrize('cache_latents', [True, False], ids=['cached latents', 'VAE on the fly'])
@pytest.mark.parametrize('cache_text', [True, False], ids=['cached text', 'text on the fly'])
def test_a_mixed_dataset_gives_text_to_image_and_reference_batches(encoders, tmp_path, monkeypatch, on_cpu, cache_text, cache_latents):
    ours, _, _ = encoders
    make_data(tmp_path)
    config = mixed_config(tmp_path)
    pipe = run_pipeline(ours, config, monkeypatch, cache_text_embeddings=cache_text, cache_latents=cache_latents)
    _, result = run_batches(pipe, config)
    assert len(result) == 2
    plain, edit = by_kind(result)

    latents = rows_by_name(edit, 'control_latents')
    # 200 x 100 at the area of 64 x 64: 90.5 x 45.3 -> 96 x 48 pixels, enlarged or shrunk alike, in latents of 16.
    assert {k: tuple(v.shape) for k, v in latents.items()} == {'0.png': (128, 3, 6), '1.png': (128, 3, 6)}
    second = rows_by_name(edit, 'control_latents_2')
    assert tuple(second['0.png'].shape) == (128, 5, 3) and second['1.png'] is None
    image = mi.scale_to_area(Image.open(tmp_path / 'ref2' / '0.png').convert('RGB'), 64 * 64)
    expected = pipe.vae_encode(mi.to_pixels(image).movedim(-1, 0)[None], None)[0]
    torch.testing.assert_close(second['0.png'].float(), expected, rtol=0, atol=1e-6)

    # The text: with the pictures the sample has, and none in the other directory.
    embeds = rows_by_name(edit, 'prompt_embeds')
    for i, names in enumerate((['ref1', 'ref2'], ['ref1'])):
        pictures = [mi.load_vision_picture(tmp_path / name / f'{i}.png') for name in names]
        torch.testing.assert_close(embeds[f'{i}.png'].float(), pipe.encode_prompt(ours, f'edit number {i}', pictures).float())
    plain_embeds = rows_by_name(plain, 'prompt_embeds')
    torch.testing.assert_close(plain_embeds['0.png'].float(), pipe.encode_prompt(ours, 'plain number 0').float())
    assert not any(key.startswith('empty_') for batch in result for key in batch)

    features, label = pipe.prepare_inputs(plain)
    assert len(features) == 4 and len(label) == 2
    features, label = pipe.prepare_inputs(edit)
    assert len(features) == 6 and len(label) == 2 and features[5].shape == (2, 2, 2)


@pytest.mark.parametrize('cache_text', [True, False], ids=['cached text', 'text on the fly'])
def test_a_dropped_caption_keeps_its_pictures(encoders, tmp_path, monkeypatch, on_cpu, cache_text):
    ours, _, _ = encoders
    make_data(tmp_path)
    config = mixed_config(tmp_path, caption_dropout_rate=1.0)
    config['directory'][0]['caption_dropout_rate'] = 1.0
    pipe = run_pipeline(ours, config, monkeypatch, cache_text_embeddings=cache_text)
    assert pipe.drops_reference_captions
    _, result = run_batches(pipe, config)
    plain, edit = by_kind(result)
    embeds = rows_by_name(edit, 'prompt_embeds')
    for i, names in enumerate((['ref1', 'ref2'], ['ref1'])):
        pictures = [mi.load_vision_picture(tmp_path / name / f'{i}.png') for name in names]
        torch.testing.assert_close(embeds[f'{i}.png'].float(), pipe.encode_prompt(ours, '', pictures).float())
    torch.testing.assert_close(plain['prompt_embeds'][0].float(), pipe.encode_prompt(ours, '').float())
    assert set(plain['caption'] + edit['caption']) == {''}
    assert not any(key.startswith('empty_') for batch in result for key in batch)


def test_only_a_directory_with_references_gets_another_text_cache(encoders, tmp_path, monkeypatch):
    ours, _, _ = encoders
    make_data(tmp_path)
    keys = []
    monkeypatch.setattr(dataset_util.DirectoryDataset, 'cache_text_embeddings', lambda self, *args, **kwargs: (
        setattr(self, 'uncond_dict', {}),
        keys.append((self.control_path is not None, kwargs['text_encoder_key'], kwargs['identity']))))

    def cached_keys(config):
        keys.clear()
        pipe = run_pipeline(ours, config, monkeypatch)
        dataset_util.Dataset(config, pipe).cache_text_embeddings(None, 1)
        return dict((is_edit, rest) for is_edit, *rest in keys)

    alone = mixed_config(tmp_path)
    del alone['directory'][1]
    before = cached_keys(alone)[False]
    mixed = cached_keys(mixed_config(tmp_path))
    assert mixed[False] == before and all(key.endswith('|pictures-v2|147456') for key in mixed[True])
    dropping = cached_keys(mixed_config(tmp_path, caption_dropout_rate=0.1))
    assert dropping[False] == before and all(key.endswith('|pictures-v2|147456|empty-prompt') for key in dropping[True])


def test_the_loader_encodes_the_captions_with_references_or_without(tmp_path, encoders, monkeypatch):
    make_data(tmp_path)
    mixed = mixed_config(tmp_path)
    alone = {**mixed, 'directory': mixed['directory'][:1]}
    pipe = run_pipeline(encoders[0], alone, monkeypatch, cache_text_embeddings=False)
    assert encodes_text_in_loader(pipe) and not pipe.has_references and not pipe.drops_reference_captions
    # An eval dataset with references is enough to need the pictures.
    pipe.prepare_for_datasets([alone, mixed])
    assert encodes_text_in_loader(pipe) and pipe.has_references and pipe.fp8_text_encoders() == []


def test_the_number_of_references_is_checked(tmp_path):
    pipe = bare_pipeline()
    pipe.max_control_images = 2
    directory = {'path': 'a', 'control_path': 'b', 'control_path_2': 'c', 'control_path_3': 'd'}
    pipe.prepare_for_datasets([{'directory': [directory]}])
    with pytest.raises(ValueError, match='a has 3 reference images .* max_reference_images is 2'):
        pipe.model_specific_dataset_config_validation({'directory': [directory]})
    del directory['control_path_3']
    pipe.model_specific_dataset_config_validation({'directory': [directory]})
    with pytest.raises(RuntimeError, match='prepare_for_datasets'):
        bare_pipeline().model_specific_dataset_config_validation({'directory': [directory]})


@pytest.mark.parametrize('value', [0, 21, 2.0, True, 'ten'])
def test_max_reference_images_must_be_a_number_the_text_encoder_has_room_for(value, tmp_path):
    with pytest.raises(ValueError, match='max_reference_images must be a whole number from 1 to 20'):
        make_pipeline({'diffusers_path': str(diffusers_dir(tmp_path)), 'max_reference_images': value})


def test_max_reference_images_sets_the_keys_and_warns_past_comfyuis_node(tmp_path, capsys):
    root = str(diffusers_dir(tmp_path))
    pipe = make_pipeline({'diffusers_path': root})
    assert pipe.max_control_images == 10 and len(pipe.vae_latent_keys) == 11 and 'images at most' not in capsys.readouterr().out
    pipe = make_pipeline({'diffusers_path': root, 'max_reference_images': 12})
    assert pipe.max_control_images == 12 and pipe.vae_latent_keys[-1] == 'control_latents_12'
    assert 'takes 10 images at most' in capsys.readouterr().out
    with pytest.raises(ValueError, match='sample_reference_images must be a list of at most 1'):
        make_pipeline({'diffusers_path': root, 'max_reference_images': 1, 'sample_reference_images': ['a', 'b']})


@pytest.mark.parametrize('size', [(200, 100), (30, 30), (4000, 3000), (2000, 20)])
def test_a_reference_is_scaled_to_the_targets_area_uncropped(tmp_path, size):
    path = write_image(tmp_path / 'a.png', size)
    pixels = mi.ImagePreprocess({}, support_video=False).preprocess_control(path, (512, 768, 1), 0)
    _, height, width = pixels.shape
    assert width % 16 == 0 and height % 16 == 0
    scale = math.sqrt(512 * 768 / (size[0] * size[1]))
    assert abs(width - size[0] * scale) <= 8 and abs(height - size[1] * scale) <= 8
    assert pixels.min() >= 0 and pixels.max() <= 1 and torch.equal(pixels * 255, (pixels * 255).round())


def tokens(pixels):
    return pixels.shape[-1] * pixels.shape[-2] // 256


@pytest.mark.parametrize('count, limit, each', [
    (1, 20480, 4096), (4, 20480, 4096), (5, 20480, 4096), (6, 20480, 3413), (10, 20480, 2048), (10, 0, 4096), (2, 20, 10)])
def test_the_references_of_a_sample_share_max_reference_tokens(tmp_path, count, limit, each):
    preprocess = mi.ImagePreprocess({}, support_video=False)
    assert preprocess.max_reference_tokens == 20480
    preprocess.max_reference_tokens = limit
    shapes = [(1024, 1024), (300, 200), (1000, 1500), (3000, 30)][:count]
    paths = [write_image(tmp_path / f'{n}.png', shapes[n % len(shapes)]) for n in range(count)]
    # An absent one has no part.
    *pictures, absent = preprocess.preprocess_controls([*paths, None], (1024, 1024, 1))
    assert absent is None and len(pictures) == count
    sizes = [tokens(picture) for picture in pictures]
    if limit:
        assert sum(sizes) <= limit
    # Alike, as near to their share as whole latents and the shape allow.
    assert all(size >= each * 0.85 - 4 for n, size in enumerate(sizes) if n % len(shapes) != 3)
    assert sizes[0] == each if limit == 0 or count < 6 and limit > 100 else sizes[0] <= each
    for n, picture in enumerate(pictures):
        width, height = shapes[n % len(shapes)]
        if each > 1000 and n % len(shapes) != 3:
            assert picture.shape[-1] / picture.shape[-2] == pytest.approx(width / height, rel=0.05)
    # One reference alone, and the ones of a sample below the limit, are what they were without it.
    preprocess.max_reference_tokens = 0
    free = preprocess.preprocess_controls(paths, (1024, 1024, 1))
    if count < 5:
        same = [torch.equal(a, b) for a, b in zip(free, pictures)]
        assert all(same) == (limit > 100)


@pytest.mark.parametrize('size', [(3000, 30), (30, 3000), (1000, 1500), (17, 16), (700, 700)])
def test_a_limited_reference_is_never_over_its_share(size):
    for limit in (1, 2, 7, 10, 50, 333, 2048, 3413):
        got = mi.scale_to_area(Image.new('RGB', size), 1024 * 1024, limit)
        assert got.width * got.height <= limit * 256 and got.width % 16 == got.height % 16 == 0 and min(got.size) >= 16


@pytest.mark.parametrize('cache_latents', [True, False], ids=['cached latents', 'VAE on the fly'])
def test_training_previews_and_test_sample_shrink_the_references_alike(encoders, tmp_path, monkeypatch, on_cpu, cache_latents):
    from utils import preview
    ours, _, _ = encoders
    make_data(tmp_path)
    config = mixed_config(tmp_path)
    pipe = run_pipeline(ours, config, monkeypatch, cache_latents=cache_latents)
    pipe.max_reference_tokens = 20
    _, edit = by_kind(run_batches(pipe, config)[1])
    first, second = rows_by_name(edit, 'control_latents'), rows_by_name(edit, 'control_latents_2')
    # At 64 x 64: ten tokens each for the sample with two, and the one with a single reference as without a limit.
    assert tuple(first['0.png'].shape) == (128, 2, 4) and tuple(second['0.png'].shape) == (128, 4, 2)
    assert tuple(first['1.png'].shape) == (128, 3, 6) and second['1.png'] is None

    files = [str(tmp_path / name / '0.png') for name in ('ref1', 'ref2')]
    samples = [preview.Sample('edit number 0', tuple(files), {'width': 64, 'height': 64, 'cfg': 1})]
    preprocess = pipe.get_preprocess_media_file_fn()
    preview.complete_samples(pipe, samples, (512, 512), preprocess)
    monkeypatch.setattr(preview, '_unload_comfy', lambda model: None)
    preview.encode_samples(pipe, samples, preprocess)
    got = samples[0].batches['cond']
    torch.testing.assert_close(got['control_latents'][0].float(), first['0.png'].float())
    torch.testing.assert_close(got['control_latents_2'][0].float(), second['0.png'].float())

    pipe.model_config['sample_reference_images'] = files
    _, sizes = pipe.encode_sample_references(64, 64, torch.device('cpu'))
    assert sizes.tolist() == [[[2, 4], [4, 2]]]


def test_the_latent_cache_knows_the_limit_only_where_it_changes_a_size(tmp_path):
    root = str(diffusers_dir(tmp_path))
    default = make_pipeline({'diffusers_path': root}).control_sizing
    raised = make_pipeline({'diffusers_path': root, 'max_reference_tokens': 60000}).control_sizing
    none = make_pipeline({'diffusers_path': root, 'max_reference_tokens': 0}).control_sizing
    large, small = (1024, 1024, 1), (512, 512, 1)
    # Up to four at 1024 the caches from before the key stay.
    assert default(4, large) == raised(4, large) == none(10, large) == 'target_area_16'
    assert default(5, large) == default(10, large) == 'target_area_16|max_tokens=20480' and default(10, small) == 'target_area_16'
    assert raised(10, large) == 'target_area_16' and raised(12, large) == 'target_area_16|max_tokens=60000'


@pytest.mark.parametrize('value', [-1, 19, 1.5, '20480', True])
def test_max_reference_tokens_must_leave_a_token_for_every_reference(value, tmp_path):
    with pytest.raises(ValueError, match='max_reference_tokens must be a whole number of at least 20, or 0'):
        make_pipeline({'diffusers_path': str(diffusers_dir(tmp_path)), 'max_reference_tokens': value})


def test_the_log_names_the_directories_whose_references_are_scaled_down(tmp_path, capsys):
    pipe = make_pipeline({'diffusers_path': str(diffusers_dir(tmp_path))})
    pipe.has_references = True
    keys = {'control_path': 'r', **{f'control_path_{n}': 'r' for n in range(2, 11)}}
    pipe.model_specific_dataset_config_validation({'resolutions': [512, 1024], 'directory': [
        {'path': 'many', **keys}, {'path': 'one', 'control_path': 'r'}, {'path': 'wide', **keys, 'resolutions': [[1024, 2048]]},
        {'path': 'buckets', **keys, 'size_buckets': [[512, 512, 1], [1024, 768, 1]]}, {'path': 'plain'}]})
    lines = [line for line in capsys.readouterr().out.splitlines() if 'max_reference_tokens' in line]
    assert len(lines) == 3 and lines[2].startswith('buckets: 10 reference images at 1024 x 768')
    assert lines[0].startswith('many: 10 reference images at 1024 x 1024 are 40960 tokens') and 'the area of 720 x 720' in lines[0]
    assert lines[1].startswith('wide: 10 reference images at 1024 x 2048')


# The teacher and the metrics

def mixed_micro_batches(teacher_references=False):
    """Two steps' worth: a text-to-image batch with the teacher's label, then one with references (whose label has the
    noise level only with [teacher] references)."""
    features = forward_inputs(seed=2)
    target = torch.randn(2, 128, 3, 5, generator=torch.Generator().manual_seed(10))
    references = mi.pack_references(latents_of([[(3, 5)], [(2, 4), (5, 2)]]))
    plain = (target, features[1], torch.empty(0))
    return [(features, plain),
            ((*features, *references), plain if teacher_references else (target, torch.empty(0)))]


def build_student(num_stages, references=False, **kwargs):
    from test.test_moss_teacher_pipeline import _perturb
    distill = cfg(loss_weight=1.0, references=references)
    pipe, _ = distilling_pipeline(distill=distill, stages=num_stages, **kwargs)
    _perturb(pipe)
    return pipe, distill


def _worker(rank, init_file, out_dir, references):
    with packed_if_asked():
        _worker_body(rank, init_file, out_dir, references)


def _worker_body(rank, init_file, out_dir, references):
    import os

    import deepspeed

    from utils.patches import apply_patches
    from utils.pipeline import ManualPipelineModule
    os.environ['LOCAL_RANK'] = str(rank)
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{init_file}', rank=rank,
                               world_size=2, verbose=False)
    apply_patches()
    pipe, distill = build_student(2, references)
    teacher = model_teacher.build_teacher(pipe, distill, torch.device('cpu'), place=False)
    teacher.set_step(1)

    def module(layers, loss_fn):
        return ManualPipelineModule(layers=layers, num_stages=2, partition_method='uniform', loss_fn=loss_fn, dynamic_shape=True)

    student = module(pipe.pipeline_model.layers, pipe.get_loss_fn())
    params = [p for p in student.parameters() if p.requires_grad]
    config = {'train_micro_batch_size_per_gpu': 2, 'gradient_accumulation_steps': 1, 'gradient_clipping': 0.0,
              'steps_per_print': 10**9}
    engine, *_ = deepspeed.initialize(model=student, model_parameters=params, optimizer=torch.optim.SGD(params, lr=0.0),
                                      config=config)
    engine._support_torch_style_backward = True
    teacher_engine, *_ = deepspeed.initialize(model=module(teacher.layers, None), config=dict(config))
    pipeline = model_teacher.TeacherPipeline(teacher, teacher_engine, hooks=model_teacher.label_hooks_for(pipe, True))
    batches = mixed_micro_batches(references)
    losses = []
    for i in (0, 1, 0, 1, 1, 0):
        engine.reset_activation_shape()
        attached = pipeline.attach([batches[i]])
        losses.append(engine.train_batch(iter(attached)).item())
    with open(f'{out_dir}/{rank}.json', 'w') as f:
        json.dump(losses, f)


@pytest.mark.parametrize('references', [False, True], ids=['text to image only', 'teacher references'])
def test_two_stages_train_mixed_batches_with_a_teacher_as_one_stage_does(tmp_path, references):
    pipe, _ = build_student(1, references)
    loss_fn = pipe.get_loss_fn()
    one = [loss_fn(pipe.pipeline_model(features), label).item() for features, label in mixed_micro_batches(references)]
    assert one[0] != one[1]
    mp.spawn(_worker, args=(str(tmp_path / 'init'), str(tmp_path), references), nprocs=2)
    for rank in range(2):
        losses = json.loads((tmp_path / f'{rank}.json').read_text())
        assert losses == pytest.approx([one[i] for i in (0, 1, 0, 1, 1, 0)], rel=1e-4)


def test_a_reference_batch_has_no_teacher_term():
    pipe, _ = build_student(1)
    (_, plain), (features, label) = mixed_micro_batches()
    prediction = pipe.pipeline_model(features)
    assert torch.is_tensor(prediction)
    loss = pipe.get_loss_fn()(prediction, label)
    torch.testing.assert_close(loss, torch.nn.functional.mse_loss(prediction.float(), label[0]).to(loss.dtype), rtol=1e-5, atol=1e-6)
    hooks = pipe.teacher_label_hooks()
    velocity = [torch.zeros_like(label[0])]
    assert len(hooks.inputs(features, label)) == 4
    assert len(hooks.with_teacher(label, velocity)) == 2 and len(hooks.without_teacher(label)) == 2
    assert len(hooks.with_teacher(plain, velocity)) == 4 and len(hooks.without_teacher(plain)) == 4


@pytest.mark.parametrize('lora', [False, True], ids=['full fine-tune', 'adapter'])
def test_a_teacher_with_references_sees_them_as_comfyui_does(lora):
    from utils.stream_loss import parse_stream_loss
    reference = tiny_reference()
    stream = parse_stream_loss({'stream_loss': {'rms': {'weight': 0.1}}})
    distill = cfg(loss_weight=2.0, references=True)
    pipe, _ = distilling_pipeline(lora=lora, distill=distill, reference=reference, stream=stream)
    from test.test_moss_teacher_pipeline import _perturb
    _perturb(pipe)
    _, (features, label) = mixed_micro_batches(teacher_references=True)
    output = pipe.pipeline_model(features)
    prediction, _, velocity = output
    with torch.no_grad():
        sizes = [[(3, 5)], [(2, 4), (5, 2)]]
        expected = comfy_forward(reference, features[:4], latents_of(sizes)).float()
        blind = comfy_forward(reference, features[:4], [[], []]).float()
    torch.testing.assert_close(velocity, expected, rtol=1e-4, atol=1e-5)
    assert not torch.allclose(velocity, blind, rtol=1e-2) and not torch.allclose(velocity, prediction.float(), rtol=1e-2)
    pipe.get_loss_fn()(output, label)
    logged = pipe.get_extra_log_scalars()
    mse = torch.nn.functional.mse_loss
    assert logged['train/distill_loss'] == pytest.approx(2 * mse(prediction.float(), expected).item(), rel=1e-3)
    assert logged['train/flow_loss'] == pytest.approx(mse(prediction.float(), label[0]).item(), rel=1e-3)
    # Evaluation has the plain loss, whatever the label carries.
    with torch.no_grad():
        plain = pipe.pipeline_model(features)
        plain = plain[0] if isinstance(plain, tuple) else plain
        torch.testing.assert_close(pipe.get_loss_fn()(plain, label).float(), mse(plain.float(), label[0]), rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize('kind', ['non-reentrant', 'reentrant'])
def test_checkpointing_changes_no_gradient_of_a_reference_batch_with_its_teacher(kind):
    from test.test_moss_reference import run_checkpointed
    grads = []
    for how in (kind, 'none'):
        pipe, _ = build_student(1, True)
        _, (features, label) = mixed_micro_batches(teacher_references=True)
        x = tuple(t.clone() for t in features)
        pipe.get_loss_fn()(run_checkpointed(pipe, x, how), label).backward()
        grads.append({n: p.grad for n, p in pipe.diffusion_model.named_parameters()})
    for name, grad in grads[0].items():
        torch.testing.assert_close(grad, grads[1][name], rtol=1e-3, atol=1e-6)


def test_the_label_and_the_hooks_follow_teacher_references(encoders, tmp_path, monkeypatch, on_cpu):
    make_data(tmp_path)
    config = mixed_config(tmp_path)
    pipe = run_pipeline(encoders[0], config, monkeypatch)
    _, result = run_batches(pipe, config)
    _, edit = by_kind(result)
    for references, count in ((False, 2), (True, 3)):
        pipe.distill = cfg(loss_weight=1.0, references=references)
        features, label = pipe.prepare_inputs(edit)
        assert len(features) == 6 and len(label) == count
        assert not references or torch.equal(label[1], features[1])
        hooks = pipe.teacher_label_hooks()
        assert len(hooks.inputs(features, label)) == (6 if references else 4)
        velocity = [torch.zeros_like(label[0])]
        assert len(hooks.with_teacher(label, velocity)) == len(hooks.without_teacher(label)) == (4 if references else 2)


def test_a_metric_is_averaged_over_the_batches_that_have_it():
    metrics = StreamMetrics(['flow_loss', 'distill_loss', 'never'])
    metrics.record({'flow_loss': torch.tensor(1.0), 'distill_loss': torch.tensor(4.0)})
    metrics.record({'flow_loss': torch.tensor(3.0)})
    assert metrics.reduce() == {'train/flow_loss': 2.0, 'train/distill_loss': 4.0}
    assert metrics.reduce() == {}


# Previews

@pytest.mark.parametrize('settings', SAMPLE_CASES)
def test_previews_with_references_match_comfyuis_forward(settings, monkeypatch):
    from test import test_moss_image
    reference = tiny_reference()
    pipe = sampling_pipeline(reference, settings)
    noise = torch.randn(1, 128, 3, 4, generator=torch.Generator().manual_seed(7))
    plain = pipe.sample(w=64, h=48, noise=noise, decode=False)
    references = latents_of([[(3, 5), (2, 4)]])
    monkeypatch.setattr(pipe, 'encode_sample_references', lambda w, h, device: mi.pack_references(references))
    runs = []
    block = pipe.diffusion_model.layers[0]
    forward = type(block).forward
    monkeypatch.setattr(type(block), 'forward', lambda self, x, *args, **kwargs: (
        runs.append(kwargs.get('kv_out') is not None), forward(self, x, *args, **kwargs))[1])
    got = pipe.sample(w=64, h=48, noise=noise, decode=False)
    # The references run through each block once in the whole sampling.
    assert sum(runs) == len(pipe.diffusion_model.layers)
    monkeypatch.undo()
    monkeypatch.setattr(test_moss_image, 'reference_forward',
                        lambda model, x, sigma, text, mask, transformer_options=None: comfy_forward(
                            model, (x, sigma, text, mask), references, transformer_options, inference=True))
    s = {**mi.SAMPLE_DEFAULTS, **settings}
    with torch.no_grad():
        expected = reference_loop(reference, noise, pipe.conds, pipe.unconds, 6, 5.0, s['sample_cfg'],
                                  s['sample_uncond_skip_layers'], s['sample_slg_layers'], s['sample_slg_scale'],
                                  s['sample_slg_start'], s['sample_slg_stop'])
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)
    assert not torch.allclose(got, plain, atol=1e-3)
    assert pipe.layer_state.reference_cache is None and pipe.sample_reference_tokens == ()


def test_the_preview_pictures_are_sized_to_the_image_to_make(tmp_path):
    pipe = bare_pipeline({'sample_reference_images': [write_image(tmp_path / 'a.png', (200, 100)), write_image(tmp_path / 'b.png', (64, 64))]})
    pipe.vae = types.SimpleNamespace(load_model_if_needed=lambda: None)
    pipe.vae_encode = lambda pixels, vae: torch.nn.functional.avg_pool2d(pixels, 16).repeat(1, 43, 1, 1)[:, :128]
    _, sizes = pipe.encode_sample_references(128, 128, torch.device('cpu'))
    assert sizes.tolist() == [[[6, 11], [8, 8]]]
    assert bare_pipeline().encode_sample_references(128, 128, torch.device('cpu')) == ()


def test_the_mixed_example_turns_on_what_it_says():
    from pathlib import Path

    import toml

    from utils import distillation, outlier_decay, stream_loss
    root = Path(__file__).resolve().parent.parent
    config = toml.load(root / 'examples' / 'moss_image' / 'moss_image_full_mixed_8xb200.toml')
    dataset = toml.load(root / config['dataset'])
    assert distillation.parse_distill_config(config).decay_steps == 40000
    assert stream_loss.parse_stream_loss(config['model']) is not None
    outlier_decay.apply_outlier_decay_config_defaults(config)
    fp8_training.apply_fp8_training_config_defaults(config)
    assert config['fp8_training']['recipe'] == 'mxfp8' and config['fp8_training']['teacher']
    pipe = bare_pipeline(config['model'], config)
    pipe.prepare_for_datasets([dataset])
    assert pipe.has_references and pipe.drops_reference_captions
    pipe.model_specific_dataset_config_validation(dataset)
    # Tag balance on the pictures with tag captions only, with numbers for millions of them.
    from utils import tag_balance
    balanced = [d for d in dataset['directory'] if d.get('tag_balance', dataset.get('tag_balance', False))]
    assert [d['path'] for d in balanced] == ['/pvc/data/t2i_anime']
    settings = {key: balanced[0][f'tag_balance_{key}'] for key in ('min_tag_count', 'max_repeat', 'max_growth')}
    assert settings == {'min_tag_count': 50, 'max_repeat': 4, 'max_growth': 1.25}
    tag_balance.TagBalanceSettings(**settings, prefix_tag_caption=dataset['prefix_tag_caption']).validate()


def test_both_preview_prompts_see_the_pictures(encoders, tmp_path, monkeypatch):
    ours, _, _ = encoders
    path = write_image(tmp_path / 'a.png', (200, 100))
    pipe = text_pipeline(ours, sample_reference_images=[path], sample_cfg=3.0)
    # The encoder a run without references holds has no vision tower: the preview reads one that does.
    loads = []
    monkeypatch.setattr(mi, 'load_text_encoder', lambda path, vision=False: loads.append(vision) or ours)
    pipe.text_encoder_path = 'te'
    pipe.text_encoders = [None]
    pipe.prepare_sample_test('a cat', 'blurry', device='cpu')
    assert loads == [True]
    pictures = [mi.load_vision_picture(path)]
    for conds, prompt in ((pipe.conds, 'a cat'), (pipe.unconds, 'blurry')):
        torch.testing.assert_close(conds[0][0].float(), pipe.encode_prompt(ours, prompt, pictures).float())


def test_the_vision_tower_is_loaded_only_for_references(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(mi, 'load_text_encoder', lambda path, vision=False: calls.append(vision) or types.SimpleNamespace())
    root = str(diffusers_dir(tmp_path))
    plain, edit = {'directory': [{'path': 'a'}]}, {'directory': [{'path': 'a', 'control_path': 'b'}]}
    # sample_reference_images are for --test_sample, which loads its own (test above).
    for model, datasets in (({}, [plain]), ({}, [plain, edit]), ({'sample_reference_images': ['a.png']}, [plain])):
        pipe = make_pipeline({'diffusers_path': root, **model})
        pipe.prepare_for_datasets(datasets)
        pipe.text_encoders[0].load_model_if_needed()
    assert calls == [False, True, False]


def test_keys_without_an_effect_are_named(tmp_path, capsys):
    plain, edit = {'directory': [{'path': 'a'}]}, {'directory': [{'path': 'a', 'control_path': 'b'}]}
    pipe = bare_pipeline({'max_reference_images': 4, 'sample_reference_images': [str(tmp_path / 'none.png')]})
    pipe._check_keys()
    assert f'no such file: {tmp_path / "none.png"}' in capsys.readouterr().out
    pipe.prepare_for_datasets([plain])
    assert 'max_reference_images' not in capsys.readouterr().out
    pipe = bare_pipeline({'max_reference_images': 4, 'max_reference_tokens': 4096})
    pipe.prepare_for_datasets([edit])
    assert 'max_reference_images' not in capsys.readouterr().out
    pipe.prepare_for_datasets([plain])
    out = capsys.readouterr().out
    assert 'max_reference_images is ignored' in out and 'max_reference_tokens is ignored' in out


def test_the_teacher_is_left_out_when_every_training_batch_has_references(capsys):
    plain, edit = {'path': 'a'}, {'path': 'a', 'control_path': 'b'}
    for training, evaluation, kept in (([edit], [plain], False), ([plain, edit], [edit], True), ([plain], [edit], True)):
        pipe, _ = distilling_pipeline(distill=cfg(loss_weight=1.0))
        pipe.prepare_for_datasets([{'directory': training}, {'directory': evaluation}])
        assert (pipe.distill is not None) == kept
        assert ('[teacher] is ignored' in capsys.readouterr().out) == (not kept)


def test_teacher_references_says_what_it_needs(tmp_path, capsys):
    plain, edit = {'path': 'a'}, {'path': 'a', 'control_path': 'b'}
    for training, distill, starting, ignored in (
            ([edit], cfg(references=True), True, False), ([plain, edit], cfg(references=True), True, False),
            ([edit], cfg(references=True, path='/teacher'), False, False), ([plain], cfg(references=True), False, True)):
        pipe, _ = distilling_pipeline()
        pipe.distill = distill
        pipe.prepare_for_datasets([{'directory': training}, {'directory': [edit]}])
        out = capsys.readouterr().out
        assert pipe.distill is distill and '[teacher] is ignored' not in out
        assert ('has to be one that was trained with reference images' in out) == starting
        assert ('[teacher] references is ignored' in out) == ignored


def test_a_caption_dropout_rate_that_is_no_number_is_named():
    config = {'caption_dropout_rate': '0.1', 'directory': [{'path': 'a', 'control_path': 'b'}]}
    with pytest.raises(ValueError, match="caption_dropout_rate must be a finite number between 0 and 1, got '0.1'"):
        bare_pipeline().prepare_for_datasets([config])


def test_the_flow_loss_of_a_reference_batch_is_logged_with_a_teacher():
    pipe, _ = build_student(1)
    pipe.stream_metrics = StreamMetrics(['flow_loss', 'distill_loss', 'distill_lambda'])
    _, (features, label) = mixed_micro_batches()
    loss = pipe.get_loss_fn()(pipe.pipeline_model(features), label)
    assert pipe.get_extra_log_scalars() == {'train/flow_loss': pytest.approx(loss.item())}
    with torch.no_grad():
        pipe.get_loss_fn()(pipe.pipeline_model(features), label)
    assert pipe.get_extra_log_scalars() == {}


def test_the_memory_plan_counts_the_text_encoder_the_loader_will_read(tmp_path):
    from safetensors.torch import save_file

    from utils.memory_partition import loader_encoders_bytes
    save_file({'model.layers.0.weight': torch.zeros(30, 20, dtype=torch.bfloat16), 'lm_head.weight': torch.zeros(70)}, tmp_path / 'te.safetensors')
    pipe = bare_pipeline()
    pipe.text_encoder_path = str(tmp_path / 'te.safetensors')
    assert loader_encoders_bytes(pipe, [types.SimpleNamespace(_model=None)]) == 30 * 20 * 2


ZERO_3_BATCHES = [  # each rank's text lengths and reference sizes, per step
    (([6, 6], None), ([5, 8], None)),
    (([6, 6], [[(2, 3)], [(2, 3)]]), ([6, 6], [[(2, 3), (2, 2)], [(4, 2)]])),
    (([6, 6], None), ([3, 40], None)),  # two groups with packed_attention too
]


def zero_3_batch(step, rank):
    from test.test_moss_reference import many_inputs, with_references
    lengths, sizes = ZERO_3_BATCHES[step][rank]
    inputs = many_inputs(lengths, seed=2 + rank)
    target = torch.randn(2, 128, 3, 5, generator=torch.Generator().manual_seed(rank))
    return (inputs if sizes is None else with_references(inputs, latents_of(sizes))), target


def zero_3_loss(output, target):
    return ((output.float() - target) ** 2).mean()


def _zero_3_worker(rank, init_file, out_dir):
    with packed_if_asked(some=rank == 1):
        _zero_3_worker_body(rank, init_file, out_dir)


def _zero_3_worker_body(rank, init_file, out_dir):
    import os

    import deepspeed

    from test.test_moss_reference import trainable_pipeline
    from utils.patches import apply_patches
    from utils.pipeline import ManualPipelineModule
    from utils.zero_engine import DEFAULTS, create_engine
    os.environ['LOCAL_RANK'] = str(rank)
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{init_file}', rank=rank,
                               world_size=2, verbose=False)
    apply_patches()
    pipe = trainable_pipeline(tiny_reference())
    pipe.config['zero'] = {'stage': 3}
    pipe.layer_state = pipe.new_layer_state(pipe.diffusion_model)
    module = ManualPipelineModule(layers=pipe.to_layers(), num_stages=1, loss_fn=zero_3_loss, partition_method='uniform',
                                  dynamic_shape=True)
    for name, p in module.named_parameters():
        p.original_name = name
    config = {'train_micro_batch_size_per_gpu': 2, 'gradient_accumulation_steps': 1, 'gradient_clipping': 0.0,
              'steps_per_print': 10**9, 'zero_allow_untested_optimizer': True, 'zero_optimization': {'stage': 3}}
    # Threshold 0: every weight is sharded, the tiny ones too.
    engine = create_engine(None, module, config, lambda params: torch.optim.SGD(list(params), lr=0.05),
                           list(module.parameters()), {**DEFAULTS, 'stage': 3, 'param_persistence_threshold': 0})
    losses = [engine.train_batch(iter([zero_3_batch(step, rank)])).item() for step in (0, 1, 2)]
    losses.append(engine.eval_batch(iter([zero_3_batch(1, rank)])).item())
    with open(f'{out_dir}/{rank}.json', 'w') as f:
        json.dump(losses, f)


def test_zero_3_takes_ranks_whose_batches_group_differently(tmp_path):
    """A block's weights are gathered at each call. The first rank's samples are one group and the second's two."""
    from test.test_moss_reference import trainable_pipeline
    pipe = trainable_pipeline(tiny_reference())
    optimizer = torch.optim.SGD(pipe.diffusion_model.parameters(), lr=0.05)

    def loss_of(step, rank):
        out, target = zero_3_batch(step, rank)
        for layer in pipe.to_layers():
            out = layer(out)
        return zero_3_loss(out, target) / 2

    expected = []
    for step in (0, 1, 2):
        optimizer.zero_grad()
        losses = [loss_of(step, rank) for rank in range(2)]
        sum(losses).backward()
        optimizer.step()
        expected.append(sum(losses).item())
    with torch.no_grad():
        expected.append(sum(loss_of(1, rank) for rank in range(2)).item())
    mp.spawn(_zero_3_worker, args=(str(tmp_path / 'init'), str(tmp_path)), nprocs=2)
    for rank in range(2):
        assert json.loads((tmp_path / f'{rank}.json').read_text()) == pytest.approx(expected, rel=1e-4)


def test_only_zero_3_runs_the_samples_one_by_one():
    for stage, expected in ((None, False), (2, False), (3, True)):
        pipe = sampling_pipeline(tiny_reference(), {})
        pipe.config = {**pipe.config, **({'zero': {'stage': stage}} if stage else {})}
        assert pipe.new_layer_state(pipe.diffusion_model).same_calls == expected


@pytest.mark.parametrize('cache_latents', [True, False], ids=['cached latents', 'VAE on the fly'])
def test_a_preview_gets_what_the_same_picture_and_caption_give_in_training(encoders, tmp_path, monkeypatch, on_cpu, cache_latents):
    from utils import preview
    ours, _, _ = encoders
    make_data(tmp_path)
    config = mixed_config(tmp_path)
    pipe = run_pipeline(ours, config, monkeypatch, cache_latents=cache_latents)
    _, result = run_batches(pipe, config)
    plain, edit = by_kind(result)
    files = tuple(str(tmp_path / name / '0.png') for name in ('ref1', 'ref2'))
    samples = [preview.Sample('plain number 0', settings={'width': 64, 'height': 64, 'negative_prompt': 'plain number 1'}),
               preview.Sample('edit number 0', files, {'width': 64, 'height': 64, 'cfg': 1})]
    preprocess = pipe.get_preprocess_media_file_fn()
    preview.complete_samples(pipe, samples, (512, 512), preprocess)
    monkeypatch.setattr(preview, '_unload_comfy', lambda model: None)
    preview.encode_samples(pipe, samples, preprocess)

    assert set(samples[0].batches) == {'cond', 'uncond'} and set(samples[1].batches) == {'cond'}
    for sample, batch in zip(samples, (plain, edit)):
        got = sample.batches['cond']
        assert got['latents'].shape == (1, 128, 4, 4)
        assert torch.equal(got['prompt_embeds'][0].float(), rows_by_name(batch, 'prompt_embeds')['0.png'].float())
        for key in ('control_latents', 'control_latents_2'):
            assert (key in got) == (key in batch)
            if key in got:
                torch.testing.assert_close(got[key][0].float(), rows_by_name(batch, key)['0.png'].float())
    assert torch.equal(samples[0].batches['uncond']['prompt_embeds'][0].float(), rows_by_name(plain, 'prompt_embeds')['1.png'].float())
    pipe.layer_state, pipe.distill = types.SimpleNamespace(), None
    with torch.no_grad(), preview.sampling_noise_levels(pipe):
        features, _ = pipe.prepare_inputs(samples[1].batches['cond'], timestep_quantile=0.5)
    # The noisy latents, the level, the text and its mask, and the references.
    assert len(features) > 4
